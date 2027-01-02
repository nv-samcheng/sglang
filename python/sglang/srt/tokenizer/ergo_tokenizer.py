from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from collections.abc import Sequence
from pathlib import Path

import msgspec
import sentencepiece as spm
from transformers.utils import cached_file

from sglang.srt.environ import envs

_CTRL_K = "open_id close_id reasoning_open_id reasoning_close_id function_open_id function_close_id"
_CTRL_V = "<ctrl0> <ctrl100> <ctrl1> <ctrl2> <ctrl3> <ctrl4>"

# Amazon-FMR/Ergo 6c3135eb42. Only this BPE model has been checked for
# independent splits. Normalization is identity except space -> U+2581,
# without a dummy prefix or whitespace removal. No vocabulary piece contains
# a non-initial U+2581 or LF except a run of that character alone. Thus no
# user-defined symbol or BPE merge can cross the start of such a run.
_SPLIT_MODEL_SHA256 = "8146667a1240dd1078cb744fed064230b0d86fdfeda5321d749cb9109a9e5431"
_SPLIT_BEFORE = re.compile(r"(?<![ \u2581]) |(?<!\n)\n")
_MIN_CHARS_PER_PART = 8192


def _encode_long_text(sp, text: str, threads: int) -> list[int]:
    count = min(threads, len(text) // _MIN_CHARS_PER_PART)
    start, parts = 0, []
    for i in range(1, count):
        pos = i * len(text) // count
        match = _SPLIT_BEFORE.search(text, pos, pos + 1024)
        if match is not None:
            parts.append(text[start : match.start()])
            start = match.start()
    if not parts:
        return sp.encode(text, out_type=int)
    parts.append(text[start:])
    chunks = sp.encode(parts, out_type=int, num_threads=len(parts))
    ids = []
    for chunk in chunks:
        ids.extend(chunk)
    return ids


# SGLANG_OPT_ERGO_BATCH_ENCODE_THREADS=N encodes every uncached field of one chat
# request together on N CPU threads. 0 or 1 keeps the per-field path.
_BATCH_THREADS = int(os.environ.get("SGLANG_OPT_ERGO_BATCH_ENCODE_THREADS", "0"))
_BATCH_MIN_PART = 4096
_batch_lock = threading.Lock()
_batch_active = 0


def _split_text(text: str, size: int) -> list[str]:
    count = max(1, round(len(text) / size))
    start, parts = 0, []
    for i in range(1, count):
        pos = i * len(text) // count
        match = _SPLIT_BEFORE.search(text, pos, pos + 1024)
        if match is not None and match.start() > start:
            parts.append(text[start : match.start()])
            start = match.start()
    parts.append(text[start:])
    return parts


class ErgoControlProtocol(msgspec.Struct, frozen=True, kw_only=True):
    open_id: int
    close_id: int
    reasoning_open_id: int
    reasoning_close_id: int
    function_open_id: int
    function_close_id: int

    @classmethod
    def from_sentencepiece(cls, sp) -> ErgoControlProtocol | None:
        cp = dict(zip(_CTRL_K.split(), _CTRL_V.split()))
        itp, ic = sp.id_to_piece, sp.is_control
        ids = {f: sp.piece_to_id(p) for f, p in cp.items()}
        bad = [p for f, p in cp.items() if itp(ids[f]) != p or not ic(ids[f])]
        if len(bad) == len(cp):
            return None
        if bad:
            raise ValueError("Ergo tokenizer CONTROL pieces missing: " + ", ".join(bad))
        return cls(**ids)


class ErgoTokenizer:
    is_fast, chat_template = False, None

    def __init__(self, tokenizer_path: str, model_vocab_size: int | None = None):
        self.name_or_path, self.model_vocab_size = tokenizer_path, model_vocab_size
        sp = self.sp_model = spm.SentencePieceProcessor(model_file=tokenizer_path)
        threads = envs.SGLANG_ERGO_LONG_TEXT_THREADS.get()
        self._long_text_threads = 1
        self.batch_threads = 1
        if (threads > 1 or _BATCH_THREADS > 1) and (
            hashlib.sha256(sp.serialized_model_proto()).hexdigest()
            == _SPLIT_MODEL_SHA256
        ):
            self._long_text_threads = max(1, min(threads, 8))
            self.batch_threads = max(1, min(_BATCH_THREADS, 32))
        p = self.control_protocol = ErgoControlProtocol.from_sentencepiece(sp)
        v = self.vocab_size = sp.vocab_size()
        ids = (sp.bos_id(), sp.eos_id(), sp.pad_id(), sp.unk_id())
        self.bos_token_id, self.eos_token_id, self.pad_token_id, self.unk_token_id = ids
        pcs = tuple(map(sp.id_to_piece, ids))
        self.bos_token, self.eos_token, self.pad_token, self.unk_token = pcs
        self.additional_stop_token_ids = {p.close_id} if p else None
        ctrl = {t for t in range(v) if sp.is_control(t)}
        self.control_token_ids = frozenset(ctrl)
        ctrl |= {self.unk_token_id} if 0 <= self.unk_token_id < v else set()
        self.all_special_ids = sorted(ctrl)
        self.all_special_tokens = [sp.id_to_piece(t) for t in self.all_special_ids]
        self._all_special_ids_set = frozenset(self.all_special_ids)

    @classmethod
    def from_pretrained(cls, tokenizer_name: str, **hub_kwargs):
        no_err = {"_raise_exceptions_for_missing_entries": False}
        cfg = cached_file(tokenizer_name, "config.json", **no_err, **hub_kwargs)
        vocab = json.loads(Path(cfg).read_text()).get("vocab_size") if cfg else None
        return cls(cached_file(tokenizer_name, "tokenizer.model", **hub_kwargs), vocab)

    __len__ = lambda self: self.vocab_size
    num_special_tokens_to_add = lambda self, *a, **kw: 0
    get_added_vocab = lambda self: {}
    get_vocab = lambda s: {s.sp_model.id_to_piece(i): i for i in range(s.vocab_size)}

    def __call__(self, text: str | Sequence[str], **kw) -> dict[str, list]:
        e = self.encode
        enc = e(text, **kw) if isinstance(text, str) else [e(t, **kw) for t in text]
        return {"input_ids": enc}

    def encode(self, text: str, add_special_tokens: bool = False, **_) -> list[int]:
        if (
            self._long_text_threads > 1
            and isinstance(text, str)
            and len(text) >= 2 * _MIN_CHARS_PER_PART
        ):
            ids = _encode_long_text(self.sp_model, text, self._long_text_threads)
        else:
            ids = self.sp_model.encode(text, out_type=int)
        return [self.bos_token_id, *ids] if add_special_tokens else ids

    def encode_many(self, texts: Sequence[str]) -> list[list[int]]:
        """Same ids as [self.encode(t) for t in texts], computed in parallel."""
        global _batch_active
        total = sum(len(t) for t in texts)
        with _batch_lock:
            _batch_active += 1
            # Concurrent requests in this process share the thread budget.
            threads = max(2, self.batch_threads // _batch_active)
        try:
            size = max(_BATCH_MIN_PART, total // (3 * threads))
            parts, owner = [], []
            for i, t in enumerate(texts):
                p = _split_text(t, size) if len(t) > size * 3 // 2 else [t]
                parts.extend(p)
                owner.extend([i] * len(p))
            # Longest first, so no thread starts a long piece last.
            order = sorted(range(len(parts)), key=lambda k: -len(parts[k]))
            done = self.sp_model.encode(
                [parts[k] for k in order],
                out_type=int,
                num_threads=min(threads, len(parts)),
            )
        finally:
            with _batch_lock:
                _batch_active -= 1
        chunks = [None] * len(parts)
        for k, ids in zip(order, done):
            chunks[k] = ids
        out = [None] * len(texts)
        for i, ids in zip(owner, chunks):
            if out[i] is None:
                out[i] = ids
            else:
                out[i].extend(ids)
        return out

    def decode(self, token_ids, skip_special_tokens: bool = False, **_) -> str:
        ids = [token_ids] if isinstance(token_ids, int) else token_ids
        skip = self._all_special_ids_set if skip_special_tokens else ()
        v = self.vocab_size
        return self.sp_model.decode([t for t in ids if 0 <= t < v and t not in skip])

    def batch_decode(self, batch, skip_special_tokens: bool = False, **_) -> list[str]:
        items = [[t] for t in batch] if batch and isinstance(batch[0], int) else batch
        return [self.decode(t, skip_special_tokens=skip_special_tokens) for t in items]

    def init_xgrammar(self):
        if self.control_protocol is None:
            return None, None
        from xgrammar import TokenizerInfo, VocabType

        stops = [self.eos_token_id, self.control_protocol.close_id]
        vocab = [self._xgrammar_spelling(i, stops) for i in range(self.vocab_size)]
        vsize = self.model_vocab_size or self.vocab_size
        ti = TokenizerInfo(vocab, VocabType.RAW, vocab_size=vsize, stop_token_ids=stops)
        return ti, None

    def _xgrammar_spelling(self, tid: int, stops: list[int]) -> bytes:
        piece = self.sp_model.id_to_piece(tid)
        if self.sp_model.is_byte(tid):
            return bytes([int(piece[1:-1], 16)])
        if tid in stops or tid not in self._all_special_ids_set:
            return piece.replace("\u2581", " ").encode()
        # 0xFF never starts UTF-8, so text rules cannot match CONTROL ids.
        return b"\xff" + str(tid).encode()

    def _sp_map(self, fn, x):
        return fn(x) if isinstance(x, (int, str)) else [fn(i) for i in x]

    convert_ids_to_tokens = lambda s, ids: s._sp_map(s.sp_model.id_to_piece, ids)
    convert_tokens_to_ids = lambda s, toks: s._sp_map(s.sp_model.piece_to_id, toks)
