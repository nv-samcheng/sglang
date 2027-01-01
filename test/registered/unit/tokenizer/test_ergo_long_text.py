# SPDX-License-Identifier: Apache-2.0
"""CPU coverage of boundary selection, model guard and exact BPE encoding."""

import hashlib

import pytest
import sentencepiece as spm

from sglang.srt.environ import envs
from sglang.srt.tokenizer import ergo_tokenizer as ergo
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture(scope="module")
def bpe(tmp_path_factory):
    prefix = tmp_path_factory.mktemp("ergo") / "test"
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(["customer service trial 7\ncoffee order 3"] * 32),
        model_prefix=str(prefix),
        model_type="bpe",
        vocab_size=320,
        hard_vocab_limit=False,
        byte_fallback=True,
        pad_id=0,
        eos_id=1,
        bos_id=2,
        unk_id=3,
        num_threads=1,
        add_dummy_prefix=False,
        remove_extra_whitespaces=False,
        normalization_rule_name="identity",
        user_defined_symbols=["\n", "\n\n", "\u2581\u2581"],
        minloglevel=2,
    )
    return str(prefix) + ".model"


def test_unsupported_model_and_default_are_serial(bpe, monkeypatch):
    with envs.SGLANG_ERGO_LONG_TEXT_THREADS.override(4):
        tok = ergo.ErgoTokenizer(bpe)
    assert tok._long_text_threads == 1
    digest = hashlib.sha256(tok.sp_model.serialized_model_proto()).hexdigest()
    monkeypatch.setattr(ergo, "_SPLIT_MODEL_SHA256", digest)
    with envs.SGLANG_ERGO_LONG_TEXT_THREADS.override(1):
        assert ergo.ErgoTokenizer(bpe)._long_text_threads == 1


@pytest.mark.parametrize(
    "text, positions",
    [
        ("a   b\u2581 c  d", [1, 8]),
        ("a\n\n\nb\n\n ", [1, 5, 7]),
        ("x\u2581   y\n \n", [6, 7, 8]),
    ],
)
def test_whitespace_runs_are_indivisible(text, positions):
    assert [m.start() for m in ergo._SPLIT_BEFORE.finditer(text)] == positions


def test_matches_serial(bpe, monkeypatch):
    sp = spm.SentencePieceProcessor(model_file=bpe)
    digest = hashlib.sha256(sp.serialized_model_proto()).hexdigest()
    monkeypatch.setattr(ergo, "_SPLIT_MODEL_SHA256", digest)
    with envs.SGLANG_ERGO_LONG_TEXT_THREADS.override(4):
        tok = ergo.ErgoTokenizer(bpe)
    assert tok._long_text_threads == 4
    calls = []
    encode = tok.sp_model.encode

    def capture(text, **kwargs):
        if isinstance(text, list):
            calls.append((len(text), kwargs["num_threads"]))
        return encode(text, **kwargs)

    monkeypatch.setattr(tok.sp_model, "encode", capture)
    part = ergo._MIN_CHARS_PER_PART
    for text in ("", "a b" * 5, "x" * (4 * part), " " * (8 * part)):
        assert tok.encode(text) == sp.encode(text)
    assert not calls
    for text in (
        "coffee order 3  " * 3000,
        "😀\u2581  \u00a0 \n\n\n\t\u200d咖啡 \x00 ab " * 3000,
        "a" * (part - 1) + "\n\n" + "b" * part + " c " * part,
    ):
        assert tok.encode(text, add_special_tokens=True) == [
            sp.bos_id(),
            *sp.encode(text),
        ]
    assert calls == [(4, 4), (4, 4), (3, 3)]
