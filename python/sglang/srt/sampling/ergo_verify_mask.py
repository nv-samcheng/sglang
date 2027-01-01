"""Compact strict-thinking masks for Ergo block verification.

With no inner grammar and unlimited thinking, a row is either unmasked,
excludes the control tokens, or additionally excludes the terminator at
the start of a thinking block. Keep the host FSM and prune draft suffixes
as usual. Only send the counts followed by the shared list of token IDs.
"""

from __future__ import annotations

from typing import NamedTuple, Optional

import torch

from sglang.srt.constrained.reasoner_grammar_backend import ErgoReasonerGrammarObject


class SparseErgoMask(NamedTuple):
    packed: Optional[torch.Tensor]
    rows: int
    width: int
    vocab_size: int

    def apply(self, logits: torch.Tensor) -> None:
        if self.packed is None:
            return

        from sglang.kernels.ops.grammar.ergo_verify_mask import apply_sparse_mask

        assert logits.ndim == 2 and logits.shape == (self.rows, self.vocab_size)
        assert logits.device == self.packed.device
        apply_sparse_mask(logits, self.packed, self.width)


def _common_ids(grammars, vocab_size):
    if not grammars or type(grammars[0]) is not ErgoReasonerGrammarObject:
        return None

    first = grammars[0]
    excluded = first.think_excluded_token_ids
    end = first.think_end_ids
    if not excluded or len(end) != 1 or len(excluded) >= 4096:
        return None
    ids = (*excluded, *end)
    if len(set(ids)) != len(ids) or min(ids) < 0 or max(ids) >= vocab_size:
        return None

    # Avoid loading an optional backend for unrelated token filters.
    if getattr(first.token_filter_fn, "__module__", None) != (
        "sglang.srt.constrained.xgrammar_backend"
    ):
        return None
    from sglang.srt.constrained.xgrammar_backend import XGrammarGrammarBackend

    for g in grammars:
        if (
            type(g) is not ErgoReasonerGrammarObject
            or g.grammar is not None
            or g.reasoning_in_grammar
            or g.max_think_tokens >= 0
            or not g.enable_token_filter
            or g.token_filter_fn is not XGrammarGrammarBackend.set_token_filter
            or g.think_excluded_token_ids != excluded
            or g.think_end_ids != end
        ):
            return None
    return ids


def _deny_counts(grammars, tokens, ids, vocab_size):
    """Traverse each chain. Column zero is the committed root, never accepted.

    Blocked and out-of-range draft tokens prune the whole suffix, whose
    freshly allocated dense rows would still allow all tokens. Roll back
    one node at a time as in grammar_mask._traverse_tree_dfs.
    """
    excluded = frozenset(ids[:-1])
    end = ids[-1]
    n = len(excluded)
    width = len(tokens[0])
    counts = [0] * (len(tokens) * width)
    for row, (grammar, chain) in enumerate(zip(grammars, tokens)):
        count = accepted = 0
        try:
            for j in range(width):
                if j:
                    token = chain[j]
                    if token >= vocab_size or (
                        count and (token in excluded or (count > n and token == end))
                    ):
                        break
                    grammar.accept_token(token)
                    accepted += 1
                count = 0
                if grammar._is_thinking():
                    count = n + grammar._block_is_empty()
                counts[row * width + j] = count
        finally:
            for _ in range(accepted):
                grammar.rollback(1)
    return counts


def try_sparse_mask(grammars, draft_tokens_cpu, vocab_size, device):
    ids = _common_ids(grammars, vocab_size)
    if ids is None:
        return None
    if (
        draft_tokens_cpu.ndim != 2
        or draft_tokens_cpu.shape[0] != len(grammars)
        or draft_tokens_cpu.shape[1] == 0
        or draft_tokens_cpu.dtype not in (torch.int32, torch.int64)
    ):
        return None
    tokens = draft_tokens_cpu.tolist()
    if any(min(chain) < 0 for chain in tokens):
        return None

    # No fallback beyond this point: traversal touches the live grammar.
    counts = _deny_counts(grammars, tokens, ids, vocab_size)
    packed = None
    if any(counts):
        from sglang.srt.utils.device import async_h2d

        packed = async_h2d([*counts, *ids], dtype=torch.int32, device=device)
    return SparseErgoMask(packed, len(counts), len(ids), vocab_size)
