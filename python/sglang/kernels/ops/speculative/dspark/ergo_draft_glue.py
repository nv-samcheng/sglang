"""SGLANG_OPT_ERGO_DRAFT: small fused kernels around the DSpark Markov walk.
Same values as the torch and Triton ops they replace."""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.speculative.dspark import markov_sample as ms

_NO_INDEX = tl.constexpr(2147483647)


@triton.jit
def _params_kernel(V, VF, SLOTS, FORCE, T, G, ST, N, KOFF, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < N
    s = tl.load(SLOTS + i, m, 0).to(tl.int64)
    force = tl.load(FORCE) != 0
    t = tl.load(VF + s, m, 1.0)
    k = tl.load(V + KOFF + s, m, 1)
    t = tl.where(t < 1e-5, 1e-5, t)  # torch.clamp keeps NaN
    t = tl.where(force, 1.0, t)
    g = (k <= 1) | force
    tl.store(T + i, t, m)
    tl.store(G + i, g.to(tl.int8), m)
    tl.store(ST + i, tl.where(g, 0.0, t), m)


def draft_params(table, slots, force, out):
    """resolve_draft_params_by_slot in one launch."""
    n = slots.shape[0]
    v = table.values
    _params_kernel[(triton.cdiv(n, 128),)](
        v, v.view(torch.float32), slots, force.view(torch.int8),
        out.temperatures, out.greedy_mask.view(torch.int8), out.step_temperatures,
        n, table.TOP_K * v.stride(0), 128, num_warps=4,
    )  # fmt: skip


@triton.jit
def _gather_kernel(IDS, STRIDE, W1, OUT, VOCAB: tl.constexpr, RANK: tl.constexpr):
    row = tl.program_id(0)
    tok = tl.load(IDS + row * STRIDE).to(tl.int64)
    tok = tl.minimum(tl.maximum(tok, 0), VOCAB - 1)
    k = tl.arange(0, RANK)
    tl.store(OUT + row * RANK + k, tl.load(W1 + tok * RANK + k))


@triton.jit
def _finish_kernel(
    P, OUT, OFFSET, W1, LATENT, BS, GAMMA, COL,
    PARTS: tl.constexpr, WORLD: tl.constexpr, BLOCK: tl.constexpr,
    VOCAB: tl.constexpr, RANK: tl.constexpr, CARRY: tl.constexpr,
):  # fmt: skip
    # Selection as _markov_sample_finish_kernel.
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    valid = i < PARTS * WORLD
    rank, part = i // PARTS, i % PARTS
    offset = ((rank * BS + row) * PARTS + part) * 2
    value = tl.load(P + offset, valid, -float("inf"))
    idx = tl.load(P + offset + 1, valid, 0).to(tl.int32, bitcast=True)
    idx &= _NO_INDEX
    valid &= idx != _NO_INDEX
    nan = valid & (value != value)
    has_nan = tl.sum(nan.to(tl.int32), 0) > 0
    maximum = tl.max(tl.where(valid & ~nan, value, -float("inf")), 0)
    wins = tl.where(has_nan, nan, valid & (value == maximum))
    result = tl.min(tl.where(wins, idx, _NO_INDEX), 0)
    tl.store(OUT + row * GAMMA + COL, result.to(tl.int64))
    if CARRY:
        k = tl.arange(0, RANK)
        src = tl.minimum(result, VOCAB - 1).to(tl.int64) * RANK + k
        tl.store(LATENT + row * RANK + k, tl.load(W1 + src))
    else:
        if row == 0:
            tl.store(OFFSET + row, tl.load(OFFSET + row) + 1)


def markov_walk(base, w1, w2, anchor, temps, key, offset, shard_logits, vocab_start, gather, tokens):
    """The vocab-parallel walk of draft_markov_block: same F.linear, candidate kernel and
    exchange. The finish kernel also loads the next w1 row and writes `tokens` [bs, gamma]."""
    bs, gamma, width = base.shape
    vocab, rank = w1.shape
    lat = [w1.new_empty((bs, rank)), w1.new_empty((bs, rank))]
    _gather_kernel[(bs,)](anchor, anchor.stride(0), w1, lat[0], vocab, rank, num_warps=1)
    for step in range(gamma):
        bias = torch.nn.functional.linear(lat[step & 1], w2)
        partial = ms._launch_partial(
            base[:, step], bias, width=width, store=shard_logits[:, step],
            temperatures=temps, key=key, offset=offset, step=step,
            step_dtype=torch.bfloat16, has_sampled_rows=None, vocab_start=vocab_start,
        )  # fmt: skip
        got = gather(partial)
        parts, world = got.shape[1] // 2, got.shape[0] // bs
        _finish_kernel[(bs,)](
            got, tokens, offset, w1, lat[(step + 1) & 1], bs, gamma, step,
            parts, world, triton.next_power_of_2(parts * world), vocab, rank,
            step + 1 < gamma, num_warps=4,
        )  # fmt: skip
    return tokens
