# SPDX-License-Identifier: Apache-2.0
"""Fused bookkeeping kernels of the graphed Ergo DSpark verify tail
(srt/speculative/dspark_components/ergo_tail_graph.py).

Each kernel reproduces the stock sequence it replaces bit for bit:
- ``bonus_partials`` with ``finalize``: index_select of the simulated row, then
  argmax(probs / noise) with an IEEE division in torch.argmax's order.
- ``finalize``: the bonus gather, FinalizeAcceptLens, BuildOutTokens, the block
  accept lengths and the two FutureMap scatters.
- ``expand_rows``: repeat_interleave of per-request parameters.
- ``pack_aux``: the per-layer cast to BF16 and the concatenation.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

BONUS_TILE = 2048


@triton.jit
def _order_key(x):
    # torch.argmax order as an unsigned key: NaN above everything, both zeros equal.
    bits = x.to(tl.int32, bitcast=True)
    mag = bits & 0x7FFFFFFF
    key = tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    key = tl.where(mag == 0, 0, key)
    key = tl.where(mag > 0x7F800000, 0x7FFFFFFF, key)
    return (key ^ -2147483648).to(tl.uint32, bitcast=True)


@triton.jit
def _bonus_partials_kernel(
    probs,
    noise,
    sim_len,
    partials,
    ROWS: tl.constexpr,
    VOCAB: tl.constexpr,
    TILE: tl.constexpr,
):
    part = tl.program_id(0)
    req = tl.program_id(1).to(tl.int64)
    row = tl.load(sim_len).to(tl.int64)
    offs = part * TILE + tl.arange(0, TILE)
    x = tl.load(probs + (req * ROWS + row) * VOCAB + offs)
    q = tl.load(noise + req * VOCAB + offs)
    key = _order_key(tl.div_rn(x, q)).to(tl.uint64)
    # The lower index wins ties.
    inv = (0x7FFFFFFF - offs).to(tl.uint64)
    tl.store(partials + req * (VOCAB // TILE) + part, tl.max((key << 32) | inv, axis=0))


def bonus_parts(vocab: int) -> int:
    assert vocab % BONUS_TILE == 0
    return vocab // BONUS_TILE


def bonus_partials(probs, noise, sim_len, partials, rows: int):
    """Per-tile winners of argmax(probs[req, sim_len] / noise[req])."""
    bs, vocab = noise.shape
    _bonus_partials_kernel[(bonus_parts(vocab), bs)](
        probs, noise, sim_len, partials, rows, vocab, BONUS_TILE, num_warps=8
    )


class TailOutputs:
    """A ring of accept outputs; ``finalize`` writes slot ``counter`` and advances it.
    ``last`` holds the latest accept lengths for consumers in the same graph."""

    def __init__(self, ring: int, max_bs: int, width: int, device):
        self.ring, self.max_bs, self.width = ring, max_bs, width
        i64 = dict(dtype=torch.int64, device=device)
        i32 = dict(dtype=torch.int32, device=device)
        self.counter = torch.zeros((1,), **i32)
        self.bonus = torch.zeros((ring, max_bs), **i64)
        self.seq = torch.zeros((ring, max_bs), **i64)
        self.tokens = torch.zeros((ring, max_bs, width), **i64)
        self.correct = torch.zeros((ring, max_bs), **i32)
        self.accept = torch.zeros((ring, max_bs), **i32)
        self.block = torch.zeros((ring, max_bs), **i32)
        self.trim = torch.zeros((max_bs,), **i32)
        self.last = torch.zeros((max_bs,), **i32)


@triton.jit
def _finalize_kernel(
    candidates,
    prefix_lens,
    req_slots,
    correct_in,
    accept_index,
    predicts,
    sim_len,
    partials,
    counter,
    out_bonus,
    out_seq,
    out_tokens,
    out_correct,
    out_accept,
    out_block,
    out_last,
    relay_seq,
    relay_bonus,
    BS: tl.constexpr,
    W: tl.constexpr,
    MAXB: tl.constexpr,
    RING: tl.constexpr,
    SIM: tl.constexpr,
    PARTS: tl.constexpr,
    RELAY: tl.constexpr,
    KW: tl.constexpr,
    KB: tl.constexpr,
):
    slot = tl.load(counter)
    base = slot * MAXB
    req = tl.arange(0, KB)
    live = req < BS
    if SIM:
        correct = tl.zeros((KB,), tl.int32) + tl.load(sim_len).to(tl.int32)
        p = tl.load(
            partials + req[:, None] * PARTS + tl.arange(0, PARTS)[None, :],
            mask=live[:, None],
            other=0,
        )
        best = tl.max(p, axis=1)
        bonus = (0x7FFFFFFF - (best & 0x7FFFFFFF).to(tl.int32)).to(tl.int64)
    else:
        correct = tl.load(correct_in + req, mask=live, other=0).to(tl.int32)
        pos = tl.load(accept_index + req * W + correct, mask=live, other=0)
        bonus = tl.load(predicts + pos.to(tl.int64), mask=live, other=0).to(tl.int64)
    accept = correct + 1
    new_seq = tl.load(prefix_lens + req, mask=live, other=0).to(tl.int64) + accept.to(
        tl.int64
    )
    tl.store(out_correct + base + req, correct, mask=live)
    tl.store(out_accept + base + req, accept, mask=live)
    tl.store(out_block + base + req, accept, mask=live)
    tl.store(out_last + req, accept, mask=live)
    tl.store(out_bonus + base + req, bonus, mask=live)
    tl.store(out_seq + base + req, new_seq, mask=live)
    k = tl.arange(0, KW)[None, :]
    c = correct[:, None]
    draft = tl.load(
        candidates + req[:, None] * W + 1 + k,
        mask=live[:, None] & (k < W - 1),
        other=0,
    ).to(tl.int64)
    val = tl.where(k == c, bonus[:, None], tl.where(k < c, draft, 0))
    tl.store(
        out_tokens + (base + req)[:, None] * W + k, val, mask=live[:, None] & (k < W)
    )
    if RELAY:
        r = tl.load(req_slots + req, mask=live, other=0).to(tl.int64)
        tl.store(relay_seq + r, new_seq, mask=live)
        tl.store(relay_bonus + r, bonus, mask=live)
    tl.debug_barrier()
    tl.store(counter, (slot + 1) % RING)


def finalize(
    out: TailOutputs,
    *,
    candidates,
    prefix_lens,
    req_slots=None,
    correct=None,
    accept_index=None,
    predicts=None,
    sim_len=None,
    partials=None,
    relay_seq=None,
    relay_bonus=None,
):
    bs, w = candidates.shape
    sim = sim_len is not None
    relay = relay_seq is not None
    dummy = out.counter
    _finalize_kernel[(1,)](
        candidates,
        prefix_lens,
        req_slots if relay else dummy,
        dummy if sim else correct,
        dummy if sim else accept_index,
        dummy if sim else predicts,
        sim_len if sim else dummy,
        partials if sim else dummy,
        out.counter,
        out.bonus,
        out.seq,
        out.tokens,
        out.correct,
        out.accept,
        out.block,
        out.last,
        relay_seq if relay else dummy,
        relay_bonus if relay else dummy,
        BS=bs,
        W=w,
        MAXB=out.max_bs,
        RING=out.ring,
        SIM=sim,
        PARTS=partials.shape[1] if sim else 1,
        RELAY=relay,
        KW=triton.next_power_of_2(w),
        KB=max(2, triton.next_power_of_2(bs)),
        num_warps=4,
    )


@triton.jit
def _expand_rows_kernel(
    src0, src1, dst0, dst1, n, PER: tl.constexpr, BLOCK: tl.constexpr
):
    offs = tl.arange(0, BLOCK)
    m = offs < n
    tl.store(dst0 + offs, tl.load(src0 + offs // PER, mask=m, other=0.0), mask=m)
    tl.store(dst1 + offs, tl.load(src1 + offs // PER, mask=m, other=0.0), mask=m)


def expand_rows(src0, src1, dst0, dst1, per: int):
    """dst = repeat_interleave(src, per) for two FP32 vectors."""
    n = src0.numel() * per
    _expand_rows_kernel[(1,)](
        src0,
        src1,
        dst0,
        dst1,
        n,
        PER=per,
        BLOCK=max(16, triton.next_power_of_2(n)),
        num_warps=1,
    )


@triton.jit
def _pack_aux5_kernel(a0, a1, a2, a3, a4, out, H: tl.constexpr, BLOCK: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    j = tl.program_id(2)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    src = a0
    if j == 1:
        src = a1
    if j == 2:
        src = a2
    if j == 3:
        src = a3
    if j == 4:
        src = a4
    x = tl.load(src + t * H + offs)
    tl.store(out + t * (5 * H) + j * H + offs, x.to(tl.bfloat16))


def pack_aux(rows, out):
    """torch.cat([r.to(bfloat16) for r in rows], -1, out=out)."""
    n, h = rows[0].shape
    if (
        len(rows) == 5
        and h % 1024 == 0
        and all(r.is_contiguous() and r.dtype == rows[0].dtype for r in rows)
        and out.dtype == torch.bfloat16
    ):
        _pack_aux5_kernel[(n, h // 1024, 5)](*rows, out, H=h, BLOCK=1024, num_warps=4)
    else:
        for i, r in enumerate(rows):
            out[:, i * h : (i + 1) * h].copy_(r)
    return out


@triton.jit
def _widen_rows_kernel(
    src, temps, out, temps_out, V: tl.constexpr, PER: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(1).to(tl.int64)
    part = tl.program_id(0)
    offs = row * V + part * BLOCK + tl.arange(0, BLOCK)
    tl.store(out + offs, tl.load(src + offs).to(tl.float32))
    if part == 0:
        tl.store(temps_out + row, tl.load(temps + row // PER))


def widen_rows(src, temps, out, temps_out, per: int):
    """out.copy_(src) and expand_rows of `temps` in one launch."""
    rows, v = src.shape
    _widen_rows_kernel[(v // 4096, rows)](
        src, temps, out, temps_out, V=v, PER=per, BLOCK=4096, num_warps=8
    )
