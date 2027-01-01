# SPDX-License-Identifier: Apache-2.0
"""Lossless E4M3 HND page gather to unpadded BF16 NHD, SM103 causal context."""

from functools import lru_cache
from heapq import heapreplace

import torch
import triton
import triton.language as tl


@triton.jit
def _pages(
    src_k,
    src_v,
    dst_k,
    dst_v,
    table,
    cu,
    limit,
    s_page,
    s_head,
    s_row,
    stride,
    HEADS: tl.constexpr,
    NT: tl.constexpr,
):
    r = tl.program_id(0)
    j = tl.program_id(1)
    begin = tl.load(cu + r).to(tl.int64)
    end = tl.load(cu + r + 1).to(tl.int64)
    start = begin + j * 64
    if (start >= end) | (end > limit) | (begin < 0):
        return
    p = tl.load(table + r.to(tl.int64) * stride + j).to(tl.int64)
    d = tl.arange(0, 128)
    for h in tl.static_range(HEADS):
        for offset in tl.static_range(0, 64, NT):
            t = tl.arange(0, NT).to(tl.int64) + offset
            src = p * s_page + h * s_head + t[:, None] * s_row + d[None, :]
            dst = ((start + t[:, None]) * HEADS + h) * 128 + d[None, :]
            k = tl.load(src_k + src)
            v = tl.load(src_v + src)
            mask = (start + t[:, None]) < end
            tl.store(dst_k + dst, k.to(tl.bfloat16), mask=mask)
            tl.store(dst_v + dst, v.to(tl.bfloat16), mask=mask)


def flat(k, v, tab, cu, lens):
    assert k.dtype == v.dtype == torch.float8_e4m3fn and k.shape == v.shape
    assert k.stride() == v.stride() and k.stride(-1) == 1
    assert k.size(1) in (1, 2) and k.shape[2:] == (64, 128)
    assert tab.dtype == cu.dtype == torch.int32 and tab.stride(1) == cu.stride(0) == 1
    assert cu.numel() == len(lens) + 1 and tab.size(0) == len(lens)
    heads = k.size(1)
    total = sum(lens)
    pages = (max(lens) + 63) // 64
    assert total > 0 and pages <= tab.size(1)
    result = tuple(
        torch.empty((total, heads, 128), device=k.device, dtype=torch.bfloat16)
        for _ in range(2)
    )
    _pages[(len(lens), pages)](
        k,
        v,
        *result,
        tab,
        cu,
        total,
        *k.stride()[:3],
        tab.stride(0),
        heads,
        32,
        num_warps=4,
    )
    return result


@lru_cache(maxsize=128)
def _pick_splits(policy, queries, lengths, kv_heads):
    # Reuse the host decision over the global layers of this prefill.
    total_q = sum(queries)
    # One 256-row causal tile per head and CTA, longest first for each request.
    # The stop for each tile includes all visible prefix rows. Work is split
    # along K in blocks of 128. Grouping 8 heads leaves 19 lanes on 152 SMs.
    blocks = []
    for q, end in zip(queries, lengths):
        for i in range((q - 1) // 256, -1, -1):
            stop = end - q + min(q, (i + 1) * 256)
            blocks.extend([(stop + 127) // 128] * kv_heads)
    uniform = len(queries) == 1 and lengths[0] >= 16 * total_q

    def cost(s):
        if uniform:
            span = ((len(blocks) * s + 18) // 19) * ((blocks[0] + s - 1) // s)
        else:
            lanes = [0] * 19
            work = [(b + s - 1) // s for b in blocks]
            for _ in range(s):
                for k in work:
                    heapreplace(lanes, lanes[0] + k)
            span = max(lanes)
        # Penalize the extra launch and FP32 partial output traffic in
        # equivalent K rows. Use integer fifths to keep tie breaks stable.
        return span * 640 + (15000 + total_q * kv_heads * s if s > 1 else 0)

    # Bound the FP32 split output to 65,536 x 8 x 128 words per rank.
    limit = min(policy, 65536 // total_q)
    return min(range(1, limit + 1), key=cost)


def try_causal_context(
    q,
    kv_cache,
    table,
    out,
    cu_q,
    cu_k,
    queries,
    prefixes,
    lengths,
    bmm1_scale,
    bmm2_scale,
    policy,
):
    """Try one unpadded group. Return None for a normal FlashInfer fallback."""
    if (
        lengths is None
        or queries is None
        or prefixes is None
        or not 1 <= len(lengths) <= 8
        or len(queries) != len(lengths)
        or len(prefixes) != len(lengths)
        or not 256 <= q.size(0) <= 16384
        or q.ndim != 3
        or q.dtype != torch.bfloat16
        or not q.is_cuda
        or not q.is_contiguous()
        or q.requires_grad
        or not isinstance(bmm1_scale, float)
        or not isinstance(bmm2_scale, float)
        or policy not in (4, 8)
    ):
        return None
    k, v = kv_cache
    batch = len(lengths)
    total = sum(lengths)
    if (
        total > 1048576
        or sum(queries) != q.size(0)
        or min(queries) < 2
        or min(prefixes) < 0
        or any(p + n != s for p, n, s in zip(prefixes, queries, lengths))
        or k.ndim != 4
        or k.shape != v.shape
        or k.stride() != v.stride()
        or k.shape[2:] != (64, 128)
        or k.size(1) != 1
        or k.stride(-1) != 1
        or k.dtype != v.dtype
        or k.dtype != torch.float8_e4m3fn
        or q.shape[1:] != (8 * k.size(1), 128)
        or table is None
        or table.ndim != 2
        or table.size(0) != batch
        or table.size(1) < (max(lengths) + 63) // 64
        or table.stride(1) != 1
        or table.dtype != torch.int32
        or any(
            t is None
            or t.shape != (batch + 1,)
            or not t.is_contiguous()
            or t.dtype != torch.int32
            for t in (cu_q, cu_k)
        )
        or any(t.device != q.device for t in (k, v, table, cu_q, cu_k))
        or (
            out is not None
            and (
                out.dtype != q.dtype
                or out.shape != q.shape
                or not out.is_contiguous()
                or out.device != q.device
                or out.requires_grad
            )
        )
    ):
        return None
    from sglang.kernels.ops.attention.flash_attn.cute.interface import (
        _flash_attn_fwd,
        _get_device_arch,
    )

    if _get_device_arch() != 103:
        return None
    splits = _pick_splits(policy, tuple(queries), tuple(lengths), k.size(1))
    shape = (batch, k.size(1))
    one = torch.ones(shape, device=q.device, dtype=torch.float32)
    scale = torch.full(shape, bmm2_scale, device=q.device, dtype=torch.float32)
    key, value = flat(k, v, table, cu_k, lengths)
    y, _ = _flash_attn_fwd(
        q,
        key,
        value,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        max_seqlen_q=max(queries),
        max_seqlen_k=max(lengths),
        softmax_scale=bmm1_scale,
        causal=True,
        out=out,
        q_descale=one,
        k_descale=one,
        v_descale=scale,
        pack_gqa=False,
        num_splits=splits,
        _bf16_context_descale=True,
    )
    return y
