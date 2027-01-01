# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2027 NVIDIA CORPORATION & AFFILIATES.
"""Ergo local target verification with four query heads per program.

Decode graph replay stages positions before the model runs. The scale weights and
the rotary table are read-only. Only these inputs can be read before the QKV
projection completes. The cache location is read after the acquire.
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.layernorm.fused_qk_rope_kv_rows import (
    _norm_rope_tile,
    _tree_sum_128,
)
from sglang.kernels.ops.layernorm.fused_rmsnorm import _pdl_kwargs


@triton.jit
def _normalize_and_rotate(x, w, c, s, eps: tl.constexpr, H: tl.constexpr):
    rms = tl.sqrt(_tree_sum_128(x * x, H) / 128 + eps)
    cos = tl.broadcast_to(c[None, :], [H, 64])
    sin = tl.broadcast_to(s[None, :], [H, 64])
    return _norm_rope_tile(x, w, cos, sin, rms, H, True)


@triton.jit
def _swa_verify_qk_kernel(
    q,
    k,
    v,
    qkv,
    qw,
    kw,
    cs,
    pos,
    slots,
    EPS: tl.constexpr,
    USE_PDL: tl.constexpr = False,
    PDL_EARLY_TRIGGER: tl.constexpr = False,
):
    # Two 4-head Q programs and one joint K/V program per token.
    pid = tl.program_id(0)
    token = pid // 3
    local = pid % 3
    d = tl.arange(0, 128)
    row = qkv + token * 1280
    if local == 2:
        w = tl.load(kw + d).to(tl.float32)
    else:
        w = tl.load(qw + d).to(tl.float32)
    off = tl.load(pos + token).to(tl.int64) * 128 + tl.arange(0, 64)
    c = tl.load(cs + off)
    s = tl.load(cs + off + 64)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        if PDL_EARLY_TRIGGER:
            tl.extra.cuda.gdc_launch_dependents()
    if local == 2:
        loc = tl.load(slots + token).to(tl.int64)
        a = tl.load(row + 1024 + d).to(tl.float32)
        b = tl.load(row + 1152 + d)
        kn = _normalize_and_rotate(a[None, :], w, c, s, EPS, 1)
        tl.store(k + loc * 128 + d, tl.reshape(kn, [128]).to(tl.bfloat16))
        tl.store(v + loc * 128 + d, b)
    else:
        j = local * 512 + tl.arange(0, 4)[:, None] * 128 + d[None, :]
        x = tl.load(row + j).to(tl.float32)
        out = _normalize_and_rotate(x, w, c, s, EPS, 4)
        tl.store(q + token * 1024 + j, out.to(tl.bfloat16))


@triton.jit(do_not_specialize=["n"])
def _swa_verify_qk_packed(
    q,
    k,
    v,
    qkv,
    qw,
    kw,
    cs,
    pos,
    slots,
    n,
    H: tl.constexpr,
    EPS: tl.constexpr,
    USE_PDL: tl.constexpr,
    PDL_EARLY_TRIGGER: tl.constexpr,
):
    pid = tl.program_id(0)
    groups: tl.constexpr = 8 // H
    d = tl.arange(0, 128)
    if pid < n * groups:
        token = pid // groups
        w = tl.load(qw + d)
        off = tl.load(pos + token).to(tl.int64) * 128 + tl.arange(0, 64)
        c = tl.load(cs + off)
        s = tl.load(cs + off + 64)
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
            if PDL_EARLY_TRIGGER:
                tl.extra.cuda.gdc_launch_dependents()
        cols = ((pid % groups) * H + tl.arange(0, H))[:, None] * 128 + d[None, :]
        a = tl.load(qkv + token * 1280 + cols).to(tl.float32)
        out = _normalize_and_rotate(a, w, c, s, EPS, H)
        tl.store(q + token * 1024 + cols, out.to(tl.bfloat16))
    else:
        kv_w = tl.load(kw + d)
        tokens = (pid - n * groups) * 4 + tl.arange(0, 4)
        valid = tokens < n
        starts = tl.load(pos + tokens, valid, other=0).to(tl.int64) * 128
        kv_off = starts[:, None] + tl.arange(0, 64)[None, :]
        kv_c = tl.load(cs + kv_off)
        kv_s = tl.load(cs + kv_off + 64)
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
            if PDL_EARLY_TRIGGER:
                tl.extra.cuda.gdc_launch_dependents()
        loc = tl.load(slots + tokens, valid, other=0).to(tl.int64)
        offset = tokens[:, None] * 1280 + d[None, :]
        kv_a = tl.load(qkv + offset + 1024, valid[:, None], other=0.0).to(tl.float32)
        b = tl.load(qkv + offset + 1152, valid[:, None], other=0.0)
        rms = tl.sqrt(_tree_sum_128(kv_a * kv_a, 4) / 128 + EPS)
        kn = _norm_rope_tile(kv_a, kv_w, kv_c, kv_s, rms, 4, True)
        kv_out = loc[:, None] * 128 + d[None, :]
        tl.store(k + kv_out, kn.to(tl.bfloat16), valid[:, None])
        tl.store(v + kv_out, b, valid[:, None])


def try_swa_verify_qk(
    qkv,
    q_weight,
    k_weight,
    eps,
    *,
    k_cache,
    v_cache,
    cache_loc,
    positions,
    cos_sin_cache,
    pack_kv=False,
):
    """Return a BF16 query and scatter K/V, or return None before any write."""
    n = qkv.shape[0]
    if not (
        (
            ((128 <= n <= 1024 and n % 8 == 0) or (432 <= n <= 864 and n % 9 == 0))
            if pack_kv
            else ((24 <= n <= 512 and n % 8 == 0) or (21 <= n <= 56 and n % 7 == 0))
        )
        and qkv.shape == (n, 1280)
        and qkv.is_cuda
        and qkv.dtype == k_cache.dtype == v_cache.dtype == torch.bfloat16
        and k_cache.shape == v_cache.shape
        and k_cache.ndim == 2
        and k_cache.shape[1] == 128
        and positions is not None
        and positions.shape == cache_loc.shape == (n,)
        and positions.dtype == cache_loc.dtype == torch.int64
        and q_weight.shape == k_weight.shape == (128,)
        and q_weight.dtype == k_weight.dtype == cos_sin_cache.dtype == torch.float32
        and cos_sin_cache.ndim == 2
        and cos_sin_cache.size(1) == 128
        and all(
            t.device == qkv.device and t.is_contiguous()
            for t in (
                qkv,
                q_weight,
                k_weight,
                positions,
                cos_sin_cache,
                k_cache,
                v_cache,
                cache_loc,
            )
        )
    ):
        return None
    flags = _pdl_kwargs()
    if not flags.get("USE_PDL"):
        return None
    out = qkv.new_empty((n, 1024))
    if pack_kv:
        # Two query CTAs per token and one KV CTA per four tokens.
        _swa_verify_qk_packed[(2 * n + triton.cdiv(n, 4),)](
            out,
            k_cache,
            v_cache,
            qkv,
            q_weight,
            k_weight,
            cos_sin_cache,
            positions,
            cache_loc,
            n,
            H=4,
            EPS=eps,
            num_warps=4,
            **flags,
        )
        return out
    _swa_verify_qk_kernel[(n * 3,)](
        out,
        k_cache,
        v_cache,
        qkv,
        q_weight,
        k_weight,
        cos_sin_cache,
        positions,
        cache_loc,
        EPS=eps,
        num_warps=4,
        **flags,
    )
    return out
