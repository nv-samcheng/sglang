# SPDX-License-Identifier: Apache-2.0
"""One-launch boundaries of an Ergo sequence-parallel extend
(SGLANG_OPT_ERGO_PREFILL_STRICT_NORMS), bit-identical to the chain they replace.

The MoE boundary keeps every rounding of `ErgoMoEFeedForward.moe_output` followed
by `ergo_norm_residual_norm`: the shared expert's norm rounded to BF16, an FP32
sum with the routed output (inline `add.rn.f32`, so the compiler cannot lower it
to a packed BF16 add), and that sum rounded to BF16 before the blend.

The vector loads, stores and the square-sum tree follow the SM103 kernels of
ergo_norm_residual.py. Only immutable weights load before the PDL wait.
"""

import functools

import torch
import triton
import triton.language as tl


@functools.cache
def _sm103(device) -> bool:
    return torch.cuda.get_device_capability(device) == (10, 3)


def _pdl_kwargs() -> dict:
    from sglang.kernels.ops.layernorm import fused_rmsnorm

    return fused_rmsnorm._pdl_kwargs()


@triton.jit
def _vec8(base):
    # One transaction per aligned group, one scalar address per asm invocation.
    addr = (base + tl.arange(0, 1024) * 8).to(tl.int64)
    a, b, c, d, e, f, g, h = tl.inline_asm_elementwise(
        "ld.global.v8.f32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
        constraints="=f,=f,=f,=f,=f,=f,=f,=f,l",
        dtype=(
            tl.float32,
            tl.float32,
            tl.float32,
            tl.float32,
            tl.float32,
            tl.float32,
            tl.float32,
            tl.float32,
        ),
        is_pure=False,
        pack=1,
        args=[addr],
    )
    ae, bf, cg, dh = tl.join(a, e), tl.join(b, f), tl.join(c, g), tl.join(d, h)
    aceg, bdfh = tl.join(ae, cg), tl.join(bf, dh)
    return tl.reshape(tl.join(aceg, bdfh), (8192,))


@triton.jit
def _store8(base, v):
    addr = (base + tl.arange(0, 1024) * 8).to(tl.int64)
    ac, bd = tl.split(tl.reshape(v, (1024, 2, 2, 2)))
    ae, cg = tl.split(ac)
    bf, dh = tl.split(bd)
    a, e = tl.split(ae)
    b, f = tl.split(bf)
    c, g = tl.split(cg)
    d, h = tl.split(dh)
    tl.inline_asm_elementwise(
        "st.global.v8.f32 [$1], {$2, $3, $4, $5, $6, $7, $8, $9}; mov.b32 $0, 0;",
        constraints="=r,l,f,f,f,f,f,f,f,f",
        dtype=tl.int32,
        is_pure=False,
        pack=1,
        args=[addr, a, b, c, d, e, f, g, h],
    )


# Match the original SM103 FP32 square-sum tree. Each thread owns eight
# columns. Pair 0 with 2, 1 with 3, 4 with 6 and 5 with 7. Round the second
# square before the fused multiply-add. A plain sum(y*y) can compile to
# different contractions after vectorized loads and change the BF16 result.
@triton.jit
def _norm_sumsq2(y):
    x, z = tl.split(tl.permute(tl.reshape(y, (2048, 2, 2)), (0, 2, 1)))
    pair = tl.fma(x, x, z * z)
    return tl.sum(tl.reshape(pair, (4096,)), axis=0)


@triton.jit
def _ergo_norm_residual_norm_early_kernel(
    ro,
    no,
    bp,
    rp,
    bw,
    bc,
    rc,
    nw,
    eps: tl.constexpr,
    H: tl.constexpr,
    B: tl.constexpr,
    USE_PDL: tl.constexpr = False,
    PDL_EARLY_TRIGGER: tl.constexpr = False,
):
    o = tl.arange(0, B)
    m = o < H
    bwv = _vec8(bw)
    if USE_PDL:
        # launch_pdl (SGLANG_OPT_ERGO_TRITON_PDL): all activation reads after the wait
        tl.extra.cuda.gdc_wait()
        if PDL_EARLY_TRIGGER:
            tl.extra.cuda.gdc_launch_dependents()
    row = tl.program_id(0).to(tl.int64) * H
    br = tl.load(bp + row + o, mask=m, other=0.0).to(tl.float32)
    bn = br * tl.rsqrt(_norm_sumsq2(br) / H + eps) * bwv
    bcv = _vec8(bc)
    rcv = _vec8(rc)
    res = bcv * bn + rcv * _vec8(rp + row)
    _store8(ro + row, res)
    nwv = _vec8(nw)
    nxt = res * tl.rsqrt(_norm_sumsq2(res) / H + eps) * nwv
    tl.store(no + row + o, nxt, mask=m)


@triton.jit
def _ergo_sp_vector_pre_kernel(
    ro,
    no,
    shp,
    rtp,
    rp,
    sw,
    bw,
    bc,
    rc,
    nw,
    eps: tl.constexpr,
    H: tl.constexpr,
    B: tl.constexpr,
    USE_PDL: tl.constexpr = False,
    PDL_EARLY_TRIGGER: tl.constexpr = False,
):
    o = tl.arange(0, B)
    m = o < H
    swv = _vec8(sw).to(tl.float32)
    if USE_PDL:
        # launch_pdl (SGLANG_OPT_ERGO_TRITON_PDL): all activation reads after the wait
        tl.extra.cuda.gdc_wait()
        if PDL_EARLY_TRIGGER:
            tl.extra.cuda.gdc_launch_dependents()
    row = tl.program_id(0).to(tl.int64) * H
    sh_ = tl.load(shp + row + o, mask=m, other=0.0)
    sh = sh_.to(tl.float32)
    rms = tl.sqrt(tl.sum(sh * sh, axis=0) / H + eps)
    sh = (sh / rms * swv).to(sh_.dtype).to(tl.float32)
    rt = tl.load(rtp + row + o, mask=m, other=0.0).to(tl.float32)
    # Preserve explicit SP FP32 addition and BF16 round before the blend.
    total = tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, $2;",
        constraints="=f,f,f",
        args=[rt, sh],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    br = total.to(sh_.dtype).to(tl.float32)
    bwv = _vec8(bw)
    bn = br * tl.rsqrt(_norm_sumsq2(br) / H + eps) * bwv
    bcv = _vec8(bc)
    rcv = _vec8(rc)
    res = bcv * bn + rcv * _vec8(rp + row)
    _store8(ro + row, res)
    nwv = _vec8(nw)
    nxt = res * tl.rsqrt(_norm_sumsq2(res) / H + eps) * nwv
    tl.store(no + row + o, nxt, mask=m)


def _ready(x, residual, weights, eps) -> bool:
    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.dim() == 2
        and x.shape[1] == 8192
        and x.shape[0] > 0
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
        and residual.shape == x.shape
        and eps == 1e-12
        and _sm103(x.device)
        and all(t.shape == (8192,) for t in weights)
        and all(
            t.dtype == torch.float32
            and t.device == x.device
            and t.is_contiguous()
            and t.data_ptr() % 32 == 0
            for t in (residual, *weights)
        )
    )


def _launch(kernel, x, residual, inputs, weights, eps):
    pdl = _pdl_kwargs()
    if not (
        pdl.get("USE_PDL") and pdl.get("PDL_EARLY_TRIGGER") and pdl.get("launch_pdl")
    ):
        return None
    r_out, n_in = torch.empty_like(residual), torch.empty_like(x)
    if r_out.data_ptr() % 32 or n_in.data_ptr() % 16:
        return None
    kernel[(x.shape[0],)](
        r_out,
        n_in,
        *inputs,
        residual,
        *weights,
        eps,
        8192,
        8192,
        num_warps=32,
        maxnreg=32,
        **pdl,
    )
    return r_out, n_in


def strict_blend(x, residual, bw, bc, rc, nw, *, eps):
    """`ergo_norm_residual_norm` with vector accesses, or None if unsupported."""
    w = (bw, bc, rc, nw)
    if not _ready(x, residual, w, eps):
        return None
    return _launch(_ergo_norm_residual_norm_early_kernel, x, residual, (x,), w, eps)


def strict_moe_blend(shared, routed, residual, sw, bw, bc, rc, nw, *, eps):
    """Shared norm, FP32 add with `routed` and the blend in one launch, or None
    if unsupported. `shared` is left unmodified."""
    w = (sw, bw, bc, rc, nw)
    if not (
        _ready(shared, residual, w, eps)
        and routed.dtype == shared.dtype
        and routed.device == shared.device
        and routed.shape == shared.shape
        and routed.is_contiguous()
        and routed.data_ptr() % 16 == 0
    ):
        return None
    return _launch(
        _ergo_sp_vector_pre_kernel, shared, residual, (shared, routed), w, eps
    )
