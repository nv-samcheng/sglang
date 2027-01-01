# SPDX-License-Identifier: Apache-2.0
"""One-launch Ergo boundaries on local rows, bit-identical to the unfused sequence-parallel chain (explicit FP32
routed + shared add between the two BF16 roundings)."""
import torch
import triton
import triton.language as tl

from sglang.kernels.ops.layernorm.fused_rmsnorm import _pdl_kwargs


# The v8 path keeps one aligned vector per thread. Only immutable weights
# can load before the PDL wait. The explicit square pairs preserve the
# stock FP32 FMA tree. SP retains both BF16 rounds around the FP32 add.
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


def supported(eps, device, weights):
    pdl = _pdl_kwargs()
    return bool(
        eps == 1e-12
        and torch.cuda.get_device_capability(device) == (10, 3)
        and pdl.get("USE_PDL") and pdl.get("PDL_EARLY_TRIGGER") and pdl.get("launch_pdl")
        and all(w.shape == (8192,) and w.dtype == torch.float32 and w.is_contiguous() and w.data_ptr() % 32 == 0
                for w in weights)
    )


class Launcher:
    """Relaunches one compiled Triton kernel without its JIT dispatch. Every operand must keep the dtype and
    16-byte alignment of the first launch, and runtime integers must be `do_not_specialize`."""

    def __init__(self, kernel, consts, **opts):
        self.kernel, self.kw, self.opts = kernel, dict(consts), opts
        self.consts = tuple(self.kw.values())
        self.fast = None
        self.tried = False

    def __call__(self, grid, *args):
        f = self.fast
        if f is not None:
            run, fn, meta, stream, dev = f
            run(grid, 1, 1, stream(dev), fn, meta, None, None, None, *args, *self.consts)
            return
        k = self.kernel[(grid,)](*args, **self.kw, **self.opts)
        if not self.tried:
            self.tried = True
            try:
                from triton.runtime import driver

                # The launcher takes every parameter, constexprs included (Triton >= 3.3).
                names = list(self.kernel.arg_names)
                if len(k.src.signature) == len(names) and names[len(args):] == list(self.kw):
                    d = driver.active
                    self.keep = k
                    self.fast = (k.run, k.function, k.packed_metadata, d.get_current_stream, d.get_current_device())
            except (AttributeError, TypeError, ImportError):
                self.fast = None

    def disable(self):
        self.fast, self.tried = None, True


_L = {}


def _launcher(kernel, eps, kw):
    key = (id(kernel), eps)
    if key not in _L:
        _L[key] = Launcher(kernel, dict(eps=eps, H=8192, B=8192, USE_PDL=kw["USE_PDL"],
                                        PDL_EARLY_TRIGGER=kw["PDL_EARLY_TRIGGER"]),
                           num_warps=32, maxnreg=32, launch_pdl=kw["launch_pdl"])
    return _L[key]


def slow():
    for l in _L.values():
        l.disable()


def blend(x, res, bw, bc, rc, nw, eps, kw):
    r_out, n_in = torch.empty_like(res), torch.empty_like(x)
    _launcher(_ergo_norm_residual_norm_early_kernel, eps, kw)(x.shape[0], r_out, n_in, x, res, bw, bc, rc, nw)
    return r_out, n_in


def moe_blend(sh, routed, res, sw, bw, bc, rc, nw, eps, kw):
    r_out, n_in = torch.empty_like(res), torch.empty_like(sh)
    _launcher(_ergo_sp_vector_pre_kernel, eps, kw)(sh.shape[0], r_out, n_in, sh, routed, res, sw, bw, bc, rc, nw)
    return r_out, n_in
