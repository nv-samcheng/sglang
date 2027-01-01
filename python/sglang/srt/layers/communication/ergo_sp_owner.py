# SPDX-License-Identifier: Apache-2.0
"""Bit-preserving owner-side row-parallel projections for Ergo's TP8
sequence-parallel extends on GB300.

Stock computes one [tokens, 8192] BF16 partial per rank from that rank's 1024
input columns and reduce-scatters the eight partials with multimem.ld_reduce.
Here the rank that owns a row computes all eight partials of it, with the same
K = 1024 products, and sums them with a replica of the multimem arithmetic
(kernels/jit/csrc/distributed/ergo_sp_owner.cuh). Total FLOPs are unchanged.

SGLANG_OPT_ERGO_SP_OWNER_WO
    Send attention outputs to the row owners in place of the Wo reduce-scatter.
    Holds 8 GiB of weights per GPU.
SGLANG_OPT_ERGO_SP_OWNER_DOWN
    Run the whole shared expert on this rank's rows: the full up projection,
    then the eight down partials. Holds 7.9 GiB per GPU, plus 7.9 GiB for the up
    weight unless SGLANG_OPT_ERGO_SP_EXACT_UP already holds it.

Applies to passes of 2048 to 16384 tokens. A startup check compares the replica
with the multimem reduce-scatter and both paths with stock; on any difference
every rank keeps the stock path.
"""

from __future__ import annotations

import functools
import logging
import sys

import torch
import torch.nn.functional as F

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.activation.activation import relu2
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

W, H, K = 8, 8192, 1024
WO = envs.SGLANG_OPT_ERGO_SP_OWNER_WO.get()
DOWN = envs.SGLANG_OPT_ERGO_SP_OWNER_DOWN.get()
ENABLED = bool(WO or DOWN)

# Pass sizes covered by the raw-bit checks.
LO, HI = 2048, 16384

# Live switches and the sum mode, fixed outside diagnostics.
ON = {"wo": bool(WO), "down": bool(DOWN)}
MODE = 0
# Diagnostic observer: AUDIT(kind, stock, ours) on the same inputs.
AUDIT = None
_st = None
_matmul = torch.backends.cuda.matmul


class _State:
    pass


@cache_once
def _kern():
    return load_jit(
        "ergo_sp_owner",
        cuda_files=["distributed/ergo_sp_owner.cuh"],
        cuda_wrappers=[(n, f"ergo_sp_owner::Kern::{n}") for n in ("sum", "xchg")],
    )


def _words(a, b):
    return int(
        (a.contiguous().view(torch.int16) != b.contiguous().view(torch.int16)).sum()
    )


def _linear(x, w):
    old = _matmul.allow_bf16_reduced_precision_reduction
    if not old:
        return F.linear(x, w)
    _matmul.allow_bf16_reduced_precision_reduction = False
    try:
        return F.linear(x, w)
    finally:
        _matmul.allow_bf16_reduced_precision_reduction = old


def reduce(part, mode=None):
    """[8, rows, 8192] partials -> [rows, 8192], as multimem.ld_reduce sums them."""
    out = part.new_empty(part.shape[1:])
    _st.k.sum(part, out, _st.queue, MODE if mode is None else mode)
    return out


def project(x, w):
    """x [8, rows, 1024], w [8, 8192, 1024] -> this rank's rows of the TP sum."""
    return reduce(torch.bmm(x, w.transpose(1, 2)))


class _Xchg:
    """Sends each owner's rows to that owner. Layers alternate between two
    receive buffers, and a cross-rank step (MegaMoE or a reduce-scatter) always
    separates two uses in the model, so only the closing barrier is needed."""

    def __init__(self, grp, max_tokens):
        import torch.distributed as dist
        import torch.distributed._symmetric_memory as symm_mem

        self.rank = grp.rank_in_group
        self.half = -(-max_tokens // W) * W * K // 8  # 16-byte vectors
        n = self.half * 16
        self.mem = symm_mem.empty((n + 64,), dtype=torch.bfloat16, device=grp.device)
        self.mem.zero_()
        self.h = symm_mem.rendezvous(self.mem, group=grp.cpu_group)
        ptrs = [int(p) for p in self.h.buffer_ptrs]
        if len(ptrs) != W or not all(p and p % 64 == 0 for p in ptrs):
            raise RuntimeError("Invalid or misaligned TP8 symmetric buffer")
        self.ptrs = torch.tensor(ptrs, dtype=torch.int64, device=grp.device)
        self.epoch = torch.zeros(1, dtype=torch.int32, device=grp.device)
        self.buf = [self.mem[: n // 2], self.mem[n // 2 : n]]
        torch.cuda.synchronize()
        dist.barrier(group=grp.cpu_group)

    def push(self, x, rows, slot, guard=False):
        x = x.reshape(-1, K)
        if not x.is_contiguous() or x.data_ptr() % 16:
            x = x.clone(memory_format=torch.contiguous_format)
        _st.k.xchg(
            x, self.ptrs, self.epoch, self.half, slot, self.rank, rows, int(guard)
        )
        return self.buf[slot][: W * rows * K].view(W, rows, K)


def _stack(lin, grp):
    """All ranks' shards of a row-parallel weight, [8, 8192, 1024]."""
    return (
        grp.all_gather(lin.weight.data.contiguous(), dim=0).contiguous().view(W, H, K)
    )


def _unsupported(model, moe):
    from sglang.kernels.arch import current_arch
    from sglang.srt.layers.communication import ergo_seq_parallel as sp
    from sglang.srt.layers.quantization import unquant
    from sglang.srt.runtime_context import get_parallel

    p = get_parallel()
    if not model.seq_parallel or not moe:
        return "sequence-parallel extends"
    lins = [l.attention.wo for l in model.layers]
    lins += [m for f in moe for m in (f.shared_up_proj, f.shared_down_proj)]
    downs = [l.attention.wo for l in model.layers] + [f.shared_down_proj for f in moe]
    cublas = not any(
        (unquant._enable_bf16_splitk_gemm and unquant.use_bf16_splitk_gemm(m, H, K))
        or (
            unquant._use_cutedsl_bf16_gemm is not None
            and unquant._use_cutedsl_bf16_gemm(m, H, K)
        )
        for m in range(LO, HI + 1)
    )
    need = {
        "TP8/EP8": p.tp_size == p.attn_tp_size == p.moe_ep_size == W,
        "SM103": current_arch().is_sm(10, 3),
        "multimem collectives": sp.get_multimem_plane(H) is not None,
        "BF16": model.compute_dtype == torch.bfloat16,
        "MegaMoE": all(f.use_mega_moe and not f.allreduce_ep for f in moe),
        "a TP-sharded shared expert": all(
            f.shard_shared_expert and not f.sp_replicated_shared for f in moe
        ),
        "BF16 projections": all(
            isinstance(m.quant_method, unquant.UnquantizedLinearMethod)
            and m.bias is None
            and m.weight.dtype == torch.bfloat16
            for m in lins
        ),
        "Ergo shapes": all(tuple(m.weight.shape) == (H, K) for m in downs)
        and all(tuple(f.shared_up_proj.weight.shape) == (K, H) for f in moe),
        "cuBLAS for the K=1024 projections": cublas,
        "an even layer count": len(model.layers) % 2 == 0,
        "SGLANG_ERGO_SP_ATTN_PEER_MIN_TOKENS=0": model.layers[0].attention.sp_peer
        is None,
    }
    return ", ".join(k for k, v in need.items() if not v) or None


@torch.no_grad()
def setup(lm):
    """Collective, after loading and before the KV cache is sized."""
    global _st
    if not ENABLED or _st is not None:
        return
    from sglang.srt.layers.communication import ergo_seq_parallel as sp
    from sglang.srt.layers.moe import ergo_mega_moe as mm
    from sglang.srt.runtime_context import get_parallel

    E = sys.modules["sglang.srt.models.ergo"]
    model = lm.model
    moe = [
        l.feed_forward
        for l in model.layers
        if isinstance(l.feed_forward, E.ErgoMoEFeedForward)
    ]
    why = _unsupported(model, moe)
    if why:
        raise ValueError(f"SGLANG_OPT_ERGO_SP_OWNER_* needs {why}")
    st = _State()
    st.mm, st.sp, st.model, st.moe = mm, sp, model, moe
    st.grp = get_parallel().attn_tp_group
    st.dev = st.grp.device
    st.plane = sp.get_multimem_plane(H)
    st.buf = mm.get_ergo_mega_moe_buffer(moe[0])
    st.top = min(HI, st.plane.max_rows, st.buf.num_max_tokens_per_rank * W)
    st.hits = {"wo": 0, "down": 0}
    st.ok = {"wo": bool(WO), "down": bool(DOWN)}
    st.selftest, st.gib = {}, 0.0
    _st = st
    if st.top < LO:
        st.ok = dict.fromkeys(st.ok, False)
        return
    torch.cuda.empty_cache()
    free0 = torch.cuda.mem_get_info()[0]
    st.k = _kern()
    rows = -(-st.top // W)
    st.queue = torch.zeros(rows * H // 4 + 2, dtype=torch.int32, device=st.dev)
    from sglang.srt.distributed.device_communicators.pynccl_allocator import (
        is_symmetric_memory_enabled,
    )

    # As in ErgoMegaMoeSideRoute: no side-stream routing under that allocator.
    st.rside = (
        None if is_symmetric_memory_enabled() else torch.cuda.Stream(device=st.dev)
    )
    if st.ok["wo"]:
        st.x = _Xchg(st.grp, st.top)
        for l in model.layers:
            l.attention.spo_wo = _stack(l.attention.wo, st.grp)
    if st.ok["down"]:
        for f in moe:
            up = getattr(f, "spx_up", None)
            if up is None:
                up = st.grp.all_gather(f.shared_up_proj.weight.data.contiguous(), dim=0)
            f.spo_up = up.contiguous()
            f.spo_down = _stack(f.shared_down_proj, st.grp)
    _selftest()
    torch.cuda.empty_cache()
    st.gib = (free0 - torch.cuda.mem_get_info()[0]) / 2**30
    if st.ok["wo"]:
        for i, l in enumerate(model.layers):
            a = l.attention
            a.spo_slot = i % 2
            a.spo_stock = a._project_out
            a._project_out = functools.partial(_project_out, a)
    if st.ok["down"]:
        for f in moe:
            f.spo_prev = f.seq_parallel_parts
            f.spo_stock = functools.partial(type(f).seq_parallel_parts, f)
            f.seq_parallel_parts = functools.partial(_parts, f)
    if st.grp.rank_in_group == 0:
        logger.info(
            "Ergo owner-side SP projections on: wo %s, down %s, %d-%d tokens, %.1f GiB",
            st.ok["wo"],
            st.ok["down"],
            LO,
            st.top,
            st.gib,
        )


def _probe_partials(n, dev):
    """[8, n] BF16 operands, the same on every rank: ordinary sums, sums inexact
    in FP32, cancellation, threshold-dense wide sums, zeros and subnormals."""
    g = torch.Generator(device=dev).manual_seed(6363)

    def ri(lo, hi, *s):
        return torch.randint(lo, hi, s, generator=g, device=dev, dtype=torch.int32)

    def wide(m, spread, base=127):
        e = (base + ri(-spread, spread + 1, W, m)).clamp(0, 254)
        return (ri(0, 2, W, m) << 15) | (e << 7) | ri(0, 128, W, m)

    m = n // 8
    gauss = torch.randn((W, 2 * m), generator=g, device=dev).to(torch.bfloat16)
    parts = [gauss.view(torch.int16).to(torch.int32) & 0xFFFF]
    parts += [wide(m, 8), wide(m, 14), wide(m, 24)]
    c = wide(m, 6, 100)
    big = ((127 + ri(-20, 20, m)) << 7) | ri(0, 128, m)
    c[0], c[1] = big, big | 0x8000
    parts.append(c)
    z = wide(m, 4)
    z = torch.where(ri(0, 3, W, m) > 0, ri(0, 2, W, m) << 15, z)
    z[:, : m // 4] = 0x8000
    parts += [z, wide(m, 4, 2)]
    w = torch.cat(parts, 1)
    return ((w + 32768) % 65536 - 32768).to(torch.int16).view(torch.bfloat16)


def _selftest():
    st = _st
    rank = st.grp.rank_in_group
    bad = {"sum": 0, "wo": 0, "down": 0}
    # The replica against the multimem reduce-scatter itself.
    rows = 256
    x = _probe_partials(W * rows * H, st.dev)
    part = st.plane.partial_rows(W * rows)
    part.copy_(x[rank].view(W * rows, H))
    ref = st.plane.reduce_scatter(part)
    mine = x.view(W, W, rows, H)[:, rank].contiguous()
    bad["sum"] = _words(ref, reduce(mine, 0)) + _words(ref, reduce(mine, 1))
    del x, mine, ref

    g = torch.Generator(device=st.dev).manual_seed(63 + rank)
    for n in sorted({m for m in (LO, 3001, 4096, 8192, 12001, st.top) if m <= st.top}):
        sp = st.sp.SeqShard(n, st.grp, hidden_size=H, multimem=st.plane)
        if st.ok["wo"]:
            a = st.model.layers[1].attention
            o = torch.randn(n, K, device=st.dev, generator=g).to(torch.bfloat16)
            ref = sp.row_parallel(a.wo, o)
            bad["wo"] += _words(ref, project(st.x.push(o, sp.rows, 0, True), a.spo_wo))
        if st.ok["down"]:
            f = st.moe[0]
            h = torch.randn(sp.rows, H, device=st.dev, generator=g).to(torch.bfloat16)
            h[sp.num_real_rows :] = 0
            act = relu2(f.shared_up_proj(sp.gather(h))[0], fast_math=False)
            ref = sp.row_parallel(f.shared_down_proj, act)
            bad["down"] += _words(ref, _shared(f, h))
    torch.cuda.synchronize()
    allb = st.grp.all_gather_object(bad)
    st.selftest = {k: sum(b[k] for b in allb) for k in bad}
    for k in ("wo", "down"):
        d = st.selftest[k] + st.selftest["sum"]
        if st.ok[k] and d:
            logger.warning(
                "Ergo owner-side SP projections: %s differs from stock in %d words; "
                "not used",
                k,
                d,
            )
            st.ok[k] = False
            if k == "wo":
                for l in st.model.layers:
                    del l.attention.spo_wo
            else:
                for f in st.moe:
                    del f.spo_up, f.spo_down


def _serves(sp, x):
    return (
        sp is not None
        and LO <= sp.num_tokens <= _st.top
        and sp.multimem is not None
        and x.dtype == torch.bfloat16
    )


def _shared(f, x):
    act = relu2(_linear(x, f.spo_up), fast_math=False)
    return project(act.view(-1, W, K).transpose(0, 1), f.spo_down)


def _project_out(a, out, sp, *rest):
    if not ON["wo"] or not _serves(sp, out):
        return a.spo_stock(out, sp, *rest)
    st = _st
    st.hits["wo"] += 1
    y = project(st.x.push(out, sp.rows, a.spo_slot), a.spo_wo)
    if AUDIT is not None:
        AUDIT("wo", a.spo_stock(out, sp, *rest), y)
    return y


def _parts(f, x, sp):
    if not ON["down"] or not _serves(sp, x):
        return f.spo_prev(x, sp)
    st = _st
    st.hits["down"] += 1
    if st.rside is None:
        sh, routed = _shared(f, x), f._seq_parallel_routed(x, None, sp)
        return _audit(f, x, sp, sh, routed)
    main, rside = torch.cuda.current_stream(), st.rside
    rside.wait_stream(main)
    with torch.cuda.stream(rside):
        st.mm._route_into_buffer(
            f, st.buf, x[: sp.num_real_rows], num_token_non_padded=sp.live_rows
        )
    x.record_stream(rside)
    sh = _shared(f, x)
    routed = torch.empty_like(x)
    main.wait_stream(rside)
    st.mm._launch(f, st.buf, routed, broadcast_y=False)
    return _audit(f, x, sp, sh, routed)


def _audit(f, x, sp, sh, routed):
    if AUDIT is not None:
        ref = f.spo_stock(x, sp)
        AUDIT("down", ref[0], sh)
        AUDIT("routed_d", ref[1], routed)
    return sh, routed


def install(E):
    if not ENABLED:
        return
    pre0 = E.ErgoForCausalLM.precompile_kernels_after_loading

    @functools.wraps(pre0)
    def pre(self):
        pre0(self)
        setup(self)

    E.ErgoForCausalLM.precompile_kernels_after_loading = pre
