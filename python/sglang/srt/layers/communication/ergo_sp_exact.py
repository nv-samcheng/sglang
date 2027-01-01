# SPDX-License-Identifier: Apache-2.0
"""Bit-preserving rescheduling of Ergo's TP8 sequence-parallel extends on GB300.

Applies to passes of 2048 to 16384 tokens, the range checked bit for bit against
the stock path. Every other pass keeps the stock path.

SGLANG_OPT_ERGO_SP_EXACT_OVERLAP
    The TP-sharded shared expert and MegaMoE read the same rows and meet only at
    the MoE output. The routing front runs on a side stream beside the shared
    expert, and the shared expert's reduce-scatter runs on 10 CTAs beside
    MegaMoE, which leaves 12 SMs free. Kernels, operands and shapes are the stock
    ones; only the launch widths of the reduce-scatter and of MegaMoE change.
SGLANG_OPT_ERGO_SP_EXACT_QKV
    Project this rank's rows with the full wqkv weight and send each head group
    to its owner, in place of the hidden-wide all-gather. Every output stays one
    full-K sum. Holds 10 GiB of weights per GPU.
SGLANG_OPT_ERGO_SP_EXACT_UP
    The same for the shared expert's up projection. Holds 7.9 GiB per GPU.

Installed on the model's instances, so any loop that calls `seq_parallel_parts`
and `_project_qkv` gets it.
"""

from __future__ import annotations

import functools
import logging
import sys

import torch
import torch.nn.functional as F

from sglang.kernels.ops.activation.activation import relu2
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

W, H = 8, 8192
OVERLAP = envs.SGLANG_OPT_ERGO_SP_EXACT_OVERLAP.get()
QKV = envs.SGLANG_OPT_ERGO_SP_EXACT_QKV.get()
UP = envs.SGLANG_OPT_ERGO_SP_EXACT_UP.get()
ENABLED = bool(OVERLAP or QKV or UP)

# Pass sizes covered by the raw-bit checks.
LO, HI = 2048, 16384
# MegaMoE SMs beside the reduce-scatter, that reduce-scatter's launch, and the
# cycles it waits so that MegaMoE's dispatch goes first.
MOE_SMS, RS_CTAS, RS_THREADS, RS_DELAY = 140, 10, 1024, 100000
# MegaMoE buffers whose tile regimes were checked at MOE_SMS.
MOE_EXPERTS, MOE_CAPACITY = (256, 320), 3840

# Live switches, equal to the flags outside diagnostics.
ON = {"overlap": OVERLAP, "qkv": QKV, "up": UP}
# Diagnostic observer: AUDIT(kind, stock, ours) on the same inputs.
AUDIT = None
_st = None
_matmul = torch.backends.cuda.matmul


class _State:
    pass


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


class _Xchg:
    """Sends each column block of this rank's rows to the rank that owns it.

    Each projection has its own receive buffer. Its reader (attention, or the
    down projection) is always followed by a reduce-scatter before the buffer is
    written again, and that reduce-scatter's entry barrier shows that every rank
    has finished reading. So only the exit barrier of the stock exchange is kept.
    """

    def __init__(self, grp, max_tokens, width):
        from sglang.srt.layers.communication.ergo_sp_exchange import (
            ErgoSPExchange,
            _exchange,
        )

        self.k = _exchange
        self.b = ErgoSPExchange(grp.cpu_group, grp.device, max_tokens)
        self.width = width
        self.block = 1024 if width > 1024 else 512

    def push(self, x, rows_out, guard=False):
        b, rows, width = self.b, x.shape[0], self.width
        if guard:
            b.handle.barrier(channel=0)
        self.k[(rows * W,)](
            x.view(torch.int32),
            b.ptrs,
            b.rank,
            rows,
            rows_out,
            WORDS=width // 2,
            WORLD=W,
            QKV=True,
            BLOCK=self.block,
        )
        b.handle.barrier(channel=0)
        return b.storage[: rows_out * width].view(rows_out, width)


def _full(lin, grp):
    """All ranks' shards of a column-parallel weight, in rank order."""
    return grp.all_gather(lin.weight.data.contiguous(), dim=0).contiguous()


def _unsupported(model, moe):
    from sglang.kernels.arch import current_arch
    from sglang.srt.layers.communication import ergo_seq_parallel as sp
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    from sglang.srt.runtime_context import get_parallel

    p = get_parallel()
    if not model.seq_parallel or not moe:
        return "sequence-parallel extends"
    c = model.config
    lins = [m for l in model.layers for m in (l.attention.wqkv, l.attention.wo)]
    lins += [m for f in moe for m in (f.shared_up_proj, f.shared_down_proj)]
    need = {
        "TP8/EP8": p.tp_size == p.attn_tp_size == p.moe_ep_size == W,
        "SM103 with 152 SMs": current_arch().is_sm(10, 3)
        and torch.cuda.get_device_properties(
            p.attn_tp_group.device
        ).multi_processor_count
        == 152,
        "multimem collectives": sp.get_multimem_plane(c.hidden_size) is not None,
        "Ergo shapes": (
            c.hidden_size,
            c.num_attention_heads,
            c.num_key_value_heads,
            c.head_dim,
            c.shared_intermediate_size,
        )
        == (H, 64, 8, 128, H),
        "BF16": model.compute_dtype == torch.bfloat16,
        "MegaMoE": all(f.use_mega_moe and not f.allreduce_ep for f in moe),
        "a TP-sharded shared expert": all(
            f.shard_shared_expert and not f.sp_replicated_shared for f in moe
        ),
        "BF16 projections": all(
            isinstance(m.quant_method, UnquantizedLinearMethod)
            and m.bias is None
            and m.weight.dtype == torch.bfloat16
            for m in lins
        ),
        "SGLANG_ERGO_SP_ATTN_PEER_MIN_TOKENS=0": model.layers[0].attention.sp_peer
        is None,
    }
    return ", ".join(k for k, v in need.items() if not v) or None


def _overlap_unsupported(buf):
    from sglang.srt.distributed.device_communicators.pynccl_allocator import (
        is_symmetric_memory_enabled,
    )
    from sglang.srt.layers.moe.mega_moe import _mega_moe_max_num_sms

    if (_mega_moe_max_num_sms() or 0) < MOE_SMS:
        return f"MegaMoE has fewer than {MOE_SMS} SMs"
    if is_symmetric_memory_enabled():
        # As in ErgoMegaMoeSideRoute: TopK then allocates from the NCCL pool.
        return "symmetric memory allocator"
    if (
        buf.num_experts not in MOE_EXPERTS
        or buf.num_max_tokens_per_rank != MOE_CAPACITY
        or buf.num_topk != 8
    ):
        return f"unchecked MegaMoE buffer ({buf.num_experts} experts, {buf.num_max_tokens_per_rank} rows)"
    return None


@torch.no_grad()
def setup(lm):
    """Collective, after loading and before the KV cache is sized."""
    global _st
    if not ENABLED or _st is not None:
        return
    import deep_gemm

    from sglang.kernels.ops.communication import sp_collective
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
        raise ValueError(f"SGLANG_OPT_ERGO_SP_EXACT_* needs {why}")
    st = _State()
    st.mm, st.sp, st.K, st.dg, st.model, st.moe = (
        mm,
        sp,
        sp_collective,
        deep_gemm,
        model,
        moe,
    )
    st.grp = get_parallel().attn_tp_group
    st.dev = st.grp.device
    st.plane = sp.get_multimem_plane(H)
    st.buf = mm.get_ergo_mega_moe_buffer(moe[0])
    st.top = min(HI, st.plane.max_rows, st.buf.num_max_tokens_per_rank * W)
    st.side = torch.cuda.Stream(device=st.dev)
    st.rside = torch.cuda.Stream(device=st.dev)
    st.tun = sp_collective.Tuning(RS_CTAS, RS_THREADS)
    st.hits = {"overlap": 0, "qkv": 0, "up": 0}
    st.ok = {"overlap": bool(OVERLAP), "qkv": bool(QKV), "up": bool(UP)}
    if st.top < LO:
        st.ok = dict.fromkeys(st.ok, False)
    if st.ok["overlap"]:
        why = _overlap_unsupported(st.buf)
        if why:
            logger.warning("SGLANG_OPT_ERGO_SP_EXACT_OVERLAP not used: %s", why)
            st.ok["overlap"] = False
    torch.cuda.empty_cache()
    free0 = torch.cuda.mem_get_info()[0]
    if st.ok["qkv"]:
        st.xq = _Xchg(st.grp, st.top, 1280)
        for l in model.layers:
            l.attention.spx_qkv = _full(l.attention.wqkv, st.grp)
    if st.ok["up"]:
        st.xu = _Xchg(st.grp, st.top, 1024)
        for f in moe:
            f.spx_up = _full(f.shared_up_proj, st.grp)
    _st = st
    _selftest()
    if st.ok["overlap"]:
        _warm()
    torch.cuda.empty_cache()
    st.gib = (free0 - torch.cuda.mem_get_info()[0]) / 2**30
    if st.ok["qkv"]:
        for l in model.layers:
            a = l.attention
            a._project_qkv = functools.partial(_project_qkv, a, a._project_qkv)
    if st.ok["overlap"] or st.ok["up"]:
        for f in moe:
            f.spx_stock = f.seq_parallel_parts
            f.seq_parallel_parts = functools.partial(_parts, f)
    if st.grp.rank_in_group == 0:
        logger.info(
            "Ergo exact SP prefill on: overlap %s, qkv exchange %s, up exchange %s, "
            "%d-%d tokens, %.1f GiB",
            st.ok["overlap"],
            st.ok["qkv"],
            st.ok["up"],
            LO,
            st.top,
            st.gib,
        )


def _launch(f, y):
    st = _st
    prev = st.dg.get_num_sms()
    st.dg.set_num_sms(MOE_SMS)
    try:
        st.mm._launch(f, st.buf, y, broadcast_y=False)
    finally:
        st.dg.set_num_sms(prev)


def _warm():
    """Compile the rank-local MegaMoE kernels for MOE_SMS."""
    st = _st
    buf = st.buf
    keys = {}
    for r in range(LO // W, st.top // W + 1):
        keys.setdefault(st.mm._warm_up_key(st.dg, buf, r), r)
    buf.topk_idx.fill_(-1)
    buf.topk_weights.zero_()
    y = buf.gathered_y.new_empty((max(keys.values()), H))
    for r in keys.values():
        _launch(st.moe[0], y[:r])
    torch.cuda.synchronize()


def _selftest():
    """Spot-check the reshaped GEMMs and the exchanges against the stock gather
    and sharded GEMM. A projection that differs keeps the stock path."""
    st = _st
    st.selftest = {}
    if not (st.ok["qkv"] or st.ok["up"]):
        return
    g = torch.Generator(device=st.dev).manual_seed(59 + st.grp.rank_in_group)
    bad = {"qkv": 0, "up": 0}
    for n in sorted({m for m in (LO, 3001, 4096, 8192, 12001, st.top) if m <= st.top}):
        sp = st.sp.SeqShard(n, st.grp, hidden_size=H, multimem=st.plane)
        x = torch.randn(sp.rows, H, device=st.dev, generator=g).to(torch.bfloat16)
        x[sp.num_real_rows :] = 0
        full = sp.gather(x)
        if st.ok["qkv"]:
            a = st.model.layers[1].attention
            bad["qkv"] += _words(
                a.wqkv(full[:n])[0], st.xq.push(_linear(x, a.spx_qkv), n, True)
            )
        if st.ok["up"]:
            f = st.moe[0]
            ref = relu2(f.shared_up_proj(full)[0], fast_math=False)
            got = st.xu.push(
                relu2(_linear(x, f.spx_up), fast_math=False), sp.padded_tokens, True
            )
            bad["up"] += _words(ref, got)
    torch.cuda.synchronize()
    allb = st.grp.all_gather_object(bad)
    for k in bad:
        st.selftest[k] = sum(b[k] for b in allb)
        if st.selftest[k]:
            logger.warning(
                "Ergo exact SP prefill: %s exchange differs from stock in %d words; "
                "not used",
                k,
                st.selftest[k],
            )
            st.ok[k] = False
            owners = [l.attention for l in st.model.layers] if k == "qkv" else st.moe
            for o in owners:
                delattr(o, "spx_" + k)


def _serves(sp, x):
    return (
        LO <= sp.num_tokens <= _st.top
        and sp.multimem is not None
        and x.dtype == torch.bfloat16
    )


def _parts(f, x, sp):
    st = _st
    ov = ON["overlap"] and st.ok["overlap"]
    up = ON["up"] and st.ok["up"]
    if not (ov or up) or not _serves(sp, x):
        return f.spx_stock(x, sp)
    if ov:
        st.hits["overlap"] += 1
        main, side, rside = torch.cuda.current_stream(), st.side, st.rside
        rside.wait_stream(main)
        with torch.cuda.stream(rside):
            st.mm._route_into_buffer(
                f, st.buf, x[: sp.num_real_rows], num_token_non_padded=sp.live_rows
            )
        x.record_stream(rside)
    if up:
        st.hits["up"] += 1
        act = st.xu.push(relu2(_linear(x, f.spx_up), fast_math=False), sp.padded_tokens)
    else:
        act = relu2(f.shared_up_proj(sp.gather(x))[0], fast_math=False)
    if ov:
        pl = st.plane
        part = pl.partial_rows(sp.padded_tokens)
        f.shared_down_proj(act, skip_all_reduce=True, output_tensor=part)
        # Both outputs live on the main stream, which joins the side stream below.
        sh, routed = torch.empty_like(x), torch.empty_like(x)
        side.wait_stream(main)
        main.wait_stream(rside)
        _launch(f, routed)
        with torch.cuda.stream(side):
            torch.cuda._sleep(RS_DELAY)
            st.K.reduce_scatter_pull(
                W, part, sh, None, input_mc_ptr=pl.partial_mc, tuning=st.tun
            )
        main.wait_stream(side)
    else:
        sh = sp.row_parallel(f.shared_down_proj, act)
        routed = f._seq_parallel_routed(x, None, sp)
    if AUDIT is not None:
        ref = f.spx_stock(x, sp)
        AUDIT("shared", ref[0], sh)
        AUDIT("routed", ref[1], routed)
    return sh, routed


def _project_qkv(a, stock, x, sp, *rest):
    st = _st
    if sp is None or not ON["qkv"] or not _serves(sp, x):
        return stock(x, sp, *rest)
    st.hits["qkv"] += 1
    q = st.xq.push(_linear(x, a.spx_qkv), sp.num_tokens)
    if AUDIT is not None:
        AUDIT("qkv", stock(x, sp, *rest), q)
    return q


def install(E):
    if not ENABLED:
        return
    pre0 = E.ErgoForCausalLM.precompile_kernels_after_loading

    @functools.wraps(pre0)
    def pre(self):
        pre0(self)
        setup(self)

    E.ErgoForCausalLM.precompile_kernels_after_loading = pre
