# SPDX-License-Identifier: Apache-2.0
"""Bit-exact row-sharded Ergo target verify on attention TP8 with MegaMoE.

With SGLANG_OPT_ERGO_XSP_MIN_TOKENS > 0, captured decode / target-verify passes of that many rows or more (a
multiple of 8, at most 512 or 1024 with XSP_WIDE) keep each token's FP32 residual stream and norms on one rank
only. Rank r owns rows [r * R, (r + 1) * R), R = T / 8, the slice it already routes for MegaMoE.

Every value keeps the bits of the replicated path of the same T:
  - dense leading layers and the first norm run the stock code on all rows;
  - each boundary reproduces the stock all-reduce and norm arithmetic of that T (ergo_xsp.cuh);
  - routing is the stock `_route_into_buffer` on the same rows. When the server enables
    SGLANG_OPT_ERGO_MEGA_MOE_FUSED_GATE, its fused gate and pre-dispatch kernel also serves more than 8 rows per
    rank, on the logits of the server's own router;
  - MegaMoE keeps the server's flags, writes this rank's rows only and leaves 16-24 SMs to the shared expert.
    Where an output-split expert runtime is installed and serves the pass, it replaces that launch;
  - the shared expert runs the stock GEMMs, or the same split-K kernel with other tile sizes and the same K split;
  - gathers and aux stores are plain copies.
The first (warmup) pass of each row count compares the boundaries and the shared expert with the stock path on
raw bits. A row count that differs stays on the replicated path.
"""

from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from functools import partial

import torch
import torch.distributed as dist

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.environ import envs
from sglang.srt.layers.communication import ergo_xsp_replicas as _xrep
from sglang.srt.layers.communication import ergo_xsp_wide as _wide

logger = logging.getLogger(__name__)

W, H = 8, 8192
ROW = H * 2
WIDE_ENABLED = envs.SGLANG_OPT_ERGO_XSP_WIDE.get()
LO, HI = 24, _wide.HI if WIDE_ENABLED else _wide.BASE_HI
FUSED, TRITON = 0, 1
INLINE, PUSHED, PRE = 0, 1, 2
_ENV = "SGLANG_OPT_ERGO_XSP_"
MIN_TOKENS = envs.SGLANG_OPT_ERGO_XSP_MIN_TOKENS.get()
MAX_TOKENS = envs.SGLANG_OPT_ERGO_XSP_MAX_TOKENS.get()

# Schedule. The served schedule is fixed below; other values are reachable only through DIAG (test harnesses).
# -1 / 0 marked auto follow the row count.
#   over    0 shared expert before MegaMoE; 1 beside it in a green context; 2 beside it on a plain stream
#           (-1 auto: 1 up to 128 rows, 2 above)
#   g       SMs left to the shared expert under `over` (0 auto)
#   slack   SMs neither side claims under `over` (negative: fewer SMs reserved than `g`)
#   fork    1 start the shared branch after routing, 0 before it
#   late    1 enqueue the shared branch after MegaMoE, 0 before it
#   tile    1 larger tiles (same K split) for the shared expert's split-K GEMMs under `over`
#   pre     CTAs of the side-stream reduce + shared norm (0 off, -1 auto)
#   pgreen  1 run that kernel in the green context too
#   c, c2   CTAs per row of the attention / MoE boundary
#   bar     2 closes a gather in a trailing one-CTA kernel, 1 inside the boundary kernel
#   early   start routing before the attention gather's barrier
#   bc      1 keep MegaMoE's broadcast launch and read this rank's rows of it (-1 auto)
#   gate    0 the server's routing; 1 V3 fused gate + token-major router; 2 also the fused gate above 8 rows per rank;
#           3 only the fused gate above 8 rows per rank, with the server's router
#           (-1 auto: 3 under `over` when the server enables SGLANG_OPT_ERGO_MEGA_MOE_FUSED_GATE, else 0)
#   ctas, delay  push kernel without `pre`
#   upmain  1 under `over`, run the shared up GEMM on the main stream beside routing and only the down GEMM beside MegaMoE
#   prio    priority of the plain side stream under over=2
#   xsx     1 use the installed output-split expert runtime where it serves the pass
#   xfront  1 start its input exchange right after routing, 0 just before its expert kernel
DEFAULT = dict(
    over=-1,
    g=0,
    slack=0,
    fork=0,
    late=1,
    tile=1,
    pre=-1,
    pgreen=0,
    c=4,
    c2=0,
    bar=2,
    early=1,
    flags=0,
    bc=-1,
    gate=-1,
    ctas=0,
    delay=20,
    side=1,
    xsx=1,
    xfront=1,
    upmain=0,
    prio=0,
)
# The one setting a serving config may change (SGLANG_OPT_ERGO_XSP_CFG, a JSON object): {"xsx": 0} keeps MegaMoE
# inside this path. `flags` selects negative controls and is always 0 outside diagnostics.
SERVABLE = ("xsx",)
_USER = json.loads(envs.SGLANG_OPT_ERGO_XSP_CFG.get() or "{}")
if set(_USER) - set(SERVABLE) or _USER.get("xsx", 1) not in (0, 1):
    raise ValueError(f"{_ENV}CFG accepts only xsx 0|1, got {_USER}")
DEFAULT.update(_USER)

# Diagnostic hooks only: DIAG has `configs()` and `active()`; TAP(name, lid, tensor) sees intermediates.
DIAG = None
TAP = None
_state = None


@cache_once
def _mod():
    ns = "host::distributed::push::ergo_xsp_"
    return load_jit(
        "ergo_xsp",
        cuda_files=["distributed/fused_all_reduce/push/ergo_xsp.cuh"],
        cuda_wrappers=[(n, ns + n) for n in ("push", "boundary", "fence", "prenorm")],
    )


def requested():
    return MIN_TOKENS > 0


def _all_cfgs():
    return [DEFAULT] + (
        [{**DEFAULT, **c} for c in DIAG.configs()] if DIAG is not None else []
    )


def _auto_g(n):
    return 16 if n <= 256 else 24


def _auto_over(n):
    return 1 if n <= 128 else 2


def _resolve(cfg, n):
    if WIDE_ENABLED:
        return _wide.resolve(cfg, n, _resolve_base)
    return _resolve_base(cfg, n)


def _resolve_base(cfg, n):
    st = _state
    cfg = {**DEFAULT, **cfg}
    if DIAG is None:
        cfg["flags"] = 0
    if cfg["bc"] < 0:
        cfg["bc"] = 0
    if not cfg["c2"]:
        cfg["c2"] = cfg["c"]
    if cfg["over"] < 0:
        cfg["over"] = _auto_over(n)
    if cfg["gate"] < 0:
        cfg["gate"] = (
            3 if cfg["over"] and envs.SGLANG_OPT_ERGO_MEGA_MOE_FUSED_GATE.get() else 0
        )
    if cfg["over"]:
        cfg["g"] = cfg["g"] or _auto_g(n)
        # A green context and MegaMoE must not claim the same SMs: oversubscribing them hung in capture.
        slack = max(cfg["slack"], 0) if cfg["over"] == 1 else cfg["slack"]
        cfg["sms"] = min(st.total_sms, st.total_sms - cfg["g"] - slack) // 2 * 2
        if cfg["pre"] < 0:
            cfg["pre"] = min(cfg["g"], 12)
        cfg["ctas"] = cfg["ctas"] or 8
    else:
        cfg.update(sms=0, tile=0, g=0, pre=max(cfg["pre"], 0), ctas=cfg["ctas"] or 2)
    return cfg


def _capturing():
    from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode

    return get_is_capture_mode()


def _dp_agrees(fb, n):
    """Under attention DP every EP rank must take the same path. Reads only state equal on all ranks."""
    topo = _state.dp
    if topo is None:
        return True
    counts = getattr(fb, "global_num_tokens_cpu", None)
    return (
        counts is not None
        and len(counts) == topo.num_ranks // W
        and all(int(c) == n for c in counts)
        and not getattr(fb, "is_extend_in_batch", False)
        and not getattr(fb, "dp_spec_prefill_coordination_applied", False)
        and getattr(fb, "num_token_non_padded", None) is not None
        and bool(getattr(fb, "attn_tp_sequence_sharded", False))
    )


def config(model, fb, n):
    """The settings for this pass, or None for the replicated path. The same on every rank."""
    st = _state
    if st is None or not (
        fb.forward_mode.is_decode() or fb.forward_mode.is_target_verify()
    ):
        return None
    if (
        n % W
        or n < LO
        or n > st.max_tokens
        or not _capturing()
        or not _dp_agrees(fb, n)
    ):
        return None
    if DIAG is not None:
        cfg = DIAG.active()
        if cfg is None:
            return None
    else:
        if n < MIN_TOKENS:
            return None
        cfg = {}
    return plan(model, fb, n, cfg)


# Beside the output-split experts of two attention-DP groups, 40-64 rows run the shared expert on a plain stream
# with 12 SMs left free. There the green context slows both sides more than it saves.
SPLIT_PLAIN = (40, 64, 12)


def _split_schedule(n, fb, cfg):
    st = _state
    lo, hi, g = SPLIT_PLAIN
    if (
        st.dp is None
        or st.split is None
        or not lo <= n <= hi
        or cfg.get("over", -1) >= 0
        or cfg.get("g", 0)
        or _split_experts(n, fb, {**DEFAULT, **cfg}) is None
    ):
        return cfg
    return {**cfg, "over": 2, "g": g}


def plan(model, fb, n, cfg):
    """Resolved settings for n rows after the first-use checks, or None."""
    st = _state
    cfg = _resolve(_split_schedule(n, fb, cfg), n)
    key = (n, cfg["c"], cfg["c2"])
    mode = st.modes.get(key)
    if mode is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        mode = st.modes[key] = _check_shape(model, fb, n, cfg)
    if mode is False:
        return None
    cfg["am"], cfg["mm"] = mode
    if cfg["over"]:
        key = (n, cfg["over"], cfg["g"], cfg["tile"])
        ok = st.gemm_ok.get(key)
        if ok is None:
            if torch.cuda.is_current_stream_capturing():
                return None
            ok = st.gemm_ok[key] = _check_gemm(n, cfg)
        if not ok:
            cfg = {
                **_resolve({**cfg, "over": 0, "pre": -1, "ctas": 0}, n),
                "am": mode[0],
                "mm": mode[1],
            }
    if cfg["am"] == _wide.MC:
        return _wide.plan(st, n, cfg)
    return cfg


# ------------------------------------------------------------------ state
class _State:
    def __init__(self, max_tokens, n_aux=8):
        from sglang.kernels.ops.communication.all_reduce import (
            Communicator,
            PullPlane,
            PushPlane,
        )
        from sglang.srt.distributed.device_communicators.symm_workspace import (
            SymmetricBuffer,
        )
        from sglang.srt.runtime_context import get_parallel

        p = get_parallel()
        grp = p.attn_tp_group
        self.rank, self.grp, self.world = grp.rank_in_group, grp, p.tp_group.cpu_group
        self.dev = torch.device("cuda", torch.cuda.current_device())
        self.max_tokens = max_tokens
        slot = (max_tokens // W) * ROW
        push_b = 2 * W * slot
        self.region = max_tokens * ROW
        self.n_aux = n_aux
        # two alternating layer buffers, the hidden output, the aux outputs
        pull_b = self.region * (3 + n_aux)
        nsem = 8
        self.nbytes = push_b + pull_b + nsem * 128
        self.buf = SymmetricBuffer(grp.cpu_group, grp.device, self.nbytes)
        mc = self.buf.multicast_ptr
        if not mc:
            raise RuntimeError(
                f"{_ENV}MIN_TOKENS needs a multicast mapping on the attention TP group"
            )
        s = self.buf.slabs
        self.epoch = torch.zeros(1, dtype=torch.int64, device=self.dev)
        self.arrive = torch.zeros(32, dtype=torch.int32, device=self.dev)
        push = PushPlane(
            self.rank,
            W,
            workspaces=[x[:push_b].view(2 * W, slot) for x in s],
            counter=self.epoch,
            default_blocks=152,
            mc_workspace=mc,
        )
        pull = PullPlane(
            self.rank,
            W,
            workspaces=[x[push_b : push_b + pull_b] for x in s],
            semaphores=[x[push_b + pull_b :].view(nsem, 128) for x in s],
            mc_workspace=mc + push_b,
            mc_semaphore=mc + push_b + pull_b,
            default_blocks=nsem,
        )
        self.comm = Communicator(push=push, pull=pull)
        self.pull = s[self.rank][push_b : push_b + pull_b].view(torch.bfloat16)
        self.side = torch.cuda.Stream(device=self.dev)
        self.side2 = torch.cuda.Stream(device=self.dev)
        self.mod = _mod()
        self.total_sms = torch.cuda.get_device_properties(
            self.dev
        ).multi_processor_count
        self.green, self.prio = {}, {}
        self.modes, self.gemm_ok, self.report, self.probed = {}, {}, [], set()

    def view(self, off, rows, width=H):
        o = off // 2
        return self.pull[o : o + rows * width].view(rows, width)

    def total(self, v):
        t = torch.tensor([int(v)], dtype=torch.int64)
        dist.all_reduce(t, group=self.world)
        return int(t)

    def fence(self):
        self.mod.fence(self.comm, self.arrive)

    def rnd(self, seed, *shape, dt=torch.bfloat16):
        gen = torch.Generator(device=self.dev).manual_seed(seed)
        return torch.randn(*shape, generator=gen, device=self.dev).to(dt)


def _green(g):
    st = _state
    if g not in st.green:
        from torch.cuda.green_contexts import GreenContext

        ctx = GreenContext(num_sms=g, device_id=st.dev.index)
        st.green[g] = (ctx, ctx.Stream())
    return st.green[g][1]


def _auto_max_tokens():
    from sglang.srt.runtime_context import get_exec, get_schedule, get_spec

    gc = get_exec().graph.cuda_graph_config
    dec = gc.decode if gc is not None else None
    bs = max(
        [(dec.max_bs or 0) if dec else 0, get_schedule().max_running_requests or 0]
        + list((dec.bs or []) if dec else [])
    )
    return min(max(bs * (get_spec().speculative_num_draft_tokens or 1), 128), HI)


def setup(model):
    """Collective; runs after loading and before the KV cache is sized."""
    global _state
    if not requested() or _state is not None:
        return
    from sglang.kernels.arch import current_arch
    from sglang.srt.distributed.device_communicators.pynccl_allocator import (
        is_symmetric_memory_enabled,
    )
    from sglang.srt.layers.dp_attention import (
        is_dp_attention_enabled,
        require_gathered_buffer,
    )
    from sglang.srt.layers.moe import ergo_mega_moe as mm
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    from sglang.srt.models import ergo as E
    from sglang.srt.runtime_context import get_parallel

    p = get_parallel()
    dp = mm._DP
    kinds = [isinstance(l.feed_forward, E.ErgoMoEFeedForward) for l in model.layers]
    first = kinds.index(True) if True in kinds else len(kinds)
    moe = [l.feed_forward for l in model.layers[first:]] if all(kinds[first:]) else []
    need = {
        "TP8 / EP8, or attention DP over TP8 groups": (
            (dp is not None and dp.attn_tp == W)
            if is_dp_attention_enabled()
            else p.tp_size == p.attn_tp_size == p.moe_ep_size == W
            and not require_gathered_buffer()
        ),
        "an SM103 GPU": current_arch().is_sm(10, 3),
        "hidden size 8192 in BF16": model.config.hidden_size == H
        and model.compute_dtype == torch.bfloat16,
        "DeepGEMM MegaMoE layers after the dense ones": bool(moe)
        and all(
            f.use_mega_moe and not f.allreduce_ep and f.persistent_experts is None
            for f in moe
        ),
        "TP-sharded BF16 shared experts": all(
            f.shard_shared_expert
            and isinstance(f.shared_down_proj.quant_method, UnquantizedLinearMethod)
            and f.shared_up_proj.weight.dtype == torch.bfloat16
            for f in moe
        ),
        "the fused boundaries of the tp8c14/c24/c36 templates": (
            E._AR_NORM_FUSION
            and model.ar_norm_lease is not None
            and model.shared_split_ok
            and E._FUSE_FFN_OUT_NORMS
            and E._ar_norm_cluster(H) == 8
            and not E._PE8_MEGA
        ),
        "SGLANG_OPT_ERGO_MEGA_MOE_ROUTE_SIDE_STREAM": envs.SGLANG_OPT_ERGO_MEGA_MOE_ROUTE_SIDE_STREAM.get(),
        "no NCCL symmetric memory": not is_symmetric_memory_enabled(),
        "no expert replicas, or EP8 replicas with the route exchange": (
            not any(f.replica_plan is not None for f in moe)
            or _xrep.supported(mm, moe, dp)
        ),
    }
    missing = [k for k, ok in need.items() if not ok]
    if missing:
        raise ValueError(f"{_ENV}MIN_TOKENS needs " + ", ".join(missing))
    st = _State(min(MAX_TOKENS or _auto_max_tokens(), HI) // W * W)
    st.dp, st.first, st.E, st.mm, st.model = dp, first, E, mm, model
    st.moe = moe
    st.ep_rank = p.moe_ep_rank
    st.ep = p.moe_ep_size
    st.green_ok = True
    split = E._xsx if dp is not None else E._xsx8
    st.split = split if split.ENABLED else None
    _state = st
    sizes = sorted(
        {
            c["g"] or _auto_g(n)
            for c in _all_cfgs()
            for n in (LO, 128, st.max_tokens)
            if (c["over"] if c["over"] >= 0 else _auto_over(n)) == 1
        }
    )
    try:
        for g in sizes:
            _green(g)
    except Exception as e:  # noqa: BLE001
        logger.warning("Ergo exact SP verify: no green context (%s)", e)
        st.green_ok = False
    st.green_ok = st.total(not st.green_ok) == 0
    logger.info(
        "Ergo exact SP verify on: tokens %d-%d, %.0f MiB, green %s, cfg %s",
        max(MIN_TOKENS, LO),
        st.max_tokens,
        st.nbytes / 2**20,
        sizes if st.green_ok else "off",
        _USER,
    )
    st.wide = _wide.setup(st) if st.max_tokens > _wide.BASE_HI else None
    _xrep.setup(st)


# ------------------------------------------------------------------ kernels
def _boundary(
    arith,
    source,
    c,
    src,
    routed,
    sw,
    res,
    bn,
    blend,
    nn_,
    nxt,
    off,
    bar,
    flags=0,
    aux=(0, 0, 0),
    raw=None,
):
    st = _state
    if arith == _wide.MC:
        return _wide.boundary(
            st, src, routed, sw, res, bn, blend, nn_, nxt, off, bar, flags, aux, raw
        )
    out = torch.empty_like(res)
    st.mod.boundary(
        st.comm,
        arith,
        source,
        c,
        src,
        routed,
        sw,
        res,
        bn.weight,
        blend.branch_coefficient,
        blend.residual_coefficient,
        nn_.weight,
        out,
        nxt,
        raw,
        float(bn.eps),
        st.arrive,
        off,
        bar,
        flags,
        *aux,
    )
    return out


def _send(sh, sw, eps, R, cfg, delay, raw=None):
    st = _state
    if cfg["mm"] == _wide.MC:
        return _wide.send(st, sh, sw, eps, R, cfg, raw)
    if cfg["pre"]:
        out = sh.new_empty((R, H))
        st.mod.prenorm(
            st.comm, cfg["mm"], sh, sw, out, raw, float(eps), cfg["pre"], cfg["flags"]
        )
        return out
    st.mod.push(st.comm, sh, cfg["ctas"], delay)
    return sh


def _finish(sent, routed, sw, res, cfg, tail, raw=None):
    if cfg["mm"] == _wide.MC:
        return _wide.finish(_state, sent, routed, sw, res, cfg, tail, raw)
    return _boundary(
        cfg["mm"],
        PRE if cfg["pre"] else PUSHED,
        cfg["c2"],
        sent,
        routed,
        sw,
        res,
        *tail,
        raw=raw,
    )


@contextmanager
def _sms(n):
    if not n:
        yield
        return
    import deep_gemm

    prev = deep_gemm.get_num_sms()
    deep_gemm.set_num_sms(n)
    try:
        yield
    finally:
        deep_gemm.set_num_sms(prev)


# ------------------------------------------------------------------ shared expert
@cache_once
def _retile(t, m, n, k):
    """Same split_k, larger tiles: fewer CTAs for a narrow SM partition."""
    from sglang.kernels.ops.gemm import dense_bf16_gemm_sm100_splitk_epilogue as K

    sk = t[2]
    tn = 32 if m <= 32 else 64
    for tm in (128, 64):
        cand = K.SplitKTactic(tm, tn, sk, 2)
        stages = min(
            K._max_ab_stages_for(cand, K._SMEM_CAPACITY_BYTES), k // 128 // sk, 8
        )
        if stages >= 3:
            return (tm, tn, sk, stages)
    return t


def _up(ff, x, tile):
    E = _state.E
    w = ff.shared_up_proj.weight
    t = E._up_relu2_tactic(x.shape[0], *w.shape) if tile else None
    if t is None:
        return E._up_relu2(ff.shared_up_proj, x, E._UP_RELU2_EARLY_TRIGGER)
    out = x.new_empty((x.shape[0], w.shape[0]))
    if len(t) == 5:
        from sglang.kernels.ops.gemm import dense_bf16_gemm_warp_splitk as K

        stages = K._legal_stages(32, 32, t[2], w.shape[1], 2)
        tac = K.WarpSplitKTactic(32, 32, t[2], min(max(stages), 6), 2)
        return K.run_warp_splitk_dense_relu2(x, w.T, out, tac)
    from sglang.kernels.ops.gemm import dense_bf16_gemm_sm100_splitk_epilogue as K

    return K.run_splitk_dense_relu2(
        x,
        w.T,
        out,
        True,
        K.SplitKTactic(*_retile(t, x.shape[0], *w.shape)),
        max_m=E._UP_RELU2_SPLITK_MAX_M,
    )


def _down(ff, a, tile, out=None):
    if out is not None and not tile:
        return _wide.project(ff.shared_down_proj, a, out)
    w = ff.shared_down_proj.weight
    if tile:
        from sglang.srt.layers.quantization import unquant as U

        t = (
            U._BF16_WIDE_SPLITK_TACTICS.get((a.shape[0], *w.shape))
            if U._enable_bf16_splitk_gemm
            else None
        )
        if t is not None:
            from sglang.kernels.ops.gemm import (
                dense_bf16_gemm_sm100_splitk_epilogue as K,
            )

            out = a.new_empty((a.shape[0], w.shape[0]))
            return K.run_splitk_dense(
                a,
                w.T,
                None,
                out,
                True,
                K.SplitKTactic(*_retile(t, a.shape[0], *w.shape)),
                max_m=U._WIDE_SPLITK_MAX_M,
            )
    return ff.shared_down_proj(a, skip_all_reduce=True)[0].contiguous()


def _shared(ff, x, tile=0, out=None):
    return _down(ff, _up(ff, x, tile), tile, out)


def _branch_stream(cfg):
    st = _state
    if cfg["over"] == 1:
        return _green(cfg["g"])
    if not cfg["prio"]:
        return st.side2
    if cfg["prio"] not in st.prio:
        st.prio[cfg["prio"]] = torch.cuda.Stream(device=st.dev, priority=cfg["prio"])
    return st.prio[cfg["prio"]]


# ------------------------------------------------------------------ routing and MegaMoE
def _route(ff, buf, x, R, bound, cfg):
    if cfg.get("split") is None:
        return _route_rows(ff, buf, x, R, bound, cfg)
    _route_rows(ff, buf, x, R, bound, cfg)
    cfg["job"] = (
        None if cfg["xfront"] == 0 else _state.split.front(ff, buf, R, cfg["split"])
    )


def _route_rows(ff, buf, x, R, bound, cfg):
    st = _state
    mm, gate = st.mm, cfg["gate"]
    router = ff.compute_router_logits
    if gate in (1, 2):
        router = partial(router, force_token_major=True)
    if st.replicas and mm.route_ergo_replicas_local(
        ff, buf, x, R, logits_fn=router, local_only=True
    ):
        return
    logits = router(x) if gate else None
    if (
        gate
        and (R <= 8 or gate >= 2)
        and mm._try_fused_gate_dispatch(
            ff,
            buf,
            x,
            logits,
            R,
            bound,
            phys_ids=ff.replica_prim_phys if st.replicas else None,
        )
    ):
        return
    mm._route_into_buffer(
        ff, buf, x, launch_rows=R, num_token_non_padded=bound, router_logits=logits
    )


def _split_experts(n, fb, cfg):
    """The output-split expert runtime's settings for this pass, where one is installed and serves it."""
    mod = _state.split
    if mod is None or not cfg["xsx"]:
        return None
    return mod.plan_rows(_state.moe[0], n, fb)


def _split_launch(ff, buf, R, cfg, like):
    st = _state
    ctas = cfg["sms"] if cfg["sms"] < 150 else 0
    if cfg.get("job") is None:
        cfg["job"] = st.split.front(ff, buf, R, cfg["split"])
    if cfg["bc"]:
        base = st.ep_rank // W * W
        y = buf.gathered_y[base * R : (base + W) * R]
        st.split.run(ff, cfg["job"], R, y, cfg["split"], ctas=ctas)
        return y[st.rank * R : (st.rank + 1) * R]
    y = like.new_empty((R, H))
    st.split.run(ff, cfg["job"], R, y, cfg["split"], ctas=ctas, dlv="owner")
    return y


def _launch(ff, buf, R, cfg, like):
    st = _state
    if cfg.get("split") is not None:
        return _split_launch(ff, buf, R, cfg, like)
    with _sms(cfg["sms"]):
        if cfg["bc"]:
            y = buf.gathered_y[: st.ep * R]
            st.mm._launch(ff, buf, y)
            return y[st.ep_rank * R : (st.ep_rank + 1) * R]
        y = like.new_empty((R, H))
        st.mm._launch(ff, buf, y, broadcast_y=False)
        return y


# ------------------------------------------------------------------ forward
@torch.no_grad()
def forward(model, input_ids, positions, fb, cfg):
    st = _state
    E = st.E
    n = input_ids.shape[0]
    R = n // W
    mine = slice(st.rank * R, (st.rank + 1) * R)
    layers = model.layers
    nxt_norms = [l.attention_norm for l in layers[1:]] + [model.norm]
    caps = [i for i in range(len(layers)) if i in model.aux_capture_layer_ids]
    K = len(caps)
    if K > st.n_aux:
        raise RuntimeError(
            f"Ergo exact SP verify holds at most {st.n_aux} aux captures"
        )
    aux_off = 3 * st.region

    res = model._embed(input_ids, None, None)
    full = layers[0].attention_norm(res).to(model.compute_dtype)
    if st.first:
        ar = {
            "ar_comm": model._ar_norm_comm(fb, n),
            "ar_two_shot": 0 < E._AR_NORM_TWO_SHOT_ATTN <= n,
            "ar_split": model._shared_split_comm(fb, n),
        }
        for lid in range(st.first):
            res, full = layers[lid](
                res, full, nxt_norms[lid], positions, fb, None, **ar
            )
            if lid in caps:
                k = caps.index(lid)
                st.view(aux_off, n, K * H)[:, k * H : (k + 1) * H] = res
    res = res[mine]

    bound = None
    if st.dp is not None:
        dp_plan = st.mm._dp_plan(n, fb)
        if dp_plan.launch_rows != R or dp_plan.bound is None:
            raise RuntimeError(
                "Ergo exact SP verify under attention DP needs equal rows in every group"
            )
        bound = dp_plan.bound
    cfg = {**cfg, "split": _split_experts(n, fb, cfg)}

    main = torch.cuda.current_stream()
    last = len(layers) - 1
    buf = st.mm.get_ergo_mega_moe_buffer(st.moe[0])
    over, early, bar, flags = cfg["over"], cfg["early"], cfg["bar"], cfg["flags"]
    br = _branch_stream(cfg) if over else None
    tail_s = br if (over and (cfg["pgreen"] or over == 2)) else st.side2
    wo_out, down_out = _wide.projection_buffers(st, n, cfg)

    for lid in range(st.first, len(layers)):
        layer = layers[lid]
        ff = layer.feed_forward
        if wo_out is None:
            part = layer.attention(
                full, positions, fb, skip_all_reduce=True
            ).contiguous()
        else:
            a = layer.attention(
                full, positions, fb, skip_all_reduce=True, before_wo=True
            )
            part = _wide.project(layer.attention.wo, a, wo_out)
        x = torch.empty((R, H), dtype=torch.bfloat16, device=res.device)
        defer = bool(early and (over or cfg["side"]))
        res = _boundary(
            cfg["am"],
            INLINE,
            cfg["c"],
            part,
            None,
            None,
            res,
            layer.post_attention_norm,
            layer.post_attention_residual,
            layer.ffn_norm,
            x,
            0,
            0 if defer else bar,
            flags,
        )
        xs = st.view(0, n)
        if TAP is not None:
            TAP("ares", lid, res)
            TAP("x", lid, x)
        off2 = (2 if lid == last else 1) * st.region
        k = caps.index(lid) if lid in caps else -1
        tail = (
            layer.post_ffn_norm,
            layer.post_ffn_residual,
            nxt_norms[lid],
            None,
            off2,
            bar,
            flags,
            (aux_off, k, K) if k >= 0 else (0, 0, 0),
        )
        sw = ff.shared_expert_output_norm.scale
        eps = layer.post_ffn_norm.eps
        if over:
            act = None

            def branch():
                with torch.cuda.stream(br):
                    if act is not None:
                        sh = _down(ff, act, cfg["tile"], down_out)
                    else:
                        if defer:
                            st.fence()
                        sh = _shared(ff, xs, cfg["tile"], down_out)
                    if TAP is not None:
                        TAP("sh", lid, sh)
                if tail_s is not br:
                    tail_s.wait_stream(br)
                    sh.record_stream(tail_s)
                with torch.cuda.stream(tail_s):
                    return _send(sh, sw, eps, R, cfg, 0)

            if cfg["upmain"]:
                st.side.wait_stream(main)
                with torch.cuda.stream(st.side):
                    _route(ff, buf, x, R, bound, cfg)
                x.record_stream(st.side)
                if defer:
                    st.fence()
                act = _up(ff, xs, 0)
                br.wait_stream(main)
                act.record_stream(br)
                main.wait_stream(st.side)
            else:
                if not cfg["fork"]:
                    br.wait_stream(main)
                _route(ff, buf, x, R, bound, cfg)
                if cfg["fork"]:
                    br.wait_stream(main)
            if not cfg["late"]:
                sent = branch()
            routed = _launch(ff, buf, R, cfg, x)
            if cfg["late"]:
                sent = branch()
            main.wait_stream(tail_s)
            sent.record_stream(main)
        else:
            if cfg["side"]:
                st.side.wait_stream(main)
                with torch.cuda.stream(st.side):
                    _route(ff, buf, x, R, bound, cfg)
                x.record_stream(st.side)
            else:
                _route(ff, buf, x, R, bound, cfg)
            if defer:
                st.fence()
            sh = _shared(ff, xs, out=down_out)
            if TAP is not None:
                TAP("sh", lid, sh)
            st.side2.wait_stream(main)
            with torch.cuda.stream(st.side2):
                sent = _send(sh, sw, eps, R, cfg, cfg["delay"] * 1000)
            sh.record_stream(st.side2)
            if cfg["side"]:
                main.wait_stream(st.side)
            routed = _launch(ff, buf, R, cfg, x)
            main.wait_stream(st.side2)
            sent.record_stream(main)
        if TAP is not None:
            TAP("rt", lid, routed)
        res = _finish(sent, routed, sw, res, cfg, tail)
        if TAP is not None:
            TAP("res", lid, res)
        full = st.view(off2, n)
    packed = st.view(aux_off, n, K * H) if K else None
    if not torch.cuda.is_current_stream_capturing():
        full = full.clone()
        packed = packed.clone() if packed is not None else None
    return full, packed


# ------------------------------------------------------------------ first-use checks
def _iv(t):
    t = t.contiguous()
    return t.view(
        {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[
            t.element_size()
        ]
    )


def ndiff(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype, (
        a.shape,
        b.shape,
        a.dtype,
        b.dtype,
    )
    return int((_iv(a) != _iv(b)).sum())


def _stock_two_shot(n):
    """Whether the stock unfused all-reduce of n rows is the 2-shot push kernel, eager and captured."""
    from sglang.kernels.ops.communication.all_reduce import AllReduceAlgo
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
        choose_algo,
    )

    st = _state
    grp, ca = st.grp, getattr(st.grp, "ca_comm", None)
    if (
        not isinstance(ca, CustomAllReduceV2)
        or ca.disabled
        or ca.forced_algo is not None
    ):
        return False
    probe = torch.zeros((n, H), dtype=torch.bfloat16, device=st.dev)
    if (
        grp._can_use_flashinfer_allreduce(probe)
        or grp._resolve_outplace_all_reduce_method(probe) != "ca"
    ):
        return False
    for g in (False, True):
        ch = choose_algo(ca.config, n * ROW, can_use_graph=g)
        if ch is None or ch.algo != AllReduceAlgo.TWO_SHOT_PUSH or ch.use_hier:
            return False
    return True


def stock_mode(model, fb, n):
    """(attention, MoE) arithmetic of the replicated path at n rows, or None where it is not reproduced."""
    if WIDE_ENABLED and n > _wide.BASE_HI:
        return _wide.stock_mode(_state, model, fb, n)
    E = _state.E
    two = _stock_two_shot(n)
    if model._ar_norm_comm(fb, n) is not None:
        am = FUSED if 0 < E._AR_NORM_TWO_SHOT_ATTN <= n else None
    else:
        am = TRITON if two else None
    if model._shared_split_comm(fb, n) is not None:
        mm_ = FUSED
    else:
        mm_ = TRITON if two else None
    return None if am is None or mm_ is None else (am, mm_)


def stock_attn(model, fb, layer, part, res):
    E = _state.E
    n = part.shape[0]
    bd = (layer.post_attention_norm, layer.post_attention_residual, layer.ffn_norm)
    comm = model._ar_norm_comm(fb, n)
    if comm is not None:
        return (
            *E._ar_norm_boundary(
                comm, part, res, *bd, 0 < E._AR_NORM_TWO_SHOT_ATTN <= n
            ),
            None,
        )
    tot = _state.grp.all_reduce(part.clone())
    return (*E._blend(tot, res, *bd), tot)


def stock_moe(model, fb, layer, nxt, part, routed, res):
    from sglang.kernels.ops.communication.fused_all_reduce import push

    E = _state.E
    comm = model._shared_split_comm(fb, part.shape[0])
    if comm is not None:
        push.ergo_shared_partial_push(
            comm,
            part,
            num_ctas=E._SHARED_AR_SPLIT_PUSH_CTAS,
            num_threads=E._SHARED_AR_SPLIT_PUSH_THREADS,
            delay_ns=0,
        )
        return (*layer._split_megamoe_boundary(comm, routed, res, nxt), None)
    tot = _state.grp.all_reduce(part.clone())
    return (*layer._moe_blend(tot, routed, torch.bfloat16, res, nxt), tot)


def edge_inputs(n, seed=0):
    """This rank's partial, the shared residual and routed rows, with edge values in every rank's slice."""
    st = _state
    R = n // W
    part = st.rnd(1000 * seed + 17 * st.rank + n, n, H).float()
    res = st.rnd(1000 * seed + 7 + n, n, H, dt=torch.float32) * 4
    routed = st.rnd(1000 * seed + 9 + n, n, H).float()
    common = st.rnd(1000 * seed + 11 + n, n, H).float()
    for r in range(W):
        i = r * R
        # signed zeros, with a nonzero neighbor that keeps the sign of the low element observable
        part[i, :1024] = 0.0
        part[i, 1024:2048] = -0.0
        part[i, 2048:3072] = 0.0 if st.rank == r else -0.0
        part[i, 3072:4096] = 0.0 if st.rank != (r + 3) % W else -0.0
        if st.rank == (r + 3) % W:
            part[i, 2049:4096:2] = 1.0
        res[i, :512] = -0.0
        res[i, 512:1024] = 0.0
        # wide dynamic range and cancellation
        j = i + 1
        part[j] = part[j] * torch.exp2(torch.arange(H, device=st.dev) % 40 - 20.0)
        part[j, :2048] = common[j, :2048] * (1 if st.rank % 2 else -1) * 64
        res[j] = res[j] * 1e3
        # tiny values
        j = i + 2
        part[j] = part[j] * 1e-6
        res[j] = res[j] * 1e-5
        routed[j] = routed[j] * 1e-6
        if R > 3:
            part[i + 3] = 0.0
            routed[i + 3] = 0.0
            res[i + 3] = 0.0
    return part.to(torch.bfloat16), res, routed.to(torch.bfloat16)


def compare(
    model,
    fb,
    lid,
    part,
    res,
    routed,
    mode,
    c=4,
    c2=4,
    flags=0,
    variants=("pushed", "pre", "inline"),
):
    """{name: (differing, compared)} of this rank's rows against the stock boundaries."""
    st = _state
    layer = model.layers[lid]
    nxt = (
        model.layers[lid + 1].attention_norm
        if lid + 1 < len(model.layers)
        else model.norm
    )
    n = part.shape[0]
    R = n // W
    s = slice(st.rank * R, (st.rank + 1) * R)
    out = {}

    def add(k, a, b):
        d = out.setdefault(k, [0, 0])
        d[0] += ndiff(a, b)
        d[1] += a.numel()

    am, mm_ = mode
    lres = res[s].contiguous()
    r1, y1, tot = stock_attn(model, fb, layer, part, res)
    y, raw = torch.empty_like(y1[s]), torch.empty_like(y1[s])
    o = _boundary(
        am,
        INLINE,
        c,
        part,
        None,
        None,
        lres,
        layer.post_attention_norm,
        layer.post_attention_residual,
        layer.ffn_norm,
        y,
        0,
        2,
        flags,
        raw=raw,
    )
    add("attn_res", r1[s], o)
    add("attn_x", y1[s], y)
    add("attn_all", y1, st.view(0, n))
    if tot is not None:
        add("attn_raw", tot[s], raw)
    lres = r1[s].contiguous()
    r2, y2, tot = stock_moe(model, fb, layer, nxt, part, routed, r1)
    sw = layer.feed_forward.shared_expert_output_norm.scale
    lrt = routed[s].contiguous()
    aux = (3 * st.region, 1, 2)
    for v in variants:
        tail = (
            layer.post_ffn_norm,
            layer.post_ffn_residual,
            nxt,
            None,
            st.region,
            2,
            flags,
            aux,
        )
        if v == "inline":
            o = _boundary(mm_, INLINE, c2, part, lrt, sw, lres, *tail, raw=raw)
        else:
            cfg = dict(mm=mm_, c2=c2, pre=8 if v == "pre" else 0, ctas=2, flags=flags)
            sent = _send(part, sw, layer.post_ffn_norm.eps, R, cfg, 0, raw=raw)
            o = _finish(sent, lrt, sw, lres, cfg, tail, raw=raw)
        add(f"moe_{v}_res", r2[s], o)
        add(f"moe_{v}_all", y2, st.view(st.region, n))
        add(
            f"moe_{v}_aux",
            r2.to(torch.bfloat16),
            st.view(3 * st.region, n, 2 * H)[:, H:],
        )
        if tot is not None:
            add(f"moe_{v}_raw", tot[s], raw)
    torch.cuda.synchronize()
    return out


def _midpoint_weights(res, r2):
    """Next-norm weights that put res * r2 * w on a BF16 rounding midpoint, so a 1-ulp change of r2 shows."""
    a = res * r2
    w = torch.ones_like(a)
    for k in range(6):
        t = a * (1.0 + 0.137 * k)
        mid = ((t.view(torch.int32) & ~0xFFFF) | 0x8000).view(torch.float32)
        c = mid / a
        hit = ((a * c).view(torch.int32) & 0xFFFF) == 0x8000
        w = torch.where(hit & (w == 1.0), c, w)
    return w


def compare_r2(model, fb, lid, part, res, routed, mode, c=4, c2=4, flags=0):
    """Sensitive check of the last row sum: every row gets the same residual and midpoint weights."""
    from types import SimpleNamespace as NS

    st = _state
    layer = model.layers[lid]
    n = part.shape[0]
    R = n // W
    s = slice(st.rank * R, (st.rank + 1) * R)
    part = part[:1].expand(n, H).contiguous()
    res = res[:1].expand(n, H).contiguous()
    routed = routed[:1].expand(n, H).contiguous()
    lres, lrt = res[s].contiguous(), routed[s].contiguous()
    one = NS(weight=torch.ones(H, device=st.dev), eps=layer.ffn_norm.eps)
    sw = layer.feed_forward.shared_expert_output_norm.scale
    raw = torch.empty_like(lrt)
    out = {}
    am, mm_ = mode
    # attention
    bd = (layer.post_attention_norm, layer.post_attention_residual)
    o = _boundary(
        am, INLINE, c, part, None, None, lres, *bd, one, None, 0, 2, 64, raw=raw
    )
    r2 = raw.view(torch.float32)[0, 0].clone()
    nw = NS(weight=_midpoint_weights(o[0], r2), eps=one.eps)
    E = st.E
    comm = model._ar_norm_comm(fb, n)
    if comm is not None:
        ref = E._ar_norm_boundary(
            comm, part, res, *bd, nw, 0 < E._AR_NORM_TWO_SHOT_ATTN <= n
        )[1]
    else:
        ref = E._blend(st.grp.all_reduce(part.clone()), res, *bd, nw)[1]
    _boundary(am, INLINE, c, part, None, None, lres, *bd, nw, None, 0, 2, flags)
    out["r2_attn"] = [ndiff(ref[s], st.view(0, n)[s]), ref[s].numel()]
    # MoE
    bd = (layer.post_ffn_norm, layer.post_ffn_residual)
    o = _boundary(
        mm_, INLINE, c2, part, lrt, sw, lres, *bd, one, None, st.region, 2, 64, raw=raw
    )
    r2 = raw.view(torch.float32)[0, 0].clone()
    nw = NS(weight=_midpoint_weights(o[0], r2), eps=one.eps)
    ref = stock_moe(model, fb, layer, nw, part, routed, res)[1]
    _boundary(mm_, INLINE, c2, part, lrt, sw, lres, *bd, nw, None, st.region, 2, flags)
    out["r2_moe"] = [ndiff(ref[s], st.view(st.region, n)[s]), ref[s].numel()]
    return out


def _check_shape(model, fb, n, cfg):
    st = _state
    mode = stock_mode(model, fb, n)
    if st.total(mode is None):
        logger.warning(
            "Ergo exact SP verify: %d rows stay replicated (stock path not reproduced)",
            n,
        )
        st.report.append(dict(n=n, mode=None))
        return False
    acc = {}
    for i, lid in enumerate((st.first, len(model.layers) // 2, len(model.layers) - 1)):
        part, res, routed = edge_inputs(n, i)
        for k, (d, t) in compare(
            model,
            fb,
            lid,
            part,
            res,
            routed,
            mode,
            cfg["c"],
            cfg["c2"],
            variants=("pushed", "pre"),
        ).items():
            a = acc.setdefault(k, [0, 0])
            a[0] += d
            a[1] += t
    # The tree does not depend on n: probe the last row sum once per arithmetic pair and cluster shape.
    key = (mode, cfg["c"], cfg["c2"])
    if key not in st.probed:
        st.probed.add(key)
        for i in range(8):
            part = st.rnd(700 + 8 * i + st.rank, 1, H)
            res = st.rnd(800 + i, 1, H, dt=torch.float32)
            routed = st.rnd(900 + i, 1, H)
            part, res, routed = (t.expand(n, H) for t in (part, res, routed))
            lid = st.first + (i * 7) % (len(model.layers) - st.first)
            for k, (d, t) in compare_r2(
                model, fb, lid, part, res, routed, mode, cfg["c"], cfg["c2"]
            ).items():
                a = acc.setdefault(k, [0, 0])
                a[0] += d
                a[1] += t
    bad = st.total(sum(d for d, _ in acc.values()))
    words = st.total(sum(t for _, t in acc.values()))
    st.report.append(
        dict(n=n, mode=mode, c=[cfg["c"], cfg["c2"]], bad=bad, words=words, r=acc)
    )
    (logger.warning if bad else logger.info)(
        "Ergo exact SP verify check: %d rows, modes %s, %d of %d words differ%s",
        n,
        mode,
        bad,
        words,
        " -> replicated path" if bad else "",
    )
    if bad and not (DIAG is not None and getattr(DIAG, "force", False)):
        return False
    return mode


def _check_gemm(n, cfg):
    st = _state
    if cfg["over"] == 1 and not st.green_ok:
        return False
    if cfg["sms"] < (128 if n // W <= 16 and st.ep == W else 64):
        return False
    bad = words = 0
    err = 0
    try:
        br = _branch_stream(cfg)
        main = torch.cuda.current_stream()
        for i, ff in enumerate((st.moe[0], st.moe[len(st.moe) // 2], st.moe[-1])):
            x = st.rnd(500 + 31 * i + n, n, H)
            ref = _shared(ff, x)
            br.wait_stream(main)
            with torch.cuda.stream(br):
                got = _shared(ff, x, cfg["tile"])
            main.wait_stream(br)
            bad += ndiff(ref, got)
            words += ref.numel()
    except Exception:  # noqa: BLE001
        logger.exception(
            "Ergo exact SP verify: shared expert beside MegaMoE failed at %d rows", n
        )
        err = 1
    bad, words = st.total(bad + err), st.total(words)
    st.report.append(
        dict(n=n, over=cfg["over"], g=cfg["g"], tile=cfg["tile"], bad=bad, words=words)
    )
    (logger.warning if bad else logger.info)(
        "Ergo exact SP verify shared expert check: %d rows, over %d, %d SMs, tile %d: %d of %d words differ%s",
        n,
        cfg["over"],
        cfg["g"],
        cfg["tile"],
        bad,
        words,
        " -> serial" if bad else "",
    )
    return bad == 0
