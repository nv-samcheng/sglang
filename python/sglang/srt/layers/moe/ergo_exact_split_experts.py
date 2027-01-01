"""SGLANG_OPT_ERGO_EXACT_SPLIT_EXPERTS: under attention DP (SGLANG_OPT_ERGO_MEGA_MOE_DP=broadcast) with two
groups of TP8, captured decode and verify steps of up to `max` rows per rank run their routed experts on a second
copy of the weights, split over all 16 EP ranks by output channel (sgl_nvidia_mega.ergo.xsx).

Routing and pre-dispatch are untouched: this path reads the codes, scales, ids and weights in MegaMoE's buffer
and writes this group's rows where MegaMoE's `broadcast_y` launch writes them. MegaMoE keeps all other passes."""

import functools
import json
import logging
import time

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_NAME = "SGLANG_OPT_ERGO_EXACT_SPLIT_EXPERTS"
ENABLED = envs.SGLANG_OPT_ERGO_EXACT_SPLIT_EXPERTS.get()
# SGLANG_OPT_ERGO_EXACT_SPLIT_EXPERTS_CFG, an optional JSON object with the served range of rows per rank:
#   min  1 or more
#   max  at most 32, the end of the verified range (default 28)
# Everything else is fixed: 8-row tiles up to 160 global rows and 32-row tiles above, MegaMoE's SM count, and
# one unordered atomic sum per route.
_LIMIT = 32
CFG = {"min": 1, "max": 28}
_user = json.loads(envs.SGLANG_OPT_ERGO_EXACT_SPLIT_EXPERTS_CFG.get() or "{}")
if not isinstance(_user, dict) or set(_user) - set(CFG) or any(type(v) is not int for v in _user.values()):
    raise ValueError(f"{_NAME}_CFG accepts only integer min and max, got {_user}")
CFG.update(_user)
if not 1 <= CFG["min"] <= CFG["max"] <= _LIMIT:
    raise ValueError(f"{_NAME}_CFG needs 1 <= min <= max <= {_LIMIT}, got {CFG}")
CFG["sums"] = "shared"
_runtime = None
_logged = set()
# Diagnostic hooks for test harnesses only. DIAG: None, or a callable returning this capture's overrides
# (None = off): "sums" ("fixed", or "rev" as a negative control), "min", "max", "ctas", and "stock" (keep the
# stock schedule around the split-phase shared all-reduce). DIAG_SETUPS is accepted and unused.
DIAG = None
DIAG_SETUPS = ()
_DIAG_KEYS = {"sums", "min", "max", "ctas", "stock"}


def _group():
    from sglang.srt.layers.moe import ergo_mega_moe as mm
    from sglang.srt.runtime_context import get_parallel

    p = get_parallel()
    dp = getattr(mm, "_DP", None)
    if not (dp is not None and not dp.gather and p.attn_tp_size == 8 and p.moe_ep_size == 16
            and p.moe_ep_rank == p.attn_dp_rank * 8 + p.attn_tp_rank):
        raise ValueError(f"{_NAME} needs SGLANG_OPT_ERGO_MEGA_MOE_DP=broadcast with 2 attention-TP8 groups")
    if torch.cuda.get_device_capability() != (10, 3):
        raise ValueError(f"{_NAME} needs SM103")
    return p.moe_ep_group


def _check_routing(ff):
    """The buffer must hold logical expert ids in checkpoint order."""
    from sglang.srt.layers.moe import ergo_mega_moe as mm
    from sglang.srt.layers.moe.topk import can_postprocess_precomputed_topk
    from sglang.srt.runtime_context import get_exec

    router, moe = ff.topk_router, get_exec().moe
    cfg = router.topk_config
    moved = [k for k in ("SGLANG_OPT_ERGO_EXPERT_BALANCE", "SGLANG_OPT_ERGO_EXPERT_BALANCE_PREFILL",
                         "SGLANG_OPT_ERGO_EP8_REPLICAS")
             if getattr(envs, k, None) is not None and getattr(envs, k).get()]
    if not (cfg.top_k == 8 and cfg.custom_routing_function is None and not cfg.use_grouped_topk
            and not router.enable_waterfill and can_postprocess_precomputed_topk(cfg)
            and moe.expert_distribution_recorder_mode is None and moe.ep_dispatch_algorithm is None
            and moe.init_expert_location == "trivial" and not moe.enable_eplb
            and not moved and getattr(ff, "replica_plan", None) is None
            and getattr(mm, "_BALANCE", None) is None):
        raise ValueError(f"{_NAME} keeps experts in checkpoint order: no EPLB, remapping, replicas or placement {moved}")


@torch.no_grad()
def build_weights(ffns):
    """Collective. Call before the quantization method repacks the expert weights."""
    from sgl_nvidia_mega.ergo.xsx import runtime

    world = _group()
    t0 = time.perf_counter()
    per = 256 // world.world_size
    for ff in ffns:
        ex = ff.experts
        _check_routing(ff)
        if getattr(ff, "xsx_weights", None) is not None:
            continue
        if not ff.use_mega_moe:
            raise ValueError(f"{_NAME} needs MegaMoE")
        if getattr(ex, "_mega_moe_weights_built", False) or ex.w13_weight.dtype != torch.uint8:
            raise ValueError(f"{_NAME} needs the checkpoint MXFP4 layout")
        if tuple(ex.w13_weight.shape) != (per, 4096, 4096) or tuple(ex.w2_weight.shape) != (per, 8192, 2048):
            raise ValueError(f"{_NAME}: unexpected expert shapes {tuple(ex.w13_weight.shape)}")
        ff.xsx_weights = runtime.reshard(
            ex.w13_weight.data, ex.w13_weight_scale.data, ex.w2_weight.data, ex.w2_weight_scale.data,
            world.world_size, world.all_to_all_single,
        )  # fmt: skip
    torch.cuda.synchronize()
    gib = sum(t.nbytes for ff in ffns for t in ff.xsx_weights) / 2**30
    logger.info("Ergo exact split experts: resharded %d layers (%.1f GiB) in %.1f s", len(ffns), gib,
                time.perf_counter() - t0)


@torch.no_grad()
def init(layers):
    """Collective. Bind every MoE layer and check a few against MegaMoE."""
    global _runtime
    import deep_gemm
    from sgl_nvidia_mega.ergo.xsx import runtime
    from sglang.srt.layers.moe.mega_moe import _configure_mega_moe_deep_gemm_num_sms

    if _runtime is not None:
        return
    world = _group()
    W = world.world_size
    dev = torch.device("cuda", torch.cuda.current_device())
    cap = CFG["max"]
    with _configure_mega_moe_deep_gemm_num_sms(deep_gemm):
        sms = deep_gemm.get_num_sms()
    rt = runtime.Runtime(world.cpu_group, cap, dev, tiles=(8, 32), small=160, nsend=16, ctas=min(sms, 150),
                         sums="shared", shape=41, kmax={8: 160, 32: cap * W})
    bound = []
    for layer in layers:
        ff = layer.feed_forward
        if getattr(ff, "xsx_weights", None) is None:
            continue
        _check_routing(ff)
        ff.xsx = rt.bind(ff.xsx_weights, ff.expert_output_norm.scale, ff.rms_norm_eps)
        bound.append(layer)
    _self_check(rt, bound, dev)
    _runtime = rt
    logger.info("Ergo exact split experts enabled: %d ranks, %d..%d rows per rank, full-K FC2 over %d channels, "
                "%d SMs, %.0f MiB", rt.W, CFG["min"], cap, rt.nc, rt.ctas, rt.nbytes / 2**20)


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-20)).item()


def _rows(buf, r):
    from sglang.srt.layers.moe import ergo_mega_moe as mm

    base = mm._DP.base
    return buf.gathered_y[base * r:(base + 8) * r]


def _call(ff, buf, r, out=None, **kw):
    return ff.xsx(buf.x, buf.x_sf, buf.topk_idx, buf.topk_weights, r, _rows(buf, r) if out is None else out, **kw)


def _self_check(rt, bound, dev):
    """Startup sanity check on the served atomic sums. The bitwise proof uses a test-only fixed-order sum."""
    from sglang.srt.layers.moe import ergo_mega_moe as mm

    g = torch.Generator(device=dev).manual_seed(1234 + rt.rank)
    worst = 0.0
    for i in sorted({0, len(bound) // 2, len(bound) - 1}):
        layer = bound[i]
        ff = layer.feed_forward
        buf = mm.get_ergo_mega_moe_buffer(ff)
        for r in sorted({min(n, rt.cap) for n in (1, 2, 4, 8, 12, rt.cap)}):
            x = (torch.randn(r, 8192, device=dev, generator=g) * layer.ffn_norm.weight.data).bfloat16()
            mm._route_into_buffer(ff, buf, x, launch_rows=r)
            if r > 2:
                # Padded tail rows, and a wholly idle last group, carry no routes and must not disturb the rest.
                live = 0 if rt.rank >= rt.W - 8 and r > 4 else r - rt.rank % 3
                buf.topk_idx[live:r] = -1
                buf.topk_weights[live:r] = 0
            mm._launch(ff, buf, buf.gathered_y[:rt.W * r])
            ref = _rows(buf, r).clone()
            err = 0.0
            mine = ref[(rt.rank % 8) * r:(rt.rank % 8 + 1) * r]
            own = torch.full_like(mine, float("nan"))
            _rows(buf, r).fill_(float("nan"))
            got = _call(ff, buf, r).clone()
            _call(ff, buf, r, out=own, dlv="owner")
            for e in (_rel(got, ref), _rel(own, mine)):
                err = max(err, e if e == e else float("inf"))
            worst = max(worst, err)
            logger.info("Ergo exact split experts check layer#%d rows=%d rel L2 vs MegaMoE %.2e", i, r, err)
    t = torch.tensor([worst], dtype=torch.float64)
    torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MAX, group=rt.world)
    if not t[0] < 1e-3:
        raise RuntimeError(f"Ergo exact split experts disagree with MegaMoE (rel L2 {t[0].item()})")


def plan(dp_plan, fb):
    """Settings for this forward, or None for MegaMoE. Reads only state that is equal on every EP rank."""
    rt = _runtime
    if rt is None:
        return None
    cfg = CFG
    if DIAG is not None:
        o = DIAG()
        if o is None:
            return None
        cfg = {**CFG, **{k: v for k, v in o.items() if k in _DIAG_KEYS}}
        if cfg["sums"] not in ("shared", "fixed", "rev"):
            raise ValueError(f"{_NAME}: unknown diagnostic sum {cfg['sums']}")
    r = dp_plan.launch_rows
    if not cfg["min"] <= r <= min(cfg["max"] or rt.cap, rt.cap):
        return None
    from sglang.srt.layers.moe import ergo_mega_moe as mm

    if not mm._capturing() or fb is None:
        return None
    mode = fb.forward_mode
    counts = getattr(fb, "global_num_tokens_cpu", None)
    if not ((mode.is_decode() or mode.is_target_verify())
            and counts is not None and len(counts) == rt.W // 8 and all(int(c) == dp_plan.num_tokens for c in counts)
            and dp_plan.num_tokens == 8 * r
            and not getattr(fb, "is_extend_in_batch", False)
            and not getattr(fb, "dp_spec_prefill_coordination_applied", False)):
        return None
    if r not in _logged:
        _logged.add(r)
        logger.info("Ergo exact split experts: capturing %d rows per rank", r)
    return cfg


def front(ff, buf, r, cfg):
    return ff.xsx.front(buf.x, buf.x_sf, buf.topk_idx, buf.topk_weights, r)


def plan_rows(ff, n, fb):
    """`plan` for other callers that route through `_route_into_buffer` and then use `front` and `run`.
    `n`: rows of this DP group."""
    if _runtime is None or getattr(ff, "xsx", None) is None:
        return None
    from sglang.srt.layers.moe import ergo_mega_moe as mm

    return plan(mm._dp_plan(n, fb), fb)


def run(ff, tile, r, out, cfg, dbg=None, ctas=0, dlv=None):
    """Experts and combine after `front`. `out` is [8r, 8192], or [r, 8192] with dlv="owner" (this rank's rows
    only, as a broadcast_y=False launch). `ctas` overrides the SM count."""
    if dlv not in (None, "group", "owner"):
        raise ValueError(f"{_NAME}: unknown delivery {dlv}")
    return ff.xsx.run(tile, r, out, ctas=ctas or cfg.get("ctas", 0), sums=cfg["sums"], dbg=dbg, dlv=dlv)


_cur = {"cfg": None, "run": None}


@torch.no_grad()
def overlapped(ff, x, fb, comm, ns):
    """`forward_mega_moe_split` around this path, with the same kernels on the same inputs. None (nothing run)
    when this forward does not take it.

    Routing and the input exchange run on a side stream beside the shared expert's GEMMs. The partial is then
    pushed beside the routed experts by one CTA without a start delay: stock's 2-CTA cluster often finds no free
    pair of SMs next to the expert grid and waits for it to finish. The push only copies, and the consumer that
    sums the partials is unchanged."""
    if _runtime is None or getattr(ff, "xsx", None) is None:
        return None
    from sglang.srt.layers.moe import ergo_mega_moe as mm

    p = mm._dp_plan(x.shape[0], fb)
    _cur["cfg"] = None
    cfg = plan(p, fb)
    if cfg is None or cfg.get("stock"):
        return None
    from sglang.kernels.ops.communication.fused_all_reduce import push

    r = p.launch_rows
    buf = mm.get_ergo_mega_moe_buffer(ff)
    out = _rows(buf, r)
    main = torch.cuda.current_stream(x.device)
    side = ns["_shared_split_stream"](x.device)
    side.wait_stream(main)
    x.record_stream(side)
    with torch.cuda.stream(side):
        _cur["route"](ff, buf, x, p, 0, r)
        tile = front(ff, buf, r, cfg)
    sh = ns["_up_relu2"](ff.shared_up_proj, x, ns["_UP_RELU2_EARLY_TRIGGER"])
    sh, _ = ff.shared_down_proj(sh, skip_all_reduce=True)
    if sh.dtype != torch.bfloat16 or sh.shape != x.shape:
        raise RuntimeError(f"{_NAME}: shared partial {sh.dtype} {tuple(sh.shape)}")
    sh = sh.contiguous()
    main.wait_stream(side)
    side.wait_stream(main)
    run(ff, tile, r, out, cfg)
    with torch.cuda.stream(side):
        push.ergo_shared_partial_push(comm, sh, num_ctas=1, num_threads=1024, delay_ns=0)
    sh.record_stream(side)
    main.wait_stream(side)
    return out


def attach(ns):
    """Wrap weight loading of the sglang.srt.models.ergo namespace `ns` and the DP launch of ergo_mega_moe."""
    from sglang.srt.layers.moe import ergo_mega_moe as mm

    lm, moe = ns["ErgoForCausalLM"], ns["ErgoMoEFeedForward"]
    post, pre = lm.post_load_weights, lm.precompile_kernels_after_loading

    @functools.wraps(post)
    def post_load_weights(self, *a, **kw):
        build_weights([m for m in self.modules() if isinstance(m, moe)])
        return post(self, *a, **kw)

    @functools.wraps(pre)
    def precompile_kernels_after_loading(self, *a, **kw):
        out = pre(self, *a, **kw)
        init(list(self.model.layers))
        return out

    lm.post_load_weights = post_load_weights
    lm.precompile_kernels_after_loading = precompile_kernels_after_loading

    dp_plan, dp_route, dp_launch = mm._dp_plan, mm._dp_route, mm._dp_launch
    cur = _cur
    cur["route"] = dp_route

    def _dp_plan(num_tokens, forward_batch):
        p = dp_plan(num_tokens, forward_batch)
        cur["cfg"] = plan(p, forward_batch)
        return p

    def _dp_route(module, buf, hidden_states, p, start, chunk):
        dp_route(module, buf, hidden_states, p, start, chunk)
        cfg, cur["cfg"], cur["run"] = cur["cfg"], None, None
        if cfg is not None and chunk == p.launch_rows and getattr(module, "xsx", None) is not None:
            cur["run"] = (module, front(module, buf, chunk, cfg), cfg)

    def _dp_launch(module, buf, hidden_states, p, chunk, out, start):
        job, cur["run"] = cur["run"], None
        if job is None:
            return dp_launch(module, buf, hidden_states, p, chunk, out, start)
        assert job[0] is module and out is None
        return run(module, job[1], chunk, _rows(buf, chunk), job[2])

    mm._dp_plan, mm._dp_route, mm._dp_launch = _dp_plan, _dp_route, _dp_launch
