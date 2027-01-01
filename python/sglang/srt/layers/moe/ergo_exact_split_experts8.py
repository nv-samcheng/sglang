"""SGLANG_OPT_ERGO_EXACT_SPLIT_EXPERTS8: on TP8/EP8 MegaMoE, captured decode and verify steps of up to `max` rows
per rank run their routed experts on a second copy of the weights, split over the 8 ranks by output channel
(sgl_nvidia_mega.ergo.xsx8). Every FC1 and FC2 value stays one full-K sum, and the per-expert norm and the
combine repeat MegaMoE's arithmetic.

This path reads the codes, scales, ids and weights that MegaMoE's routing wrote into its buffer and writes every
row where MegaMoE's `broadcast_y` launch writes them. MegaMoE keeps all other passes."""

import functools
import json
import logging
import time

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_NAME = "SGLANG_OPT_ERGO_EXACT_SPLIT_EXPERTS8"
ENABLED = envs.SGLANG_OPT_ERGO_EXACT_SPLIT_EXPERTS8.get()
# Rows per rank covered by the bitwise comparison against MegaMoE.
MAX_ROWS = 32
SMALL = 128  # global rows up to which 8-row tiles run; 32-row tiles above
# SGLANG_OPT_ERGO_EXACT_SPLIT_EXPERTS8_CFG, an optional JSON object: `min`, `max` rows per rank served (within
# 1..32). The other settings are fixed to the ones covered by the bitwise comparison. Token rows per tile: 8 up
# to 16 rows per rank, 32 above. `sums` "shared": one accumulator per route, on one rank, in the combine.
CFG = {"min": 1, "max": MAX_ROWS, "ctas": 0, "tile": 0, "nsend": 16, "sums": "shared", "shape": 82, "fuse": 0}
_user = json.loads(envs.SGLANG_OPT_ERGO_EXACT_SPLIT_EXPERTS8_CFG.get() or "{}")
if set(_user) - {"min", "max"}:
    raise ValueError(f"{_NAME}_CFG: unknown keys {sorted(set(_user) - {'min', 'max'})}")
CFG.update(_user)
if not 1 <= CFG["min"] <= CFG["max"] <= MAX_ROWS:
    raise ValueError(f"{_NAME}_CFG: rows within 1..{MAX_ROWS}")

# Where the shared expert runs relative to the routed experts, per row count. Every entry launches the same
# kernels on the same inputs; only streams, order, the expert grid size and the push's grid and delay change.
#   mode   "serial" shared expert first; "up" shared up GEMM beside routing, shared down GEMM beside the experts
#   side   1 = input exchange on the routing stream beside the shared expert, 0 = on the main stream
#   ctas   SMs of the expert kernel (0 = 150)
#   push, delay  CTAs and start delay (us) of the shared partial's push, a plain copy. Stock uses a 2-CTA cluster
#          and 20 us. Beside 150 unclustered expert CTAs the two free SMs are often not a pair, so that cluster
#          waits for the whole expert kernel; one CTA fits on either SM.
SERIAL = {"mode": "serial", "side": 1, "ctas": 0, "push": 1, "delay": 0}
# (first, last rows per rank, settings) with SGLANG_OPT_ERGO_MEGA_MOE_FUSED_GATE, measured in the server on GB300.
# Other row counts, and every row count without that flag, use SERIAL.
SCHEDULE = [
    (2, 4, {"mode": "up", "side": 1, "ctas": 140, "push": 2, "delay": 0}),
]
# Steps outside the split-phase shared all-reduce: the shared expert and its all-reduce finish first.
PLAIN = {"mode": "serial", "side": 1, "ctas": 0}
_runtime = None
_logged = set()
_streams = {}
# Diagnostic hooks for crossover harnesses. DIAG: None, or a callable returning this forward's overrides
# (None = MegaMoE; "sched" overrides schedule entries). DIAG_SETUPS: every override set DIAG may return, so
# their kernels are built at load.
DIAG = None
DIAG_SETUPS = ()
STOCK = {}  # the wrapped ergo_mega_moe functions; diagnostics may replace STOCK["fallback"]
def _group():
    from sglang.srt.runtime_context import get_parallel

    p = get_parallel()
    if not (p.attn_tp_size == 8 and p.moe_ep_size == 8 and p.moe_ep_rank == p.attn_tp_rank):
        raise ValueError(f"{_NAME} needs TP8/EP8 without attention DP")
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
                         "SGLANG_OPT_ERGO_EP8_REPLICAS", "SGLANG_OPT_ERGO_MEGA_MOE_GEMM_ROUTER_MIN_ROWS")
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
    from sgl_nvidia_mega.ergo.xsx8 import runtime

    world = _group()
    t0 = time.perf_counter()
    for ff in ffns:
        ex = ff.experts
        _check_routing(ff)
        if getattr(ff, "xsx8_weights", None) is not None:
            continue
        if not ff.use_mega_moe or ff.persistent_experts is not None:
            raise ValueError(f"{_NAME} needs MegaMoE without persistent experts")
        if getattr(ex, "_mega_moe_weights_built", False) or ex.w13_weight.dtype != torch.uint8:
            raise ValueError(f"{_NAME} needs the checkpoint MXFP4 layout")
        if tuple(ex.w13_weight.shape) != (32, 4096, 4096) or tuple(ex.w2_weight.shape) != (32, 8192, 2048):
            raise ValueError(f"{_NAME}: unexpected expert shapes {tuple(ex.w13_weight.shape)}")
        ff.xsx8_weights = runtime.reshard(
            ex.w13_weight.data, ex.w13_weight_scale.data, ex.w2_weight.data, ex.w2_weight_scale.data,
            world.world_size, world.all_to_all_single,
        )  # fmt: skip
    torch.cuda.synchronize()
    gib = sum(t.nbytes for ff in ffns for t in ff.xsx8_weights) / 2**30
    logger.info("Ergo exact split experts: resharded %d layers (%.1f GiB) in %.1f s", len(ffns), gib,
                time.perf_counter() - t0)


def _opt(cfg):
    from sgl_nvidia_mega.ergo.xsx8 import runtime

    # Release the dependent launch early when the sum starts beside the expert kernel.
    return cfg.get("opt") or (runtime.OPT | (256 if cfg["sums"] in ("early", "pre") else 0))


@torch.no_grad()
def init(layers):
    """Collective. Bind every MoE layer and check a few against MegaMoE."""
    global _runtime
    import deep_gemm
    from sgl_nvidia_mega.ergo.xsx8 import runtime
    from sglang.srt.layers.moe.mega_moe import _configure_mega_moe_deep_gemm_num_sms

    if _runtime is not None:
        return
    world = _group()
    dev = torch.device("cuda", torch.cuda.current_device())
    setups = [CFG] + [{**CFG, **s} for s in DIAG_SETUPS]
    setups += [{**CFG, **{k: v for k, v in e.items() if k in CFG}} for e in [SERIAL, PLAIN] + [e for *_, e in SCHEDULE]]
    tiles = tuple(sorted({_tile(s, r) for s in setups for r in range(1, CFG["max"] + 1)}))
    kmax = {} if any(s["tile"] == 8 for s in setups) else {8: SMALL}
    opts = tuple(sorted({_opt(s) for s in setups} | {runtime.OPT}))
    with _configure_mega_moe_deep_gemm_num_sms(deep_gemm):
        sms = deep_gemm.get_num_sms()
    rt = runtime.Runtime(world.cpu_group, CFG["max"], dev, tiles=tiles, kmax=kmax, nsend=CFG["nsend"],
                         ctas=CFG["ctas"] or min(sms, 150), sums=CFG["sums"], shape=CFG["shape"],
                         fuse=CFG["fuse"], opts=opts)
    bound = []
    for layer in layers:
        ff = layer.feed_forward
        if getattr(ff, "xsx8_weights", None) is None:
            continue
        _check_routing(ff)
        ff.xsx8 = rt.bind(ff.xsx8_weights, ff.expert_output_norm.scale, ff.rms_norm_eps)
        bound.append(layer)
    _streams["route"] = torch.cuda.Stream(device=dev)
    _self_check(rt, bound, dev, setups)
    _runtime = rt
    logger.info("Ergo exact split experts enabled: %d ranks, %d..%d rows per rank, full-K FC2 over %d channels, "
                "%d SMs, %.0f MiB, cfg %s, schedule %s else %s", rt.W, CFG["min"], rt.cap, rt.nc, rt.ctas,
                rt.nbytes / 2**20, CFG, SCHEDULE, SERIAL)


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-20)).item()


def _tile(cfg, r):
    return cfg["tile"] or (8 if 8 * r <= SMALL else 32)


def front(ff, buf, r, cfg):
    return ff.xsx8.front(buf.x, buf.x_sf, buf.topk_idx, buf.topk_weights, r, _tile(cfg, r), cfg["nsend"])


def run(ff, tile, r, out, cfg, dbg=None, ctas=0, dlv=None):
    """Experts and combine after `front`. `out` is [8r, 8192], or [r, 8192] with dlv="owner" (this rank's rows
    only, as a broadcast_y=False launch). `ctas` overrides the SM count."""
    return ff.xsx8.run(tile, r, out, ctas=ctas or cfg["ctas"], opt=_opt(cfg), sums=cfg["sums"], shape=cfg["shape"],
                       fuse=cfg["fuse"], dbg=dbg, dlv=dlv)


def _self_check(rt, bound, dev, setups):
    """Startup sanity check against MegaMoE's unordered sum. The bitwise proof uses a test-only fixed-order sum."""
    from sglang.srt.layers.moe import ergo_mega_moe as mm

    g = torch.Generator(device=dev).manual_seed(1234 + rt.rank)
    keys = ("tile", "ctas", "nsend", "sums", "shape", "fuse", "opt")
    uniq = list({tuple(s.get(k) for k in keys): s for s in setups}.values())
    worst = 0.0
    for i in sorted({0, len(bound) // 2, len(bound) - 1}):
        layer = bound[i]
        ff = layer.feed_forward
        buf = mm.get_ergo_mega_moe_buffer(ff)
        for r in sorted({min(n, rt.cap) for n in (1, 2, 4, 8, 16, 17, rt.cap)}):
            x = (torch.randn(r, 8192, device=dev, generator=g) * layer.ffn_norm.weight.data).bfloat16()
            mm._route_into_buffer(ff, buf, x, launch_rows=r)
            if r > 2:
                # Padded tail rows, and a wholly idle last rank, carry no routes and must not disturb the rest.
                live = 0 if rt.rank == 7 else r - rt.rank % 2
                buf.topk_idx[live:r] = -1
                buf.topk_weights[live:r] = 0
            y = buf.gathered_y[:8 * r]
            mm._launch(ff, buf, y)
            ref = y.clone()
            err = 0.0
            for s in uniq:
                y.fill_(float("nan"))
                e = _rel(run(ff, front(ff, buf, r, s), r, y, s), ref)
                err = max(err, e if e == e else float("inf"))
            worst = max(worst, err)
            logger.info("Ergo exact split experts check layer#%d rows=%d rel L2 vs MegaMoE %.2e", i, r, err)
    t = torch.tensor([worst], dtype=torch.float64)
    torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MAX, group=rt.world)
    if not t[0] < 1e-3:
        raise RuntimeError(f"Ergo exact split experts disagree with MegaMoE (rel L2 {t[0].item()})")


def _capturing():
    from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode

    return bool(get_is_capture_mode()) or torch.cuda.is_current_stream_capturing()


def plan(ff, x, fb):
    return plan_rows(ff, x.shape[0], fb)


def plan_rows(ff, n, fb):
    """Settings for a forward of `n` rows in total, or None for MegaMoE. Reads only state that is equal on every
    rank. Other callers that route through `_route_into_buffer` use plan_rows, front and run directly."""
    rt = _runtime
    if rt is None or getattr(ff, "xsx8", None) is None or fb is None:
        return None
    mode = fb.forward_mode
    if n == 0 or n % 8 or not (mode.is_decode() or mode.is_target_verify()) or not _capturing():
        return None
    cfg = CFG
    if DIAG is not None:
        o = DIAG()
        if o is None:
            return None
        cfg = {**CFG, **o}
    r = n // 8
    if not cfg["min"] <= r <= min(cfg["max"], rt.cap):
        return None
    if r not in _logged:
        _logged.add(r)
        logger.info("Ergo exact split experts: capturing %d rows per rank", r)
    return cfg


def schedule(cfg, r, split=True):
    """`cfg` with the schedule entry for `r` rows per rank applied."""
    e = PLAIN
    if split:
        e = SERIAL
        if envs.SGLANG_OPT_ERGO_MEGA_MOE_FUSED_GATE.get():
            e = next((e for lo, hi, e in SCHEDULE if lo <= r <= hi), SERIAL)
    return {**cfg, **e, **cfg.get("sched", {})}


def route(ff, buf, rows, r):
    """MegaMoE's routing of this rank's rows. With SGLANG_OPT_ERGO_MEGA_MOE_FUSED_GATE its fused gate, which
    writes the same bits, also serves more than 8 rows per rank."""
    from sglang.srt.layers.moe import ergo_mega_moe as mm

    if r > 8 and envs.SGLANG_OPT_ERGO_MEGA_MOE_FUSED_GATE.get():
        if mm._try_fused_gate_dispatch(ff, buf, rows, ff.compute_router_logits(rows), r):
            return
    STOCK["route"](ff, buf, rows, launch_rows=r)


def _rows(ff, x):
    from sglang.srt.layers.moe import ergo_mega_moe as mm

    r, k = x.shape[0] // 8, _runtime.rank
    buf = mm.get_ergo_mega_moe_buffer(ff)
    return r, buf, x[k * r:(k + 1) * r], buf.gathered_y[:8 * r]


@torch.no_grad()
def forward_split(ff, x, comm, c, ns):
    """`forward_mega_moe_split` on this path: the same shared-expert kernels and push, placed by `c`."""
    from sglang.kernels.ops.communication.fused_all_reduce import push

    r, buf, rows, y = _rows(ff, x)
    main = torch.cuda.current_stream(x.device)
    side = ns["_shared_split_stream"](x.device)
    rs = _streams["route"]

    def up():
        return ns["_up_relu2"](ff.shared_up_proj, x, ns["_UP_RELU2_EARLY_TRIGGER"])

    def down(a):
        return ff.shared_down_proj(a, skip_all_reduce=True)[0].contiguous()

    def send(sh):
        push.ergo_shared_partial_push(comm, sh, num_ctas=c["push"], num_threads=ns["_SHARED_AR_SPLIT_PUSH_THREADS"],
                                      delay_ns=c["delay"] * 1000)

    def start():
        route(ff, buf, rows, r)
        return front(ff, buf, r, c) if c["side"] else None

    def finish(tile):
        ff.xsx8.experts(front(ff, buf, r, c) if tile is None else tile, c["ctas"], _opt(c))

    def comb():
        ff.xsx8.comb(r, y, sums=c["sums"], shape=c["shape"], fuse=c["fuse"])
        main.wait_stream(side)
        return y

    assert c["mode"] in ("serial", "up"), c["mode"]
    rs.wait_stream(main)
    with torch.cuda.stream(rs):
        tile = start()
    x.record_stream(rs)
    a = up()
    if c["mode"] == "up":
        side.wait_stream(main)
        a.record_stream(side)
        main.wait_stream(rs)
        finish(tile)
        with torch.cuda.stream(side):
            send(down(a))
        return comb()
    sh = down(a)
    side.wait_stream(main)
    with torch.cuda.stream(side):
        send(sh)
    sh.record_stream(side)
    main.wait_stream(rs)
    finish(tile)
    return comb()


@torch.no_grad()
def forward_plain(ff, x, c, ns):
    """`_mega_moe_forward` on this path."""
    r, buf, rows, y = _rows(ff, x)
    main = torch.cuda.current_stream(x.device)
    rs = _streams["route"]
    rs.wait_stream(main)
    with torch.cuda.stream(rs):
        route(ff, buf, rows, r)
        tile = front(ff, buf, r, c) if c["side"] else None
    x.record_stream(rs)
    sh, _ = ff.shared_down_proj(ns["_up_relu2"](ff.shared_up_proj, x, ns["_UP_RELU2_EARLY_TRIGGER"]))
    main.wait_stream(rs)
    return sh, run(ff, front(ff, buf, r, c) if tile is None else tile, r, y, c)


def attach(ns):
    """Wrap weight loading and the MegaMoE forward of the sglang.srt.models.ergo namespace `ns`, and the launch
    step of ergo_mega_moe."""
    from sglang.srt.layers.moe import ergo_mega_moe as mm

    lm, moe = ns["ErgoForCausalLM"], ns["ErgoMoEFeedForward"]
    post, pre = lm.post_load_weights, lm.precompile_kernels_after_loading
    plain, split = moe._mega_moe_forward, moe.forward_mega_moe_split
    STOCK.update(route=mm._route_into_buffer, launch=mm._launch, fallback=mm._launch)

    @functools.wraps(post)
    def post_load_weights(self, *a, **kw):
        build_weights([m for m in self.modules() if isinstance(m, moe)])
        return post(self, *a, **kw)

    @functools.wraps(pre)
    def precompile_kernels_after_loading(self, *a, **kw):
        out = pre(self, *a, **kw)
        init(list(self.model.layers))
        return out

    @functools.wraps(plain)
    def _mega_moe_forward(self, x, fb):
        cfg = plan(self, x, fb)
        if cfg is None:
            return plain(self, x, fb)
        return forward_plain(self, x, schedule(cfg, x.shape[0] // 8, False), ns)

    @functools.wraps(split)
    def forward_mega_moe_split(self, x, fb, comm):
        cfg = plan(self, x, fb)
        if cfg is None or not (self.shard_shared_expert and x.dtype == torch.bfloat16):
            return split(self, x, fb, comm)
        return forward_split(self, x, comm, schedule(cfg, x.shape[0] // 8), ns)

    def _launch(module, buf, y, *, broadcast_y=True):
        return STOCK["fallback"](module, buf, y, broadcast_y=broadcast_y)

    lm.post_load_weights = post_load_weights
    lm.precompile_kernels_after_loading = precompile_kernels_after_loading
    moe._mega_moe_forward = _mega_moe_forward
    moe.forward_mega_moe_split = forward_mega_moe_split
    mm._launch = _launch
