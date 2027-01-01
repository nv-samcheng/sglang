"""SGLANG_OPT_ERGO_SPLIT_EXPERTS: under attention DP (SGLANG_OPT_ERGO_MEGA_MOE_DP) with 2 groups of TP8,
row-sharded verify passes (ergo_sp_verify) of up to `max` rows per rank run
their routed experts on a second copy of the weights, split over every EP rank by channel
(sgl_nvidia_mega.ergo.spx). MegaMoE keeps all other passes."""

import functools
import json
import logging
import os
import time

import torch

logger = logging.getLogger(__name__)

_NAME = "SGLANG_OPT_ERGO_SPLIT_EXPERTS"
ENABLED = os.environ.get(_NAME, "0").lower() in ("1", "true")
# SGLANG_OPT_ERGO_SPLIT_EXPERTS_CFG, an optional JSON object: min, max (rows per rank; max 0 = 28), ctas (0 = the
# SMs SP verify gives MegaMoE), tile (0 = auto), small (global rows up to which 8-row tiles run), nsend,
# sms ("16:144": up to 16 rows per rank run on 144 SMs and leave the rest to the shared expert; "" keeps SP verify's).
CFG = {"max": 0, "min": 1, "ctas": 0, "tile": 0, "small": 160, "nsend": 16, "sms": "16:144"}
_user = json.loads(os.environ.get(_NAME + "_CFG", "") or "{}")
if set(_user) - set(CFG):
    raise ValueError(f"{_NAME}_CFG: unknown keys {sorted(set(_user) - set(CFG))}")
CFG.update(_user)
_SMS = sorted(tuple(int(v) for v in it.split(":")) for it in CFG["sms"].split(",") if it)
if (CFG["tile"] not in (0, 8, 16, 32) or not 0 <= CFG["ctas"] <= 152 or not 1 <= CFG["nsend"] <= 128
        or CFG["min"] < 1 or CFG["max"] < 0 or any(s and not 64 <= s <= 148 for _, s in _SMS)):
    raise ValueError(f"{_NAME}_CFG: tile 0|8|16|32, ctas 0..152, nsend 1..128, sms 64..148")
_runtime = None
_logged = set()


def _group():
    from sglang.srt.layers.moe import ergo_mega_moe as mm
    from sglang.srt.runtime_context import get_parallel

    p = get_parallel()
    if not (getattr(mm, "_DP", None) is not None and p.attn_tp_size == 8 and p.moe_ep_size == 16
            and p.moe_ep_rank == p.attn_dp_rank * 8 + p.attn_tp_rank):
        raise ValueError(f"{_NAME} needs SGLANG_OPT_ERGO_MEGA_MOE_DP with 2 attention-TP8 groups")
    if torch.cuda.get_device_capability() != (10, 3):
        raise ValueError(f"{_NAME} needs SM103")
    return p.moe_ep_group


def _check_routing(ff):
    """The front implements plain sigmoid top-8 on logical expert ids only."""
    from sglang.srt.layers.moe.topk import can_postprocess_precomputed_topk
    from sglang.srt.runtime_context import get_exec
    from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer

    router = ff.topk_router
    cfg = router.topk_config
    plain = (
        cfg.top_k == 8 and cfg.scoring_func == "sigmoid" and cfg.renormalize
        and cfg.apply_routed_scaling_factor_on_output and cfg.routed_scaling_factor == ff.routed_scaling_factor
        and cfg.correction_bias is not None
        and cfg.custom_routing_function is None and not cfg.use_grouped_topk and not router.enable_waterfill
        and can_postprocess_precomputed_topk(cfg)
        and get_exec().moe.expert_distribution_recorder_mode is None and get_global_experts_capturer() is None
        and get_exec().moe.ep_dispatch_algorithm is None and get_exec().moe.init_expert_location == "trivial" and not get_exec().moe.enable_eplb
    )  # fmt: skip
    if not plain:
        raise ValueError(
            "SGLANG_OPT_ERGO_SPLIT_EXPERTS needs plain sigmoid top-8 routing: no expert remapping, "
            "routing override or expert capture"
        )


    # Run-time expert placement or replicas added by other patches would move experts after the copy is built.
    from sglang.srt.environ import envs

    moved = [k for k in ("SGLANG_OPT_ERGO_EXPERT_BALANCE", "SGLANG_OPT_ERGO_EXPERT_BALANCE_PREFILL", "SGLANG_OPT_ERGO_EP8_REPLICAS")
             if getattr(envs, k, None) is not None and getattr(envs, k).get()]
    from sglang.srt.layers.moe import ergo_mega_moe as mm

    if moved or getattr(ff, "replica_plan", None) is not None or getattr(mm, "_BALANCE", None) is not None:
        raise ValueError(f"{_NAME} keeps experts in checkpoint order; disable {moved or 'expert replicas or placement'}")

@torch.no_grad()
def build_weights(ffns):
    """Collective. Call before the quantization method repacks the expert weights."""
    from sgl_nvidia_mega.ergo.spx import runtime

    world = _group()
    t0 = time.perf_counter()
    per = 256 // world.world_size
    for ff in ffns:
        ex = ff.experts
        _check_routing(ff)
        if getattr(ff, "spx_weights", None) is not None:
            continue
        if not ff.use_mega_moe:
            raise ValueError(f"{_NAME} needs MegaMoE")
        if getattr(ex, "_mega_moe_weights_built", False) or ex.w13_weight.dtype != torch.uint8:
            raise ValueError(f"{_NAME} needs the checkpoint MXFP4 layout")
        if tuple(ex.w13_weight.shape) != (per, 4096, 4096) or tuple(ex.w2_weight.shape) != (per, 8192, 2048):
            raise ValueError(f"{_NAME}: unexpected expert shapes {tuple(ex.w13_weight.shape)}")
        ff.spx_weights = runtime.reshard(
            ex.w13_weight.data, ex.w13_weight_scale.data, ex.w2_weight.data, ex.w2_weight_scale.data,
            world.world_size, world.all_to_all_single,
        )  # fmt: skip
    torch.cuda.synchronize()
    gib = sum(t.nbytes for ff in ffns for t in ff.spx_weights) / 2**30
    logger.info("Ergo split experts: resharded %d layers (%.1f GiB) in %.1f s", len(ffns), gib, time.perf_counter() - t0)


@torch.no_grad()
def init(layers):
    """Collective. Bind every MoE layer and check a few against MegaMoE."""
    global _runtime
    from sgl_nvidia_mega.ergo.spx import runtime

    if _runtime is not None:
        return
    world = _group()
    dev = torch.device("cuda", torch.cuda.current_device())
    limit = runtime.MAX_TOTAL // world.world_size
    cap = min(CFG["max"] or 28, limit)
    tiles = (CFG["tile"],) if CFG["tile"] else (8, 32)
    rt = runtime.Runtime(world.cpu_group, cap, dev, tiles=tiles, small=CFG["small"], nsend=CFG["nsend"])
    bound = []
    for layer in layers:
        ff = layer.feed_forward
        if getattr(ff, "spx_weights", None) is None:
            continue
        _check_routing(ff)
        ff.spx = rt.bind(ff.spx_weights, ff.expert_output_norm.scale, ff.router_bias, ff.rms_norm_eps,
                         ff.routed_scaling_factor)
        bound.append(layer)
    _self_check(rt, bound, dev)
    _runtime = rt
    logger.info("Ergo split experts enabled: %d ranks, %d..%d rows per rank, full-K FC2 over %d channels, %.0f MiB, cfg %s",
                rt.W, CFG["min"], cap, rt.nc, rt.nbytes / 2**20, CFG)


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-20)).item()


def _self_check(rt, bound, dev):
    from sglang.srt.layers.moe import ergo_mega_moe as mm

    g = torch.Generator(device=dev).manual_seed(1234 + rt.rank)
    worst = 0.0
    for i in sorted({0, len(bound) // 2, len(bound) - 1}):
        layer = bound[i]
        ff = layer.feed_forward
        buf = mm.get_ergo_mega_moe_buffer(ff)
        for r in sorted({min(n, rt.cap) for n in (2, 4, 8, 16, rt.cap)}):
            x = (torch.randn(r, 8192, device=dev, generator=g) * layer.ffn_norm.weight.data).bfloat16()
            mm._route_into_buffer(ff, buf, x, launch_rows=r)
            ids = buf.topk_idx[:r].clone()
            wts = buf.topk_weights[:r].float().clone()
            ref = torch.empty_like(x)
            mm._launch(ff, buf, ref, broadcast_y=False)
            # Same routes: only the order of FP32 sums differs from MegaMoE.
            err = max(_rel(ff.spx(x, ids, wts, tile=t), ref) for t in rt.tiles)
            logits = ff.compute_router_logits(x)
            got = ff.spx(x, logits, dbg=True)
            mine = rt.dbg[:r].long()
            flip = (mine.sort(-1).values != ids.sort(-1).values).any(-1)
            same = ~flip
            err_f = _rel(got[same], ref[same]) if same.any() else 0.0
            # Padded tail rows, and wholly idle ranks, carry no routes and must not disturb the rest.
            live = 0 if rt.rank >= rt.W - 4 else max(r - 1 - rt.rank % 3, 0)
            nv = torch.tensor([live], dtype=torch.int32, device=dev)
            pad = ff.spx(x, ids, wts, nv)
            if live:
                err = max(err, _rel(pad[:live], ref[:live]))
            if pad[live:].any() or err != err or err_f != err_f:
                err = float("inf")
            worst = max(worst, err, err_f)
            logger.info("Ergo split experts check layer#%d rows=%d rel L2 vs MegaMoE %.2e, fused gate %.2e, rerouted %d",
                        i, r, err, err_f, int(flip.sum()))
    t = torch.tensor([worst], dtype=torch.float64)
    torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MAX, group=rt.world)
    if not t[0] < 2e-3:
        raise RuntimeError(f"Ergo split experts disagree with MegaMoE (rel L2 {t[0].item()})")


def plan(cfg, rows):
    """Settings for a row-sharded pass of `rows` rows per rank, or None for MegaMoE. Equal on every rank.
    May adjust the SM split in `cfg`."""
    rt = _runtime
    if rt is None or not (CFG["min"] <= rows <= rt.cap):
        return None
    if cfg["over"]:
        cfg["fork"] = 0  # the shared expert starts beside routing
    for hi, sms in _SMS:
        if rows <= hi:
            if sms and cfg["over"] and cfg["g"] == 8 and cfg["sms"] + cfg["gsms"] == 152:
                cfg["gsms"] += cfg["sms"] - sms
                cfg["sms"] = sms
            break
    if rows not in _logged:
        _logged.add(rows)
        logger.info("Ergo split experts: capturing %d rows per rank on %d SMs", rows, CFG["ctas"] or cfg["sms"] or 152)
    return CFG


def route(ff, x, live, o, logits_fn):
    """Route this rank's rows and start the exchange."""
    return ff.spx.front(x, logits_fn(x), None, live, o["tile"])


def run(ff, tile, out, o, sms):
    return ff.spx.run(tile, out, o["ctas"] or sms or 152)


def attach(ns):
    """Wrap weight loading of the sglang.srt.models.ergo namespace `ns`."""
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
