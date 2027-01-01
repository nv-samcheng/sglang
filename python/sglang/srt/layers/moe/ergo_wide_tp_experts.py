"""SGLANG_OPT_ERGO_WIDE_TP_EXPERTS: under attention DP (SGLANG_OPT_ERGO_MEGA_MOE_DP) with 2 or 4 groups of
TP8, captured decode and verify steps of up to SGLANG_OPT_ERGO_WIDE_TP_EXPERTS_MAX_ROWS rows per group run their
routed experts on a second copy of the weights (sgl_nvidia_mega.ergo.wtx). Each group keeps its own experts,
TP8-sharded inside the group. MegaMoE keeps eager forwards and larger steps."""

import functools
import logging
import sys
import time

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_NAME = "SGLANG_OPT_ERGO_WIDE_TP_EXPERTS"
ENABLED = envs.SGLANG_OPT_ERGO_WIDE_TP_EXPERTS.get()
MAX_ROWS = envs.SGLANG_OPT_ERGO_WIDE_TP_EXPERTS_MAX_ROWS.get()
MODE = envs.SGLANG_OPT_ERGO_WIDE_TP_EXPERTS_MODE.get()
CTAS = envs.SGLANG_OPT_ERGO_WIDE_TP_EXPERTS_CTAS.get()
TILE = envs.SGLANG_OPT_ERGO_WIDE_TP_EXPERTS_TILE.get()
_runtime = None
_logged = set()


def _groups():
    from sglang.srt.layers.moe import ergo_mega_moe as mm
    from sglang.srt.runtime_context import get_parallel

    p = get_parallel()
    if not (getattr(mm, "_DP", None) is not None and p.attn_tp_size == 8 and p.moe_ep_size in (16, 32)
            and p.moe_ep_rank == p.attn_dp_rank * 8 + p.attn_tp_rank):
        raise ValueError(f"{_NAME} needs SGLANG_OPT_ERGO_MEGA_MOE_DP with 2 or 4 attention-TP8 groups")
    if torch.cuda.get_device_capability() != (10, 3):
        raise ValueError(f"{_NAME} needs SM103")
    if MODE not in ("overlap", "serial") or TILE not in (0, 8, 16, 32) or not 0 <= CTAS <= 152:
        raise ValueError(f"{_NAME}: MODE overlap|serial, TILE 0|8|16|32, CTAS 0..152")
    return p.moe_ep_group, p.attn_tp_group


def _max_rows():
    from sglang.srt.runtime_context import get_parallel

    ng = get_parallel().moe_ep_size // 8
    # Up to here this path beats tuned wide-EP MegaMoE inside row-sharded verify (DS7).
    rows = MAX_ROWS or (56 if ng == 4 else 80)
    return min(rows, 512 // ng) // 8 * 8


def covers(n, fb) -> bool:
    """Whether every EP rank takes this path. Reads only state that is equal on all ranks."""
    if _runtime is None:
        return False
    if not (8 <= n <= _runtime.cap and n % 8 == 0):
        return False
    mode = fb.forward_mode
    if not (mode.is_decode() or mode.is_target_verify()):
        return False
    from sglang.srt.layers.moe import ergo_mega_moe as mm

    if not mm._capturing():
        return False
    counts = getattr(fb, "global_num_tokens_cpu", None)
    ok = (
        counts is not None and len(counts) == _runtime.ng and all(int(c) == n for c in counts)
        and not getattr(fb, "is_extend_in_batch", False)
        and not getattr(fb, "dp_spec_prefill_coordination_applied", False)
        and getattr(fb, "num_token_non_padded", None) is not None
        and bool(getattr(fb, "attn_tp_sequence_sharded", False))
    )  # fmt: skip
    if ok not in _logged:
        _logged.add(ok)
        if ok:
            logger.info("Ergo wide TP experts: capturing %d rows per group", n)
        else:
            logger.warning("Ergo wide TP experts: %d rows (groups %s) stay on MegaMoE", n, counts)
    return ok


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
    # Run-time expert placement or replicas added by other patches would move experts after the copy is built.
    for name in ("SGLANG_OPT_ERGO_EXPERT_BALANCE", "SGLANG_OPT_ERGO_EXPERT_BALANCE_PREFILL",
                 "SGLANG_OPT_ERGO_EP8_REPLICAS"):
        knob = getattr(envs, name, None)
        if knob is not None and knob.get():
            plain = False
    if getattr(ff, "replica_plan", None) is not None:
        plain = False
    if not plain:
        raise ValueError(
            "SGLANG_OPT_ERGO_WIDE_TP_EXPERTS needs plain sigmoid top-8 routing: no expert remapping, "
            "routing override or expert capture"
        )



@torch.no_grad()
def build_weights(ffns):
    """Collective. Call before the quantization method repacks the expert weights."""
    from sgl_nvidia_mega.ergo.wtx import wruntime

    world, group = _groups()
    t0 = time.perf_counter()
    per = 256 // world.world_size
    for ff in ffns:
        ex = ff.experts
        _check_routing(ff)
        if getattr(ff, "wtx_weights", None) is not None:
            continue
        if not (ff.use_mega_moe and ff.shard_shared_expert):
            raise ValueError(f"{_NAME} needs MegaMoE and TP-sharded shared experts")
        if getattr(ex, "_mega_moe_weights_built", False) or ex.w13_weight.dtype != torch.uint8:
            raise ValueError(f"{_NAME} needs the checkpoint MXFP4 layout")
        if tuple(ex.w13_weight.shape) != (per, 4096, 4096) or tuple(ex.w2_weight.shape) != (per, 8192, 2048):
            raise ValueError(f"{_NAME}: unexpected expert shapes {tuple(ex.w13_weight.shape)}")
        ff.wtx_weights = wruntime.reshard(
            ex.w13_weight.data, ex.w13_weight_scale.data, ex.w2_weight.data, ex.w2_weight_scale.data,
            group.all_to_all_single,
        )  # fmt: skip
    torch.cuda.synchronize()
    gib = sum(t.nbytes for ff in ffns for t in ff.wtx_weights) / 2**30
    logger.info("Ergo wide TP experts: resharded %d layers (%.1f GiB) in %.1f s", len(ffns), gib,
                time.perf_counter() - t0)


@torch.no_grad()
def init(layers, final_norm, shared_fn):
    """Collective. Bind every MoE layer and check a few against MegaMoE."""
    global _runtime
    from sgl_nvidia_mega.ergo.wtx import wruntime

    if _runtime is not None:
        return
    world, group = _groups()
    dev = torch.device("cuda", torch.cuda.current_device())
    rt = wruntime.WRuntime(world.cpu_group, group.cpu_group, _max_rows(), dev)
    bound = []
    nexts = [layer.attention_norm for layer in layers[1:]] + [final_norm]
    for layer, nxt in zip(layers, nexts):
        ff = layer.feed_forward
        if getattr(ff, "wtx_weights", None) is None:
            continue
        _check_routing(ff)
        ff.wtx = rt.bind(
            ff.wtx_weights, ff.expert_output_norm.scale,
            (layer.post_ffn_norm.weight, layer.post_ffn_residual.branch_coefficient,
             layer.post_ffn_residual.residual_coefficient, nxt.weight, ff.shared_expert_output_norm.scale),
            ff.rms_norm_eps, ff.routed_scaling_factor,
        )  # fmt: skip
        ff.wtx_shared = lambda x, ff=ff: shared_fn(ff, x)
        bound.append((layer, nxt))
    _self_check(rt, bound, shared_fn, dev)
    _runtime = rt
    logger.info("Ergo wide TP experts enabled: %d groups x TP8, rows 8..%d per group, mode %s, "
                "FC2 partial bytes %d/%d, MegaMoE scales %s", rt.ng, rt.cap, MODE, rt.rm.WIDTH, rt.mailbox_bytes,
                rt.rm.MEGA_SCALE)


def _reference(ff, x):
    """MegaMoE's routed output and the routes it used, for every row of this group."""
    from sglang.srt.layers.moe import ergo_mega_moe as mm

    _, group = _groups()
    topo = mm._DP
    buf = mm.get_ergo_mega_moe_buffer(ff)
    per = x.shape[0] // 8
    rows = x[topo.attn_rank * per:(topo.attn_rank + 1) * per]
    mm._route_into_buffer(ff, buf, rows)
    ids = buf.topk_idx[:per].to(torch.int32).clone()
    wts = buf.topk_weights[:per].float().clone()
    y = buf.gathered_y[:topo.num_ranks * per]
    mm._launch(ff, buf, y)
    out = y[topo.base * per:(topo.base + 8) * per].clone()
    return out, group.all_gather(ids, dim=0).contiguous(), group.all_gather(wts, dim=0).contiguous()


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-20)).item()


def _self_check(rt, bound, shared_fn, dev):
    from sglang.kernels.ops.layernorm.ergo_norm_residual import ergo_moe_out_norm_residual_norm

    world, group = _groups()
    g = torch.Generator(device=dev).manual_seed(1234 + rt.g)
    worst = worst_routed = 0.0
    for i in sorted({0, len(bound) // 2, len(bound) - 1}):
        layer, nxt = bound[i]
        ff = layer.feed_forward
        for m in sorted({min(n, rt.cap) for n in (8, 16, 32, 48, rt.cap)}):
            x = (torch.randn(m, 8192, device=dev, generator=g) * layer.ffn_norm.weight.data).bfloat16()
            res = torch.randn(m, 8192, device=dev, generator=g)
            routed, ref_ids, ref_wts = _reference(ff, x)
            # Same routes: only the order of FP32 sums differs from MegaMoE.
            err_r = _rel(ff.wtx.routed(x, ref_ids, ref_wts), routed)
            if m == rt.cap:
                err_r = max(err_r, _rel(ff.wtx.routed(x, ref_ids, ref_wts, tile=32), routed))
            if m > 8:
                # Padded tail rows, and a wholly idle last group, carry no routes and must not disturb the rest.
                live = 0 if rt.g == rt.ng - 1 else m - 5 - rt.g
                padded = ref_ids.clone()
                padded[live:] = -1
                got_r = ff.wtx.routed(x, padded, ref_wts)
                if live:
                    err_r = max(err_r, _rel(got_r[:live], routed[:live]))
                if got_r[live:].any():
                    err_r = float("inf")
            sh = group.all_reduce(shared_fn(ff, x).clone())
            want, _ = ergo_moe_out_norm_residual_norm(
                sh, routed, res, shared_norm_weight=ff.shared_expert_output_norm.scale,
                branch_norm_weight=layer.post_ffn_norm.weight,
                branch_coefficient=layer.post_ffn_residual.branch_coefficient,
                residual_coefficient=layer.post_ffn_residual.residual_coefficient,
                next_norm_weight=nxt.weight, eps=ff.rms_norm_eps,
            )  # fmt: skip
            got, _ = ff.wtx.forward(x, res, ff.compute_router_logits, ff.router_bias.data, ff.wtx_shared,
                                    inplace=False)
            mine = slice(rt.s, m, 8)
            flips = int((rt.ids[:m][mine].sort(-1).values != ref_ids[mine].sort(-1).values).any(-1).sum())
            rc = layer.post_ffn_residual.residual_coefficient
            err = _rel(got - rc * res, want - rc * res)
            worst, worst_routed = max(worst, err), max(worst_routed, err_r)
            if not (err == err and err_r == err_r):
                worst = worst_routed = float("inf")
            logger.info(
                "Ergo wide TP experts check layer#%d rows=%d rel L2 vs MegaMoE: routed %.2e, branch %.2e, "
                "owned rows rerouted %d", i, m, err_r, err, flips,
            )  # fmt: skip
    t = torch.tensor([worst_routed, worst], dtype=torch.float64)
    torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MAX, group=world.cpu_group)
    if not (t[0] < 1e-3 and t[1] < 0.1):
        raise RuntimeError(f"Ergo wide TP experts disagree with MegaMoE (rel L2 routed {t[0]}, branch {t[1]})")


def forward(ff, x, res, fb):
    count = fb.num_token_non_padded
    if count.dtype != torch.int32:
        count = count.to(torch.int32)
    return ff.wtx.forward(
        x.contiguous(), res, ff.compute_router_logits, ff.router_bias.data, ff.wtx_shared, count, MODE, CTAS, TILE,
    )  # fmt: skip


def _beside_chain(ff, x, res, fb):
    """`forward` in a tree that also carries the TP8 experts, whose `forward` ergo_attn_chain wrapped."""
    ch = sys.modules.get("sglang.srt.layers.attention.ergo_attn_chain")
    if ch is None or not getattr(ch, "_active", False) or "shared" not in getattr(ch, "STAGES", ()):
        return forward(ff, x, res, fb)
    ch._beside = True
    try:
        return forward(ff, x, res, fb)
    finally:
        ch._beside = False


def _direct(ff, x, res, fb):
    return forward(ff, x, res, fb)  # late lookup: wrappers of `forward` apply


_call = _direct


def attach(ns):
    """Wrap the entry points of the sglang.srt.models.ergo namespace `ns`."""
    lm, block, moe = ns["ErgoForCausalLM"], ns["ErgoBlock"], ns["ErgoMoEFeedForward"]
    post, pre, fwd = lm.post_load_weights, lm.precompile_kernels_after_loading, block.forward

    def shared(ff, x):
        """This rank's shared-expert partial."""
        h = ns["_up_relu2"](ff.shared_up_proj, x, ns["_UP_RELU2_EARLY_TRIGGER"])
        return ff.shared_down_proj(h, skip_all_reduce=True)[0]

    @functools.wraps(post)
    def post_load_weights(self, *a, **kw):
        build_weights([m for m in self.modules() if isinstance(m, moe)])
        return post(self, *a, **kw)

    @functools.wraps(pre)
    def precompile_kernels_after_loading(self, *a, **kw):
        out = pre(self, *a, **kw)
        init(list(self.model.layers), self.model.norm, shared)
        return out

    @functools.wraps(fwd)
    def block_forward(self, res, x, next_norm, pos, fb, sp=None, ar_comm=None, ar_two_shot=False, ar_split=None,
                      **kw):
        ff = self.feed_forward
        if sp is not None or kw or getattr(ff, "wtx", None) is None or not covers(x.shape[0], fb):
            return fwd(self, res, x, next_norm, pos, fb, sp, ar_comm, ar_two_shot, ar_split, **kw)
        bd = (self.post_attention_norm, self.post_attention_residual, self.ffn_norm)
        if ar_comm is not None:
            partial = self.attention(x, pos, fb, skip_all_reduce=True)
            res, ffn_in = ns["_ar_norm_boundary"](ar_comm, partial, res, *bd, ar_two_shot)
        else:
            res, ffn_in = ns["_blend"](self.attention(x, pos, fb, sp), res, *bd)
        return _call(ff, ffn_in, res, fb)

    global _call
    if "_tpx" not in ns:
        # ergo_attn_chain wraps `_tpx.forward` to run its shared-expert stage beside the routed experts.
        ns["_tpx"] = sys.modules[__name__]
        _call = _direct
    else:
        _call = _beside_chain

    lm.post_load_weights = post_load_weights
    lm.precompile_kernels_after_loading = precompile_kernels_after_loading
    block.forward = block_forward
