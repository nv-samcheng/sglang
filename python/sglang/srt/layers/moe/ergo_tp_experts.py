"""SGLANG_OPT_ERGO_TP_EXPERTS: decode and verify steps of up to SGLANG_OPT_ERGO_TP_EXPERTS_MAX_ROWS rows run
their routed experts on a second, TP-sharded copy of the weights (sgl_nvidia_mega.ergo.tpx). MegaMoE keeps
prefill and larger steps."""

import logging
import os
import time

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

ENABLED = envs.SGLANG_OPT_ERGO_TP_EXPERTS.get()
ACTIVE = ENABLED
MAX_ROWS = envs.SGLANG_OPT_ERGO_TP_EXPERTS_MAX_ROWS.get()
MIN_ROWS = envs.SGLANG_OPT_ERGO_TP_EXPERTS_MIN_ROWS.get()
MODE = envs.SGLANG_OPT_ERGO_TP_EXPERTS_MODE.get()
CTAS = envs.SGLANG_OPT_ERGO_TP_EXPERTS_CTAS.get()
# Rows up to which the router uses the JIT GEMV (one K slice per CTA); cuBLAS above.
GEMV_ROWS = envs.SGLANG_OPT_ERGO_TP_EXPERTS_GEMV_ROWS.get()
# Routing front: auto (per row count), base (front.cuh), fast (fast_front.cuh on the same logits) or fused (with its own router GEMM).
FRONT = envs.SGLANG_OPT_ERGO_TP_EXPERTS_FRONT.get()
_runtime = None


def _router(x, gate):
    from sglang.kernels.ops.gemm.bf16_fp32 import linear_bf16_fp32
    from sglang.kernels.ops.moe.ergo_router_gemv import router_gemv, router_gemv_token_bucket

    m = x.shape[0]
    if m <= min(GEMV_ROWS, 64):
        return router_gemv(x, gate, max_tokens=router_gemv_token_bucket(m), slices_per_cta=1, stage_weights=True)
    return linear_bf16_fp32(x, gate)


def covers(x, fb) -> bool:
    if not ACTIVE or _runtime is None:
        return False
    mode = fb.forward_mode
    return (mode.is_decode() or mode.is_target_verify()) and MIN_ROWS <= x.shape[0] <= MAX_ROWS


def _group():
    from sglang.srt.runtime_context import get_parallel

    p = get_parallel()
    if not (p.attn_tp_size == p.moe_ep_size == p.tp_size == 8 and p.attn_tp_rank == p.moe_ep_rank):
        raise ValueError("SGLANG_OPT_ERGO_TP_EXPERTS needs TP8/EP8")
    from sglang.srt.layers.dp_attention import require_gathered_buffer

    if require_gathered_buffer():
        # There the padding count is each rank's local share, but every rank routes all rows here.
        raise ValueError("SGLANG_OPT_ERGO_TP_EXPERTS needs --disable-attn-tp-gather")
    if torch.cuda.get_device_capability() != (10, 3):
        raise ValueError("SGLANG_OPT_ERGO_TP_EXPERTS needs SM103")
    return p.attn_tp_group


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
    # Run-time expert placement added by other patches moves experts between ranks after the copy is built.
    # The prefill-learned mode is fine when it leaves expert_output_norm.scale in checkpoint order.
    for name in ("SGLANG_OPT_ERGO_EXPERT_BALANCE", "SGLANG_OPT_ERGO_EXPERT_BALANCE_PREFILL"):
        knob = getattr(envs, name, None)
        if knob is not None and knob.get():
            from sglang.srt.layers.moe import ergo_expert_balance

            if not (name.endswith("_PREFILL") and getattr(ergo_expert_balance, "KEEPS_LOGICAL_GAINS", False)):
                plain = False
    if getattr(ff, "replica_plan", None) is not None:
        plain = False
    if not plain:
        raise ValueError(
            "SGLANG_OPT_ERGO_TP_EXPERTS needs plain sigmoid top-8 routing: no expert remapping, "
            "routing override or expert capture"
        )


@torch.no_grad()
def build_weights(ffns):
    """Collective. Call before the quantization method repacks the expert weights."""
    from sgl_nvidia_mega.ergo.tpx import runtime

    group, t0 = _group(), time.perf_counter()
    sparse = None
    if os.environ.get("SGLANG_OPT_ERGO_SPARSE_W2", "0") not in ("", "0"):
        from sgl_nvidia_mega.ergo.tpx.sparse import chain as sparse

        if os.environ.get("SGLANG_OPT_ERGO_PD_OVERLAP", "").strip() not in ("", "0"):
            # The combine kernel needs all of its CTAs resident at once.
            raise ValueError("SGLANG_OPT_ERGO_SPARSE_W2 needs the full GPU and cannot run with SGLANG_OPT_ERGO_PD_OVERLAP")
        sparse.replaces(0, MAX_ROWS)  # validate before packing
    built, refused = [], []
    for ff in ffns:
        ex = ff.experts
        _check_routing(ff)
        if getattr(ff, "tpx_weights", None) is not None:
            continue
        if not (ff.use_mega_moe and ff.shard_shared_expert):
            raise ValueError("SGLANG_OPT_ERGO_TP_EXPERTS needs MegaMoE and TP-sharded shared experts")
        if getattr(ex, "_mega_moe_weights_built", False) or ex.w13_weight.dtype != torch.uint8:
            raise ValueError("SGLANG_OPT_ERGO_TP_EXPERTS needs the checkpoint MXFP4 layout")
        if tuple(ex.w13_weight.shape) != (32, 4096, 4096) or tuple(ex.w2_weight.shape) != (32, 8192, 2048):
            raise ValueError(f"SGLANG_OPT_ERGO_TP_EXPERTS: unexpected expert shapes {tuple(ex.w13_weight.shape)}")
        ff.tpx_weights = runtime.reshard(
            ex.w13_weight.data, ex.w13_weight_scale.data, ex.w2_weight.data, ex.w2_weight_scale.data,
            group.all_to_all_single,
        )  # fmt: skip
        if sparse is not None and sparse.wanted(ex.layer_id):
            ff.tpx_sparse = sparse.build(
                ex.w2_weight.data, ex.w2_weight_scale.data,
                lambda t, d: runtime._exchange(t, d, group.all_to_all_single), group.cpu_group,
            )  # fmt: skip
            (refused if ff.tpx_sparse is None else built).append(ex.layer_id)
    if sparse is not None:
        torch.cuda.synchronize()
        logger.info("Ergo sparse W2: packed %d layers (%.1f GiB); not exactly encodable, kept dense: %s",
                    len(built), sum(t.nbytes for ff in ffns for t in (getattr(ff, "tpx_sparse", None) or ())) / 2**30, refused)
    torch.cuda.synchronize()
    gib = sum(t.nbytes for ff in ffns for t in ff.tpx_weights) / 2**30
    logger.info("Ergo TP experts: resharded %d layers (%.1f GiB) in %.1f s", len(ffns), gib, time.perf_counter() - t0)


@torch.no_grad()
def init(layers, final_norm, shared_fn):
    """Collective. Bind every MoE layer and check a few against MegaMoE."""
    global _runtime
    from sgl_nvidia_mega.ergo.tpx import runtime

    if _runtime is not None:
        return
    group = _group()
    dev = torch.device("cuda", torch.cuda.current_device())
    runtime.WIDE_ROWS = envs.SGLANG_OPT_ERGO_TP_EXPERTS_WIDE_ROWS.get()
    runtime.SCHED = envs.SGLANG_OPT_ERGO_TP_EXPERTS_SCHED.get()
    rt = runtime.Runtime(group.cpu_group, group.rank_in_group, MAX_ROWS, dev)
    if FRONT not in ("auto", "base", "fast", "fused", "fusedlate"):
        raise ValueError(f"SGLANG_OPT_ERGO_TP_EXPERTS_FRONT: unknown front {FRONT}")
    rt.enable_fast_front(FRONT)
    if any(getattr(layer.feed_forward, "tpx_sparse", None) is not None for layer in layers):
        rt.enable_sparse()
    bound = []
    nexts = [layer.attention_norm for layer in layers[1:]] + [final_norm]
    for layer, nxt in zip(layers, nexts):
        ff = layer.feed_forward
        if getattr(ff, "tpx_weights", None) is None:
            continue
        ff.tpx = rt.bind(
            ff.tpx_weights, ff.expert_output_norm.scale, layer.post_ffn_norm.weight,
            layer.post_ffn_residual.branch_coefficient, layer.post_ffn_residual.residual_coefficient,
            nxt.weight, ff.shared_expert_output_norm.scale, ff.rms_norm_eps, ff.routed_scaling_factor,
        )  # fmt: skip
        if getattr(ff, "tpx_sparse", None) is not None:
            rt.sparse.bind(ff.tpx, ff.tpx_sparse, ff.experts.layer_id, ff.rms_norm_eps)
        ff.tpx_shared = lambda x, ff=ff: shared_fn(ff, x)
        ff.tpx_router = lambda x, ff=ff: _router(x, ff.gate_kernel.data)
        gate = ff.gate_kernel.data
        if gate.dtype == torch.bfloat16 and tuple(gate.shape) == (256, 8192) and gate.is_contiguous():
            ff.tpx_router.gate = gate
        bound.append((layer, nxt))
    for layer, _ in bound:
        _check_routing(layer.feed_forward)
    _self_check(bound, shared_fn, dev)
    if rt.sparse is not None:
        _sparse_check([l for l, _ in bound if l.feed_forward.tpx.sp is not None], rt, shared_fn, dev)
        _sparse_release([l.feed_forward for l, _ in bound if l.feed_forward.tpx.sp is not None])
    _runtime = rt
    logger.info(
        "Ergo TP experts enabled: rows %d..%d, mode %s, active %s, FC2 partial bytes %d/%d, MegaMoE scales %s, front %s",
        MIN_ROWS, MAX_ROWS, MODE, ACTIVE, rt.rm.WIDTH, rt.mailbox_bytes, rt.rm.MEGA_SCALE, FRONT,
    )  # fmt: skip


def _reference(ff, x):
    """MegaMoE's routed output and the routes it used, for every row."""
    from sglang.srt.layers.moe import ergo_mega_moe as mm

    buf = mm.get_ergo_mega_moe_buffer(ff)
    m, rank = x.shape[0], _group().rank_in_group
    per = -(-m // 8)
    rows = x[rank * per : min((rank + 1) * per, m)]
    mm._route_into_buffer(ff, buf, rows)
    ids = torch.full((per, 8), -1, dtype=torch.int32, device=x.device)
    wts = torch.zeros((per, 8), dtype=torch.float32, device=x.device)
    ids[: rows.shape[0]] = buf.topk_idx[: rows.shape[0]].to(torch.int32)
    wts[: rows.shape[0]] = buf.topk_weights[: rows.shape[0]].float()
    y = buf.gathered_y[: 8 * per]
    mm._launch(ff, buf, y)
    out = y[:m].clone()
    return out, _group().all_gather(ids, dim=0)[:m].contiguous(), _group().all_gather(wts, dim=0)[:m].contiguous()


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-20)).item()


def _self_check(bound, shared_fn, dev):
    from sglang.kernels.ops.layernorm.ergo_norm_residual import ergo_moe_out_norm_residual_norm

    g = torch.Generator(device=dev).manual_seed(1234)
    worst = worst_routed = 0.0
    for i in sorted({0, len(bound) // 2, len(bound) - 1}):
        layer, nxt = bound[i]
        ff = layer.feed_forward
        for m in sorted({min(n, MAX_ROWS) for n in (8, 16, 27, 32, 48, MAX_ROWS)}):
            x = (torch.randn(m, 8192, device=dev, generator=g) * ff_scale(layer)).bfloat16()
            res = torch.randn(m, 8192, device=dev, generator=g)
            routed, ref_ids, ref_wts = _reference(ff, x)
            # Same routes: only the order of FP32 sums differs from MegaMoE.
            err_r = _rel(ff.tpx.routed(x, ref_ids, ref_wts), routed)
            if m > 8:
                # Padded tail rows carry no routes and must not disturb the live ones.
                live = m - 5
                padded = ref_ids.clone()
                padded[live:] = -1
                got_r = ff.tpx.routed(x, padded, ref_wts)
                err_r = max(err_r, _rel(got_r[:live], routed[:live]))
                if got_r[live:].any():
                    err_r = float("inf")
            sh = _group().all_reduce(shared_fn(ff, x).clone())
            want, _ = ergo_moe_out_norm_residual_norm(
                sh, routed, res, shared_norm_weight=ff.shared_expert_output_norm.scale,
                branch_norm_weight=layer.post_ffn_norm.weight,
                branch_coefficient=layer.post_ffn_residual.branch_coefficient,
                residual_coefficient=layer.post_ffn_residual.residual_coefficient,
                next_norm_weight=nxt.weight, eps=ff.rms_norm_eps,
            )  # fmt: skip
            got, _ = ff.tpx.forward(x, res, ff.tpx_router, ff.router_bias.data, ff.tpx_shared, inplace=False)
            # Every rank routes on its own; the exchange needs identical routes everywhere.
            ids = ff.tpx.rt.ids[:m].contiguous()
            every = _group().all_gather(ids, dim=0).view(8, m, 8)
            if not torch.equal(every, every[:1].expand_as(every)):
                raise RuntimeError("Ergo TP experts: ranks disagree on routing")
            flips = int((ids.sort(-1).values != ref_ids.sort(-1).values).any(-1).sum())
            # Compare the added branch only.
            rc = layer.post_ffn_residual.residual_coefficient
            err = _rel(got - rc * res, want - rc * res)
            worst, worst_routed = max(worst, err), max(worst_routed, err_r)
            if not (err == err and err_r == err_r):
                worst = float("nan")
            logger.info(
                "Ergo TP experts check layer#%d rows=%d rel L2 vs MegaMoE: routed %.2e, branch %.2e, rows rerouted %d",
                i, m, err_r, err, flips,
            )  # fmt: skip
    if not (worst_routed < 1e-3 and worst < 0.1):
        raise RuntimeError(f"Ergo TP experts disagree with MegaMoE (rel L2 routed {worst_routed}, branch {worst})")


def _sparse_check(layers, rt, shared_fn, dev):
    """Sparse W2 against the dense TP-expert kernel on identical routes, then the fallback path."""
    from sgl_nvidia_mega.ergo.tpx.sparse import chain

    g = torch.Generator(device=dev).manual_seed(4321)
    ch = rt.sparse
    worst = worst_b = 0.0
    saved = chain.ACTIVE, chain.PLAN, chain.V2, chain.FRAG
    chain.ACTIVE, chain.PLAN = True, "0-999:1"
    combos = [saved[2:]]
    for chain.V2, chain.FRAG in combos:
        for i in sorted({0, len(layers) // 2, len(layers) - 1}):
            layer = layers[i]
            ff = layer.feed_forward
            for m in sorted({min(n, ch.rows) for n in (13, 32, 48, ch.rows)}):
                x = (torch.randn(m, 8192, device=dev, generator=g) * ff_scale(layer)).bfloat16()
                _, ids, wts = _reference(ff, x)
                ref = ff.tpx.routed(x, ids, wts).clone()
                n0 = ch.fallbacks()
                err = _rel(ff.tpx.routed_sparse(x, ids, wts)[1], ref)
                nfb = ch.fallbacks() - n0
                live = m - 5
                padded = ids.clone()
                padded[live:] = -1
                got = ff.tpx.routed_sparse(x, padded, wts)[1]
                err = max(err, _rel(got[:live], ref[:live]))
                if got[live:].any():
                    err = float("inf")
                ch.sc.ov[2] = 1
                err_f = _rel(ff.tpx.routed_sparse(x, ids, wts)[1], ref)
                ch.sc.ov[2] = 0
                res = torch.randn(m, 8192, device=dev, generator=g)
                args = (x, res, ff.tpx_router, ff.router_bias.data, ff.tpx_shared)
                chain.ACTIVE = False
                want, _ = ff.tpx.forward(*args, inplace=False)
                chain.ACTIVE = True
                have, _ = ff.tpx.forward(*args, inplace=False)
                rc = layer.post_ffn_residual.residual_coefficient
                err_b = _rel(have - rc * res, want - rc * res)
                logger.info("Ergo sparse W2 check v2=%d frag=%d layer %d rows=%d rel L2 vs dense: routed %.2e, fallback %.2e, branch %.2e, fallback tiles %d",
                            chain.V2, chain.FRAG, ff.experts.layer_id, m, err, err_f, err_b, nfb)
                worst = max(worst, err if err == err else 1.0, err_f if err_f == err_f else 1.0)
                worst_b = max(worst_b, err_b if err_b == err_b else 1.0)
    chain.ACTIVE, chain.PLAN, chain.V2, chain.FRAG = saved
    ch.sc.ov[1] = 0
    if getattr(ch, "mon", None) is not None:
        ch.mon[0] = 0
    if not (worst < 1e-3 and worst_b < 1e-2):
        raise RuntimeError(f"Ergo sparse W2 disagrees with the dense kernel (rel L2 routed {worst}, branch {worst_b})")
    logger.info("Ergo sparse W2 enabled: %d layers, plan %s, max rows %d, active %s", len(layers), chain.PLAN, ch.rows, chain.ACTIVE)


def _sparse_release(ffns):
    """After both startup checks, free the dense W2 copy of the layers that will always run sparse."""
    from sgl_nvidia_mega.ergo.tpx.sparse import chain

    only, freed = [], 0
    for ff in ffns:
        sp = ff.tpx.sp
        if chain.replaces(sp.lid, MAX_ROWS):
            freed += ff.tpx.w[2].nbytes + ff.tpx.w[3].nbytes
            ff.tpx.w = ff.tpx_weights = (*ff.tpx.w[:2], None, None)
            sp.fc1w, sp.only = (*ff.tpx.w[:2], *ff.tpx.w[:2]), True
            only.append(sp.lid)
    if only:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        logger.info("Ergo sparse W2 replaces the dense W2 copy on %d layers (%.1f GiB freed): %s", len(only), freed / 2**30, only)


def ff_scale(layer):
    return layer.ffn_norm.weight.data


def forward(ff, x, res):
    count, _ = ff.topk_router.routing_inputs()
    if count is not None and (count.dtype != torch.int32 or not count.is_cuda):
        count = count.to(device=x.device, dtype=torch.int32)
    _runtime.front_mode = FRONT
    return ff.tpx.forward(
        x.contiguous(), res, ff.tpx_router, ff.router_bias.data, ff.tpx_shared, count, MODE, CTAS
    )
