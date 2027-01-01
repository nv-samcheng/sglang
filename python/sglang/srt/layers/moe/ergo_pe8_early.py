# SPDX-License-Identifier: Apache-2.0
"""Shorter critical path through the eight-row TP8 boundaries of Ergo.

SGLANG_OPT_ERGO_PE8_EARLY_SHARED (needs SGLANG_OPT_ERGO_PE8_FRONT): the shared
expert's partial is pushed from inside the experts kernel, and the boundary
normalizes it while the routed partials travel.
SGLANG_OPT_ERGO_AR_NORM_SMALL_ATTN: the attention boundary clears its slots early
and commits once per row.

Both keep the stock arithmetic and sum order. A startup check compares each with
the stock path and turns off whatever differs on any rank.
"""

import logging

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)
H = 8192

# Active settings; a same-boot A/B may switch them between graph captures.
MODE = envs.SGLANG_OPT_ERGO_PE8_EARLY_SHARED.get()
ATTN = envs.SGLANG_OPT_ERGO_AR_NORM_SMALL_ATTN.get()
STATE = None
TRIED = False


def _agree(group, ok):
    v = torch.tensor([int(bool(ok))], dtype=torch.int32)
    torch.distributed.all_reduce(v, op=torch.distributed.ReduceOp.MIN, group=group)
    return bool(v.item())


def _differ(a, b):
    t = {2: torch.int16, 4: torch.int32}[a.element_size()]
    return int((a.contiguous().view(t) != b.contiguous().view(t)).sum())


class _State:
    def __init__(self, comm, dev):
        from sglang.kernels.jit.utils import load_jit

        ns = "host::distributed::push::"
        self.comm, self.dev = comm, dev
        self.k = load_jit(
            "ergo_norm_early_v2",
            cuda_files=["distributed/fused_all_reduce/push/ergo_norm_early.cuh"],
            cuda_wrappers=[
                ("supported", ns + "ergo_early_supported"),
                ("attn", ns + "ergo_early_attn"),
                ("moe", ns + "ergo_early_moe<4>"),  # four picks loaded ahead
            ],
        )
        self.front = None
        self.pe = None
        self.moe = self.attn = False

    def load_pe(self, front):
        from sglang.kernels.jit.utils import load_jit

        cls = "ErgoPersistentExpertsFiEarly"
        self.pe = load_jit(
            "ergo_persistent_experts_fi_early2",
            cuda_files=["moe/ergo_persistent_experts_early.cuh"],
            cuda_wrappers=[(n, f"{cls}::{n}") for n in ("run_local_raw", "arm")],
            cuda_arch_policy="specific",
        )
        self.front = front
        self.st2 = dict(front, mod=self.pe)


def route(st, x, logits, ff):
    from sglang.srt.layers.moe import ergo_pe8_front as fr

    fr.front(st, x, logits, ff.router_bias, ff.routed_scaling_factor)


def experts(ff, x, logits, shared):
    """The experts of the last `route`, with the shared half pushed."""
    from sglang.srt.layers.moe import ergo_pe8_front as fr

    s = STATE
    s.pe.arm(s.comm, shared)
    raw = fr.forward(
        s.st2,
        ff.persistent_experts,
        x,
        logits,
        ff.router_bias,
        ff.routed_scaling_factor,
        ff.rms_norm_eps,
    )
    raw["early"] = True
    return raw


def moe_boundary(comm, shared, raw, res, sw, bw, bc, rc, nw, eps):
    res_out = torch.empty_like(res)
    nxt = torch.empty_like(shared)
    STATE.k.moe(
        comm,
        shared,
        raw["y"],
        raw["ssq"],
        raw["gain"],
        raw["meta"],
        float(raw["eps"]),
        res,
        sw,
        bw,
        bc,
        rc,
        nw,
        res_out,
        nxt,
        float(eps),
    )
    return res_out, nxt


def attn_boundary(comm, partial, res, bw, bc, rc, nw, eps):
    res_out = torch.empty_like(res)
    nxt = torch.empty_like(partial)
    STATE.k.attn(comm, partial, res, bw, bc, rc, nw, res_out, nxt, float(eps))
    return res_out, nxt


def moe_on(st):
    """Whether a call the front pass `st` serves takes the early exchange."""
    s = STATE
    return bool(MODE) and s is not None and s.moe and st is not None and s.front is st


def attn_on(partial):
    return (
        ATTN
        and STATE is not None
        and STATE.attn
        and partial.shape[1] == H
        and partial.dtype == torch.bfloat16
        and 1 <= partial.shape[0] <= 8
    )


def _weights(layer, nxt):
    return (
        layer.feed_forward.shared_expert_output_norm.scale,
        layer.post_ffn_norm.weight,
        layer.post_ffn_residual.branch_coefficient,
        layer.post_ffn_residual.residual_coefficient,
        nxt.weight,
        layer.post_ffn_norm.eps,
    )


def _stock_moe(comm, shared, raw, res, w):
    from sglang.kernels.ops.communication.fused_all_reduce import push

    res_out, nxt = torch.empty_like(res), torch.empty_like(shared)
    push._module(
        "ergo_norm",
        "ergo_pe_raw_moe_out_all_reduce_norm_residual_norm",
        8,
        H,
        8,
        True,
    ).run(
        comm,
        shared,
        raw["y"],
        raw["ssq"],
        raw["gain"],
        raw["meta"],
        float(raw["eps"]),
        res,
        *w[:5],
        res_out,
        nxt,
        float(w[5]),
    )
    return res_out, nxt


def check_moe(layers, n=12, seed=0):
    """Collective. (words, differing) against the stock producer and boundary."""
    from sglang.srt.layers.moe import ergo_pe8_front as fr
    from sglang.srt.layers.moe.ergo_persistent_experts import (
        forward_ergo_persistent_experts_raw as stock,
    )

    s = STATE
    st = s.front
    dev = s.dev
    g = torch.Generator(device=dev).manual_seed(154 + seed)
    own = torch.Generator(device=dev).manual_seed(900 + seed + st["rt"].rank)
    words = bad = 0
    for layer, nxt in layers:
        ff = layer.feed_forward
        w = _weights(layer, nxt)
        for i, (x, lg) in enumerate(fr._cases(ff, n, g)):
            rows = x.shape[0]
            sh = torch.randn((rows, H), device=dev, generator=own).bfloat16()
            res = torch.randn((rows, H), device=dev, generator=g) * 4
            if i % 6 == 1:
                sh[:, :256] = 0.0
                sh[:, 256:512] = -0.0
                res[:, :128] = -0.0
            elif i % 6 == 4:
                sh = sh * 30
            raw = stock(
                weights=ff.persistent_experts,
                hidden_states=x,
                router_logits=lg,
                router_bias=ff.router_bias,
                routed_scaling_factor=ff.routed_scaling_factor,
                eps=ff.rms_norm_eps,
            )
            ref = [t.clone() for t in _stock_moe(s.comm, sh, raw, res, w)]
            route(st, x, lg, ff)
            got = experts(ff, x, lg, sh)
            for a, b in zip(ref, moe_boundary(s.comm, sh, got, res, *w)):
                words += a.numel()
                bad += _differ(a, b)
    return words, bad


def check_attn(layers, n=6, seed=0):
    from sglang.kernels.ops.communication.fused_all_reduce import push
    from sglang.srt.runtime_context import get_parallel

    s = STATE
    dev = s.dev
    g = torch.Generator(device=dev).manual_seed(31 + seed)
    own = torch.Generator(device=dev).manual_seed(500 + seed + get_parallel().tp_rank)
    words = bad = 0
    for layer in layers:
        w = (
            layer.post_attention_norm.weight,
            layer.post_attention_residual.branch_coefficient,
            layer.post_attention_residual.residual_coefficient,
            layer.ffn_norm.weight,
        )
        eps = layer.post_attention_norm.eps
        for i in range(n):
            rows = 8 if i < n - 2 else 1 + 3 * (i % 2)
            x = torch.randn((rows, H), device=dev, generator=own) * (0.1, 1, 20)[i % 3]
            x = x.bfloat16()
            res = torch.randn((rows, H), device=dev, generator=g) * 4
            if i % 3 == 1:
                x[:, :256] = 0.0
                x[:, 256:512] = -0.0
                res[:, :128] = -0.0
            ref = push.all_reduce_ergo_norm_residual_norm(
                s.comm,
                x,
                res,
                branch_norm_weight=w[0],
                branch_coefficient=w[1],
                residual_coefficient=w[2],
                next_norm_weight=w[3],
                eps=eps,
                cluster_size=8,
                trigger_after_push=True,
            )
            for a, b in zip(ref, attn_boundary(s.comm, x, res, *w, eps)):
                words += a.numel()
                bad += _differ(a, b)
    return words, bad


def moe_layers(model):
    from sglang.srt.models.ergo import ErgoMoEFeedForward

    layers = list(model.layers)
    nexts = [l.attention_norm for l in layers[1:]] + [model.norm]
    return [
        (l, nx)
        for l, nx in zip(layers, nexts)
        if isinstance(l.feed_forward, ErgoMoEFeedForward)
        and l.feed_forward.persistent_experts is not None
    ]


@torch.no_grad()
def setup(model, group, cluster, trigger):
    """Collective, after the front pass's own check."""
    global STATE, TRIED
    TRIED = True
    lease = model.ar_norm_lease
    if lease is None or STATE is not None:
        return
    s = None
    if cluster == 8 and trigger and model.config.hidden_size == H:
        try:
            comm = lease.get_communicator()
            s = _State(comm, model.norm.weight.device)
            if not s.k.supported(comm):
                s = None
        except Exception:  # noqa: BLE001 - optional kernels
            logger.exception("Ergo early boundaries unavailable")
            s = None
    if not _agree(group, s is not None):
        logger.warning("Ergo early boundaries off (unsupported communicator)")
        return
    STATE = s
    report = {}
    if ATTN:
        words, bad = check_attn(list(model.layers)[::21])
        s.attn = _agree(group, bad == 0)
        report["attn"] = (words, bad)
    if MODE:
        from sglang.srt.layers.moe import ergo_pe8_front as fr

        layers = moe_layers(model)
        ok = fr._STATE is not None and bool(layers)
        if ok:
            try:
                s.load_pe(fr._STATE)
            except Exception:  # noqa: BLE001
                logger.exception("Ergo early shared exchange unavailable")
                ok = False
        if _agree(group, ok):
            pick = [layers[0], layers[len(layers) // 2], layers[-1]]
            words, bad = check_moe(pick)
            s.moe = _agree(group, bad == 0)
            report["moe"] = (words, bad)
        else:
            s.front = None
    logger.info(
        "Ergo early boundaries: moe=%s attn=%s checks (words, differ)=%s",
        s.moe,
        s.attn,
        report,
    )
