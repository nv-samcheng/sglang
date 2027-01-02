# SPDX-License-Identifier: Apache-2.0
"""Front pass for the eight-row persistent experts (SGLANG_OPT_ERGO_PE8_FRONT).

The stock producer repeats routing, placement and X quantization in each of its
152 CTAs. Here one small launch does that work once, right after the router GEMV
on the router's side stream, and a coalesced, pipelined producer copies the
result in. Picks, placement, K cuts, MMAs, scale rule and FP32 order are those of
the stock (FlashInfer-scaled) producer, so the outputs are bit-identical. A
startup check compares both paths on synthetic inputs and turns this one off on
any difference.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# X image, its token scales, E, slot windows and slot masks (kAuxBytes).
_AUX_BYTES = 69632 + 16 + 512
# Lookahead 2 and two units per MMA group, fixed in the kernel.
_FLAGS = 2 | (1 << 20)
_HIDDEN = 8192

_STATE: Optional[dict] = None
# Whether eligible calls take the front pass; a same-boot A/B may switch it
# between graph captures.
ACTIVE = True


def _load():
    from sglang.kernels.jit.utils import load_jit

    cls = "ErgoPersistentExpertsFiFront"
    return load_jit(
        "ergo_persistent_experts_fi_front",
        cuda_files=["moe/ergo_persistent_experts_front.cuh"],
        cuda_wrappers=[
            ("run_local_raw", f"{cls}::run_local_raw"),
            ("run_front", f"{cls}::run_front"),
        ],
        cuda_arch_policy="specific",
    )


def init(rt, dev) -> None:
    global _STATE
    if not envs.SGLANG_OPT_ERGO_PE8_FRONT.get():
        return
    if not (
        torch.cuda.get_device_capability() == (10, 3)
        and rt.raw_tail
        and rt.pdl == 1
        and tuple(rt.num_sms_per_domain) == (76, 76)
        and not envs.SGLANG_OPT_ERGO_PE8_MEGA.get()
        and envs.SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_WINDOWS.get() == 2
    ):
        raise ValueError(
            "SGLANG_OPT_ERGO_PE8_FRONT requires the SM103 raw-tail PDL producer "
            "with two windows and 76 SMs per die, without PE8_MEGA"
        )
    _STATE = dict(
        rt=rt,
        mod=_load(),
        # Zero pads of the scale image are part of the layout.
        aux=torch.zeros(_AUX_BYTES, dtype=torch.uint8, device=dev),
    )


def select(x: torch.Tensor) -> Optional[dict]:
    if _STATE is None or not ACTIVE or not 1 <= x.shape[0] <= 8:
        return None
    return _STATE


def front(st: dict, x, logits, bias, scaling: float) -> None:
    """Routing, placement and quantization on the current stream."""
    rt = st["rt"]
    st["mod"].run_front(
        logits.contiguous(), bias, x, st["aux"], rt.workspace["meta"], rt.rank, scaling
    )


def forward(st: dict, weights, x, logits, bias, scaling: float, eps: float) -> dict:
    """The experts of the last `front` call; the result of
    forward_ergo_persistent_experts_raw."""
    rt = st["rt"]
    w = rt.workspace
    st["mod"].run_local_raw(
        weights.wimg_ptrs,
        rt.sm_dom,
        rt.num_sms_per_domain[0],
        rt.num_sms_per_domain[1],
        logits.contiguous(),
        bias,
        x,
        weights.gain,
        w["part"],
        w["part_flag"],
        w["h"],
        w["hsf"],
        w["h_flag"],
        w["y"],
        w["ssq"],
        w["y_flag"],
        x,
        w["epoch"],
        rt.ar_peers,
        rt.rank,
        weights.windows,
        scaling,
        eps,
        _FLAGS,
        w["meta"],
        st["aux"],
    )
    return {
        "y": w["y"],
        "ssq": w["ssq"],
        "gain": weights.gain,
        "meta": w["meta"],
        "eps": eps,
        "rows": x.shape[0],
    }


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view({2: torch.int16, 4: torch.int32}[t.element_size()])


def _snapshot(raw: dict):
    """Metadata and the (slot, token) outputs a consumer reads, as raw bits."""
    meta = raw["meta"].view(8, 8, 4).clone()
    live = meta[..., 0] >= 0
    tok = torch.arange(8, device=meta.device)[:, None].expand(8, 8)[live]
    slot = meta[..., 0][live].long()
    y = raw["y"].view(64, 8, _HIDDEN)[slot, tok]
    ssq = raw["ssq"].view(64, 8, 64)[slot, tok]
    return _bits(meta), _bits(y), _bits(ssq)


def _cases(ff, n: int, gen):
    """Synthetic (x, logits) pairs: every row count, ordinary, concentrated and
    tied routes, and zero, tiny and large activations."""
    dev = ff.router_bias.device
    for i in range(n):
        rows = 8 if i % 2 == 0 else 1 + (i // 2) % 8
        x = torch.randn((rows, _HIDDEN), device=dev, generator=gen)
        kind = i % 6
        if kind == 1:
            x[:, :1024] = 0.0
            x[:, 1024:2048] = -0.0
        elif kind == 2:
            x = x * 1e-20
            x[:, :512] = 0.0
        elif kind == 3:
            x = x * 16.0
        elif kind == 4:
            x = x * torch.logspace(-6, 2, _HIDDEN, device=dev)
        x = x.to(torch.bfloat16)
        logits = 2.0 * torch.randn((rows, 256), device=dev, generator=gen)
        if kind == 5:
            logits = torch.zeros((rows, 256), device=dev)
        elif kind in (2, 4):
            block = (i // 2) % 8
            logits[:, block * 32 : block * 32 + 32] += 8.0
        elif kind == 3:
            # Neighbouring rows share most picks, as in a verify block.
            logits = logits[:1] + 0.3 * logits
        yield x, logits.contiguous()


@torch.no_grad()
def self_check(layers, group, n: int = 16) -> None:
    """Collective. Compare the front path with the stock producer; disable it
    everywhere on any differing bit."""
    global _STATE
    st = _STATE
    if st is None or not layers:
        return
    if n < 1:
        raise ValueError("SGLANG_ERGO_PE8_FRONT_CHECK_CASES must be at least 1")
    from sglang.srt.layers.moe.ergo_persistent_experts import (
        forward_ergo_persistent_experts_raw,
    )

    dev = st["aux"].device
    gen = torch.Generator(device=dev).manual_seed(54)
    words = bad = cases = 0
    for ff in (layers[0], layers[len(layers) // 2], layers[-1]):
        args = (ff.router_bias, ff.routed_scaling_factor, ff.rms_norm_eps)
        for x, logits in _cases(ff, n, gen):
            ref = _snapshot(
                forward_ergo_persistent_experts_raw(
                    weights=ff.persistent_experts,
                    hidden_states=x,
                    router_logits=logits,
                    router_bias=args[0],
                    routed_scaling_factor=args[1],
                    eps=args[2],
                )
            )
            st["rt"].workspace["y"].fill_(float("nan"))
            st["rt"].workspace["ssq"].fill_(float("nan"))
            front(st, x, logits, args[0], args[1])
            got = _snapshot(forward(st, ff.persistent_experts, x, logits, *args))
            cases += 1
            for a, b in zip(ref, got):
                words += a.numel()
                bad += a.numel() if a.shape != b.shape else int((a != b).sum())
    total = torch.tensor([words, bad], dtype=torch.int64, device="cpu")
    torch.distributed.all_reduce(total, group=group)
    logger.info(
        "Persistent experts front pass check: %d cases per rank, %d words, %d differ",
        cases,
        int(total[0]),
        int(total[1]),
    )
    if int(total[1]):
        _STATE = None
        logger.warning("Persistent experts front pass off: outputs differ from stock")
    else:
        logger.info(
            "Persistent experts front pass on (SGLANG_OPT_ERGO_PE8_FRONT): routing "
            "and X quantization beside the shared expert"
        )
