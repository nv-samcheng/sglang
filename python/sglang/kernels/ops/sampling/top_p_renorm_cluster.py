# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""SGLANG_OPT_SPEC_VERIFY_FAST_PROBS: FlashInfer's one-launch cluster top-p renorm of fp32
[rows, vocab] probs, launched from SGLang (csrc/top_p_renorm_cluster.cu) on compute
capability 10.3 and 10.7 with the VR launch plan.

Stock FlashInfer (0.7.6+) ships the kernel header but builds and dispatches it only on 10.3
and only for ``is_deterministic=False``; the Ergo images used to patch FlashInfer (patch 0003)
to serve 10.7 and deterministic callers. This module serves the same calls without the patch:
it is built by FlashInfer's JIT from the header FlashInfer ships (its include and csrc dirs,
the running GPU's arch, no ``-use_fast_math``), one module per compute capability.

Served: float32 probs [B, V] with B in 1..320 and V = 262144 (Ergo's verify rows; the patch's
allowlist), a float32 per-row ``top_p`` tensor, 16-byte aligned contiguous rows, on a CUDA
device of compute capability 10.3 or 10.7. Everything else returns None, and so does a call
whose module is not built yet inside a CUDA-graph capture, a failed build (e.g. a FlashInfer
without the header) or a rejected launch (which also disables the kernel on that device).
The caller then takes ``top_p_renorm_prob``.

Kept set and values: the nucleus is the shortest descending prefix whose 64-bit fixed-point
mass reaches top_p times the row mass, ties kept, renormalised with an IEEE division. AIR keeps
the same set except where a prefix mass lies within float32 rounding of the target; values are
within ~4e-8. At a fixed launch shape the sums are reproducible across launches and ranks.
Different launch shapes can move the float32 row sum across an exponent boundary.

SGLANG_OPT_ERGO_TOP_P_SM103_RADIX replaces the radix fallback for 1..320 rows on
SM103 with a single all-exponent first pass and a distributed bin scan. Its 512
threads preserve stock sum order even when SM103_PLAN is enabled. This includes
emulating 1024 threads when there are at most 9 rows.
When SGLANG_OPT_DSPARK_TP_TOP_P_LOCAL is enabled, RADIX is disabled so that
owner rows use the original launch plan for the full matrix. Explicit plan_rows
calls never use RADIX. Other shapes and header versions keep the requested
launch plan.
"""

from __future__ import annotations

import functools
import hashlib
import logging
from pathlib import Path
from typing import Dict, Optional, Set, Tuple

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_SM103_PLAN = envs.SGLANG_OPT_ERGO_TOP_P_SM103_PLAN.get()
_SM103_RADIX = (
    envs.SGLANG_OPT_ERGO_TOP_P_SM103_RADIX.get()
    and not envs.SGLANG_OPT_DSPARK_TP_TOP_P_LOCAL.get()
)
# The specialization calls internal helpers from FlashInfer 0.7.7.
_RADIX_HEADER_SHA256 = (
    "7fac2bf07c30684651453de8b3b0941f5272c3d023fa5b6b6b8048b3b6135e7a"
)
_ARCHES = {(10, 3): "sm103", (10, 7): "sm107"}
_SERVED_VOCAB = 262144
_SERVED_MAX_ROWS = 320

_device_capability: Dict[int, Tuple[int, int]] = {}
_launch_failed_devices: Set[int] = set()
_built: Set[Tuple[int, int]] = set()


@functools.lru_cache(maxsize=None)
def _module(
    capability: Tuple[int, int], sm103_plan: bool = False, sm103_radix: bool = False
):
    arch = _ARCHES[capability]
    try:
        from flashinfer.jit import core as jit_core
        from flashinfer.jit import env as jit_env

        name = f"sgl_top_p_renorm_cluster_{arch}"
        flags = list(getattr(jit_core, f"{arch}a_nvcc_flags"))
        if sm103_plan and capability == (10, 3):
            name += "_gb300_plan"
            flags.append("-DSGLANG_ERGO_TOP_P_SM103_PLAN=1")
        if sm103_radix and capability == (10, 3):
            header = Path(
                jit_env.FLASHINFER_INCLUDE_DIR,
                "flashinfer/top_p_renorm_specialized.cuh",
            )
            if hashlib.sha256(header.read_bytes()).hexdigest() != _RADIX_HEADER_SHA256:
                logger.warning(
                    "Skipping SM103 radix top-p for an unrecognized FlashInfer header."
                )
                return _module(capability, sm103_plan)
            name += "_radix"
            flags.append("-DSGLANG_ERGO_TOP_P_SM103_RADIX=1")
        spec = jit_core.gen_jit_spec(
            name,
            [Path(__file__).resolve().parent / "csrc" / "top_p_renorm_cluster.cu"],
            extra_cuda_cflags=flags,
            extra_include_paths=[jit_env.FLASHINFER_CSRC_DIR],
            use_fast_math=False,
        )
        module = spec.build_and_load()
        logger.info("Cluster top-p renorm: %s module loaded.", name)
        return module
    except Exception:  # noqa: BLE001
        if sm103_radix and capability == (10, 3):
            logger.warning(
                "SM103 radix top-p build failed.",
                exc_info=True,
            )
            return None
        logger.warning(
            "Cluster top-p renorm unavailable on %s; AIR top-p serves the call.",
            arch,
            exc_info=True,
        )
        return None


def _capability(device: torch.device) -> Tuple[int, int]:
    index = device.index if device.index is not None else torch.cuda.current_device()
    capability = _device_capability.get(index)
    if capability is None:
        capability = tuple(torch.cuda.get_device_capability(index))
        _device_capability[index] = capability
    return capability


def top_p_renorm_probs_cluster(
    probs: torch.Tensor, top_p: torch.Tensor, *, plan_rows: Optional[int] = None
) -> Optional[torch.Tensor]:
    """Renormalised probs from the cluster kernel, or None where it does not serve the
    call (see the module docstring). Never raises for an ineligible call."""
    if (
        not probs.is_cuda
        or probs.dtype != torch.float32
        or probs.dim() != 2
        or not probs.is_contiguous()
        or int(probs.shape[1]) != _SERVED_VOCAB
        or not 1 <= int(probs.shape[0]) <= _SERVED_MAX_ROWS
        or (
            plan_rows is not None
            and not probs.shape[0] <= plan_rows <= _SERVED_MAX_ROWS
        )
        or probs.data_ptr() % 16
        or not isinstance(top_p, torch.Tensor)
        or top_p.dtype != torch.float32
        or top_p.dim() != 1
        or top_p.shape[0] != probs.shape[0]
        or not top_p.is_contiguous()
        or top_p.device != probs.device
    ):
        return None
    capability = _capability(probs.device)
    if capability not in _ARCHES or probs.device.index in _launch_failed_devices:
        return None
    if capability not in _built and torch.cuda.is_current_stream_capturing():
        # Never build or load inside a capture; the AIR path is capture-safe.
        return None
    module = (
        _module(capability, _SM103_PLAN, True)
        if _SM103_RADIX
        else _module(capability, _SM103_PLAN)
    )
    # Only fall back on the eager path. A failed prebuild can then clear its
    # cached None and retry the requested specialization on the first call.
    if module is None and _SM103_RADIX and capability == (10, 3):
        module = _module(capability, _SM103_PLAN)
    _built.add(capability)
    if module is None:
        return None
    out = torch.empty_like(probs)
    try:
        if plan_rows is None:
            module.top_p_renorm_cluster(probs, top_p, out)
        else:
            module.top_p_renorm_cluster_planned(probs, top_p, out, plan_rows)
    except Exception as exc:  # noqa: BLE001 - a rejected launch takes the AIR path
        _launch_failed_devices.add(probs.device.index)
        logger.warning(
            "Cluster top-p renorm launch failed on %s, AIR top-p serves this device: %s",
            probs.device,
            exc,
        )
        return None
    return out


def prebuild_top_p_renorm_cluster(device: Optional[torch.device] = None) -> bool:
    """Build and load the cluster top-p module of ``device`` now, so the first eligible
    serving call does not pay FlashInfer's JIT build (about 10 s on GB300, observed as a
    stall at the start of every timed AgentX window). Only the build moves earlier: the
    capability is not added to ``_built`` here, so a later CUDA-graph capture still takes
    the AIR path exactly as before, and the first eager call marks it built as today.
    It must request the same ``_module`` key as ``top_p_renorm_probs_cluster``. A failed
    build is not kept: ``_module`` caches None, so this clears the cache and the first
    eligible call retries the build exactly as without the prebuild.
    Returns whether the module is available; never raises."""
    try:
        if not torch.cuda.is_available() or torch.cuda.is_current_stream_capturing():
            return False
        if device is None:
            device = torch.device("cuda", torch.cuda.current_device())
        elif not isinstance(device, torch.device):
            device = torch.device(device)
        capability = _capability(device)
        if capability not in _ARCHES:
            return False
        module = (
            _module(capability, _SM103_PLAN, True)
            if _SM103_RADIX
            else _module(capability, _SM103_PLAN)
        )
        if module is not None:
            return True
        _module.cache_clear()  # only after a failure: keep today's lazy attempt
    except Exception:  # noqa: BLE001
        logger.warning("Cluster top-p renorm prebuild raised.", exc_info=True)
    logger.warning(
        "Cluster top-p renorm prebuild failed; the first eligible call retries."
    )
    return False


__all__ = ["top_p_renorm_probs_cluster", "prebuild_top_p_renorm_cluster"]
