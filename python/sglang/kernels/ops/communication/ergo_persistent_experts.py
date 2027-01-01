# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""Ergo-1 routed experts of a decode step as one persistent launch with the all-reduce fused in.

Coverage: sm_107a and sm_103a (GB300: the kernel's ``ERGO_PE_SM103`` build, K32 MMAs on TMA-unpacked E2M1 and a
4-stage ring; every build below has its own ``_sm103`` module there), 1-8 rows, MXFP4 x MXFP8 experts (hidden 8192,
intermediate 4096, 256 experts, top-8), all-reduce EP over exactly 8 ranks with every rank holding all rows.
Everything else stays on the regular MoE path.

The kernel (``csrc/moe/ergo_persistent_experts.cuh``, its FAST control-loop build) routes in every CTA (sigmoid,
biased top-8, renormalized, times the routed scaling factor), places the picks on a ring window of replicated expert
blocks, streams the touched experts' weights as contiguous unit images split evenly over the SMs of each die, applies
ReLU^2 and Ergo's per-expert output RMSNorm, and sums the routes into ``out`` across all 8 ranks; ``shared`` (a
partial of the sharded shared expert) is reduced into ``shared_out`` in the same exchange.
``ergo_persistent_experts_local`` (SGLANG_OPT_ERGO_PE_PUSH_BOUNDARY, the kernel's ``ERGO_PE_LOCAL`` build) skips the
exchange and returns this rank's routed partial; ``ergo_persistent_experts_local_raw`` (SGLANG_OPT_ERGO_PE_RAW_TAIL,
``ERGO_PE_RAW_TAIL``) also leaves the weighted sum to the push MoE boundary's prologue.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.kernel_api_logging import debug_kernel_api

if TYPE_CHECKING:
    from tvm_ffi import Module


def _arch_build() -> tuple[str, list[str]]:
    """The module-name suffix and the extra flags of this device's kernel build: sm_103a (GB300) takes the kernel's
    ERGO_PE_SM103 build under its own names; sm_107a (VR) the kernel as is (no suffix, no flag)."""
    if torch.cuda.get_device_capability() == (10, 3):
        return "_sm103", ["-DERGO_PE_SM103=1"]
    return "", []


@cache_once
def _jit_module_fast(pdl: int = 0) -> Module:
    # pdl (SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_PDL=1): the programmatic-dependent launch build (ERGO_PE_PDL, own names)
    arch, arch_flags = _arch_build()
    if pdl:
        return load_jit(
            "ergo_persistent_experts_fast_pdl" + arch,
            cuda_files=["moe/ergo_persistent_experts.cuh"],
            cuda_wrappers=[("run", "ErgoPersistentExpertsFastPdl::run")],
            extra_cuda_cflags=["-DERGO_PE_PDL=1"] + arch_flags,
            cuda_arch_policy="specific",
        )
    return load_jit(
        "ergo_persistent_experts_fast" + arch,
        cuda_files=["moe/ergo_persistent_experts.cuh"],
        cuda_wrappers=[("run", "ErgoPersistentExpertsFast::run")],
        extra_cuda_cflags=arch_flags,
        cuda_arch_policy="specific",
    )


@cache_once
def _jit_module_wide() -> Module:
    if torch.cuda.get_device_capability() != (10, 3):
        raise ValueError("Ergo PE wide requires SM103")
    return load_jit(
        "ergo_persistent_experts_fast_raw_pdl_sm103_mega_scale_prune_fc2_wide_v2",
        cuda_files=["moe/ergo_persistent_experts_wide.cuh"],
        cuda_wrappers=[
            ("run_local_raw", "ErgoPersistentExpertsFastRawPdlWide::run_local_raw")
        ],
        extra_cuda_cflags=[
            "-DERGO_PE_LOCAL=1",
            "-DERGO_PE_PDL=1",
            "-DERGO_PE_RAW_TAIL=1",
            "-DERGO_PE_SM103=1",
            "-DERGO_PE_PRUNE_FC2=1",
        ],
        cuda_arch_policy="specific",
    )


@cache_once
def _jit_module_wide_stream() -> Module:
    if torch.cuda.get_device_capability() != (10, 3):
        raise ValueError("Ergo PE wide requires SM103")
    return load_jit(
        "ergo_persistent_experts_fast_raw_pdl_sm103_mega_scale_prune_fc2_wide_stream",
        cuda_files=["moe/ergo_persistent_experts_wide_stream.cuh"],
        cuda_wrappers=[
            (
                "run_local_raw",
                "ErgoPersistentExpertsFastRawPdlWideStream::run_local_raw",
            )
        ],
        extra_cuda_cflags=[
            "-DERGO_PE_LOCAL=1",
            "-DERGO_PE_PDL=1",
            "-DERGO_PE_RAW_TAIL=1",
            "-DERGO_PE_SM103=1",
            "-DERGO_PE_PRUNE_FC2=1",
        ],
        cuda_arch_policy="specific",
    )


@cache_once
def _jit_module_local(pdl: int = 0, raw: bool = False, t16: bool = False) -> Module:
    # SGLANG_OPT_ERGO_PE_PUSH_BOUNDARY: the build without the exchange (ERGO_PE_LOCAL, own names); pdl as in
    # _jit_module_fast; raw (SGLANG_OPT_ERGO_PE_RAW_TAIL): its ERGO_PE_RAW_TAIL build (own names, run_local_raw only)
    from sglang.srt.environ import envs

    kind, fn = ("raw", "run_local_raw") if raw else ("local", "run_local")
    arch, arch_flags = _arch_build()
    mega = False
    coalesced = raw and not t16 and envs.SGLANG_OPT_ERGO_PE8_COALESCED.get()
    stable = coalesced and envs.SGLANG_OPT_ERGO_PE8_STABLE.get()
    sm103_raw_pdl = raw and pdl == 1 and arch == "_sm103"
    if sm103_raw_pdl:
        mega = envs.SGLANG_OPT_ERGO_PE8_MEGA.get()
        if mega:
            arch += "_mega_scale"
            arch_flags.append("-DERGO_PE_MEGA_SCALE=1")
        if envs.SGLANG_OPT_ERGO_PE_PRUNE_FC2.get():
            arch += "_prune_fc2"
            arch_flags.append("-DERGO_PE_PRUNE_FC2=1")
    if t16:
        if not mega or "-DERGO_PE_PRUNE_FC2=1" not in arch_flags:
            raise ValueError(
                "PE16 requires SM103 raw PDL with Mega scaling and FC2 pruning"
            )
        arch += "_t16"
        arch_flags.append("-DERGO_PE_T16=1")
    if coalesced:
        if not (
            sm103_raw_pdl
            and envs.SGLANG_OPT_ERGO_PE_PRUNE_FC2.get()
            and envs.SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_FAST_GROUP.get() == 2
            and envs.SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_L2_AHEAD.get() == 2
            and envs.SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_WINDOWS.get() == 2
        ):
            raise ValueError(
                "Coalesced PE8 requires SM103 raw PDL, FC2 pruning, group 2, lookahead 2 and W2"
            )
        arch += "_coalesced"
        arch_flags.append("-DERGO_PE_COALESCED=1")
    header = "moe/ergo_persistent_experts.cuh"
    if stable:
        arch += "_stable"
        arch_flags.append("-DERGO_PE8_STABLE=1")
        header = "moe/ergo_persistent_experts_stable.cuh"
    suffix = "PdlMega16" if t16 else "PdlMega" if mega else "Pdl" if pdl else ""
    if coalesced:
        suffix += "CoalescedStable" if stable else "Coalesced"
    return load_jit(
        "ergo_persistent_experts_fast_" + kind + ("_pdl" if pdl else "") + arch,
        cuda_files=[header],
        cuda_wrappers=[
            (
                fn,
                "ErgoPersistentExpertsFast%s%s::%s" % (kind.title(), suffix, fn),
            )
        ],
        extra_cuda_cflags=["-DERGO_PE_LOCAL=1", "-DERGO_PE_PDL=%d" % (1 if pdl else 0)]
        + (["-DERGO_PE_RAW_TAIL=1"] if raw else [])
        + arch_flags,
        cuda_arch_policy="specific",
    )


@debug_kernel_api
def ergo_persistent_experts(
    *,
    wimg_ptrs: torch.Tensor,
    sm_dom: torch.Tensor,
    num_sms_per_domain: tuple[int, int],
    logits: torch.Tensor,
    bias: torch.Tensor,
    x: torch.Tensor,
    gain: torch.Tensor,
    workspace: dict[str, torch.Tensor],
    out: torch.Tensor,
    ar_peers: torch.Tensor,
    shared: Optional[torch.Tensor],
    shared_out: Optional[torch.Tensor],
    rank: int,
    windows: int,
    routed_scaling_factor: float,
    eps: float,
    l2_ahead: int = 0,
    pdl: int = 0,
) -> None:
    """Run one MoE layer's routed experts and the all-reduce.

    wimg_ptrs: CPU int64 [2], the base of each die's unit images [windows * 32][1024][17408 B] (see
    ``srt/layers/moe/ergo_persistent_experts.py``). sm_dom: int16 [num SMs], ``die << 8 | index of the SM in its die``.
    logits [T, 256] fp32, bias [256] fp32, x [T, 8192] bf16, gain [windows * 32, 8192] fp32 (the window experts'
    output-norm scales). ar_peers: CPU int64 [8], every rank's all-reduce receive area mapped here. l2_ahead: bits
    0-7 the units each CTA prefetches into L2 past its ring, bits 20-21 log2 of the MMA warp's group of units (1, 2
    or 4). pdl (1): launched as a programmatic dependent of the kernel before it; same results.
    """
    w = workspace
    _jit_module_fast(pdl).run(
        wimg_ptrs,
        sm_dom,
        num_sms_per_domain[0],
        num_sms_per_domain[1],
        logits,
        bias,
        x,
        gain,
        w["part"],
        w["part_flag"],
        w["h"],
        w["hsf"],
        w["h_flag"],
        w["y"],
        w["ssq"],
        w["y_flag"],
        out,
        w["epoch"],
        ar_peers,
        shared,
        shared_out,
        rank,
        windows,
        routed_scaling_factor,
        eps,
        l2_ahead,
    )


@debug_kernel_api
def ergo_persistent_experts_local(
    *,
    wimg_ptrs: torch.Tensor,
    sm_dom: torch.Tensor,
    num_sms_per_domain: tuple[int, int],
    logits: torch.Tensor,
    bias: torch.Tensor,
    x: torch.Tensor,
    gain: torch.Tensor,
    workspace: dict[str, torch.Tensor],
    out: torch.Tensor,
    ar_peers: torch.Tensor,
    rank: int,
    windows: int,
    routed_scaling_factor: float,
    eps: float,
    l2_ahead: int = 0,
    pdl: int = 0,
) -> None:
    """`ergo_persistent_experts` without the exchange (SGLANG_OPT_ERGO_PE_PUSH_BOUNDARY): ``out`` [T, 8192] bf16 gets
    this rank's routed partial for a caller that all-reduces it. ``ar_peers`` is still the receive area: the kernel
    keeps emptying the Lamport copy as the exchange does, so launches with the exchange may follow. The other
    arguments as in `ergo_persistent_experts`."""
    w = workspace
    _jit_module_local(pdl).run_local(
        wimg_ptrs,
        sm_dom,
        num_sms_per_domain[0],
        num_sms_per_domain[1],
        logits,
        bias,
        x,
        gain,
        w["part"],
        w["part_flag"],
        w["h"],
        w["hsf"],
        w["h_flag"],
        w["y"],
        w["ssq"],
        w["y_flag"],
        out,
        w["epoch"],
        ar_peers,
        rank,
        windows,
        routed_scaling_factor,
        eps,
        l2_ahead,
    )


@debug_kernel_api
def ergo_persistent_experts_local_raw(
    *,
    wimg_ptrs: torch.Tensor,
    sm_dom: torch.Tensor,
    num_sms_per_domain: tuple[int, int],
    logits: torch.Tensor,
    bias: torch.Tensor,
    x: torch.Tensor,
    gain: torch.Tensor,
    workspace: dict[str, torch.Tensor],
    ar_peers: torch.Tensor,
    rank: int,
    windows: int,
    routed_scaling_factor: float,
    eps: float,
    l2_ahead: int = 0,
    pdl: int = 0,
) -> None:
    """`ergo_persistent_experts_local` without its weighted sum (SGLANG_OPT_ERGO_PE_RAW_TAIL): the experts' outputs
    stay in ``workspace["y"]`` / ``["ssq"]`` and the tokens' picks go to ``workspace["meta"]`` (int32, four words per pick), for the
    push MoE boundary's `ErgoPeRawPackLoad` prologue, which forms the same routed partial."""
    w = workspace
    rows = x.shape[0]
    # the workspace decides the layout: rows 9..32 with the 32-row workspace take the wide kernel
    # (SGLANG_OPT_ERGO_PE_WIDE_ALL routes 9..16 there too)
    width = 8 if rows <= 8 else (32 if w["meta"].numel() == 32 * 8 * 4 else 16)
    if (
        not (1 <= rows <= width)
        or (width == 16 and rows > 16)
        or w["meta"].numel() != width * 8 * 4
    ):
        raise ValueError("Persistent expert row count does not match its raw workspace")
    if width == 32:
        # The streamed build's workspace carries the X tails: h + [64][64][1 KiB], hsf + [64][4 KiB], h_flag + [64][64].
        stream = w["h_flag"].numel() == 64 * 32 + 64 * 64
        if pdl != 1 or windows != 2 or (l2_ahead & ~(3 << 20) if stream else l2_ahead) != 2:
            raise ValueError("Ergo PE wide requires raw PDL, W2 and L2 lookahead 2")
        mod = _jit_module_wide_stream() if stream else _jit_module_wide()
    else:
        mod = _jit_module_local(pdl, raw=True, t16=width == 16)
    mod.run_local_raw(
        wimg_ptrs,
        sm_dom,
        num_sms_per_domain[0],
        num_sms_per_domain[1],
        logits,
        bias,
        x,
        gain,
        w["part"],
        w["part_flag"],
        w["h"],
        w["hsf"],
        w["h_flag"],
        w["y"],
        w["ssq"],
        w["y_flag"],
        x,  # out: shape only, not written
        w["epoch"],
        ar_peers,
        rank,
        windows,
        routed_scaling_factor,
        eps,
        l2_ahead,
        w["meta"],
    )
