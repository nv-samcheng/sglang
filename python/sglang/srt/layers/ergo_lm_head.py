"""Ergo LM head on the warp split-K GEMM at decode widths
(SGLANG_OPT_ERGO_LM_HEAD_WARP_SPLITK)."""

from __future__ import annotations

import logging
from typing import Optional

import torch

logger = logging.getLogger(__name__)

# (n, k) -> ((last row count, (output_tile, token_tile, k_tile, stages, loaders)),).
# GB300, cold weights, CUDA graph replay, us per call cuBLAS -> warp split-K:
# 8 rows FP32 out 88.6 -> 74.4, 7 rows BF16 out 88.6 -> 75, 16 rows 83.5 -> 77.5.
# From 21 rows cuBLAS wins (84.7 vs 93). Max error vs FP64, relative to the largest
# logit: 2.5e-6 (cuBLAS 1.1e-6 at 8 rows, 1.0e-5 at 16 rows).
_TABLE = {
    (32768, 8192): ((8, (16, 8, 256, 8, 2)), (16, (16, 16, 256, 6, 2))),
}


def _packed(t: torch.Tensor) -> bool:
    return t.dim() == 2 and t.stride() == (t.shape[1], 1) and t.data_ptr() % 32 == 0


class ErgoWarpSplitKHead:
    """``x @ weight.T`` for 1..max_rows rows of one vocab shard: BF16 operands, FP32
    accumulation and split partials, output in the caller's dtype."""

    def __init__(self, weight: torch.Tensor, ranges):
        from sglang.kernels.ops.gemm import dense_bf16_gemm_warp_splitk as wsk

        self._wsk = wsk
        self.weight = weight
        self.n, self.k = weight.shape
        self.max_rows = ranges[-1][0]
        self._tactics = [None] * (self.max_rows + 1)
        first = 1
        for last, tactic in ranges:
            t = wsk.WarpSplitKTactic(*tactic)
            wsk.validate_tactic(t, last, self.n, self.k)
            for m in range(first, last + 1):
                self._tactics[m] = t
            first = last + 1

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        dtype: torch.dtype,
        out: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """The logits, or None where the caller keeps its own GEMM."""
        if (
            x.dim() != 2
            or not 1 <= x.shape[0] <= self.max_rows
            or x.shape[1] != self.k
            or x.dtype != torch.bfloat16
            or not x.is_cuda
            or weight.data_ptr() != self.weight.data_ptr()
            or not _packed(x)
        ):
            return None
        if out is None:
            out = x.new_empty((x.shape[0], self.n), dtype=dtype)
        elif out.dtype != dtype or not _packed(out):
            return None
        return self._run(x, out)

    def _run(self, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        return self._wsk._run_dynamic_m(
            x, self.weight.T, out, self._tactics[x.shape[0]], False
        )

    @torch.no_grad()
    def self_check(self) -> float:
        """Compile every (tactic, dtype) before graph capture and compare with cuBLAS
        on fixed rows; returns the largest FP32 difference relative to the largest
        logit."""
        gen = torch.Generator(device=self.weight.device).manual_seed(0)
        worst = 0.0
        seen = set()
        for m in range(self.max_rows, 0, -1):
            t = self._tactics[m]
            if t in seen:
                continue
            seen.add(t)
            x = torch.randn((m, self.k), device=self.weight.device, generator=gen)
            x = x.to(torch.bfloat16)
            ref = torch.mm(x, self.weight.T, out_dtype=torch.float32)
            scale = ref.abs().max().item() or 1.0
            for dtype, tol in ((torch.float32, 1e-4), (torch.bfloat16, 2e-2)):
                out = self._run(x, x.new_empty((m, self.n), dtype=dtype))
                err = (out.float() - ref).abs().max().item() / scale
                if not err <= tol:
                    raise RuntimeError(f"m={m} {dtype}: relative error {err}")
                if dtype == torch.float32:
                    worst = max(worst, err)
        return worst


def attach_ergo_lm_head(lm_head, cls=ErgoWarpSplitKHead) -> None:
    from sglang.kernels.arch import current_arch
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.layers.logits_processor import should_apply_lm_head_quant_method
    from sglang.srt.layers.quantization.unquant import get_bf16_gemm_backend

    knob = "SGLANG_OPT_ERGO_LM_HEAD_WARP_SPLITK"
    weight = getattr(lm_head, "weight", None)
    ranges = _TABLE.get(tuple(weight.shape)) if weight is not None else None
    if (
        ranges is None
        or weight.dtype != torch.bfloat16
        or not weight.is_cuda
        or not _packed(weight)
        or not current_arch().is_sm(10, 3)
        or not get_bf16_gemm_backend().is_cutedsl()
        or is_batch_invariant_mode_enabled()
        or hasattr(lm_head, "set_lora")
        or should_apply_lm_head_quant_method(
            lm_head, getattr(lm_head, "quant_method", None)
        )
    ):
        logger.warning("%s is set but does not cover this LM head: no effect", knob)
        return
    head = cls(weight.data, ranges)
    err = head.self_check()
    torch.cuda.synchronize()
    lm_head.ergo_warp_splitk_head = head
    logger.info(
        "Ergo LM head on warp split-K (%s): %dx%d, rows 1-%d, max FP32 difference "
        "from cuBLAS %.2e of the largest logit",
        knob,
        head.n,
        head.k,
        head.max_rows,
        err,
    )
