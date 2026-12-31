# SPDX-License-Identifier: Apache-2.0
"""FlashInfer 0.7.5.post1 TP16 M6 shared-down launch specialization.

Adapt the no-bias launcher from dense_bf16_gemm_sm100_splitk.py, retaining
the installed kernel, transpose, PDL, cluster shape and tactic. Reduce only
the dynamic shared-memory reservation. The source digest is a hard guard.
"""
from dataclasses import astuple
import functools
import hashlib
from pathlib import Path

import cuda.bindings.driver as _cuda
import cutlass.cute as cute
import torch
from cutlass.cute import experimental as cute_ext
from flashinfer.gemm.kernels import dense_bf16_gemm_sm100_splitk as fi

SOURCE = "fb988e6b5397401169df5811c998f62591fc206c35df403efff0af4f3012a6fe"


@functools.cache
def compatible():
    return hashlib.sha256(Path(fi.__file__).read_bytes()).hexdigest() == SOURCE


class GlmSplitKLaunch(fi.SplitKDenseGemmKernel):
    def __init__(self, tactic, device):
        super().__init__(tactic=tactic, use_pdl=True, has_bias=False, arch=fi._arch(device))
        self.req_bytes = fi._align_up(fi._smem_bytes(tactic, tactic.ab_stages), 1024) + 2048
        if self.req_bytes != {1: 21504, 2: 39936}[tactic.ab_stages]:
            raise ValueError("Unexpected shared-memory layout")

    @cute.experimental.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        c: cute.Tensor,
        bias: cute.Tensor,
        stream: _cuda.CUstream,
        peer_args=None,
    ):
        self.kernel(a, b, c, bias, peer_args).launch(
            grid=(
                cute.ceil_div(c.layout.shape[0], self.cta_m),
                cute.ceil_div(c.layout.shape[1], self.cta_n) * self.split_k,
                c.layout.shape[2],
            ),
            block=(self.threads_per_cta, 1, 1),
            cluster=self.cluster_shape,
            smem=cute.Int64(self.req_bytes),
            stream=stream,
            use_pdl=self.use_pdl,
        )


@functools.cache
def _compile(device, tactic, leading_dims):
    if not compatible() or torch.cuda.get_device_capability(device) != (10, 3):
        raise RuntimeError("Unexpected FI source or architecture")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("The M6 launcher requires eager warmup")
    tensors = fi._make_compile_repr_tensors(torch.bfloat16, False, *leading_dims)
    return cute_ext.compile(
        fi._bmm_no_bias,
        GlmSplitKLaunch(tactic, device),
        *tensors[:3],
        _cuda.CUstream(torch.cuda.current_stream(device).cuda_stream),
    )


def down(x, weight, out, stages):
    if stages not in (1, 2) or x.dtype != torch.bfloat16:
        raise ValueError("Unsupported shared-down request")
    tactic = fi.SplitKTactic(64, 8, 1, stages)
    b = weight.T
    size = fi._validate_runtime_tensors(x, b, None, out)
    if size != (6, 4096, 128) or not all(t.is_contiguous() for t in (x, weight, out)):
        raise ValueError("Unsupported shared-down layout")
    device = x.get_device()
    fi.validate_tactic(tactic, *size, smem_capacity=fi._smem_capacity_bytes(device))
    with torch.cuda.device(device):
        tensors = fi._to_cute_swap(x, b, out, None)
        compiled = _compile(device, tactic, tensors[4])
        compiled(
            *tensors[:3], _cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
        )
    return out


def shared_bf16_choice(x, weight, out, tuner):
    if tuner is None or tuner.is_tuning_mode:
        return None
    m, k = x.shape
    n = weight.shape[0]
    if m != 6 or weight.shape != (n, k) or out.shape != (m, n):
        return None
    from flashinfer.gemm import gemm_base as fi
    from flashinfer.gemm.kernels import dense_bf16_gemm_direct as direct
    from flashinfer.gemm.kernels import dense_bf16_gemm_sm100_splitk as split
    from flashinfer.gemm.kernels import dense_bf16_gemm_warp_splitk as warp

    workspace = fi._get_stream_cache_buf(
        "mm_bf16_workspace", fi.DEFAULT_WORKSPACE_SIZE, x.device
    )
    inputs = [x, weight.T, None, True, out, workspace]
    runners = fi._cute_dsl_bf16_runners(inputs)
    op = "bf16_gemm" if "bf16_gemm" in tuner._effective_skip_ops else "bf16_gemm_pdl"
    runner, tactic = tuner.choose_one(
        op, runners, fi._BF16_GEMM_SM100_TUNING_CONFIG, inputs
    )
    source = "default" if tactic == -1 else "selected"
    if not isinstance(runner, fi._CuteDSLBf16Runner):
        return None
    if not (
        runner.supports_inputs(inputs) and runner.is_tactic_compatible(inputs, tactic)
    ):
        runner, tactic = runners[0], -1
        source = "fallback"
    name = type(runner).__name__
    if name == "CuteDSLDirectBf16Runner":
        module, cls = direct, direct.DirectTactic
    elif name == "CuteDSLWarpSplitKBf16Runner":
        module, cls = warp, warp.WarpSplitKTactic
    elif name == "CuteDSLSplitKBf16Runner":
        module, cls = split, split.SplitKTactic
    else:
        return None
    choice = module.default_tactic(m, n, k) if tactic == -1 else cls(*tactic)
    return name, astuple(choice), source
