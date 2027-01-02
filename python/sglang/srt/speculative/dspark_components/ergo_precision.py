"""Report per-rank tensor metadata after both DSpark runners have initialized."""

import json
import logging
from collections import Counter

import torch

from sglang.srt.distributed import reduction_policy
from sglang.srt.environ import ERGO_STRICT_RUNTIME, envs
from sglang.srt.mem_cache.kv_cache_dtype import pool_layer_kv_dtype
from sglang.srt.plugins import HookRegistry
from sglang.srt.runtime_context import get_observability

logger = logging.getLogger(__name__)


def _dtype(dtype):
    return str(dtype).removeprefix("torch.")


def _pool_metadata(pool):
    # Reading through get_kv_buffer() would wait on the layer transfer counter.
    pools = {}
    for part in pool.layer_router.sub_pools():
        if not part.layer_ids:
            continue
        view = pool.layer_router.view(part.name)
        pools[part.name] = {
            "layers": Counter(
                _dtype(pool_layer_kv_dtype(pool, layer)) for layer in part.layer_ids
            ),
            "storage": _dtype(view.store_dtype),
            "tokens": int(view.size),
            "bytes": [int(n) for n in view.get_kv_size_bytes()],
            "pending_resize": pool.post_capture_active,
        }
    return pools


def _runner_metadata(runner):
    model = runner.model
    backend = runner.attn_backend
    return {
        "model": type(model).__name__,
        "quantization": runner.model_config.quantization,
        "dtype": _dtype(runner.dtype),
        "parameter_tensors": Counter(_dtype(p.dtype) for p in model.parameters()),
        "expert_methods": Counter(
            type(m.experts.quant_method).__name__
            for m in model.modules()
            if hasattr(m, "experts") and hasattr(m.experts, "quant_method")
        ),
        "attention": type(backend).__name__,
        "query": _dtype(getattr(backend, "q_data_type", None)),
        "strict_query": getattr(backend, "_q_strict", None),
        "transform": getattr(backend, "_bf16q_fp8kv_transform", None),
        "kv": _pool_metadata(runner.token_to_kv_pool),
        "instance_forwards": Counter(
            type(m).__name__ for m in model.modules() if "forward" in vars(m)
        ),
        "capture_callbacks": [
            getattr(f, "__qualname__", type(f).__name__)
            for f in (*runner.capture_head_hooks, *runner.capture_tail_hooks)
        ],
    }


def log_ergo_precision(*, target, draft, rank, verify, simulate_acc_len):
    if (
        HookRegistry._hooks
        or HookRegistry._patched
        or get_observability().forward_hooks
    ):
        raise RuntimeError("Ergo strict runtime disallows hooks")
    info = {
        "rank": rank,
        "target": _runner_metadata(target),
        "draft": _runner_metadata(draft),
        "gamma": verify.gamma,
        "block_verification": verify._block_verification,
        "simulate_acc_len": simulate_acc_len,
        "fp8_nextn": envs.SGLANG_NVFP4_CKPT_FP8_NEXTN_MOE.get(),
        "strict_runtime": ERGO_STRICT_RUNTIME,
        "explicit_sums": reduction_policy.torch_sums is not torch.distributed,
        "fp32_reductions": reduction_policy.strict_enabled(),
        "fp32_matmul": torch.get_float32_matmul_precision(),
        "bf16_reduced_precision": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        "hooks": len(HookRegistry._patched),
    }
    logger.info("Ergo DSpark precision: %s", json.dumps(info, separators=(",", ":")))
