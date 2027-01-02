"""Keep the FlashInfer 0.7.7 profiling pool alive across candidate captures.

FlashInfer shares a bare pool handle between short-lived profiling graphs. If
a temporary outlives the last graph, reusing the pool can trip the allocator's
``use_count > 0`` check. Keep a graph owner, not a second copy of the tuner:
candidate selection, TP synchronization and failure handling stay in FlashInfer.
"""

import logging
import uuid

import torch

from sglang.srt.runtime_context import get_buffer

logger = logging.getLogger(__name__)

_RUN_ID = uuid.uuid4().hex[:12]


def fresh_root(root):
    """A store no earlier process wrote to."""
    return root.with_name(f"{root.name}-fresh-{_RUN_ID}")


def keep_profile_pool():
    from flashinfer.autotuner._graph_timing import profile_graph_pool

    device = torch.cuda.current_device()
    pool = profile_graph_pool()

    def capture_owner():
        graph = torch.cuda.CUDAGraph()
        # A nonempty graph that is never replayed. Allocate outside the pool
        # so the owner itself pins no blocks in the profiling workspace.
        marker = torch.empty(1, device=device, dtype=torch.uint8)
        with torch.cuda.graph(graph, pool=pool, stream=torch.cuda.current_stream()):
            marker.zero_()
        logger.info("FlashInfer autotune: profiling pool owner active (GPU %d)", device)
        return graph, marker

    return get_buffer(f"flashinfer_profile_owner:{device}:{pool}", capture_owner)


def report():
    """Read the active partition while its managed measurement policy is in scope."""
    from flashinfer.autotuner import AutoTuner

    for key, (tactic, _) in AutoTuner.get()._winner_cache().items():
        if key.custom_op in ("flashinfer::trtllm_fp4_block_scale_moe", "bf16_gemm_pdl"):
            logger.info("FlashInfer tuned tactic: %s -> %s", key.file_key, tactic)
