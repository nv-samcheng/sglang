# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import copy
import functools
import logging
import re
from contextlib import nullcontext
from dataclasses import replace
from typing import Iterable

import msgspec
import torch
import torch.nn.functional as F
from torch import nn

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.activation.activation import relu2
from sglang.kernels.ops.gemm.bf16_fp32 import linear_bf16_fp32
from sglang.kernels.ops.layernorm.ergo_norm_residual import (
    ergo_moe_out_norm_residual_norm,
    ergo_norm_residual_norm,
)
from sglang.kernels.ops.layernorm.fused_rmsnorm import (
    fused_qk_rmsnorm_from_qkv,
    fused_qk_rmsnorm_rope_kv_from_qkv,
    fused_rmsnorm,
)
from sglang.kernels.ops.moe import ep_moe_kernels as _ep
from sglang.kernels.ops.moe.ergo import pack_shared_routed
from sglang.kernels.ops.moe.ergo_router_gemv import (
    router_gemv,
    router_gemv_covered,
    router_gemv_token_bucket,
)
from sglang.kernels.ops.moe.prims_ts_routes import expert_rmsnorm_permuted_routes
from sglang.srt.configs.ergo import ErgoConfig
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.environ import envs
from sglang.srt.layers import linear as _lin
from sglang.srt.layers import vocab_parallel_embedding as _vpe
from sglang.srt.layers.communication import ergo_seq_parallel as _sp
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.moe.ergo_mega_moe import (
    ErgoMegaMoeRowsSideRoute,
    ErgoMegaMoeSideRoute,
    check_ergo_mega_moe_parallelism,
    forward_ergo_mega_moe,
    forward_ergo_mega_moe_rows,
    get_ergo_mega_moe_buffer,
)
from sglang.srt.layers.moe.ergo_persistent_experts import (
    ErgoPersistentExpertsWeights,
    ergo_persistent_experts_supported,
    forward_ergo_persistent_experts,
    forward_ergo_persistent_experts_partial,
    forward_ergo_persistent_experts_raw,
    init_ergo_persistent_experts_runtime,
    persistent_experts_raw_tail,
)
from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.layers.moe.token_dispatcher import base as _td
from sglang.srt.layers.moe.token_dispatcher.deepep_v2 import DeepEPv2CombineInput
from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput
from sglang.srt.layers.moe.topk import TopK, TopKOutputFormat
from sglang.srt.layers.moe.utils import get_moe_a2a_backend, get_moe_runner_backend
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod
from sglang.srt.layers.quantization.fp8_utils import mxfp8_group_quantize
from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod, Mxfp4OnlineMoEMethod
from sglang.srt.layers.quantization.unquant import (
    UnquantizedLinearMethod,
    precompile_splitk_tactics,
    register_bf16_splitk_tactics,
    register_bf16_wide_splitk_tactics,
)
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import RotaryEmbedding, get_rope
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.forward_context import (
    forward_context,
    get_attn_backend,
    get_forward_context,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner import get_is_capture_mode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.runtime_context import get_exec, get_forward, get_parallel

logger = logging.getLogger(__name__)

# SGLANG_OPT_ERGO_ROUTER_GEMV (+ _FLAT): decode-size router logits with the JIT GEMV.
_ROUTER_GEMV = (
    envs.SGLANG_OPT_ERGO_ROUTER_GEMV.get()
    and envs.SGLANG_OPT_ERGO_ROUTER_GEMV_FLAT.get()
)
if envs.SGLANG_OPT_ERGO_ROUTER_GEMV.get() and not _ROUTER_GEMV:
    logger.warning(
        "SGLANG_OPT_ERGO_ROUTER_GEMV needs SGLANG_OPT_ERGO_ROUTER_GEMV_FLAT=1 (the "
        "clustered build is not in this tree); keeping the bf16 router GEMM"
    )
_ROUTER_GEMV_SLICES_PER_CTA = envs.SGLANG_OPT_ERGO_ROUTER_GEMV_FLAT_SLICES_PER_CTA.get()
_ROUTER_GEMV_STAGE_W = envs.SGLANG_OPT_ERGO_ROUTER_GEMV_FLAT_STAGE_W.get()
_ROUTER_GEMV_TOKEN_MAJOR = (
    envs.SGLANG_OPT_ERGO_ROUTER_GEMV_TOKEN_MAJOR.get()
    and _ROUTER_GEMV_STAGE_W
    and _ROUTER_GEMV_SLICES_PER_CTA == 2
)
# SGLANG_OPT_ERGO_ROUTER_SIDE_STREAM: the persistent experts layers' router beside the shared expert.
_ROUTER_SIDE_STREAM = envs.SGLANG_OPT_ERGO_ROUTER_SIDE_STREAM.get()
# Debug: on each layer's first sequence-parallel extend, also run the TP-sharded
# shared expert and log its difference from the full-copy result.
_SP_REPLICATED_SHARED_CHECK = envs.SGLANG_ERGO_SP_REPLICATED_SHARED_CHECK.get()
_SP_ATTN_PEER_MIN_TOKENS = envs.SGLANG_ERGO_SP_ATTN_PEER_MIN_TOKENS.get()
# SGLANG_OPT_ERGO_ROUTER_SIDE_STREAM_EP (+ _TOPK): all-reduce EP router beside the shared expert.
_ROUTER_SIDE_STREAM_EP = envs.SGLANG_OPT_ERGO_ROUTER_SIDE_STREAM_EP.get()
_ROUTER_SIDE_STREAM_EP_TOPK = (
    _ROUTER_SIDE_STREAM_EP and envs.SGLANG_OPT_ERGO_ROUTER_SIDE_STREAM_EP_TOPK.get()
)
_ROUTER_STREAMS: dict = {}
# SGLANG_OPT_ERGO_FUSED_MOE_FINALIZE: the indexed route finalize reads the dispatcher's
# expert ids as they are and may write into the all-reduce EP buffer.
_FUSED_MOE_FINALIZE = envs.SGLANG_OPT_ERGO_FUSED_MOE_FINALIZE.get()
_FUSED_MOE_FINALIZE_PDL = (
    _FUSED_MOE_FINALIZE and envs.SGLANG_OPT_ERGO_FUSED_MOE_FINALIZE_PDL.get()
)
_FUSED_MOE_FINALIZE_COL_SPLITS = (
    envs.SGLANG_OPT_ERGO_FUSED_MOE_FINALIZE_COL_SPLITS.get()
    if _FUSED_MOE_FINALIZE
    else 0
)
# The MoE output norm and the post-FFN norm-blend-norm in one launch on each
# rank's rows of a sequence-parallel extend (bit-identical).
_SP_FP32_MOE_BLEND = envs.SGLANG_OPT_ERGO_SP_FP32_MOE_BLEND.get()
_PREFILL_FUSE_FFN_OUT_NORMS = (
    not _SP_FP32_MOE_BLEND and envs.SGLANG_OPT_ERGO_PREFILL_FUSE_FFN_OUT_NORMS.get()
)
# The same outside sequence-parallel extends (decode, verify, other extends).
_FUSE_FFN_OUT_NORMS = envs.SGLANG_OPT_ERGO_FUSE_FFN_OUT_NORMS.get()
# Each layer's TP all-reduces fused with the boundary norms after them, in decode and
# target verify of at most _AR_NORM_MAX_TOKENS rows (SGLANG_OPT_ERGO_AR_NORM_FUSION).
# The push kernels sum the ranks' bf16 partials in fp32, in rank order.
_AR_NORM_FUSION = envs.SGLANG_OPT_ERGO_AR_NORM_FUSION.get()
_VERIFY_RS_NORM = envs.SGLANG_OPT_ERGO_VERIFY_RS_NORM.get()
_VERIFY_MOE_RS_NORM = envs.SGLANG_OPT_ERGO_VERIFY_MOE_RS_NORM.get()
_VERIFY_RS_GATHER = envs.SGLANG_OPT_ERGO_VERIFY_RS_GATHER.get()
_AR_NORM_MAX_TOKENS = max(
    1, min(128, envs.SGLANG_OPT_ERGO_AR_NORM_FUSION_MAX_TOKENS.get())
)
# The attention boundary's 2-shot push from these many rows up (0 = never).
_AR_NORM_TWO_SHOT_ATTN = envs.SGLANG_OPT_ERGO_AR_NORM_TWO_SHOT_MIN_ROWS_ATTN.get()
# The boundaries' PDL trigger right after their (first) push: 1-shot and 2-shot
# launches (SGLANG_OPT_ERGO_AR_NORM_TRIGGER_AFTER_PUSH / ..._TWO_SHOT_TRIGGER_AFTER_PUSH).
_AR_NORM_TRIGGER = envs.SGLANG_OPT_ERGO_AR_NORM_TRIGGER_AFTER_PUSH.get()
_AR_NORM_TWO_SHOT_TRIGGER = (
    envs.SGLANG_OPT_ERGO_AR_NORM_TWO_SHOT_TRIGGER_AFTER_PUSH.get()
)
# The persistent experts kernel's rows without its exchange: this rank's routed
# partial goes into the AR_NORM_FUSION push MoE boundary with the shared one
# (SGLANG_OPT_ERGO_PE_PUSH_BOUNDARY).
_PE_PUSH_BOUNDARY = envs.SGLANG_OPT_ERGO_PE_PUSH_BOUNDARY.get()
# With it: the routed partial's weighted sum in the push MoE boundary's prologue
# (SGLANG_OPT_ERGO_PE_RAW_TAIL).
_PE_RAW_TAIL = _PE_PUSH_BOUNDARY and envs.SGLANG_OPT_ERGO_PE_RAW_TAIL.get()
# MegaMoE owns prefill and larger batches. The SM103 short-row path has
# two packed windows, MegaMoE scale rules, and FP32 routed partials.
_PE8_MEGA = envs.SGLANG_OPT_ERGO_PE8_MEGA.get()
_PE_T16 = envs.SGLANG_OPT_ERGO_PE_T16.get()
_PE_LIMIT = 16 if _PE_T16 else 8
_PE_T32_DEPTH = envs.SGLANG_OPT_ERGO_PE_T32_DEPTH.get()
_PE_T32_ROWS = {0: (), 5: (18, 24, 30), 6: (21, 28), 7: (24, 32)}.get(_PE_T32_DEPTH)
if _PE_T32_ROWS is None:
    raise ValueError("PE T32 depth must be disabled (0) or match DSpark 5, 6 or 7")
_PE_WIDE_ALL = envs.SGLANG_OPT_ERGO_PE_WIDE_ALL.get()
if _PE_WIDE_ALL:
    if not (_PE_T16 and _PE_T32_DEPTH):
        raise ValueError("PE_WIDE_ALL requires PE_T16 and PE_T32_DEPTH (the wide workspace)")
    # every 9..32-row target verification on the wide kernel (9 rows: DSpark 8 at B1)
    _PE_T32_ROWS = tuple(range(9, 33))
_PE_PEAK_ROWS = max(_PE_T32_ROWS, default=_PE_LIMIT)
# MegaMoE layers: the shared expert's all-reduce split around MegaMoE, a push-only
# kernel beside it and the reduce + MoE boundary norms after it, in decode and target
# verify of at most _SHARED_AR_SPLIT_MAX_ROWS rows
# (SGLANG_OPT_ERGO_SHARED_AR_SPLIT_PHASE). The push runs _PUSH_CTAS CTAs of
# _PUSH_THREADS threads after a _PUSH_DELAY_US start delay; the consumer releases PDL
# right after its wait.
_SHARED_AR_SPLIT = envs.SGLANG_OPT_ERGO_SHARED_AR_SPLIT_PHASE.get()
_SHARED_AR_SPLIT_MAX_ROWS = 160
_SHARED_AR_SPLIT_PUSH_CTAS = 2
_SHARED_AR_SPLIT_PUSH_THREADS = 1024
_SHARED_AR_SPLIT_PUSH_DELAY_US = 20
_SHARED_AR_SPLIT_STREAMS: dict = {}


def _ar_norm_cluster(hidden_size: int) -> int:
    """CTAs per row of a fused boundary (the MoE row is 2 * hidden wide: twice the
    threads per CTA)."""
    from sglang.srt.layers.communication.ar_fusion import get_cluster_size

    return get_cluster_size(hidden_size)


def _request_ar_norm_workspace(hidden_size: int):
    """The fused TP boundaries' lease on the TP group's symmetric workspace (the
    custom all-reduce's push slot), or None when they cannot run. Also the
    split-phase shared all-reduce's (SGLANG_OPT_ERGO_SHARED_AR_SPLIT_PHASE)."""
    if not (_AR_NORM_FUSION or _SHARED_AR_SPLIT) or not torch.cuda.is_available():
        return None
    p = get_parallel()
    if (
        p.tp_size not in (2, 4, 8)
        or is_dp_attention_enabled()
        or p.attn_tp_size != p.tp_size
        or not current_arch().is_sm_at_least(9)
    ):
        return None
    try:
        cluster = _ar_norm_cluster(hidden_size)
    except ValueError:
        return None
    if 2 * (hidden_size // 8 // cluster) > 1024:
        return None
    from sglang.srt.distributed.device_communicators import symm_workspace as sw

    req = sw.WorkspaceRequest(
        owner="ergo_all_reduce_norm", push_slot_bytes=sw.V2_PUSH_SLOT
    )
    lease = sw.request_group_workspace(p.tp_group, req)
    if lease is None:
        logger.warning(
            "SGLANG_OPT_ERGO_AR_NORM_FUSION: the TP group cannot host a symmetric "
            "workspace; keeping the unfused all-reduce and norms"
        )
        return None
    if not _AR_NORM_FUSION:
        return lease
    logger.info(
        "Ergo all-reduce + norm fusion on (SGLANG_OPT_ERGO_AR_NORM_FUSION): tp=%d, "
        "cluster=%d, multicast=%s, trigger_after_push=%s, slot=%d B, max_tokens=%d, "
        "two_shot_min_rows attn=%d, two_shot_trigger_after_push=%s",
        lease.world_size,
        cluster,
        lease.has_multicast,
        _AR_NORM_TRIGGER,
        lease.request.push_slot_bytes,
        _AR_NORM_MAX_TOKENS,
        _AR_NORM_TWO_SHOT_ATTN,
        _AR_NORM_TWO_SHOT_TRIGGER,
    )
    return lease


def _shared_split_stream(device: torch.device) -> torch.cuda.Stream:
    """The side stream of the split-phase push (one per device, created lazily)."""
    stream = _SHARED_AR_SPLIT_STREAMS.get(device)
    if stream is None:
        stream = _SHARED_AR_SPLIT_STREAMS[device] = torch.cuda.Stream(device=device)
    return stream


def _mega_moe_free_sms() -> int:
    """SMs MegaMoE's whole-grid launch leaves free on sm_100+: at least the physical
    count minus its even CTA count (SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS); 0
    below sm_100, where nothing is reserved."""
    if not current_arch().is_sm_at_least(10):
        return 0
    dev = torch.cuda.current_device()
    num_sms = torch.cuda.get_device_properties(dev).multi_processor_count
    reserved = max(envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS.get(), 0)
    mega = max(2, num_sms - reserved)
    return num_sms - (mega - mega % 2)


def _log_mega_moe_route_side() -> None:
    """Startup line of SGLANG_OPT_ERGO_MEGA_MOE_ROUTE_SIDE_STREAM: whether it acts.
    ErgoMegaMoeSideRoute.start keeps the routing front on the current stream off
    DeepGEMM MegaMoE or with symmetric memory on; say which, so an arm that sets
    the knob can confirm it acts. Logging only."""
    knob = "SGLANG_OPT_ERGO_MEGA_MOE_ROUTE_SIDE_STREAM"
    from sglang.srt.distributed.device_communicators.pynccl_allocator import (
        is_symmetric_memory_enabled,
    )

    if not get_moe_a2a_backend().is_megamoe():
        logger.warning(
            "%s is set but the MoE layers do not run DeepGEMM MegaMoE: no effect", knob
        )
    elif is_symmetric_memory_enabled():
        logger.warning(
            "%s is set but symmetric memory is on (--enable-symm-mem): no effect", knob
        )
    else:
        logger.info(
            "Ergo MegaMoE routing front on a side stream (%s): decode / target "
            "verify slices of one MegaMoE launch",
            knob,
        )


def _log_shared_split(lease, hidden_size: int) -> bool:
    """Startup line of SGLANG_OPT_ERGO_SHARED_AR_SPLIT_PHASE (or why it cannot run);
    whether the split path may run."""
    knob = "SGLANG_OPT_ERGO_SHARED_AR_SPLIT_PHASE"
    if lease is None:
        logger.warning(
            "%s: no push workspace on the TP group; keeping the shared expert's "
            "all-reduce",
            knob,
        )
        return False
    free = _mega_moe_free_sms()
    if free < _SHARED_AR_SPLIT_PUSH_CTAS:
        # The push is ready (shared down end) before MegaMoE (routing join): on SMs
        # MegaMoE's grid needs, its last clusters would wait for the whole push.
        logger.warning(
            "%s needs %d SM(s) MegaMoE leaves free, it leaves %d "
            "(SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS=%d); keeping the shared "
            "expert's all-reduce",
            knob,
            _SHARED_AR_SPLIT_PUSH_CTAS,
            free,
            envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS.get(),
        )
        return False
    slot = lease.request.push_slot_bytes
    logger.info(
        "Ergo split-phase shared all-reduce on (%s): rows 1-%d, push %d CTA(s) x %d "
        "threads after %d us, %s, consumer cluster %d, trigger_early=True, slot=%d B",
        knob,
        min(_SHARED_AR_SPLIT_MAX_ROWS, slot // (2 * hidden_size)),
        _SHARED_AR_SPLIT_PUSH_CTAS,
        _SHARED_AR_SPLIT_PUSH_THREADS,
        _SHARED_AR_SPLIT_PUSH_DELAY_US,
        "multicast" if lease.has_multicast else "unicast",
        _ar_norm_cluster(hidden_size),
        slot,
    )
    return True


def _delayed_ar_rows(layers, hidden_size: int, dtype):
    """MegaMoE rows for the GB300 two-shot attention boundary with delayed loads."""
    if not envs.SGLANG_OPT_ERGO_AR_NORM_DELAYED.get():
        return ()
    p = get_parallel()
    if (
        not _PE8_MEGA
        and dtype == torch.bfloat16
        and not is_dp_attention_enabled()
        and current_arch().is_sm(10, 3)
        and _AR_NORM_TWO_SHOT_TRIGGER
        and p.tp_size == p.attn_tp_size == p.moe_ep_size == 8
        and _ar_norm_row_bytes(layers, hidden_size, delayed=True) == 2 * hidden_size
    ):
        return tuple(
            n
            for n in (80, 88, 96, 104, 112, 120, 128)
            if 0 < _AR_NORM_TWO_SHOT_ATTN <= n <= _AR_NORM_MAX_TOKENS
        )
    return ()


def _ar_norm_row_bytes(layers, hidden_size: int, *, delayed=False) -> int:
    """Largest push row across the target's fused all-reduce boundaries."""
    # All-reduce EP can pack shared and routed partials in a single 2H row.
    # Under MegaMoE, forward_partials returns None on every MoE layer. The WO
    # boundary and the separate split shared push each use just one H row.
    packed = 4 * hidden_size
    if not (
        _AR_NORM_FUSION
        and (delayed or envs.SGLANG_OPT_ERGO_AR_NORM_MEGA_ROWS.get())
        and hidden_size == 8192
        and get_parallel().tp_size in (6, 8)
        and get_moe_a2a_backend().is_megamoe()
    ):
        return packed
    moe = [
        layer.feed_forward
        for layer in layers
        if isinstance(layer.feed_forward, ErgoMoEFeedForward)
    ]
    if not moe or any(ff.allreduce_ep or not ff.use_mega_moe for ff in moe):
        return packed
    logger.info(
        "SGLANG_OPT_ERGO_AR_NORM_%s enabled for %d MegaMoE layers, "
        "%d bytes per attention row",
        "DELAYED" if delayed else "MEGA_ROWS",
        len(moe),
        2 * hidden_size,
    )
    return 2 * hidden_size


_LIVE_ROWS = envs.SGLANG_OPT_ERGO_MEGA_MOE_LIVE_ROWS.get()


def _replicated_mega_moe_context(fb, n, sp):
    """Bind TopK to this rank's live prefix once per captured Ergo forward.

    With attention TP gather disabled, the graph slot counts *global* rows.
    Both regular and side-stream MegaMoE route contiguous ceil(n/TP) slices.
    Preserve every launch width and leave other consumers of the slot alone.
    Sequence-parallel extends handle their own bound in SeqShard.
    """
    if not _LIVE_ROWS or sp is not None:
        return nullcontext()
    verify = fb.forward_mode == ForwardMode.TARGET_VERIFY
    if verify:
        # All TP8 DS7 buckets through B8 are exact in the standard grid.
        if not (_LIVE_ROWS & 1) or n <= 64 or not get_is_capture_mode():
            return nullcontext()
    elif not (
        _LIVE_ROWS & 2
        and fb.forward_mode == ForwardMode.EXTEND
        and is_in_breakable_cuda_graph()
    ):
        return nullcontext()
    parallel = get_parallel()
    if not (
        get_moe_a2a_backend().is_megamoe()
        and parallel.disable_attn_tp_gather
        and parallel.attn_dp_size == parallel.attn_cp_size == 1
        and parallel.attn_tp_size == parallel.moe_ep_size == 8
        and parallel.attn_tp_rank == parallel.moe_ep_rank
        and not fb.attn_tp_sequence_sharded
        and fb.num_token_non_padded is not None
    ):
        return nullcontext()
    rows = -(-n // parallel.moe_ep_size)
    # Chunked routing would need to subtract a different offset per launch.
    if rows > envs.SGLANG_OPT_ERGO_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get():
        return nullcontext()
    first = rows * parallel.moe_ep_rank
    local = (fb.num_token_non_padded - first).clamp_(min=0, max=rows)
    ctx = replace(get_forward_context(), moe_num_token_non_padded=lambda: local)
    return forward_context(ctx)


class ErgoModel(nn.Module):
    def __init__(self, c: ErgoConfig, qcfg=None, prefix: str = "") -> None:
        super().__init__()
        self.config, self.compute_dtype = c, torch.get_default_dtype()
        dp, pfx = is_dp_attention_enabled(), add_prefix("tok_embeddings", prefix)
        kw = {"params_dtype": torch.float32, "use_attn_tp_group": dp, "prefix": pfx}
        self.tok_embeddings = _vpe.VocabParallelEmbedding(
            c.vocab_size, c.hidden_size, **kw
        )
        self.layers = nn.ModuleList(
            ErgoBlock(c, i, qcfg, add_prefix(f"layers.{i}", prefix))
            for i in range(c.num_hidden_layers)
        )
        self.norm = ErgoRMSNorm(c.hidden_size, c.rms_norm_eps)
        self.aux_capture_layer_ids: tuple[int, ...] = ()
        # Sequence-parallel extends (ergo_seq_parallel.py), decided once per server.
        self.seq_parallel = _sp.seq_parallel_requested()
        if self.seq_parallel:
            # A collective: every rank makes the multimem buffers here, before
            # the KV cache is sized and CUDA graphs are captured.
            plane = _sp.get_multimem_plane(c.hidden_size)
            prefill_graphs = get_exec().graph.cuda_graph_config.prefill
            if prefill_graphs.backend == Backend.BREAKABLE:
                _sp.check_prefill_graph_buckets(prefill_graphs.bs)
            if (
                _SP_ATTN_PEER_MIN_TOKENS > 0
                and plane is not None
                and plane.world_size == 8
                and plane.max_rows >= _SP_ATTN_PEER_MIN_TOKENS
                and c.hidden_size == 8192
                and c.num_attention_heads == 64
                and c.num_key_value_heads == 8
                and c.head_dim == 128
                and self.compute_dtype == torch.bfloat16
            ):
                if (
                    envs.SGLANG_OPT_ERGO_SP_PREFILL_GRAPH.get()
                    and prefill_graphs.backend == Backend.BREAKABLE
                    and prefill_graphs.bs
                    and _sp.min_tokens()
                    < _SP_ATTN_PEER_MIN_TOKENS
                    <= max(prefill_graphs.bs)
                    and _SP_ATTN_PEER_MIN_TOKENS - 1 not in prefill_graphs.bs
                ):
                    raise ValueError(
                        "Ergo SP attention peer exchange needs a prefill graph "
                        f"bucket at {_SP_ATTN_PEER_MIN_TOKENS - 1} to preserve "
                        "the live-token threshold across replay."
                    )
                from sglang.srt.layers.communication.ergo_sp_exchange import (
                    ErgoSPExchange,
                )

                group = get_parallel().attn_tp_group
                exchange = ErgoSPExchange(group.cpu_group, group.device, plane.max_rows)
                for layer in self.layers:
                    layer.attention.enable_sp_peer(exchange)
                if group.rank_in_group == 0:
                    logger.info(
                        "Ergo TP8 prefill attention peer exchange enabled, min tokens=%d max padded tokens=%d",
                        _SP_ATTN_PEER_MIN_TOKENS,
                        plane.max_rows,
                    )
        # Set after loading (SGLANG_OPT_ERGO_AR_NORM_FUSION / _SHARED_AR_SPLIT_PHASE).
        self.ar_norm_lease = None
        self.ar_norm_row_bytes = _ar_norm_row_bytes(self.layers, c.hidden_size)
        self.delayed_ar_rows = _delayed_ar_rows(
            self.layers, c.hidden_size, self.compute_dtype
        )
        self.shared_split_ok = False

    @torch.no_grad()
    def forward(self, input_ids, positions, forward_batch, input_embeds=None):
        n = input_ids.shape[0] if input_embeds is None else input_embeds.shape[0]
        sp = self._seq_shard(forward_batch, n)
        res = self._embed(input_ids, input_embeds, sp)
        hidden = self.layers[0].attention_norm(res).to(self.compute_dtype)
        next_norms = [layer.attention_norm for layer in self.layers[1:]] + [self.norm]
        # SGLANG_OPT_ERGO_AR_NORM_FUSION: the push communicator and the attention
        # boundary's algorithm, once per forward (not in sequence-parallel extends)
        delayed = (
            sp is None
            and n in self.delayed_ar_rows
            and forward_batch.forward_mode.is_target_verify()
            and n == 8 * forward_batch.batch_size
        )
        ar_comm = self._ar_norm_comm(forward_batch, n, delayed) if sp is None else None
        ar = {"ar_comm": ar_comm, "ar_two_shot": 0 < _AR_NORM_TWO_SHOT_ATTN <= n}
        if delayed:
            ar["ar_delayed"] = True
        # SGLANG_OPT_ERGO_SHARED_AR_SPLIT_PHASE: the split shared all-reduce's
        # communicator, once per forward
        ar["ar_split"] = (
            self._shared_split_comm(forward_batch, n) if sp is None else None
        )
        aux = []
        with _replicated_mega_moe_context(forward_batch, n, sp):
            for lid, layer in enumerate(self.layers):
                res, hidden = layer(
                    res, hidden, next_norms[lid], positions, forward_batch, sp, **ar
                )
                if lid in self.aux_capture_layer_ids:
                    aux.append(res.to(self.compute_dtype))
        if sp is not None:
            # Every token's outputs: the LM head and the draft read all of them.
            hidden, packed = sp.gather_outputs(hidden, aux)
            if packed is not None and is_in_breakable_cuda_graph():
                # One output buffer serves every captured bucket, so keep the
                # replicated path's per-layer list.
                return hidden, list(packed.split(self.config.hidden_size, dim=-1))
            return hidden, packed
        return hidden, aux or None

    def _ar_norm_comm(self, fb, num_tokens: int, delayed=False):
        """The push communicator of the fused TP boundaries for this batch, or None
        (SGLANG_OPT_ERGO_AR_NORM_FUSION). The same on every rank."""
        lease = self.ar_norm_lease
        if not _AR_NORM_FUSION or lease is None:
            return None
        if not 1 <= num_tokens <= _AR_NORM_MAX_TOKENS:
            return None
        if delayed:
            if not fb.forward_mode.is_target_verify():
                return None
            if num_tokens * 2 * self.config.hidden_size > lease.request.push_slot_bytes:
                return None
            return lease.get_communicator()
        if not (fb.forward_mode.is_decode() or fb.forward_mode.is_target_verify()):
            return None
        # PE8 pushes a BF16 shared partial and an FP32 routed partial.
        width = self.ar_norm_row_bytes
        if _PE8_MEGA and (
            num_tokens <= _PE_LIMIT
            or (num_tokens in _PE_T32_ROWS and fb.forward_mode.is_target_verify())
        ):
            width = 6 * self.config.hidden_size
        if num_tokens * width > lease.request.push_slot_bytes:
            return None
        return lease.get_communicator()

    def _shared_split_comm(self, fb, num_tokens: int):
        """The push communicator of the split-phase shared all-reduce for this batch,
        or None (SGLANG_OPT_ERGO_SHARED_AR_SPLIT_PHASE): decode / target verify of
        1.._SHARED_AR_SPLIT_MAX_ROWS rows whose H rows fit the push slot. The same
        on every rank."""
        lease = self.ar_norm_lease
        if not _SHARED_AR_SPLIT or lease is None or not self.shared_split_ok:
            return None
        if not 1 <= num_tokens <= _SHARED_AR_SPLIT_MAX_ROWS:
            return None
        if not (fb.forward_mode.is_decode() or fb.forward_mode.is_target_verify()):
            return None
        if num_tokens * 2 * self.config.hidden_size > lease.request.push_slot_bytes:
            return None
        return lease.get_communicator()

    def _seq_shard(self, forward_batch, num_tokens: int) -> _sp.SeqShard | None:
        """This pass's rows under a sequence-parallel extend or target verify
        (SGLANG_OPT_ERGO_VERIFY_SEQ_PARALLEL_MIN_ROWS), else None."""
        if not self.seq_parallel:
            return None
        h = self.config.hidden_size
        if forward_batch.forward_mode.is_target_verify():
            return _sp.verify_seq_shard(forward_batch, num_tokens, h)
        return _sp.prefill_seq_shard(forward_batch, num_tokens, h)

    def _embed(self, input_ids, input_embeds, sp) -> torch.Tensor:
        """The fp32 residual stream's first rows: this rank's rows under `sp`,
        else every token."""
        x = self.tok_embeddings(input_ids) if input_embeds is None else input_embeds
        return x.float() if sp is None else sp.shard(x.float())


class ErgoForCausalLM(nn.Module):
    def __init__(self, config: ErgoConfig, quant_config=None, prefix: str = "") -> None:
        super().__init__()
        self.config, self.model = config, ErgoModel(config, quant_config, prefix)
        dp_lm, pfx = get_parallel().enable_dp_lm_head, add_prefix("output", prefix)
        o_kw = {"prefix": pfx, "use_attn_tp_group": dp_lm}
        self.output = _vpe.ParallelLMHead(config.vocab_size, config.hidden_size, **o_kw)
        self.logits_processor, self._weights_loaded = LogitsProcessor(config), False
        self.vr_gemm_table = _register_vr_gemm_table()
        self.vr_qkv_wide_table = _register_vr_qkv_wide_table()
        self.gb_wide_rows = _register_gb_wide_rows()
        self.replica_refresh = _ergo_replica_refresh(self.model)

    def precompile_kernels_after_loading(self) -> None:
        m, hidden = self.model, self.config.hidden_size
        if (_AR_NORM_FUSION or _SHARED_AR_SPLIT) and m.ar_norm_lease is None:
            m.ar_norm_lease = _request_ar_norm_workspace(hidden)
        if _PE8_MEGA:
            if envs.SGLANG_OPT_ERGO_AR_NORM_MEGA_ROWS.get():
                raise ValueError("Disable the wide MegaMoE row override with PE8")
            if (
                m.ar_norm_lease is None
                or m.ar_norm_lease.world_size != 8
                or m.ar_norm_lease.request.push_slot_bytes < _PE_PEAK_ROWS * 6 * hidden
            ):
                raise ValueError(
                    "Ergo PE8 Mega requires a TP8 symmetric push workspace"
                )
            layers = sum(
                isinstance(ff, ErgoMoEFeedForward) and ff.persistent_experts is not None
                for ff in m.modules()
            )
            logger.info(
                "Ergo PE8 Mega SM103 raw PDL W2 on %d layers, FP32 reduction for decode/verify rows 1..%d, MegaMoE fallback",
                layers,
                _PE_LIMIT,
            )
            if _PE_T32_ROWS:
                from sglang.kernels.ops.communication.fused_all_reduce import push
                from sglang.srt.runtime_context import get_spec

                spec = get_spec()
                if not (
                    spec.speculative_algorithm == "DSPARK"
                    and spec.speculative_num_draft_tokens == _PE_T32_DEPTH + 1
                    and hidden == 8192
                    and _ar_norm_cluster(hidden) == 8
                    and layers == 63
                ):
                    raise ValueError(
                        "PE32 requires matching DSpark width, H8192, 8 CTA clusters and 63 MoE layers"
                    )
                _, uc, mc = push.admit_pe32(4, torch.cuda.current_device())
                logger.info(
                    "Ergo PE32 verify depth=%d rows=%s preload=4 unicast=%s multicast=%s push_slot=%d",
                    _PE_T32_DEPTH,
                    _PE_T32_ROWS,
                    uc,
                    mc,
                    m.ar_norm_lease.request.push_slot_bytes,
                )
        if _SHARED_AR_SPLIT:
            m.shared_split_ok = _log_shared_split(m.ar_norm_lease, hidden)
        if envs.SGLANG_OPT_ERGO_MEGA_MOE_ROUTE_SIDE_STREAM.get():
            _log_mega_moe_route_side()
        _precompile_dense_gemm_kernels(self)

    @torch.no_grad()
    def forward(self, input_ids, positions, forward_batch, input_embeds=None):
        refresh, voting = self.replica_refresh, False
        if refresh is not None:
            x = input_ids if input_embeds is None else input_embeds
            voting = refresh.begin(forward_batch, x.shape[0], x.device)
        h, aux = self.model(input_ids, positions, forward_batch, input_embeds)
        if voting:
            refresh.finish(get_parallel().moe_ep_group.device_group)
        lp = self.logits_processor
        return lp(input_ids, h, self.output, forward_batch, aux_hidden_states=aux)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        expected, loaded, local_ex = _checkpoint_weight_names(self), set(), {}
        p = get_parallel()
        for ckpt_name, weight in weights:
            m = re.fullmatch(r"(.+)\[(\d+):\d+\]", ckpt_name)
            name, first_id = (m.group(1), int(m.group(2))) if m else (ckpt_name, 0)
            name = name if name.startswith("output.") else f"model.{name}"
            if name not in expected:
                raise ValueError(f"Unexpected Ergo weight: {ckpt_name} (r={p.tp_rank})")
            mod_name, _, leaf = name.rpartition(".")
            mod = self.get_submodule(mod_name)
            is_ex = isinstance(mod, ErgoMoEFeedForward)
            if is_ex and leaf in _expert_stack_params(mod):
                seen = local_ex.setdefault(name, set())
                nw = weight.shape[0] if weight.ndim else 0
                lo = max(first_id, mod.first_local_expert_id)
                hi = min(first_id + nw, mod.end_local_expert_id)
                dup = () if self._weights_loaded else seen.intersection(range(lo, hi))
                if dup:
                    raise ValueError(
                        f"Duplicate Ergo experts {name}: {sorted(dup)[:8]}"
                    )
                if mod.persistent_experts is not None:
                    mod.persistent_experts.load_slab(
                        leaf_name=leaf, experts=weight, first_expert_id=first_id
                    )
                seen.update(_load_experts(mod, leaf, weight, first_id))
            else:
                _load_checkpoint_weight(mod, leaf, weight)
                loaded.add(name)
        if not self._weights_loaded:
            for name, cov in local_ex.items():
                module = self.get_submodule(name.rpartition(".")[0])
                n_loc = module.experts.num_local_experts
                if module.replica_dynamic:
                    n_loc -= module.replica_plan.num_replicas
                if len(cov) != n_loc:
                    msg = f"Ergo {name}: {len(cov)}/{n_loc} (ep={p.moe_ep_rank})"
                    raise ValueError(msg)
                loaded.add(name)
            if missing := sorted(expected - loaded):
                raise ValueError(
                    f"Missing Ergo weights (r={p.tp_rank}): {missing[:10]}"
                )
        self.post_load_weights()

    def post_load_weights(self) -> None:
        pe_layers = []
        for module in self.modules():
            if isinstance(module, ErgoResidual):
                module.refresh_coefficients()
            elif isinstance(module, ErgoAttention) and module.sp_peer is not None:
                module.build_sp_peer_weights()
            elif isinstance(module, ErgoMoEFeedForward):
                module.finalize_replicas()
                if module.persistent_experts is not None:
                    pe_layers.append(module)
                if module.sp_replicated_shared:
                    module.build_sp_replicated_shared()
        for module in pe_layers:
            module.persistent_experts.finalize(
                output_norm_scale=module.expert_output_norm.scale.data
            )
        if pe_layers:
            p = get_parallel()
            init_ergo_persistent_experts_runtime(
                group=p.attn_tp_group, ep_rank=p.moe_ep_rank
            )
        self._weights_loaded = True

    get_input_embeddings = lambda self: self.model.tok_embeddings
    lm_head = property(lambda self: self.output)
    capture_aux_hidden_states = property(lambda s: bool(s.model.aux_capture_layer_ids))
    get_embed_and_head = lambda s: (s.model.tok_embeddings.weight, s.output.weight)
    get_attention_sliding_window_size = lambda s: s.config.local_attention_window - 1

    def set_dflash_layers_to_capture(self, layer_ids: list[int]) -> None:
        if not all(0 <= lid < len(self.model.layers) for lid in layer_ids):
            raise ValueError(f"Capture layer ids out of range: {layer_ids}")
        self.model.aux_capture_layer_ids = tuple(layer_ids)


class ErgoBlock(nn.Module):
    def __init__(self, c: ErgoConfig, lid: int, qcfg, prefix: str) -> None:
        super().__init__()
        self._has_next_attention = lid + 1 < c.num_hidden_layers
        h, eps = c.hidden_size, c.rms_norm_eps
        self.attention_norm, self.ffn_norm = ErgoRMSNorm(h, eps), ErgoRMSNorm(h, eps)
        self.attention = ErgoAttention(c, lid, add_prefix("attention", prefix))
        self.post_attention_norm = ErgoRMSNorm(h, eps)
        self.post_attention_residual = ErgoResidual(h)
        pfx = add_prefix("feed_forward", prefix)
        if not c.num_experts or lid < c.num_dense_blocks:
            self.feed_forward = ErgoDenseFeedForward(c, not c.num_experts, pfx)
        else:
            self.feed_forward = ErgoMoEFeedForward(c, lid, qcfg, pfx)
        self.post_ffn_norm = ErgoRMSNorm(h, eps)
        self.post_ffn_residual = ErgoResidual(h)

    def forward(
        self,
        res,
        x,
        next_norm,
        pos,
        fb,
        sp=None,
        ar_comm=None,
        ar_two_shot=False,
        ar_split=None,
        ar_delayed=False,
    ):
        """With `sp` (a sequence-parallel extend), res, x and both outputs hold
        this rank's rows only. With `ar_comm` (SGLANG_OPT_ERGO_AR_NORM_FUSION;
        never with `sp`), the TP all-reduces run fused with the boundary norms
        after them; `ar_two_shot` picks the attention boundary's 2-shot push. With
        `ar_split` (SGLANG_OPT_ERGO_SHARED_AR_SPLIT_PHASE; never with `sp`), a
        MegaMoE layer's shared all-reduce is split around MegaMoE and fused with
        the MoE boundary norms."""
        an, ar = self.post_attention_norm, self.post_attention_residual
        fn, fr = self.post_ffn_norm, self.post_ffn_residual
        moe = isinstance(self.feed_forward, ErgoMoEFeedForward)
        if ar_comm is not None:
            partial = self.attention(x, pos, fb, skip_all_reduce=True)
            bd = (an, ar, self.ffn_norm)
            res, ffn_in = _ar_norm_boundary(
                ar_comm, partial, res, *bd, ar_two_shot, ar_delayed
            )
            parts = self.feed_forward.forward_partials(ffn_in, fb) if moe else None
            if parts is not None:
                return self._ar_norm_moe_boundary(ar_comm, *parts, res, next_norm)
        elif (
            _VERIFY_RS_NORM
            and sp is not None
            and res.dtype == torch.float32
            and an.eps == self.ffn_norm.eps
            and sp.can_fuse_verify_rs(self.attention.wo, x)
            and current_arch().is_sm(10, 3)
            and not self.attention._use_sp_peer(sp, x)
        ):
            partial = self.attention(x, pos, fb, sp, skip_all_reduce=True)
            # Only publish rows whose next consumer calls sp.gather. The
            # rows-only MegaMoE route reads this rank's slice until the join.
            publish = _VERIFY_RS_GATHER and (
                not moe
                or (
                    self.feed_forward.use_mega_moe
                    and self.feed_forward.shard_shared_expert
                )
            )
            res, ffn_in = sp.verify_rs_norm(
                partial, res, an, ar, self.ffn_norm, publish=publish
            )
        else:
            attn = self.attention(x, pos, fb, sp)
            res, ffn_in = _blend(attn, res, an, ar, self.ffn_norm)
        if sp is not None and moe and _SP_FP32_MOE_BLEND:
            # The replicated shared expert produces a private BF16 result.
            # Preserve both roundings around its sum with the routed result.
            if (
                fb.forward_mode == ForwardMode.EXTEND
                and self.feed_forward.sp_replicated_shared
                and self.feed_forward.rms_norm_eps == fn.eps
                and ffn_in.is_cuda
                and torch.version.hip is None
                and ffn_in.dtype == torch.bfloat16
                and res.dtype == torch.float32
                and ffn_in.shape[1] == 8192
                and 0 < ffn_in.shape[0] <= 2048
            ):
                sh, routed = self.feed_forward.seq_parallel_parts(ffn_in, sp)
                return self._moe_blend(
                    sh, routed, ffn_in.dtype, res, next_norm, sp_fp32_add=True
                )
        if ar_split is not None and moe:
            routed = self.feed_forward.forward_mega_moe_split(ffn_in, fb, ar_split)
            if routed is not None:
                # The shared partial was pushed beside MegaMoE: reduce it here.
                return self._split_megamoe_boundary(ar_split, routed, res, next_norm)
        # A verify pass keeps the replicated verify path's MoE-out kernel
        # (SGLANG_OPT_ERGO_FUSE_FFN_OUT_NORMS), run on this rank's rows.
        if (
            sp is not None
            and moe
            and (_PREFILL_FUSE_FFN_OUT_NORMS or (sp.verify and _FUSE_FFN_OUT_NORMS))
        ):
            return self._seq_parallel_moe_blend(ffn_in, res, next_norm, sp)
        if sp is None and moe and _FUSE_FFN_OUT_NORMS and ffn_in.shape[0]:
            sh, routed = self.feed_forward.forward_parts(ffn_in, fb)
            return self._moe_blend(sh, routed, ffn_in.dtype, res, next_norm)
        return _blend(self.feed_forward(ffn_in, fb, sp), res, fn, fr, next_norm)

    def _seq_parallel_moe_blend(self, ffn_in, res, next_norm, sp):
        """SGLANG_OPT_ERGO_PREFILL_FUSE_FFN_OUT_NORMS: on this rank's rows of a
        sequence-parallel extend, the MoE output norm and the post-FFN
        norm-blend-norm in one launch (bit-identical to the two)."""
        ff, fn, fr = self.feed_forward, self.post_ffn_norm, self.post_ffn_residual
        if (
            _VERIFY_MOE_RS_NORM
            and sp.verify
            and ff.shard_shared_expert
            and ff.use_mega_moe
            and not ff.allreduce_ep
            and res.dtype == torch.float32
            and fn.eps == next_norm.eps
            and sp.can_fuse_verify_rs(ff.shared_down_proj, ffn_in)
            and current_arch().is_sm(10, 3)
        ):
            # The rows-only MegaMoE path leaves the symmetric partial intact.
            # Its side stream joins before the local routed result is produced.
            partial, routed = ff.seq_parallel_parts(ffn_in, sp, defer_rs=True)
            return sp.verify_rs_norm(
                partial,
                res,
                fn,
                fr,
                next_norm,
                routed=routed,
                shared_norm_weight=ff.shared_expert_output_norm.scale,
                publish=_VERIFY_RS_GATHER
                and self._has_next_attention
                and not self.attention._use_sp_peer(sp, ffn_in),
            )
        sh, routed = ff.seq_parallel_parts(ffn_in, sp)
        return self._moe_blend(sh, routed, ffn_in.dtype, res, next_norm)

    def _moe_blend(self, sh, routed, dtype, res, next_norm, *, sp_fp32_add=False):
        """The MoE output from its parts (the shared expert's output before its
        norm and the routed sum) blended into `res`, as one launch where the
        parts allow (SGLANG_OPT_ERGO_[PREFILL_]FUSE_FFN_OUT_NORMS)."""
        ff, fn, fr = self.feed_forward, self.post_ffn_norm, self.post_ffn_residual
        if sh.dtype == routed.dtype == dtype and sh.shape == res.shape:
            return ergo_moe_out_norm_residual_norm(
                sh,
                routed,
                res,
                shared_norm_weight=ff.shared_expert_output_norm.scale,
                branch_norm_weight=fn.weight,
                branch_coefficient=fr.branch_coefficient,
                residual_coefficient=fr.residual_coefficient,
                next_norm_weight=next_norm.weight,
                eps=fn.eps,
                sp_fp32_add=sp_fp32_add,
            )
        out = ff.moe_output(sh, routed, dtype)
        return _blend(out, res, fn, fr, next_norm)

    def _ar_norm_moe_boundary(self, comm, shared, routed, res, next_norm):
        """`ergo_moe_out_norm_residual_norm` of the all-reduced shared and routed
        partials as one push kernel (no pack kernel), 1-shot. `routed`: this rank's
        partial, or (SGLANG_OPT_ERGO_PE_RAW_TAIL) a dict of the persistent experts'
        raw outputs, which the push kernel's prologue sums into the same partial."""
        from sglang.kernels.ops.communication.fused_all_reduce import push

        fn, fr, ff = self.post_ffn_norm, self.post_ffn_residual, self.feed_forward
        raw = isinstance(routed, dict)
        if raw and _PE8_MEGA and shared.shape[0] in _PE_T32_ROWS:
            op = push.ergo_pe32_raw_moe_out_all_reduce_norm_residual_norm
        elif raw and _PE8_MEGA:
            op = push.ergo_pe8_raw_moe_out_all_reduce_norm_residual_norm
        elif raw:
            op = push.ergo_pe_raw_moe_out_all_reduce_norm_residual_norm
        else:
            op = push.ergo_moe_out_all_reduce_norm_residual_norm
        return op(
            comm,
            shared.contiguous(),
            routed if raw else routed.contiguous(),
            res.contiguous(),
            shared_norm_weight=ff.shared_expert_output_norm.scale,
            branch_norm_weight=fn.weight,
            branch_coefficient=fr.branch_coefficient,
            residual_coefficient=fr.residual_coefficient,
            next_norm_weight=next_norm.weight,
            eps=fn.eps,
            cluster_size=_ar_norm_cluster(shared.shape[1]),
            trigger_after_push=_AR_NORM_TRIGGER,
        )

    def _split_megamoe_boundary(self, comm, routed, res, next_norm):
        """The consumer half of the split-phase shared all-reduce
        (SGLANG_OPT_ERGO_SHARED_AR_SPLIT_PHASE): `allreduce(shared)` from the partials
        `forward_mega_moe_split` pushed, then `ergo_moe_out_norm_residual_norm(.,
        routed, ...)` in the same kernel. `routed`: MegaMoE's rows."""
        from sglang.kernels.ops.communication.fused_all_reduce import push

        fn, fr, ff = self.post_ffn_norm, self.post_ffn_residual, self.feed_forward
        return push.ergo_megamoe_out_split_norm_residual_norm(
            comm,
            routed.contiguous(),
            res.contiguous(),
            shared_norm_weight=ff.shared_expert_output_norm.scale,
            branch_norm_weight=fn.weight,
            branch_coefficient=fr.branch_coefficient,
            residual_coefficient=fr.residual_coefficient,
            next_norm_weight=next_norm.weight,
            eps=fn.eps,
            cluster_size=_ar_norm_cluster(routed.shape[1]),
            trigger_early=True,
        )


# SGLANG_ERGO_FUSE_QK_NORM: the q and k head norms read the strided QKV output in
# one launch (bit-identical to the contiguous copies + per-head norm launches).
_FUSE_QK_NORM = envs.SGLANG_ERGO_FUSE_QK_NORM.get()
# SGLANG_ERGO_FUSE_QK_NORM_ROPE_KV: decode and target verify on a backend with a
# fused K/V store target (trtllm_mha): the q/k norm also applies RoPE
# (sliding-window layers) and stores K/V into the layer's cache (FP8, or a BF16
# window sub-pool); the attention call then skips its own store. Bit-identical.
_FUSE_QK_NORM_ROPE_KV = envs.SGLANG_ERGO_FUSE_QK_NORM_ROPE_KV.get()
# SGLANG_OPT_ERGO_PREFILL_QK_ROPE_KV=5: EXTEND passes on trtllm_mha, the same norm +
# RoPE + K/V store as one token-major launch (fused_qk_rope_kv_rows, ROWS tokens a
# program); FP8 or BF16 K/V per the layer's pool. Bit-identical.
_BCG_QK_MIN_TOKENS = envs.SGLANG_OPT_ERGO_BCG_QK_MIN_TOKENS.get()
_PREFILL_QK_ROPE_KV = envs.SGLANG_OPT_ERGO_PREFILL_QK_ROPE_KV.get()
if _PREFILL_QK_ROPE_KV not in (0, 5):
    raise ValueError(
        f"SGLANG_OPT_ERGO_PREFILL_QK_ROPE_KV={_PREFILL_QK_ROPE_KV}: expected 0 or 5"
    )
_PREFILL_QK_ROPE_KV_ROWS = max(1, envs.SGLANG_OPT_ERGO_PREFILL_QK_ROPE_KV_ROWS.get())
# SGLANG_OPT_ERGO_VERIFY_QK_ROPE_KV_MIN_ROWS: decode / target verify from this many
# token rows up, the SGLANG_ERGO_FUSE_QK_NORM_ROPE_KV launch as that token-major
# kernel (_ROWS tokens a program; one KV head per rank) instead of one program per
# head row. Bit-identical.
_VERIFY_QK_ROPE_KV_MIN_ROWS = max(
    0, envs.SGLANG_OPT_ERGO_VERIFY_QK_ROPE_KV_MIN_ROWS.get()
)
_VERIFY_QK_ROPE_KV_ROWS = max(1, envs.SGLANG_OPT_ERGO_VERIFY_QK_ROPE_KV_ROWS.get())
_SWA_VERIFY_PRELOAD = envs.SGLANG_OPT_ERGO_SWA_VERIFY_PRELOAD.get()
_SWA_VERIFY_KV4 = envs.SGLANG_OPT_ERGO_SWA_VERIFY_KV4.get()


def _use_swa_verify_kv4(rows, batch):
    # These uniform capture widths have a bitwise check for the packed path.
    if rows == 8 * batch:
        if batch == 40 or (16 <= batch <= 32 and batch % 2 == 0):
            return True
        return batch in (48, 56, 60, 64, 68, 72, 76, 77, 80, 88, 96, 112, 128)
    if rows == 9 * batch:
        return batch in (48, 50, 51, 52, 56, 60, 61, 64, 68, 72, 76, 77, 80, 88, 96)
    return False


def _sp_peer_linear(x, weight):
    """FP32 accumulation and output. Round once at the BF16 boundary."""
    return torch.mm(x, weight.t(), out_dtype=torch.float32).to(torch.bfloat16)


class ErgoAttention(nn.Module):
    def __init__(self, c: ErgoConfig, layer_id: int, prefix: str) -> None:
        super().__init__()
        h, hd, eps = c.hidden_size, c.head_dim, c.rms_norm_eps
        nh, nkv, self.head_dim = c.num_attention_heads, c.num_key_value_heads, hd
        is_local = (layer_id + 1) % c.global_attention_every_n_layers != 0
        kw = {"bias": False, "parallel_group": "attn_tp"}
        wp, op = add_prefix("wqkv", prefix), add_prefix("wo", prefix)
        self.wqkv = _lin.QKVParallelLinear(h, hd, nh, nkv, prefix=wp, **kw)
        self._vector_qkv = None
        wo_kw = {"prefix": op, "use_dp_attention_reduce": True, **kw}
        self.wo = _lin.RowParallelLinear(nh * hd, h, **wo_kw)
        self.q_norm, self.k_norm = ErgoRMSNorm(hd, eps), ErgoRMSNorm(hd, eps)
        r_kw = {"rotary_dim": hd, "max_position": c.max_position_embeddings}
        r_kw |= {"base": c.rope_theta, "is_neox_style": False}
        self.rotary_emb = get_rope(hd, **r_kw) if is_local else None
        gs, win = c.global_attention_scale, c.local_attention_window - 1
        g_scale = gs if not is_local and gs is not None else 1.0
        q = self.wqkv
        a_kw = {"num_kv_heads": q.num_kv_heads, "layer_id": layer_id}
        a_kw |= {"sliding_window_size": win if is_local else -1}
        a_kw["prefix"] = add_prefix("attn", prefix)
        self.attn = RadixAttention(q.num_heads, hd, hd**-0.5 * g_scale, **a_kw)
        self.sp_peer = None

    def enable_sp_peer(self, exchange):
        """Allocate before sizing the KV pool. Decode keeps its TP weights."""
        self.sp_peer = exchange
        self.register_buffer(
            "wqkv_full",
            torch.empty(10240, 8192, dtype=torch.bfloat16),
            persistent=False,
        )
        self.register_buffer(
            "wo_full", torch.empty(8192, 8192, dtype=torch.bfloat16), persistent=False
        )

    @torch.no_grad()
    def build_sp_peer_weights(self):
        """Build [TP rank, local QKV] output rows and rank-major Wo columns."""
        grp = get_parallel().attn_tp_group
        q, o = self.wqkv.weight, self.wo.weight
        if (
            q.shape != (1280, 8192)
            or o.shape != (8192, 1024)
            or q.dtype != torch.bfloat16
            or o.dtype != torch.bfloat16
            or self.wqkv.bias is not None
            or self.wo.bias is not None
        ):
            raise ValueError(
                "Ergo TP8 peer exchange needs unquantized BF16 projections"
            )
        self.wqkv_full.copy_(grp.all_gather(q.contiguous(), dim=0))
        self.wo_full.copy_(grp.all_gather(o.contiguous(), dim=1))

    def _use_sp_peer(self, sp, x):
        return (
            self.sp_peer is not None
            and sp.multimem is not None
            and sp.num_tokens >= _SP_ATTN_PEER_MIN_TOKENS
            and x.dtype == torch.bfloat16
        )

    def forward(
        self, hidden_states, positions, forward_batch, sp=None, skip_all_reduce=False
    ):
        """With `skip_all_reduce`, return this rank's partial of `wo` to
        the caller that fuses its all-reduce or verify reduce-scatter."""
        # Idle DP ranks run empty batches, which RoPE cannot reshape.
        if hidden_states.shape[0] == 0:
            return hidden_states
        if sp is None and _QKV_GEMM_EPILOGUE and _FUSE_QK_NORM_ROPE_KV:
            q = self._qkv_norm_rope_store_kv(hidden_states, positions, forward_batch)
            if q is not None:
                out = self.attn(q, None, None, forward_batch, save_kv_cache=False)
                return self.wo(out, skip_all_reduce=skip_all_reduce)[0]
        qkv = self._project_qkv(hidden_states, sp, forward_batch)
        qs, kvs = self.wqkv.q_proj_shard_size, self.wqkv.kv_proj_shard_size
        if (
            _BCG_QK_MIN_TOKENS > 0
            and is_in_breakable_cuda_graph()
            and forward_batch.forward_mode == ForwardMode.EXTEND
            and _BCG_QK_MIN_TOKENS <= qkv.shape[0] <= 6144
        ):
            slots = getattr(forward_batch, "ergo_bcg_slots", None)
            # Below the SP threshold the ordinary local projection has
            # the same full-bucket TP8 output as the gathered projection.
            if slots is None or qs != 1024 or kvs != 128:
                raise RuntimeError("Expected TP8 Ergo graph and stable write slots")
            slot_row = int(get_attn_backend()._is_window_layer(self.attn))
            q = self._prefill_norm_rope_store_kv(
                qkv,
                positions,
                forward_batch,
                graph_slots=slots[slot_row, : qkv.shape[0]],
                live_tokens=slots[0, 6144:],
            )
            if q is None:
                raise RuntimeError("Unsupported Ergo BCG fused QK store target")
            out = self.attn(q, None, None, forward_batch, save_kv_cache=False)
            return self._project_out(out, sp, skip_all_reduce)
        if (
            _PREFILL_QK_ROPE_KV
            and forward_batch.forward_mode == ForwardMode.EXTEND
            # A breakable prefill graph runs attention (and its K/V store of the
            # real rows) eagerly between captured segments; the fused store would
            # run in the captured segment over the bucket's padded rows, so graph
            # passes keep the stock chain.
            and not is_in_breakable_cuda_graph()
        ):
            q = self._prefill_norm_rope_store_kv(qkv, positions, forward_batch)
            if q is not None:
                out = self.attn(q, None, None, forward_batch, save_kv_cache=False)
                return self._project_out(out, sp, skip_all_reduce)
        if _FUSE_QK_NORM_ROPE_KV:
            q = self._norm_rope_store_kv(qkv, positions, forward_batch)
            if q is not None:
                out = self.attn(q, None, None, forward_batch, save_kv_cache=False)
                return self._project_out(out, sp, skip_all_reduce)
        if _FUSE_QK_NORM:
            qn, kn = self.q_norm, self.k_norm
            q, k = fused_qk_rmsnorm_from_qkv(
                qkv,
                qn.weight,
                kn.weight,
                qn.eps,
                q_size=qs,
                k_size=kvs,
                head_dim=self.head_dim,
            )
            v = qkv[:, qs + kvs :]
        else:
            q, k, v = qkv.split([qs, kvs, kvs], dim=-1)
            q, k = self._norm_heads(q, self.q_norm), self._norm_heads(k, self.k_norm)
        if self.rotary_emb is not None:
            q, k = self.rotary_emb(positions, q, k)
        out = self.attn(q, k, v, forward_batch)
        return self._project_out(out, sp, skip_all_reduce)

    def _project_qkv(self, hidden_states, sp, forward_batch) -> torch.Tensor:
        """wqkv of every token of the pass. Under a sequence-parallel extend
        `hidden_states` is this rank's rows: the heads in between see every
        token. The peer path projects local rows first, then writes each head
        group straight into its destination rank's contiguous QKV tensor."""
        if sp is not None:
            if self._use_sp_peer(sp, hidden_states):
                full = _sp_peer_linear(hidden_states, self.wqkv_full)
                qkv = self.sp_peer.qkv(full, sp.num_tokens)
                if not self.sp_peer.logged_qkv:
                    self.sp_peer.logged_qkv = True
                    logger.info(
                        "Ergo SP peer Wqkv TP%d BF16->FP32->BF16 rows=%d tokens=%d full=%s local=%s",
                        self.sp_peer.rank,
                        sp.rows,
                        sp.num_tokens,
                        tuple(full.shape),
                        tuple(qkv.shape),
                    )
                return qkv
            hidden_states = sp.gather(hidden_states)[: sp.num_tokens]
        elif self._vector_qkv is not None:
            m = hidden_states.shape[0]
            if (
                m in self._vector_qkv
                and forward_batch.forward_mode.is_target_verify()
                and forward_batch.ragged_verify_layout is None
                and m == 8 * forward_batch.batch_size
                and not get_forward().sp_active
                and hidden_states.shape == (m, 8192)
                and hidden_states.dtype == torch.bfloat16
                and hidden_states.is_contiguous()
                and hidden_states.data_ptr() % 32 == 0
            ):
                return _run_vector_qkv(
                    hidden_states, self.wqkv.weight, self._vector_qkv[m]
                )
        return self.wqkv(hidden_states)[0]

    def _project_out(self, attn_out, sp, skip_all_reduce=False) -> torch.Tensor:
        """wo summed over TP; under a sequence-parallel extend, this rank's
        rows of that sum. The peer path returns heads to their row owners for
        a single full-K BF16 projection with FP32 accumulation. With
        `skip_all_reduce`, this rank's partial."""
        if sp is not None:
            if skip_all_reduce:
                return sp.project_partial(self.wo, attn_out)
            if self._use_sp_peer(sp, attn_out):
                x = self.sp_peer.wo(attn_out.contiguous(), sp.num_tokens)
                result = _sp_peer_linear(x, self.wo_full)
                if not self.sp_peer.logged_wo:
                    self.sp_peer.logged_wo = True
                    logger.info(
                        "Ergo SP peer Wo TP%d BF16->FP32->BF16 rows=%d tokens=%d full=%s local=%s",
                        self.sp_peer.rank,
                        sp.rows,
                        sp.num_tokens,
                        tuple(x.shape),
                        tuple(result.shape),
                    )
                return result
            return sp.row_parallel(self.wo, attn_out)
        return self.wo(attn_out, skip_all_reduce=skip_all_reduce)[0]

    def _fused_kv_write_target(self, forward_batch, extend: bool = False):
        """The backend's fused K/V store target for this layer, or None when it has
        none for this pass or the layer's RoPE is not the fused kernels' (GPT-J
        pairs, full-width rotation, fp32 table). `extend`: for an EXTEND pass
        (SGLANG_OPT_ERGO_PREFILL_QK_ROPE_KV)."""
        rope = self.rotary_emb
        if rope is not None and not (
            type(rope) is RotaryEmbedding
            and not rope.is_neox_style
            and not rope.use_fallback_kernel
            and rope.rotary_dim == self.head_dim
            and rope.cos_sin_cache.dtype == torch.float32
            and not rope._force_native
        ):
            return None
        target_fn = getattr(get_attn_backend(), "fused_kv_write_target", None)
        if target_fn is None:
            return None
        if extend:
            try:
                return target_fn(self.attn, forward_batch, extend=True)
            except TypeError:
                # A backend whose fused store target has no extend form.
                return None
        return target_fn(self.attn, forward_batch)

    def _norm_rope_store_kv(self, qkv, positions, forward_batch):
        """BF16 Q normed and rotated, with K/V already in the layer's cache (FP8 or
        BF16); None when the backend would not take its fused store."""
        target = self._fused_kv_write_target(forward_batch)
        if target is None or qkv.dtype != torch.bfloat16:
            return None
        rope, qn = self.rotary_emb, self.q_norm
        qs, kvs = self.wqkv.q_proj_shard_size, self.wqkv.kv_proj_shard_size
        pack_kv = (
            _SWA_VERIFY_KV4
            and rope is not None
            and _use_swa_verify_kv4(qkv.shape[0], forward_batch.batch_size)
            and current_arch().is_sm(10, 3)
        )
        if (
            (pack_kv or _SWA_VERIFY_PRELOAD)
            and rope is not None
            and forward_batch.forward_mode.is_target_verify()
            and forward_batch.ragged_verify_layout is None
            and (
                pack_kv
                or qkv.shape[0] == 8 * forward_batch.batch_size
                or (
                    3 <= forward_batch.batch_size <= 8
                    and qkv.shape[0] == 7 * forward_batch.batch_size
                )
            )
            and self.attn.sliding_window_size == 511
            and self.head_dim == kvs == 128
            and qs == 1024
        ):
            from sglang.kernels.ops.layernorm.ergo_swa_qk import try_swa_verify_qk

            result = try_swa_verify_qk(
                qkv,
                qn.weight,
                self.k_norm.weight,
                qn.eps,
                k_cache=target.k_cache,
                v_cache=target.v_cache,
                cache_loc=target.cache_loc,
                positions=positions,
                cos_sin_cache=rope.cos_sin_cache,
                pack_kv=pack_kv,
            )
            if result is not None:
                if self.attn.layer_id == 0 and torch.cuda.is_current_stream_capturing():
                    logger.info(
                        "Ergo SWA QK preload captured rows=%d heads=8 kv=1 pack_kv=%s",
                        qkv.shape[0],
                        pack_kv,
                    )
                return result
        if (
            _VERIFY_QK_ROPE_KV_MIN_ROWS
            and qkv.shape[0] >= _VERIFY_QK_ROPE_KV_MIN_ROWS
            and self.head_dim == 128
            and kvs == self.head_dim
            and (qs // self.head_dim) & (qs // self.head_dim - 1) == 0
            and target.k_cache.dtype in (torch.float8_e4m3fn, torch.bfloat16)
        ):
            from sglang.kernels.ops.layernorm.fused_qk_rope_kv_rows import (
                fused_qk_rope_kv_rows,
            )

            return fused_qk_rope_kv_rows(
                qkv,
                qn.weight,
                self.k_norm.weight,
                qn.eps,
                q_size=qs,
                k_size=kvs,
                head_dim=self.head_dim,
                k_cache=target.k_cache,
                v_cache=target.v_cache,
                cache_loc=target.cache_loc,
                k_scale=target.k_scale,
                v_scale=target.v_scale,
                positions=positions if rope is not None else None,
                cos_sin_cache=rope.cos_sin_cache if rope is not None else None,
                rows=_VERIFY_QK_ROPE_KV_ROWS,
            )
        return fused_qk_rmsnorm_rope_kv_from_qkv(
            qkv,
            qn.weight,
            self.k_norm.weight,
            qn.eps,
            q_size=self.wqkv.q_proj_shard_size,
            k_size=self.wqkv.kv_proj_shard_size,
            head_dim=self.head_dim,
            k_cache=target.k_cache,
            v_cache=target.v_cache,
            cache_loc=target.cache_loc,
            k_scale=target.k_scale,
            v_scale=target.v_scale,
            positions=positions if rope is not None else None,
            cos_sin_cache=rope.cos_sin_cache if rope is not None else None,
        )

    def _prefill_norm_rope_store_kv(
        self, qkv, positions, forward_batch, *, graph_slots=None, live_tokens=None
    ):
        """`_norm_rope_store_kv` for an EXTEND pass, as one token-major launch
        (SGLANG_OPT_ERGO_PREFILL_QK_ROPE_KV): bf16 Q with K/V already in the cache,
        or None when the backend would not take its fused store path."""
        target = self._fused_kv_write_target(forward_batch, extend=True)
        qs, kvs = self.wqkv.q_proj_shard_size, self.wqkv.kv_proj_shard_size
        if (
            target is None
            or qkv.dtype != torch.bfloat16
            or self.head_dim != 128
            or kvs != self.head_dim
            or (qs // self.head_dim) & (qs // self.head_dim - 1)
            or target.cache_loc.shape != (qkv.shape[0],)
            or target.k_cache.dtype not in (torch.float8_e4m3fn, torch.bfloat16)
        ):
            return None
        rope = self.rotary_emb
        if rope is not None and not (
            positions.shape == (qkv.shape[0],) and positions.stride(0) == 1
        ):
            return None
        from sglang.kernels.ops.layernorm.fused_qk_rope_kv_rows import (
            fused_qk_rope_kv_rows,
        )

        return fused_qk_rope_kv_rows(
            qkv,
            self.q_norm.weight,
            self.k_norm.weight,
            self.q_norm.eps,
            q_size=qs,
            k_size=kvs,
            head_dim=self.head_dim,
            k_cache=target.k_cache,
            v_cache=target.v_cache,
            cache_loc=(
                target.cache_loc.contiguous() if graph_slots is None else graph_slots
            ),
            k_scale=target.k_scale,
            v_scale=target.v_scale,
            positions=positions if rope is not None else None,
            cos_sin_cache=rope.cos_sin_cache if rope is not None else None,
            rows=_PREFILL_QK_ROPE_KV_ROWS,
            live_tokens=live_tokens,
        )

    def _qkv_norm_rope_store_kv(self, hidden_states, positions, forward_batch):
        """`_norm_rope_store_kv(wqkv(hidden_states), ...)` as one warp split-K GEMM
        with the norm, RoPE and K/V store in its epilogue
        (SGLANG_OPT_ERGO_QKV_GEMM_EPILOGUE, same bytes); None where it does not
        apply (then the caller takes the unfused path)."""
        weight, m = self.wqkv.weight, hidden_states.shape[0]
        tactic = _qkv_epilogue_tactic(m, *weight.shape)
        if tactic is None or not (
            self.head_dim == 128
            and hidden_states.dim() == 2
            and hidden_states.dtype == weight.dtype == torch.bfloat16
            and hidden_states.is_contiguous()
            and weight.is_contiguous()
            and hidden_states.data_ptr() % 32 == 0
            and weight.data_ptr() % 32 == 0
            and getattr(self.wqkv, "bias", None) is None
            and isinstance(self.wqkv.quant_method, UnquantizedLinearMethod)
            and positions.dim() == 1
            and positions.dtype == torch.int64
            and positions.is_contiguous()
        ):
            return None
        target = self._fused_kv_write_target(forward_batch)
        if target is None:
            return None
        # The layer's pool dtype: FP8 E4M3 (scaled) or BF16 (the BF16 SWA window
        # sub-pool, SGLANG_OPT_SWA_KV_CACHE_DTYPE).
        kc, vc, loc = target.k_cache, target.v_cache, target.cache_loc
        if (
            kc.dtype not in (torch.float8_e4m3fn, torch.bfloat16)
            or vc.dtype != kc.dtype
            or loc.dtype != torch.int64
            or not loc.is_contiguous()
            or loc.shape[0] != m
            or kc.stride(1) != 1
            or vc.stride(1) != 1
        ):
            return None
        from sglang.kernels.ops.gemm.dense_bf16_gemm_warp_splitk import WarpSplitKTactic
        from sglang.kernels.ops.gemm.dense_bf16_gemm_warp_splitk_qkv import (
            qkv_epilogue_compile_key,
            qkv_epilogue_compiled,
            run_qkv_norm_rope_kv,
        )

        tactic, rope, qn = WarpSplitKTactic(*tactic), self.rotary_emb, self.q_norm
        n_q, n_kv = self.wqkv.num_heads, self.wqkv.num_kv_heads
        capturing = get_is_capture_mode() or torch.cuda.is_current_stream_capturing()
        if capturing and not qkv_epilogue_compiled(
            qkv_epilogue_compile_key(
                hidden_states.device.index,
                *weight.shape,
                tactic,
                num_q_heads=n_q,
                num_kv_heads=n_kv,
                eps=qn.eps,
                apply_rope=rope is not None,
                norm_weight_dtype=qn.weight.dtype,
                loc_dtype=loc.dtype,
                pos_dtype=positions.dtype,
                early_trigger=_QKV_GEMM_EARLY_TRIGGER,
                store_fp8_kv=kc.dtype == torch.float8_e4m3fn,
            )
        ):
            # Not precompiled: no JIT compile under graph capture. Never expected
            # (_precompile_qkv_epilogue covers every pool dtype the layer can get).
            sliding = self.attn.sliding_window_size >= 0
            _warn_qkv_epilogue_not_precompiled(sliding, kc.dtype, m)
            return None
        return run_qkv_norm_rope_kv(
            hidden_states,
            weight.T,
            hidden_states.new_empty((m, weight.shape[0])),
            tactic,
            q_weight=qn.weight,
            k_weight=self.k_norm.weight,
            eps=qn.eps,
            num_q_heads=n_q,
            num_kv_heads=n_kv,
            k_cache=kc,
            v_cache=vc,
            cache_loc=loc,
            k_scale=target.k_scale,
            v_scale=target.v_scale,
            positions=positions if rope is not None else None,
            cos_sin_cache=rope.cos_sin_cache if rope is not None else None,
            early_trigger=_QKV_GEMM_EARLY_TRIGGER,
        )

    def _norm_heads(self, heads: torch.Tensor, norm: ErgoRMSNorm) -> torch.Tensor:
        rows = heads.contiguous().view(-1, self.head_dim)
        return _rms_norm_rows_(rows, norm.weight, norm.eps).view(heads.shape)


class ErgoDenseFeedForward(nn.Module):
    def __init__(self, c: ErgoConfig, gated: bool, prefix: str) -> None:
        super().__init__()
        h = c.hidden_size
        d = c.intermediate_size if gated else c.first_dense_intermediate_size
        kw = {"bias": False, "parallel_group": "attn_tp"}
        if gated:
            p_ug = add_prefix("up_gate", prefix)
            self.up_gate = _lin.MergedColumnParallelLinear(h, [d, d], prefix=p_ug, **kw)
        else:
            p_up = add_prefix("up", prefix)
            self.up = _lin.ColumnParallelLinear(h, d, prefix=p_up, **kw)
        dn = {"prefix": add_prefix("down", prefix), "use_dp_attention_reduce": True}
        self.down, self._gated = _lin.RowParallelLinear(d, h, **dn, **kw), gated

    def forward(self, hidden_states, forward_batch, sp=None) -> torch.Tensor:
        # Sequence-parallel extend: every token in, this rank's rows out.
        if sp is not None:
            hidden_states = sp.gather(hidden_states)
        if self._gated:
            up, gate = self.up_gate(hidden_states)[0].chunk(2, dim=-1)
            act = up * F.silu(gate)
        else:
            act = _up_relu2(self.up, hidden_states)
        return self.down(act)[0] if sp is None else sp.row_parallel(self.down, act)


class ErgoMoEFeedForward(nn.Module):
    def __init__(self, c: ErgoConfig, lid: int, qcfg, prefix: str) -> None:
        super().__init__()
        p = get_parallel()
        # Per-expert norm precedes route reduction, so experts cannot shard across TP.
        if p.moe_tp_size != 1:
            raise ValueError("Ergo MoE requires --ep-size equal to --tp-size")
        h, ne, self.rms_norm_eps = c.hidden_size, c.num_experts, c.rms_norm_eps
        self.attn_tp_size, self.attn_tp_rank = p.attn_tp_size, p.attn_tp_rank
        # --moe-a2a-backend none with EP: all-reduce EP over the attention TP group.
        self.allreduce_ep = p.moe_ep_size > 1 and get_moe_a2a_backend().is_none()
        if self.allreduce_ep and self.attn_tp_size != p.moe_ep_size:
            msg = "Ergo all-reduce EP (--moe-a2a-backend none) needs attention TP"
            raise ValueError(f"{msg} over the whole EP group (no attention DP).")
        # --moe-a2a-backend megamoe: DeepGEMM MegaMoE runs dispatch, the experts,
        # their norms and the combine in one kernel (layers/moe/ergo_mega_moe.py).
        self.use_mega_moe = get_moe_a2a_backend().is_megamoe()
        if self.use_mega_moe:
            check_ergo_mega_moe_parallelism()
        n_loc = ne // p.moe_ep_size
        self.first_local_expert_id = p.moe_ep_rank * n_loc
        self.end_local_expert_id = self.first_local_expert_id + n_loc
        # MegaMoE sends a route to rank (physical id // experts per rank), so replica
        # slots only widen the physical id space; the router stays over `ne` experts.
        self.replica_plan = _ergo_replica_plan(
            num_experts=ne,
            ep_size=p.moe_ep_size,
            ep_rank=p.moe_ep_rank,
            use_mega_moe=self.use_mega_moe,
        )
        n_replicas = 0 if self.replica_plan is None else self.replica_plan.num_replicas
        # SGLANG_OPT_ERGO_EP8_REPLICAS: slots refilled at runtime; votes are an int32
        # [256] histogram attached only during a voting prefill pass.
        self.replica_dynamic = envs.SGLANG_OPT_ERGO_EP8_REPLICAS.get() > 0
        self.replica_votes = None
        # flashinfer_mxfp4 keeps the dispatcher's global expert ids (its kernel
        # takes the local offset); the route finalizer indexes local experts.
        self.global_topk_ids = (
            get_moe_runner_backend().is_flashinfer_mxfp4() and p.moe_ep_size > 1
        )
        self.gate_kernel = nn.Parameter(torch.empty(ne, h, dtype=torch.bfloat16))
        self.router_bias = nn.Parameter(torch.empty(ne, dtype=torch.float32))
        tk = {"top_k": c.num_experts_per_tok, "layer_id": lid, "renormalize": True}
        tk |= {"scoring_func": "sigmoid", "correction_bias": self.router_bias}
        tk |= {"routed_scaling_factor": c.moe_routed_scaling_factor}
        tk |= {"apply_routed_scaling_factor_on_output": True}
        self.topk_router = TopK(**tk, output_format=TopKOutputFormat.STANDARD)
        is_mxfp8 = isinstance(qcfg, Fp8Config) and qcfg.use_mxfp8
        dg = get_moe_runner_backend().is_deep_gemm()
        q_on_load = is_mxfp8 and not qcfg.is_checkpoint_fp8_serialized and dg
        self.quantize_experts_on_load = q_on_load
        ex_qcfg = copy.copy(qcfg) if q_on_load else qcfg
        if q_on_load:
            ex_qcfg.is_checkpoint_fp8_serialized = True
        pf = lambda n: add_prefix(n, prefix)
        n_phys = ne + p.moe_ep_size * n_replicas
        ex = {"num_experts": n_phys, "top_k": c.num_experts_per_tok, "hidden_size": h}
        ex |= {"intermediate_size": c.moe_intermediate_size, "layer_id": lid}
        ex |= {"quant_config": ex_qcfg, "prefix": pf("experts")}
        ex |= {"activation": "relu2", "is_gated": False, "inplace": False}
        self.experts = FusedMoE(**ex, no_combine=True, no_combine_rows=True)
        self.expert_output_norm = ErgoNormScale((ne, h))
        if self.replica_plan is not None:
            rp = self.replica_plan
            # [256] int32 tables read by the balanced gate kernel; not checkpoint state.
            for name, values in (
                ("replica_prim_phys", rp.prim_phys),
                ("replica_alt_phys", rp.alt_phys),
                ("replica_pairs", rp.pair_members),
            ):
                self.register_buffer(
                    name, torch.tensor(values, dtype=torch.int32), persistent=False
                )
            # The per-expert gain of every local physical slot, set after loading.
            self.register_buffer(
                "replica_norm_scale",
                torch.zeros((rp.num_local, h), dtype=torch.float32),
                persistent=False,
            )
            # Balanced gate scratch (gate_dispatch_balanced.WORKSPACE_WORDS int32),
            # zero between launches: the kernel resets its arrival counter.
            self.register_buffer(
                "replica_gate_ws",
                torch.zeros(3841, dtype=torch.int32),
                persistent=False,
            )
        self.routed_scaling_factor = c.moe_routed_scaling_factor
        # Decode / verify steps of <= _PE_LIMIT rows on the persistent experts kernel
        # (SGLANG_OPT_ERGO_PERSISTENT_EXPERTS); its own window of expert copies.
        self.persistent_experts = None
        qm = self.experts.quant_method
        if _PE_T32_ROWS and not (_PE_T16 and _AR_NORM_TRIGGER):
            raise ValueError("PE32 requires PE16 and after-push trigger")
        if _PE_T16 and not (_PE8_MEGA and envs.SGLANG_OPT_ERGO_PE_PRUNE_FC2.get()):
            raise ValueError("PE16 requires the PE8 Mega path with FC2 pruning")
        if _PE8_MEGA and not (
            self.use_mega_moe
            and dg
            and p.enable_shared_experts_attn_tp
            and self.attn_tp_size == p.moe_ep_size == 8
            and _AR_NORM_FUSION
            and _AR_NORM_MAX_TOKENS >= _PE_PEAK_ROWS
            and _PE_RAW_TAIL
            and envs.SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_PDL.get() == 1
            and envs.SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_WINDOWS.get() == 2
            and torch.cuda.is_available()
            and torch.cuda.get_device_capability() == (10, 3)
        ):
            raise ValueError(
                "Ergo PE8 Mega needs SM103, TP8/EP8 DeepGEMM MegaMoE, TP shared experts, "
                "PDL, W2, AR_NORM_FUSION, PE_PUSH_BOUNDARY and PE_RAW_TAIL"
            )
        if (
            (self.allreduce_ep or _PE8_MEGA)
            and isinstance(qm, Mxfp4MoEMethod)
            and not isinstance(qm, Mxfp4OnlineMoEMethod)
            and ergo_persistent_experts_supported(
                hidden_size=h,
                intermediate_size=c.moe_intermediate_size,
                num_experts=ne,
                top_k=c.num_experts_per_tok,
                ep_size=p.moe_ep_size,
            )
        ):
            self.persistent_experts = ErgoPersistentExpertsWeights(
                rank=p.moe_ep_rank,
                windows=envs.SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_WINDOWS.get(),
            )
        if _PE8_MEGA and self.persistent_experts is None:
            raise ValueError(
                "Ergo PE8 Mega requires fast persistent experts and offline MXFP4"
            )
        sh_tp = p.enable_shared_experts_attn_tp and self.attn_tp_size > 1
        self.shard_shared_expert = sh_tp
        si = c.shared_intermediate_size
        s_kw = {"bias": False, "parallel_group": "attn_tp" if sh_tp else "replicated"}
        self.shared_up_proj = _lin.ColumnParallelLinear(
            h, si, prefix=pf("shared_up_proj"), **s_kw
        )
        d_kw = {"prefix": pf("shared_down_proj"), "use_dp_attention_reduce": sh_tp}
        self.shared_down_proj = _lin.RowParallelLinear(si, h, **d_kw, **s_kw)
        self.shared_expert_output_norm = ErgoNormScale((h,))
        # SGLANG_ERGO_SP_REPLICATED_SHARED: full copies of the TP-sharded shared
        # expert for sequence-parallel extends, allocated here so the KV cache is
        # sized without them and filled by `build_sp_replicated_shared` after loading.
        self.sp_replicated_shared = (
            sh_tp
            and envs.SGLANG_ERGO_SP_REPLICATED_SHARED.get()
            and _sp.seq_parallel_requested()
        )
        if self.sp_replicated_shared:
            self.register_buffer(
                "shared_up_full",
                torch.empty(si, h, dtype=torch.bfloat16),
                persistent=False,
            )
            self.register_buffer(
                "shared_down_full",
                torch.empty(h, si, dtype=torch.bfloat16),
                persistent=False,
            )

    @torch.no_grad()
    def build_sp_replicated_shared(self) -> None:
        """Fill the full shared-expert copies from every attention TP rank's shards
        (a collective over the group: every rank calls it in the same order)."""
        grp = get_parallel().attn_tp_group
        up = self.shared_up_proj.weight.data
        down = self.shared_down_proj.weight.data
        if up.dtype != torch.bfloat16 or down.dtype != torch.bfloat16:
            raise ValueError(
                "SGLANG_ERGO_SP_REPLICATED_SHARED needs BF16 shared expert"
            )
        # Column-parallel up: rank r holds output rows [r*si/W, (r+1)*si/W).
        self.shared_up_full.copy_(grp.all_gather(up.contiguous(), dim=0))
        # Row-parallel down: rank r holds input columns [r*si/W, (r+1)*si/W).
        self.shared_down_full.copy_(grp.all_gather(down.contiguous(), dim=1))

    def forward(self, x: torch.Tensor, fb, sp=None) -> torch.Tensor:
        if sp is not None:
            return self._seq_parallel_forward(x, sp)
        return self.moe_output(*self.forward_parts(x, fb), x.dtype)

    def forward_parts(self, x: torch.Tensor, fb):
        """The reduced shared-expert output before its norm and the reduced
        routed sum, [T, H] each (`forward` is `moe_output` of them)."""
        if self.use_mega_moe:
            return self._mega_moe_forward(x, fb)
        if self.allreduce_ep:
            return self._allreduce_ep_forward(x, fb)
        sh, _ = self.shared_down_proj(
            _up_relu2(self.shared_up_proj, x, _UP_RELU2_EARLY_TRIGGER)
        )
        if self.attn_tp_size == 1:
            routed = self._run_routed_experts(x)
        else:
            q, rem = divmod(n := x.shape[0], self.attn_tp_size)
            # Match tensor_split so DeepEP v2 shards differ by at most one row.
            shard = x.tensor_split(self.attn_tp_size)[self.attn_tp_rank]
            r_sl, grp = self._run_routed_experts(shard), get_parallel().attn_tp_group
            if n == 0 or rem == 0:
                routed = r_sl if n == 0 else grp.all_gather(r_sl, dim=0)
            else:
                sz, h = q + 1, r_sl.shape[-1]
                pad = r_sl if r_sl.shape[0] == sz else r_sl.new_zeros((sz, h))
                if pad is not r_sl:
                    pad[: r_sl.shape[0]] = r_sl
                g = grp.all_gather(pad, dim=0).view(self.attn_tp_size, sz, h)
                head, tail = g[:rem].reshape(-1, h), g[rem:, :q].reshape(-1, h)
                routed = head if q == 0 else torch.cat((head, tail), 0)
        return sh, routed

    def _allreduce_ep_forward(self, x: torch.Tensor, fb):
        # Every rank holds all tokens: its local experts run on all of them and
        # one all-reduce sums the ranks' partials. In decode and verify, the
        # TP-sharded shared expert's partial rides the same all-reduce, packed
        # apart from the routed rows because its RMSNorm follows the reduction.
        mode = fb.forward_mode
        pack = self.shard_shared_expert and (
            mode.is_decode_or_idle() or mode.is_target_verify()
        )
        n = x.shape[0]
        if self._use_persistent_experts(x, fb):
            return self._persistent_experts_forward(x, pack)
        side = None
        if pack and n and _ROUTER_SIDE_STREAM_EP and x.is_cuda:
            tk = self.topk_router if _ROUTER_SIDE_STREAM_EP_TOPK else None
            side = _SideRouterLogits(x, self.gate_kernel, topk=tk)
        sh = _up_relu2(self.shared_up_proj, x, _UP_RELU2_EARLY_TRIGGER)
        grp = get_parallel().attn_tp_group
        qm = self.shared_down_proj.quant_method
        if pack and n and _FUSED_MOE_FINALIZE and hasattr(qm, "apply_into"):
            # SGLANG_OPT_ERGO_FUSED_MOE_FINALIZE: the shared down projection and
            # the routed finalize write the buffer's halves themselves (no pack);
            # only quant methods that write into caller-owned storage can.
            with use_symmetric_memory(grp):
                buf = x.new_empty((2 * n, x.shape[-1]))
            self.shared_down_proj(sh, skip_all_reduce=True, output_tensor=buf[:n])
            self._run_routed_experts(x, out=buf[n:], side=side)
        else:
            sh, _ = self.shared_down_proj(sh, skip_all_reduce=pack)
            routed = self._run_routed_experts(x, side=side)
            if pack:
                with use_symmetric_memory(grp):
                    buf = sh.new_empty((2 * n, sh.shape[-1]))
                pack_shared_routed(buf, sh, routed, 0)
        if pack:
            buf = grp.all_reduce(buf) if n else buf
            sh, routed = buf[:n], buf[n:]
        elif n:
            routed = grp.all_reduce(routed)
        return sh, routed

    def forward_partials(self, x: torch.Tensor, fb):
        """This rank's unreduced shared-expert and routed-expert partials, [T, H] bf16
        each, for a caller that all-reduces them together fused with the boundary
        norms (SGLANG_OPT_ERGO_AR_NORM_FUSION); None, with nothing run, where
        `_allreduce_ep_forward` would not pack both into one all-reduce, and for
        the persistent experts kernel's rows (it all-reduces them itself) unless
        SGLANG_OPT_ERGO_PE_PUSH_BOUNDARY."""
        mode = fb.forward_mode
        persistent = self._use_persistent_experts(x, fb)
        if not (
            (self.allreduce_ep or (_PE8_MEGA and persistent))
            and self.shard_shared_expert
            and x.shape[0] > 0
            and x.dtype == torch.bfloat16
            and (mode.is_decode_or_idle() or mode.is_target_verify())
            and (_PE_PUSH_BOUNDARY or not persistent)
        ):
            return None
        if persistent:
            return self._persistent_experts_partials(x)
        side = None
        if _ROUTER_SIDE_STREAM_EP and x.is_cuda:
            tk = self.topk_router if _ROUTER_SIDE_STREAM_EP_TOPK else None
            side = _SideRouterLogits(x, self.gate_kernel, topk=tk)
        sh = _up_relu2(self.shared_up_proj, x, _UP_RELU2_EARLY_TRIGGER)
        sh, _ = self.shared_down_proj(sh, skip_all_reduce=True)
        # The pack kernel casts the routed rows to the shared rows' dtype too.
        return sh, self._run_routed_experts(x, side=side).to(sh.dtype)

    def forward_mega_moe_split(self, x: torch.Tensor, fb, comm):
        """The producer half of the split-phase shared all-reduce
        (SGLANG_OPT_ERGO_SHARED_AR_SPLIT_PHASE): the shared expert without its
        all-reduce, this rank's partial pushed by `ergo_shared_partial_push` on a side
        stream forked right after the down projection (on the TPC MegaMoE leaves
        free), then MegaMoE on the current stream (its routing front on its own side
        stream with SGLANG_OPT_ERGO_MEGA_MOE_ROUTE_SIDE_STREAM), then the push stream
        joined back, so the caller's consumer runs after this rank's push. Returns
        MegaMoE's routed rows, [T, H] bf16 (a view of its symmetric buffer, valid
        until the next MegaMoE launch); None, with nothing run, outside MegaMoE decode
        / target verify with a TP-sharded bf16 shared expert, or with NCCL symmetric
        memory on (`record_stream` does not track its pool).

        Hazards: the push reads the plane's phase after this layer's attention
        all-reduce (stream order through the fork) and before its consumer commits
        (the join), with no plane kernel in between. A peer pushes into this rank's
        slots for the next round only after the next attention all-reduce, which needs
        this rank's consumer to have restored the empty markers. The push polls
        nothing, so MegaMoE's grid barrier never waits for it."""
        mode = fb.forward_mode
        if not (
            self.use_mega_moe
            and self.shard_shared_expert
            and x.shape[0] > 0
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and (mode.is_decode_or_idle() or mode.is_target_verify())
        ):
            return None
        from sglang.srt.distributed.device_communicators.pynccl_allocator import (
            is_symmetric_memory_enabled,
        )

        if is_symmetric_memory_enabled():
            return None
        from sglang.kernels.ops.communication.fused_all_reduce import push

        side_route = None
        if envs.SGLANG_OPT_ERGO_MEGA_MOE_ROUTE_SIDE_STREAM.get():
            # The routing front runs beside the shared expert (None: it stays in
            # forward_ergo_mega_moe).
            side_route = ErgoMegaMoeSideRoute.start(self, x)
        sh = _up_relu2(
            self.shared_up_proj,
            x,
            _UP_RELU2_EARLY_TRIGGER,
            tp8_side_route=side_route is not None and self.attn_tp_size == 8,
        )
        sh, _ = self.shared_down_proj(sh, skip_all_reduce=True)
        if sh.dtype != torch.bfloat16 or sh.shape != x.shape:
            raise RuntimeError(
                "SGLANG_OPT_ERGO_SHARED_AR_SPLIT_PHASE: the shared expert's partial "
                f"must be bf16 {tuple(x.shape)}, got {sh.dtype} {tuple(sh.shape)}"
            )
        sh = sh.contiguous()
        main = torch.cuda.current_stream(x.device)
        side = _shared_split_stream(x.device)
        side.wait_stream(main)
        with torch.cuda.stream(side):
            push.ergo_shared_partial_push(
                comm,
                sh,
                num_ctas=_SHARED_AR_SPLIT_PUSH_CTAS,
                num_threads=_SHARED_AR_SPLIT_PUSH_THREADS,
                delay_ns=_SHARED_AR_SPLIT_PUSH_DELAY_US * 1000,
            )
        # Only the push reads the partial: keep its memory until it has.
        sh.record_stream(side)
        if side_route is not None:
            routed = side_route.launch(self)
        else:
            routed = forward_ergo_mega_moe(self, x)
        main.wait_stream(side)
        return routed

    def _use_persistent_experts(self, x: torch.Tensor, fb) -> bool:
        if x.shape[0] in _PE_T32_ROWS:
            return (
                self.persistent_experts is not None
                and fb.forward_mode.is_target_verify()
            )
        if self.persistent_experts is None or not 1 <= x.shape[0] <= _PE_LIMIT:
            return False
        mode = fb.forward_mode
        return mode.is_decode() or mode.is_target_verify()

    def _persistent_experts_forward(self, x: torch.Tensor, pack: bool):
        if _PE8_MEGA:
            raise RuntimeError(
                "TP8 Mega persistent experts require the raw FP32 push path"
            )
        # The kernel routes, runs the window experts, normalizes and sums the
        # routes, and all-reduces them with the shared partial (pack) itself.
        side = None
        if _ROUTER_SIDE_STREAM and x.is_cuda:
            # PE8 does not use the global token-major replica gate. Use the
            # flat two-slice router alongside the shared expert on these rows.
            side = _SideRouterLogits(
                x, self.gate_kernel, allow_token_major=not self.replica_dynamic
            )
        sh = _up_relu2(self.shared_up_proj, x, _UP_RELU2_EARLY_TRIGGER)
        sh, _ = self.shared_down_proj(sh, skip_all_reduce=pack)
        routed, sh_sum = forward_ergo_persistent_experts(
            weights=self.persistent_experts,
            hidden_states=x,
            router_logits=self.compute_router_logits(x) if side is None else side.get(),
            router_bias=self.router_bias,
            shared_partial=sh if pack else None,
            routed_scaling_factor=self.routed_scaling_factor,
            eps=self.rms_norm_eps,
        )
        return sh_sum if pack else sh, routed

    def _persistent_experts_partials(self, x: torch.Tensor):
        # SGLANG_OPT_ERGO_PE_PUSH_BOUNDARY: the kernel without its exchange; this
        # rank's shared and routed partials for the caller's push MoE boundary.
        # With SGLANG_OPT_ERGO_PE_RAW_TAIL the routed "partial" is a dict of the
        # experts' raw outputs, summed in the push boundary's prologue.
        side = None
        if _ROUTER_SIDE_STREAM and x.is_cuda:
            # PE8 does not use the global token-major replica gate. Use the
            # flat two-slice router alongside the shared expert on these rows.
            side = _SideRouterLogits(
                x, self.gate_kernel, allow_token_major=not self.replica_dynamic
            )
        sh = _up_relu2(self.shared_up_proj, x, _UP_RELU2_EARLY_TRIGGER)
        sh, _ = self.shared_down_proj(sh, skip_all_reduce=True)
        raw = _PE_RAW_TAIL and persistent_experts_raw_tail()
        if _PE8_MEGA and not raw:
            raise RuntimeError("Ergo PE8 Mega requires FP32 raw-tail push")
        fwd = (
            forward_ergo_persistent_experts_raw
            if raw
            else forward_ergo_persistent_experts_partial
        )
        routed = fwd(
            weights=self.persistent_experts,
            hidden_states=x,
            router_logits=self.compute_router_logits(x) if side is None else side.get(),
            router_bias=self.router_bias,
            routed_scaling_factor=self.routed_scaling_factor,
            eps=self.rms_norm_eps,
        )
        return sh, routed

    def _mega_moe_forward(self, x: torch.Tensor, fb):
        # MegaMoE returns every rank's routed rows already gathered, so the
        # shared expert reduces on its own.
        mode = fb.forward_mode
        side = None
        if envs.SGLANG_OPT_ERGO_MEGA_MOE_ROUTE_SIDE_STREAM.get() and (
            mode.is_decode_or_idle() or mode.is_target_verify()
        ):
            # The routing front runs beside the shared expert.
            side = ErgoMegaMoeSideRoute.start(self, x)
        sh, _ = self.shared_down_proj(
            _up_relu2(
                self.shared_up_proj,
                x,
                _UP_RELU2_EARLY_TRIGGER,
                tp8_side_route=side is not None and self.attn_tp_size == 8,
            )
        )
        routed = forward_ergo_mega_moe(self, x) if side is None else side.launch(self)
        return sh, routed

    def compute_router_logits(self, x: torch.Tensor) -> torch.Tensor:
        return _router_logits(x, self.gate_kernel)

    def router_logits_row_invariant(self, num_rows: int) -> bool:
        """Whether every row's logits have the same bits for any batch of at most
        `num_rows` rows (the JIT GEMV); cuBLAS tactics may change with M."""
        h = self.gate_kernel.shape[1]
        return _ROUTER_GEMV and router_gemv_covered(
            num_rows, h, self.gate_kernel.shape[0]
        )

    def router_token_major_covers(self, num_rows: int) -> bool:
        """Whether `num_rows` rows take the token-major router GEMV, whose cost barely
        grows with the row count (row-invariant like every JIT GEMV call)."""
        return (
            _ROUTER_GEMV_TOKEN_MAJOR
            and self.router_logits_row_invariant(num_rows)
            and self.gate_kernel.shape == (256, 8192)
            and current_arch().is_sm(10, 3)
        )

    def mega_moe_norm_weight(self) -> torch.Tensor:
        """[local physical experts, hidden] fp32 per-expert gains for MegaMoE."""
        if self.replica_plan is not None:
            return self.replica_norm_scale
        lo, hi = self.first_local_expert_id, self.end_local_expert_id
        return self.expert_output_norm.scale[lo:hi]

    def finalize_replicas(self) -> None:
        if self.replica_plan is None:
            return
        idx = torch.tensor(
            self.replica_plan.local_logical,
            dtype=torch.long,
            device=self.expert_output_norm.scale.device,
        )
        self.replica_norm_scale.copy_(self.expert_output_norm.scale.data[idx])
        if self.replica_dynamic:
            # Unused until the first refresh (no route can reach them): zero weights,
            # unit UE8M0 scales and zero gain instead of uninitialized memory.
            own = self.replica_plan.num_local - self.replica_plan.num_replicas
            for name, param in _expert_stack_params(self).items():
                if param.element_size() != 1:
                    raise ValueError(
                        "EP8 dynamic replicas need byte-packed MXFP4 experts"
                    )
                param.data[own:].view(torch.uint8).fill_(
                    127 if name.endswith("_scale") else 0
                )
            self.replica_norm_scale[own:].zero_()

    def replica_payloads(self) -> tuple[torch.Tensor, ...]:
        """Expert-major tensors refilled together per physical slot. After loading,
        the MXFP4 MegaMoE weights and UE8M0 scales share storage with these parameters
        (quantization/mxfp4.py repoints them at the transformed tensors)."""
        params = _expert_stack_params(self)
        return (*(param.data for param in params.values()), self.replica_norm_scale)

    def mega_moe_buffer(self):
        """The MegaMoE symmetric buffer; `allocate_mega_moe_buffers` creates it
        before the KV cache is sized."""
        return get_ergo_mega_moe_buffer(self)

    def _seq_parallel_forward(self, x: torch.Tensor, sp) -> torch.Tensor:
        """`forward` of this rank's rows of a sequence-parallel extend pass."""
        return self.moe_output(*self.seq_parallel_parts(x, sp), x.dtype)

    def moe_output(self, sh: torch.Tensor, routed: torch.Tensor, dtype):
        """The layer's output from `forward_parts` / `seq_parallel_parts`: the
        shared expert's norm (in place) plus the routed sum, rounded to `dtype`."""
        sh_sc = self.shared_expert_output_norm.scale
        sh_n = _rms_norm_rows_(sh, sh_sc, self.rms_norm_eps)
        return (routed.float() + sh_n.float()).to(dtype)

    def seq_parallel_parts(self, x: torch.Tensor, sp, *, defer_rs: bool = False):
        """The shared expert's output before its norm and the routed experts'
        sum on this rank's rows, both [rows, h]. With defer_rs the shared
        output is a [padded_tokens, h] TP partial for the fused consumer."""
        # A verify step reads every weight once per step: the replicated copies
        # would read eight times the TP-sharded bytes.
        if self.sp_replicated_shared and not sp.verify:
            # Full shared-expert copies on this rank's rows: no all-gather or
            # reduce-scatter (zero padding rows stay zero through relu2).
            sh = F.linear(x, self.shared_up_full)
            sh = F.linear(relu2(sh, fast_math=False), self.shared_down_full)
            if _SP_REPLICATED_SHARED_CHECK and not getattr(
                self, "_sp_rep_checked", False
            ):
                self._sp_rep_checked = True
                ref = sp.row_parallel(
                    self.shared_down_proj,
                    relu2(self.shared_up_proj(sp.gather(x))[0], fast_math=False),
                )
                diff = (sh.float() - ref.float()).abs().max().item()
                scale = ref.float().abs().max().item()
                logger.info(
                    "SGLANG_ERGO_SP_REPLICATED_SHARED check: rows=%d max|diff|=%.3e "
                    "max|ref|=%.3e rel=%.3e",
                    sh.shape[0],
                    diff,
                    scale,
                    diff / max(scale, 1e-30),
                )
            all_rows = sp.gather(x) if self.allreduce_ep else None
            return sh, self._seq_parallel_routed(x, all_rows, sp)
        side = self._seq_parallel_side_route(x, sp)
        # The TP-sharded shared expert and all-reduce EP's experts see every token.
        all_rows = (
            sp.gather(x) if self.shard_shared_expert or self.allreduce_ep else None
        )
        if self.shard_shared_expert:
            # Sharded along the intermediate dim: its partial sums are
            # reduce-scattered onto the rows.
            if sp.verify:
                # The decode path's up+relu2 epilogue tactics (the TP8 MID rows
                # included) on the gathered verify rows.
                sh = _up_relu2(
                    self.shared_up_proj,
                    all_rows,
                    _UP_RELU2_EARLY_TRIGGER,
                    tp8_side_route=self.attn_tp_size == 8,
                )
            else:
                sh = relu2(self.shared_up_proj(all_rows)[0], fast_math=False)
            project = sp.project_partial if defer_rs else sp.row_parallel
            sh = project(self.shared_down_proj, sh)
        else:
            sh, _ = self.shared_up_proj(x)
            sh, _ = self.shared_down_proj(relu2(sh, fast_math=False))
        if side is not None:
            return sh, side.launch(self)
        return sh, self._seq_parallel_routed(x, all_rows, sp)

    def _seq_parallel_side_route(self, x, sp) -> ErgoMegaMoeRowsSideRoute | None:
        """A verify pass's MegaMoE routing front, started on the side stream so it
        runs beside the shared expert as on the replicated verify path
        (SGLANG_OPT_ERGO_MEGA_MOE_ROUTE_SIDE_STREAM), or None."""
        if not (
            sp.verify
            and self.use_mega_moe
            and envs.SGLANG_OPT_ERGO_MEGA_MOE_ROUTE_SIDE_STREAM.get()
        ):
            return None
        return ErgoMegaMoeRowsSideRoute.start(
            self, x, sp.num_real_rows, live_rows=sp.live_rows
        )

    def _seq_parallel_routed(self, x, all_rows, sp) -> torch.Tensor:
        """The routed experts' sum on this rank's rows, [rows, h] (padding rows
        zero). `x`: this rank's rows; `all_rows`: every rank's (all-reduce EP)."""
        if self.use_mega_moe:
            # SGLANG_ERGO_MEGA_MOE_SEQ_PARALLEL: this rank's rows in, this rank's
            # rows out (the slice the replicated path routes), with no broadcast
            # of the result.
            return forward_ergo_mega_moe_rows(
                self, x, sp.num_real_rows, live_rows=sp.live_rows
            )
        if self.allreduce_ep:
            # Every rank runs its own experts on every token; the partial sums
            # are reduce-scattered onto the rows instead of all-reduced.
            rows = all_rows[: sp.num_tokens]
            # The routed finalize writes straight into the symmetric reduce-scatter
            # buffer where it can (SGLANG_OPT_ERGO_FUSED_MOE_FINALIZE); otherwise
            # _run_routed_experts copies its result there.
            return sp.reduce_scatter_computed(
                lambda out: self._run_routed_experts(rows, out=out), rows.dtype
            )
        # An all-to-all backend routes this rank's rows, the slice the replicated
        # path routes, and keeps the result: nothing to gather.
        return sp.pad_rows(self._run_routed_experts(x[: sp.num_real_rows]))

    def _run_routed_experts(self, x: torch.Tensor, out=None, side=None) -> torch.Tensor:
        # out: [num_tokens, hidden] storage for the result, when given. side: the
        # side-stream router (_SideRouterLogits), joined here.
        if side is not None:
            logits, topk_out = side.join()
        else:
            logits, topk_out = self.compute_router_logits(x), None
        if topk_out is None:
            topk_out = self.topk_router(x, logits)
        disp = self.experts.dispatcher
        d_out = disp.dispatch(hidden_states=x, topk_output=topk_out)
        routes = self.experts.run_moe_core(dispatch_output=d_out)
        fin = self._finalize_routes(d_out, routes, out=out)
        routed = disp.combine(combine_input=fin)
        if out is not None and routed.data_ptr() != out.data_ptr():
            return out.copy_(routed)
        return routed

    def _local_expert_ids(self, topk_ids: torch.Tensor) -> torch.Tensor:
        """The routes' expert ids on this rank as int32, -1 for another rank's."""
        if not self.global_topk_ids:
            return topk_ids.to(torch.int32)
        local = topk_ids.to(torch.int32) - self.first_local_expert_id
        num_local = self.end_local_expert_id - self.first_local_expert_id
        return torch.where((local >= 0) & (local < num_local), local, -1)

    def _finalize_routes(
        self, d_out: _td.DispatchOutput, routes: _td.CombineInput, out=None
    ):
        # Into `out` where the layout allows (the caller copies otherwise).
        lo, hi = self.first_local_expert_id, self.end_local_expert_id
        sc, hs = self.expert_output_norm.scale[lo:hi], routes.hidden_states
        eps = self.rms_norm_eps
        if isinstance(routes, _td.PermutedRoutes):
            # flashinfer_prims_ts (all-reduce EP): rows in the runner's
            # expert-grouped order, indexed per route of the token rows.
            r = routes
            rows = (r.route_rows, r.route_experts, r.route_weights)
            kw = {"top_k": r.top_k, "num_out_rows": r.num_out_rows}
            out = expert_rmsnorm_permuted_routes(hs, *rows, sc, eps, **kw)
            return StandardCombineInput(out)
        is_std = isinstance(routes, StandardCombineInput)
        if is_std and routes.route_index is not None and _FUSED_MOE_FINALIZE:
            # Global ids with this rank's offset (flashinfer_mxfp4) or local ids
            # with 0; only the token's local routes are read.
            tk, off = d_out.topk_output, lo if self.global_topk_ids else 0
            ids, w = tk.topk_ids, tk.topk_weights.float()
            out = _ep.expert_rmsnorm_weighted_sum_indexed_global(
                hs,
                routes.route_index,
                ids,
                off,
                w,
                sc,
                eps,
                out=out,
                use_pdl=_FUSED_MOE_FINALIZE_PDL,
                col_splits=_FUSED_MOE_FINALIZE_COL_SPLITS,
            )
            return StandardCombineInput(out)
        if is_std and routes.route_index is not None:
            # Expert-sorted rows + each route's row: only local routes are read.
            tk = d_out.topk_output
            ids, w = self._local_expert_ids(tk.topk_ids), tk.topk_weights.float()
            out = _ep.expert_rmsnorm_weighted_sum_indexed(
                hs, routes.route_index, ids, w, sc, eps
            )
            return StandardCombineInput(out)
        if is_std or routes.routewise_layout == _td.RoutewiseLayout.TOKEN_TOPK:
            ids = d_out.topk_output.topk_ids if is_std else d_out.topk_ids
            w = d_out.topk_output.topk_weights if is_std else routes.topk_weights
            out = _ep.expert_rmsnorm_weighted_sum(
                hs, ids.to(torch.int32), w.float(), sc, eps
            )
            cls = StandardCombineInput if is_std else DeepEPv2CombineInput
            return cls(out) if is_std else cls(out, routes.topk_weights)
        assert isinstance(routes, DeepEPv2CombineInput)
        tp = min(32, max(8, -(-d_out.expected_m // 32)))
        rw, ends = routes.topk_weights.float(), d_out.psum_num_recv_tokens_per_expert
        kw = {"alignment": d_out.expert_alignment, "token_programs": tp}
        _ep.expert_rmsnorm_masked_inplace(hs, ends, sc, eps, **kw, route_weights=rw)
        return DeepEPv2CombineInput(hs, None)


class ErgoRMSNorm(nn.Module):
    def __init__(self, size: int, eps: float) -> None:
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(size, dtype=torch.float32)), eps

    forward = lambda s, x: F.rms_norm(x.float(), s.weight.shape, s.weight, s.eps)


class ErgoNormScale(nn.Module):
    def __init__(self, shape: tuple[int, ...]) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.empty(shape, dtype=torch.float32))


class ErgoResidual(nn.Module):
    _direct_weight_update_error = (
        "ErgoResidual caches derived coefficients and requires checkpoint-format "
        "weight updates to refresh them; load_format='direct' is not supported."
    )

    def __init__(self, h: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.empty(h, dtype=torch.float32))
        for buf in ("branch_coefficient", "residual_coefficient"):
            self.register_buffer(buf, torch.empty(h, dtype=torch.float32), False)

    forward = lambda s, b, r: s.branch_coefficient * b + s.residual_coefficient * r

    def refresh_coefficients(self) -> None:
        s = self.scale.data
        sig = torch.sigmoid(s)
        # Update in place so captured CUDA graphs keep valid buffer addresses.
        self.branch_coefficient.copy_(sig)
        # Rewritten sqrt(1 - sigmoid^2) avoids cancellation at large positive scales.
        hi = sig * torch.sqrt(2.0 * torch.exp(-s) + torch.exp(-2.0 * s))
        rc = torch.where(s < 1.0, torch.sqrt(1.0 - sig * sig), hi)
        self.residual_coefficient.copy_(rc)


_SHARED_EXPERT_WEIGHT_SUFFIXES = (".shared_up_proj.weight", ".shared_down_proj.weight")


def _blend(br, res, bn: ErgoRMSNorm, blend: ErgoResidual, nn_: ErgoRMSNorm):
    if br.shape[0] == 0:
        res = blend(bn(br), res)
        return res, nn_(res).to(br.dtype)
    bc, rc = blend.branch_coefficient, blend.residual_coefficient
    return ergo_norm_residual_norm(br, res, bn.weight, bc, rc, nn_.weight, eps=bn.eps)


def _ar_norm_boundary(
    comm, partial, res, bn, blend, nn_, two_shot: bool, delayed=False
):
    """`_blend(allreduce(partial), res, bn, blend, nn_)` as one push kernel (2-shot
    with `two_shot`; SGLANG_OPT_ERGO_AR_NORM_FUSION)."""
    from sglang.kernels.ops.communication.fused_all_reduce import push

    return push.all_reduce_ergo_norm_residual_norm(
        comm,
        partial.contiguous(),
        res.contiguous(),
        branch_norm_weight=bn.weight,
        branch_coefficient=blend.branch_coefficient,
        residual_coefficient=blend.residual_coefficient,
        next_norm_weight=nn_.weight,
        eps=bn.eps,
        cluster_size=_ar_norm_cluster(partial.shape[1]),
        trigger_after_push=_AR_NORM_TWO_SHOT_TRIGGER if two_shot else _AR_NORM_TRIGGER,
        two_shot=two_shot,
        delayed=delayed,
    )


class _SideRouterLogits:
    """Router logits launched on a side stream forked from the current one; `get`
    joins the side stream into the current one and returns them. The input the side
    stream reads (the caller's tensor, or the current stream's contiguous copy of it)
    is held until `get` and recorded on the side stream, so its memory is not reused
    before the side stream's read; the logits (and top-k outputs), allocated on the
    side stream, are recorded on the current one, which reads and frees them after
    the join. Router launches of successive layers never overlap: each fork follows
    the previous layer's join."""

    def __init__(
        self,
        x: torch.Tensor,
        gate_kernel: torch.Tensor,
        topk=None,
        *,
        allow_token_major: bool = True,
    ):
        main = torch.cuda.current_stream(x.device)
        side = _ROUTER_STREAMS.get(x.device)
        if side is None:
            side = _ROUTER_STREAMS[x.device] = torch.cuda.Stream(device=x.device)
        # A non-contiguous input is copied here on the current stream; only the side
        # stream reads the copy, so keep it until the join and record it there.
        x = x.contiguous()
        side.wait_stream(main)
        topk_output = None
        with torch.cuda.stream(side):
            logits = _router_logits(x, gate_kernel, allow_token_major=allow_token_major)
            if topk is not None:
                # SGLANG_OPT_ERGO_ROUTER_SIDE_STREAM_EP_TOPK: the routes too.
                topk_output = topk(x, logits)
        x.record_stream(side)
        logits.record_stream(main)
        for t in topk_output or ():
            if isinstance(t, torch.Tensor):
                t.record_stream(main)
        self._input, self._logits, self._topk_output = x, logits, topk_output
        self._main, self._side = main, side

    def get(self) -> torch.Tensor:
        self._main.wait_stream(self._side)
        self._input = None
        return self._logits

    def join(self):
        """Join; the logits and the side stream's top-k output (None without one)."""
        return self.get(), self._topk_output


def _router_logits(
    x: torch.Tensor, gate_kernel: torch.Tensor, *, allow_token_major: bool = True
) -> torch.Tensor:
    # fp32 logits of the bf16 rows and the bf16 gate: bf16 x bf16 products are exact
    # in fp32, so both paths match the trainer's fp32 routing (and an fp32 GEMM) up to
    # the order of the fp32 sums. Decode-size batches take the JIT GEMV
    # (SGLANG_OPT_ERGO_ROUTER_GEMV), the rest a bf16 GEMM with fp32 output.
    if (
        _ROUTER_GEMV
        and x.is_cuda
        and x.dtype == gate_kernel.dtype == torch.bfloat16
        and router_gemv_covered(*x.shape, gate_kernel.shape[0])
    ):
        if (
            allow_token_major
            and _ROUTER_GEMV_TOKEN_MAJOR
            and x.shape[1] == 8192
            and gate_kernel.shape == (256, 8192)
            and current_arch().is_sm(10, 3)
        ):
            from sgl_nvidia_mega.ergo.router_gemv import token_major_router

            return token_major_router(x.contiguous(), gate_kernel)
        return router_gemv(
            x.contiguous(),
            gate_kernel,
            max_tokens=router_gemv_token_bucket(x.shape[0]),
            slices_per_cta=_ROUTER_GEMV_SLICES_PER_CTA,
            stage_weights=_ROUTER_GEMV_STAGE_W,
        )
    return linear_bf16_fp32(x, gate_kernel)


def _rms_norm_rows_(rows: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return rows if rows.shape[0] == 0 else fused_rmsnorm(rows, w, eps, inplace=True)


def _checkpoint_weight_names(model: nn.Module) -> set[str]:
    sfx = _SHARED_EXPERT_WEIGHT_SUFFIXES
    names = {
        n.removesuffix(".weight") if n.endswith(sfx) else n
        for n, _ in model.named_parameters()
        if ".experts." not in n
    }
    for name, mod in model.named_modules():
        if isinstance(mod, ErgoMoEFeedForward):
            names |= {f"{name}.{leaf}" for leaf in _expert_stack_params(mod)}
    return names


class _ErgoReplicaPlan(msgspec.Struct, frozen=True):
    """Owner slots at initialization, before replica refresh. Physical id of rank r's
    local slot s is r * num_local + s; slots [0, own) hold the rank's own experts."""

    num_replicas: int
    num_local: int
    prim_phys: tuple[int, ...]  # [num_experts] owner slot
    alt_phys: tuple[int, ...]  # [num_experts] replica slot, -1 if none
    pair_members: tuple[
        int, ...
    ]  # [64 * 4] replicated experts per (owner, replica) pair
    local_logical: tuple[int, ...]  # [num_local] logical expert of this rank's slots


def _ergo_replica_refresh(model: nn.Module):
    """SGLANG_OPT_ERGO_EP8_REPLICAS: the live refresh of every MoE layer's replica slots."""
    if (slots := envs.SGLANG_OPT_ERGO_EP8_REPLICAS.get()) <= 0:
        return None
    from sglang.srt.layers.moe.ergo_ep8 import ReplicaRefresh

    layers = [m for m in model.modules() if isinstance(m, ErgoMoEFeedForward)]
    plan = layers[0].replica_plan
    step_mode = envs.SGLANG_OPT_ERGO_EP8_REPLICAS_STEP_VOTES.get()
    if step_mode and not envs.SGLANG_OPT_ERGO_EP8_REPLICAS_XOR.get():
        raise ValueError("EP8 small-step votes require the XOR gate")
    return ReplicaRefresh(
        layers,
        step_mode=step_mode,
        num_ranks=get_parallel().moe_ep_size,
        own=plan.num_local - plan.num_replicas,
        slots=slots,
        interval=envs.SGLANG_OPT_ERGO_EP8_REPLICAS_REFRESH_TOKENS.get(),
        layers_per_pass=envs.SGLANG_OPT_ERGO_EP8_REPLICAS_LAYERS_PER_PASS.get(),
        verify=envs.SGLANG_OPT_ERGO_EP8_REPLICAS_VERIFY.get(),
        min_rows=envs.SGLANG_OPT_ERGO_EP8_REPLICAS_VOTE_ROWS.get(),
    )


def _ergo_dynamic_replica_plan(
    *, num_experts: int, ep_size: int, ep_rank: int, use_mega_moe: bool, n_rep: int
) -> _ErgoReplicaPlan:
    """SGLANG_OPT_ERGO_EP8_REPLICAS: empty slots, no replica until the first live refresh."""
    own = num_experts // ep_size
    if not (
        use_mega_moe
        and ep_size == 8
        and num_experts == 256
        and n_rep == 8
        and 0 <= ep_rank < 8
    ):
        raise ValueError(
            "SGLANG_OPT_ERGO_EP8_REPLICAS needs Ergo MegaMoE over EP8 with 256 experts, "
            f"8 slots, got EP{ep_size}, "
            f"{num_experts} experts, {n_rep} slots, megamoe={use_mega_moe}"
        )
    n_local = own + n_rep
    return _ErgoReplicaPlan(
        num_replicas=n_rep,
        num_local=n_local,
        prim_phys=tuple((e // own) * n_local + e % own for e in range(num_experts)),
        alt_phys=(-1,) * num_experts,
        pair_members=(-1,) * (64 * 4),
        local_logical=tuple(range(ep_rank * own, (ep_rank + 1) * own)) + (0,) * n_rep,
    )


def _ergo_replica_plan(
    *, num_experts: int, ep_size: int, ep_rank: int, use_mega_moe: bool
) -> _ErgoReplicaPlan | None:
    slots = envs.SGLANG_OPT_ERGO_EP8_REPLICAS.get()
    if slots == 0:
        return None
    # PE8 packs its own [owner, predecessor] images and gains from logical
    # checkpoint ids. Only MegaMoE uses the 40 physical slots, and only
    # its dispatch observes replica table updates. PE8 steps do not vote.
    if _PE8_MEGA and not (
        envs.SGLANG_OPT_ERGO_EP8_REPLICAS_XOR.get()
        and envs.SGLANG_OPT_ERGO_ROUTER_GEMV_TOKEN_MAJOR.get()
        and envs.SGLANG_OPT_ERGO_EP8_REPLICAS_VOTE_ROWS.get() > 2047
    ):
        raise ValueError(
            "PE8 with EP8 replicas requires XOR, token-major router and "
            "eager prefill voting above 2047 rows"
        )
    return _ergo_dynamic_replica_plan(
        num_experts=num_experts,
        ep_size=ep_size,
        ep_rank=ep_rank,
        use_mega_moe=use_mega_moe,
        n_rep=slots,
    )


def _expert_stack_params(mod: ErgoMoEFeedForward) -> dict[str, nn.Parameter]:
    ex, qm = mod.experts, mod.experts.quant_method
    params = {"up_proj": ex.w13_weight, "down_proj": ex.w2_weight}
    online = mod.quantize_experts_on_load or isinstance(qm, Mxfp4OnlineMoEMethod)
    if not online and ex.w13_weight.element_size() == 1:
        if isinstance(qm, Fp8MoEMethod):
            s1, s2 = ex.w13_weight_scale_inv, ex.w2_weight_scale_inv
        elif isinstance(qm, Mxfp4MoEMethod):
            s1, s2 = ex.w13_weight_scale, ex.w2_weight_scale
        else:
            raise ValueError(f"Unsupported Ergo expert quant: {type(qm).__name__}")
        params |= {"up_proj_scale": s1, "down_proj_scale": s2}
    return params


def _load_checkpoint_weight(mod: nn.Module, leaf: str, weight: torch.Tensor) -> None:
    if isinstance(mod, _lin.QKVParallelLinear):
        hs = mod.head_size
        qs, kvs = mod.total_num_heads * hs, mod.total_num_kv_heads * hs
        for sid, shard in zip(("q", "k", "v"), weight.split([qs, kvs, kvs], dim=0)):
            mod.weight_loader(mod.weight, shard, sid)
    elif isinstance(mod, _lin.MergedColumnParallelLinear):
        for sid, shard in enumerate(weight.chunk(2, dim=0)):
            mod.weight_loader(mod.weight, shard, sid)
    elif isinstance(
        mod,
        (
            _lin.ColumnParallelLinear,
            _lin.RowParallelLinear,
            _vpe.VocabParallelEmbedding,
        ),
    ):
        mod.weight_loader(mod.weight, weight)
    elif leaf in ("shared_up_proj", "shared_down_proj"):
        lin = getattr(mod, leaf)
        lin.weight_loader(lin.weight, weight.t())
    elif leaf == "gate_kernel":
        mod.gate_kernel.data.copy_(weight.t().to(torch.bfloat16))
    else:
        param = getattr(mod, leaf)
        if param.shape != weight.shape:
            raise ValueError(
                f"Ergo {leaf}: {tuple(weight.shape)} != {tuple(param.shape)}"
            )
        param.data.copy_(weight)


def _load_experts(mod, leaf_name: str, experts: torch.Tensor, first_id: int):
    ex = mod.experts
    qm, param = ex.quant_method, _expert_stack_params(mod)[leaf_name]
    is_mxfp4_online = isinstance(qm, Mxfp4OnlineMoEMethod)
    bad_f = not (experts.is_floating_point() and param.dtype == torch.uint8)
    if is_mxfp4_online and bad_f:
        msg = f"Ergo online MXFP4 {leaf_name}: {experts.dtype}->{param.dtype}"
        raise ValueError(msg)
    if not (is_mxfp4_online or mod.quantize_experts_on_load):
        if experts.dtype != param.dtype:
            msg = f"Ergo expert {leaf_name}: {experts.dtype} != {param.dtype}"
            raise ValueError(msg)
    lo0 = mod.first_local_expert_id
    lo, hi = max(first_id, lo0), min(first_id + len(experts), mod.end_local_expert_id)
    if lo >= hi:
        return range(0)
    loc_sl, loc = slice(lo - lo0, hi - lo0), experts[lo - first_id : hi - first_id]
    # Packed weights and UE8M0 scales already store the input dim last.
    if mod.quantize_experts_on_load or is_mxfp4_online or param.element_size() != 1:
        loc = loc.transpose(1, 2)
    up = leaf_name == "up_proj"
    if is_mxfp4_online:
        qm.load_online_slab(ex, "w13_weight" if up else "w2_weight", loc_sl, loc)
    elif not mod.quantize_experts_on_load:
        param.data[loc_sl].copy_(loc)
    else:
        scale = ex.w13_weight_scale_inv if up else ex.w2_weight_scale_inv
        loc = loc.to(param.device, ex.params_dtype).contiguous()
        qw, su8 = mxfp8_group_quantize(loc.view(-1, loc.shape[-1]))
        param.data[loc_sl].copy_(qw.view(loc.shape))
        scale.data[loc_sl].copy_(su8.view(scale.data[loc_sl].shape))
    return range(lo, hi)


# SGLANG_OPT_ERGO_VR_GEMM_TABLE: Ergo-1 TP8 dense BF16 GEMMs on VR (sm_107), measured
# with cold weights under CUDA-graph replay.
# Exact (m, n, k) -> FlashInfer cluster split-K (mma_m, mma_n, split_k, stages); decode
# rows are 5 x batch (DSpark block 4), and the DSpark draft's qkv shares wqkv's shape.
_VR_SPLITK_CLUSTER = {
    **{
        (m, 1024, 8192): t  # shared-expert up: 6.2 -> 2.6-3.5 us (TGV)
        for m, t in [(5, (64, 8, 8, 10)), (10, (64, 8, 4, 11))]
        + [(m, (64, 16, 4, 10)) for m in (20, 25, 30)]
    },
    # VR c1 (DSpark block 7, m = 8 x batch): the shared-expert up keeps the split_k of
    # its built-in row (the bits depend on split_k only; split 4 was (64, 16, 4, 10))
    # with faster tiles: 0.25 us a layer at m = 8 (63-layer chain with the router GEMV
    # on the side stream).
    **{(m, 1024, 8192): (64, 8, 4, 14) for m in (4, 8)},
    **{(m, 1024, 8192): (64, 8, 4, 11) for m in (12, 15, 16)},
    **{
        (m, 1280, 8192): t  # wqkv: 4.8-5.1 -> 3.0-3.8 us (cuBLAS)
        for m, t in [(4, (64, 8, 8, 10)), (5, (64, 8, 8, 10)), (8, (64, 8, 8, 10))]
        + [(m, (64, 16, 8, 12)) for m in (10, 12)]
        + [(m, (64, 16, 4, 10)) for m in (15, 16, 20, 24, 25, 28, 30, 32)]
    },
    **{
        (m, 4096, 8192): t  # dense block up: 7.8-9.6 -> 6.3-7.8 us
        for m, t in [(5, (128, 8, 4, 9)), (10, (128, 16, 4, 8))]
        + [(m, (64, 32, 2, 13)) for m in (15, 20, 25, 30)]
    },
}
# Exact (m, n, k) -> FlashInfer warp split-K (output_tile, token_tile, k_tile, stages,
# loaders).
_VR_SPLITK_WARP = {
    (5, 8192, 4096): (16, 8, 128, 8, 1),  # dense block down: 7.5 -> 6.3 us (TGV)
    (10, 8192, 4096): (16, 16, 128, 6, 1),
    # wqkv at VR c1: the built-in rows' k_tile 256 (the bits depend on k_tile only) with
    # 16 stages; 0.5 us a layer at m = 8 (64-layer QKV + q/k-norm + o_proj chain).
    (8, 1280, 8192): (16, 8, 256, 16, 2),
    (16, 1280, 8192): (16, 8, 256, 16, 2),
}


def _vr_gemm_table_on() -> bool:
    return envs.SGLANG_OPT_ERGO_VR_GEMM_TABLE.get() and current_arch().is_sm(10, 7)


def _register_vr_gemm_table() -> bool:
    if not _vr_gemm_table_on():
        return False
    register_bf16_splitk_tactics(cluster=_VR_SPLITK_CLUSTER, warp=_VR_SPLITK_WARP)
    return True


# SGLANG_OPT_ERGO_QKV_GEMM_EPILOGUE: the attention QKV projection with the q/k norm,
# RoPE and K/V store of SGLANG_ERGO_FUSE_QK_NORM_ROPE_KV in its epilogue
# (dense_bf16_gemm_warp_splitk_qkv; same Q and cache bytes). Per (n, k) of this
# rank's QKV weight, (first m, last m, warp split-K tactic). VR (sm_107), with
# SGLANG_OPT_ERGO_VR_GEMM_TABLE: the m whose plain wqkv GEMM is warp split-K with
# k_tile 256 there (the bits depend on k_tile only); the others take cuBLAS or
# cluster split-K. L0 against that table's plain GEMM + Triton kernel, 64 layers:
# at m = 8 no change when an o_proj GEMM follows with PDL, -0.9 us a layer when a
# non-PDL consumer of Q and the cache (as attention) follows; at m = 16 -0.5 / -1.0 us.
_QKV_GEMM_EPILOGUE = envs.SGLANG_OPT_ERGO_QKV_GEMM_EPILOGUE.get()
# SGLANG_OPT_ERGO_QKV_GEMM_EARLY_TRIGGER: that kernel releases its PDL dependent when
# its main loop ends instead of at exit; the dependent (attention) still waits for
# the QKV grid before reading Q / K / V (same bits).
_QKV_GEMM_EARLY_TRIGGER = envs.SGLANG_OPT_ERGO_QKV_GEMM_EARLY_TRIGGER.get()
# TP8: 8 q heads + 1 k + 1 v head of 128, hidden 8192.
_QKV_EPILOGUE_TACTICS_SM107 = {
    (1280, 8192): ((8, 8, (16, 8, 256, 16, 2)), (16, 16, (16, 8, 256, 16, 2))),
}
# SGLANG_OPT_ERGO_QKV_GEMM_EPILOGUE_TP4: also the TP4 / TEP4 per-rank wqkv (16 q +
# 2 k + 2 v heads of 128, hidden 8192: n 2560) at m <= 8 (batch-1 verify, block
# <= 7); the TP8 row's 16-wide tactic is best for n 2560 too. VR L0 (same 64-layer
# chain, m = 8): cuBLAS + Triton 8.94-9.03 us a layer, plain warp split-K + Triton
# 6.89, fused 5.56; Q and K/V bitwise equal to the plain warp split-K + Triton chain
# of the same tactic.
_QKV_GEMM_EPILOGUE_TP4 = envs.SGLANG_OPT_ERGO_QKV_GEMM_EPILOGUE_TP4.get()
_QKV_EPILOGUE_TACTICS_SM107_TP4 = {
    (2560, 8192): ((1, 8, (16, 8, 256, 16, 2)),),
}
# GB300 (sm_103), independent of SGLANG_OPT_ERGO_VR_GEMM_TABLE (a VR table): k_tile
# 256 as FlashInfer's autotuned warp split-K picks for the plain GEMM on GB300
# (16, 8, 256, 15|16, 2 at m <= 8; 16, 16, 256, 13, 2 at m = 16), so the GEMM bits
# match the unfused path. L0 (64-layer chain with the o_proj GEMM, cold weights, CUDA
# graph, m = 8): QKV + norm 3.54 -> 1.74 us a sliding layer, 3.29 -> 2.12 us a global
# layer.
_QKV_EPILOGUE_TACTICS_SM103 = {
    (1280, 8192): ((1, 8, (16, 8, 256, 16, 2)), (9, 16, (16, 16, 256, 13, 2))),
}
# SGLANG_OPT_ERGO_QKV_GEMM_EPILOGUE_TP4 on GB300: 32-wide output tiles (clusters of 4
# CTAs, 80 clusters) with 10 stages. L0 (64-layer chain, cold weights, CUDA graph,
# m = 8, 48 BF16-KV sliding + 16 FP8-KV global layers, BF16 Q): QKV + q/k-norm/RoPE/KV
# 12.4 us a layer (cuBLAS + Triton) / 10.3 (same tactic plain + Triton) -> 9.15 fused;
# Q and K/V bitwise equal to the plain warp split-K GEMM + Triton chain. 16-wide tiles
# (the TP8 tactic) take 12.4 us here.
_QKV_EPILOGUE_TACTICS_SM103_TP4 = {
    (2560, 8192): ((1, 8, (32, 8, 256, 10, 2)),),
}


def _qkv_epilogue_table() -> dict:
    if not (_QKV_GEMM_EPILOGUE and _FUSE_QK_NORM_ROPE_KV):
        return {}
    if current_arch().is_sm(10, 3):
        if _QKV_GEMM_EPILOGUE_TP4:
            return {**_QKV_EPILOGUE_TACTICS_SM103, **_QKV_EPILOGUE_TACTICS_SM103_TP4}
        return _QKV_EPILOGUE_TACTICS_SM103
    if not _vr_gemm_table_on():
        return {}
    if _QKV_GEMM_EPILOGUE_TP4:
        return {**_QKV_EPILOGUE_TACTICS_SM107, **_QKV_EPILOGUE_TACTICS_SM107_TP4}
    return _QKV_EPILOGUE_TACTICS_SM107


def _qkv_epilogue_tactic(m: int, n: int, k: int):
    for first, last, tactic in _qkv_epilogue_table().get((n, k), ()):
        if first <= m <= last:
            return tactic
    return None


def _layer_kv_cache_dtypes(sliding: bool) -> tuple:
    """The KV cache dtypes a target layer's pool can have, for kernels compiled
    ahead of graph capture (the pools do not exist yet): the global pool's
    (--kv-cache-dtype) and, for sliding-window layers, the window sub-pool's
    (SGLANG_OPT_SWA_KV_CACHE_DTYPE). Only FP8 E4M3 and BF16 have fused K/V stores;
    "auto" may resolve to either, so both are listed."""
    from sglang.srt.mem_cache.kv_cache_dtype import resolve_swa_kv_cache_dtype
    from sglang.srt.runtime_context import (
        attention_backends,
        get_memory,
        get_model,
        process_model_config,
    )

    fp8, bf16 = torch.float8_e4m3fn, torch.bfloat16
    raw = (get_model().kv_cache_dtype or "auto").strip().lower()
    if raw in ("fp8_e4m3", "mxfp8"):
        dtypes = (fp8,)
    elif raw in ("bf16", "bfloat16"):
        dtypes = (bf16,)
    else:
        dtypes = (fp8, bf16)
    if sliding:
        kw = {"is_hybrid_swa": bool(process_model_config().is_hybrid_swa)}
        kw |= {"unified_memory": bool(get_memory().enable_unified_memory)}
        kw |= {"attention_backends": attention_backends(), "bf16_default": True}
        label = raw if raw in ("fp8_e4m3", "mxfp8") else None

        def window_dtype(d):
            # As the target pool resolves it; a setting the pool refuses (it
            # raises there) keeps the global dtype here.
            try:
                swa, _ = resolve_swa_kv_cache_dtype(d, kv_cache_dtype_str=label, **kw)
            except ValueError:
                return d
            return swa or d

        dtypes = tuple(dict.fromkeys(window_dtype(d) for d in dtypes))
    return tuple(d for d in dtypes if d in (fp8, bf16))


_qkv_epilogue_missing_logged: set = set()


def _warn_qkv_epilogue_not_precompiled(sliding: bool, kv_dtype, m: int) -> None:
    key = (sliding, kv_dtype)
    if key in _qkv_epilogue_missing_logged:
        return
    _qkv_epilogue_missing_logged.add(key)
    msg = (
        "Ergo QKV GEMM epilogue (SGLANG_OPT_ERGO_QKV_GEMM_EPILOGUE) not precompiled "
        f"for {'sliding' if sliding else 'global'} layers with a {kv_dtype} KV cache "
        f"(m={m}): this graph captures the unfused QKV GEMM + fused q/k-norm/RoPE/KV "
        "kernel instead"
    )
    # SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_STRICT (trtllm_mha's no-fallback guard of the
    # BF16 SWA KV gates): a capture-time miss is an error there.
    if envs.SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_STRICT.get():
        raise RuntimeError(f"SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_STRICT: {msg}")
    logger.warning(msg)


def _precompile_qkv_epilogue(model: nn.Module) -> int:
    """Compile the QKV-epilogue kernels the decode / verify graphs use (sliding
    and global layers, every KV dtype their pool can have, int64 positions and
    cache locations, BF16 Q) before CUDA graph capture; returns how many."""
    table = _qkv_epilogue_table()
    if not table:
        return 0
    from sglang.kernels.ops.gemm.dense_bf16_gemm_warp_splitk import WarpSplitKTactic
    from sglang.kernels.ops.gemm.dense_bf16_gemm_warp_splitk_qkv import (
        HEAD_DIM,
        precompile_qkv_epilogue,
        qkv_epilogue_compile_key,
    )

    keys, device = set(), torch.cuda.current_device()
    for mod in model.modules():
        if not isinstance(mod, ErgoAttention) or mod.head_dim != HEAD_DIM:
            continue
        n, k = mod.wqkv.weight.shape
        sliding = mod.attn.sliding_window_size >= 0
        for kv_dtype in _layer_kv_cache_dtypes(sliding):
            for _, _, tactic in table.get((n, k), ()):
                keys.add(
                    qkv_epilogue_compile_key(
                        device,
                        n,
                        k,
                        WarpSplitKTactic(*tactic),
                        num_q_heads=mod.wqkv.num_heads,
                        num_kv_heads=mod.wqkv.num_kv_heads,
                        eps=mod.q_norm.eps,
                        apply_rope=mod.rotary_emb is not None,
                        norm_weight_dtype=mod.q_norm.weight.dtype,
                        loc_dtype=torch.int64,
                        pos_dtype=torch.int64,
                        store_fp8_kv=kv_dtype == torch.float8_e4m3fn,
                        early_trigger=_QKV_GEMM_EARLY_TRIGGER,
                    )
                )
    for key in keys:
        precompile_qkv_epilogue(key)
    return len(keys)


# SGLANG_OPT_ERGO_VR_QKV_WIDE_SPLITK: wqkv (8 q + 1 k + 1 v heads of 128 at TP8,
# hidden 8192; the DSpark draft's qkv has the same shape) at 33..64 rows (DSpark
# block 7: 5-8 requests), where cuBLAS runs nvjet split-K 8 plus a splitKreduce
# launch (VR, real weights, 8 requests: +4.35 us GEMM + 1.76 us reduce a layer).
# The cluster split-K reduces its K slices over DSMEM in the kernel (no reduce
# launch) and streams its weight tiles before the PDL wait. VR L0 (one GPU, cold
# weights, 64-call CUDA graph): at 40-64 rows (64, 32, 4, 8) runs 4.73-4.77 us
# chained after a GEMM against cuBLAS 5.53-5.64 (the gain needs the PDL lead the
# server's predecessor gives). From 65 rows cuBLAS wins (best cluster tactic
# (64, 32, 2, 9) 6.09-7.43 us), so _MAX_M stays 64 by default; rows 65..128
# (opt-in via _MAX_M) take (64, 32, 2, 9).
_VR_QKV_WIDE_SHAPE = (1280, 8192)
_VR_QKV_WIDE_TACTIC_LE64 = (64, 32, 4, 8)
_VR_QKV_WIDE_TACTIC_LE128 = (64, 32, 2, 9)


def _vr_qkv_wide_table() -> dict:
    max_m = min(128, max(32, envs.SGLANG_OPT_ERGO_VR_QKV_WIDE_SPLITK_MAX_M.get()))
    n, k = _VR_QKV_WIDE_SHAPE
    return {
        (m, n, k): _VR_QKV_WIDE_TACTIC_LE64 if m <= 64 else _VR_QKV_WIDE_TACTIC_LE128
        for m in range(33, max_m + 1)
    }


def _register_vr_qkv_wide_table() -> dict:
    """The wqkv rows above 32 registered on VR (sm_107), or {} when off."""
    if not (
        envs.SGLANG_OPT_ERGO_VR_QKV_WIDE_SPLITK.get() and current_arch().is_sm(10, 7)
    ):
        return {}
    table = _vr_qkv_wide_table()
    register_bf16_wide_splitk_tactics(table)
    return table


# SGLANG_OPT_ERGO_GB_WIDE_ROWS: GB300 (sm_103) per-rank dense BF16 GEMMs of the
# MegaMoE decode stacks at the verify rows of 3-8 running requests (TP8, DSpark block
# 7: 8 rows a request; TEP4 block 6: 7 rows a request, graphs of 4k requests: 28 /
# 56 rows), on the vendored cluster split-K (register_bf16_wide_splitk_tactics, which
# wins over the built-in warp rows at the same key). Without it these rows run cuBLAS
# (nvjet split-K + splitKreduce, TGV) or the built-in Llama-class warp rows. Tactics
# (mma_m, mma_n, split_k, stages) per (n, k): (first m, last m, tactic). GB300 L0
# (63 cold layers, CUDA graph, us a layer, best of each family; rel L2
# vs fp32 0.00165-0.00167 on every path):
# TP8 wqkv 1280 x 8192: m 24 / 32 cuBLAS 8.02 / 8.57, built-in warp 6.86 / 6.91 ->
#   6.00 / 6.08; m 40-64 cuBLAS 8.33-8.59 -> 6.61-6.63 (m 80-128: no row).
# TP8 o_proj / shared down 8192 x 1024: m 24 / 32 cuBLAS 4.76 / 4.86 -> 4.14 / 4.18;
#   m 40-64 4.78-5.11 -> 4.62-4.66 (m 80-128 cuBLAS wins).
# TP4 wqkv 2560 x 8192: m 28 cuBLAS 12.52 -> 8.53; m 56 12.52 -> 10.25 (m 84 / 112
#   cuBLAS wins).
# TP4 o_proj / shared down 8192 x 2048: m 28 7.55 -> 6.29; m 56 7.94 -> 7.09 (m 84 /
#   112 cuBLAS wins).
# FP32 accumulation, other summation order than cuBLAS (BF16-class). Default off.
_GB_WIDE_ROWS = envs.SGLANG_OPT_ERGO_GB_WIDE_ROWS.get()
_GB_WIDE_SPLITK_RANGES = {
    (1280, 8192): ((17, 32, (64, 32, 4, 6)), (33, 64, (64, 32, 2, 9))),
    (8192, 1024): ((17, 32, (64, 32, 1, 9)), (33, 64, (64, 64, 1, 6))),
    (2560, 8192): ((17, 32, (64, 32, 2, 9)), (33, 64, (64, 64, 2, 6))),
    (8192, 2048): ((17, 32, (64, 32, 1, 9)), (33, 64, (64, 64, 1, 6))),
}


def _gb_wide_rows_table() -> dict:
    return {
        (m, n, k): tactic
        for (n, k), rows in _GB_WIDE_SPLITK_RANGES.items()
        for first, last, tactic in rows
        for m in range(first, last + 1)
    }


def _register_gb_wide_rows() -> dict:
    """The GB300 dense split-K rows of SGLANG_OPT_ERGO_GB_WIDE_ROWS registered on
    sm_103, or {} when off."""
    if not (_GB_WIDE_ROWS and current_arch().is_sm(10, 3)):
        return {}
    table = _gb_wide_rows_table()
    register_bf16_wide_splitk_tactics(table)
    return table


def _run_vector_qkv(x, weight, tactic):
    from sglang.kernels.ops.gemm.dense_bf16_gemm_sm100_splitk_epilogue import (
        run_splitk_dense,
    )

    out = x.new_empty((x.shape[0], weight.shape[0]))
    return run_splitk_dense(x, weight.T, None, out, True, tactic, max_m=64)


def _precompile_vector_qkv(model):
    """Keep the stock wide dispatch for the draft, prefill and other linears."""
    if not (
        envs.SGLANG_OPT_ERGO_GB_QKV_VECTOR_MAILBOX.get()
        and get_parallel().attn_tp_size == 8
    ):
        return
    from sglang.kernels.ops.gemm.dense_bf16_gemm_sm100_splitk_epilogue import (
        SplitKTactic,
    )

    layers = [
        mod
        for mod in model.modules()
        if isinstance(mod, ErgoAttention)
        and type(mod.wqkv) is _lin.QKVParallelLinear
        and type(mod.wqkv.quant_method) is UnquantizedLinearMethod
        and not mod.wqkv.gather_output
        and mod.wqkv.bias is None
        and mod.wqkv.weight.shape == (1280, 8192)
        and mod.wqkv.weight.dtype == torch.bfloat16
        and mod.wqkv.weight.is_contiguous()
        and mod.wqkv.weight.data_ptr() % 32 == 0
    ]
    if not layers:
        return
    weight = layers[0].wqkv.weight
    tactics = {}
    for m in range(24, 65, 8):
        # Keep the K partition and reduction order of the registered row.
        base = model.gb_wide_rows.get((m, 1280, 8192))
        if base != ((64, 32, 4, 6) if m <= 32 else (64, 32, 2, 9)):
            continue
        tactic = SplitKTactic(*base[:3], max(8, base[3]), vector_mailbox=True)
        _run_vector_qkv(weight.new_zeros((m, 8192)), weight, tactic)
        tactics[m] = tactic
    torch.cuda.synchronize()
    for layer in layers:
        layer._vector_qkv = tactics
    logger.info(
        "Ergo GB300 target Wqkv vector mailbox on %d layers, rows %s",
        len(layers),
        sorted(tactics),
    )


# SGLANG_OPT_ERGO_UP_RELU2_EPILOGUE: relu2(shared_up_proj(x)) as one GEMM with the
# squared ReLU in its epilogue, for decode / verify rows. VR (sm_107), with
# SGLANG_OPT_ERGO_VR_GEMM_TABLE: at these m the plain shared-expert up GEMM is
# FlashInfer's cluster split-K (that table's or the built-in rows), and the epilogue
# kernel is the same cluster split-K (dense_bf16_gemm_sm100_splitk_epilogue, relu2
# mode) with the row's split_k; the bits depend on split_k only, so they equal the
# GEMM + activation path. Per (n, k) of this rank's up weight (TP8 shared expert),
# (first m, last m, (mma_m, mma_n, split_k, stages)). The kernel lets the down GEMM
# launch at its exit. L0, 63 layers of shared up(+relu2) -> down: -0.60 to -0.89 us a
# layer at m = 8, -0.5 to -2.8 us at the other m.
_UP_RELU2_EPILOGUE = envs.SGLANG_OPT_ERGO_UP_RELU2_EPILOGUE.get()
# The shared expert's up+relu2 kernel lets the down GEMM launch at its start
# (SGLANG_OPT_ERGO_UP_RELU2_EARLY_TRIGGER; same bits). Warp split-K (sm_103) tactics
# only; the cluster split-K kernel keeps its trigger at exit.
_UP_RELU2_EARLY_TRIGGER = (
    _UP_RELU2_EPILOGUE and envs.SGLANG_OPT_ERGO_UP_RELU2_EARLY_TRIGGER.get()
)
_UP_RELU2_TACTICS_SM107 = {
    (1024, 8192): (
        (4, 4, (64, 8, 4, 12)),
        (5, 5, (64, 8, 8, 10)),
        (8, 8, (64, 8, 4, 12)),
        (10, 10, (64, 16, 4, 10)),
        (12, 12, (64, 8, 4, 10)),
        (15, 15, (64, 16, 4, 10)),
        (16, 16, (64, 8, 4, 10)),
    ),
}


# GB300 (sm_103), independent of SGLANG_OPT_ERGO_VR_GEMM_TABLE: relu2(up_proj(x)) as
# one warp split-K GEMM (dense_bf16_gemm_warp_splitk, relu2 epilogue) with
# (output_tile, token_tile, k_tile, stages, loaders). The tactics are FlashInfer's
# autotuned warp split-K picks for the plain GEMM at those shapes on GB300 (cold
# weights, CUDA-graph replay), so the output bits equal the GEMM + activation path
# whenever the autotuner makes the same pick. L0 (63-layer chain, up + down per
# layer) saves 1.65 / 1.91 / 1.88 / 1.74 us a layer at m = 1 / 8 / 16 / 32 (shared
# expert) and 1.53 us at m = 8 (dense block).
# Use the existing wider tile for two DSpark verification blocks of eight
# rows. Both tactics use K tiles of 256 and accumulate in FP32.
_UP_RELU2_TP8_WIDE_START = 16 if envs.SGLANG_OPT_ERGO_UP_RELU2_TP8_M16.get() else 17
_UP_RELU2_TACTICS_SM103 = {
    # shared-expert up (8192 / TP8)
    (1024, 8192): (
        (1, _UP_RELU2_TP8_WIDE_START - 1, (16, 8, 256, 16, 2)),
        (_UP_RELU2_TP8_WIDE_START, 32, (16, 16, 256, 13, 2)),
    ),
    # dense block up (32768 / TP8)
    (4096, 8192): ((1, 8, (32, 8, 256, 11, 2)),),
}
# SGLANG_OPT_ERGO_UP_RELU2_TP4_TACTIC: the shared-expert up shard of attention TP 4
# (2048 x 8192, the TEP4 / TP4 stacks) on GB300, which otherwise runs cuBLAS + a
# separate relu2 kernel. GB300 L0 (63 cold layers, CUDA graph, 7-8 rows): cuBLAS +
# relu2 11.83 us a layer -> warp split-K + relu2 epilogue 5.98 us, rel L2 vs fp32
# 0.0017 (BF16 GEMM, FP32 accumulate; same precision class as cuBLAS).
_UP_RELU2_TP4_TACTIC = envs.SGLANG_OPT_ERGO_UP_RELU2_TP4_TACTIC.get()
_UP_RELU2_TACTICS_SM103_TP4 = {
    (2048, 8192): ((1, 16, (16, 8, 256, 11, 2)),),
}
# SGLANG_OPT_ERGO_GB_WIDE_ROWS: the shared-expert up shards above the rows of the
# tables above (TP8 1024 x 8192 from 33 rows, TP4 2048 x 8192 from 17), where the
# plain path ran cuBLAS (nvjet, + splitKreduce) + a separate relu2 kernel. Warp
# split-K relu2 epilogue at TP4 17-32, the vendored cluster split-K relu2 epilogue
# (no early trigger) above. GB300 L0 (63 cold layers, CUDA graph, us a layer; rel L2
# of relu2(x W^T) vs fp32 0.0036-0.0038 on every path, as cuBLAS + relu2): TP8 m
# 40-64 cuBLAS + relu2 10.38-10.66 -> 7.02, m 80-128 11.10-12.21 -> 9.89-9.90; TP4 m
# 28 12.89 -> 7.34, m 56 13.33 -> 8.63, m 84 / 112 13.62 / 13.76 -> 10.64 / 10.66.
# FP32 accumulation, other summation order (BF16-class).
_UP_RELU2_TACTICS_SM103_GB_WIDE = {
    (1024, 8192): ((33, 64, (64, 32, 4, 6)), (65, 128, (64, 64, 2, 6))),
    (2048, 8192): (
        (17, 32, (16, 32, 256, 8, 2)),
        (33, 64, (64, 32, 2, 9)),
        (65, 128, (64, 64, 2, 6)),
    ),
}
# The larger TP8 shapes use one K partition, FP32 accumulation and the same
# BF16 rounding before ReLU2. Reduction order can differ from cuBLAS.
_UP_RELU2_TP8_MID = envs.SGLANG_OPT_ERGO_UP_RELU2_TP8_MID.get()
_UP_RELU2_SPLITK_MAX_M = 352 if _UP_RELU2_TP8_MID else 128


@functools.cache
def _sm103_up_relu2_table(tp4: bool, wide: bool) -> dict:
    table = dict(_UP_RELU2_TACTICS_SM103)
    if tp4:
        table.update(_UP_RELU2_TACTICS_SM103_TP4)
    if wide:
        for shape, rows in _UP_RELU2_TACTICS_SM103_GB_WIDE.items():
            table[shape] = table.get(shape, ()) + rows
        if _UP_RELU2_TP8_MID:
            table[(1024, 8192)] += (
                (144, 144, (64, 32, 1, 9)),
                (160, 160, (64, 32, 1, 9)),
                (176, 176, (64, 40, 1, 8)),
                (192, 192, (64, 40, 1, 8)),
                (208, 208, (64, 48, 1, 8)),
                (224, 224, (64, 48, 1, 8)),
                (240, 240, (64, 56, 1, 7)),
                (256, 256, (64, 56, 1, 7)),
                (320, 320, (64, 40, 1, 8)),
                (352, 352, (64, 40, 1, 8)),
            )
    return table


def _up_relu2_table() -> dict:
    if not _UP_RELU2_EPILOGUE:
        return {}
    if current_arch().is_sm(10, 3):
        return _sm103_up_relu2_table(_UP_RELU2_TP4_TACTIC, _GB_WIDE_ROWS)
    return _UP_RELU2_TACTICS_SM107 if _vr_gemm_table_on() else {}


def _up_relu2_tactic(m: int, n: int, k: int, *, tp8_side_route: bool = False):
    # Avoid changing solo prefill and sequence-parallel launches. The wider
    # tiles were selected with the side-stream router and predispatch active.
    if _UP_RELU2_TP8_MID and not tp8_side_route and m > 128 and (n, k) == (1024, 8192):
        return None
    for first, last, tactic in _up_relu2_table().get((n, k), ()):
        if first <= m <= last:
            return tactic
    return None


def _up_relu2(
    up_proj: nn.Module,
    x: torch.Tensor,
    early_trigger: bool = False,
    *,
    tp8_side_route: bool = False,
) -> torch.Tensor:
    """``relu2(up_proj(x))``, with the activation in the GEMM's epilogue where
    SGLANG_OPT_ERGO_UP_RELU2_EPILOGUE covers the shape.
    ``early_trigger``: a warp split-K tactic lets its PDL dependent launch at its
    start (SGLANG_OPT_ERGO_UP_RELU2_EARLY_TRIGGER; same bits)."""
    w = up_proj.weight
    tactic = (
        _up_relu2_tactic(x.shape[0], *w.shape, tp8_side_route=tp8_side_route)
        if _UP_RELU2_EPILOGUE
        and x.dim() == 2
        and x.is_cuda
        and x.dtype == w.dtype == torch.bfloat16
        and x.is_contiguous()
        and w.is_contiguous()
        and x.data_ptr() % 32 == 0
        and w.data_ptr() % 32 == 0
        and getattr(up_proj, "bias", None) is None
        and not getattr(up_proj, "gather_output", False)
        and isinstance(up_proj.quant_method, UnquantizedLinearMethod)
        else None
    )
    if tactic is None:
        return relu2(up_proj(x)[0], fast_math=False)
    if len(tactic) == 5:
        # warp split-K (sm_103 rows)
        from sglang.kernels.ops.gemm.dense_bf16_gemm_warp_splitk import (
            WarpSplitKTactic,
            run_warp_splitk_dense_relu2,
        )

        out = x.new_empty((x.shape[0], w.shape[0]))
        return run_warp_splitk_dense_relu2(
            x, w.T, out, WarpSplitKTactic(*tactic), early_trigger=early_trigger
        )
    from sglang.kernels.ops.gemm.dense_bf16_gemm_sm100_splitk_epilogue import (
        SplitKTactic,
        run_splitk_dense_relu2,
    )

    # cluster split-K (no early trigger): sm_107 rows, sm_103
    # SGLANG_OPT_ERGO_GB_WIDE_ROWS rows and the optional TP8 large rows
    out = x.new_empty((x.shape[0], w.shape[0]))
    return run_splitk_dense_relu2(
        x, w.T, out, True, SplitKTactic(*tactic), max_m=_UP_RELU2_SPLITK_MAX_M
    )


def _up_relu2_shapes(model: nn.Module) -> tuple[set, set]:
    """The (n, k) of the up weights that go through `_up_relu2` (shared expert,
    ungated dense block), and those of them that pass the early trigger (shared
    expert, with SGLANG_OPT_ERGO_UP_RELU2_EARLY_TRIGGER)."""
    shapes, early_shapes = set(), set()
    for mod in model.modules():
        if isinstance(mod, ErgoMoEFeedForward):
            shapes.add(tuple(mod.shared_up_proj.weight.shape))
            if _UP_RELU2_EARLY_TRIGGER:
                early_shapes.add(tuple(mod.shared_up_proj.weight.shape))
        elif isinstance(mod, ErgoDenseFeedForward) and not mod._gated:
            shapes.add(tuple(mod.up.weight.shape))
    return shapes, early_shapes


def _precompile_up_relu2(model: nn.Module) -> int:
    """Compile the relu2-epilogue tactics of the up weights before CUDA graph
    capture (one compile per tactic serves every m; a cluster split-K tactic by
    running it once on zeros in the server's layouts); returns how many."""
    table = _up_relu2_table()
    if not table:
        return 0
    shapes, early_shapes = _up_relu2_shapes(model)
    count, dev = 0, torch.cuda.current_device()
    for n, k in shapes:
        for m, _, tactic in table.get((n, k), ()):
            if len(tactic) == 5:
                from sglang.kernels.ops.gemm.dense_bf16_gemm_warp_splitk import (
                    WarpSplitKTactic,
                    _compile_relu2,
                )

                _compile_relu2(dev, n, k, WarpSplitKTactic(*tactic))
                count += 1
                continue
            from sglang.kernels.ops.gemm.dense_bf16_gemm_sm100_splitk_epilogue import (
                SplitKTactic,
                run_splitk_dense_relu2,
            )

            x = torch.zeros(m, k, dtype=torch.bfloat16, device=dev)
            w = torch.zeros(n, k, dtype=torch.bfloat16, device=dev)
            out = torch.empty(m, n, dtype=torch.bfloat16, device=dev)
            run_splitk_dense_relu2(
                x, w.T, out, True, SplitKTactic(*tactic), max_m=_UP_RELU2_SPLITK_MAX_M
            )
            count += 1
    for n, k in early_shapes:
        for _, _, tactic in table.get((n, k), ()):
            if len(tactic) != 5:
                continue  # the cluster split-K kernel has no early trigger
            from sglang.kernels.ops.gemm.dense_bf16_gemm_warp_splitk import (
                WarpSplitKTactic,
                _compile_relu2,
            )

            _compile_relu2(dev, n, k, WarpSplitKTactic(*tactic), early_trigger=True)
            count += 1
    torch.cuda.synchronize(dev)
    return count


def _precompile_dense_gemm_kernels(model: ErgoForCausalLM) -> None:
    """JIT-compile the dense BF16 GEMM / epilogue kernels the decode and verify
    graphs use, before CUDA graph capture."""
    num_up_relu2 = _precompile_up_relu2(model)
    if num_up_relu2:
        logger.info(
            "Ergo up-projection relu2 epilogue on "
            "(SGLANG_OPT_ERGO_UP_RELU2_EPILOGUE): %d tactics precompiled",
            num_up_relu2,
        )
    num_qkv_epilogue = _precompile_qkv_epilogue(model)
    if num_qkv_epilogue:
        logger.info(
            "Ergo QKV GEMM with the q/k norm, RoPE and KV store in its epilogue "
            "(SGLANG_OPT_ERGO_QKV_GEMM_EPILOGUE): %d kernels precompiled",
            num_qkv_epilogue,
        )
    if model.vr_gemm_table and precompile_splitk_tactics(
        keys={**_VR_SPLITK_CLUSTER, **_VR_SPLITK_WARP}
    ):
        logger.info(
            "Ergo VR200 BF16 GEMM table on (SGLANG_OPT_ERGO_VR_GEMM_TABLE): "
            "%d split-K tactics precompiled",
            len(_VR_SPLITK_CLUSTER) + len(_VR_SPLITK_WARP),
        )
    if model.vr_qkv_wide_table:
        if precompile_splitk_tactics(keys=model.vr_qkv_wide_table):
            logger.info(
                "Ergo VR200 wqkv cluster split-K above 32 rows on "
                "(SGLANG_OPT_ERGO_VR_QKV_WIDE_SPLITK): rows 33-%d, tactics %s",
                max(m for m, _, _ in model.vr_qkv_wide_table),
                sorted(set(model.vr_qkv_wide_table.values())),
            )
        else:
            # The split-K routes exist only with the cutedsl BF16 GEMM backend;
            # without it the rows are never dispatched and wqkv stays on cuBLAS.
            logger.warning(
                "SGLANG_OPT_ERGO_VR_QKV_WIDE_SPLITK is set but the BF16 split-K "
                "GEMM path is off (--bf16-gemm-backend is not cutedsl): no effect"
            )
    if model.gb_wide_rows:
        if precompile_splitk_tactics(keys=model.gb_wide_rows):
            _precompile_vector_qkv(model)
            logger.info(
                "Ergo GB300 dense split-K rows on (SGLANG_OPT_ERGO_GB_WIDE_ROWS): %s",
                {
                    f"{n}x{k}": [(first, last, tactic) for first, last, tactic in rows]
                    for (n, k), rows in _GB_WIDE_SPLITK_RANGES.items()
                },
            )
        else:
            logger.warning(
                "SGLANG_OPT_ERGO_GB_WIDE_ROWS is set but the BF16 split-K "
                "GEMM path is off (--bf16-gemm-backend is not cutedsl): no effect"
            )


EntryClass = ErgoForCausalLM
