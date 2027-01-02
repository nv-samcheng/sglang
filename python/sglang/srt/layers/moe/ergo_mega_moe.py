# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""DeepGEMM MegaMoE for Ergo's routed experts (``--moe-a2a-backend megamoe``).

Ergo's experts are ReLU2 and not gated, and each expert's output is RMS-normalized
with that expert's own gain before the route-weighted sum
(``ErgoMoEFeedForward._finalize_routes``). DeepGEMM's SM100 FP8 x FP4 MegaMoE runs
the whole block in one persistent kernel: dispatch, the ReLU2 FC1, FC2, the
per-expert norm and gain, and the weighted combine. It needs the Ergo build of
sgl-deep-gemm (``activation="relu2"`` and a
``[num_local_experts, hidden]`` ``post_expert_norm_weight``). The routed scaling
factor is already in the top-k weights, which the kernel applies after the norm,
as Ergo does.

Attention TP holds every token on every rank, so each rank routes its
``ceil(T / tp)`` slice and ``broadcast_y`` returns every rank's rows, which
replaces the attention TP all-gather. A sequence-parallel extend
(``SGLANG_ERGO_MEGA_MOE_SEQ_PARALLEL``) holds only that slice on each rank, and
its launches return only the rank's own rows (``forward_ergo_mega_moe_rows``).
The shared expert stays outside. A slice larger than the buffer's per-rank
capacity runs as several launches, so the capacity only sizes the symmetric
buffer: there is no non-mega fallback.

With attention DP (SGLANG_OPT_ERGO_MEGA_MOE_DP) each attention-TP rank routes a
slice of its own DP group's rows. All EP ranks still launch the same row count,
taken from the widest DP group, so they select the same kernel and make the same
number of launches.
"""

from __future__ import annotations

import logging
import os
import time
from typing import TYPE_CHECKING, NamedTuple

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe import ergo_exact_split_experts as _xsx
from sglang.srt.layers.moe.mega_moe import (
    _configure_mega_moe_deep_gemm_num_sms,
    _destroy_mega_moe_localizer,
    _mega_moe_mma_type,
)
from sglang.srt.utils import is_sm100_supported

if TYPE_CHECKING:
    from deep_gemm.mega import SymmBuffer

    from sglang.srt.models.ergo import ErgoMoEFeedForward

logger = logging.getLogger(__name__)

_SYMM_BUFFERS: dict = {}
_SMALL_M_FLAGS = envs.SGLANG_OPT_ERGO_MEGA_MOE_SMALL_M.get()
_SMALL_M_MAX_ROWS = envs.SGLANG_OPT_ERGO_MEGA_MOE_SMALL_M_MAX_ROWS.get()
_DG_TUNE = envs.SGLANG_OPT_ERGO_MEGA_MOE_DG_TUNE.get()
if _DG_TUNE:
    if _SMALL_M_FLAGS != 19:
        raise ValueError(
            "SGLANG_OPT_ERGO_MEGA_MOE_DG_TUNE needs SGLANG_OPT_ERGO_MEGA_MOE_SMALL_M=19"
        )
    _SMALL_M_MAX_ROWS = max(_SMALL_M_MAX_ROWS, 96)
_FUSED_GATE_MAX_ROWS = min(128, envs.SGLANG_OPT_ERGO_MEGA_MOE_FUSED_GATE_MAX_ROWS.get())
_GEMM_ROUTER_MIN_ROWS = envs.SGLANG_OPT_ERGO_MEGA_MOE_GEMM_ROUTER_MIN_ROWS.get()
_small_m_configured = False
# DeepGEMM patch 0003 (small-M bit 16, "mailbox_dispatch"): each rank pushes its
# rows into the other ranks' mailboxes and builds its expert lists locally (no
# count barrier, no remote pull), for launches of at most 16 rows per rank. It is
# a different cross-rank protocol, so every rank must launch the same row count:
# forward_ergo_mega_moe launches ceil(T / ranks) rows on every rank, and the
# sequence-parallel rows path the same padded count.
_MAILBOX_DISPATCH_BIT = 16
_MAILBOX_MAX_ROWS = 16
# SGLANG_OPT_ERGO_EP_REPLICAS: the balanced gate covers launches of at most this many
# rows per rank (at most 64, and 256 rows over all ranks; 512 on the wide XOR gate).
_REPLICA_MAX_ROWS = envs.SGLANG_OPT_ERGO_EP_REPLICAS_MAX_ROWS.get()
_REPLICA_MIN_ROWS = envs.SGLANG_OPT_ERGO_EP_REPLICAS_MIN_ROWS.get()
_REPLICA_GEMM_ROUTER_MIN_ROWS = (
    envs.SGLANG_OPT_ERGO_EP_REPLICAS_GEMM_ROUTER_MIN_ROWS.get()
)
# SGLANG_OPT_ERGO_EP8_REPLICAS_WIDE_XOR: first rows-per-rank of the wide XOR gate.
_WIDE_XOR_MIN_ROWS = (
    envs.SGLANG_OPT_ERGO_EP8_REPLICAS_WIDE_XOR.get()
    if envs.SGLANG_OPT_ERGO_EP8_REPLICAS_XOR.get()
    else 0
)
_WIDE_XOR_TILES = envs.SGLANG_OPT_ERGO_EP8_REPLICAS_WIDE_TILES.get()
_WIDE_XOR_FITTED = envs.SGLANG_OPT_ERGO_EP8_REPLICAS_WIDE_FITTED.get()
_WIDE_XOR_TILE_CACHE: dict = {}
_WIDE_XOR_MAX_ROWS = 512
_GREEDY_MAX_ROWS = 256
_GLOBAL_BOUND: list = []
# SGLANG_OPT_ERGO_EP8_REPLICAS_EXCHANGE: first rows-per-rank of the exchange gate.
_EXCHANGE_MIN_ROWS = (
    envs.SGLANG_OPT_ERGO_EP8_REPLICAS_EXCHANGE.get()
    if envs.SGLANG_OPT_ERGO_EP8_REPLICAS_XOR.get()
    else 0
)
_EXCHANGE_MAX_ROWS = 128
_EXCHANGE: list = []  # [symmetric buffer, RouteExchange]
_BALANCED_LOGGED: set = set()
# Per device: the stream of the all-row GEMM that chooses the replicas.
_REPLICA_CHOICE_STREAMS: dict = {}
# Stands in for [rows, 256] fp32 logits where only dtype and width are read.
_LOGITS_PROBE = (
    torch.empty((1, 256), dtype=torch.float32, device="meta")
    if envs.SGLANG_OPT_ERGO_EP8_REPLICAS.get()
    else None
)
_DP_MODES = ("broadcast", "gather")
# Set by check_ergo_mega_moe_parallelism when attention DP splits the EP group.
_DP = None
# int32 [capacity + 1] = arange: entry n bounds a host-trimmed slice of n rows.
_ROW_BOUNDS = None


def _configure_ergo_kernel(deep_gemm) -> None:
    """Select the packaged kernel before creating buffers or compiling launches."""
    if _DG_TUNE:
        policy = "tp8-tuned"
        digest = "c4ea982af9ea1ba18d04c474513edecbfde9aed8f008040b7f2c39735ece69dd"
    elif _DP is not None and not _DP.gather:
        # The stock broadcast crosses attention groups and corrupts their rows.
        if _DP.attn_tp != 8 or _DP.num_ranks not in (16, 32):
            raise ValueError("Ergo wide broadcast requires EP16 or EP32 over TP8")
        policy = "wide-exact-v2"
        digest = "533a298ab508047896d07849ee9c9f38158ee1e25762edf9d106464f206f76a6"
    else:
        return
    configure = getattr(deep_gemm.mega, "configure_ergo_moe", None)
    if configure is None or configure(policy) != digest:
        raise RuntimeError(
            f"Expected the {policy} kernel from sgl-deep-gemm 0.2.9+ergo.2"
        )
    logger.info(
        "Ergo MegaMoE %s DeepGEMM header %s from %s",
        "tuned" if _DG_TUNE else policy,
        digest,
        deep_gemm.__file__,
    )


def _configure_small_m(deep_gemm) -> bool:
    """Hand SGLANG_OPT_ERGO_MEGA_MOE_SMALL_M to DeepGEMM, which reads its variables
    at every launch; True when the small-M kernels can be selected. Once per
    process."""
    global _small_m_configured
    if not _small_m_configured:
        _configure_ergo_kernel(deep_gemm)
    if not _SMALL_M_FLAGS:
        _small_m_configured = True
        return False
    features = getattr(getattr(deep_gemm, "mega", None), "SMALL_M_FEATURES", None)
    if features is None:
        if not _small_m_configured:
            logger.warning(
                "SGLANG_OPT_ERGO_MEGA_MOE_SMALL_M is set but this DeepGEMM has no "
                "small-M MegaMoE (patch 0002): ignored."
            )
            _small_m_configured = True
        return False
    known = 0
    for value in features.values():
        known |= value
    if _SMALL_M_FLAGS & ~known:
        raise ValueError(
            f"SGLANG_OPT_ERGO_MEGA_MOE_SMALL_M={_SMALL_M_FLAGS} has bits outside "
            f"DeepGEMM's small-M features {features}."
        )
    if not _small_m_configured:
        os.environ["DG_MEGA_MOE_SMALL_M"] = str(_SMALL_M_FLAGS)
        os.environ["DG_MEGA_MOE_SMALL_M_MAX_TOKENS"] = str(_SMALL_M_MAX_ROWS)
        names = [k for k, v in features.items() if _SMALL_M_FLAGS & v]
        logger.info(
            f"Ergo MegaMoE small-M features {names} for launches of at most "
            f"{_SMALL_M_MAX_ROWS} rows per rank"
        )
        _small_m_configured = True
    return True


def check_ergo_megamoe_impl() -> None:
    """SGLANG_ERGO_MEGAMOE_IMPL must name this module's DeepGEMM MegaMoE, the only
    one in this tree (the in-tree JIT MegaMoE, "jit", is not ported)."""
    impl = envs.SGLANG_ERGO_MEGAMOE_IMPL.get()
    if impl != "deepgemm":
        raise ValueError(
            f"SGLANG_ERGO_MEGAMOE_IMPL must be 'deepgemm' (the only Ergo MegaMoE "
            f"in this build); got {impl!r}."
        )


def check_ergo_mega_moe_parallelism() -> None:
    """Every EP rank must hold all tokens, and attention TP rank r owns slice r.
    Under attention DP (SGLANG_OPT_ERGO_MEGA_MOE_DP) that holds per DP group."""
    global _DP
    from sglang.srt.runtime_context import get_parallel

    check_ergo_megamoe_impl()
    parallel = get_parallel()
    if not is_sm100_supported():
        raise ValueError("Ergo --moe-a2a-backend megamoe needs an SM100-class GPU.")
    mode = envs.SGLANG_OPT_ERGO_MEGA_MOE_DP.get()
    if mode and parallel.attn_dp_size > 1:
        if mode not in _DP_MODES:
            raise ValueError(
                f"SGLANG_OPT_ERGO_MEGA_MOE_DP must be one of {_DP_MODES}; got {mode!r}."
            )
        base = parallel.attn_dp_rank * parallel.attn_tp_size
        if (
            parallel.attn_cp_size != 1
            or parallel.moe_ep_size != parallel.attn_dp_size * parallel.attn_tp_size
            or parallel.moe_ep_rank != base + parallel.attn_tp_rank
        ):
            raise ValueError(
                "SGLANG_OPT_ERGO_MEGA_MOE_DP needs EP over contiguous attention-TP "
                f"groups: DP {parallel.attn_dp_rank}/{parallel.attn_dp_size}, attn TP "
                f"{parallel.attn_tp_rank}/{parallel.attn_tp_size}, EP "
                f"{parallel.moe_ep_rank}/{parallel.moe_ep_size}."
            )
        if parallel.moe_ep_size > 32:
            raise ValueError("Ergo MegaMoE supports at most 32 EP ranks.")
        if (
            envs.SGLANG_OPT_ERGO_EP8_REPLICAS.get()
            or _DG_TUNE
            or _GEMM_ROUTER_MIN_ROWS
            or _FUSED_GATE_MAX_ROWS != 8
        ):
            raise ValueError(
                "SGLANG_OPT_ERGO_MEGA_MOE_DP excludes expert replicas, DG_TUNE and the "
                "GEMM router and fused gate row knobs."
            )
        if _DP is None:
            logger.info(
                "Ergo MegaMoE with attention DP (%s): %d groups x attn TP %d, EP %d",
                mode,
                parallel.attn_dp_size,
                parallel.attn_tp_size,
                parallel.moe_ep_size,
            )
        _DP = _DpTopology(
            parallel.moe_ep_size,
            parallel.attn_tp_size,
            parallel.attn_tp_rank,
            base,
            mode == "gather",
            parallel.attn_tp_group,
        )
        return
    if (
        parallel.attn_tp_size != parallel.moe_ep_size
        or parallel.attn_tp_rank != parallel.moe_ep_rank
    ):
        raise ValueError(
            "Ergo --moe-a2a-backend megamoe needs attention TP over the whole EP "
            "group (no attention DP), with matching ranks: attn TP "
            f"{parallel.attn_tp_rank}/{parallel.attn_tp_size}, "
            f"EP {parallel.moe_ep_rank}/{parallel.moe_ep_size}."
        )


def _ep_group():
    from sglang.srt.runtime_context import get_parallel

    return get_parallel().moe_ep_group.device_group


def get_ergo_mega_moe_buffer(module: ErgoMoEFeedForward) -> SymmBuffer:
    """The symmetric buffer shared by every Ergo MoE layer of these shapes. Created
    on first use; `allocate_mega_moe_buffers` creates it before KV cache sizing
    (through ``ErgoMoEFeedForward.mega_moe_buffer``)."""
    import deep_gemm
    from deep_gemm.mega import SymmBuffer

    experts = module.experts
    group = _ep_group()
    mma_type = _mega_moe_mma_type(experts)
    capacity = envs.SGLANG_OPT_ERGO_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()
    with _configure_mega_moe_deep_gemm_num_sms(deep_gemm):
        key = (
            id(group),
            experts.num_experts,
            capacity,
            experts.top_k,
            experts.hidden_size,
            experts.intermediate_size_per_partition,
            mma_type,
            deep_gemm.get_num_sms(),
        )
        buf = _SYMM_BUFFERS.get(key)
        if buf is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "Allocate the Ergo MegaMoE buffer before CUDA graph capture."
                )
            _configure_small_m(deep_gemm)
            buf = SymmBuffer(
                group,
                experts.num_experts,
                capacity,
                experts.top_k,
                experts.hidden_size,
                experts.intermediate_size_per_partition,
                mma_type=mma_type,
                activation="relu2",
                gather_output=True,
            )
            _SYMM_BUFFERS[key] = buf
            if _DP is not None:
                global _ROW_BOUNDS
                _ROW_BOUNDS = torch.arange(
                    buf.num_max_tokens_per_rank + 1,
                    dtype=torch.int32,
                    device=buf.gathered_y.device,
                )
            logger.info(
                f"Ergo MegaMoE {mma_type} buffer: {buf.num_max_tokens_per_rank} "
                f"tokens/rank, {buf.buffer.nbytes / (1 << 30):.2f} GiB"
            )
            # Only the SM100 kernels read the SM locality map; stop the MLOPart helper.
            _destroy_mega_moe_localizer()
            _warm_up_kernels(module, buf)
            if _EXCHANGE_MIN_ROWS > 0 and not _EXCHANGE:
                _init_exchange(module, buf)
    return buf


# SGLANG_OPT_ERGO_EXPERT_BALANCE: the online placement (ergo_expert_balance.py).
_BALANCE = None


def _launch(
    module: ErgoMoEFeedForward,
    buf: SymmBuffer,
    y: torch.Tensor,
    *,
    broadcast_y: bool = True,
) -> None:
    """``broadcast_y``: ``y`` is a leading slice of ``buf.gathered_y`` that gets
    every rank's rows; else ``y`` gets this rank's rows only (a separate JIT
    kernel)."""
    import deep_gemm

    experts = module.experts
    with _configure_mega_moe_deep_gemm_num_sms(deep_gemm):
        deep_gemm.fp8_fp4_mega_moe(
            y,
            experts.mega_l1_weights,
            experts.mega_l2_weights,
            buf,
            recipe=(1, 1, 32),
            activation="relu2",
            fast_math=True,
            post_expert_norm=True,
            post_expert_norm_weight=(
                module.mega_moe_norm_weight()
                if _BALANCE is None
                else module.expert_balance.gain
            ),
            post_expert_norm_eps=module.rms_norm_eps,
            broadcast_y=broadcast_y,
            **(
                {}
                if _BALANCE is None
                else _BALANCE.launch_args(module.expert_balance, y, broadcast_y)
            ),
        )


def _warm_up_key(deep_gemm, buf: SymmBuffer, num_tokens: int):
    """What selects the kernel of a launch of ``num_tokens`` rows per rank: its
    BLOCK_M and, with the small-M features, whether the launch is small (and
    with bit 16, whether it takes the mailbox dispatch, its own kernel for at most
    _MAILBOX_MAX_ROWS rows whatever _SMALL_M_MAX_ROWS is)."""
    block_m = deep_gemm.get_block_m_for_mega_moe(
        num_ranks=buf.group.size(),
        num_experts=buf.num_experts,
        num_max_tokens_per_rank=buf.num_max_tokens_per_rank,
        num_tokens=num_tokens,
        num_topk=buf.num_topk,
        mma_type=buf.mma_type,
    )
    if not _configure_small_m(deep_gemm):
        return block_m
    small = num_tokens <= _SMALL_M_MAX_ROWS
    mailbox = bool(_SMALL_M_FLAGS & _MAILBOX_DISPATCH_BIT)
    mailbox = mailbox and num_tokens <= min(_SMALL_M_MAX_ROWS, _MAILBOX_MAX_ROWS)
    return (block_m, small, mailbox)


@torch.no_grad()
def _warm_up_kernels(module: ErgoMoEFeedForward, buf: SymmBuffer) -> None:
    """JIT-compile (or load from DeepGEMM's cache) the kernel of every BLOCK_M the
    token capacity can select, so no request pays a compile. One launch per
    BLOCK_M with no routes; every EP rank creates the buffer at the same point.
    With sequence-parallel extends, the rank-local (``broadcast_y=False``)
    kernels too."""
    import deep_gemm

    from sglang.srt.layers.communication.ergo_seq_parallel import (
        seq_parallel_requested,
    )

    num_ranks = buf.group.size()
    num_tokens_by_key = {}
    for num_tokens in range(1, buf.num_max_tokens_per_rank + 1):
        key = _warm_up_key(deep_gemm, buf, num_tokens)
        num_tokens_by_key.setdefault(key, num_tokens)
    start = time.perf_counter()
    buf.topk_idx.fill_(-1)
    buf.topk_weights.zero_()
    local_y = (
        buf.gathered_y.new_empty((buf.num_max_tokens_per_rank, buf.hidden))
        if seq_parallel_requested()
        or (_DP is not None and (_DP.gather or _DP.attn_tp == 1))
        else None
    )
    for num_tokens in num_tokens_by_key.values():
        _launch(module, buf, buf.gathered_y[: num_ranks * num_tokens])
        if local_y is not None:
            # The sequence-parallel extend's rank-local kernels.
            _launch(module, buf, local_y[:num_tokens], broadcast_y=False)
    torch.cuda.synchronize()
    logger.info(
        f"Ergo MegaMoE kernels for {sorted(num_tokens_by_key)} ready in "
        f"{time.perf_counter() - start:.1f} s"
    )


@torch.no_grad()
def forward_ergo_mega_moe(
    module: ErgoMoEFeedForward, hidden_states: torch.Tensor, forward_batch=None
) -> torch.Tensor:
    """Routed experts' output for all `hidden_states` rows, [num_tokens, hidden] BF16.

    Every EP rank holds the same rows and calls this the same number of times. The
    result may be a view of the symmetric buffer, valid until the next MegaMoE call.
    """
    if not getattr(module.experts, "_mega_moe_weights_built", False):
        raise RuntimeError("Ergo MegaMoE weights are not built.")
    if _DP is not None:
        # An idle DP group still joins its peers' launches.
        return _forward_dp(module, hidden_states, forward_batch)
    num_tokens, hidden = hidden_states.shape
    if num_tokens == 0:
        return hidden_states.new_empty((0, hidden))
    group = _ep_group()
    num_ranks, rank = group.size(), group.rank()
    buf = get_ergo_mega_moe_buffer(module)
    rows_per_rank = -(-num_tokens // num_ranks)
    capacity = buf.num_max_tokens_per_rank
    out = None
    if rows_per_rank > capacity:
        out = hidden_states.new_empty((num_ranks * rows_per_rank, hidden))
    for chunk_start in range(0, rows_per_rank, capacity):
        chunk = min(capacity, rows_per_rank - chunk_start)
        first = rank * rows_per_rank + chunk_start
        _route_into_buffer(
            module,
            buf,
            hidden_states[first : min(first + chunk, num_tokens)],
            global_view=(
                (hidden_states[:num_tokens], first, rows_per_rank)
                if rows_per_rank <= capacity
                else None
            ),
        )
        y = buf.gathered_y[: num_ranks * chunk]
        _launch(module, buf, y)
        if out is None:
            # Rank-major slices of ceil(T / ranks) rows are the tokens in order.
            return y[:num_tokens]
        out.view(num_ranks, rows_per_rank, hidden)[
            :, chunk_start : chunk_start + chunk
        ].copy_(y.view(num_ranks, chunk, hidden))
    return out[:num_tokens]


@torch.no_grad()
def forward_ergo_mega_moe_rows(
    module: ErgoMoEFeedForward,
    hidden_states: torch.Tensor,
    num_real_rows: int,
    live_rows: torch.Tensor | None = None,
) -> torch.Tensor:
    """Routed experts' output for this rank's rows of a sequence-parallel extend,
    ``[rows, hidden]`` BF16.

    ``hidden_states`` is this rank's ``ceil(T / tp)`` rows: the first
    ``num_real_rows`` are tokens and the rest zero padding, which gets no routes
    and a zero output row. In a prefill graph pass ``live_rows`` (device int32
    ``[1]``) bounds the rows of the replay's live tokens, and the rows past it get
    no routes either. Every EP rank passes the same number of rows, so all make
    the same launches with the same token count.
    """
    if not getattr(module.experts, "_mega_moe_weights_built", False):
        raise RuntimeError("Ergo MegaMoE weights are not built.")
    rows, hidden = hidden_states.shape
    out = hidden_states.new_empty((rows, hidden))
    if rows == 0:
        return out
    buf = get_ergo_mega_moe_buffer(module)
    capacity = buf.num_max_tokens_per_rank
    for chunk_start in range(0, rows, capacity):
        chunk = min(capacity, rows - chunk_start)
        part = hidden_states[chunk_start : min(chunk_start + chunk, num_real_rows)]
        bound = None
        if live_rows is not None:
            bound = (
                live_rows
                if chunk_start == 0
                else (live_rows - chunk_start).clamp(min=0)
            )
        _route_into_buffer(module, buf, part, num_token_non_padded=bound)
        _launch(module, buf, out[chunk_start : chunk_start + chunk], broadcast_y=False)
    return out


class _DpTopology(NamedTuple):
    """This rank's place when attention DP splits the EP group."""

    num_ranks: int  # EP group size
    attn_tp: int  # ranks sharing one DP group's rows
    attn_rank: int
    base: int  # EP rank of this DP group's first rank
    gather: bool  # rank-local output + attention-TP all-gather
    group: object  # attention-TP GroupCoordinator


class _DpPlan(NamedTuple):
    """Row layout of one forward under attention DP."""

    num_tokens: int  # this DP group's rows
    launch_rows: int  # rows per rank of the launches, equal on every EP rank
    slice_rows: int  # ceil(num_tokens / attn_tp): this group's per-rank stride
    first: int  # this rank's first row in the group's rows
    live: int  # rows of this rank's slice that hold tokens (host bound)
    bound: torch.Tensor | None  # device bound on `live`, or None


def _dp_plan(num_tokens: int, forward_batch) -> _DpPlan:
    """Layout for a forward whose DP group holds ``num_tokens`` rows. Every EP rank
    derives the same ``launch_rows`` from the all-gathered per-group counts."""
    cached = getattr(forward_batch, "_ergo_mega_moe_dp_plan", None)
    if cached is not None and cached.num_tokens == num_tokens:
        return cached
    topo = _DP
    counts = getattr(forward_batch, "global_num_tokens_cpu", None)
    if counts is not None and len(counts) == topo.num_ranks // topo.attn_tp:
        widest = max(int(c) for c in counts)
        if num_tokens > widest:
            raise RuntimeError(
                f"Ergo MegaMoE DP: {num_tokens} local rows exceed the widest "
                f"announced DP group ({list(counts)})."
            )
    elif _capturing():
        # Every rank captures the same shapes.
        widest = num_tokens
    else:
        widest = _all_reduce_max_rows(num_tokens)
    launch_rows = -(-widest // topo.attn_tp)
    slice_rows = -(-num_tokens // topo.attn_tp)
    first = min(topo.attn_rank * slice_rows, num_tokens)
    live = max(0, min(slice_rows, num_tokens - first))
    bound = None
    device = getattr(forward_batch, "num_token_non_padded", None)
    host = getattr(forward_batch, "global_num_token_non_padded_cpu", None)
    # The runtime localizes the device count over floor(T / attn_tp) slices,
    # which are these slices when T divides evenly (always, after MLP sync).
    # Graphs need the device count: replay refreshes it.
    if (
        device is not None
        and getattr(forward_batch, "attn_tp_sequence_sharded", False)
        and num_tokens % topo.attn_tp == 0
    ):
        bound = device
    elif isinstance(host, int) and not _capturing():
        live = max(0, min(live, host - first))
    plan = _DpPlan(num_tokens, launch_rows, slice_rows, first, live, bound)
    if forward_batch is not None:
        forward_batch._ergo_mega_moe_dp_plan = plan
    return plan


def _capturing() -> bool:
    from sglang.srt.model_executor.runner_utils.capture_mode import (
        get_is_capture_mode,
    )

    return bool(get_is_capture_mode()) or (
        torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
    )


def _all_reduce_max_rows(num_tokens: int) -> int:
    from sglang.srt.runtime_context import get_parallel

    t = torch.tensor([num_tokens], dtype=torch.int64)
    torch.distributed.all_reduce(
        t, op=torch.distributed.ReduceOp.MAX, group=get_parallel().tp_group.cpu_group
    )
    return int(t.item())


def _dp_route(module, buf, hidden_states, plan: _DpPlan, start: int, chunk: int):
    lo = min(start, plan.live)
    hi = min(start + chunk, plan.live)
    rows = hidden_states[plan.first + lo : plan.first + hi]
    bound = plan.bound
    if bound is None:
        # `rows` is already trimmed; keep the router off the forward's own bound.
        bound = _ROW_BOUNDS[hi - lo : hi - lo + 1]
    elif plan.launch_rows > chunk:
        bound = (bound - start).clamp(min=0, max=hi - lo)
    _route_into_buffer(module, buf, rows, launch_rows=chunk, num_token_non_padded=bound)


def _dp_start(module, buf, hidden_states, plan: _DpPlan, forward_batch):
    """One launch: carry the optional split tile from this route to its own join."""
    rows = plan.launch_rows
    _dp_route(module, buf, hidden_states, plan, 0, rows)
    if _xsx.ENABLED and getattr(module, "xsx", None) is not None:
        cfg = _xsx.plan(plan, forward_batch)
        if cfg is not None:
            return _xsx.front(module, buf, rows, cfg), cfg
    return None


def _dp_finish(module, buf, hidden_states, plan: _DpPlan, split_job):
    if split_job is not None:
        return _xsx.run_group(module, buf, plan.launch_rows, split_job)
    return _dp_launch(module, buf, hidden_states, plan, plan.launch_rows, None, 0)


def _dp_launch(module, buf, hidden_states, plan: _DpPlan, chunk: int, out, start):
    """Launch one chunk and place this DP group's rows of it."""
    topo = _DP
    hidden = hidden_states.shape[1]
    whole = out is None
    if topo.gather or topo.attn_tp == 1:
        y = hidden_states.new_empty((chunk, hidden))
        _launch(module, buf, y, broadcast_y=False)
        if plan.num_tokens == 0:
            return y[:0] if whole else out
        if topo.attn_tp == 1:
            if whole:
                return y[: plan.num_tokens]
            out[0, start : start + chunk].copy_(y)
            return out
        if whole and plan.slice_rows == chunk:
            return topo.group.all_gather(y, dim=0)[: plan.num_tokens]
        if whole:
            g = topo.group.all_gather(y[: plan.slice_rows].contiguous(), dim=0)
            return g[: plan.num_tokens]
        g = topo.group.all_gather(y, dim=0)
    else:
        y = buf.gathered_y[: topo.num_ranks * chunk]
        _launch(module, buf, y)
        g = y[topo.base * chunk : (topo.base + topo.attn_tp) * chunk]
        if whole:
            if plan.slice_rows == chunk:
                return g[: plan.num_tokens]
            g = g.view(topo.attn_tp, chunk, hidden)[:, : plan.slice_rows]
            return g.reshape(-1, hidden)[: plan.num_tokens]
    out[:, start : start + chunk].copy_(g.view(topo.attn_tp, chunk, hidden))
    return out


def _forward_dp(module, hidden_states, forward_batch) -> torch.Tensor:
    num_tokens, hidden = hidden_states.shape
    plan = _dp_plan(num_tokens, forward_batch)
    if plan.launch_rows == 0:
        return hidden_states.new_empty((num_tokens, hidden))
    buf = get_ergo_mega_moe_buffer(module)
    capacity = buf.num_max_tokens_per_rank
    if plan.launch_rows <= capacity:
        split_job = _dp_start(module, buf, hidden_states, plan, forward_batch)
        return _dp_finish(module, buf, hidden_states, plan, split_job)
    out = hidden_states.new_empty((_DP.attn_tp, plan.launch_rows, hidden))
    for start in range(0, plan.launch_rows, capacity):
        chunk = min(capacity, plan.launch_rows - start)
        _dp_route(module, buf, hidden_states, plan, start, chunk)
        _dp_launch(module, buf, hidden_states, plan, chunk, out, start)
    return out[:, : plan.slice_rows].reshape(-1, hidden)[:num_tokens]


_ROUTE_SIDE_STREAMS: dict = {}


class ErgoMegaMoeSideRoute:
    """This layer's routing front on a side stream
    (SGLANG_OPT_ERGO_MEGA_MOE_ROUTE_SIDE_STREAM).

    ``start`` forks a side stream from the current one at the MoE input and runs
    ``_route_into_buffer`` (router, top-k, pre-dispatch quant into the symmetric
    buffer) there, while the caller runs the shared expert on the current stream.
    ``launch`` joins the side stream into the current one and launches MegaMoE on
    the buffer: the same kernels on the same rows as ``forward_ergo_mega_moe``, so
    the routes and the output are bit-identical; only the stream the routing front
    runs on changes.

    Hazards: the buffer's inputs (x, x_sf, topk_idx, topk_weights) are written on
    the side stream only after the fork, which follows the previous layer's MegaMoE
    in the current stream's order, and MegaMoE reads them only after the join. The
    input rows are recorded on the side stream; the router's temporaries are
    allocated, used and freed on the side stream. Successive layers' side branches
    never overlap (each fork follows the previous join).
    """

    def __init__(self, main, side, buf, num_tokens, num_ranks, rows_per_rank):
        self._main, self._side, self._buf = main, side, buf
        self._num_tokens, self._num_ranks = num_tokens, num_ranks
        self._rows_per_rank = rows_per_rank
        self._launched = False
        self._dp = None

    @classmethod
    @torch.no_grad()
    def start(
        cls,
        module: ErgoMoEFeedForward,
        hidden_states: torch.Tensor,
        forward_batch=None,
    ) -> ErgoMegaMoeSideRoute | None:
        """Fork and run the routing front on the side stream; None (nothing run)
        where ``forward_ergo_mega_moe`` would not make exactly one launch, or off
        CUDA."""
        if not hidden_states.is_cuda:
            return None
        if not getattr(module.experts, "_mega_moe_weights_built", False):
            return None
        from sglang.srt.distributed.device_communicators.pynccl_allocator import (
            is_symmetric_memory_enabled,
        )

        # TopK allocates its outputs from the NCCL symmetric pool when that is on;
        # keep the routing front on the current stream there (untested off it).
        if is_symmetric_memory_enabled():
            return None
        num_tokens = hidden_states.shape[0]
        if num_tokens == 0:
            return None
        group = _ep_group()
        num_ranks, rank = group.size(), group.rank()
        buf = get_ergo_mega_moe_buffer(module)
        plan = _dp_plan(num_tokens, forward_batch) if _DP is not None else None
        rows_per_rank = plan.launch_rows if plan else -(-num_tokens // num_ranks)
        if rows_per_rank > buf.num_max_tokens_per_rank:
            # Several launches: the chunked path stays on the current stream.
            return None
        device = hidden_states.device
        main = torch.cuda.current_stream(device)
        side = _ROUTE_SIDE_STREAMS.get(device)
        if side is None:
            side = torch.cuda.Stream(device=device)
            _ROUTE_SIDE_STREAMS[device] = side
        first = rank * rows_per_rank
        side.wait_stream(main)
        with torch.cuda.stream(side):
            if plan is not None:
                split_job = _dp_start(module, buf, hidden_states, plan, forward_batch)
            else:
                rows = hidden_states[first : min(first + rows_per_rank, num_tokens)]
                _route_into_buffer(
                    module,
                    buf,
                    rows,
                    launch_rows=rows_per_rank,
                    global_view=(hidden_states[:num_tokens], first, rows_per_rank),
                )
        # Only the side stream reads the rows: keep their memory until it has.
        hidden_states.record_stream(side)
        route = cls(main, side, buf, num_tokens, num_ranks, rows_per_rank)
        if plan is not None:
            route._dp = (hidden_states, plan, split_job)
        return route

    @torch.no_grad()
    def launch(self, module: ErgoMoEFeedForward) -> torch.Tensor:
        """Join the side stream and launch MegaMoE; the routed experts' output for
        all rows, [num_tokens, hidden] BF16, as ``forward_ergo_mega_moe`` returns
        it."""
        assert not self._launched, "ErgoMegaMoeSideRoute.launch called twice"
        self._launched = True
        self._main.wait_stream(self._side)
        if self._dp is not None:
            hidden_states, plan, split_job = self._dp
            self._dp = None
            return _dp_finish(module, self._buf, hidden_states, plan, split_job)
        y = self._buf.gathered_y[: self._num_ranks * self._rows_per_rank]
        _launch(module, self._buf, y)
        return y[: self._num_tokens]


def _try_fused_gate_dispatch(
    module, buf, rows, logits, launch_rows: int, bound=None, *, phys_ids=None
) -> bool:
    """Fuse only the unmodified Ergo side-route gate on GB300. ``phys_ids``: the
    [256] owner-slot table of an EP replica layout, written instead of logical ids.
    ``bound``: the explicit per-rank row bound of an attention-DP forward."""
    from sglang.kernels.arch import current_arch
    from sglang.srt.layers.moe.topk import (
        _sigmoid_gate_masks_padded_rows,
        can_postprocess_precomputed_topk,
    )
    from sglang.srt.runtime_context import get_exec
    from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer

    if _BALANCE is not None and not _BALANCE.fused_gate:
        # This fused gate writes logical ids only.
        return False
    router = module.topk_router
    cfg = router.topk_config
    if not (
        rows.is_cuda
        and current_arch().is_sm(10, 3)
        and buf.mma_type == "fp8xfp4"
        and buf.num_topk == 8
        and buf.hidden == 8192
        and (buf.group.size() == 8 or bound is not None)
        and rows.dtype == torch.bfloat16
        and rows.is_contiguous()
        and logits.dtype == torch.float32
        and logits.shape == (rows.shape[0], 256)
        and logits.is_contiguous()
        and cfg.top_k == 8
        and cfg.scoring_func == "sigmoid"
        and cfg.renormalize
        and cfg.apply_routed_scaling_factor_on_output
        and cfg.routed_scaling_factor == 2.8284271247461903
        and cfg.correction_bias is not None
        and cfg.correction_bias.dtype == torch.float32
        and cfg.correction_bias.shape == (256,)
        and cfg.correction_bias.is_contiguous()
        and cfg.custom_routing_function is None
        and not cfg.use_grouped_topk
        and not router.enable_waterfill
        and can_postprocess_precomputed_topk(cfg)
        and get_exec().moe.expert_distribution_recorder_mode is None
        and get_global_experts_capturer() is None
    ):
        return False
    # Keep the normal TopK path for remapping, routing overrides, and any
    # configuration where the stock postprocess masks IDs but leaves weights.
    count, placement = router.routing_inputs()
    if bound is not None:
        count = bound
    if placement is not None or (
        count is not None
        and not _sigmoid_gate_masks_padded_rows("sigmoid", logits, 8, 0, count)
    ):
        return False

    from sgl_nvidia_mega.ergo.gate_dispatch import gate_dispatch

    if _BALANCE is not None:
        gate_dispatch = _BALANCE.fused_gate
        phys_ids = module.expert_balance.table

    gate_dispatch(
        rows,
        logits,
        cfg.correction_bias,
        buf.x,
        buf.x_sf,
        buf.topk_idx,
        buf.topk_weights,
        launch_rows,
        num_token_non_padded=count,
        phys_ids=phys_ids,
    )
    return True


def _balanced_gate_eligible(module, buf, rows) -> bool:
    """The router configuration and shapes the balanced gate reproduces bit for bit."""
    from sglang.kernels.arch import current_arch
    from sglang.srt.layers.moe.topk import can_postprocess_precomputed_topk
    from sglang.srt.runtime_context import get_exec
    from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer

    router = module.topk_router
    cfg = router.topk_config
    return (
        rows.is_cuda
        and current_arch().is_sm(10, 3)
        and buf.mma_type == "fp8xfp4"
        and buf.num_topk == 8
        and buf.hidden == 8192
        and buf.group.size() in (4, 8)
        and rows.dtype == torch.bfloat16
        and rows.is_contiguous()
        and module.gate_kernel.shape == (256, 8192)
        and cfg.top_k == 8
        and cfg.scoring_func == "sigmoid"
        and cfg.renormalize
        and cfg.apply_routed_scaling_factor_on_output
        and cfg.routed_scaling_factor == 2.8284271247461903
        and cfg.correction_bias is not None
        and cfg.correction_bias.dtype == torch.float32
        and cfg.correction_bias.shape == (256,)
        and cfg.correction_bias.is_contiguous()
        and cfg.custom_routing_function is None
        and not cfg.use_grouped_topk
        and not router.enable_waterfill
        and can_postprocess_precomputed_topk(cfg)
        and get_exec().moe.expert_distribution_recorder_mode is None
        and get_global_experts_capturer() is None
    )


def _replica_choice_logits(module, all_rows, rows):
    """(fp32 logits of every row from one bf16 GEMM, this rank's stock router logits).
    The GEMM, whose bits are the same on every rank, only chooses the replicas; it
    runs on a forked stream beside this rank's router call."""
    from sglang.kernels.ops.gemm.bf16_fp32 import linear_bf16_fp32

    device = all_rows.device
    cur = torch.cuda.current_stream(device)
    fork = _REPLICA_CHOICE_STREAMS.get(device)
    if fork is None:
        fork = torch.cuda.Stream(device=device)
        _REPLICA_CHOICE_STREAMS[device] = fork
    fork.wait_stream(cur)
    with torch.cuda.stream(fork):
        logits = linear_bf16_fp32(all_rows, module.gate_kernel)
    own_logits = module.compute_router_logits(rows)
    cur.wait_stream(fork)
    all_rows.record_stream(fork)
    logits.record_stream(cur)
    return logits, own_logits


def _ep8_xor_schedule(module, buf, num_tokens, rows_per_rank, token_major):
    # Dynamic EP8 owns 32 experts per rank and sends slots to cyclic peers.
    # Eight slots allow at most two experts in each ordered pair.
    if (
        not envs.SGLANG_OPT_ERGO_EP8_REPLICAS_XOR.get()
        or not token_major
        or not module.replica_dynamic
        or buf.group.size() != 8
        or not 1 <= num_tokens <= 64
        or not 1 <= rows_per_rank <= 8
        or num_tokens > rows_per_rank * 8
    ):
        return 0
    plan = module.replica_plan
    if plan.num_replicas != 8 or plan.num_local != 32 + plan.num_replicas:
        return 0
    return 1 if num_tokens <= 8 else 2 if num_tokens <= 16 else 3


def _wide_xor_eligible(module, buf, rows, num_tokens, first, rows_per_rank) -> bool:
    """Whether this launch has the layout the wide XOR gate takes. A caller that
    keeps its rows padded passes all ``rows_per_rank`` of them."""
    plan = module.replica_plan
    return (
        _WIDE_XOR_MIN_ROWS > 0
        and module.replica_dynamic
        and buf.group.size() == 8
        and plan.num_replicas == 8
        and plan.num_local == 40
        and 1 <= num_tokens <= _WIDE_XOR_MAX_ROWS
        and rows_per_rank == (num_tokens + 7) // 8
        and first == buf.group.rank() * rows_per_rank
        and rows.shape[0]
        in (max(0, min(rows_per_rank, num_tokens - first)), rows_per_rank)
        and module.gate_kernel.dtype == torch.bfloat16
    )


def _wide_xor_tile(buf, rows_per_rank) -> int:
    """M tile height MegaMoE picks for this launch; 0 balances distinct experts."""
    if not _WIDE_XOR_TILES:
        return 0
    key = (
        buf.num_experts,
        buf.num_max_tokens_per_rank,
        rows_per_rank,
        _WIDE_XOR_FITTED,
    )
    tile = _WIDE_XOR_TILE_CACHE.get(key)
    if tile is None:
        import deep_gemm

        tile = deep_gemm.get_block_m_for_mega_moe(
            num_ranks=buf.group.size(),
            num_experts=buf.num_experts,
            num_max_tokens_per_rank=buf.num_max_tokens_per_rank,
            num_tokens=rows_per_rank,
            num_topk=buf.num_topk,
            mma_type=buf.mma_type,
        )
        # An extra 16-row tile of one expert costs far less than another expert,
        # so plain tile counts only cover tiles of 64 rows or more.
        low = 16 if _WIDE_XOR_FITTED else 64
        tile = tile if low <= tile <= 1024 and not tile & (tile - 1) else 0
        if tile and rows_per_rank * 8 > 16 * tile:
            tile = 0
        _WIDE_XOR_TILE_CACHE[key] = tile
    return tile


def _count_is_global() -> bool:
    """Whether the forward context's non-padded count covers every rank's rows.
    With --disable-attn-tp-gather the runner leaves it global, although each rank
    routes only its own slice."""
    if not _GLOBAL_BOUND:
        from sglang.srt.layers.dp_attention import require_gathered_buffer
        from sglang.srt.runtime_context import get_parallel

        _GLOBAL_BOUND.append(
            not require_gathered_buffer() and get_parallel().attn_cp_size == 1
        )
    return _GLOBAL_BOUND[0]


def _init_exchange(module, buf) -> None:
    """Collective: the inboxes through which ranks exchange their routes."""
    from sgl_nvidia_mega.ergo.gate_dispatch_ep8_xchg import INBOX_BYTES, RouteExchange

    from sglang.srt.distributed.device_communicators.symm_workspace import (
        SymmetricBuffer,
    )
    from sglang.srt.runtime_context import get_parallel

    group = get_parallel().moe_ep_group
    plan = module.replica_plan
    if (
        plan is None
        or not module.replica_dynamic
        or buf.group.size() != 8
        or plan.num_replicas != 8
        or plan.num_local != 40
    ):
        raise ValueError(
            "SGLANG_OPT_ERGO_EP8_REPLICAS_EXCHANGE needs SGLANG_OPT_ERGO_EP8_REPLICAS=8"
        )
    device = group.device
    inbox = SymmetricBuffer(group.cpu_group, device, INBOX_BYTES)
    exchange = RouteExchange(
        [slab.data_ptr() for slab in inbox.slabs],
        inbox.multicast_ptr,
        group.rank_in_group,
        device,
    )
    _EXCHANGE.extend((inbox, exchange))
    logger.info(
        "Ergo MegaMoE replica route exchange on from %d rows/rank (multicast %s)",
        _EXCHANGE_MIN_ROWS,
        bool(inbox.multicast_ptr),
    )


def ergo_replicas_exchange_on() -> bool:
    """Whether row-sharded callers route through ``route_ergo_replicas_local``
    and so never need every rank's rows to choose replicas."""
    return _EXCHANGE_MIN_ROWS > 0


def route_ergo_replicas_local(
    module,
    buf,
    rows,
    launch_rows: int,
    *,
    logits_fn=None,
    real_rows: int | None = None,
    live_rows=None,
    local_only: bool = False,
) -> bool:
    """SGLANG_OPT_ERGO_EP8_REPLICAS_EXCHANGE: route this rank's ``rows`` of a launch
    of ``launch_rows`` rows per rank, exchange their routes with the other ranks and
    choose replicas from all of them. False (nothing run) where the launch is not
    covered. Every rank decides alike and must issue the same launches in the same
    order, one at a time.

    ``logits_fn`` computes the router logits of ``rows``. Only the first
    ``real_rows`` rows are tokens. ``live_rows``: device int32 bound on this rank's
    live rows, used where the forward context's count is not global.
    ``local_only`` callers have no all-row gate below the exchange threshold."""
    from sglang.srt.layers.moe.topk import _sigmoid_gate_masks_padded_rows

    exchange_min = 1 if local_only else _EXCHANGE_MIN_ROWS
    if not (
        _EXCHANGE
        and 0 < exchange_min <= launch_rows
        and max(1, _REPLICA_MIN_ROWS) <= launch_rows <= _REPLICA_MAX_ROWS
        and launch_rows <= min(_EXCHANGE_MAX_ROWS, buf.num_max_tokens_per_rank)
        and module.replica_plan is not None
    ):
        return False
    count, placement = module.topk_router.routing_inputs()
    if placement is not None or not _balanced_gate_eligible(module, buf, rows):
        return False
    if count is not None and not _sigmoid_gate_masks_padded_rows(
        "sigmoid", _LOGITS_PROBE, 8, 0, count
    ):
        return False
    global_bound = count is not None and _count_is_global()
    if live_rows is not None and not global_bound:
        count = live_rows
    tile = _wide_xor_tile(buf, launch_rows)
    fitted = bool(tile) and _WIDE_XOR_FITTED
    front = f"route exchange, tile {tile}" + (" fitted" if fitted else "")
    if global_bound:
        front += ", global padding bound"
    if (launch_rows, front) not in _BALANCED_LOGGED:
        _BALANCED_LOGGED.add((launch_rows, front))
        logger.info(
            "Ergo MegaMoE balanced replica gate: %d rows/rank, %d local experts, %s",
            launch_rows,
            module.replica_plan.num_local,
            front,
        )
    if rows.shape[0]:
        logits = (logits_fn or module.compute_router_logits)(rows)
    else:
        logits = torch.empty((0, 256), dtype=torch.float32, device=rows.device)
    if real_rows is not None and real_rows < rows.shape[0]:
        rows, logits = rows[:real_rows], logits[:real_rows]
    _EXCHANGE[1](
        rows,
        logits,
        module.topk_router.topk_config.correction_bias,
        module.replica_prim_phys,
        module.replica_alt_phys,
        module.replica_pairs,
        buf.x,
        buf.x_sf,
        buf.topk_idx,
        buf.topk_weights,
        launch_rows,
        tile=tile,
        fitted=fitted,
        num_token_non_padded=count,
        global_bound=global_bound,
        votes=getattr(module, "replica_step_votes", None),
    )
    return True


def _try_balanced_gate_dispatch(module, buf, rows, global_view) -> bool:
    """SGLANG_OPT_ERGO_EP_REPLICAS: route every rank's rows with the stock gate
    arithmetic, choose one replica per active expert for this step, and write
    this rank's rows with physical ids (gate_dispatch_balanced.cuh)."""
    from sglang.srt.layers.moe.topk import _sigmoid_gate_masks_padded_rows

    if global_view is None:
        return False
    all_rows, first, rows_per_rank = global_view
    num_tokens = all_rows.shape[0]
    if not (
        max(1, _REPLICA_MIN_ROWS) <= rows_per_rank <= _REPLICA_MAX_ROWS
        and rows.shape[0] <= rows_per_rank
        and num_tokens <= buf.group.size() * rows_per_rank
        and all_rows.is_contiguous()
    ):
        return False
    wide = _wide_xor_eligible(module, buf, rows, num_tokens, first, rows_per_rank)
    if num_tokens > _GREEDY_MAX_ROWS and not (
        wide and rows_per_rank >= _WIDE_XOR_MIN_ROWS
    ):
        # Only the wide gate takes more rows.
        return False
    count, placement = module.topk_router.routing_inputs()
    if placement is not None or not _balanced_gate_eligible(module, buf, all_rows):
        return False
    if count is not None and not _sigmoid_gate_masks_padded_rows(
        "sigmoid", _LOGITS_PROBE, 8, 0, count
    ):
        return False
    token_major = module.router_token_major_covers(num_tokens)
    if wide and rows_per_rank >= _WIDE_XOR_MIN_ROWS:
        rows = rows[: max(0, min(rows_per_rank, num_tokens - first))]
    gemm = 0 < _REPLICA_GEMM_ROUTER_MIN_ROWS <= rows_per_rank
    # Launches on the wide gate take the GEMM from its threshold, even below 65 rows.
    prefer_gemm = gemm and wide and rows_per_rank >= _WIDE_XOR_MIN_ROWS
    if prefer_gemm:
        token_major = False
    if token_major:
        # This rank's rows of the all-row logits have the bits of a rows-only call.
        logits = module.compute_router_logits(all_rows)
        own_logits = None
        front = "token-major router"
    elif wide and not prefer_gemm and module.router_logits_row_invariant(num_tokens):
        from sgl_nvidia_mega.ergo.router_gemv import token_major_router

        # The token-major build keeps the flat GEMV's summation order.
        logits = token_major_router(all_rows, module.gate_kernel)
        own_logits = None
        token_major = True
        front = "token-major router"
    elif gemm:
        from sglang.kernels.ops.gemm.bf16_fp32 import linear_bf16_fp32

        logits = linear_bf16_fp32(all_rows, module.gate_kernel)
        own_logits = None
        front = "all-row GEMM router"
    else:
        logits, own_logits = _replica_choice_logits(module, all_rows, rows)
        front = "router + forked choice GEMM"
    from sgl_nvidia_mega.ergo.gate_dispatch_balanced import (
        WORKSPACE_WORDS,
        gate_dispatch_balanced,
    )

    if module.replica_gate_ws.numel() != WORKSPACE_WORDS:
        raise RuntimeError("Ergo balanced gate workspace size mismatch")
    wide = wide and rows_per_rank >= _WIDE_XOR_MIN_ROWS
    tile = _wide_xor_tile(buf, rows_per_rank) if wide else 0
    schedule = (
        0
        if wide
        else _ep8_xor_schedule(module, buf, num_tokens, rows_per_rank, token_major)
    )
    # Padded graph rows get no routes, no say in the replica choice and no votes.
    global_bound = wide and count is not None and _count_is_global()
    fitted = bool(tile) and _WIDE_XOR_FITTED
    if wide:
        front += f", wide XOR tile {tile}" + (" fitted" if fitted else "")
        if global_bound:
            front += ", global padding bound"
    elif schedule:
        front += f", XOR schedule {schedule}"
    if (rows_per_rank, front) not in _BALANCED_LOGGED:
        _BALANCED_LOGGED.add((rows_per_rank, front))
        logger.info(
            "Ergo MegaMoE balanced replica gate: %d rows/rank, %d local experts, %s",
            rows_per_rank,
            module.replica_plan.num_local,
            front,
        )

    args = (
        rows,
        logits,
        module.topk_router.topk_config.correction_bias,
        module.replica_prim_phys,
        module.replica_alt_phys,
        module.replica_pairs,
        module.replica_gate_ws,
        buf.x,
        buf.x_sf,
        buf.topk_idx,
        buf.topk_weights,
        rows_per_rank,
        first,
        module.replica_plan.num_local,
    )
    if wide:
        from sgl_nvidia_mega.ergo.gate_dispatch_ep8_wide import gate_dispatch_wide

        gate_dispatch_wide(
            *args,
            tile=tile,
            num_token_non_padded=count,
            votes=getattr(module, "replica_step_votes", None),
            own_scores=own_logits,
            global_bound=global_bound,
            fitted=fitted,
        )
    elif schedule:
        from sgl_nvidia_mega.ergo.gate_dispatch_ep8 import (
            gate_dispatch_balanced as xor_gate,
        )

        xor_gate(
            *args,
            schedule=schedule,
            num_token_non_padded=count,
            votes=getattr(module, "replica_step_votes", None),
        )
    else:
        gate_dispatch_balanced(
            *args,
            num_token_non_padded=count,
            own_scores=own_logits,
            num_ranks=buf.group.size(),
        )
    return True


def _route_into_buffer(
    module: ErgoMoEFeedForward,
    buf: SymmBuffer,
    rows: torch.Tensor,
    *,
    launch_rows: int | None = None,
    global_view: tuple[torch.Tensor, int, int] | None = None,
    num_token_non_padded: torch.Tensor | None = None,
    router_logits: torch.Tensor | None = None,
) -> None:
    """Route local rows, masking padding up to the launch row count.

    With no explicit launch size the stock path clears through capacity.
    ``global_view``: (every rank's rows, this rank's first row, rows per rank) of a
    single launch, for the per-step replica choice.
    ``num_token_non_padded``: a device bound on the routed ``rows``, overriding
    the forward context's (the pass's global count).
    ``router_logits`` reuses a prior gate attempt without bypassing the explicit
    large-row GEMM policy.
    """
    from sglang.kernels.ops.moe.dsv4 import mega_moe_pre_dispatch

    replicas = module.replica_plan is not None
    if (
        replicas
        and _EXCHANGE_MIN_ROWS > 0
        and global_view is not None
        and num_token_non_padded is None
    ):
        # Each rank routes its own slice with the stock router call and exchanges
        # the chosen ids. Every rank decides alike from the shared row counts.
        all_rows, first, rows_per_rank = global_view
        if (
            all_rows.is_contiguous()
            and all_rows.shape[0] <= 8 * rows_per_rank
            and first == buf.group.rank() * rows_per_rank
            and _balanced_gate_eligible(module, buf, all_rows)
            and route_ergo_replicas_local(module, buf, rows, rows_per_rank)
        ):
            return
    if replicas and _try_balanced_gate_dispatch(module, buf, rows, global_view):
        return
    # The router of ErgoMoEFeedForward._run_routed_experts (bf16 x bf16 -> fp32
    # GEMM, or the JIT GEMV at decode sizes with SGLANG_OPT_ERGO_ROUTER_GEMV).
    if (
        0 < _GEMM_ROUTER_MIN_ROWS <= rows.shape[0]
        and module.gate_kernel.dtype == torch.bfloat16
    ):
        from sglang.kernels.ops.gemm.bf16_fp32 import linear_bf16_fp32

        logits = linear_bf16_fp32(rows, module.gate_kernel)
    elif router_logits is not None:
        logits = router_logits
    else:
        logits = module.compute_router_logits(rows)
    if (
        launch_rows is not None
        and (num_token_non_padded is None or _DP is not None)
        and 1 <= launch_rows <= _FUSED_GATE_MAX_ROWS
        and envs.SGLANG_OPT_ERGO_MEGA_MOE_FUSED_GATE.get()
        and _try_fused_gate_dispatch(
            module,
            buf,
            rows,
            logits,
            launch_rows,
            num_token_non_padded,
            phys_ids=module.replica_prim_phys if replicas else None,
        )
    ):
        return
    topk_output = module.topk_router(
        rows, logits, num_token_non_padded=num_token_non_padded
    )
    topk_ids = topk_output.topk_ids.to(torch.int32)
    if module.replica_votes is not None:
        from sglang.srt.layers.moe.ergo_ep8 import record_votes

        record_votes(module.replica_votes, topk_ids)
    mega_moe_pre_dispatch(
        rows,
        topk_ids,
        topk_output.topk_weights.to(torch.float32),
        buf.x,
        buf.x_sf,
        buf.topk_idx,
        buf.topk_weights,
        quant_group_size=32,
        # Launches without the per-step choice send every route to its owner's slot.
        phys_ids=(
            module.replica_prim_phys
            if replicas
            else None
            if _BALANCE is None
            else module.expert_balance.table
        ),
    )
