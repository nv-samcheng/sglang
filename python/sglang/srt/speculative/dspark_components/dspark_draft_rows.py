"""Deliver folded DSpark BF16 draft logits with the target's TP8 row exchange."""

import logging

import msgspec
import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)


class DraftRows:
    """Keep the corrected Markov shards alive until target sampling is resolved.

    The graph batch only controls where the draft writes. The *real* batch
    selects destination ranks. A fallback always fills the ordinary step-logits
    buffer using the same complete gather as an eager proposal.
    """

    def __init__(self, gather, group, maximum, minimum):
        from .dspark_verify import _VerifyRowTables

        self.gather = gather
        self.rank = group.rank_in_group
        self.minimum = minimum
        out = gather.pull_out.view(-1, 262144)
        self.table = _VerifyRowTables(out, 8, 7)
        # Graph-pool temporaries may be reused during target verification.
        self.shards = torch.empty(
            (maximum, 7, 32768), dtype=torch.bfloat16, device=out.device
        )
        self.captured = set()
        self.sent = self.fallbacks = 0

    def capture(self, base, step_logits):
        padded = base.shape[0]
        if not self.minimum <= padded <= 128 or not torch.cuda.is_current_stream_capturing():
            return None
        src = self.shards[:padded]
        if (
            src.shape != base.shape
            or base.device != src.device
            or step_logits.device != src.device
            or step_logits.dtype != torch.bfloat16
            or step_logits.shape != (len(self.shards), 7, 262144)
            or not step_logits.is_contiguous()
            or step_logits.data_ptr() == self.table.out.data_ptr()
        ):
            raise RuntimeError("Invalid folded DSpark row buffers")
        self.captured.add(padded)
        return src

    def for_replay(self, bs, runner):
        if runner.raw_bs != bs or runner.bs < bs:
            raise RuntimeError("Unexpected DSpark graph replay size")
        if not self.minimum <= runner.bs <= 128:
            return None
        if runner.bs not in self.captured:
            raise RuntimeError("Missing captured DSpark draft shards")
        return self

    def push(self, bs):
        # Called on the main stream between the target exchange's two group
        # barriers. Both symmetric allocations belong to the same eight ranks.
        from sglang.kernels.ops.communication.shard_q_push import push_rows_to_peers

        if not self.minimum <= bs <= min(len(self.shards), 128):
            raise RuntimeError("Unexpected owner batch")
        push_rows_to_peers(
            self.shards[:bs].view(-1, 32768),
            self.table.peers[bs],
            self.table.bounds[bs],
            max_count=((bs + 7) // 8) * 7,
            dst_stride_bytes=262144 * 2,
            dst_col_bytes=self.rank * 32768 * 2,
        )

    def result(self, bs, draft_block, distributed):
        if distributed:
            self.sent += 1
            if self.sent == 1:
                logger.info("DSpark BF16 draft rows sent with target, first B%d", bs)
            # The sampler reads only this rank's rows and retains its full
            # logical plan. The next replay may overwrite the symmetric buffer.
            return msgspec.structs.replace(
                draft_block, corrected_logits=self.table.out[: bs * 7].view(bs, 7, -1)
            )
        self.gather.gather_into(
            self.shards[:bs].view(-1, 32768),
            draft_block.corrected_logits.view(-1, 262144),
        )
        self.fallbacks += 1
        if self.fallbacks == 1:
            logger.info("DSpark draft rows fell back to full gather, first B%d", bs)
        return draft_block


def bind_draft_rows(worker):
    """Called before capturing any folded draft graphs."""
    from sglang.srt.distributed.device_communicators.vocab_gather import (
        NVLinkVocabGather,
    )
    from sglang.srt.kernel_plugins.nvidia.binding import megakernel_agree
    from sglang.srt.kernel_plugins.nvidia.dspark_binding import DsparkDraftStrategy
    from sglang.srt.models.dspark import VanillaMarkov
    from sglang.srt.runtime_context import get_parallel

    from .dspark_draft_sampler import DsparkDraftSampler

    sampler = worker._draft_sampler
    ex = worker._verify_executor
    shard = getattr(getattr(sampler, "markov_head", None), "vocab_shard", None)
    group = ex._tp_top_p
    enabled = (
        envs.SGLANG_OPT_ERGO_DRAFT_OWNER_ROWS.get()
        and type(sampler) is DsparkDraftSampler
        and worker._verify_planner.mode_value == "static"
        and worker._runtime is None
        and worker._verify_epilogue is None
        and worker._sampling_accept_graph is None
        and worker._deferred_draft_kv is None
        and not worker._draft_is_moe
        and not worker._is_pd_prefill
        and not get_parallel().attn_dp_enabled
        and get_parallel().pp_size == 1
        and group is not None
        and group.world_size == get_parallel().tp_size == 8
        and ex._row_processor is not None
        and ex._owner_softmax is not None
        and ex.gamma == sampler.gamma == 7
        and ex._tp_top_p_min <= min(sampler.max_bs, 128)
        and ex._row_graph is None
        and not ex._reuse_row_output
        and sampler.publisher is None
        and not envs.SGLANG_OPT_ERGO_ASYNC_DRAFT_LOGITS.get()
        and envs.SGLANG_OPT_ERGO_DRAFT_GATHER_COLS.get() == 0
        and not sampler.sharded_accept
        and not sampler.greedy_draft
        and sampler._markov_walker is None
        and sampler.acceptance_estimator is None
        and type(sampler._draft_strategy) is DsparkDraftStrategy
        and type(sampler.markov_head) is VanillaMarkov
        and sampler.markov_head.step_logits_activation is None
        and sampler.markov_head.vocab_size == 262144
        and shard is not None
        and shard.width == 32768
        and shard.start == group.rank_in_group * 32768
        and isinstance(shard.gather, NVLinkVocabGather)
        and shard.gather.world_size == 8
        and shard.gather.pull_out is not None
        and shard.gather.pull_out.dtype == torch.bfloat16
        and shard.gather.pull_out.shape[1] == 32768
        and shard.gather.pull_out.shape[0] >= 8 * min(sampler.max_bs, 128) * 7
        and envs.SGLANG_OPT_ERGO_DRAFT_VOCAB_GATHER_ROWS.get() >= min(sampler.max_bs, 128) * 7
        and envs.SGLANG_OPT_DSPARK_VOCAB_PARALLEL_DRAFT.get()
        and not envs.SGLANG_OPT_DSPARK_FUSED_MARKOV_STEP.get()
    )
    key = (ex._tp_top_p_min, sampler.max_bs) if enabled else None
    megakernel_agree(key, what="DSpark draft owner rows")
    if enabled:
        rows = DraftRows(shard.gather, group, sampler.max_bs, ex._tp_top_p_min)
        sampler.draft_rows = rows
        logger.info(
            "DSpark BF16 draft owner rows bound for B%d to B%d",
            ex._tp_top_p_min,
            min(sampler.max_bs, 128),
        )
        return rows
    return None
