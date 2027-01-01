from __future__ import annotations

import logging
import time
from contextlib import nullcontext
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.ops.speculative.dspark.markov_walk import MAX_BS, MarkovWalker
from sglang.srt.configs.draft_parallel import DraftParallelLayout
from sglang.srt.environ import envs
from sglang.srt.kernel_plugins.nvidia.binding import megakernel_draft_sampler
from sglang.srt.kernel_plugins.nvidia.dspark_binding import (
    bind_dspark_draft_strategy,
)
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.speculative.dspark_components.dspark_block_accept_estimator import (
    block_accept_estimate_enabled,
)
from sglang.srt.speculative.dspark_components.dspark_draft import (
    DraftNoise,
    DraftParams,
    ForceGreedy,
    draft_markov_block,
    resolve_draft_params_by_slot,
    select_draft_hidden_without_anchor,
    step_logits_width,
)
from sglang.srt.speculative.online_acceptance_estimator import (
    OnlineAcceptanceEstimator,
)
from sglang.srt.speculative.spec_tp_sync import SpecTpSync, SpecTpSyncSite
from sglang.srt.speculative.spec_utils import draft_tp_context
from sglang.srt.utils import is_xpu

if TYPE_CHECKING:
    from sglang.srt.sampling.sampling_params_pool import SamplingParamsTable

logger = logging.getLogger(__name__)

_is_xpu = is_xpu()


# This module is loaded outside graph capture. Test images may provide the
# pinned kernel at an absolute path, as supported by load_jit.
_ERGO_PUBLISH_SOURCE = "distributed/ergo_draft_publish.cuh"


class _DraftPublisher:
    """One dedicated source and multicast target per folded draft sampler."""

    def __init__(self, gather, max_bs: int, device):
        from sglang.kernels.jit.utils import load_jit

        self.gather = gather
        self.module = load_jit(
            "ergo_draft_publish_tp8_owner_v1",
            cuda_files=[_ERGO_PUBLISH_SOURCE],
            cuda_wrappers=[
                ("fence", "DraftPublish::fence"),
                ("send", "DraftPublish::send"),
                ("rows", "DraftPublish::rows"),
            ],
        )
        # A graph-pool temporary could be reused as soon as the draft replay
        # ends. Both source and output must instead live through target work.
        self.shards = torch.empty(
            (max_bs, 7, 32768), dtype=torch.bfloat16, device=device
        )
        self.aux = torch.cuda.Stream(device=device)
        self.started = None
        self.captured = set()
        self.launches = 0
        self.local_launches = self.recoveries = 0
        self.pending = self.peers = None

    def bind_owners(self, minimum: int, blocks: int):
        from torch._C._distributed_c10d import _SymmetricMemory

        self.handle = _SymmetricMemory.rendezvous(self.gather.pull_out.view(-1))
        addresses = self.handle.buffer_ptrs
        if (
            len(addresses) != 8
            or len(set(addresses)) != 8
            or any(not p or p % 16 for p in addresses)
            or minimum < 24
            or blocks not in (1, 2, 4, 8)
        ):
            raise RuntimeError("Invalid TP8 draft owner mapping")
        self.peers = torch.tensor(addresses, dtype=torch.int64, device=self.shards.device)
        self.owner_min = minimum
        self.blocks = blocks
        logger.info("Ergo local draft rows armed, minimum %d CTAs %d", minimum, blocks)

    def source(self, base, output):
        if not torch.cuda.is_current_stream_capturing():
            return None
        bs = base.shape[0]
        if bs * 7 * 32768 * 2 <= self.gather.slot_bytes:
            return None
        if (
            base.shape != self.shards[:bs].shape
            or base.dtype != torch.bfloat16
            or base.device != self.shards.device
            or not output.is_contiguous()
            or output.data_ptr() != self.gather.pull_out.data_ptr()
            or output.dtype != torch.bfloat16
            or output.shape[1:] != (7, 262144)
            or output.shape[0] < bs
        ):
            raise RuntimeError("Invalid Ergo draft publish buffers")
        self.captured.add(bs)
        return self.shards[:bs]

    def begin(self, raw_bs, runner, output):
        # Use the actual replay bucket, including its padding. A rank-local
        # pointer must never select a different collective.
        if self.pending is not None:
            raise RuntimeError("Ergo draft row publication unresolved")
        bs = runner.bs
        if runner.raw_bs != raw_bs or bs < raw_bs:
            raise RuntimeError("Unexpected Ergo draft replay batch")
        if bs * 7 * 32768 * 2 <= self.gather.slot_bytes:
            return False
        if (
            bs not in self.captured
            or self.started is not None
            or output is None
            or output.shape != (raw_bs, 7, 262144)
            or output.dtype != torch.bfloat16
            or output.device != self.shards.device
            or not output.is_contiguous()
            or output.data_ptr() != self.gather.pull_out.data_ptr()
        ):
            raise RuntimeError("Missing captured Ergo draft publication")
        source = self.shards[:bs].view(-1, 32768)
        main = torch.cuda.current_stream(source.device)
        # Prior consumers must have finished on every rank before remote
        # stores. Only main is allowed to touch shared TP semaphores.
        self.module.fence(self.gather.comm, source)
        self.aux.wait_stream(main)
        owners = self.peers is not None and raw_bs >= self.owner_min
        with torch.cuda.stream(self.aux):
            if owners:
                self.module.rows(self.gather.comm, source, self.peers, raw_bs, self.blocks)
            else:
                self.module.send(self.gather.comm, source, self.gather.pull_mc_ptr, 2)
        self.started = (main, source, owners)
        return True

    def finish(self):
        main, source, owners = self.started
        if torch.cuda.current_stream(source.device) != main:
            raise RuntimeError("Ergo draft publish must join on the launch stream")
        main.wait_stream(self.aux)
        self.module.fence(self.gather.comm, source)
        self.started = None
        self.launches += 1
        if self.launches == 1 and not owners:
            logger.info(
                "Ergo BF16 draft logits published with two CTAs for %d rows.",
                source.shape[0],
            )
        if owners:
            self.pending = (main, source)
            return self
        return None

    def resolve(self, distributed_rows: bool) -> None:
        # The verify executor's final decision depends on the actual target
        # output (including graph fallback), grammar and sampling eligibility.
        # After finish() every rank is done writing its owned rows. Repopulate
        # the full padded output before the first nonlocal consumer.
        main, source = self.pending
        if torch.cuda.current_stream(source.device) != main:
            raise RuntimeError("Unexpected stream resolving draft owner rows")
        if distributed_rows:
            self.local_launches += 1
            if self.local_launches == 1:
                logger.info("Ergo local BF16 draft rows used with %d CTAs", self.blocks)
        else:
            self.module.send(self.gather.comm, source, self.gather.pull_mc_ptr, 2)
            self.module.fence(self.gather.comm, source)
            self.recoveries += 1
            if self.recoveries == 1:
                logger.info("Ergo draft row fallback materialized all rows")
        self.pending = None


class DsparkDraftSampler:
    """The eager path's markov block, run as the draft cuda graph's tail."""

    verify_ids = None

    def __init__(
        self,
        *,
        model,
        gamma,
        max_bs,
        device,
        noise: DraftNoise,
        tp_sync: SpecTpSync,
        greedy_draft: bool,
        sampling_params_table: SamplingParamsTable,
        sharded_accept: bool = False,
        out=None,
        acceptance_estimator: Optional[OnlineAcceptanceEstimator] = None,
        markov_walker: Optional[MarkovWalker] = None,
        base_logits_layout: Optional[DraftParallelLayout] = None,
    ):
        self.model = model
        self._base_logits_layout = base_logits_layout
        self.markov_head = model.markov_head
        self.gamma = int(gamma)
        self.sample_from_anchor = bool(model.sample_from_anchor)
        self.query_token_num = self.gamma if self.sample_from_anchor else self.gamma + 1
        self.max_bs = int(max_bs)
        if out is not None:
            assert out.shape == (self.max_bs * self.gamma,)
            assert out.dtype == torch.int64
            self.out = out
        else:
            self.out = torch.empty(
                (self.max_bs * self.gamma,), dtype=torch.int64, device=device
            )
        # [max_bs, gamma + 1] verify ids ([anchor | draft tokens]) written by the
        # graph tail, so the step skips its eager concat (SGLANG_OPT_DSV41_DSPARK_MID_FOLD).
        self.verify_ids: Optional[torch.Tensor] = None
        if envs.SGLANG_OPT_DSV41_DSPARK_MID_FOLD.get():
            self.verify_ids = torch.empty(
                (self.max_bs, self.gamma + 1), dtype=torch.int64, device=device
            )
        confidence_head = model.confidence_head
        self.acceptance_estimator = acceptance_estimator
        self.acceptance_features_out: Optional[torch.Tensor] = None
        if acceptance_estimator is not None:
            self.acceptance_features_out = torch.empty(
                (self.max_bs, self.gamma), dtype=torch.float32, device=device
            )
            self.confidence_out = torch.empty_like(self.acceptance_features_out)
            self.confidence_raw_out = None
        elif confidence_head is None:
            self.confidence_out = self.confidence_raw_out = None
        else:
            self.confidence_out = torch.empty(
                (self.max_bs, self.gamma), dtype=torch.float32, device=device
            )
            self.confidence_raw_out = torch.empty(
                (self.max_bs, self.gamma),
                dtype=confidence_head.proj.weight.dtype,
                device=device,
            )
        self.greedy_draft = greedy_draft
        self.sharded_accept = sharded_accept
        self._noise = noise
        self._tp_sync = tp_sync
        self.sampling_params_table = sampling_params_table
        self._force_greedy = ForceGreedy(device)
        # Written by the graph from the batch's slots; the proposer reads them after.
        self.params = DraftParams(
            temperatures=torch.ones((self.max_bs,), dtype=torch.float32, device=device),
            greedy_mask=torch.ones((self.max_bs,), dtype=torch.bool, device=device),
            step_temperatures=torch.zeros(
                (self.max_bs,), dtype=torch.float32, device=device
            ),
        )
        # [max_bs, gamma, vocab] step logits for sampling accept. The stock path
        # sizes it on first use; a bound specialized path may allocate it now.
        bound_strategy = bind_dspark_draft_strategy(
            draft_model=self.model,
            gamma=self.gamma,
            max_bs=self.max_bs,
            greedy_draft=self.greedy_draft,
            noise=self._noise,
            draft_tokens=self.out,
            step_temperatures=self.params.step_temperatures,
            # Temperature-0 rows may be left unwritten, while mixed accept still
            # reads the entire buffer.
            allocate_step_logits=lambda: torch.zeros(
                (
                    self.max_bs,
                    self.gamma,
                    _step_logits_width(self.model, self.sharded_accept),
                ),
                dtype=self.markov_head.step_logits_dtype(torch.bfloat16),
                device=self.out.device,
            ),
            specialize=acceptance_estimator is None,
        )
        self.publisher = None
        self.draft_rows = None
        self._draft_strategy = bound_strategy.strategy
        self.step_logits = bound_strategy.step_logits
        self._markov_walker = markov_walker
        if markov_walker is not None:
            self._init_markov_walker(markov_walker)

    def enable_async_publication(self):
        from sglang.srt.distributed.device_communicators.vocab_gather import (
            NVLinkVocabGather,
        )
        from sglang.srt.kernel_plugins.nvidia.dspark_binding import DsparkDraftStrategy
        from sglang.srt.models.dspark import VanillaMarkov

        shard = getattr(self.markov_head, "vocab_shard", None)
        if (
            self.gamma == 7
            and 5 <= self.max_bs <= 64
            and not self.sharded_accept
            and not self.greedy_draft
            and self._markov_walker is None
            and self.acceptance_estimator is None
            and type(self._draft_strategy) is DsparkDraftStrategy
            and type(self.markov_head) is VanillaMarkov
            and self.markov_head.step_logits_activation is None
            and self.markov_head.vocab_size == 262144
            and self.markov_head.markov_rank == 256
            and shard is not None
            and shard.width == 32768
            and isinstance(shard.gather, NVLinkVocabGather)
            and shard.gather.world_size == 8
            and shard.gather._draft_columns(self.max_bs * 7, 32768, torch.bfloat16)
            and envs.SGLANG_OPT_ERGO_DRAFT_VOCAB_GATHER_ROWS.get() >= self.max_bs * 7
            and envs.SGLANG_OPT_DSPARK_VOCAB_PARALLEL_DRAFT.get()
            and not envs.SGLANG_OPT_DSPARK_FUSED_MARKOV_STEP.get()
            and self.out.is_cuda
            and torch.cuda.get_device_capability(self.out.device) == (10, 3)
        ):
            self.publisher = _DraftPublisher(shard.gather, self.max_bs, self.out.device)
            logger.info(
                "Ergo two-CTA draft publisher armed for %d batches.", self.max_bs
            )
            return True
        return False

    def _init_markov_walker(self, walker: MarkovWalker) -> None:
        assert walker.gamma == self.gamma, (walker.gamma, self.gamma)
        if not self.greedy_draft:
            # The kernel writes bf16 logits and leaves temperature-0 rows' unwritten; a
            # mixed accept still reads them.
            self.step_logits = torch.zeros(
                (self.max_bs, self.gamma, walker.vocab),
                dtype=torch.bfloat16,
                device=self.out.device,
            )
        self.markov_head._derived_weight_cache_error = (
            "Online weight updates are not supported with "
            "SGLANG_DSPARK_OPT_INT8_MARKOV_WALK: the draft walks an int8 copy of the "
            "markov head made at startup."
        )

    def _step_logits(self, base_logits: torch.Tensor) -> torch.Tensor:
        if self.step_logits is None:
            # The runner's warmup calls the tail eagerly before capture.
            # torch.cuda's capture query raises on XPU builds.
            capturing = (
                torch.xpu.is_current_stream_capturing()
                if _is_xpu
                else torch.cuda.is_current_stream_capturing()
            )
            assert not capturing
            width = _step_logits_width(self.model, self.sharded_accept)
            dtype = self.markov_head.step_logits_dtype(base_logits.dtype)
            if (
                envs.SGLANG_OPT_ERGO_DRAFT_GATHER_COLS.get() > 0
                and envs.SGLANG_OPT_ERGO_DRAFT_VOCAB_GATHER_ROWS.get() > 0
                and envs.SGLANG_OPT_DSPARK_VOCAB_PARALLEL_DRAFT.get()
                and not self.sharded_accept
            ):
                # Restrict aliasing to a deferred full-vocabulary block.
                # Shard storage is local and the gather happens after all
                # Markov steps. No other gather can reuse this head's output
                # until the next draft, as for the ordinary step_logits.
                from sglang.srt.distributed.device_communicators.vocab_gather import (
                    NVLinkVocabGather,
                )
                from sglang.srt.models.dspark import VanillaMarkov

                shard = self.markov_head.vocab_shard
                if (
                    type(self.markov_head) is VanillaMarkov
                    and self.markov_head.step_logits_activation is None
                    and shard is not None
                    and isinstance(shard.gather, NVLinkVocabGather)
                    and shard.width == base_logits.shape[-1]
                    and shard.width * shard.gather.world_size == width
                    and self.markov_head.vocab_size == width
                ):
                    buf = shard.gather.draft_logits_buffer(
                        self.max_bs * self.gamma, width, dtype
                    )
                    if buf is not None:
                        self.step_logits = buf.view(self.max_bs, self.gamma, width)
                        return self.step_logits
            self.step_logits = torch.empty(
                (self.max_bs, self.gamma, width),
                dtype=dtype,
                device=base_logits.device,
            )
        return self.step_logits

    def prepare_step(self, *, bs: int, sampling_info) -> None:
        self._force_greedy.set(sampling_info.facts.all_greedy)

    def __call__(self, hidden_states, input_ids, req_pool_indices):
        bs = hidden_states.shape[0] // self.query_token_num
        resolve_draft_params_by_slot(
            self.sampling_params_table,
            req_pool_indices[:bs],
            force_greedy=self._force_greedy.flag,
            out=self.params,
        )
        if self.sample_from_anchor:
            model_hidden = hidden_states
            sample_hidden = hidden_states.view(bs, self.gamma, -1)
        else:
            model_hidden, sample_hidden = select_draft_hidden_without_anchor(
                hidden_states,
                bs=bs,
                gamma=self.gamma,
            )
        anchor = input_ids.view(bs, self.query_token_num)[:, 0]
        draft_tokens, confidence_features = self._draft_strategy.run(
            model_hidden=model_hidden,
            sample_hidden=sample_hidden,
            anchor_tokens=anchor,
            batch_size=bs,
            stock=self._markov_block,
        )
        if self.acceptance_estimator is not None:
            self.acceptance_estimator.predict(
                logits=self.step_logits[:bs],
                temperatures=self.params.step_temperatures[:bs],
                features_out=self.acceptance_features_out[:bs],
                predictions_out=self.confidence_out[:bs],
            )
        elif self.confidence_out is not None:
            confidence, confidence_raw = self.model.compute_confidence(
                anchor_tokens=anchor,
                draft_tokens=draft_tokens,
                confidence_features=confidence_features,
            )
            self.confidence_out[:bs].copy_(confidence)
            self.confidence_raw_out[:bs].copy_(confidence_raw)
        if self.verify_ids is not None:
            torch.cat(
                [anchor.view(bs, 1), self.out[: bs * self.gamma].view(bs, self.gamma)],
                dim=1,
                out=self.verify_ids[:bs],
            )

    def _markov_block(self, model_hidden, sample_hidden, anchor, bs: int):
        # A TARGET_LAYOUT draft keeps global MoE participation, while its DP
        # LM-head gather stays within attention TP via the layout resolved once
        # in target scope. Standalone callers leave base_logits_layout as None.
        logits_context = (
            nullcontext()
            if self._base_logits_layout is None
            else draft_tp_context(self._base_logits_layout)
        )
        with logits_context:
            base_logits, confidence_features = self.model.compute_base_logits(
                model_hidden
            )
        base_logits = base_logits.view(bs, self.gamma, -1)
        # bs is the padded graph bucket, a Python int: fixed per captured graph.
        if self._markov_walker is not None and self._markov_walker.supports(bs):
            draft_tokens = self._markov_walker.walk(
                base_logits=base_logits,
                anchor=anchor,
                temps=None if self.greedy_draft else self.params.step_temperatures[:bs],
                tokens_out=self.out[: bs * self.gamma],
                corrected_out=None if self.greedy_draft else self.step_logits[:bs],
            )
            # Every rank walks all the steps; rank 0's tokens are kept, as after each
            # step of the default walk.
            draft_tokens = self._tp_sync.sync(SpecTpSyncSite.DSPARK_DRAFT, draft_tokens)
            return draft_tokens, confidence_features
        draft_tokens, _ = draft_markov_block(
            markov_head=self.markov_head,
            base_logits=base_logits,
            anchor_tokens=anchor,
            draft_hidden=sample_hidden,
            step_temperatures=self.params.step_temperatures[:bs],
            noise=self._noise,
            tp_sync=self._tp_sync,
            logits_out=None
            if self.greedy_draft
            else self._step_logits(base_logits)[:bs],
            greedy_draft=self.greedy_draft,
            sharded_accept=self.sharded_accept,
            publish_source=(
                self.draft_rows.capture(base_logits, self.step_logits)
                if self.draft_rows is not None
                else (
                    self.publisher.source(base_logits, self.step_logits)
                    if self.publisher is not None
                    else None
                )
            ),
        )
        self.out[: draft_tokens.numel()].copy_(draft_tokens.reshape(-1))
        return draft_tokens, confidence_features


def _step_logits_width(model, sharded_accept: bool) -> int:
    if sharded_accept:
        return int(model.lm_head.num_embeddings_per_partition)
    # Unsharded base logits span the cropped vocab.
    return step_logits_width(model.markov_head, int(model.lm_head.org_vocab_size))


def maybe_build_draft_sampler(
    *,
    draft_model,
    gamma: int,
    max_bs: int,
    device,
    tp_rank: int,
    noise: DraftNoise,
    greedy_draft: bool,
    tp_sync: SpecTpSync,
    sampling_params_table: SamplingParamsTable,
    sharded_accept: bool = False,
    out=None,
    acceptance_estimator: Optional[OnlineAcceptanceEstimator] = None,
    base_logits_layout: Optional[DraftParallelLayout] = None,
) -> Optional[DsparkDraftSampler]:
    """Build the graph-folded draft sampler, or None (reason logged) when the
    proposal must stay eager."""

    def _eager(reason):
        if tp_rank == 0:
            logger.info("DSpark draft proposal kept eager (reason=%s).", reason)
        return None

    if gamma <= 0:
        return _eager("gamma<=0")
    if draft_model.markov_head is None:
        return _eager("no markov head")
    markov_walker = None
    if envs.SGLANG_DSPARK_OPT_INT8_MARKOV_WALK.get():
        markov_walker = _build_int8_markov_walker(
            draft_model=draft_model,
            gamma=gamma,
            max_bs=min(max_bs, MAX_BS),
            device=device,
            seed=noise.key,
            megakernel=megakernel_draft_sampler(draft_model) is not None,
            online_estimator=acceptance_estimator is not None,
            tp_rank=tp_rank,
        )
    sampler = DsparkDraftSampler(
        model=draft_model,
        gamma=gamma,
        max_bs=max_bs,
        device=device,
        noise=noise,
        tp_sync=tp_sync,
        greedy_draft=greedy_draft,
        sampling_params_table=sampling_params_table,
        sharded_accept=sharded_accept,
        out=out,
        acceptance_estimator=acceptance_estimator,
        markov_walker=markov_walker,
        base_logits_layout=base_logits_layout,
    )
    if tp_rank == 0:
        logger.info(
            "DSpark draft proposal (%s) folded into the draft cuda graph%s.",
            "greedy draft" if greedy_draft else "sampling",
            sampler._draft_strategy.log_suffix,
        )
    return sampler


def _int8_markov_walk_unsupported_reason(
    *, draft_model, megakernel: bool, online_estimator: bool
) -> Optional[str]:
    """None when the int8 kernel computes this drafter's default walk, up to the
    int8 weights and bf16 rounding; MarkovWalker checks the GPU, rank and gamma."""
    if megakernel:
        return "the NVIDIA megakernel plugin runs the draft sampler"
    if block_accept_estimate_enabled():
        return "the block-accept estimator reads greedy rows' step logits"
    if online_estimator:
        return "the online acceptance estimator reads greedy rows' step logits"
    head = draft_model.markov_head
    if head.step_logits_activation is not None:
        return "the walk samples base + bias, not its activation"
    if head.vocab_shard is not None:
        return "markov_w2 is vocab-sharded over the TP ranks"
    # The fused greedy step's test: the bias is exactly W2 W1[prev].
    if head.greedy_w2_weight() is None:
        return f"the {type(head).__name__} bias is not the markov_w2 GEMV"
    lm_head = draft_model.lm_head
    if not isinstance(lm_head, VocabParallelEmbedding):
        return f"lm_head is {type(lm_head).__name__}"
    vocab = int(lm_head.org_vocab_size)
    if head.vocab_size != vocab:
        return f"markov vocab {head.vocab_size} != lm_head vocab {vocab}"
    if lm_head.num_embeddings_padded != vocab:
        # The kernel reads base logits with row stride V, not a cropped slice.
        return f"lm_head vocab is padded to {lm_head.num_embeddings_padded}"
    if lm_head.weight.dtype != torch.bfloat16:
        return f"lm_head is {lm_head.weight.dtype}, the kernel reads bf16 base logits"
    return None


def _build_int8_markov_walker(
    *,
    draft_model,
    gamma: int,
    max_bs: int,
    device,
    seed: int,
    megakernel: bool,
    online_estimator: bool,
    tp_rank: int,
) -> MarkovWalker:
    reason = _int8_markov_walk_unsupported_reason(
        draft_model=draft_model,
        megakernel=megakernel,
        online_estimator=online_estimator,
    )
    if reason is not None:
        raise ValueError(
            f"SGLANG_DSPARK_OPT_INT8_MARKOV_WALK cannot run this setup: {reason}."
        )
    tic = time.perf_counter()
    head = draft_model.markov_head
    walker = MarkovWalker(
        w1=head.markov_w1.weight.detach(),
        w2=head.greedy_w2_weight().detach(),
        gamma=gamma,
        max_bs=max_bs,
        device=device,
        seed=seed,
    )
    walker.warmup()
    if tp_rank == 0:
        logger.info(
            "Build DSpark int8 markov walk end. max_bs=%d, elapsed=%.2f s, "
            "mem usage=%.2f GB.",
            walker.max_bs,
            time.perf_counter() - tic,
            walker.memory_bytes() / (1 << 30),
        )
    return walker
