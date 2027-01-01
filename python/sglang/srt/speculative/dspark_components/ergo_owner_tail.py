# SPDX-License-Identifier: Apache-2.0
"""SGLANG_OPT_ERGO_OWNER_TAIL: request-owned verification tail for TP8 Ergo DSpark.

Each TP rank verifies a contiguous slice of the batch's requests. The target and
draft graphs leave their logits on this rank's vocab shard; after the target
replay one exchange sends every request's rows to the rank that owns it. Softmax,
top-p and rejection run there with the full batch's launch plans and RNG draws,
and the accepted length and bonus token of each request come back to every rank.
Batches the owned path does not serve take the regular full gathers.
"""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

ENABLED = envs.SGLANG_OPT_ERGO_OWNER_TAIL.get()
MAX_BS = 256
MAX_ROWS = 4096
VOCAB = 262144
WORLD = 8
WIDTH = VOCAB // WORLD

# Knobs, overridable as a JSON object in SGLANG_ERGO_OWNER_TAIL_CFG.
DEFAULTS = dict(
    owner=1,  # split verification by request
    min_bs=3,  # smallest owned batch
    max_bs=MAX_BS,  # largest owned batch
    mask=1,  # sparse verify mask
    cols=1,  # commit projection on this rank's fc output columns
    cols_max_rows=112,  # largest row count on columns (0 = no limit)
    cols_check=1,  # per row count, keep columns only if the first use matches the replicated fc bit for bit
    # Draft logits exchange: "late" with the target rows, "sync" before the target
    # replay, "cols" a full column gather, "stock" the original pull and transpose.
    draft="late",
    ctas=64,  # CTAs of an exchange launch
    topp=0,  # 1: cluster top-p on owned rows also above 320 logical rows
    embed=0,  # read embedding rows from the owning rank (fixed at startup)
    small=1,  # also defer draft logits that fit the push slot (fixed at startup)
)
_DRAFT_MODES = ("late", "sync", "cols", "stock")


def _load_cfg():
    cfg = dict(DEFAULTS)
    raw = envs.SGLANG_ERGO_OWNER_TAIL_CFG.get()
    if raw:
        extra = json.loads(raw)
        unknown = set(extra) - set(cfg)
        if unknown:
            raise ValueError(f"Unknown SGLANG_ERGO_OWNER_TAIL_CFG keys {unknown}")
        cfg.update(extra)
    if cfg["draft"] not in _DRAFT_MODES:
        raise ValueError(f"Unknown draft exchange mode {cfg['draft']!r}")
    return cfg


CFG = SimpleNamespace(**_load_cfg())
# Diagnostic hook (in-process crossover); None in serving.
CROSS = None

_module = None
_COLS_EXACT = {}


def _bits(x):
    return x.contiguous().view(torch.int16)


def cols_allowed(model, hidden, side):
    """Whether this step's commit projection runs on columns. Collective on the
    first use of each row count; every rank reaches the same answer."""
    if not CFG.cols:
        return False
    rows = int(hidden.shape[0])
    if CFG.cols_max_rows and rows > CFG.cols_max_rows:
        return False
    if not CFG.cols_check:
        return True
    ok = _COLS_EXACT.get(rows)
    if ok is None:
        import torch.distributed as dist
        from sglang.srt.layers.dp_attention import get_dp_tp_group

        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side), torch.inference_mode():
            start, end = model._commit_proj_columns
            g = torch.Generator(device=hidden.device).manual_seed(rows)
            probe = torch.randn(hidden.shape, device=hidden.device, generator=g).to(hidden.dtype)
            bad = 0
            for x in (hidden, probe):
                ref = model.project_target_hidden(x)
                raw = model.fc(x)[:, start:end]
                matmul = torch.backends.cuda.matmul
                old = matmul.allow_bf16_reduced_precision_reduction
                if old:
                    matmul.allow_bf16_reduced_precision_reduction = False
                try:
                    local = torch.nn.functional.linear(x, model.fc.weight[start:end])
                finally:
                    if old:
                        matmul.allow_bf16_reduced_precision_reduction = True
                out = model.project_target_hidden_tp_columns(x)
                bad += int((_bits(raw) != _bits(local)).sum()) + int((_bits(ref) != _bits(out)).sum())
        side.synchronize()
        total = torch.tensor([bad], dtype=torch.int64)
        dist.all_reduce(total, group=get_dp_tp_group().cpu_group)
        ok = _COLS_EXACT[rows] = int(total) == 0
        logger.info("Ergo commit columns check: %d rows, %d differing words, %s",
                    rows, int(total), "on" if ok else "off")
    return ok


def kernels():
    global _module
    if _module is None:
        from sglang.kernels.jit.utils import load_jit

        _module = load_jit(
            "ergo_owner_tail_v3",
            cuda_files=["distributed/ergo_owner_tail.cuh"],
            cuda_wrappers=[
                (n, f"ergo_owner::Kernels::{n}")
                for n in ("rows", "dual", "bonus", "results", "embed")
            ],
        )
    return _module


def bounds(bs: int, rank: int):
    """Requests [lo, hi) owned by ``rank``; the longer slices come first."""
    full, extra = divmod(bs, WORLD)
    lo = rank * full + min(rank, extra)
    return lo, lo + full + int(rank < extra)


def batch_range(gamma: int):
    # The owned softmax plan needs more than 16 logical rows. Below WORLD requests
    # each of the first `bs` ranks owns one and the others only join the exchanges.
    lo = max(2, int(CFG.min_bs), -(-17 // gamma))
    return lo, min(MAX_BS, int(CFG.max_bs), MAX_ROWS // (gamma + 1))


def peer_table(buf: torch.Tensor):
    from torch._C._distributed_c10d import _SymmetricMemory

    handle = _SymmetricMemory.rendezvous(buf.view(-1))
    ptrs = list(handle.buffer_ptrs)
    if (
        len(ptrs) != WORLD
        or len(set(ptrs)) != WORLD
        or any(not p or p % 16 for p in ptrs)
    ):
        raise RuntimeError("Invalid TP8 peer mapping")
    return handle, torch.tensor(ptrs, dtype=torch.int64, device=buf.device)


class DraftRows:
    """Deferred exchange of the folded draft's BF16 step logits."""

    def __init__(self, gather, max_bs: int, gamma: int, device, min_bs=MAX_BS + 1):
        self.gather = gather
        self.min_bs = min_bs
        self.gamma = gamma
        self.k = kernels()
        # A graph-pool temporary could be reused once the draft replay ends.
        self.shards = torch.zeros(
            (max_bs, gamma, WIDTH), dtype=torch.bfloat16, device=device
        )
        gather.pull_out.zero_()
        self.handle, self.peers = peer_table(gather.pull_out)
        self.captured = set()
        self.pending = None  # (deferred, source)
        self._stock_out = None
        torch.cuda.synchronize()

    def defers(self, bs: int) -> bool:
        return bs >= self.min_bs or bs * self.gamma * WIDTH * 2 > self.gather.slot_bytes

    def source(self, base, output):
        """Inside a capture: where the Markov steps write instead of gathering."""
        if not torch.cuda.is_current_stream_capturing():
            return None
        bs = base.shape[0]
        if not self.defers(bs):
            return None
        if (
            base.shape != self.shards[:bs].shape
            or base.dtype != torch.bfloat16
            or output.data_ptr() != self.gather.pull_out.data_ptr()
            or output.shape[1:] != (self.gamma, VOCAB)
        ):
            raise RuntimeError("Invalid Ergo draft exchange buffers")
        self.captured.add(bs)
        return self.shards[:bs]

    def _all(self, source):
        from sglang.kernels.ops.communication import nvlink_comm

        nvlink_comm.all_gather_cols(
            self.gather.comm,
            source,
            self.gather.pull_mc_ptr,
            num_blocks=CFG.ctas,
            num_unroll=4,
        )

    def _stock(self, source):
        from sglang.kernels.ops.communication import nvlink_comm

        g = self.gather
        rows = source.shape[0]
        if source.nbytes <= g.slot_bytes:
            stacked = g._push_stacked(source)
        else:
            stacked = g.pull_out[: rows * WORLD]
            nvlink_comm.all_gather_pull(g.comm, source, stacked, out_mc_ptr=g.pull_mc_ptr)
        if self._stock_out is None:
            self._stock_out = torch.empty(
                (self.shards.shape[0] * self.gamma, VOCAB),
                dtype=torch.bfloat16,
                device=source.device,
            )
        out = self._stock_out[:rows]
        out.view(rows, WORLD, WIDTH).copy_(
            stacked.view(WORLD, rows, WIDTH).transpose(0, 1)
        )
        return out

    def begin(self, bs, runner, output, owned: bool):
        """After the draft replay, before the target replay. Returns a replacement
        logits tensor in the diagnostic stock mode, else None."""
        assert self.pending is None
        padded = runner.bs
        if runner.raw_bs != bs or padded < bs:
            raise RuntimeError("Unexpected Ergo draft replay batch")
        if not self.defers(padded):
            return None
        if (
            padded not in self.captured
            or output.data_ptr() != self.gather.pull_out.data_ptr()
        ):
            raise RuntimeError("Missing captured Ergo draft exchange")
        source = self.shards[:padded].view(-1, WIDTH)
        mode = CFG.draft
        if mode == "stock":
            return self._stock(source)[: bs * self.gamma].view(bs, self.gamma, VOCAB)
        if mode == "cols" or not owned:
            self._all(source)
        elif mode == "sync":
            self.k.rows(
                self.gather.comm, source, self.peers, bs, self.gamma, CFG.ctas, True
            )
            self.pending = (False, source)
        else:
            self.pending = (True, source)
        return None

    def take(self):
        """The source still to exchange with the target rows, or None."""
        pending, self.pending = self.pending, None
        return pending[1] if pending is not None and pending[0] else None

    def recover(self):
        if self.pending is not None:
            self._all(self.pending[1])
            self.pending = None


class OwnerTail:
    """Per-step state of the owned verification on one rank."""

    def __init__(self, executor, processor, group, owner_softmax):
        from sglang.kernels.ops.sampling.air_top_p_split import (
            prebuild_top_p_renorm_split_apply,
            top_p_renorm_probs_split_apply,
        )
        from sglang.kernels.ops.sampling.top_p_renorm_cluster import (
            _SERVED_MAX_ROWS,
            prebuild_top_p_renorm_cluster,
            top_p_renorm_probs_cluster,
        )
        from sglang.kernels.ops.speculative.dspark.dspark_accept import (
            gather_two_level_bonus_triton,
        )
        from sglang.kernels.ops.speculative.reject_sampling import (
            chain_speculative_sampling_triton,
        )
        from sglang.srt.speculative.dflash_utils import (
            _dflash_top_p_renorm_prob,
            _get_or_create_chain_verify_buffers,
        )

        self.ex = executor
        self.processor = processor
        self.group = group
        self.rank = group.rank_in_group
        self.gamma = executor.gamma
        self.stride = executor.verify_num_draft_tokens
        self.min_bs, self.max_bs = batch_range(self.gamma)
        self.softmax = owner_softmax
        self.k = kernels()
        prebuild_top_p_renorm_cluster()
        prebuild_top_p_renorm_split_apply()
        self._cluster_rows = _SERVED_MAX_ROWS
        self._cluster = top_p_renorm_probs_cluster
        self._air = top_p_renorm_probs_split_apply
        self._renorm = _dflash_top_p_renorm_prob
        self._buffers = _get_or_create_chain_verify_buffers
        self._chain = chain_speculative_sampling_triton
        self._native_bonus = gather_two_level_bonus_triton
        self.sim = executor._simulated_num_correct_drafts
        self.out = None
        self.draft = None
        self.embed = None
        self.owned = False  # decided before verify
        self.active = False  # this step's rows are on their owners
        self._logged = False
        processor._dspark_defer_min_rows = self.stride * self.min_bs
        logger.info(
            "Ergo owner tail bound for batch %d..%d: %s",
            self.min_bs,
            self.max_bs,
            vars(CFG),
        )

    def install_embed(self, embed, max_bs, hot_id):
        if CFG.embed:
            from sglang.srt.layers.communication.ergo_peer_embed import (
                install_peer_embedding,
            )

            self.embed = install_peer_embedding(
                embed, min(MAX_BS, max_bs) * self.stride, int(hot_id)
            )

    def arm_draft(self, sampler):
        from sglang.srt.distributed.device_communicators.vocab_gather import (
            NVLinkVocabGather,
        )
        from sglang.srt.kernel_plugins.nvidia.dspark_binding import DsparkDraftStrategy
        from sglang.srt.models.dspark import VanillaMarkov
        from sglang.srt.speculative.dspark_components.dspark_draft_sampler import (
            DsparkDraftSampler,
        )

        if type(sampler) is not DsparkDraftSampler:
            return False
        head = sampler.markov_head
        shard = getattr(head, "vocab_shard", None)
        if not (
            sampler.gamma == self.gamma
            and 1 <= sampler.max_bs <= MAX_BS
            and not sampler.sharded_accept
            and not sampler.greedy_draft
            and sampler._markov_walker is None
            and sampler.acceptance_estimator is None
            and type(sampler._draft_strategy) is DsparkDraftStrategy
            and sampler.step_logits is None
            and type(head) is VanillaMarkov
            and head.step_logits_activation is None
            and head.vocab_size == VOCAB
            and shard is not None
            and shard.width == WIDTH
            and isinstance(shard.gather, NVLinkVocabGather)
            and shard.gather.world_size == WORLD
            and shard.gather._draft_columns(
                sampler.max_bs * self.gamma, WIDTH, torch.bfloat16
            )
            and envs.SGLANG_OPT_DSPARK_VOCAB_PARALLEL_DRAFT.get()
            and not envs.SGLANG_OPT_DSPARK_FUSED_MARKOV_STEP.get()
        ):
            return False
        self.draft = sampler.publisher = DraftRows(
            shard.gather, sampler.max_bs, self.gamma, sampler.out.device,
            self.min_bs if CFG.small else MAX_BS + 1,
        )  # fmt: skip
        logger.info("Ergo owner tail: draft exchange armed for %d", sampler.max_bs)
        return True

    def _bind(self, gather):
        from sglang.srt.distributed.device_communicators.vocab_gather import _alloc_symm

        self.gather = gather
        self.out = gather.cols_out
        self.out.zero_()
        self.handle, self.peers = peer_table(self.out)
        self.res, _ = _alloc_symm(self.group, (MAX_BS, 4), torch.int32)
        self.res_handle, self.res_peers = peer_table(self.res)
        dev = self.out.device
        cap = MAX_BS // WORLD
        self.part_v = torch.empty((cap, 16), dtype=torch.float32, device=dev)
        self.part_i = torch.empty((cap, 16), dtype=torch.int32, device=dev)
        self.idle_c = torch.zeros((1,), dtype=torch.int32, device=dev)
        self.idle_b = torch.zeros((1,), dtype=torch.int64, device=dev)
        torch.cuda.synchronize()

    # ---- per-step hooks ----
    def mark(self, name):
        if CROSS is not None:
            CROSS.mark(name)

    def begin_step(self, bs, batch):
        if self.out is None:
            gather = self.processor._nvlink_logits_gather
            if gather is not None and gather.cols_out is not None:
                self._bind(gather)
        self.owned = self.active = False
        if CROSS is not None:
            CROSS.begin(self, bs, batch)
        self.mark("start")

    def eligible(self, verify, bs, info, sim_info) -> bool:
        """Whether this batch's verification may run on request owners."""
        if not CFG.owner or not self.min_bs <= bs <= self.max_bs:
            return False
        facts = info.facts
        return bool(
            info is verify.batch.sampling_info
            and not verify.batch.return_logprob
            and not verify.batch.forward_mode.is_idle()
            and verify.watermark is None
            and info.sampling_mask_batch_indices is None
            and info.sampling_support_logprobs_capture_indices is None
            and facts.need_top_p
            and not (
                facts.any_greedy or facts.need_top_k or facts.need_min_p or facts.seeded
            )
            and not (
                facts.penalties
                or facts.logit_bias
                or facts.custom_logit_processor
                or facts.watermark
                or facts.sanitize
            )
            and (self.sim is None or sim_info is info)
        )

    def before_verify(self, verify, bs, info, sim_info, draft_block, runner):
        self.mark("draft")
        self.owned = (
            self.out is not None
            and not draft_block.greedy_draft
            and draft_block.vocab_shard is None
            and self.eligible(verify, bs, info, sim_info)
        )
        if self.draft is not None and runner is not None:
            alt = self.draft.begin(bs, runner, draft_block.corrected_logits, self.owned)
            if alt is not None:
                import msgspec

                draft_block = msgspec.structs.replace(draft_block, corrected_logits=alt)
        self.mark("pre")
        return draft_block

    def resolve(self, output, bs) -> bool:
        """Materialize deferred logits on their owners or, for any other batch, on
        every rank. True when ``accept`` must serve this step."""
        x = output.next_token_logits
        if x is not None and x.shape[-1] != VOCAB:
            assert output.next_token_logits_vocab_shard is None
            assert x.shape == (bs * self.stride, WIDTH) and x.dtype == torch.float32
            if self.owned:
                output.next_token_logits = self.exchange(x, bs)
                self.active = True
            else:
                output.next_token_logits = self.gather.gather_deferred(x)
        if self.draft is not None and not self.active:
            self.draft.recover()
        self.mark("rows")
        return self.active

    def exchange(self, x, bs):
        late = self.draft.take() if self.draft is not None else None
        comm = self.gather.comm
        if late is not None:
            self.k.dual(
                comm,
                x,
                self.peers,
                self.stride,
                late,
                self.draft.peers,
                self.gamma,
                bs,
                CFG.ctas,
            )
        else:
            self.k.rows(comm, x, self.peers, bs, self.stride, CFG.ctas, True)
        return self.out[: x.shape[0]]

    # ---- accept ----
    def _target_probs(self, logits, info, lo, hi, bs):
        s = self.stride
        plan = bs * s
        temp = torch.repeat_interleave(info.temperatures[lo:hi], s, dim=0)
        top_p = torch.repeat_interleave(info.top_ps[lo:hi], s, dim=0)
        top_p = top_p.reshape(-1).to(torch.float32).contiguous()
        probs = self.softmax(logits[lo * s : hi * s], temp, plan)
        if plan <= self._cluster_rows:
            out = self._cluster(probs, top_p, plan_rows=plan)
        elif CFG.topp:
            out = self._cluster(probs, top_p, plan_rows=self._cluster_rows)
        else:
            out = self._air(probs, top_p, plan_rows=plan)
        if out is None:
            out = self._renorm(probs, top_p)
        return out.view(-1, s, VOCAB)

    def accept(self, candidates, logits, draft_block, info):
        bs = candidates.shape[0]
        lo, hi = bounds(bs, self.rank)
        n = hi - lo
        g = self.gamma
        dev = logits.device
        if not self._logged:
            self._logged = True
            logger.info("Ergo owner tail active, first batch %d", bs)
        # The full batch's draws, in the stock order: every generator stays in step.
        u = torch.rand((bs, g), dtype=torch.float32, device=dev)[lo:hi]
        uf = torch.rand((bs,), dtype=torch.float32, device=dev)[lo:hi]
        noise = None
        if self.sim is not None:
            noise = torch.empty((bs, VOCAB), dtype=torch.float32, device=dev)
            noise.exponential_(1)
        if n == 0:
            return self._results(self.idle_c, self.idle_b, bs)
        temp = torch.repeat_interleave(
            draft_block.temperatures.reshape(bs)[lo:hi].float(), g
        )
        probs = self.softmax(
            draft_block.corrected_logits[lo:hi].reshape(-1, VOCAB), temp, bs * g
        ).view(n, g, VOCAB)
        target = self._target_probs(logits, info, lo, hi, bs)
        idx, nxt, sib, predicts, acc_idx, correct = self._buffers(
            bs=n, draft_token_num=self.stride, device=dev
        )
        self._chain(
            predicts=predicts,
            accept_index=acc_idx,
            accept_token_num=correct,
            candidates=candidates[lo:hi],
            retrive_index=idx,
            retrive_next_token=nxt,
            retrive_next_sibling=sib,
            uniform_samples=u,
            uniform_samples_for_final_sampling=uf,
            target_probs=target,
            draft_probs=probs,
            threshold_single=1.0,
            threshold_acc=1.0,
            deterministic=True,
        )
        if noise is not None:
            bonus = torch.empty((n,), dtype=torch.int64, device=dev)
            self.k.bonus(
                target, noise[lo:hi], self.sim, self.part_v[:n], self.part_i[:n], bonus
            )
        else:
            bonus = self._native_bonus(
                accept_index=acc_idx, predicts=predicts, correct_len=correct
            )
        return self._results(correct, bonus, bs)

    def _results(self, correct, bonus, bs):
        dev = correct.device
        out_c = torch.empty((bs,), dtype=torch.int32, device=dev)
        out_b = torch.empty((bs,), dtype=torch.int64, device=dev)
        out_t = torch.empty((bs,), dtype=torch.int32, device=dev)
        self.k.results(
            self.gather.comm,
            correct,
            bonus,
            self.sim if self.sim is not None else bonus,
            self.sim is not None,
            self.res_peers,
            bs,
            out_c,
            out_b,
            out_t,
        )
        return out_c, out_b, out_t


def _softmax_serves(softmax, rows) -> bool:
    """Whether the owned softmax takes every logical row count in ``rows``."""
    x = torch.zeros((1, VOCAB), dtype=torch.float32, device="cuda")
    t = torch.ones((1,), dtype=torch.float32, device="cuda")
    try:
        for r in rows:
            softmax(x, t, r)
        torch.cuda.synchronize()
        return True
    except Exception as e:  # noqa: BLE001
        logger.warning("Ergo owner tail: owned softmax declined (%s)", e)
        return False


def bind_owner_tail(worker):
    """Collective over the TP group, before graph capture. Returns the OwnerTail,
    or None when this setup is not served; the same on every rank."""
    from sglang.srt.kernel_plugins.nvidia.binding import megakernel_agree
    from sglang.srt.layers.dp_attention import get_dp_tp_group
    from sglang.srt.layers.logits_processor import LogitsProcessor
    from sglang.srt.runtime_context import get_exec, get_parallel
    from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite

    if worker._is_pd_prefill:
        return None
    ex = worker._verify_executor
    processor = getattr(worker.model_runner.model, "logits_processor", None)
    group = get_dp_tp_group()
    grid = [int(b) for b in (get_exec().graph.cuda_graph_config.decode.bs or [])]
    ok = bool(
        worker._runtime is None
        and worker._verify_epilogue is None
        and worker._sampling_accept_graph is None
        and worker._verify_planner.mode_value == "static"
        and get_parallel().pp_size == 1
        # Under attention DP each group splits its own requests over its
        # attention-TP ranks; every collective below stays inside that group.
        and (
            not get_parallel().attn_dp_enabled
            or (
                envs.SGLANG_OPT_ERGO_DP_FAST_PATHS.get()
                and get_parallel().enable_dp_lm_head
                and get_parallel().attn_cp_size == 1
            )
        )
        and group.world_size == WORLD
        and envs.SGLANG_OPT_SPEC_VERIFY_FAST_PROBS.get()
        and envs.SGLANG_OPT_AIR_TOP_P_SPLIT_APPLY.get()
        and envs.SGLANG_OPT_LOGITS_NVLINK_GATHER.get()
        and not ex._block_verification
        # Only split when sampling already relies on lockstep RNG.
        and not ex._tp_sync.enabled(SpecTpSyncSite.DSPARK_ACCEPT_SAMPLE)
        and (
            ex._simulated_num_correct_drafts is None
            or envs.SGLANG_OPT_DSPARK_SIM_BONUS_FROM_ACCEPT_PROBS.get()
        )
        and type(processor) is LogitsProcessor
        and getattr(processor.config, "model_type", None) == "ergo"
        and processor.vocab_size == VOCAB
        and not processor.sharded_verify
        and not processor.defer_verify_gather
        and processor.verify_lm_head is None
        and not processor.return_full_logits
        and ex.verify_num_draft_tokens == ex.gamma + 1
        and 2 <= ex.gamma <= 15
        and grid
        and torch.cuda.get_device_capability() == (10, 3)
        and not envs.SGLANG_ENABLE_NAN_LOGITS_CHECK.get()
        and not envs.SGLANG_ENABLE_ASYNC_ASSERT.get()
        and not envs.SGLANG_DSPARK_DEBUG_CONFIDENCE_METRICS.get()
        and not envs.SGLANG_DSPARK_BLOCK_ACCEPT_ESTIMATE_PATH.get()
        and not envs.SGLANG_DSPARK_BLOCK_ACCEPT_ONLINE_INTERVAL.get()
        and not envs.SGLANG_DSPARK_STS_COLLECT_PATH.get()
    )
    softmax = None
    if ok:
        from sglang.kernels.ops.sampling.owner_softmax import load_owner_softmax

        softmax = load_owner_softmax()
        lo, hi = batch_range(ex.gamma)
        hi = min(hi, max(grid))
        if softmax is not None and lo <= hi:
            # Raise the floor past any small batch whose softmax plan is not served.
            for b in range(min(hi, 16), lo - 1, -1):
                if not _softmax_serves(softmax, (b * ex.gamma, b * (ex.gamma + 1))):
                    lo = CFG.min_bs = b + 1
                    break
            probes = sorted({b * w for b in (lo, hi) for w in (ex.gamma, ex.gamma + 1)})
            if lo <= hi and not _softmax_serves(softmax, probes):
                softmax = None
    megakernel_agree(
        (softmax is not None, int(CFG.min_bs)), what="Ergo owner tail", group=group
    )
    if softmax is None:
        logger.warning(
            "SGLANG_OPT_ERGO_OWNER_TAIL: unsupported setup, owned verification off"
        )
        return None
    tail = ex._owner_tail = OwnerTail(ex, processor, group, softmax)
    tail.install_embed(
        worker.draft_model.embed_tokens, max(grid), worker._mask_token_id
    )
    return tail
