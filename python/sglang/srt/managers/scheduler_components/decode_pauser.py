"""Scheduler side of opt-in decode pausing (SGLANG_OPT_ERGO_DECODE_PAUSE).

The scheduler's running batch keeps every decoding request. While some are
paused, the decode step launches a separate batch holding only the active
ones. That is sound for DSpark under the overlap loop because everything a
request carries between steps lives in its FutureMap slot (sequence length and
bonus token) or on the request itself.
"""

from __future__ import annotations

import copy
import logging
import math
import time
from collections import deque
from typing import TYPE_CHECKING, Callable, Dict, List, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.managers.schedule_policies.decode_pause import (
    DecodePauseController,
    PrefillPass,
    Track,
)
from sglang.srt.managers.utils import is_health_check_generate_req

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.schedule_batch import ScheduleBatch

logger = logging.getLogger(__name__)

_ATTR = "_decode_pause_track"
_ELIGIBLE = "_decode_pause_eligible"
_MATCHED = "_decode_pause_matched"
# Set on the server's own startup warmup in entrypoints/http_server.py.
_WARMUP_RID = "DECODE_PAUSE_WARMUP_"
# Waiting requests matched for the admission gate in one pass.
_MATCH_LIMIT = 64


# A receive stamp further back than this is taken to be from another clock.
_MAX_INGRESS_S = 600.0


class SharedClock:
    """Rank 0's perf_counter, relative to its origin, on every rank."""

    def __init__(self, tp_group=None, source: Callable[[], float] = time.perf_counter):
        self._source = source
        self.origin = source()
        self._group = None
        self.is_root = True
        if tp_group is not None and tp_group.world_size > 1:
            self._group = tp_group.cpu_group
            self._root = tp_group.first_rank
            self.is_root = tp_group.is_first_rank
        self.num_syncs = 0

    def local(self) -> float:
        return self._source()

    def share(self, stamps: List[float]) -> List[float]:
        """[now, *stamps] as rank 0 sees them. A stamp of 0 stays missing
        (returned as None). Collective: every rank passes the same count."""
        self.num_syncs += 1
        if self.is_root:
            o = self.origin
            vals = [self._source() - o]
            vals += [v - o if v > 0.0 else math.nan for v in stamps]
        else:
            vals = [0.0] * (len(stamps) + 1)
        if self._group is not None:
            buf = torch.tensor(vals, dtype=torch.float64)
            torch.distributed.broadcast(buf, src=self._root, group=self._group)
            vals = buf.tolist()
        return [None if v != v else v for v in vals]

    def __call__(self) -> float:
        return self.share([])[0]


def _received(req: Req) -> float:
    ts = req.time_stats
    seen = ts.wait_queue_entry_time or ts.scheduler_recv_time
    created = ts.created_time
    if created > 0.0 and 0.0 <= seen - created < _MAX_INGRESS_S:
        return created
    return seen


def _internal(req: Req) -> bool:
    return is_health_check_generate_req(req) or req.rid.startswith(_WARMUP_RID)


def _eligible(req: Req) -> bool:
    # Grammar requests may pause: Ergo attaches a strict-thinking grammar to
    # every request, and its state advances only with that request's results.
    return (
        req.session is None
        and req.beam_group is None
        and req.custom_logit_processor is None
        and not req.return_logprob
        and not req.return_hidden_states
        and not req.return_sampling_mask
        and req.multimodal_inputs is None
        and req.input_embeds is None
        and not _internal(req)
    )


def _pausable(req: Req, gen: int) -> bool:
    # A committed first token has been streamed. A requested finish (an abort)
    # takes effect only when the request runs another step.
    return (
        gen >= 1
        and req.to_finish is None
        and req.discard_output_reason is None
        and getattr(req, _ELIGIBLE)
    )


def subset_batch(batch: ScheduleBatch, keep: List[int]) -> ScheduleBatch:
    """An independent batch over rows `keep` of `batch`."""
    sub = copy.copy(batch)
    spec = copy.copy(batch.spec_info)
    # prepare_for_decode rebuilds these; do not share the scratch buffers.
    spec.nxt_kv_lens_cpu = None
    spec.nxt_kv_lens_sum = None
    spec._prepare_batch_seq_lens_cpu_buf = None
    spec._prepare_cur_kv_lens_cpu_buf = None
    spec._prepare_nxt_kv_lens_cpu_buf = None
    spec._prepare_cur_kv_lens_gpu_buf = None
    spec._prepare_nxt_kv_lens_gpu_buf = None
    sub.spec_info = spec
    sub.reqs = list(batch.reqs)
    sub.decode_rows = None
    sub.launched_reqs = None
    sub.seq_lens_cpu = None
    sub.input_ids = None
    sub.filter_batch(keep_indices=keep)
    spec.future_indices = sub.req_pool_indices
    return sub


def _cached_prefix(req: Req, tree_cache) -> int:
    """Prompt tokens the cache will serve. `num_matched_prefix_tokens` misses
    device-resident full KV whose sliding window must come back from host;
    load-back still recovers everything up to `best_match_node`."""
    hit = req.num_matched_prefix_tokens
    best = req.best_match_node
    if (
        isinstance(best, int)
        and best != req.last_node
        and any(req.matched_window_host_hit_lengths.values())
    ):
        core = getattr(tree_cache, "tree_core", None)
        if (
            core is not None
            and getattr(tree_cache, "buffer_pipeline", None) is None
            and getattr(tree_cache, "linker", None) is None
        ):
            try:
                path = core.collect_path_info([best])[0]
            except (KeyError, ValueError, RuntimeError):
                return hit
            if path:
                hit = max(hit, path[-1].path_end)
    return hit


class DecodePauser:
    def __init__(
        self,
        controller: DecodePauseController,
        *,
        log: bool = True,
        clock: Optional[SharedClock] = None,
        disagg_decode: bool = False,
    ):
        self.ctl = controller
        # On a PD decode worker requests arrive with their KV and first token.
        # By default that token is streamed with the first decode output, so a
        # request must commit one decode step before it may pause.
        self._min_gen = 2 if disagg_decode else 1
        self._disagg_decode = disagg_decode
        self.log = log
        self._clock = clock
        self._exact = controller.exact and clock is not None
        self._reqs: Dict[int, Req] = {}  # engine handle of each track
        self._live: Dict[int, Track] = {}  # started and not yet finished
        self._pending: Dict[int, Track] = {}  # arrived and not yet started
        self._passes = deque()  # prefill passes launched, oldest first
        self._done_passes: List[PrefillPass] = []
        self._last_end = 0.0
        self._decoding = 0
        self._sub: Optional[ScheduleBatch] = None
        self._sub_key = None
        self._logged_first = False
        self._next_log = controller.params.log_every
        self._origin = time.monotonic()
        self.num_rebuilds = 0
        self._logged = None
        self._next_idle_log = 0
        self._bounds = (0, 0)

    @property
    def gates_admission(self) -> bool:
        return self.ctl.policy.gates_admission

    @property
    def num_paused(self) -> int:
        return self.ctl.num_paused

    def num_demoted(self, batch: ScheduleBatch) -> int:
        """Requests of `batch` the policy holds at low priority."""
        demoted = self.ctl.policy.demoted
        n = 0
        for r in batch.reqs:
            t = getattr(r, _ATTR, None)
            if t is not None and demoted(t):
                n += 1
        return n

    def _track(self, req: Req, arrived: Optional[float] = None) -> Track:
        t = getattr(req, _ATTR, None)
        if t is None:
            t = self.ctl.track(len(req.origin_input_ids), None, arrived)
            t.internal = _internal(req)
            self._reqs[t.seq] = req
            self._pending[t.seq] = t
            setattr(req, _ATTR, t)
            setattr(req, _ELIGIBLE, _eligible(req))
        return t

    def _start(self, t: Track, at=None, launched=None) -> None:
        req = self._reqs[t.seq]
        if not self._disagg_decode:
            # On PD decode each rank reads this from its own prefill peer.
            t.uncached = max(1, t.prompt_len - req.cached_tokens)
        self._pending.pop(t.seq, None)
        self._live[t.seq] = t
        self.ctl.start(t, at, launched)

    def _refresh(self, reqs: List[Req]) -> List[Track]:
        tracks = []
        for req in reqs:
            t = getattr(req, _ATTR, None) or self._track(req)
            gen = t.gen = len(req.output_ids)
            # A request still decoding with output committed generates more
            # than one token; one-token requests never count.
            if t.started is None and gen >= 1:
                self._start(t)
            t.pausable = gen >= self._min_gen and _pausable(req, gen)
            tracks.append(t)
        return tracks

    def observe(self, running: ScheduleBatch, waiting) -> None:
        """Once per scheduling step, after finished requests left `running`."""
        ctl = self.ctl
        ctl.tick()
        reqs = running.reqs
        fresh = []
        if self.gates_admission and len(waiting):
            fresh = [r for r in waiting if getattr(r, _ATTR, None) is None]
        starting = []
        if self._exact:
            for r in reqs:
                if r.output_ids:
                    t = getattr(r, _ATTR, None)
                    if t is None or t.started is None:
                        starting.append(r)
        ended = []
        handles = self._reqs
        if self._live:
            present = {id(r) for r in reqs}
            for seq in [s for s in self._live if id(handles[s]) not in present]:
                t = self._live[seq]
                if handles[seq].finished():
                    del self._live[seq]
                    ended.append(t)
                elif t.paused:
                    # Retracted or about to finish: it is no longer held back.
                    t.paused = False
                    t.pause_run_s = 0.0
        gone = []
        if self._pending:
            gone = [t for s, t in self._pending.items() if handles[s].finished()]
        ctl.ctx.waiting = len(waiting)

        if self._exact:
            self._observe_exact(fresh, starting, ended, gone)
        else:
            if fresh:
                ctl.sync_clock(force=True)
                for r in fresh:
                    self._arrive(self._track(r))
            for t in ended:
                self._end(t, None)
            for t in gone:
                self._gone(t)

        self._decoding = len(reqs)
        if not reqs:
            self._drop_sub()
            ctl.release_all(())
            if not len(waiting) and ctl.ctx.finished:
                # Keep the last logged bounds current for the end of a run.
                bounds = (round(ctl.max_paused_s), round(ctl.max_wait_s))
                if ctl.ctx.step >= self._next_idle_log or bounds != self._bounds:
                    self._next_idle_log = ctl.ctx.step + 500
                    self._bounds = bounds
                    self._log_summary()

    def _observe_exact(self, fresh, starting, ended, gone) -> None:
        ctl = self.ctl
        passes, self._done_passes = self._done_passes, []
        if not (fresh or starting or ended or passes or gone):
            return
        stamps = [_received(r) for r in fresh]
        for r in starting:
            ts = r.time_stats
            stamps += [_received(r), ts.forward_entry_time, self._first_token(ts)]
        stamps += [self._reqs[t.seq].time_stats.completion_time for t in ended]
        for t in gone:
            ts = self._reqs[t.seq].time_stats
            stamps += [ts.forward_entry_time, self._first_token(ts)]
            stamps.append(ts.completion_time)
        for d in passes:
            stamps += [d.begin, d.end]
        vals = self._clock.share(stamps)
        ctl.sync_clock(wall=vals[0])
        it = iter(vals[1:])
        for r in fresh:
            self._arrive(self._track(r, next(it)))
        starts = [(r, next(it), next(it), next(it)) for r in starting]
        ends = [(t, next(it)) for t in ended]
        drops = [(t, next(it), next(it), next(it)) for t in gone]
        for d in passes:
            d.begin, d.end = next(it), next(it)
            ctl.prefill_done(d if d.begin is not None and d.end is not None else None)
        for r, arrived, launched, at in starts:
            t = self._track(r, arrived)
            t.gen = len(r.output_ids)
            self._start(t, at, launched)
        for t, at in ends:
            self._end(t, at)
        for t, launched, at, end in drops:
            self._gone(t, launched, at, end)

    def _first_token(self, ts) -> float:
        if self._disagg_decode:
            return ts.decode_prebuilt_finish_time
        return ts.prefill_finished_time

    def _gone(self, t: Track, launched=None, at=None, end=None) -> None:
        req = self._reqs[t.seq]
        n = len(req.output_ids) if req.finished_len is None else req.finished_len
        t.gen = n
        if not self.gates_admission:
            del self._pending[t.seq]
            self._forget(t, req)
            return
        if n > 1:
            # Too short to be seen decoding: report its whole life at once.
            self._start(t, at, launched)
            del self._live[t.seq]
            self._end(t, end)
            return
        del self._pending[t.seq]
        if launched is not None:
            t.launched = launched
        if at is not None:
            t.admitted = at
        t.ended = self.ctl.ctx.now if end is None else end
        self.ctl.drop(t)
        self._forget(t, req)

    def _arrive(self, t: Track) -> None:
        self.ctl.arrive(t)

    def _end(self, t: Track, at: Optional[float]) -> None:
        req = self._reqs[t.seq]
        n = req.finished_len
        t.gen = len(req.output_ids) if n is None else n
        t.paused = False
        self.ctl.finish(t, at)
        self._forget(t, req)

    def _forget(self, t: Track, req: Req) -> None:
        del self._reqs[t.seq]
        setattr(req, _ATTR, None)
        if self.ctl.ctx.chunking is t:
            self.ctl.ctx.chunking = None

    def on_prefill(self, batch: ScheduleBatch) -> None:
        done, partial = [], []
        for r in batch.reqs:
            (partial if r is batch.chunked_req else done).append(self._track(r))
        tokens = batch.extend_num_tokens or 0
        context = 0
        if batch.prefix_lens and batch.extend_lens and tokens > 0:
            context = int(
                sum(p * e for p, e in zip(batch.prefix_lens, batch.extend_lens))
                / tokens
            )
        self.ctl.on_prefill(tokens, done, context, partial)
        if partial:
            r = batch.chunked_req
            self.ctl.ctx.chunk_left = max(
                0, len(r.full_untruncated_fill_ids) - (r.extend_end or 0)
            )
        else:
            self.ctl.ctx.chunk_left = 0
        if self._exact:
            self._passes.append(
                None
                if all(t.internal for t in done + partial)
                else PrefillPass(
                    tokens,
                    context,
                    len(batch.reqs),
                    self._decoding,
                    self._clock.local(),
                    0.0,
                )
            )

    def on_result(self, batch: ScheduleBatch) -> None:
        """A launched step's result has been processed."""
        if not self._exact:
            return
        if batch.forward_mode.is_extend() and self._passes:
            now = self._clock.local()
            d = self._passes.popleft()
            if d is not None:
                # Only an earlier prefill pass delays this one's start. A decode
                # result is often processed well inside the pass, so its time
                # says nothing about when the pass began.
                d.begin = max(d.begin, self._last_end)
                d.end = now
                self._done_passes.append(d)
            else:
                self.ctl.prefill_done()
            self._last_end = now

    def _nap_key(self, waiting, running):
        return (
            tuple(getattr(getattr(r, _ATTR, None), "seq", 0) for r in waiting),
            tuple(getattr(getattr(r, _ATTR, None), "seq", 0) for r in running.reqs),
        )

    def napping(self, waiting, running: ScheduleBatch) -> bool:
        """Whether the gate would hold every waiting request again."""
        ctl = self.ctl
        return (
            ctl._nap is not None
            and bool(running.reqs)
            and ctl.napping(self._nap_key(waiting, running))
        )

    def admission(
        self,
        waiting: List[Req],
        running: ScheduleBatch,
        tree_cache,
        matched: bool,
        prefilling: int = 0,
    ) -> Optional[List[Req]]:
        """The waiting requests allowed to prefill in this pass, or None."""
        if not self.gates_admission or not waiting:
            return None
        if not running.reqs and not self.ctl.policy.gates_idle:
            return None
        queued = []
        for i, req in enumerate(waiting):
            t = getattr(req, _ATTR, None)
            if t is None:
                # Queued after `observe`, e.g. out of the grammar queue.
                t = self._track(req)
                self._arrive(t)
            if t.started is None:
                seen = getattr(req, _MATCHED, None)
                if seen is None and i < _MATCH_LIMIT and not matched:
                    from sglang.srt.mem_cache.common import match_kv_cache

                    match_kv_cache(req, tree_cache)
                key = (req.num_matched_prefix_tokens, req.best_match_node)
                if (seen is None and i < _MATCH_LIMIT) or (
                    seen is not None and seen[0] != key
                ):
                    seen = (key, _cached_prefix(req, tree_cache))
                    setattr(req, _MATCHED, seen)
                hit = req.num_matched_prefix_tokens if seen is None else seen[1]
                t.uncached = max(1, t.prompt_len - hit)
            # A retracted request has already started; never hold it.
            t.pausable = getattr(req, _ELIGIBLE) and not req.retracted_stain
            queued.append(t)
        tracks = self._refresh(running.reqs)
        chosen = self.ctl.admit(queued, tracks, prefilling)
        if chosen is None:
            return None
        if not chosen and not prefilling:
            self.ctl.nap(self._nap_key(waiting, running))
        return [self._reqs[t.seq] for t in chosen]

    def prebuilt_admission(
        self, waiting: List[Req], running: ScheduleBatch
    ) -> Optional[List[Req]]:
        """PD decode: the transferred requests allowed to join now, or None."""
        if not self.gates_admission or not waiting:
            return None
        if not running.reqs and not self.ctl.policy.gates_idle:
            return None
        if self.napping(waiting, running):
            return []
        queued = []
        for req in waiting:
            t = getattr(req, _ATTR, None)
            if t is None:
                # Out of the grammar queue after `observe`.
                t = self._track(req)
                self._arrive(t)
            t.pausable = (
                getattr(req, _ELIGIBLE)
                and not req.retracted_stain
                and req.to_finish is None
                and len(req.output_ids) <= 1
            )
            queued.append(t)
        tracks = self._refresh(running.reqs)
        chosen = self.ctl.admit(queued, tracks, 0)
        if chosen is None:
            return None
        if not chosen:
            self.ctl.nap(self._nap_key(waiting, running))
        return [self._reqs[t.seq] for t in chosen]

    def on_prebuilt(self, running: ScheduleBatch) -> None:
        """PD decode: start the tracks of requests that just joined."""
        ctl = self.ctl
        if self._exact:
            starting = []
            for r in running.reqs:
                t = getattr(r, _ATTR, None)
                if r.output_ids and (t is None or t.started is None):
                    starting.append(r)
            if starting:
                self._observe_exact([], starting, [], [])
                if self.gates_admission:
                    for r in starting:
                        t = getattr(r, _ATTR)
                        ctl.max_wait_s = max(ctl.max_wait_s, t.started - t.arrived)
        elif self.gates_admission:
            for r in running.reqs:
                t = getattr(r, _ATTR, None)
                if t is not None and t.started is None and r.output_ids:
                    ctl.max_wait_s = max(ctl.max_wait_s, ctl.ctx.now - t.arrived)

    def _drop_sub(self) -> None:
        self._sub = None
        self._sub_key = None

    def release_all(self, batch: ScheduleBatch) -> None:
        self.ctl.release_all(
            t for t in (getattr(r, _ATTR, None) for r in batch.reqs) if t is not None
        )
        self._drop_sub()

    def select(self, batch: ScheduleBatch) -> ScheduleBatch:
        """The batch to launch for this decode step of `batch`."""
        reqs = batch.reqs
        tracks = self._refresh(reqs)
        if batch.return_logprob or batch.return_hidden_states:
            for t in tracks:
                t.pausable = False
        active = self.ctl.decide(tracks)
        self._maybe_log(len(reqs), len(active))
        if len(active) == len(reqs):
            self._drop_sub()
            return batch
        keep = [i for i, t in enumerate(tracks) if not t.paused]
        key = (id(batch), tuple((tracks[i].seq, reqs[i].kv.req_pool_idx) for i in keep))
        if key != self._sub_key:
            self._sub = subset_batch(batch, keep)
            self._sub_key = key
            self.num_rebuilds += 1
        return self._sub

    def _maybe_log(self, total: int, active: int) -> None:
        if not self.log:
            return
        if active < total and not self._logged_first:
            self._logged_first = True
            logger.info(
                "Ergo decode pause active: running %d of %d requests", active, total
            )
        every = self.ctl.params.log_every
        if every > 0 and self.ctl.ctx.step >= self._next_log:
            self._next_log = self.ctl.ctx.step + every
            self._log_summary()

    def _log_summary(self) -> None:
        if not self.log or self.ctl.params.log_every <= 0:
            return
        mark = (self.ctl.ctx.step, self.ctl.ctx.finished)
        if mark != self._logged:
            self._logged = mark
            logger.info(
                "Ergo decode pause: %s rebuilds=%d syncs=%d wall_s=%.1f",
                self.ctl.summary(),
                self.num_rebuilds,
                self._clock.num_syncs if self._clock is not None else 0,
                time.monotonic() - self._origin,
            )


def _dp_unsupported_reasons(s) -> List[str]:
    """Why attention DP cannot run one pauser per group here."""
    from sglang.srt.disaggregation.mode import DisaggregationMode
    from sglang.srt.runtime_context import get_exec, get_flags, get_parallel

    parallel = get_parallel()
    checks = (
        (not parallel.attn_dp_enabled, "MLP sync without attention DP"),
        # Aggregated DP may turn the launched decode batch into an extend batch.
        (
            s.disaggregation_mode != DisaggregationMode.DECODE,
            "attention DP outside a PD decode worker",
        ),
        (parallel.attn_cp_size != 1, "attention context parallelism"),
        (parallel.dcp_size != 1, "decode context parallelism"),
        (parallel.dwdp_size > 1, "DWDP"),
        (
            get_exec().moe.elastic_ep_backend is not None
            or get_flags().dp.use_world_group_for_gather,
            "elastic EP",
        ),
        (
            envs.SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION.get(),
            "DP prefill coordination",
        ),
        (envs.SGLANG_SCHEDULER_SKIP_ALL_GATHER.get(), "skipped scheduler all-gather"),
    )
    return [why for bad, why in checks if bad]


def _pause_group(s):
    """The ranks that schedule the same requests."""
    if s.require_mlp_sync and envs.SGLANG_OPT_ERGO_DECODE_PAUSE_DP.get():
        return s.dp_tp_group
    return s.tp_group


def unsupported_reasons(s) -> List[str]:
    from sglang.srt.disaggregation.mode import DisaggregationMode
    from sglang.srt.runtime_context import (
        get_disagg,
        get_exec,
        get_parallel,
        get_schedule,
    )
    from sglang.srt.speculative.ragged_verify import (
        RaggedVerifyMode,
        read_ragged_verify_mode,
    )

    worker = s.draft_worker
    per_group = s.require_mlp_sync and envs.SGLANG_OPT_ERGO_DECODE_PAUSE_DP.get()
    checks = (
        (not s.spec_algorithm.is_dspark(), "needs --speculative-algorithm DSPARK"),
        (not get_schedule().launches_before_result, "needs the overlap scheduler"),
        (get_parallel().pp_size != 1, "pipeline parallelism"),
        (s.require_mlp_sync and not per_group, "attention DP or MLP sync"),
        (s.is_mixed_chunk, "mixed chunked prefill"),
        (
            s.disaggregation_mode
            not in (DisaggregationMode.NULL, DisaggregationMode.DECODE),
            "PD prefill",
        ),
        (get_disagg().enable_pd_role_switch, "PD role switching"),
        (s.enable_hisparse, "HiSparse"),
        (s.enable_unified_memory, "unified memory"),
        (s.is_hybrid_ssm, "hybrid SSM models"),
        (s.enable_lora, "LoRA"),
        (s.dllm_config is not None, "diffusion LLM"),
        (s.uocr_runtime is not None, "Unlimited-OCR"),
        (s.enable_priority_preemption, "priority preemption"),
        (s.use_ngram_embedding, "ngram embedding"),
        (get_exec().overlap.enable_two_batch_overlap, "two-batch overlap"),
        (read_ragged_verify_mode() is not RaggedVerifyMode.STATIC, "ragged verify"),
        (
            s.future_map is None or getattr(s.future_map, "relay_bypass", False),
            "needs a FutureMap that stores every step",
        ),
        (getattr(worker, "_runtime", None) is not None, "megakernel DSpark runtime"),
        (
            getattr(worker, "_deferred_draft_kv", None) is not None,
            "deferred draft KV store",
        ),
    )
    if per_group:
        checks += tuple((True, why) for why in _dp_unsupported_reasons(s))
    return [why for bad, why in checks if bad]


def maybe_build_decode_pauser(s) -> Optional[DecodePauser]:
    text = envs.SGLANG_OPT_ERGO_DECODE_PAUSE.get().strip()
    if not text:
        return None
    reasons = unsupported_reasons(s)
    if reasons:
        raise ValueError(
            "SGLANG_OPT_ERGO_DECODE_PAUSE is not supported here: " + ", ".join(reasons)
        )
    group = _pause_group(s)
    clock = SharedClock(group)
    ctl = DecodePauseController.from_config(
        text, max_running=s.max_running_requests, wall_clock=clock
    )
    log = group.is_first_rank
    if log:
        logger.info("Ergo decode pause enabled: %s (clock=%s)", text, ctl.clock)
        if group is not s.tp_group:
            logger.info(
                "Ergo decode pause runs per attention-DP group (%d ranks)",
                group.world_size,
            )
    from sglang.srt.disaggregation.mode import DisaggregationMode

    disagg_decode = s.disaggregation_mode == DisaggregationMode.DECODE
    if disagg_decode:
        # A queued request's prefill is already done; admitting it costs about
        # one decode step.
        cost = ctl.ctx.cost
        cost.prefill_fixed = cost.step(1)
        cost.prefill_per_token = 0.0
        cost.attn = 0.0
    return DecodePauser(ctl, log=log, clock=clock, disagg_decode=disagg_decode)
