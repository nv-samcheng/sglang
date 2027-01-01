"""Scheduler side of the opt-in tail-budget admission gate (SGLANG_OPT_TAIL_BUDGET_GATE)."""

from __future__ import annotations

import logging
from typing import List, Optional

from sglang.srt.environ import envs
from sglang.srt.managers.schedule_policies import tail_budget_gate as core
from sglang.srt.managers.utils import is_health_check_generate_req

logger = logging.getLogger(__name__)

_ATTR = "_tail_gate_seq"
_SKIP = -1


def _one_token(req) -> bool:
    n = req.sampling_params.max_new_tokens
    return n is not None and n <= 1


def _eligible(req) -> bool:
    # One-token requests (probes, warmup) are neither held nor counted.
    return (
        not _one_token(req)
        and req.session is None
        and req.beam_group is None
        and req.input_embeds is None
        and req.multimodal_inputs is None
        and not is_health_check_generate_req(req)
    )


def _cached_prefix(req, tree_cache) -> int:
    """Prompt tokens the cache will serve. `num_matched_prefix_tokens` leaves
    out device-resident full KV whose sliding window is only in host memory,
    which load-back still recovers up to `best_match_node`."""
    hit = req.num_matched_prefix_tokens
    best = req.best_match_node
    if (
        isinstance(best, int)
        and best != req.last_node
        and any(req.matched_window_host_hit_lengths.values())
    ):
        tree_core = getattr(tree_cache, "tree_core", None)
        if tree_core is not None and getattr(tree_cache, "buffer_pipeline", None) is None:
            try:
                path = tree_core.collect_path_info([best])[0]
            except (KeyError, ValueError, RuntimeError):
                return hit
            if path:
                hit = max(hit, path[-1].path_end)
    return hit


class TailGateHook:
    def __init__(self, gate: core.TailBudgetGate, clock: core.SharedClock, log: bool):
        self.gate = gate
        self.clock = clock
        self.log = log
        self.seq = 0
        # (key, req, steps waited) of requests whose last chunk is unsettled.
        self.pending = []
        self.probe = None  # (req, launch time, estimate) of a lone prefill
        self.candidates: Optional[list] = None
        self.next_log = gate.cfg.log_every

    def _key(self, req, s, now):
        key = getattr(req, _ATTR, None)
        if key is None:
            if not _eligible(req) or req.retracted_stain:
                setattr(req, _ATTR, _SKIP)
                return _SKIP
            s.schedule_planner._match_for_ranking(req)
            total = len(req.origin_input_ids)
            ctx = min(total, _cached_prefix(req, s.tree_cache))
            self.seq += 1
            key = self.seq
            self.gate.arrive(key, now, max(1, total - ctx), ctx)
            setattr(req, _ATTR, key)
        return key

    def _settle(self, now):
        # Under overlap the clock read right after a launch predates the end
        # of that prefill, so wait until its first token is committed.
        gate = self.gate
        keep = []
        for key, req, age in self.pending:
            if req.output_ids or req.finished() or req.retracted_stain or age > 8:
                gate.done(key, now)
            else:
                keep.append((key, req, age + 1))
        settled = len(keep) < len(self.pending)
        self.pending = keep
        if self.probe is not None:
            req, at, est = self.probe
            if req.output_ids:
                gate.observe(est, now - at)
                self.probe = None
            elif req.finished():
                self.probe = None
        if settled and self.log and self.next_log and gate.finished >= self.next_log:
            self.next_log = gate.finished + gate.cfg.log_every
            logger.info("Tail-budget gate: %s", gate.summary())

    def live(self, waiting_queue):
        """This step's candidates that are still queued."""
        return [r for r in self.candidates if r in waiting_queue]

    def decide(self, s, running_batch, defer: bool) -> bool:
        """Whether to skip prefill in this step. Sets `candidates` otherwise."""
        self.candidates = None
        now = self.clock.now
        gate = self.gate
        if self.pending or self.probe is not None:
            self._settle(now)
        if s.grammar_manager.has_waiting_grammars():
            for req in s.grammar_manager.get_ready_grammar_requests():
                s._add_request_to_queue(req)
        chunked = s.chunked_req
        waiting = s.waiting_queue
        if not len(waiting) and chunked is None:
            if len(gate.state) > len(self.pending):
                self._drop_gone(())
            return defer
        keys = []
        by_key = {}
        free_pass = []
        for req in waiting:
            key = self._key(req, s, now)
            if key == _SKIP or req.retracted_stain or key not in gate.state:
                free_pass.append(req)
            else:
                keys.append(key)
                by_key[key] = req
        ch = None
        ch_key = _SKIP
        if chunked is not None:
            ch_key = getattr(chunked, _ATTR, _SKIP)
            done = chunked.prefix_len
            rem = len(chunked.origin_input_ids) + len(chunked.output_ids) - done
            ch = (ch_key, max(1, rem), done)
        tracked = len(keys) + len(self.pending) + (1 if ch_key in gate.state else 0)
        if len(gate.state) > tracked:
            self._drop_gone(set(by_key) | {ch_key})
        batch = running_batch.batch_size()
        if batch == 0 or running_batch.is_prefill_only:
            return defer
        decoders = batch
        for req in running_batch.reqs:
            if _one_token(req):
                decoders -= 1
        if decoders == 0:
            return defer
        pauser = getattr(s, "decode_pauser", None)
        if pauser is not None:
            # Demoted decoders yield to newcomers, so they take no room here.
            decoders = max(0, decoders - pauser.num_demoted(running_batch))
        slots = s.get_num_allocatable_reqs(batch, running_batch=running_batch)
        if chunked is not None:
            slots -= 1
        run_chunk, chosen = gate.plan(now, decoders, keys, ch, not defer, slots)
        cands: List = (free_pass if not defer else []) + [by_key[k] for k in chosen]
        if chunked is not None and not run_chunk:
            return True
        if chunked is None and not cands:
            # With no free slot the stock path records that the batch is full.
            return defer or slots > 0
        self.candidates = cands
        return False

    def _drop_gone(self, alive):
        keep = {p[0] for p in self.pending}
        for key in [k for k in self.gate.state if k not in alive and k not in keep]:
            self.gate.drop(key)

    def on_prefill(self, batch) -> None:
        self.candidates = None
        self.probe = None
        for req in batch.reqs:
            if req is batch.chunked_req:
                continue
            key = getattr(req, _ATTR, _SKIP)
            if key == _SKIP:
                continue
            g = self.gate.get(key)
            if g is not None and len(batch.reqs) == 1 and g.work <= self.gate.cfg.chunk:
                self.probe = (req, self.clock.now, g.est)
            self.pending.append((key, req, 0))
            setattr(req, _ATTR, _SKIP)


def maybe_build_tail_gate(s) -> Optional[TailGateHook]:
    text = envs.SGLANG_OPT_TAIL_BUDGET_GATE.get().strip()
    if not text:
        return None
    from sglang.srt.disaggregation.mode import DisaggregationMode
    from sglang.srt.runtime_context import get_parallel, get_schedule

    par = get_parallel()
    bad = [
        why
        for cond, why in (
            (par.pp_size != 1, "pipeline parallelism"),
            (par.attn_dp_enabled or s.require_mlp_sync, "attention DP or MLP sync"),
            (s.disaggregation_mode != DisaggregationMode.NULL, "PD disaggregation"),
            (s.is_mixed_chunk, "mixed chunked prefill"),
            (s.prefill_delayer is not None, "prefill delayer"),
            (s.dllm_config is not None, "diffusion LLM"),
            (s.enable_priority_preemption, "priority preemption"),
            (s.recv_skipper is not None, "scheduler recv interval"),
            (s.uocr_runtime is not None, "Unlimited-OCR"),
            (s.tree_cache.disable, "disabled prefix cache"),
        )
        if cond
    ]
    if bad:
        raise ValueError(
            "SGLANG_OPT_TAIL_BUDGET_GATE is not supported here: " + ", ".join(bad)
        )
    cfg = core.GateConfig.parse(text)
    if s.chunked_prefill_size:
        cfg.chunk = s.chunked_prefill_size
    if get_schedule().prefill_max_requests:
        cfg.max_batch = get_schedule().prefill_max_requests
    core.CLOCK = core.SharedClock()
    log = s.tp_group.is_first_rank
    if log:
        logger.info("Tail-budget gate enabled: %s", cfg)
    return TailGateHook(core.TailBudgetGate(cfg), core.CLOCK, log)
