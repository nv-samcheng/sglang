"""Scheduler side of fused prefill + DSpark verify (SGLANG_OPT_ERGO_FUSED_VERIFY).

When the scheduler picks a prefill batch while requests are decoding, the
decode batch is prepared too and both launch as one step: the decode step's
target verify rides inside the prefill forward. Each batch keeps its own
launch bookkeeping, relay and result processing, so every generated token
after the first still comes from a counted verify call.
"""

from __future__ import annotations

import bisect
import json
import logging
import time
from collections import deque
from typing import Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_utils import fused_verify as fv
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)

_MODES = ("on", "check", "lean", "checklean")


def _unsupported(s) -> Optional[str]:
    from sglang.srt.layers.attention.trtllm_mha_backend import TRTLLMHAAttnBackend
    from sglang.srt.mem_cache.kv.alloc.forward_steps import forward_steps_of
    from sglang.srt.model_executor.runner.eager_runner import EagerRunner
    from sglang.srt.speculative.dspark_components.dspark_worker_v2 import (
        DSparkWorkerV2,
    )

    w = s.model_worker
    if not isinstance(w, DSparkWorkerV2) or not w._hosts_draft:
        return "needs DSpark"
    if w._verify_planner.mode_value != "static":
        return "needs SGLANG_RAGGED_VERIFY_MODE=static"
    if w._runtime is not None or w._verify_epilogue is not None:
        return "verify epilogue or bound runtime"
    if w._verify_inputs_ready is not None:
        return "early verify metadata"
    p = get_parallel()
    if s.require_mlp_sync or p.pp_size > 1 or p.attn_cp_size > 1 or p.attn_dcp_size > 1:
        return "needs plain TP (--disable-attn-tp-gather)"
    if (
        s.enable_unified_memory
        or s.enable_hisparse
        or s.enable_lora
        or s.is_mixed_chunk
        or s.dllm_config is not None
        or s.uocr_runtime is not None
        or s.scripted_scheduler_hook is not None
        or s._confidence_budget_prepare is not None
        or s.enable_unified_cache_external_linker
        or s.enable_async_d2h_copy
        or forward_steps_of(s.token_to_kv_pool_allocator) is not None
        or envs.SGLANG_TEST_RETRACT.get()
    ):
        return "unsupported scheduler feature"
    r = s.tp_worker.model_runner
    if type(r.model).__name__ != "ErgoForCausalLM":
        return "needs the Ergo model"
    b = r.attn_backend
    if type(b) is not TRTLLMHAAttnBackend or b.is_xqa_impl or b.is_nvfp4_kvcache:
        return "needs trtllm_mha on SM100"
    if r.runner_ids.is_translating:
        return "translating KV ids"
    g = r.decode_cuda_graph_runner
    if g is None or g.ragged_verify_mode or g.attn_backend is not b:
        return "needs static verify graphs"
    if g.captured_req_width != w.verify_num_draft_tokens:
        return "verify graph width"
    if g.max_bs * g.captured_req_width > fv.HEADROOM_ROWS:
        return f"more than {fv.HEADROOM_ROWS} verify rows"
    pg = r.prefill_cuda_graph_runner
    if pg is not None and not isinstance(pg, EagerRunner):
        if not pg._is_breakable_backend or pg.use_captured_attn_metadata:
            return "needs breakable prefill graphs"
        if pg.enable_cp_bcg_capture or pg._rank_barrier_shapes:
            return "unsupported prefill graph"
    lp = r.model.logits_processor
    if lp.sharded_verify or lp.defer_verify_gather or lp.verify_lm_head is not None:
        return "unsupported verify logits path"
    if r.watermark is not None or r.capture_tail_hooks or r.capture_head_hooks:
        return "watermark or graph hooks"
    return None


class _StepTrace:
    """Per-step GPU and host timings, written without blocking the loop."""

    def __init__(self, path: str, stream):
        self.f = open(path, "a", buffering=1)
        self.stream = stream
        self.base = self._event()
        self.pending = deque()

    def _event(self):
        e = torch.cuda.Event(enable_timing=True)
        e.record(self.stream)
        return e

    def begin(self, rec: dict):
        rec["t"] = time.time()
        return rec, self._event(), time.perf_counter()

    def end(self, h):
        rec, e0, t0 = h
        rec["cpu_ms"] = round((time.perf_counter() - t0) * 1e3, 3)
        self.pending.append((rec, e0, self._event()))
        self.drain()

    def drain(self, block=False):
        while self.pending:
            rec, e0, e1 = self.pending[0]
            if block:
                e1.synchronize()
            elif not e1.query():
                return
            self.pending.popleft()
            rec["g0"] = round(self.base.elapsed_time(e0), 3)
            rec["g1"] = round(self.base.elapsed_time(e1), 3)
            self.f.write(json.dumps(rec) + "\n")


class FusedVerifyScheduler:
    def __init__(self, scheduler):
        from sglang.srt.model_executor.runner.eager_runner import EagerRunner

        self.s = scheduler
        r = scheduler.tp_worker.model_runner
        self.runner = r
        g = r.decode_cuda_graph_runner
        self.buckets = sorted(g.capture_bs)
        self.width = g.captured_req_width
        if g.disable_padding:
            raise ValueError("SGLANG_OPT_ERGO_FUSED_VERIFY needs padded verify graphs")
        pg = r.prefill_cuda_graph_runner
        self.graph_max = (
            0 if pg is None or isinstance(pg, EagerRunner) else pg.max_num_tokens
        )
        self.min_tokens = envs.SGLANG_ERGO_FUSED_VERIFY_MIN_TOKENS.get()
        self.min_bs = max(1, envs.SGLANG_ERGO_FUSED_VERIFY_MIN_BS.get())
        self.eager = envs.SGLANG_ERGO_FUSED_VERIFY_EAGER.get()
        self.rid_mode = envs.SGLANG_ERGO_FUSED_VERIFY_RID_MODE.get()
        self.rank0 = get_parallel().tp_rank == 0
        path = envs.SGLANG_ERGO_FUSED_VERIFY_TRACE.get()
        self.trace = (
            _StepTrace(path, scheduler.forward_stream) if path and self.rank0 else None
        )
        self.nested_ctx = scheduler.device_module.stream(scheduler.forward_stream)
        self.sched_ctx = scheduler.device_module.stream(scheduler.schedule_stream)
        self.fused = self.skipped = 0
        self.why = ""
        # Two launches per iteration: keep each one's tensors for two iterations.
        scheduler.batch_record_buf = [None] * 4
        scheduler.batch_record_ct = 0
        if self.rank0:
            logger.info(
                "Fused prefill + verify on: min tokens %d, min bs %d, eager %s, "
                "graph max %d, verify bs <= %d",
                self.min_tokens,
                self.min_bs,
                self.eager,
                self.graph_max,
                self.buckets[-1],
            )

    @classmethod
    def maybe_create(cls, scheduler) -> Optional["FusedVerifyScheduler"]:
        if not fv.ENABLED:
            return None
        why = _unsupported(scheduler)
        if why is not None:
            raise ValueError(f"SGLANG_OPT_ERGO_FUSED_VERIFY: {why}")
        return cls(scheduler)

    def _mode(self, batch) -> str:
        if not self.rid_mode:
            return "on"
        rid = batch.reqs[0].rid
        if isinstance(rid, str) and rid.startswith("fv-"):
            return rid.split("-", 2)[1]
        return "off"

    @staticmethod
    def _plain(batch) -> bool:
        if batch.return_logprob or batch.return_hidden_states or batch.is_prefill_only:
            return False
        for req in batch.reqs:
            # Grammar requests fuse: Ergo gives every request a strict-thinking
            # grammar, and each half samples through its own stock path.
            if req.custom_logit_processor is not None:
                return False
            if req.beam_group is not None or req.rid.startswith("HEALTH_CHECK"):
                return False
        return True

    def _skip(self, why: str):
        self.why = why
        return None

    def _plan(self, batch, running):
        """The prepared decode batch to pair with prefill `batch`, or None."""
        from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2

        s = self.s
        if running.is_empty() or running is batch:
            return self._skip("idle")
        if (
            batch.forward_mode != ForwardMode.EXTEND
            or batch.decoding_reqs is not None
            or batch.input_embeds is not None
            or batch.replace_embeds is not None
            or batch.prefill_input_ids_cpu is None
        ):
            return self._skip("batch")
        if not isinstance(running.spec_info, DFlashDraftInputV2):
            return self._skip("spec:" + type(running.spec_info).__name__)
        n = batch.extend_num_tokens or 0
        bs = running.batch_size()
        if n < self.min_tokens or bs < self.min_bs or bs > self.buckets[-1]:
            return self._skip("size")
        rows = self.buckets[bisect.bisect_left(self.buckets, bs)] * self.width
        if n <= self.graph_max < n + rows:
            return self._skip("edge")  # would push a graph pass onto the eager path
        if n > self.graph_max and not self.eager:
            return self._skip("eager")
        if not (self._plain(batch) and self._plain(running)):
            return self._skip("plain")
        if not running.check_decode_mem():
            return self._skip("mem")  # leave retraction to a plain decode step
        dec = s.update_running_batch(running)
        if dec is None or dec.is_empty():
            return self._skip("empty")
        dec = s.ngram_embedding_manager.prepare_for_forward(
            dec, chunked_req=s.chunked_req
        )
        return dec

    def _project(self, hidden):
        from sglang.srt.configs.model_execution import draft_model_scope

        w = self.s.model_worker
        model = w._verify_executor.kv_injector.draft_model
        with w._draft_context(), draft_model_scope(), torch.no_grad():
            return model.project_target_hidden(hidden)

    def _run_nested(self, batch):
        s = self.s
        outer = s.forward_stream_ctx
        s.forward_stream_ctx = self.nested_ctx
        try:
            with self.sched_ctx:
                return s.run_batch(batch)
        finally:
            s.forward_stream_ctx = outer

    def launch(self, batch, running):
        """Launch `batch`; returns [(batch, result), ...] in launch order."""
        s = self.s
        is_prefill = batch.forward_mode.is_extend()
        mode = self._mode(batch) if is_prefill else None
        dec = None
        fuse = is_prefill and mode in _MODES
        if fuse:
            dec = self._plan(batch, running)
            if dec is None and not running.is_empty():
                self.skipped += 1
                if self.rank0 and self.skipped <= 5:
                    logger.info(
                        "Fused prefill + verify skipped (%s): %s prefill rows, bs %d",
                        self.why,
                        batch.extend_num_tokens,
                        running.batch_size(),
                    )
        h = None
        if self.trace is not None:
            rec = {"k": "F" if dec is not None else ("P" if is_prefill else "D")}
            if is_prefill:
                rec.update(
                    n=batch.extend_num_tokens,
                    ns=len(batch.reqs),
                    ctx=sum(batch.prefix_lens or ()),
                    rb=running.batch_size(),
                    rid=batch.reqs[0].rid,
                    mode=mode,
                )
                if dec is None and fuse:
                    rec["why"] = self.why
            else:
                rec["b"] = len(batch.reqs)
            h = self.trace.begin(rec)
        if dec is None:
            res = s.run_batch(batch)
            if h is not None:
                h[0]["g"] = bool(res.can_run_cuda_graph)
                self.trace.end(h)
            return [(batch, res)]

        fp = fv.FusedVerifyPass(
            lambda: self._run_nested(batch),
            check=mode in ("check", "checklean"),
            lean=fv.LEAN or mode in ("lean", "checklean"),
        )
        if fp.check:
            ex = s.model_worker._verify_executor
            if ex.kv_injector is not None and hasattr(
                ex.kv_injector.draft_model, "project_target_hidden"
            ):
                fp.project = self._project
        with fv.paired(fp):
            dres = s.run_batch(dec)
        if fp.prefill_result is None:
            raise RuntimeError("Fused verify step never reached its verify forward.")
        # The prefill's early read-done mark precedes the verify commit.
        self.runner.shared_read_done_event = None
        self.fused += 1
        if self.rank0 and (self.fused == 1 or self.fused % 1000 == 0):
            logger.info(
                "Fused prefill + verify: %d fused, %d skipped (last: %d prefill rows, "
                "%d verify rows, bucket %d)",
                self.fused,
                self.skipped,
                fp.prefill_rows,
                fp.real_rows,
                fp.bucket,
            )
        if h is not None:
            h[0].update(
                b=len(dec.reqs),
                g=fp.graph,
                bucket=fp.bucket,
                rows=fp.rows,
                calls=fp.attn_calls,
                attn_cpu_ms=round(fp.attn_cpu * 1e3, 3),
            )
            if fp.lean is not None:
                h[0]["lean"] = True
            if fp.fallback:
                h[0]["fallback"] = True
            if fp.report:
                h[0]["check"] = fp.report
            self.trace.end(h)
        elif fp.report and self.rank0:
            logger.info("Fused verify check: %s", json.dumps(fp.report))
        return [(dec, dres), (batch, fp.prefill_result)]

    def idle(self):
        if self.trace is not None:
            self.trace.drain(block=True)
