"""Keep FlashInfer autotuning finite once its shared profiling pool is unusable.

SGLANG_OPT_ERGO_MOE_TUNE_ONCE=1 (default off).

FlashInfer 0.7.7 captures every profiling graph into one bare graph pool handle per
device. Once an allocation made inside that pool outlives its graph, each later
capture fails PyTorch's `use_count > 0` assert. Stock then disqualifies every
candidate, caches nothing and serves the fallback tactic, and it repeats the whole
search on every later call of the same op. Each failed candidate also keeps its L2
flush buffer alive in a reference cycle, which exhausts memory while cyclic GC is
paused during CUDA graph capture.

This module leaves the outcome of that search unchanged:
- The process tunes into a new, empty store, so the search order is the one of a
  cold start whatever an earlier process left in the cache directory.
- The first candidate of every FP4 MoE bucket is profiled by the stock code. When a
  candidate fails with that assert on some rank of the tuning group, the remaining
  candidates of the bucket are disqualified without being run, as the stock code
  would disqualify them. Every other op profiles all of its candidates.
- The frames of a profile that failed this way, or failed while cyclic GC is paused,
  are released at once.
- Every tactic served is logged once per op and shape.
"""

import gc
import logging
import os
import time
import traceback
import uuid

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("SGLANG_OPT_ERGO_MOE_TUNE_ONCE", "0").lower() in ("1", "true")
_DEAD_POOL = "use_count > 0 INTERNAL ASSERT FAILED"
_INF = float("inf")
_SHORTENED_OPS = ("flashinfer::trtllm_fp4_block_scale_moe",)
_MAX_SERVED_LOG = 4096
_RUN_ID = uuid.uuid4().hex[:12]

_state = {
    "installed": False,
    "call": None,  # record of the tuning call in progress
    "served": set(),
    "calls": {},
    "totals": {},
    "dead_seen": False,
}
# Optional observer for diagnostics; never set in serving builds.
observer = None


def fresh_root(root):
    """A store no earlier process wrote to."""
    return root.with_name(f"{root.name}-fresh-{_RUN_ID}")


def _any_rank(flag, group):
    import torch
    import torch.distributed as dist
    from torch.distributed.distributed_c10d import _get_object_coll_device

    t = torch.tensor(
        [int(flag)], dtype=torch.int32, device=_get_object_coll_device(group)
    )
    dist.all_reduce(t, op=dist.ReduceOp.MAX, group=group)
    return bool(t.item())


def _release(exc):
    """Drop the locals of the frames a failed profile's traceback keeps alive."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        traceback.clear_frames(exc.__traceback__)
        exc = exc.__cause__ or exc.__context__


def _shape(inputs):
    return tuple(tuple(t.shape) for t in inputs if hasattr(t, "shape"))


def install():
    if not ENABLED or _state["installed"]:
        return
    _state["installed"] = True
    import flashinfer.autotuner.autotuner as at

    tuner_cls = at.AutoTuner
    choose = tuner_cls.choose_one
    profile = tuner_cls._profile_single_kernel
    to_json = at._tactic_to_json

    def _profile(
        self, runner, inputs, tactic, tuning_config, input_tensor_batches=None, **kw
    ):
        call = _state["call"]
        group = at.get_autotune_process_group()
        if (
            call is None
            or group is None
            or input_tensor_batches is None
            or not tuning_config.use_cuda_graph
        ):
            return profile(
                self,
                runner,
                inputs,
                tactic,
                tuning_config,
                input_tensor_batches=input_tensor_batches,
                **kw,
            )
        b = call["bucket"]
        if b is None or b["batches"] is not input_tensor_batches:
            # choose_one builds one batch list per bucket.
            b = call["bucket"] = {
                "batches": input_tensor_batches,
                "shape": _shape(inputs),
                "n": 0,
                "ok": 0,
                "dead": 0,
                "skipped": 0,
                "skip": False,
                "best": None,
                "err": {},
            }
            call["buckets"].append(b)
        b["n"] += 1
        if b["skip"]:
            b["skipped"] += 1
            return _INF
        exc = None
        dead = False
        try:
            value = profile(
                self,
                runner,
                inputs,
                tactic,
                tuning_config,
                input_tensor_batches=input_tensor_batches,
                **kw,
            )
        except Exception as e:
            value = _INF
            msg = str(e)
            dead = _DEAD_POOL in msg
            key = (type(e).__name__ + ": " + msg.strip().split("\n")[0])[:160]
            b["err"][key] = b["err"].get(key, 0) + 1
            if dead or not gc.isenabled():
                _release(e)
            exc = e
        if value < _INF:
            b["ok"] += 1
            if b["best"] is None or value < b["best"][0]:
                b["best"] = (value, tactic)
            if observer is not None:
                observer.profiled(call, b, runner, tactic, value, None)
            return value
        if observer is not None:
            observer.profiled(call, b, runner, tactic, value, exc)
        # Every rank of the group sees the failure, so every rank gets here.
        if _any_rank(dead, group):
            b["dead"] += 1
            if not _state["dead_seen"]:
                _state["dead_seen"] = True
                logger.warning(
                    "FlashInfer autotune: the shared profiling pool is unusable "
                    "(%s, %s, candidate %d); later candidates are disqualified",
                    call["op"],
                    b["shape"],
                    b["n"],
                )
            if call["op"] in _SHORTENED_OPS and not call["full"]:
                b["skip"] = True
        if exc is not None:
            try:
                raise exc
            finally:
                exc = None
        return value

    def _choose(self, custom_op, runners, tuning_config, inputs, **kw):
        if not self.is_tuning_mode:
            r = choose(self, custom_op, runners, tuning_config, inputs, **kw)
            served = _state["served"]
            if len(served) < _MAX_SERVED_LOG:
                key = (custom_op, _shape(inputs))
                if key not in served:
                    served.add(key)
                    logger.info(
                        "FlashInfer served tactic: %s %s -> %s %s",
                        custom_op,
                        key[1],
                        type(r[0]).__name__,
                        to_json(r[1]),
                    )
            return r
        index = _state["calls"].get(custom_op, 0)
        _state["calls"][custom_op] = index + 1
        call = {
            "op": custom_op,
            "index": index,
            "bucket": None,
            "buckets": [],
            "full": observer is not None and observer.full(custom_op, index),
        }
        outer, _state["call"] = _state["call"], call
        t0 = time.time()
        try:
            r = choose(self, custom_op, runners, tuning_config, inputs, **kw)
        finally:
            _state["call"] = outer
        tot = _state["totals"].setdefault(
            custom_op, {"calls": 0, "buckets": 0, "won": 0, "dead": 0, "skipped": 0}
        )
        tot["calls"] += 1
        for b in call["buckets"]:
            b["batches"] = None
            tot["buckets"] += 1
            tot["won"] += b["ok"] > 0
            tot["dead"] += b["ok"] == 0 and b["dead"] > 0
            tot["skipped"] += b["skipped"]
            if b["ok"] or not b["skip"] or len(b["err"]) > 1:
                logger.info(
                    "FlashInfer tuned bucket: %s call %d %s: %d candidates, %d ok, "
                    "%d failed on the dead pool, %d skipped, best %s, errors %s",
                    custom_op,
                    index,
                    b["shape"],
                    b["n"],
                    b["ok"],
                    b["dead"],
                    b["skipped"],
                    None if b["best"] is None else to_json(b["best"][1]),
                    dict(sorted(b["err"].items(), key=lambda x: -x[1])[:3]),
                )
        call["bucket"] = None
        if observer is not None:
            observer.chosen(self, call, runners, tuning_config, inputs, r, t0)
        return r

    tuner_cls.choose_one = _choose
    tuner_cls._profile_single_kernel = _profile
    logger.info("FlashInfer autotune: dead profiling pool handling on")


def report():
    """Log what the tuning passes so far did."""
    if ENABLED and _state["totals"]:
        logger.info("FlashInfer autotune totals: %s", _state["totals"])
        if observer is not None:
            observer.report(_state["totals"])
