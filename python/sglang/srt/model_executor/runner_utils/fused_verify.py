"""Fused prefill + target verify forward (SGLANG_OPT_ERGO_FUSED_VERIFY).

The scheduler keeps a prefill batch and a decode batch apart. When it pairs
them, the decode step runs its draft as usual and, where it would launch the
target verify forward, launches the prefill forward instead with the verify
rows appended after the prefill rows:

    [ prefill rows (n) | verify rows (m) | graph padding ]

Projections, norms and experts run once over all rows, on the prefill path.
Attention runs per segment: the prefill rows through the prefill batch's own
metadata and kernels, the verify rows through the metadata and kernels of the
captured verify graph of the same bucket. Each segment's logits come from its
own logits-processor call.

Keep module-level imports light: RadixAttention imports this module.
"""

from __future__ import annotations

import copy
import logging
import time
from contextlib import contextmanager
from typing import Any, Callable, Optional

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

ENABLED = envs.SGLANG_OPT_ERGO_FUSED_VERIFY.get()
# Verify rows a fused pass may add beyond the largest prefill pass.
HEADROOM_ROWS = 1024 if ENABLED else 0
LEAN = ENABLED and envs.SGLANG_ERGO_FUSED_VERIFY_LEAN.get()


class FusedVerifyPass:
    """One paired step, from the scheduler's launch to the verify result."""

    def __init__(
        self, run_prefill: Callable[[], Any], check: bool = False, lean: bool = LEAN
    ):
        self.run_prefill = run_prefill
        self.check = check
        self.want_lean = lean
        self.lean = None
        self.prefill_result = None
        self.runner = None
        self.verify_batch = None  # live verify ForwardBatch
        self.attn_batch = None  # padded stand-in the verify attention reads
        self.metadata = None
        self.backend = None
        self.input_ids = None
        self.positions = None
        self.real_rows = 0
        self.rows = 0
        self.prefill_rows = 0
        self.bucket = 0
        self.graph = False
        self.fallback = False
        self.hidden = None
        self.aux = None
        self.attn_calls = 0
        self.attn_cpu = 0.0
        self.report: dict = {}
        self.ref_verify = None
        self.ref_prefill = None
        self.alt_verify = None
        self.kernels: dict = {}
        self.locs = None
        self.project = None


# Paired step in flight on this thread.
current: Optional[FusedVerifyPass] = None
# The same pass while the target prefill forward that carries it runs.
active: Optional[FusedVerifyPass] = None


# Diagnostic only: extra bucket rows for a stock prefill control.
_skew = 0


def extra_rows() -> int:
    return (active.rows if active is not None else 0) + _skew


@contextmanager
def paired(fp: FusedVerifyPass):
    global current
    assert current is None
    current = fp
    try:
        yield fp
    finally:
        current = None


@contextmanager
def carrying(fp: FusedVerifyPass):
    global active
    assert active is None
    active = fp
    try:
        yield fp
    finally:
        active = None


def _rows(x, lo: int, hi: int):
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        return x[lo:hi]
    return [t[lo:hi] for t in x]


def prepare(fp: FusedVerifyPass, runner, verify_batch) -> None:
    """Fill the verify graph's attention metadata for this step, right after
    the decode graph runner's load_batch and before anything else refills the
    shared input buffers."""
    graph = runner.decode_cuda_graph_runner
    backend = graph.attn_backend
    bs, width = graph.bs, graph.captured_req_width
    rows = bs * width
    bufs = graph.buffers
    store = getattr(runner, "_fused_verify_store", None)
    if store is None:
        cap = graph.max_bs * width
        store = runner._fused_verify_store = {
            "input_ids": bufs.input_ids.new_zeros(cap),
            "positions": bufs.positions.new_zeros(cap),
            "out_cache_loc": bufs.out_cache_loc.new_zeros(cap),
        }
    ids, pos, loc = (
        store[k][:rows] for k in ("input_ids", "positions", "out_cache_loc")
    )
    real = graph.raw_num_token
    ids[:real].copy_(verify_batch.input_ids)
    pos[:real].copy_(verify_batch.positions)
    loc[:real].copy_(verify_batch.out_cache_loc)
    if rows > real:
        ids[real:].zero_()
        pos[real:].zero_()
        loc[real:].zero_()

    attn_batch = copy.copy(verify_batch)
    attn_batch.batch_size = bs
    attn_batch.input_ids = ids
    attn_batch.positions = pos
    attn_batch.req_pool_indices = bufs.req_pool_indices[:bs]
    attn_batch.seq_lens = bufs.seq_lens[:bs]
    attn_batch.out_cache_loc = loc
    attn_batch.out_cache_loc_is_physical = True
    attn_batch._attn_output = None
    # The in-graph half of the captured verify's metadata prep.
    backend.init_forward_metadata_in_graph(attn_batch)
    fp.metadata = backend.forward_metadata
    attn_batch.req_pool_indices = verify_batch.req_pool_indices
    attn_batch.seq_lens = verify_batch.seq_lens

    fp.runner, fp.backend = runner, backend
    fp.verify_batch, fp.attn_batch = verify_batch, attn_batch
    fp.input_ids, fp.positions = ids, pos
    fp.real_rows, fp.rows = real, rows
    if fp.want_lean:
        from sglang.srt.model_executor.runner_utils.fused_verify_lean import lean_pass

        fp.lean = lean_pass(fp)


def load_graph_inputs(fp: FusedVerifyPass, registry, prefill_rows: int, bucket: int):
    """Append the verify inputs to a prefill graph's static buffers."""
    fp.prefill_rows, fp.bucket, fp.graph = prefill_rows, bucket, True
    fp.locs = None
    if fp.lean is not None:
        fp.lean.bound = False
    end = prefill_rows + fp.rows
    registry.get_slot("input_ids").buffer[prefill_rows:end].copy_(fp.input_ids)
    registry.get_slot("positions").buffer[prefill_rows:end].copy_(fp.positions)
    if registry.has_slot("num_token_non_padded"):
        registry.get_slot("num_token_non_padded").buffer.fill_(end)


def eager_inputs(fp: FusedVerifyPass, input_ids, positions, forward_batch):
    """The concatenated inputs of an eager fused pass."""
    n = input_ids.shape[0]
    if forward_batch.global_num_token_non_padded_cpu not in (None, n):
        raise RuntimeError("Fused verify does not take a padded eager extend.")
    fp.prefill_rows, fp.bucket, fp.graph = n, n + fp.rows, False
    fp.locs = None
    if fp.lean is not None:
        fp.lean.bound = False
    total = n + fp.rows
    if forward_batch.num_token_non_padded is not None:
        bound = torch.full_like(forward_batch.num_token_non_padded, total)
        forward_batch.num_token_non_padded = bound
        forward_batch.global_num_token_non_padded = bound
    return (
        torch.cat((input_ids, fp.input_ids.to(input_ids.dtype))),
        torch.cat((positions, fp.positions.to(positions.dtype))),
    )


def merged_locs(fp: FusedVerifyPass, forward_batch):
    """Write ids of both segments, (full, window), for one K/V store."""
    if fp.locs is None:
        n = fp.prefill_rows
        fp.locs = (
            torch.cat((forward_batch.out_cache_loc[:n], fp.attn_batch.out_cache_loc)),
            torch.cat(
                (
                    fp.backend.forward_metadata.swa_out_cache_loc[:n],
                    fp.metadata.swa_out_cache_loc,
                )
            ),
        )
    return fp.locs


def kv_target(fp: FusedVerifyPass, layer, forward_batch, target):
    """`target` of an eager extend, widened to cover the verify rows."""
    if target is None or fp.metadata.swa_out_cache_loc is None:
        return None
    if target.cache_loc.shape[0] != fp.prefill_rows:
        return None
    full, win = merged_locs(fp, forward_batch)
    return target._replace(
        cache_loc=win if fp.backend._is_window_layer(layer) else full
    )


def verify_attention(fp: FusedVerifyPass, layer, q, k, v, output) -> None:
    """Verify-segment attention into `output`'s rows after the prefill rows."""
    t0 = time.perf_counter()
    lo, hi = fp.prefill_rows, fp.prefill_rows + fp.rows
    backend = fp.backend
    saved = backend.forward_metadata
    backend.forward_metadata = fp.metadata
    try:
        if fp.check:
            out = _counted(fp, layer, q[lo:hi], _rows(k, lo, hi), _rows(v, lo, hi))
        else:
            out = backend.forward_extend(
                q[lo:hi],
                _rows(k, lo, hi),
                _rows(v, lo, hi),
                layer,
                fp.attn_batch,
                k is not None,
            )
    finally:
        backend.forward_metadata = saved
    output[lo:hi].view(out.shape).copy_(out)
    fp.attn_calls += 1
    fp.attn_cpu += time.perf_counter() - t0


def eager_attention(fp: FusedVerifyPass, layer, q, k, v, forward_batch):
    """k and v are None when a fused store already wrote both segments."""
    n = fp.prefill_rows
    output = torch.empty_like(q, dtype=q.dtype if v is None else v.dtype)
    if fp.lean is not None:
        fp.lean.run(layer, q, k, v, output, forward_batch, False)
        return output
    forward_batch._attn_output = output[:n]
    try:
        out = fp.backend.forward(
            q[:n],
            _rows(k, 0, n),
            _rows(v, 0, n),
            layer,
            forward_batch,
            k is not None,
        )
    finally:
        forward_batch._attn_output = None
    if out.data_ptr() != output.data_ptr():
        output[:n].view(out.shape).copy_(out)
    verify_attention(fp, layer, q, k, v, output)
    return output.view(q.shape[0], *out.shape[1:])


def split_outputs(fp: FusedVerifyPass, hidden, aux):
    """Keep the verify rows' outputs; return the prefill rows'."""
    n = fp.prefill_rows
    end = n + fp.real_rows
    if hidden.shape[0] < n + fp.rows:
        raise RuntimeError("Fused verify pass returned too few rows.")
    fp.hidden = hidden[n:end]
    fp.aux = _rows(aux, n, end)
    if fp.graph:
        # The prefill runner trims its own outputs to the prefill rows.
        return hidden, aux
    return hidden[:n], _rows(aux, 0, n)


class _DeferGather:
    """Stands in for the logits gather of one eager verify call and keeps this
    rank's columns, as a captured verify graph does when the DSpark executor
    exchanges them by request owner (SGLANG_OPT_DSPARK_TP_TOP_P)."""

    def __init__(self, gather, min_rows: int, rows: int, vocab: int):
        self.gather, self.min_rows, self.rows, self.vocab = (
            gather,
            min_rows,
            rows,
            vocab,
        )

    def __getattr__(self, name):
        return getattr(self.gather, name)

    def __call__(self, local):
        g = self.gather
        if (
            local.shape[0] == self.rows >= self.min_rows
            and local.dtype == torch.float32
            and g.cols_fits(local)
            and local.shape[1] * g.world_size == self.vocab
        ):
            return local
        return g(local)


@contextmanager
def _deferred_gather(fp: FusedVerifyPass, lp):
    min_rows = getattr(lp, "_dspark_defer_min_rows", 0)
    gather = getattr(lp, "_nvlink_logits_gather", None)
    if not min_rows or gather is None or fp.check or lp.final_logit_softcapping:
        yield
        return
    lp._nvlink_logits_gather = _DeferGather(
        gather, min_rows, fp.real_rows, lp.vocab_size
    )
    try:
        yield
    finally:
        lp._nvlink_logits_gather = gather


def finish(fp: FusedVerifyPass):
    """The verify rows' logits, as an eager verify forward computes them."""
    from sglang.srt.model_executor.forward_context import (
        ForwardContext,
        forward_context,
    )
    from sglang.srt.runtime_context import get_forward

    if fp.hidden is None:
        raise RuntimeError("The prefill forward did not carry the verify rows.")
    model = fp.runner.model
    fb = fp.verify_batch
    with (
        fp.runner.model_context(),
        get_forward().scoped(forward_batch=fb),
        forward_context(ForwardContext(attn_backend=fp.backend), forward_batch=fb),
        torch.no_grad(),
        _deferred_gather(fp, model.logits_processor),
    ):
        out = model.logits_processor(
            fb.input_ids, fp.hidden, model.output, fb, aux_hidden_states=fp.aux
        )
    if isinstance(fp.aux, torch.Tensor):
        # A view of the whole pass's packed captures: own the verify rows.
        out.hidden_states = out.hidden_states.clone()
    fp.hidden = fp.aux = None
    return out


# ---------------------------------------------------------------- diagnostics


def _counted(fp: FusedVerifyPass, layer, q, k, v):
    """Check mode: run the verify attention and count which kernel served it."""
    backend = fp.backend
    served = ["trtllm"]

    def wrap(name, tag):
        fn = getattr(backend, name)

        def inner(*a, **kw):
            out = fn(*a, **kw)
            if out is not None:
                served[0] = tag
            return out

        backend.__dict__[name] = inner

    wrap("_run_bqv_verify", "bqv")
    wrap("_run_prims_ts_verify", "prims")
    try:
        out = backend.forward_extend(q, k, v, layer, fp.attn_batch, k is not None)
    finally:
        del (
            backend.__dict__["_run_bqv_verify"],
            backend.__dict__["_run_prims_ts_verify"],
        )
    key = ("swa_" if layer.sliding_window_size >= 0 else "full_") + served[0]
    fp.kernels[key] = fp.kernels.get(key, 0) + 1
    return out


def snapshot(out, project=None, lp=None):
    logits = out.next_token_logits
    if lp is not None and logits.shape[-1] != lp.vocab_size:
        logits = lp._nvlink_logits_gather(logits)  # deferred graph columns
    h = out.hidden_states
    proj = None
    if h is not None:
        h = h[:: max(1, h.shape[0] // 1024)]
        if h.shape[-1] == 8192:
            # Already projected inside the prefill pass.
            return logits.float().clone(), None, h.float().clone()
        if project is not None:
            proj = project(h.contiguous()).float().clone()
        h = h.float().clone()
    return logits.float().clone(), h, proj


def _row_rel(a, b):
    return (a - b).norm(dim=-1) / a.norm(dim=-1).clamp_min(1e-9)


def compare(ref, got) -> dict:
    (rl, rh, rj), (gl, gh, gj) = ref, got
    res = {"finite": bool(torch.isfinite(gl).all())}
    rp, gp = rl.log_softmax(-1), gl.log_softmax(-1)
    kl = (rp.exp() * (rp - gp)).sum(-1)
    res["kl_mean"] = float(kl.mean())
    res["kl_max"] = float(kl.max())
    res["top1"] = float((rl.argmax(-1) == gl.argmax(-1)).float().mean())
    if kl.shape[0] % 8 == 0 and kl.shape[0] >= 8:
        res["kl_by_pos"] = [round(float(x), 5) for x in kl.view(-1, 8).mean(0)]
    res["logit_absmax"] = float((rl - gl).abs().max())
    if rh is not None and gh is not None:
        res["hid_rel"] = float((rh - gh).norm() / rh.norm().clamp_min(1e-9))
        rows = _row_rel(rh, gh)
        res["hid_rel_worst"] = float(rows.max())
        res["hid_med"] = float(rows.median())
        # The captures are raw residual rows, where a few huge channels can
        # dominate the norm.
        k = max(1, rh.shape[-1] // 8192)
        a, b = rh.view(rh.shape[0], k, -1), gh.view(gh.shape[0], k, -1)
        res["hid_by_cap"] = [
            round(float(x), 4)
            for x in (a - b).norm(dim=(0, 2)) / a.norm(dim=(0, 2)).clamp_min(1e-9)
        ]
        res["hid_absmax"] = [float(rh.abs().max()), float(gh.abs().max())]
        # The worst row: where it is, both norms, and how concentrated its error is.
        w = int(rows.argmax())
        err = (rh[w] - gh[w]).square()
        res["hid_worst"] = [
            w,
            round(float(rh[w].norm()), 2),
            round(float(gh[w].norm()), 2),
            int(err.argmax()),
            round(float(err.max() / err.sum().clamp_min(1e-30)), 3),
        ]
        res["hid_rows_over_0.5"] = int((rows > 0.5).sum())
    if rj is not None and gj is not None:
        # What the draft consumes: its projection and norm of the captures.
        res["proj_rel"] = float((rj - gj).norm() / rj.norm().clamp_min(1e-9))
        prow = _row_rel(rj, gj)
        res["proj_worst"] = float(prow.max())
        res["proj_med"] = float(prow.median())
    return res


def _stock(runner, fb, fp: FusedVerifyPass):
    out = runner.forward(fb).logits_output
    return snapshot(out, fp.project, runner.model.logits_processor)


def _stock_twice(runner, fb, tag: str, fp: FusedVerifyPass, skew: int = 0):
    """Stock output, its repeat, and (prefill) the same rows in a larger bucket."""
    global _skew
    a = _stock(runner, fb, fp)
    _skew = skew
    try:
        b = _stock(runner, fb, fp)
    finally:
        _skew = 0
    fp.report[tag + "_repeat"] = compare(a, b)
    return a


def _stock_other_bucket(runner, fb, fp: FusedVerifyPass):
    """Control: the stock verify in the largest decode bucket."""
    g = runner.decode_cuda_graph_runner
    top = max(g.capture_bs)
    if g.bs >= top:
        return
    fb.forward_metadata_ready = False
    g._pad_to_bucket = lambda raw, buckets: top
    try:
        g.load_batch(fb)
    finally:
        del g._pad_to_bucket
    fb.mark_forward_metadata_ready()
    b = _stock(runner, fb, fp)
    fb.forward_metadata_ready = False
    g.load_batch(fb)
    fb.mark_forward_metadata_ready()
    fp.report["verify_ctl"] = compare(fp.ref_verify, b)


# ------------------------------------------------------------------- drivers


def run_verify(fp: FusedVerifyPass, target_worker, verify_batch):
    """Stand-in for the target verify forward of a paired step."""
    runner = target_worker.model_runner
    graph = runner.decode_cuda_graph_runner
    if not graph.can_run_graph(verify_batch):
        # Run both forwards apart; the verify outputs must outlive the prefill.
        out = runner.forward(verify_batch).logits_output
        out.next_token_logits = out.next_token_logits.clone()
        out.hidden_states = out.hidden_states.clone()
        fp.fallback = True
        fp.prefill_result = fp.run_prefill()
        return out
    if fp.check:
        fp.ref_verify = _stock_twice(runner, verify_batch, "verify", fp)
        _stock_other_bucket(runner, verify_batch, fp)
    with runner.model_context():
        prepare(fp, runner, verify_batch)
    fp.prefill_result = fp.run_prefill()
    out = finish(fp)
    if fp.check:
        got = snapshot(out, fp.project)
        fp.report["verify"] = compare(fp.ref_verify, got)
        fp.report["kernels"] = fp.kernels
        if fp.alt_verify is not None:
            fp.report["verify_alt"] = compare(fp.alt_verify, got)
        fp.ref_verify = fp.alt_verify = None
    return out


def run_prefill_forward(fp: FusedVerifyPass, runner, forward_batch):
    """The target prefill forward of a paired step, carrying the verify rows."""
    global _skew
    alt = None
    if fp.check:
        pg = runner.prefill_cuda_graph_runner
        cap = getattr(pg, "max_num_tokens", 0) or 0
        n = forward_batch.input_ids.shape[0]
        skew = fp.rows if n + fp.rows <= cap else 0
        fp.ref_prefill = _stock_twice(runner, forward_batch, "prefill", fp, skew)
        if skew:
            # Control: the same fused rows in the largest prefill bucket.
            _skew = cap - n - fp.rows
            try:
                with carrying(fp):
                    runner.forward(forward_batch)
            finally:
                _skew = 0
            alt = snapshot(finish(fp), fp.project)
            fp.attn_calls, fp.attn_cpu, fp.graph = 0, 0.0, False
            fp.kernels = {}
    with carrying(fp):
        out = runner.forward(forward_batch)
    if alt is not None:
        fp.alt_verify = alt
    if fp.check:
        fp.report["prefill"] = compare(
            fp.ref_prefill, snapshot(out.logits_output, fp.project)
        )
        fp.ref_prefill = None
    return out


def pending_prefill(runner, forward_batch) -> Optional[FusedVerifyPass]:
    fp = current
    if (
        fp is not None
        and fp.runner is runner
        and fp.hidden is None
        and fp.prefill_result is None
        and forward_batch is not fp.verify_batch
    ):
        return fp
    return None
