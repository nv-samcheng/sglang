# SPDX-License-Identifier: Apache-2.0
"""Wider launches of trtllm_mha's BF16-Q / FP8-KV context attention.

``TRTLLMHAAttnBackend._bf16q_fp8kv_context`` cuts a multi-request extend into
groups of at most 262144 cached tokens and runs the groups one after another.
trtllm-gen's static context kernel gives every (256 query rows, head) tile its
own CTA and walks that tile's keys in a fixed order, so the result of a tile
does not depend on which other tiles share its launch. Short groups leave most
SMs idle. SGLANG_OPT_TRTLLM_MHA_CTX_GROUPS runs the same tiles in fewer, wider
launches.

Value: ``"<tokens>[,order][,check=N]"``

* ``tokens``: cached tokens per launch (262144 to 2097152). The BF16 scratch
  cache takes 512 B per token and is released after each launch.
* ``order``: launch the longest requests first when that shortens the estimated
  makespan. Query and output rows are copied into and out of that order.
* ``check=N``: compare the first N served calls with the stock path bit for bit
  (default 16). A difference turns this path off and returns the stock output.

Every launch is the stock kernel call with the stock arguments. Only plain
causal EXTEND batches inside the range checked on GB300 are served (8 query
heads over 1 KV head, 2-16 requests, at most 32768 query rows, at most 1048576
cached tokens per request); all other calls keep the stock path.
"""

from __future__ import annotations

import heapq
import itertools
import logging
from typing import Optional

import torch

logger = logging.getLogger(__name__)

FLAG = "SGLANG_OPT_TRTLLM_MHA_CTX_GROUPS"
STOCK_TOKENS = 262144
MAX_TOKENS = 2097152
MAX_REQS = 16
MAX_Q = 32768
MAX_KV = 1048576
TILE = 256
Q_HEADS = 8
US_PER_KEY = 10.6e-3  # time of one CTA per cached key
MIN_GAIN_US = 30.0  # fixed and per-row cost of permuting Q and O
COPY_US_PER_ROW = 0.004


def parse(spec: str) -> Optional[dict]:
    spec = (spec or "").strip()
    if spec in ("", "0"):
        return None
    head, *rest = [p.strip() for p in spec.split(",")]
    cfg = {"tokens": int(head), "order": False, "check": 16}
    for part in rest:
        if part == "order":
            cfg["order"] = True
        elif part.startswith("check="):
            cfg["check"] = int(part[6:])
        else:
            raise ValueError(f"{FLAG}: unknown item {part!r}")
    if not STOCK_TOKENS <= cfg["tokens"] <= MAX_TOKENS or cfg["check"] < 0:
        raise ValueError(f"{FLAG}: bad value {spec!r}")
    return cfg


def groups(lens, budget):
    """[start, end) ranges of whole requests, cut as the stock path cuts them."""
    out, start, tokens = [], 0, 0
    for i, n in enumerate(lens):
        if i > start and tokens + n > budget:
            out.append((start, i))
            start, tokens = i, 0
        tokens += n
    out.append((start, len(lens)))
    return out


def makespan(reqs, lanes):
    """Estimated us of one launch over (q, kv) requests. Tiles start in launch
    order, the last tile of a request first."""
    free = [0] * lanes
    for q, kv in reqs:
        prefix = kv - q
        for i in range((q - 1) // TILE, -1, -1):
            heapq.heapreplace(free, free[0] + prefix + min(q, (i + 1) * TILE))
    return max(free) * US_PER_KEY


def _cu(xs):
    return [0, *itertools.accumulate(xs)]


def _to_device(xs, device, dtype=torch.int32):
    return torch.tensor(xs, dtype=dtype, pin_memory=True).to(device, non_blocking=True)


class _Launch:
    __slots__ = ("idx", "kv", "q0", "q1", "cu_q", "cu_kv", "lens", "table", "perm")


class Plan:
    """The launches of one forward, shared by its global layers."""

    def __init__(self, q_lens, kv_lens, cfg, lanes):
        self.q, self.kv = list(q_lens), list(kv_lens)
        self.cu = _cu(self.q)
        self.launches = None
        self.reordered = False
        budget = cfg["tokens"]
        idx = list(range(len(self.q)))
        parts = [idx[a:b] for a, b in groups(self.kv, budget)]
        if cfg["order"]:
            alt = sorted(idx, key=lambda i: -self.kv[i])
            if alt != idx:
                alt_parts = [
                    alt[a:b] for a, b in groups([self.kv[i] for i in alt], budget)
                ]
                gain = self._cost(parts, lanes) - self._cost(alt_parts, lanes)
                if gain > MIN_GAIN_US + COPY_US_PER_ROW * self.cu[-1]:
                    parts, self.reordered = alt_parts, True
        self.parts = parts
        self.active = self.reordered or len(parts) < len(groups(self.kv, STOCK_TOKENS))

    def _cost(self, parts, lanes):
        return sum(makespan([(self.q[i], self.kv[i]) for i in g], lanes) for g in parts)

    def build(self, table, cache_seqlens, cu_q, cu_kv):
        device = table.device
        n = len(self.q)
        flat, spans = [], []
        for g in self.parts:
            ks = [self.kv[i] for i in g]
            spans.append(len(flat))
            flat += _cu([self.q[i] for i in g]) + _cu(ks) + ks
        meta = _to_device(flat, device)
        self.launches = []
        for g, o in zip(self.parts, spans):
            m = len(g)
            L = _Launch()
            L.idx, L.kv, L.perm = g, [self.kv[i] for i in g], None
            L.cu_q = meta[o : o + m + 1]
            L.cu_kv = meta[o + m + 1 : o + 2 * m + 2]
            L.lens = meta[o + 2 * m + 2 : o + 3 * m + 2]
            if g == list(range(g[0], g[0] + m)):
                a, b = g[0], g[0] + m
                L.q0, L.q1 = self.cu[a], self.cu[b]
                L.table = table[a:b]
                if m == n:
                    L.cu_q, L.cu_kv, L.lens = cu_q, cu_kv, cache_seqlens
            else:
                L.q0, L.q1 = 0, sum(self.q[i] for i in g)
                L.table = table.index_select(0, _to_device(g, device, torch.int64))
                # perm[t] = source row of permuted row t
                shift, t = [], 0
                for i in g:
                    shift.append(self.cu[i] - t)
                    t += self.q[i]
                lens = _to_device([self.q[i] for i in g], device, torch.int64)
                shift = _to_device(shift, device, torch.int64)
                L.perm = torch.arange(t, device=device) + torch.repeat_interleave(
                    shift, lens, output_size=t
                )
            self.launches.append(L)


class Runner:
    def __init__(self, cfg, workspace, max_kv_len, lanes=19):
        self.cfg = cfg
        self.workspace = workspace
        self.max_kv_len = max_kv_len
        self.lanes = lanes
        self.served = 0
        self.reordered = 0
        self.checks_left = cfg["check"]
        self.checked = 0
        self.checked_words = 0
        self.off = False

    def plan(self, q_lens, kv_lens) -> Optional[Plan]:
        n = len(q_lens)
        if not 2 <= n <= MAX_REQS or len(kv_lens) != n or sum(q_lens) > MAX_Q:
            return None
        if any(q <= 0 or kv < q or kv > MAX_KV for q, kv in zip(q_lens, kv_lens)):
            return None
        if not self.cfg["order"] and sum(kv_lens) <= STOCK_TOKENS:
            return None
        plan = Plan(q_lens, kv_lens, self.cfg, self.lanes)
        return plan if plan.active else None

    def _attn(self, L, q, out, kv, table, max_q, s1, s2):
        import flashinfer

        flashinfer.prefill.trtllm_batch_context_with_kv_cache(
            query=q,
            kv_cache=kv,
            workspace_buffer=self.workspace,
            block_tables=table,
            seq_lens=L.lens,
            max_q_len=max_q,
            max_kv_len=self.max_kv_len,
            bmm1_scale=s1,
            bmm2_scale=s2,
            batch_size=len(L.idx),
            cum_seq_lens_q=L.cu_q,
            cum_seq_lens_kv=L.cu_kv,
            window_left=-1,
            sinks=None,
            skip_softmax_threshold_scale_factor=None,
            out=out,
            out_dtype=torch.bfloat16,
            causal=True,
        )

    def run(
        self, plan, q, kv_cache, table, cache_seqlens, cu_q, cu_kv, max_q, s1, s2, out
    ):
        from sglang.kernels.ops.attention.fp8_kv_page_dequant import (
            gather_dequant_fp8_pages,
        )

        k, v = kv_cache
        if plan.launches is None:
            plan.build(table, cache_seqlens, cu_q, cu_kv)
        if out is None:
            out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
        self.served += 1
        self.reordered += plan.reordered
        for L in plan.launches:
            kb, vb, tb = gather_dequant_fp8_pages(k, v, L.table, L.lens, L.kv)
            if L.perm is None:
                self._attn(
                    L, q[L.q0 : L.q1], out[L.q0 : L.q1], (kb, vb), tb, max_q, s1, s2
                )
            else:
                qp = q.index_select(0, L.perm)
                op = torch.empty_like(qp)
                self._attn(L, qp, op, (kb, vb), tb, max_q, s1, s2)
                out.index_copy_(0, L.perm, op)
                del qp, op
            del kb, vb, tb
        return out


# ---------------------------------------------------------------- backend glue
_cfg = None
_runner = None


def enable(spec: str) -> bool:
    """Read the flag once, when the backend module loads."""
    global _cfg
    _cfg = parse(spec)
    return _cfg is not None


def _get_runner(backend):
    global _runner
    if _runner is None:
        from sglang.srt.environ import envs

        prop = torch.cuda.get_device_properties(backend.workspace_buffer.device)
        _runner = Runner(
            _cfg,
            backend.workspace_buffer,
            backend.max_kv_len,
            max(1, prop.multi_processor_count // Q_HEADS),
        )
        if (
            (prop.major, prop.minor) != (10, 3)
            or backend.page_size != 64
            or backend.q_data_type != torch.bfloat16
            or envs.SGLANG_SKIP_SOFTMAX_PREFILL_THRESHOLD_SCALE_FACTOR.get()
        ):
            _runner.off = True
            logger.warning(
                "%s ignored: needs SM103, 64-token pages, BF16 and no skip-softmax",
                FLAG,
            )
        else:
            logger.info("trtllm_mha context groups on: %s", _cfg)
    return _runner


def _plan_for(runner, md, fb):
    from sglang.srt.model_executor.forward_mode import ForwardMode

    if (
        fb.batch_size < 2
        or fb.forward_mode != ForwardMode.EXTEND
        or fb.spec_info is not None
    ):
        return None
    qs, ps, ns = fb.extend_seq_lens_cpu, fb.extend_prefix_lens_cpu, fb.seq_lens_cpu
    if qs is None or ps is None or ns is None:
        return None
    if not len(qs) == len(ps) == len(ns) == fb.batch_size:
        return None
    qs = [int(x) for x in qs]
    ns = [int(x) for x in ns.tolist()]
    if any(p < 0 or q + int(p) != n for q, p, n in zip(qs, ps, ns)):
        return None
    m = md.mixed_prefill_reqs if md.mixed_prefill_reqs >= 0 else len(ns)
    return runner.plan(qs[:m], ns[:m])


def serve(
    backend,
    fb,
    layer,
    q,
    kv_cache,
    table,
    cache_seqlens,
    cu_q,
    cu_kv,
    max_q,
    s1,
    s2,
    sinks,
    out,
):
    """Output of one global layer's context attention, or None for the stock path."""
    if layer.sliding_window_size != -1 or sinks is not None:
        return None
    if backend.is_draft_runner or backend._draft_kv_ring is not None:
        return None
    runner = _runner or _get_runner(backend)
    if runner.off:
        return None
    md = backend.forward_metadata
    plan = md.__dict__.get("ctx_groups", False)
    if plan is False:
        plan = md.ctx_groups = _plan_for(runner, md, fb)
    if plan is None:
        return None
    from sglang.srt.layers.radix_attention import AttentionType

    k = kv_cache[0]
    n = len(plan.q)
    if (
        layer.attn_type != AttentionType.DECODER
        or q.shape != (plan.cu[-1], Q_HEADS, 128)
        or q.dtype != torch.bfloat16
        or not q.is_contiguous()
        or k.dim() != 4
        or tuple(k.shape[1:]) != (1, 64, 128)
        or k.dtype != torch.float8_e4m3fn
        or cache_seqlens.shape[0] != n
        or table.shape[0] != n
        or cu_q.shape[0] != n + 1
        or cu_kv.shape[0] != n + 1
        or cu_q.data_ptr() != md.cu_seqlens_q.data_ptr()
        or cu_kv.data_ptr() != md.cu_seqlens_k.data_ptr()
        or cache_seqlens.data_ptr() != md.cache_seqlens_int32.data_ptr()
        or table.data_ptr() != md.page_table.data_ptr()
        or runner.workspace.data_ptr() != backend.workspace_buffer.data_ptr()
        or runner.max_kv_len != backend.max_kv_len
        or (
            out is not None
            and (
                out.shape != q.shape
                or out.dtype != torch.bfloat16
                or not out.is_contiguous()
            )
        )
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    args = (q, kv_cache, table, cache_seqlens, cu_q, cu_kv, max_q)
    if runner.checks_left <= 0:
        return runner.run(plan, *args, s1, s2, out)
    return _checked(runner, backend, plan, args, s1, s2, out)


def _checked(runner, backend, plan, args, s1, s2, out):
    ref = backend._bf16q_fp8kv_context(
        *args,
        bmm1_scale=s1,
        bmm2_scale=s2,
        window_left=-1,
        sinks=None,
        out=out,
        causal=True,
        seq_lens_cpu=list(plan.kv),
    )
    got = runner.run(plan, *args, s1, s2, None)
    diff = int((got.view(torch.int16) != ref.view(torch.int16)).sum())
    runner.checks_left -= 1
    runner.checked += 1
    runner.checked_words += ref.numel()
    if diff:
        runner.off = True
        logger.error(
            "trtllm_mha context groups off: %d of %d words differ (q=%s kv=%s)",
            diff,
            ref.numel(),
            plan.q,
            plan.kv,
        )
    elif runner.checks_left == 0:
        logger.info(
            "trtllm_mha context groups check: 0 of %d words differ in %d calls",
            runner.checked_words,
            runner.checked,
        )
    return ref
