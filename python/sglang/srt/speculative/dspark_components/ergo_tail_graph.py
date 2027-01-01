# SPDX-License-Identifier: Apache-2.0
"""SGLANG_OPT_ERGO_TAIL_GRAPH: the post-verify tail of small Ergo DSpark decode
steps as CUDA graphs.

After the target verify replay, a static DSpark step runs the draft and target
softmax, the top-p renorm, rejection sampling, the accept bookkeeping and the
draft KV commit eagerly. For small all-sampled top-p batches this module replays
that work from graphs captured once per batch size:

- The graph reads the target graph's static input and output buffers and the
  draft sampler's static buffers. Per-request sampling parameters are copied
  only when the batch's gather changes.
- Softmax, top-p and rejection are the stock kernels on the stock shapes, and
  the random draws come from the default generator in the stock order, so the
  accepted tokens equal the eager path's.
- Independent pieces overlap: the draws run beside the target softmax, the
  draft softmax may run beside the target verify, and the commit projection may
  run beside the LM head inside the target graph.
- The bookkeeping after rejection is one kernel, which also scatters the new
  lengths and bonus tokens into the FutureMap.

Grammar masks are still applied eagerly before the replay. Every other batch
takes the eager path.
"""

from __future__ import annotations

import functools
import json
import logging
import sys
from contextlib import ExitStack
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

ENABLED = envs.SGLANG_OPT_ERGO_TAIL_GRAPH.get()
VOCAB = 262144
RING = 4
MAX_GRAPHS = 96

DEFAULTS = dict(
    on=1,
    max_bs=8,  # largest served batch
    # Draft softmax: "inline" on a branch of the tail graph, "side" on a side
    # stream beside the target verify, "serial" ahead of the target softmax.
    pre="inline",
    # Commit projection: "green" (the stock streams, graphed), "plain" (one graph
    # on an ordinary side stream), "fused" (a branch of the tail graph), "head"
    # (inside the target graph beside the LM head; fixed at startup).
    proj="plain",
    head_max_bs=8,  # largest batch whose target graph carries the projection
    relay=1,  # scatter into the FutureMap inside the graph
    exact=0,  # only the "green" projection, checked bit for bit against the replicated fc
    # SGLANG_OPT_ERGO_TAIL_OVERLAP: start the tail graph before the projection ends
    # and run the K/V write in a graph of its own after both. The draft softmax
    # and the simulated bonus then run on branches of their own.
    overlap=int(envs.SGLANG_OPT_ERGO_TAIL_OVERLAP.get()),
    check=0,  # diagnostic: compare this many served steps per batch with eager
    check_every=1,
)
_PRE = ("inline", "side", "serial")
_PROJ = ("green", "plain", "fused", "head")


def make_cfg(extra=None, base=None):
    cfg = dict(DEFAULTS if base is None else vars(base))
    extra = extra or {}
    unknown = set(extra) - set(cfg)
    if unknown:
        raise ValueError(f"Unknown SGLANG_ERGO_TAIL_GRAPH_CFG keys {unknown}")
    cfg.update(extra)
    if cfg["pre"] not in _PRE or cfg["proj"] not in _PROJ:
        raise ValueError(f"Unknown SGLANG_ERGO_TAIL_GRAPH_CFG mode in {cfg}")
    if cfg["exact"] and cfg["proj"] != "green":
        raise ValueError("SGLANG_ERGO_TAIL_GRAPH_CFG exact needs proj=green")
    return SimpleNamespace(**cfg)


_raw = envs.SGLANG_ERGO_TAIL_GRAPH_CFG.get()
CFG = make_cfg(json.loads(_raw) if _raw else None)
# Diagnostic hook for in-process crossovers; None in serving.
CROSS = None
INSTANCE = None


def _agree(ok: bool) -> bool:
    """Whether every TP rank holds ``ok``."""
    from sglang.srt.runtime_context import get_parallel

    group = get_parallel().tp_group
    if group.world_size == 1:
        return bool(ok)
    vote = torch.tensor([int(bool(ok))], dtype=torch.int32)
    torch.distributed.all_reduce(
        vote, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group
    )
    return bool(vote.item())


def _capture(fn, stream, pool):
    """Warm ``fn`` up on ``stream``, then capture it there."""
    main = torch.cuda.current_stream()
    stream.wait_stream(main)
    with torch.cuda.stream(stream):
        fn()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(
        graph, pool=pool, stream=stream, capture_error_mode="thread_local"
    ):
        kept = fn()
    main.wait_stream(stream)
    return graph, kept


class _Softmax:
    """flashinfer.sampling.softmax into caller-owned storage. Each caller brings
    its own workspace, so two calls may overlap."""

    def __init__(self, device):
        from flashinfer import sampling

        self.public = sampling.softmax
        self.module = sampling.get_blackwell_softmax_module()
        self.pdl = bool(sampling.device_support_pdl(device))
        self.pdl_device = bool(
            sampling._blackwell_softmax_launches_with_pdl(device.index)
        )

    def __call__(self, workspace, logits, temps, out):
        self.module.softmax(
            workspace, logits, out, temps, 0.0, self.pdl, False, self.pdl_device
        )
        return out

    def self_check(self, device, rows):
        gen = torch.Generator(device=device).manual_seed(0)
        x = torch.randn((rows, VOCAB), device=device, generator=gen) * 3
        t = torch.linspace(0.7, 1.3, rows, device=device)
        ws = torch.empty(1 << 20, dtype=torch.uint8, device=device)
        out = self(ws, x, t, torch.empty_like(x))
        ref = self.public(logits=x, temperature=t)
        return bool(torch.equal(out.view(torch.int32), ref.view(torch.int32)))


class _Projection:
    """fc columns, all-gather, hidden_norm and the stacked K/V projection."""

    def __init__(self, worker, model, bundle, max_rows, device):
        self.worker, self.model, self.bundle = worker, model, bundle
        start, end = model._commit_proj_columns
        self.weight = model.fc.weight[start:end]
        cells = [c.cell_contents for c in (bundle.project.__closure__ or ())]
        self.kv_weight = (
            cells[0]
            if len(cells) == 1
            and isinstance(cells[0], torch.Tensor)
            and cells[0].dim() == 2
            else None
        )
        self.kv = None
        self.max_rows, self.device = max_rows, device

    def scope(self):
        from sglang.srt.configs.model_execution import draft_model_scope

        stack = ExitStack()
        stack.enter_context(self.worker._draft_context())
        stack.enter_context(draft_model_scope())
        stack.enter_context(torch.inference_mode())
        return stack

    def fc(self, hidden):
        if CFG.exact:
            return self.model.project_target_hidden_tp_columns(hidden)
        matmul = torch.backends.cuda.matmul
        reduced = matmul.allow_bf16_reduced_precision_reduction
        if reduced:
            # Keep split-K partials of the narrower GEMM in FP32.
            matmul.allow_bf16_reduced_precision_reduction = False
        try:
            local = F.linear(hidden, self.weight)
        finally:
            if reduced:
                matmul.allow_bf16_reduced_precision_reduction = reduced
        return self.model.hidden_norm(self.model._commit_proj_gatherer(local))

    def project_kv(self, x):
        if self.kv_weight is not None:
            return torch.mm(x, self.kv_weight.t(), out=self.kv[: x.shape[0]])
        out = self.kv[: x.shape[0]]
        out.copy_(self.bundle.project(x))
        return out

    def init(self, hidden):
        x = self.fc(hidden)
        ref = self.bundle.project(x)
        with torch.inference_mode(False):
            self.kv = torch.zeros(
                (self.max_rows, ref.shape[1]), dtype=ref.dtype, device=self.device
            )
        if self.kv_weight is not None:
            probe = torch.randn_like(x)
            ref = self.bundle.project(probe)
            got = self.project_kv(probe)
            if CFG.exact:
                got, ref = got.view(torch.int16), ref.view(torch.int16)
            if not torch.equal(got, ref):
                self.kv_weight = None

    def full(self, hidden):
        return self.project_kv(self.fc(hidden))

    def write(self, kv, positions, locs, commit_lens, width):
        from sglang.kernels.ops.speculative.dspark.fused_kv_write import (
            fused_kv_norm_rope_write,
        )

        b = self.bundle
        fused_kv_norm_rope_write(
            kv,
            b.meta,
            b.k_norm_weights,
            b.cos_sin,
            positions,
            locs,
            b.num_layers,
            b.kv_size,
            b.head_dim,
            b.eps,
            commit_lens=commit_lens,
            locs_row_width=width,
            is_neox_style=b.is_neox_style,
            rotary_dim=b.rotary_dim,
        )


class _Batch:
    """Static state of one batch size."""

    def __init__(self, tail, bs):
        from sglang.srt.sampling.verify_accept import BlockAccept

        dev, w, g = tail.device, tail.width, tail.gamma
        self.bs, self.rows = bs, bs * w
        bufs = tail.runner.buffers
        self.candidates = bufs.input_ids[: self.rows].view(bs, w)
        self.prefix = bufs.seq_lens[:bs]
        self.slots = bufs.req_pool_indices[:bs]
        self.locs = bufs.out_cache_loc[: self.rows]
        self.positions = bufs.positions[: self.rows]
        f32 = dict(dtype=torch.float32, device=dev)
        i32 = dict(dtype=torch.int32, device=dev)
        i64 = dict(dtype=torch.int64, device=dev)
        self.temps = torch.ones((self.rows,), **f32)
        self.top_ps = torch.full((self.rows,), 0.99, **f32)
        self.dtemps = torch.ones((bs * g,), **f32)
        self.dtemps_unused = torch.ones((bs * g,), **f32)
        self.params_src = (None, None)
        self.u = torch.empty((bs, g), **f32)
        self.uf = torch.empty((bs,), **f32)
        self.noise = self.partials = None
        if tail.sim is not None:
            self.noise = torch.empty((bs, VOCAB), **f32)
            self.partials = torch.empty(
                (bs, tail.k.bonus_parts(VOCAB)), dtype=torch.uint64, device=dev
            )
        self.dlogits = tail.sampler.step_logits[:bs].view(bs * g, VOCAB)
        self.dsrc = tail.sampler.params.temperatures[:bs]
        self.df32 = tail.df32[: bs * g]
        self.dprobs = tail.dprobs[: bs * g]
        self.tprobs = tail.tprobs[: self.rows]
        nxt = torch.arange(1, w + 1, **i64)
        nxt[-1] = -1
        self.predicts = torch.zeros((self.rows,), **i32)
        self.accept_index = torch.zeros((bs, w), **i32)
        self.correct = torch.zeros((bs,), **i32)
        self.chain = dict(
            predicts=self.predicts,
            accept_index=self.accept_index,
            accept_token_num=self.correct,
            candidates=self.candidates,
            retrive_index=torch.arange(self.rows, **i64).view(bs, w),
            retrive_next_token=nxt.unsqueeze(0).expand(bs, -1).clone(),
            retrive_next_sibling=torch.full((bs, w), -1, **i64),
            uniform_samples=self.u,
            uniform_samples_for_final_sampling=self.uf,
            draft_probs=self.dprobs.view(bs, g, VOCAB),
            threshold_single=1.0,
            threshold_acc=1.0,
            deterministic=True,
        )
        o = tail.out
        self.accepts = [
            BlockAccept(
                num_correct_drafts=o.correct[s, :bs],
                bonus_tokens=o.bonus[s, :bs],
                cap_trim_lens=o.trim[:bs],
                accept_lens=o.accept[s, :bs],
                new_seq_lens=o.seq[s, :bs],
                tokens=o.tokens[s, :bs],
            )
            for s in range(RING)
        ]
        self.blocks = [o.block[s, :bs] for s in range(RING)]
        self.commit_lens = o.last[:bs]
        self.kv = tail.proj.kv[: self.rows]
        self.graphs = {}
        self.proj_graphs = {}
        self.pre_graph = None
        self.write_graph = None
        self.verified = None
        self.served = 0
        self.checked = 0


class TailGraph:
    def __init__(self, worker, sizes, device, softmax):
        from sglang.kernels.ops.sampling.top_p_renorm_cluster import (
            top_p_renorm_probs_cluster,
        )
        from sglang.kernels.ops.speculative.dspark import ergo_tail_kernels
        from sglang.kernels.ops.speculative.reject_sampling import (
            chain_speculative_sampling_triton,
        )

        self.worker = worker
        self.ex = ex = worker._verify_executor
        self.k = ergo_tail_kernels
        self.renorm = top_p_renorm_probs_cluster
        self.chain = chain_speculative_sampling_triton
        self.softmax = softmax
        self.device = device
        self.gamma, self.width = ex.gamma, ex.verify_num_draft_tokens
        self.sizes = frozenset(sizes)
        self.max_bs = max(sizes)
        self.sim = ex._simulated_num_correct_drafts
        self.model = worker.draft_model
        self.ready = None
        self.batches = {}
        self.step = None
        self.done = None
        self.pre_pending = self.proj_pending = False
        self.slot = 0
        self.relay = None
        self.relay_seen = False
        self.on_publish = None
        self.proj = None
        self.proj_failed = False
        self.head_sizes = set()
        self.head_armed = 0
        self.head_done = False
        self.num_graphs = 0
        self.stats = dict(served=0, fallback=0, checked=0, mismatch=0)

        self._run = ex.run_non_compact
        self._begin = ex.begin_commit_projection
        self._accept = ex.accept_and_finalize
        self._commit = ex.commit_hidden
        self._decode = worker._forward_decode
        self._block = worker._block_accept_lens
        self._init_backends = worker.init_attention_backends

    # ------------------------------------------------------------------ setup
    def install(self):
        ex, w = self.ex, self.worker
        ex.run_non_compact = self.run_non_compact
        ex.begin_commit_projection = self.begin_commit_projection
        ex.accept_and_finalize = self.accept_and_finalize
        ex.commit_hidden = self.commit_hidden
        w._forward_decode = self.forward_decode
        w._block_accept_lens = self.block_accept_lens
        if CFG.proj == "head" or CROSS is not None:
            w.init_attention_backends = self._init_attention_backends

    def _init_attention_backends(self):
        self._init_backends()
        if self._build_projection():
            self._install_head()

    def _build_projection(self):
        from sglang.srt.configs.model_execution import draft_model_scope

        if self.proj is not None:
            return True
        if self.proj_failed:
            return False
        model = self.model
        pool = self.worker.draft_model_runner.token_to_kv_pool
        rows = self.max_bs * self.width
        probe = torch.zeros(
            (rows, model.target_hidden_width),
            dtype=torch.bfloat16,
            device=self.device,
        )
        bundle = None
        with self.worker._draft_context(), draft_model_scope(), torch.inference_mode():
            if model.commit_proj_tp_columns_ready(probe):
                bundle = model._fused_kv_write_bundle(pool)
        if not _agree(bundle is not None):
            self.proj_failed = True
            return False
        proj = _Projection(self.worker, model, bundle, rows, self.device)
        with proj.scope():
            proj.init(probe)
        torch.cuda.synchronize()
        self.proj = proj
        return True

    def _install_head(self):
        """Record the projection in target verify graphs, beside the LM head."""
        mr = self.worker.model_runner
        processor = mr.model.logits_processor
        inner = processor.forward
        side = torch.cuda.Stream(device=self.device)
        limit = int(CFG.head_max_bs)

        def head_hook(runner, forward_batch):
            bs = forward_batch.batch_size
            self.head_armed, self.head_done = 0, False
            if (
                forward_batch.forward_mode.is_target_verify()
                and bs in self.sizes
                and bs <= limit
                and (CROSS is None or CROSS.head_capture())
            ):
                self.head_armed = bs

        def tail_hook(runner, out, forward_batch, num_tokens):
            if self.head_done and torch.cuda.is_current_stream_capturing():
                self.head_sizes.add(forward_batch.batch_size)
                if CROSS is not None:
                    CROSS.head_captured()
            self.head_armed, self.head_done = 0, False

        def forward(
            input_ids,
            hidden_states,
            lm_head,
            logits_metadata,
            aux_hidden_states=None,
            *args,
            **kwargs,
        ):
            aux = aux_hidden_states
            if not self.head_armed or aux is None:
                return inner(
                    input_ids,
                    hidden_states,
                    lm_head,
                    logits_metadata,
                    aux,
                    *args,
                    **kwargs,
                )
            main = torch.cuda.current_stream()
            side.wait_stream(main)
            if isinstance(aux, torch.Tensor):
                packed = aux
                # SGLANG_OPT_ERGO_SIDE_GLUE fills this tensor on its own stream.
                ergo = sys.modules.get("sglang.srt.models.ergo")
                producer = getattr(ergo, "_AUX_STREAMS", {}).get(aux.device)
                if producer is not None:
                    side.wait_stream(producer)
            else:
                n, h = aux[0].shape
                packed = aux[0].new_empty((n, h * len(aux)))
            with torch.cuda.stream(side), self.proj.scope():
                if packed is not aux:
                    self.k.pack_aux(list(aux), packed)
                self.proj.full(packed)
            self.head_armed, self.head_done = 0, True
            try:
                return inner(
                    input_ids,
                    hidden_states,
                    lm_head,
                    logits_metadata,
                    packed,
                    *args,
                    **kwargs,
                )
            finally:
                main.wait_stream(side)

        mr.capture_head_hooks.append(head_hook)
        mr.capture_tail_hooks.append(tail_hook)
        processor.forward = forward

    def _setup(self):
        from sglang.srt.kernel_plugins.nvidia.dspark_binding import DsparkDraftStrategy
        from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import (
            FullCudaGraphBackend,
        )

        w, ex = self.worker, self.ex
        s = self.sampler = w._draft_sampler
        r = self.runner = w.model_runner.decode_cuda_graph_runner
        why = None
        if s is None or r is None:
            why = "no folded draft sampler or decode graph"
        elif type(r.backend) is not FullCudaGraphBackend or r.ragged_verify_mode:
            why = "graph backend"
        elif r.captured_req_width != self.width or not (
            r.capture_forward_mode.is_target_verify()
        ):
            why = "graph shape"
        elif (
            s.greedy_draft
            or s.sharded_accept
            or s.acceptance_estimator is not None
            or s.confidence_out is not None
            or type(s._draft_strategy) is not DsparkDraftStrategy
            or s.step_logits is None
            or tuple(s.step_logits.shape[1:]) != (self.gamma, VOCAB)
            or not s.step_logits.is_contiguous()
            or s.max_bs < self.max_bs
        ):
            why = "draft sampler"
        elif (
            ex.kv_injector.swa_ring_size is not None
            or w._need_mamba_verify_commit
            or w.model_runner.ngram_embedding_manager.engram_hasher is not None
            or w.model_runner.sampling_pipeline.watermark is not None
        ):
            why = "commit state"
        owner = getattr(ex, "_owner_tail", None)
        if why is None:
            self.sizes = frozenset(
                b
                for b in self.sizes
                if b in r.capture_bs and (owner is None or b < owner.min_bs)
            )
            if not self.sizes:
                why = "no batch size left"
        if not _agree(why is None) or not self._build_projection():
            logger.warning("Ergo tail graph off: %s", why or "commit projection")
            return False
        dev, mb = self.device, max(self.sizes)
        with torch.inference_mode(False):
            f32 = dict(dtype=torch.float32, device=dev)
            self.df32 = torch.empty((mb * self.gamma, VOCAB), **f32)
            self.dprobs = torch.empty((mb * self.gamma, VOCAB), **f32)
            self.tprobs = torch.empty((mb * self.width, VOCAB), **f32)
            self.ws_d = torch.empty(1 << 20, dtype=torch.uint8, device=dev)
            self.ws_t = torch.empty(1 << 20, dtype=torch.uint8, device=dev)
            self.out = self.k.TailOutputs(RING, mb, self.width, dev)
        self.cap_stream = torch.cuda.Stream(device=dev)
        self.branch = torch.cuda.Stream(device=dev)
        self.branch2 = torch.cuda.Stream(device=dev)
        self.pre_stream = torch.cuda.Stream(device=dev)
        self.proj_stream = torch.cuda.Stream(device=dev)
        self.pre_done = torch.cuda.Event()
        self.proj_done = torch.cuda.Event()
        self.branch3 = torch.cuda.Stream(device=dev)
        self.pools = {
            n: torch.cuda.graph_pool_handle() for n in ("tail", "pre", "proj", "kv")
        }
        logger.info(
            "Ergo tail graph bound for batch %s, in-graph projection %s: %s",
            sorted(self.sizes),
            sorted(self.head_sizes),
            vars(CFG),
        )
        return True

    def _find_relay(self, on_publish):
        from sglang.srt.managers import overlap_utils as ou

        self.relay_seen = True
        fm = getattr(getattr(on_publish, "func", None), "__self__", None)
        if (
            isinstance(on_publish, functools.partial)
            and type(fm) is ou.FutureMap
            and on_publish.func.__func__ is ou.FutureMap.publish
            and fm._relay is None
            and not fm.relay_bypass
            and not fm.needs_confidence_relay
            and not ou._DEBUG_ASSERT
            and fm.new_seq_lens_buf.dtype == torch.int64
            and fm.output_tokens_buf.dtype == torch.int64
        ):
            relay = ou.FutureRelayBuffers.__new__(ou.FutureRelayBuffers)
            relay.new_seq_lens = fm.new_seq_lens_buf
            relay.output_tokens = fm.output_tokens_buf
            relay.adopted = True
            relay.published_seq_lens = relay.published_bonus = None
            fm._relay = relay
            self.relay, self.future_map = relay, fm

    # ------------------------------------------------------------- graph bodies
    def _draw(self, b):
        b.u.uniform_()
        b.uf.uniform_()
        if b.noise is not None:
            b.noise.exponential_(1)

    def _draft_probs(self, b):
        self.k.expand_rows(b.dsrc, b.dsrc, b.dtemps, b.dtemps_unused, self.gamma)
        b.df32.copy_(b.dlogits)
        self.softmax(self.ws_d, b.df32, b.dtemps, b.dprobs)

    def _body(self, b, logits, hidden, pre, fused, relay, write=True, overlap=0):
        main = torch.cuda.current_stream()
        side = self.branch
        side.wait_stream(main)
        with torch.cuda.stream(side):
            self._draw(b)
            if pre == "inline" and not overlap:
                self._draft_probs(b)
        if overlap and pre == "inline":
            self.branch2.wait_stream(main)
            with torch.cuda.stream(self.branch2):
                self.k.widen_rows(b.dlogits, b.dsrc, b.df32, b.dtemps, self.gamma)
                self.softmax(self.ws_d, b.df32, b.dtemps, b.dprobs)
        if fused:
            self.branch2.wait_stream(main)
            with torch.cuda.stream(self.branch2), self.proj.scope():
                self.proj.full(hidden)
        if pre == "serial":
            self._draft_probs(b)
        self.softmax(self.ws_t, logits, b.temps, b.tprobs)
        probs = self.renorm(b.tprobs, b.top_ps)
        if probs is None:
            raise RuntimeError("Ergo tail graph: cluster top-p declined")
        main.wait_stream(side)
        early_bonus = bool(overlap) and self.sim is not None
        if early_bonus:
            # The simulated bonus reads only the target probabilities.
            self.branch3.wait_stream(main)
            with torch.cuda.stream(self.branch3):
                self.k.bonus_partials(probs, b.noise, self.sim, b.partials, self.width)
        if overlap and pre == "inline":
            main.wait_stream(self.branch2)
        self.chain(target_probs=probs.view(b.bs, self.width, VOCAB), **b.chain)
        kw = dict(candidates=b.candidates, prefix_lens=b.prefix)
        if relay:
            kw.update(
                req_slots=b.slots,
                relay_seq=self.relay.new_seq_lens,
                relay_bonus=self.relay.output_tokens,
            )
        if self.sim is not None:
            if early_bonus:
                main.wait_stream(self.branch3)
            else:
                self.k.bonus_partials(probs, b.noise, self.sim, b.partials, self.width)
            self.k.finalize(self.out, sim_len=self.sim, partials=b.partials, **kw)
        else:
            self.k.finalize(
                self.out,
                correct=b.correct,
                accept_index=b.accept_index,
                predicts=b.predicts,
                **kw,
            )
        if fused:
            main.wait_stream(self.branch2)
        if write and not overlap:
            self.proj.write(b.kv, b.positions, b.locs, b.commit_lens, self.width)
        return probs

    def _write_graph(self, b):
        if b.write_graph is None:
            stream = self.cap_stream
            stream.wait_stream(torch.cuda.current_stream())
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                graph,
                pool=self.pools["tail"],
                stream=stream,
                capture_error_mode="thread_local",
            ):
                self.proj.write(b.kv, b.positions, b.locs, b.commit_lens, self.width)
            torch.cuda.current_stream().wait_stream(stream)
            b.write_graph = graph
        return b.write_graph

    def _tail_graph(self, b, logits, hidden, pre, fused, relay, overlap=0):
        key = (logits.data_ptr(), hidden.data_ptr() if fused else 0, pre, relay)
        if overlap:
            key += (overlap,)
        g = b.graphs.get(key)
        if g is not None:
            return g[0]
        if self.num_graphs >= MAX_GRAPHS:
            return None
        rng = torch.cuda.get_rng_state(self.device)
        saved = None
        if relay:
            idx = b.slots.clone()
            saved = (
                idx,
                self.relay.new_seq_lens[idx],
                self.relay.output_tokens[idx],
            )
        body = functools.partial(
            self._body, b, logits, hidden, pre, fused, relay, overlap=overlap
        )
        try:
            # The warmup must leave the KV cache alone.
            stream = self.cap_stream
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                body(write=False)
                self.proj.write(
                    b.kv,
                    b.positions,
                    b.locs,
                    torch.zeros_like(b.commit_lens),
                    self.width,
                )
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                graph,
                pool=self.pools["tail"],
                stream=stream,
                capture_error_mode="thread_local",
            ):
                kept = body()
            torch.cuda.current_stream().wait_stream(stream)
        finally:
            torch.cuda.set_rng_state(rng, self.device)
            self.out.counter.fill_(self.slot)
            if saved is not None:
                idx, seq, tok = saved
                self.relay.new_seq_lens[idx] = seq
                self.relay.output_tokens[idx] = tok
        b.graphs[key] = (graph, kept, logits, hidden)
        self.num_graphs += 1
        if len(b.graphs) == 1:
            logger.info(
                "Ergo tail graph captured bs=%d pre=%s fused=%s relay=%s overlap=%d",
                b.bs,
                pre,
                fused,
                relay,
                overlap,
            )
        return graph

    def _proj_graph(self, b, hidden, mode):
        key = (hidden.data_ptr(), mode)
        g = b.proj_graphs.get(key)
        if g is None:
            proj = self.proj
            with proj.scope():
                if mode == "green":
                    green = self.ex._commit_side_stream(self.device)
                    g1, x = _capture(lambda: proj.fc(hidden), green, self.pools["proj"])
                    g2, _ = _capture(
                        lambda: proj.project_kv(x), self.proj_stream, self.pools["kv"]
                    )
                    g = ((green, g1), (self.proj_stream, g2), x, hidden)
                else:
                    g1, _ = _capture(
                        lambda: proj.full(hidden), self.proj_stream, self.pools["kv"]
                    )
                    g = ((self.proj_stream, g1), None, None, hidden)
            b.proj_graphs[key] = g
        return g

    # ---------------------------------------------------------------- per step
    def forward_decode(self, batch, on_publish, *args, **kwargs):
        if self.ready is None:
            self.ready = self._setup()
        if self.ready and not self.relay_seen and on_publish is not None:
            self._find_relay(on_publish)
        self.on_publish = on_publish
        self.step = self.done = None
        if self.relay is not None:
            self.relay.published_seq_lens = self.relay.published_bonus = None
        return self._decode(batch, on_publish, *args, **kwargs)

    def _eligible(self, batch, bs, cfg):
        if not cfg.on or bs not in self.sizes or bs > cfg.max_bs:
            return False
        info = batch.sampling_info
        f = info.facts
        return (
            f.need_top_p
            and not (
                f.any_greedy
                or f.need_top_k
                or f.need_min_p
                or f.seeded
                or f.penalties
                or f.logit_bias
                or f.custom_logit_processor
                or f.watermark
                or f.sanitize
            )
            and not batch.return_logprob
            and info.sampling_mask_batch_indices is None
            and batch.hisparse_coordinator is None
            and batch.beam_tail is None
            and len(batch.reqs) == bs
            and batch.seq_lens.dtype == torch.int64
        )

    def run_non_compact(self, *, batch, draft_input, verify_ids_2d, verify_window):
        self.step = None
        cfg = CFG if CROSS is None else CROSS.cfg()
        bs = verify_ids_2d.shape[0]
        b = None
        if self.ready and self._eligible(batch, bs, cfg):
            b = self.batches.get(bs)
            if b is None:
                with torch.inference_mode(False):
                    b = self.batches[bs] = _Batch(self, bs)
            if b.verified is False:
                b = None
        if b is not None:
            info = batch.sampling_info
            if b.params_src[0] is not info.temperatures or (
                b.params_src[1] is not info.top_ps
            ):
                self.k.expand_rows(
                    info.temperatures.view(-1),
                    info.top_ps,
                    b.temps,
                    b.top_ps,
                    self.width,
                )
                b.params_src = (info.temperatures, info.top_ps)
            if cfg.pre == "side" and b.verified:
                if b.pre_graph is None:
                    b.pre_graph = _capture(
                        lambda: self._draft_probs(b),
                        self.pre_stream,
                        self.pools["pre"],
                    )[0]
                self.pre_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(self.pre_stream):
                    b.pre_graph.replay()
                    self.pre_done.record(self.pre_stream)
                self.pre_pending = True
        result = self._run(
            batch=batch,
            draft_input=draft_input,
            verify_ids_2d=verify_ids_2d,
            verify_window=verify_window,
        )
        if b is not None:
            self.step = self._plan(b, cfg, batch, verify_window, verify_ids_2d, result)
        if self.step is None and self.pre_pending:
            self._join_pre()
        return result

    def _plan(self, b, cfg, batch, window, ids, result):
        out = result.logits_output
        logits, hidden = out.next_token_logits, out.hidden_states
        r = self.runner
        if not (
            result.can_run_cuda_graph
            and r.bs == b.bs
            and r.raw_bs == b.bs
            and logits is not None
            and hidden is not None
            and out.next_token_logits_vocab_shard is None
            and logits.shape == (b.rows, VOCAB)
            and logits.dtype == torch.float32
            and logits.is_contiguous()
            and hidden.shape[0] == b.rows
            and hidden.dtype == torch.bfloat16
            and hidden.is_contiguous()
        ):
            return None
        if b.verified is None:
            locs = self.ex.kv_injector.ids_for(window.iteration_ids)
            same = all(
                torch.equal(x.reshape(-1).long(), y.reshape(-1).long())
                for x, y in (
                    (b.candidates, ids),
                    (b.prefix, batch.seq_lens),
                    (b.slots, batch.req_pool_indices),
                    (b.locs, locs),
                    (b.positions, window.positions_2d),
                )
            )
            b.verified = _agree(same)
            if not b.verified:
                logger.warning(
                    "Ergo tail graph: graph inputs differ at bs=%d, staying eager",
                    b.bs,
                )
                return None
            if CFG.exact:
                b.verified = self._exact_projection(b, hidden)
                if not b.verified:
                    return None
        in_head = b.bs in self.head_sizes and (CROSS is None or CROSS.head_replayed())
        mode = cfg.proj
        if in_head:
            mode = "head"
        elif mode == "head":
            mode = "plain"
        pre = cfg.pre
        if pre == "side" and not self.pre_pending:
            pre = "inline"
        relay = bool(
            cfg.relay
            and self.relay is not None
            and self.on_publish is not None
            and self.on_publish.args[0] is batch.req_pool_indices
        )
        return SimpleNamespace(
            b=b,
            cfg=cfg,
            mode=mode,
            pre=pre,
            relay=relay,
            logits=logits,
            hidden=hidden,
            window=window,
            batch=batch,
        )

    def _exact_projection(self, b, hidden):
        """Collective, once per batch size: whether the graphed projection
        reproduces the replicated fc and the inline K/V projection bit for bit."""
        from sglang.srt.speculative.dspark_components import ergo_exact_columns

        green = self.ex._commit_side_stream(self.device)
        first, second, x, _ = self._proj_graph(b, hidden, "green")
        main = torch.cuda.current_stream()
        with self.proj.scope():
            if not ergo_exact_columns.exact(
                self.model, hidden, green, self.proj.fc, "graph"
            ):
                return False
            prev = main
            for stream, graph in (first, second):
                stream.wait_stream(prev)
                with torch.cuda.stream(stream):
                    graph.replay()
                prev = stream
            main.wait_stream(prev)
            green.wait_stream(main)
            with torch.cuda.stream(green):
                ref = self.model.project_target_hidden(hidden)
            main.wait_stream(green)
            kv = self.proj.bundle.project(ref)
            bad = ergo_exact_columns._differ(x, ref) + ergo_exact_columns._differ(
                b.kv, kv
            )
        ok = _agree(bad == 0)
        if not ok:
            logger.warning(
                "Ergo tail graph: graphed projection differs at bs=%d, staying eager",
                b.bs,
            )
        return ok

    def _join_pre(self):
        if self.pre_pending:
            torch.cuda.current_stream().wait_event(self.pre_done)
            self.pre_pending = False

    def _join_proj(self):
        if self.proj_pending:
            torch.cuda.current_stream().wait_event(self.proj_done)
            self.proj_pending = False

    def begin_commit_projection(self, **kwargs):
        st = self.step
        if st is None:
            return self._begin(**kwargs)
        ex = self.ex
        ex._pending_commit_kv = ex._pending_commit_hidden = None
        if hasattr(ex, "_pending_bundle_kv"):
            ex._pending_bundle_kv = None
        if st.mode in ("green", "plain"):
            first, second, _, _ = self._proj_graph(st.b, st.hidden, st.mode)
            prev = torch.cuda.current_stream()
            for part in (first, second):
                if part is None:
                    break
                stream, graph = part
                stream.wait_stream(prev)
                with torch.cuda.stream(stream):
                    graph.replay()
                prev = stream
            self.proj_done.record(prev)
            self.proj_pending = True

    def _fallback(self, st, kwargs):
        """Serve a planned step eagerly after all."""
        if st.mode == "fused":
            # The fused projection is collective: one rank cannot leave it alone.
            raise RuntimeError("Ergo tail graph: late fallback in fused mode")
        self._join_pre()
        self._join_proj()
        self.step = None
        self.stats["fallback"] += 1
        return self._accept(**kwargs)

    def accept_and_finalize(self, **kwargs):
        st = self.step
        if st is None:
            return self._accept(**kwargs)
        b = st.b
        info = kwargs["sampling_info"]
        block = kwargs["draft_block"]
        if (
            kwargs.get("owned_rows")
            or kwargs["folded_accept"]
            or kwargs["layout"] is not None
            or kwargs["target_logits"].data_ptr() != st.logits.data_ptr()
            or info is not st.batch.sampling_info
            or (
                self.sim is not None
                and kwargs["simulate_bonus_sampling_info"] is not info
            )
            or block.corrected_logits is None
            or block.corrected_logits.data_ptr() != b.dlogits.data_ptr()
            or block.temperatures.data_ptr() != b.dsrc.data_ptr()
            or kwargs["prefix_lens"].shape[0] != b.bs
        ):
            return self._fallback(st, kwargs)
        fused = st.mode == "fused"
        cfg = st.cfg
        overlap = int(bool(cfg.overlap) and st.mode == "green" and self.proj_pending)
        checking = b.checked < cfg.check and b.served % cfg.check_every == 0
        graph = self._tail_graph(
            b, st.logits, st.hidden, st.pre, fused, st.relay, overlap
        )
        if graph is None:
            return self._fallback(st, kwargs)
        write = self._write_graph(b) if overlap else None
        self._join_pre()
        if not overlap or checking:
            self._join_proj()
        ref = None
        if checking:
            ref = self._reference(st, kwargs)
        graph.replay()
        if overlap:
            self._join_proj()
            write.replay()
        slot = self.slot
        self.slot = (slot + 1) % RING
        accept = b.accepts[slot]
        self.done = (accept, b.blocks[slot])
        if st.relay:
            self.relay.published_seq_lens = accept.new_seq_lens
            self.relay.published_bonus = accept.bonus_tokens
        b.served += 1
        self.stats["served"] += 1
        if ref is not None:
            self._compare(st, ref, accept, b.blocks[slot], kwargs)
        return accept

    def commit_hidden(self, **kwargs):
        if self.done is not None:
            self.step = None
            return None
        return self._commit(**kwargs)

    def block_accept_lens(self, *, accept, folded_accept, bs):
        done = self.done
        if done is not None and done[0] is accept:
            self.done = None
            return done[1]
        return self._block(accept=accept, folded_accept=folded_accept, bs=bs)

    # -------------------------------------------------------------- diagnostics
    def _reference(self, st, kwargs):
        rng = torch.cuda.get_rng_state(self.device)
        ref = self._accept(**kwargs)
        ref = SimpleNamespace(
            **{
                n: getattr(ref, n).clone()
                for n in (
                    "num_correct_drafts",
                    "bonus_tokens",
                    "cap_trim_lens",
                    "accept_lens",
                    "new_seq_lens",
                    "tokens",
                )
            }
        )
        ref.rng = torch.cuda.get_rng_state(self.device)
        torch.cuda.set_rng_state(rng, self.device)
        return ref

    def _compare(self, st, ref, accept, block, kwargs):
        b = st.b
        b.checked += 1
        self.stats["checked"] += 1
        bad = [
            n
            for n in (
                "num_correct_drafts",
                "bonus_tokens",
                "cap_trim_lens",
                "accept_lens",
                "new_seq_lens",
                "tokens",
            )
            if getattr(ref, n).dtype != getattr(accept, n).dtype
            or not torch.equal(getattr(ref, n), getattr(accept, n))
        ]
        if not torch.equal(block, ref.num_correct_drafts + 1 + ref.cap_trim_lens):
            bad.append("block")
        if not torch.equal(ref.rng, torch.cuda.get_rng_state(self.device)):
            bad.append("rng")
        locs = self.ex.kv_injector.ids_for(st.window.iteration_ids)
        for n, x, y in (
            ("ids", b.candidates, kwargs["verify_ids_2d"]),
            ("prefix", b.prefix, kwargs["prefix_lens"]),
            ("slots", b.slots, st.batch.req_pool_indices),
            ("locs", b.locs, locs),
            ("pos", b.positions, st.window.positions_2d),
        ):
            if not torch.equal(x.reshape(-1).long(), y.reshape(-1).long()):
                bad.append(n)
        if st.relay and not (
            torch.equal(self.relay.new_seq_lens[b.slots], ref.new_seq_lens)
            and torch.equal(self.relay.output_tokens[b.slots], ref.bonus_tokens)
        ):
            bad.append("relay")
        # The projection against the stock calls on the stock streams.
        mine = b.kv.clone()
        green = self.ex._commit_side_stream(self.device)
        main = torch.cuda.current_stream()
        green.wait_stream(main)
        with self.proj.scope():
            with torch.cuda.stream(green):
                x = (
                    self.model.project_target_hidden(st.hidden)
                    if CFG.exact
                    else self.model.project_target_hidden_tp_columns(st.hidden)
                )
            main.wait_stream(green)
            kv = self.proj.bundle.project(x)
        diff = (mine.float() - kv.float()).norm() / kv.float().norm().clamp_min(1e-9)
        exact = bool(torch.equal(mine.view(torch.int16), kv.view(torch.int16)))
        if not float(diff) < 1e-2 or (CFG.exact and not exact):
            bad.append("kv")
        if bad:
            self.stats["mismatch"] += 1
        logger.info(
            "Ergo tail graph check bs=%d n=%d mode=%s pre=%s relay=%s bad=%s "
            "kv_exact=%s kv_rel=%.2e accept=%s",
            b.bs,
            b.checked,
            st.mode,
            st.pre,
            st.relay,
            ",".join(bad) or "-",
            exact,
            float(diff),
            ref.accept_lens.tolist(),
        )


def bind_tail_graph(worker):
    """Collective over the TP group, before graph capture."""
    global INSTANCE
    from sglang.srt.layers.logits_processor import LogitsProcessor
    from sglang.srt.models.dspark import DSparkDraftModel
    from sglang.srt.runtime_context import get_exec, get_parallel, get_schedule
    from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite
    from sglang.srt.utils.invariants import resolve_level

    if worker._is_pd_prefill:
        return None
    ex = worker._verify_executor
    mr = worker.model_runner
    processor = getattr(mr.model, "logits_processor", None)
    model = worker.draft_model
    grid = [int(b) for b in (get_exec().graph.cuda_graph_config.decode.bs or [])]
    width = ex.verify_num_draft_tokens
    sizes = [b for b in grid if 1 <= b <= int(CFG.max_bs) and b * width <= 320]
    checks = {
        "runtime": worker._runtime is None
        and worker._verify_epilogue is None
        and worker._sampling_accept_graph is None
        and worker._decode_graph_allowed
        and mr.decode_graph_runner_cls is None,
        "layout": worker._verify_planner.mode_value == "static"
        and get_parallel().pp_size == 1
        and not get_parallel().attn_dp_enabled
        and get_schedule().launches_before_result
        and worker.draft_parallel_layout.tp_group is None,
        "sampler": envs.SGLANG_OPT_SPEC_VERIFY_FAST_PROBS.get()
        and not ex._block_verification
        and not ex._tp_sync.enabled(SpecTpSyncSite.DSPARK_ACCEPT_SAMPLE)
        and not worker._greedy_draft
        and not worker._simulate_acc_greedy
        and (
            ex._simulated_num_correct_drafts is None
            or envs.SGLANG_OPT_DSPARK_SIM_BONUS_FROM_ACCEPT_PROBS.get()
        ),
        "model": type(processor) is LogitsProcessor
        and getattr(processor.config, "model_type", None) == "ergo"
        and processor.vocab_size == VOCAB
        and not processor.sharded_verify
        and not processor.defer_verify_gather
        and processor.verify_lm_head is None
        and not processor.return_full_logits,
        "draft": type(model) is DSparkDraftModel
        and getattr(model, "_commit_proj_gatherer", None) is not None
        and model.fc.bias is None
        and not getattr(model, "is_mrope_enabled", False),
        "shape": width == ex.gamma + 1 and 1 <= ex.gamma <= 15 and bool(sizes),
        "debug": not envs.SGLANG_ENABLE_NAN_LOGITS_CHECK.get()
        and int(resolve_level()) == 0
        and not envs.SGLANG_DSPARK_DEBUG_CONFIDENCE_METRICS.get()
        and not envs.SGLANG_DSPARK_BLOCK_ACCEPT_ESTIMATE_PATH.get()
        and not envs.SGLANG_DSPARK_BLOCK_ACCEPT_ONLINE_INTERVAL.get()
        and not envs.SGLANG_DSPARK_STS_COLLECT_PATH.get(),
    }
    failed = [n for n, ok in checks.items() if not ok]
    softmax = None
    device = torch.device("cuda", torch.cuda.current_device())
    if not failed:
        try:
            from sglang.kernels.ops.sampling.top_p_renorm_cluster import (
                top_p_renorm_probs_cluster,
            )

            softmax = _Softmax(device)
            probe = torch.full((width, VOCAB), 1.0 / VOCAB, device=device)
            top_p = torch.full((width,), 0.99, device=device)
            if (
                not softmax.self_check(device, width)
                or top_p_renorm_probs_cluster(probe, top_p) is None
            ):
                failed.append("kernels")
        except Exception:  # noqa: BLE001
            logger.warning("Ergo tail graph: kernel setup failed", exc_info=True)
            failed.append("kernels")
    if not _agree(not failed):
        logger.warning("Ergo tail graph off: unsupported %s", failed)
        return None
    tail = INSTANCE = TailGraph(worker, sizes, device, softmax)
    tail.install()
    return tail
