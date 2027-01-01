"""Graph the rank-local portion of DSpark top-p verification.

The target mask, peer exchange and result collective stay outside capture.
A single executor serializes captures and replays. Each graph lives at its
actual request count so that truncation plans and the CUDA RNG draws match
eager evaluation. No speculative rows are padded inside the graph.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import torch

logger = logging.getLogger(__name__)


class _LocalReplay:
    def __init__(self, inputs, plan):
        self.graph = torch.cuda.CUDAGraph()
        self.staging = tuple(torch.empty_like(t) for t in inputs)
        self.plan = plan
        self.packed = None

    def copy(self, inputs):
        for dest, value in zip(self.staging, inputs):
            dest.copy_(value)


class DSparkRowGraph:
    """One graph per exact batch. Only small parameters change each step.

    Keep the first pair of large buffers alive and require their addresses
    for replay. Eager draft proposals and replaced buffers still work,
    without letting temporary tensors accumulate in the graph cache.
    """

    def __init__(self):
        self.references = None
        self.pool = None
        self.stream = None
        self.graphs = {}
        self.warmed = set()
        self.replays = 0

    def try_run(self, region, args):
        block = args["draft_block"]
        info = args["sampling_info"]
        target = args["target_logits"]
        draft = block.corrected_logits
        candidates = args["candidates"]
        simulated = args["simulated_len"]
        bs = candidates.shape[0]
        if (
            args["cutoff_verify_lens"] is not None
            or block.greedy_draft
            or block.vocab_shard is not None
            or draft is None
            or draft.dtype != torch.bfloat16
            or not draft.is_contiguous()
            or not target.is_contiguous()
            or draft.shape != (bs, args["gamma"], target.shape[1])
            or target.shape[0] != bs * args["verify_num_draft_tokens"]
            or torch.cuda.is_current_stream_capturing()
        ):
            return None
        if self.references is None:
            self.references = (target, draft)
        x, y = self.references
        if (
            target.data_ptr() != x.data_ptr()
            or draft.data_ptr() != y.data_ptr()
            or target.device != x.device
            or draft.device != y.device
        ):
            return None

        # Resolve_verify_rows already excludes truncation other than top-p,
        # per-request seeding and all modifiers except the applied grammar.
        inputs = (candidates, info.temperatures, info.top_ps, block.temperatures)
        if simulated is not None:
            inputs += (simulated,)
        plan = tuple((t.shape, t.dtype) for t in inputs)
        replay = self.graphs.get(bs)
        if replay is None:
            if bs not in self.warmed:
                # Warm the exact local shape, including its Renorm and Triton
                # dispatches, and initialize any persistent scratch eagerly.
                self.warmed.add(bs)
                return None
            if self.pool is None:
                self.pool = torch.cuda.graph_pool_handle()
                self.stream = torch.cuda.Stream(device=target.device)
            replay = _LocalReplay(inputs, plan)
            replay.copy(inputs)
            self._capture(replay, region, args)
            self.graphs[bs] = replay
            logger.info("Captured DSpark TP top-p local graph for batch %d", bs)
        else:
            if replay.plan != plan:
                return None
            replay.copy(inputs)
        replay.graph.replay()
        self.replays += 1
        if self.replays == 2:
            logger.info("Replayed DSpark TP top-p local graph twice")
        return replay.packed

    def _capture(self, replay, region, args):
        tensors = replay.staging
        local = dict(
            args,
            candidates=tensors[0],
            sampling_info=SimpleNamespace(
                temperatures=tensors[1],
                top_ps=tensors[2],
                facts=args["sampling_info"].facts,
            ),
            draft_block=SimpleNamespace(
                greedy_draft=False,
                vocab_shard=None,
                corrected_logits=args["draft_block"].corrected_logits,
                temperatures=tensors[3],
            ),
            simulated_len=tensors[4] if len(tensors) == 5 else None,
        )
        # Capture only enqueues nodes. Replay and staging run on the caller's
        # stream. Avoid cuda.graph's process-wide synchronize and cache clear.
        with torch.cuda.stream(self.stream):
            replay.graph.capture_begin(
                pool=self.pool, capture_error_mode="thread_local"
            )
            try:
                replay.packed = region(**local)
            finally:
                replay.graph.capture_end()
