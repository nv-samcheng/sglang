# SPDX-License-Identifier: Apache-2.0
"""Online expert placement for Ergo MegaMoE (SGLANG_OPT_ERGO_EXPERT_BALANCE).

MegaMoE waits for its busiest rank. Ergo's routing load per expert is skewed and
stable over many decode steps, so most of that imbalance belongs to the placement
of experts on ranks. This module starts from the checkpoint order and moves whole
experts between ranks, in pairs, using only route counts observed while serving.

- Decode-sized launches add the rows each local expert received to an int32
  counter (DeepGEMM's ``cumulative_local_expert_recv_stats``), inside CUDA graphs.
- Every ``interval`` forwards the counters are summed over ranks and copied to the
  host without blocking. A fixed number of forwards later every rank plans the
  same swaps from the same integers and applies one layer per forward.
- A swap exchanges the packed weights and scales of two experts byte for byte,
  refills MegaMoE's copy of the per-expert gains in the new order, and updates a
  [num_experts] logical-to-physical table that pre-dispatch applies. The router,
  its top-k and the model's own gain tensor stay in checkpoint order, so an
  expert path with its own copy of the weights (TP-sharded experts) is unaffected.

With ``SGLANG_OPT_ERGO_EXPERT_BALANCE_PREFILL`` the placement is learned from
prefill instead: only prefill-sized launches are counted, a round starts after a
number of prefill tokens, and the counts are scaled to one reference pass size.

All state advances once per target forward, which every EP rank runs in lockstep.
"""

from __future__ import annotations

import hashlib
import inspect
import logging
import math
import os
import pathlib
import tempfile
import time

import numpy as np
import torch
import torch.distributed as dist

from sglang.srt.environ import ERGO_STRICT_RUNTIME

logger = logging.getLogger(__name__)

# Only MegaMoE's own weights and gain copy move. Other expert paths that keep
# their weights separately and read ``expert_output_norm.scale`` check this.
KEEPS_LOGICAL_GAINS = True

# Per-rank MegaMoE cost on GB300 in ns, fitted to EP8/16/32 microbenchmarks:
# (per active expert, per extra M tile) by BLOCK_M, plus a per-row term.
_TILE_NS = {
    16: (4770, 2220),
    64: (4920, 3010),
    128: (5400, 4020),
    192: (6200, 5650),
    240: (6450, 7140),
}
_ROW_NS = 15
# Forwards between the counter snapshot and reading it on the host.
_READ_DELAY = 4

# Prefill mode: the pass size (global tokens) the counts are scaled to, the
# modelled gain in ns a swap must bring while converging and afterwards, the
# tokens before the first round, and the layers moved after one prefill pass.
_PREFILL_REF_TOKENS = 8192
_PREFILL_GAIN_NS = (5000, 10000)
_PREFILL_FIRST_TOKENS = 65536
_PREFILL_LAYERS = 4
# Decode mode, once converged: a layer moves only if that lowers its modelled
# busiest-rank cost by this many percent (and 1.5 us). Moving a layer stalls
# serving for about 1.5 ms.
_SETTLED_GAIN_PCT = 6
_SETTLED_GAIN_NS = 1500
# Diagnostic request-id prefix (SGLANG_OPT_ERGO_EXPERT_BALANCE_DIAG).
_DIAG = "g45diag-"
_DIAG_CMDS = ("stock", "live", "learn")


# Fixed point: rows per step are carried in 1/_Q rows.
_Q = 256
# 1 - exp(-x / 1.5) in 1/1024 for x = i / 4 rows. Rows of one request arrive
# together, so an expert is hit less often than independent rows would imply.
_HIT = np.array(
    [
        0,
        157,
        290,
        403,
        498,
        579,
        647,
        705,
        754,
        796,
        831,
        860,
        885,
        907,
        925,
        940,
        953,
        964,
        973,
        981,
        987,
        993,
        998,
        1002,
        1005,
        1008,
        1011,
        1013,
        1014,
        1016,
        1017,
        1018,
        1019,
    ],
    dtype=np.int64,
)


def block_m(tokens: int, num_experts: int, top_k: int, num_ranks: int) -> int:
    """DeepGEMM's automatic BLOCK_M for ``tokens`` global rows, in integers."""
    picks = tokens * top_k
    if picks <= 2 * num_experts:
        return 16
    if picks <= 24 * num_experts:
        return 64
    expected = picks // num_experts
    cover = expected + math.isqrt(expected)
    blocks = -(-cover // 240)
    if blocks == 1 and cover > 192 and num_experts // num_ranks < 14:
        blocks = 2
    for m in (64, 128, 192, 240):
        if blocks * m >= cover:
            break
    return m


def expert_cost(rows: np.ndarray, m: int) -> np.ndarray:
    """Expected ns per step of experts receiving ``rows`` / _Q rows per step.
    Half is the modelled cost and half is proportional to rows, which tracks the
    busiest rank better. Integer arithmetic: every rank gets the same plan."""
    active, extra = _TILE_NS[m]
    rows = np.asarray(rows, dtype=np.int64)
    hit = _HIT[np.minimum(rows * 4 // _Q, len(_HIT) - 1)]
    tile = m * _Q
    # Smoothed number of extra tiles, in 1/1024.
    u = np.minimum(rows, tile) * 1024 // tile
    more = np.where(rows > tile, rows * 1024 // tile - 512, (u * u // 1024) * u // 2048)
    model = (active * hit + extra * more) // 1024 + _ROW_NS * rows // _Q
    linear = (_ROW_NS * m + extra) * rows // tile
    return (model + linear) // 2


def plan_swaps(
    cost: np.ndarray,
    num_local: int,
    max_swaps: int,
    min_gain: int,
    per_rank: int = 4,
) -> list[tuple[int, int]]:
    """Disjoint (heavy slot, light slot) exchanges that lower the busiest ranks'
    cost. ``cost`` is per physical slot. Each slot moves at most once and each
    rank takes part in at most ``per_rank`` swaps."""
    ranks = len(cost) // num_local
    grid = np.asarray(cost, dtype=np.int64).reshape(ranks, num_local).copy()
    load = grid.sum(1)
    free = np.ones((ranks, num_local), dtype=bool)
    used = np.zeros(ranks, dtype=np.int64)
    never = np.iinfo(np.int64).max
    swaps = []
    while len(swaps) < max_swaps:
        order = np.argsort(-load, kind="stable")
        light = [int(r) for r in order[::-1] if used[r] < per_rank][:8]
        if not light:
            break
        lb = grid[light][:, None, :]  # [k, 1, n]
        best = None
        for a in (int(r) for r in order[:3]):
            if used[a] >= per_rank:
                break
            gap = load[a] - load[light]
            if gap[0] < 2 * min_gain:
                break
            d = grid[a][None, :, None] - lb
            peak = np.maximum(load[a] - d, load[light][:, None, None] + d)
            ok = (d > 0) & (d < gap[:, None, None])
            ok &= free[a][None, :, None] & free[light][:, None, :]
            peak = np.where(ok, peak, never)
            k, i, j = np.unravel_index(int(np.argmin(peak)), peak.shape)
            if peak[k, i, j] <= load[a] - min_gain:
                best = (a, light[k], int(i), int(j))
                break
        if best is None:
            break
        a, b, i, j = best
        delta = int(grid[a, i] - grid[b, j])
        grid[a, i], grid[b, j] = grid[b, j], grid[a, i]
        load[a] -= delta
        load[b] += delta
        free[a, i] = free[b, j] = False
        used[a] += 1
        used[b] += 1
        swaps.append((a * num_local + i, b * num_local + j))
    return swaps


def order_slots(cost: np.ndarray, num_local: int, src: np.ndarray, min_gain: int):
    """Move each rank's heaviest expert to its first slot, where MegaMoE starts
    it earliest. ``src[p]`` is the pre-move slot feeding slot p; updated in place.
    Returns the number of ranks reordered."""
    moved = 0
    for r in range(len(cost) // num_local):
        lo = r * num_local
        block = cost[lo : lo + num_local]
        k = int(np.argmax(block))
        if k and block[k] - block[0] >= min_gain:
            cost[lo], cost[lo + k] = cost[lo + k], cost[lo]
            src[lo], src[lo + k] = src[lo + k], src[lo]
            moved += 1
    return moved


def sort_slots(cost: np.ndarray, num_local: int, min_gain: int, top: int = 4):
    """``src[p]``: the slot feeding slot p once each rank's ``top`` heaviest
    experts lead in descending order. A rank keeps its order while that would
    bring less than ``min_gain`` forward. Returns (src, ranks reordered)."""
    src, moved = np.arange(len(cost)), 0
    top = min(top, num_local)
    for lo in range(0, len(cost), num_local):
        block = cost[lo : lo + num_local]
        lead = np.argsort(-block, kind="stable")[:top]
        if (block[lead] - block[:top]).sum() < min_gain:
            continue
        order, where = list(range(num_local)), list(range(num_local))
        for i, e in enumerate(lead.tolist()):
            j, other = where[e], order[i]
            order[i], order[j] = e, other
            where[e], where[other] = i, j
        src[lo : lo + num_local] = lo + np.array(order)
        moved += 1
    return src, moved


def _slot_bytes(t: torch.Tensor, num_local: int) -> torch.Tensor:
    """[num_local, bytes] uint8 view of an expert-major tensor whose per-expert
    blocks are dense."""
    if t.shape[0] != num_local:
        raise ValueError(f"Expected {num_local} experts, got shape {tuple(t.shape)}")
    per = t[0].numel()
    span, dense = 1, t.stride(0) == per
    for stride, size in sorted(zip(t.stride()[1:], t.shape[1:])):
        if size > 1:
            dense = dense and stride == span
            span *= size
    if not dense:
        raise ValueError(
            f"Expert tensor {tuple(t.shape)} strides {t.stride()} is not dense per expert"
        )
    flat = t.as_strided((num_local, per), (per, 1))
    return flat.view(torch.uint8)


def _upload(values, dtype, device) -> torch.Tensor:
    host = torch.as_tensor(np.asarray(values), dtype=dtype)
    if device.type != "cuda":
        return host
    return host.pin_memory().to(device, non_blocking=True)


class _PeerExchange:
    """Moves staged experts between ranks by reading peers' symmetric memory.
    An NCCL all-to-all would open connections between every pair of ranks, which
    holds several GB per GPU."""

    def __init__(self, group, slots: int, width: int, device):
        import torch.distributed._symmetric_memory as symm_mem

        self.group, self.rank, self.ranks = group, group.rank(), group.size()
        self.storage = symm_mem.empty(
            (slots * width,), dtype=torch.uint8, device=device
        )
        self.handle = symm_mem.rendezvous(self.storage, group=group)
        self.peers = [
            self.handle.get_buffer(r, [slots, width], torch.uint8)
            for r in range(self.ranks)
        ]
        self.tx = self.peers[self.rank]
        self.fence = torch.zeros(1, dtype=torch.int32, device=device)
        # Self-test: every rank reads its neighbours' marks.
        self.tx[0, :64].fill_(self.rank + 1)
        self._barrier()
        probe = torch.stack(
            [self.peers[(self.rank + d) % self.ranks][0, :64].clone() for d in (1, -1)]
        )
        self._barrier()
        want = [(self.rank + d) % self.ranks + 1 for d in (1, -1)]
        if not all(bool((probe[i] == w).all()) for i, w in enumerate(want)):
            raise RuntimeError("Ergo expert balance: peer memory self-test failed")

    def _barrier(self):
        # Ordered on this stream behind the copies. It runs on the connections
        # the counter all-reduce uses and works at every EP width.
        dist.all_reduce(self.fence, group=self.group)

    def run(self, pulls, deliver):
        """``pulls``: (source rank, source staging slot, tag) for this rank, after
        every rank filled its ``tx``. Calls ``deliver(tag, bytes)``."""
        self._barrier()
        for src, slot, tag in pulls:
            deliver(tag, self.peers[src][slot])
        self._barrier()


class _CollectiveExchange:
    """The same exchange over all_to_all_single (CPU tests, or on request)."""

    def __init__(self, group, slots: int, width: int, device):
        self.group, self.rank, self.ranks = group, group.rank(), group.size()
        self.tx = torch.empty((slots, width), dtype=torch.uint8, device=device)
        self.rx = torch.empty_like(self.tx)
        # Connect every pair of ranks now: the first uneven exchange otherwise
        # stalls serving for seconds.
        warm = torch.zeros((self.ranks, 1024), dtype=torch.uint8, device=device)
        ones = [1] * self.ranks
        dist.all_to_all_single(
            torch.empty_like(warm),
            warm,
            output_split_sizes=ones,
            input_split_sizes=ones,
            group=group,
        )

    def run(self, pulls, deliver, send):
        recv = [0] * self.ranks
        for src, _, _ in pulls:
            recv[src] += 1
        rx = self.rx[: len(pulls)]
        dist.all_to_all_single(
            rx,
            self.tx[: sum(send)],
            output_split_sizes=recv,
            input_split_sizes=send,
            group=self.group,
        )
        for i, (_, _, tag) in enumerate(pulls):
            deliver(tag, rx[i])


class LayerPlacement:
    """What one MoE layer exposes to the MegaMoE launch path."""

    def __init__(
        self, module, table: torch.Tensor, counts: torch.Tensor, gain: torch.Tensor
    ):
        self.module = module
        self.table = table  # int32 [num_experts] logical -> physical
        self.counts = counts  # int32 [num_local] rows received per local slot
        self.gain = gain  # [num_local, hidden] per-expert gains in slot order


class ErgoExpertBalance:
    def __init__(
        self,
        modules,
        group,
        *,
        interval: int = 1000,
        max_swaps: int = 8,
        max_rows: int = 256,
        min_gain_ns: int = 500,
        layers_per_pass: int = 1,
        verify: bool = False,
        reorder: bool = True,
        prefill_tokens: int = 0,
        prefill_min_tokens: int = 1024,
        diag: bool = False,
        transport: str = "auto",
    ):
        self.modules = list(modules)
        self.group = group
        self.ranks, self.rank = group.size(), group.rank()
        first = self.modules[0]
        self.num_experts = first.expert_output_norm.scale.shape[0]
        self.num_local = self.num_experts // self.ranks
        self.top_k = first.experts.top_k
        # A round must finish well inside the next window.
        self.interval = max(interval, 2 * len(self.modules) + _READ_DELAY)
        self.max_swaps, self.max_rows = max_swaps, max_rows
        self.min_gain_ns = min_gain_ns
        self.layers_per_pass = max(layers_per_pass, 1)
        self.verify, self.reorder = verify, reorder
        # Prefill mode: learn from launches of at least prefill_min_tokens rows.
        self.prefill_tokens = max(prefill_tokens, 0)
        self.min_rows = -(-max(prefill_min_tokens, 1) // self.ranks)
        self.min_tokens = self.min_rows * self.ranks
        self.read_delay = 2 if self.prefill_tokens else _READ_DELAY
        self.fused_gate = None  # fused gate taking phys_ids, when available
        self.diag = diag
        self.frozen = False
        self.learned = None
        # Under attention DP only one group sees a request id: share commands.
        self.diag_shared = False
        self.diag_tick, self.diag_cmd = 0, 0

        device = self.device = first.expert_output_norm.scale.device
        n = len(self.modules)
        self.tables = (
            torch.arange(self.num_experts, dtype=torch.int32, device=device)
            .repeat(n, 1)
            .contiguous()
        )
        # One row per layer over all physical slots; each rank fills its slice.
        self.counts = torch.zeros(
            (n, self.num_experts), dtype=torch.int32, device=device
        )
        lo = self.rank * self.num_local
        self.payloads = []
        for i, module in enumerate(self.modules):
            ex = module.experts
            tensors = (*ex.mega_l1_weights, *ex.mega_l2_weights)
            self.payloads.append([_slot_bytes(t, self.num_local) for t in tensors])
            local = slice(lo, lo + self.num_local)
            module.expert_balance = LayerPlacement(
                module,
                self.tables[i],
                self.counts[i, local],
                module.expert_output_norm.scale.data[local].clone(),
            )
        self.widths = [p.shape[1] for p in self.payloads[0]]
        self.per_rank = 4
        width = sum(self.widths)
        if transport == "auto":
            transport = "peer" if device.type == "cuda" else "nccl"
        kind = {"peer": _PeerExchange, "nccl": _CollectiveExchange}[transport]
        self.transport = transport
        self.xchg = kind(group, self.per_rank, width, device)
        self.tx = self.xchg.tx

        # owner[l, p] = logical expert in physical slot p.
        self.owner = np.tile(np.arange(self.num_experts), (n, 1))
        self.score = None  # int64 [n, num_experts] rows per step * _Q, logical order
        self.started = False
        self.passes = 0
        # Forward index (within the window) at which each layer's counter restarted.
        self.since = np.zeros(n, dtype=np.int64)
        self.budget = max(self.interval // 4, 8)
        if self.prefill_tokens:
            self.budget = self._prefill_budget(0)
        self.pending = None
        self.queue = []
        self.rounds = 0
        self.stats = None

    def counts_for(self, placement: LayerPlacement, rows_per_rank: int):
        """Counter for a launch, or None for launches outside the counted sizes.
        Every rank launches the same row count, so all ranks count the same
        launches. Decided at graph capture from the padded row count."""
        if self.prefill_tokens:
            return placement.counts if rows_per_rank >= self.min_rows else None
        return placement.counts if rows_per_rank <= self.max_rows else None

    def launch_args(self, placement: LayerPlacement, y, broadcast_y: bool) -> dict:
        """Extra MegaMoE arguments for a launch writing ``y``."""
        rows = y.shape[0] // self.ranks if broadcast_y else y.shape[0]
        return {"cumulative_local_expert_recv_stats": self.counts_for(placement, rows)}

    def _prefill_budget(self, rounds: int) -> int:
        return min(self.prefill_tokens, _PREFILL_FIRST_TOKENS << min(rounds, 16))

    def _prefill_size(self, forward_batch) -> int:
        """Tokens of a prefill pass, 0 for any other forward."""
        mode = getattr(forward_batch, "forward_mode", None)
        if mode is None or not mode.is_extend_without_speculative():
            return 0
        return int(getattr(forward_batch, "extend_num_tokens", None) or 0)

    @torch.no_grad()
    def on_forward_end(self, forward_batch=None) -> None:
        if not self.started:
            # Graph capture and warm-up ran on dummy rows.
            self.started = True
            self.counts.zero_()
            return
        if self.diag:
            self._diagnose(forward_batch)
            if self.frozen:
                return
        moves = self.layers_per_pass
        if self.prefill_tokens:
            size = self._prefill_size(forward_batch)
            if size >= self.min_tokens:
                self.passes += size
            if size:
                moves = max(moves, _PREFILL_LAYERS)
        else:
            self.passes += 1
        if self.queue:
            if self.prefill_tokens:
                # Layers that stay put cost only their plan.
                for _ in range(4 * moves):
                    if self.queue and moves:
                        moves -= self._apply(self.queue.pop())
            else:
                for _ in range(moves):
                    if self.queue:
                        self._apply(self.queue.pop())
            if not self.queue:
                self._finish()
            return
        if self.pending is not None:
            self.pending["wait"] -= 1
            if self.pending["wait"] <= 0:
                self._plan()
            return
        if self.passes >= self.budget:
            self._snapshot()

    def _snapshot(self) -> None:
        window = self.counts.to(torch.int64)
        # Trailing row: a checksum of this rank's placement, to catch divergence.
        check = int((self.owner * np.arange(1, self.num_experts + 1)).sum() % 1000003)
        tail = torch.zeros((1, self.num_experts), dtype=torch.int64)
        tail[0, 0], tail[0, 1] = check, check * check % 1000033
        window = torch.cat((window, _upload(tail.numpy(), torch.int64, self.device)))
        dist.all_reduce(window, group=self.group)
        self.counts.zero_()
        event = None
        if self.device.type == "cuda":
            host = torch.empty(window.shape, dtype=window.dtype, pin_memory=True)
            host.copy_(window, non_blocking=True)
            event = torch.cuda.Event()
            event.record()
        else:
            host = window.clone()
        self.pending = dict(
            host=host,
            event=event,
            wait=self.read_delay,
            passes=self.passes - self.since,
            check=(check * self.ranks, (check * check % 1000033) * self.ranks),
        )
        self.passes = 0
        self.since[:] = 0
        if self.prefill_tokens:
            self.budget = self._prefill_budget(self.rounds + 1)
            return
        # Shorter windows while the placement converges.
        self.budget = (
            self.interval
            if self.rounds >= 3
            else max(self.interval // 2, 2 * len(self.modules) + _READ_DELAY)
        )

    def _plan(self) -> None:
        snap, self.pending = self.pending, None
        if snap["event"] is not None:
            snap["event"].synchronize()
        window = snap["host"].numpy()
        if tuple(int(v) for v in window[-1, :2]) != snap["check"]:
            raise RuntimeError("Ergo expert placement diverged across EP ranks")
        window = window[:-1]
        total = window.sum(1)
        logical = np.zeros(window.shape, dtype=np.int64)
        if self.prefill_tokens:
            # Scale each layer's mix to the reference pass. A layer moved late in
            # the window saw too little of it and keeps its previous mix.
            enough = total >= self.top_k * 4096
            if enough.sum() * 2 < len(total):
                self.budget = self._prefill_budget(self.rounds)
                return
            scale = _PREFILL_REF_TOKENS * self.top_k * _Q
            rate = window * scale // np.maximum(total, 1)[:, None]
            prior = (
                np.full_like(rate, scale // self.num_experts)
                if self.score is None
                else self._physical(self.score)
            )
            rate = np.where(enough[:, None], rate, prior)
            self.counted = int(total.max()) // self.top_k
        else:
            if total.min() < self.top_k * 64:
                self.budget = max(self.interval // 4, 8)
                return
            rate = window * _Q // np.maximum(snap["passes"], 1)[:, None]
        np.put_along_axis(logical, self.owner, rate, axis=1)
        if self.score is None:
            self.score = logical
        elif self.prefill_tokens:
            self.score = (self.score + logical) // 2
        else:
            # Blend the two mixes equally, whatever their batch sizes were.
            old, new = self.score.sum(1, keepdims=True), logical.sum(1, keepdims=True)
            old, new = np.maximum(old, 1), np.maximum(new, 1)
            size = (old + new) // 2
            self.score = (self.score * size // old + logical * size // new) // 2
        self.rounds += 1
        self.queue = list(range(len(self.modules)))[::-1]
        self.stats = dict(
            before=0.0,
            after=0.0,
            swaps=0,
            reordered=0,
            start=time.perf_counter(),
            bad=None,
        )

    def _physical(self, logical: np.ndarray) -> np.ndarray:
        return np.take_along_axis(logical, self.owner, axis=1)

    def _apply(self, layer: int) -> bool:
        owner, n = self.owner[layer], self.num_local
        rows = self.score[layer][owner]
        tokens = int(rows.sum()) // (_Q * self.top_k)
        gain = self.min_gain_ns
        if self.prefill_tokens:
            tokens = _PREFILL_REF_TOKENS
            gain = _PREFILL_GAIN_NS[self.rounds > 2]
        cost = expert_cost(
            rows, block_m(tokens, self.num_experts, self.top_k, self.ranks)
        )
        swaps = plan_swaps(cost, n, self.max_swaps, gain, self.per_rank)
        before = int(cost.reshape(self.ranks, n).sum(1).max())
        self.stats["before"] += before
        ids = np.arange(self.num_experts)
        src, after_cost = ids.copy(), cost.copy()
        for i, j in swaps:
            after_cost[i], after_cost[j] = cost[j], cost[i]
            src[i], src[j] = j, i
        after = int(after_cost.reshape(self.ranks, n).sum(1).max())
        settled = not self.prefill_tokens and self.rounds > 2
        if settled and before - after < max(
            _SETTLED_GAIN_NS, before * _SETTLED_GAIN_PCT // 100
        ):
            self.stats["after"] += before
            return False
        cost = after_cost
        self.stats["after"] += after
        self.stats["swaps"] += len(swaps)
        order = None
        if self.reorder and self.prefill_tokens:
            # MegaMoE starts experts in slot order; the heaviest first shortens
            # prefill-sized launches.
            order, k = sort_slots(cost, n, 4 * gain)
            self.stats["reordered"] += k
            if not k:
                order = None
        elif self.reorder:
            local = ids.copy()
            self.stats["reordered"] += order_slots(cost, n, local, 4 * gain)
            if (local != ids).any():
                order = local
        moved = np.nonzero(src != ids)[0]
        if not len(moved) and order is None:
            return False
        if len(moved):
            self._move(layer, src, moved)
        if order is not None:
            self._move(layer, order, np.nonzero(order != ids)[0])
        # Counts gathered since the snapshot are in the old order for this layer.
        self.counts[layer].zero_()
        self.since[layer] = self.passes
        return True

    def _move(self, layer: int, src: np.ndarray, moved: np.ndarray) -> None:
        owner, n = self.owner[layer], self.num_local
        if (src[moved] // n == moved // n).all():
            self._permute_local(layer, src[self.rank * n : (self.rank + 1) * n] % n)
        else:
            self._exchange(layer, src, moved)
        self.owner[layer] = owner[src]
        table = np.empty(self.num_experts, dtype=np.int32)
        table[self.owner[layer]] = np.arange(self.num_experts)
        self.tables[layer].copy_(_upload(table, torch.int32, self.device))
        # Every rank holds all gains in checkpoint order.
        module = self.modules[layer]
        held = self.owner[layer, self.rank * n : (self.rank + 1) * n]
        torch.index_select(
            module.expert_output_norm.scale.data,
            0,
            _upload(held, torch.int64, self.device),
            out=module.expert_balance.gain,
        )

    def _permute_local(self, layer: int, src: np.ndarray) -> None:
        """Fill this rank's slot i from its slot src[i], following each cycle
        through one slot of the idle send buffer."""
        parts, tmp = self.payloads[layer], self.tx[0]
        done = src == np.arange(self.num_local)
        for start in np.nonzero(~done)[0].tolist():
            if done[start]:
                continue
            self._pack(parts, start, tmp)
            i = start
            while True:
                done[i] = True
                j = int(src[i])
                if j == start:
                    self._unpack(parts, i, tmp)
                    break
                for part in parts:
                    part[i].copy_(part[j])
                i = j

    def _relayout(self, target: np.ndarray) -> None:
        """Bring every layer to ``target`` (owner layout): swap experts onto
        their target ranks, then order them within each rank."""
        n, ids = self.num_local, np.arange(self.num_experts)
        for layer in range(len(self.modules)):
            home = np.empty(self.num_experts, dtype=np.int64)
            home[target[layer]] = ids
            while True:
                away = home[self.owner[layer]] // n
                wrong = np.nonzero(away != ids // n)[0]
                if not len(wrong):
                    break
                src, used = ids.copy(), np.zeros(self.ranks, dtype=np.int64)
                for p in wrong:
                    a, b = int(p) // n, int(away[p])
                    if (
                        src[p] != p
                        or used[a] >= self.per_rank
                        or used[b] >= self.per_rank
                    ):
                        continue
                    back = [q for q in wrong if q // n == b and src[q] == q]
                    if not back:
                        continue
                    q = next((q for q in back if away[q] == a), back[0])
                    src[p], src[q] = q, p
                    used[a] += 1
                    used[b] += 1
                self._move(layer, src, np.nonzero(src != ids)[0])
            src = np.empty(self.num_experts, dtype=np.int64)
            src[home[self.owner[layer]]] = ids
            moved = np.nonzero(src != ids)[0]
            if len(moved):
                self._move(layer, src, moved)

    def _diagnose(self, forward_batch) -> None:
        """Same-server A/B: a request id ``g45diag-stock...`` serves the
        checkpoint order, ``g45diag-live...`` the learned one (both frozen) and
        ``g45diag-learn...`` resumes learning."""
        cmd = None
        for rid in getattr(forward_batch, "rids", None) or ():
            if isinstance(rid, str) and rid.startswith(_DIAG):
                c = rid[len(_DIAG) :].split("-")[0]
                if c in _DIAG_CMDS:
                    cmd = c
                    break
        if self.diag_shared:
            if cmd is not None:
                self.diag_cmd = _DIAG_CMDS.index(cmd) + 1
            self.diag_tick += 1
            if self.diag_tick % 8:
                return
            box = torch.tensor([self.diag_cmd], dtype=torch.int32, device=self.device)
            dist.all_reduce(box, op=dist.ReduceOp.MAX, group=self.group)
            self.diag_cmd = 0
            k = int(box.item())
            cmd = _DIAG_CMDS[k - 1] if k else None
        if cmd is None:
            return
        if not self.frozen:
            while self.queue:
                self._apply(self.queue.pop())
            if self.stats is not None:
                self._finish()
            self.pending = None
            self.learned = self.owner.copy()
            self.frozen = True
        start = time.perf_counter()
        self.stats = dict(bad=None)
        self._relayout(
            np.tile(np.arange(self.num_experts), (len(self.modules), 1))
            if cmd == "stock"
            else self.learned
        )
        self.stats = None
        if cmd == "learn":
            self.frozen = False
            self.counts.zero_()
            self.passes = 0
            self.since[:] = 0
        if self.rank == 0:
            logger.info(
                "Ergo expert balance diag %s after %.2f s",
                cmd,
                time.perf_counter() - start,
            )

    def _pack(self, parts, slot: int, out):
        off = 0
        for part, w in zip(parts, self.widths):
            out[off : off + w].copy_(part[slot])
            off += w

    def _unpack(self, parts, slot: int, data):
        off = 0
        for part, w in zip(parts, self.widths):
            part[slot].copy_(data[off : off + w])
            off += w

    def _transfer(self, moves, fill, deliver):
        """``moves``: sorted (source rank, destination rank, source slot,
        destination slot), identical on all ranks. ``fill(slot, out)`` stages a
        source slot and ``deliver(slot, data)`` stores a received one."""
        me = self.rank
        send, pulls = [0] * self.ranks, []
        staged = [0] * self.ranks
        for a, b, s, d in moves:
            k = staged[a]
            staged[a] += 1
            if a == me:
                send[b] += 1
                fill(s, self.tx[k])
            elif b == me:
                pulls.append((a, k, d))
        if self.transport == "peer":
            self.xchg.run(pulls, deliver)
        else:
            self.xchg.run(pulls, deliver, send)

    def _exchange(self, layer: int, src: np.ndarray, moved: np.ndarray) -> None:
        """Fill slot p from pre-move slot src[p] on another rank, for every p in
        ``moved``."""
        n = self.num_local
        moves = sorted(
            (int(src[p]) // n, int(p) // n, int(src[p]) % n, int(p) % n) for p in moved
        )
        parts = self.payloads[layer]

        def fill(s, out):
            self._pack(parts, s, out)

        self._transfer(moves, fill, lambda d, data: self._unpack(parts, d, data))
        if self.verify:
            sent = self.tx.clone()
            back = sorted((b, a, d, s) for a, b, s, d in moves)
            bad = torch.zeros((), dtype=torch.int64, device=self.device)
            # The k-th expert this rank sent sits in sent[k].
            index = {
                s: k
                for k, (_, _, s, _) in enumerate(m for m in moves if m[0] == self.rank)
            }

            def compare(s, data):
                bad.add_((data != sent[index[s]]).sum())

            self._transfer(back, fill, compare)
            self.stats["bad"] = (
                bad if self.stats["bad"] is None else self.stats["bad"] + bad
            )

    def _finish(self) -> None:
        s, self.stats = self.stats, None
        note = ""
        if self.verify:
            bad = (
                s["bad"]
                if s["bad"] is not None
                else torch.zeros((), dtype=torch.int64, device=self.device)
            )
            dist.all_reduce(bad, group=self.group)
            if int(bad.item()):
                raise RuntimeError(
                    f"Ergo expert swap read-back differs in {int(bad.item())} bytes"
                )
            note = ", read back byte-exact"
        if self.rank == 0 and self.prefill_tokens:
            logger.info(
                "Ergo expert balance round %d: %d swaps, %d reordered, modelled busiest-rank cost "
                "%.1f -> %.1f us/layer at %d tokens, learned from %d prefill tokens, spread over %.1f s%s",
                self.rounds,
                s["swaps"],
                s["reordered"],
                s["before"] / len(self.modules) / 1e3,
                s["after"] / len(self.modules) / 1e3,
                _PREFILL_REF_TOKENS,
                self.counted,
                time.perf_counter() - s["start"],
                note,
            )
        elif self.rank == 0:
            logger.info(
                "Ergo expert balance round %d: %d swaps, %d reordered, modelled busiest-rank cost "
                "%.1f -> %.1f us/layer, %.0f rows/step, spread over %.1f s%s",
                self.rounds,
                s["swaps"],
                s["reordered"],
                s["before"] / len(self.modules) / 1e3,
                s["after"] / len(self.modules) / 1e3,
                int(self.score[0].sum()) / (_Q * self.top_k),
                time.perf_counter() - s["start"],
                note,
            )


# Edits that let sgl_nvidia_mega's fused gate write physical ids.
_GATE_EDITS = (
    ("  uint32_t sf_stride;\n", "  uint32_t sf_stride;\n  const int32_t* phys;\n"),
    (
        "p.out_ids[row * 8 + lane] = index;",
        "p.out_ids[row * 8 + lane] = p.phys[index];",
    ),
    (
        "const tvm::ffi::Optional<View> num_non_padded) {",
        "const tvm::ffi::Optional<View> num_non_padded, const View phys_ids) {",
    ),
    (
        "    const GateDispatchParams p{",
        "    TensorMatcher({256}).with_dtype<int32_t>().with_device(dev).verify(phys_ids);\n"
        "    const GateDispatchParams p{",
    ),
    (
        "static_cast<uint32_t>(sf.stride(0) * 4)};",
        "static_cast<uint32_t>(sf.stride(0) * 4), "
        "static_cast<const int32_t*>(phys_ids.data_ptr())};",
    ),
)


def remap_gate_source(source: str) -> str | None:
    """The fused gate kernel with a logical-to-physical table, or None when the
    source is not the one these edits know."""
    for old, new in _GATE_EDITS:
        if source.count(old) != 1:
            return None
        source = source.replace(old, new)
    return source


def _fused_gate():
    """A fused gate taking ``phys_ids``, or None to bypass the fused gate. Uses
    the installed kernel's own support, else a derived copy of its source."""
    try:
        from sgl_nvidia_mega.ergo import gate_dispatch as gate
    except ImportError:
        if ERGO_STRICT_RUNTIME:
            raise
        return None
    if "phys_ids" in inspect.signature(gate.gate_dispatch).parameters:
        return gate.gate_dispatch
    if ERGO_STRICT_RUNTIME:
        raise RuntimeError(
            "Ergo expert placement requires Mega gate_dispatch(phys_ids)"
        )
    try:
        source = remap_gate_source(
            pathlib.Path(gate.__file__).with_suffix(".cuh").read_text()
        )
        if source is None:
            return None
        from sglang.kernels.jit.utils import (
            is_arch_support_pdl,
            load_jit,
            make_cpp_args,
        )
        from sglang.kernels.jit.utils.compile.cache import cache_root

        digest = hashlib.sha256(source.encode()).hexdigest()[:16]
        for root in (cache_root(), pathlib.Path(tempfile.gettempdir())):
            path = root / "ergo_expert_balance" / f"gate_{digest}.cuh"
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.exists():
                    tmp = path.with_suffix(f".{os.getpid()}.tmp")
                    tmp.write_text(source)
                    os.replace(tmp, path)
                break
            except OSError:
                continue
        args = make_cpp_args(is_arch_support_pdl())
        module = load_jit(
            "ergo_gate_dispatch_phys_ids",
            *args,
            cuda_files=[str(path.resolve())],
            cuda_wrappers=[("run", f"ergo::ErgoGateDispatch<{args}>::run")],
        )
    except Exception as err:  # noqa: BLE001
        logger.warning("Ergo expert balance: no remapping fused gate (%s)", err)
        return None

    def run(*a, threads=128, num_token_non_padded=None, phys_ids):
        module.run(*a, threads, num_token_non_padded, phys_ids)

    return run


def _decode_tokens() -> int:
    """Rows of the largest decode or verify pass this server is set up for."""
    try:
        from sglang.srt.runtime_context import get_exec, get_schedule, get_spec

        gc = get_exec().graph.cuda_graph_config
        dec = gc.decode if gc is not None else None
        sizes = [get_schedule().max_running_requests or 0]
        if dec is not None:
            sizes += [dec.max_bs or 0, *(dec.bs or [])]
        return max(sizes) * (get_spec().speculative_num_draft_tokens or 1)
    except Exception:  # noqa: BLE001
        return 0


def maybe_build(modules) -> ErgoExpertBalance | None:
    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import get_parallel

    interval = envs.SGLANG_OPT_ERGO_EXPERT_BALANCE.get()
    prefill = envs.SGLANG_OPT_ERGO_EXPERT_BALANCE_PREFILL.get()
    if interval <= 0 and prefill <= 0:
        return None
    if interval > 0 and prefill > 0:
        raise ValueError(
            "Set one of SGLANG_OPT_ERGO_EXPERT_BALANCE and SGLANG_OPT_ERGO_EXPERT_BALANCE_PREFILL"
        )
    # Expert paths with their own copy of the weights may serve decode beside a
    # prefill-learned placement; decode mode would not see those launches.
    others = ["SGLANG_OPT_ERGO_EP8_REPLICAS", "SGLANG_OPT_ERGO_WIDE_TP_EXPERTS"]
    if interval > 0:
        others.append("SGLANG_OPT_ERGO_TP_EXPERTS")
    for other in others:
        flag = getattr(envs, other, None)
        if flag is not None and flag.get():
            raise ValueError(
                f"SGLANG_OPT_ERGO_EXPERT_BALANCE moves experts and excludes {other}"
            )
    diag = envs.SGLANG_OPT_ERGO_EXPERT_BALANCE_DIAG.get()
    floor = envs.SGLANG_OPT_ERGO_EXPERT_BALANCE_PREFILL_MIN_TOKENS.get()
    if prefill > 0:
        # Keep decode launches out of the prefill counts.
        floor = max(floor, min(_decode_tokens() + 1, 4096))
    parallel = get_parallel()
    split = parallel.attn_tp_size != parallel.moe_ep_size
    if prefill > 0 and split:
        # Prefill mode reads the forward batch on the host, which attention-DP
        # groups do not share.
        raise ValueError(
            "SGLANG_OPT_ERGO_EXPERT_BALANCE_PREFILL needs attention TP over the whole EP group"
        )
    modules = list(modules)
    if not modules or not all(
        m.use_mega_moe
        and getattr(m.experts, "_mega_moe_weights_built", False)
        and m.persistent_experts is None
        for m in modules
    ):
        raise ValueError(
            "SGLANG_OPT_ERGO_EXPERT_BALANCE needs Ergo MegaMoE experts without persistent experts"
        )
    group = get_parallel().moe_ep_group.device_group
    if group.size() < 2:
        raise ValueError("SGLANG_OPT_ERGO_EXPERT_BALANCE needs expert parallelism")
    free = torch.cuda.mem_get_info()[0]
    balance = ErgoExpertBalance(
        modules,
        group,
        interval=interval,
        max_swaps=envs.SGLANG_OPT_ERGO_EXPERT_BALANCE_SWAPS.get(),
        max_rows=envs.SGLANG_OPT_ERGO_EXPERT_BALANCE_MAX_ROWS.get(),
        verify=envs.SGLANG_OPT_ERGO_EXPERT_BALANCE_VERIFY.get(),
        prefill_tokens=prefill,
        prefill_min_tokens=floor,
        diag=diag,
        transport=envs.SGLANG_OPT_ERGO_EXPERT_BALANCE_TRANSPORT.get(),
    )
    balance.fused_gate = _fused_gate()
    balance.diag_shared = split
    from sglang.srt.layers.moe import ergo_mega_moe

    ergo_mega_moe._BALANCE = balance
    logger.info(
        "Ergo expert balance on %d layers over EP%d, every %d %s, <= %d swaps/layer, %s transport (%.2f GiB), fused gate %s",
        len(modules),
        group.size(),
        prefill if prefill > 0 else interval,
        (
            f"prefill tokens (passes >= {balance.min_tokens})"
            if prefill > 0
            else "forwards"
        ),
        balance.max_swaps,
        balance.transport,
        (free - torch.cuda.mem_get_info()[0]) / 2**30,
        "kept" if balance.fused_gate else "bypassed",
    )
    return balance
