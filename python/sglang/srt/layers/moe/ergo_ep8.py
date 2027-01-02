# SPDX-License-Identifier: Apache-2.0
"""Dynamic EP8 replicas for Ergo MegaMoE (SGLANG_OPT_ERGO_EP8_REPLICAS).

The 256 owner slots never move. Redundant slots start empty and are refilled from a
live top-8 histogram of eager prefill passes, so the placement follows the served
traffic, not a fitted map. A refill copies the owner's packed MXFP4 weights, UE8M0
scales and per-expert gain bytes unchanged. Experts that stay among their owner's most
used keep their slot, so later refills move only newcomers, a few layers per eager
prefill pass. CUDA graph replays read the updated replica tables in place; the balanced
gate still chooses owner or replica per step.
"""

import logging

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

# Default eager prefill passes from this many rows (identical on every rank) vote and
# copy; arbitrary, above the 2047-row prefill graph cap.
MIN_EAGER_TOKENS = 4096


# Whether the current pass ran its routing in Python. A replayed prefill CUDA graph
# skips it, on every rank alike.
_recorded = False


def record_votes(counts: torch.Tensor, ids: torch.Tensor) -> None:
    """Integer histogram of real (non-negative) top-k ids of one routed shard."""
    global _recorded
    _recorded = True
    flat = ids.reshape(-1).long()
    counts.scatter_add_(0, flat.clamp_min(0), (flat >= 0).int())


class ReplicaLayout:
    """Slot j of owner o lives on rank (o + d_j) % R in local slot own + j, with
    d_j = j % (R - 1) + 1: every slot index is a permutation of the ranks, so all
    ranks host the same count."""

    def __init__(self, *, num_ranks: int, own: int, slots: int):
        if not 1 <= slots < own:
            raise ValueError(
                f"EP{num_ranks} with {slots} replica slots is not supported"
            )
        self.num_ranks, self.own, self.slots = num_ranks, own, slots
        self.deltas = [j % (num_ranks - 1) + 1 for j in range(slots)]
        self.pair_offset = []
        for owner in range(num_ranks):
            filled, offsets = [0] * num_ranks, []
            for j in range(slots):
                peer = self.holder(owner, j)
                # The gate kernel reads 4 members per (owner * 8 + replica rank) pair.
                offsets.append(4 * (owner * 8 + peer) + filled[peer])
                filled[peer] += 1
            if max(filled) > 4:
                raise ValueError("More than 4 replicated experts in one rank pair")
            self.pair_offset.append(offsets)

    def holder(self, owner: int, j: int) -> int:
        return (owner + self.deltas[j]) % self.num_ranks

    def phys(self, owner: int, j: int) -> int:
        return self.holder(owner, j) * (self.own + self.slots) + self.own + j


def assign_slots(scores: list[int], held: list[int]) -> list[int]:
    """The owner's len(held) top-scored local experts (ties -> lower id). Experts
    already held keep their slot; newcomers fill the vacated slots in score order."""
    ranked = sorted(range(len(scores)), key=lambda e: (-scores[e], e))[: len(held)]
    top = set(ranked)
    kept = [e if e in top else -1 for e in held]
    incoming = iter([e for e in ranked if e not in kept])
    return [e if e >= 0 else next(incoming) for e in kept]


class _Deferred:
    """Host reads of device results, polled without synchronizing the stream
    (run at once on CPU, where only the tests place the refresh)."""

    def __init__(self):
        self.items = []

    def add(self, fn, *, device) -> None:
        if device.type != "cuda":
            fn()
            return
        event = torch.cuda.Event()
        event.record()
        self.items.append((event, fn))

    def poll(self) -> None:
        while self.items and self.items[0][0].query():
            self.items.pop(0)[1]()


def _to_host(value: torch.Tensor) -> torch.Tensor:
    """A pinned host copy that lands without synchronizing the stream."""
    if value.device.type != "cuda":
        return value.clone()
    host = torch.empty(value.shape, dtype=value.dtype, pin_memory=True)
    return host.copy_(value, non_blocking=True)


def _upload(values: list, *, dtype, device) -> torch.Tensor:
    """A device copy from pinned memory that does not synchronize the stream."""
    host = torch.tensor(values, dtype=dtype)
    if device.type != "cuda":
        return host
    return host.pin_memory().to(device, non_blocking=True)


class ReplicaRefresh:
    """Eager prefill passes of at least `min_rows` rows add their top-8 ids to an
    int32 histogram. After `interval` such rows (an eighth of it the first time), the
    pass that spends the budget all-reduces it; the next eligible pass folds it into a
    score that halves every refresh, picks each owner's top-scored experts for every
    layer, and that pass and the following ones refill `layers_per_pass` changed layers
    each. No step synchronizes the stream. With `verify`, every refilled slot is read
    back by its owner and compared byte for byte."""

    def __init__(
        self,
        layers,
        *,
        num_ranks: int,
        own: int,
        slots: int,
        interval: int,
        layers_per_pass: int,
        verify: bool = False,
        min_rows: int = MIN_EAGER_TOKENS,
        step_mode: int = 0,
    ):
        self.layers = tuple(layers)
        self.layout = ReplicaLayout(num_ranks=num_ranks, own=own, slots=slots)
        self.interval, self.layers_per_pass = interval, max(1, layers_per_pass)
        self.verify, self.min_rows = verify, max(1, min_rows)
        self.step_mode = step_mode
        self.step_active = False
        if step_mode:
            if (
                step_mode not in (1, 2)
                or num_ranks != 8
                or own != 32
                or slots not in (4, 8)
            ):
                raise ValueError("Unsupported EP8 step voting mode or expert layout")
            # The graph captures a fixed address. Keep mode zero throughout
            # initialization, then enable only after a valid prefill selection.
            for layer in self.layers:
                layer.register_buffer(
                    "replica_step_votes",
                    layer.replica_alt_phys.new_zeros(257),
                    persistent=False,
                )
        self.buffers = {}
        self.remaining = max(1, interval // 8)
        self.rows = 0
        self.refreshes = 0
        self.group = self.rank = None
        self.counts = self.score = self.plan = self.snapshot = None
        self.held = [[[-1] * slots for _ in range(num_ranks)] for _ in self.layers]
        self.deferred = _Deferred()
        self.pending = 0

    def begin(self, forward_batch, num_rows: int, device) -> bool:
        # The full TP view and this counter are identical on every rank. Never run
        # collectives while capturing a CUDA graph or on padded verify rows.
        if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            return False
        self.deferred.poll()
        if num_rows < self.min_rows or not forward_batch.forward_mode.is_extend():
            return False
        global _recorded
        _recorded = False
        if self.counts is None:
            self.counts = torch.zeros(
                (len(self.layers), 256), device=device, dtype=torch.int32
            )
        for layer, hist in zip(self.layers, self.counts):
            layer.replica_votes = hist
        self.pending = num_rows
        return True

    def finish(self, group) -> None:
        for layer in self.layers:
            layer.replica_votes = None
        if not _recorded:
            # The body replayed a prefill graph captured without vote counters.
            return
        self.remaining -= self.pending
        self.rows += self.pending
        if self.group is None:
            if group.size() != self.layout.num_ranks:
                raise ValueError(f"EP8 replicas on a group of {group.size()} ranks")
            self.group, self.rank = group, group.rank()
        if self.plan is None:
            if self.snapshot is not None:
                self._select()
            elif self.remaining <= 0:
                self._snapshot()
        if self.plan is not None:
            self._refill_some()

    def _snapshot(self) -> None:
        """Sum the votes over ranks and start their host copy. The next eligible pass,
        the same one on every rank, builds the plan while the GPU runs that pass."""
        # Copy and clear on the current stream, after the routed branch
        # joins. Do not recycle counters or introduce collectives in a graph.
        counts = self.counts
        if self.step_active:
            step = torch.stack([layer.replica_step_votes[1:] for layer in self.layers])
            counts = torch.cat((counts, step))
            for layer in self.layers:
                layer.replica_step_votes[1:].zero_()
        dist.all_reduce(counts, group=self.group)
        stale = None
        if self.refreshes == 0:
            tables = torch.stack([layer.replica_alt_phys for layer in self.layers])
            stale = _to_host((tables >= 0).sum())
        window = _to_host(counts)
        event = None
        if self.counts.device.type == "cuda":
            event = torch.cuda.Event()
            event.record()
        self.counts.zero_()
        self.snapshot = dict(window=window, stale=stale, event=event, rows=self.rows)
        self.rows = 0
        self.remaining = self.interval

    def _select(self) -> None:
        snap, self.snapshot = self.snapshot, None
        if snap["event"] is not None:
            # Recorded a full eager pass ago, so this normally returns at once.
            snap["event"].synchronize()
        window, rows = snap["window"].long(), snap["rows"]
        lay, n = self.layout, len(self.layers)
        small = window[n:]
        window = window[:n]
        per_layer = window.sum(dim=1)
        low, high = int(per_layer.min()), int(per_layer.max())
        if low == 0:
            # A layer whose routes were never counted would publish its owners' lowest ids.
            logger.warning(
                "Ergo EP%d dynamic replica selection skipped: %d eligible rows, "
                "per-layer votes %d..%d",
                lay.num_ranks,
                rows,
                low,
                high,
            )
            self.remaining = max(1, self.interval // 8)
            return
        if snap["stale"] is not None and int(snap["stale"]) != 0:
            raise RuntimeError(
                "EP8 replica tables were not empty before the first selection"
            )
        if self.step_mode and not self.step_active:
            for layer in self.layers:
                layer.replica_step_votes[0].fill_(self.step_mode)
            self.step_active = True
        if small.numel():
            # Keep prefill as the only signal until every layer has a sample.
            # Cap influence for sparse windows and use integer scores
            # everywhere to keep all ranks on identical choices.
            totals = small.sum(dim=1)
            if small.shape != window.shape or int(small.min()) < 0:
                raise RuntimeError("Invalid small-step vote counters")
            weight = torch.zeros_like(totals)
            if int(totals.min()) >= 4096:
                weight = ((per_layer + totals - 1) // totals).clamp(1, 64)
                window = window + small * weight[:, None]
            logger.info(
                "Ergo EP8 step votes mode %d per-layer %d..%d, scale %d..%d",
                self.step_mode,
                int(totals.min()),
                int(totals.max()),
                int(weight.min()),
                int(weight.max()),
            )
        self.score = window if self.score is None else self.score // 2 + window
        own, slots, ranks = lay.own, lay.slots, lay.num_ranks
        alt, pairs = [-1] * (n * 256), [-1] * (n * 256)
        specs, send, recv, moved = [], [], [], 0
        for i in range(n):
            scores, old = self.score[i].tolist(), self.held[i]
            new = [
                assign_slots(scores[o * own : (o + 1) * own], old[o])
                for o in range(ranks)
            ]
            self.held[i] = new
            for o in range(ranks):
                for j, e in enumerate(new[o]):
                    alt[i * 256 + o * own + e] = lay.phys(o, j)
                    pairs[i * 256 + lay.pair_offset[o][j]] = o * own + e
            moves = [
                (o, j)
                for o in range(ranks)
                for j in range(slots)
                if new[o][j] != old[o][j]
            ]
            moved += len(moves)
            if not moves:
                specs.append(None)
                continue
            # all_to_all_single splits are contiguous per peer, in slot order within one.
            out = sorted((lay.holder(o, j), j) for o, j in moves if o == self.rank)
            inc = sorted((o, j) for o, j in moves if lay.holder(o, j) == self.rank)
            specs.append(
                dict(
                    send=(len(send), len(out)),
                    recv=(len(recv), len(inc)),
                    send_counts=[sum(p == r for p, _ in out) for r in range(ranks)],
                    recv_counts=[sum(o == r for o, _ in inc) for r in range(ranks)],
                )
            )
            send += [new[self.rank][j] for _, j in out]
            recv += [own + j for _, j in inc]
        device = self.counts.device
        self.refreshes += 1
        logger.info(
            "Ergo EP%d dynamic replica selection %d: %d eligible rows, per-layer votes "
            "%d..%d, %d of %d slots change in %d layers",
            lay.num_ranks,
            self.refreshes,
            rows,
            low,
            high,
            moved,
            n * ranks * slots,
            sum(spec is not None for spec in specs),
        )
        self.plan = dict(
            index=self.refreshes,
            specs=specs,
            next=0,
            alt=_upload(alt, dtype=torch.int32, device=device).view(n, 256),
            pairs=_upload(pairs, dtype=torch.int32, device=device).view(n, 256),
            send=_upload(send, dtype=torch.int64, device=device),
            recv=_upload(recv, dtype=torch.int64, device=device),
            moved=moved,
            layers=sum(s is not None for s in specs),
            votes=int(window.sum()),
            passes=0,
            ms=0.0,
            mismatches=torch.zeros((), dtype=torch.int64, device=device)
            if self.verify
            else None,
        )

    def _refill_some(self) -> None:
        plan, n = self.plan, len(self.layers)
        device = plan["alt"].device
        timed = device.type == "cuda"
        if timed:
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
        copied = 0
        while plan["next"] < n and copied < self.layers_per_pass:
            i = plan["next"]
            if plan["specs"][i] is not None:
                self._refill_layer(i, plan["specs"][i], plan)
                copied += 1
            plan["next"] = i + 1
        if timed:
            end.record()
        plan["passes"] += 1
        last = plan["next"] == n
        if last:
            self.plan = None
            if plan["mismatches"] is not None:
                dist.all_reduce(plan["mismatches"], group=self.group)
                plan["mismatches"] = _to_host(plan["mismatches"])
        self.deferred.add(
            lambda: self._account(
                plan, begin.elapsed_time(end) if timed else 0.0, last
            ),
            device=device,
        )

    def _scratch(self, data: torch.Tensor):
        """Persistent [slots, ...] buffers per payload shape: fresh allocations per copy
        churn the caching allocator while NCCL still holds the previous ones."""
        key = (tuple(data.shape[1:]), data.dtype, data.device)
        if key not in self.buffers:
            rows = (self.layout.slots, *data.shape[1:])
            count = 3 if self.verify else 2
            self.buffers[key] = tuple(
                torch.empty(rows, dtype=data.dtype, device=data.device)
                for _ in range(count)
            )
        return self.buffers[key]

    def _refill_layer(self, i: int, spec, plan) -> None:
        layer, own_slots = self.layers[i], self.layout.own + self.layout.slots
        (s0, ns), (r0, nr) = spec["send"], spec["recv"]
        send, recv = plan["send"][s0 : s0 + ns], plan["recv"][r0 : r0 + nr]
        for data in layer.replica_payloads():
            if data.shape[0] != own_slots:
                raise ValueError(f"Unexpected expert-major tensor {tuple(data.shape)}")
            buffers = self._scratch(data)
            tx, rx = buffers[0][:ns], buffers[1][:nr]
            torch.index_select(data, 0, send, out=tx)
            dist.all_to_all_single(
                rx,
                tx,
                output_split_sizes=spec["recv_counts"],
                input_split_sizes=spec["send_counts"],
                group=self.group,
            )
            data.index_copy_(0, recv, rx)
            if plan["mismatches"] is not None:
                back = buffers[2][:ns]
                torch.index_select(data, 0, recv, out=rx)
                dist.all_to_all_single(
                    back,
                    rx,
                    output_split_sizes=spec["send_counts"],
                    input_split_sizes=spec["recv_counts"],
                    group=self.group,
                )
                diff = back.view(torch.uint8) != tx.view(torch.uint8)
                plan["mismatches"] += diff.sum(dtype=torch.int64)
        layer.replica_alt_phys.copy_(plan["alt"][i])
        layer.replica_pairs.copy_(plan["pairs"][i])

    def _account(self, plan, ms: float, last: bool) -> None:
        plan["ms"] += ms
        if not last:
            return
        verified = ""
        if plan["mismatches"] is not None:
            if bad := int(plan["mismatches"].item()):
                raise RuntimeError(
                    f"EP8 replica bytes differ from their owners': {bad}"
                )
            verified = ", read back byte-exact"
        lay = self.layout
        logger.info(
            "Ergo EP%d dynamic replica refresh %d: %d of %d slots moved in %d layers, "
            "%d votes, %d passes, copy %.1f ms%s",
            lay.num_ranks,
            plan["index"],
            plan["moved"],
            len(self.layers) * lay.num_ranks * lay.slots,
            plan["layers"],
            plan["votes"],
            plan["passes"],
            plan["ms"],
            verified,
        )
