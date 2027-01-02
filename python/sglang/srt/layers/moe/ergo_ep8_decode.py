# SPDX-License-Identifier: Apache-2.0
"""Decode-driven refresh of the dynamic EP8 replicas (SGLANG_OPT_ERGO_EP8_REPLICAS_DECODE).

A prefill/decode disaggregated decode worker never runs the eager prefill passes that
drive `ergo_ep8.ReplicaRefresh`. Here the balanced gate kernels count the routes of
every decode / verify step into the per-layer `replica_step_votes` rows, and the model
runner calls `on_forward_end` after each target forward, outside every CUDA graph and
on the forward stream. Selection, delta refill and byte verification are inherited.

Every decision depends only on the forward mode, the row count of the batch and the
all-reduced integer votes, so all ranks issue the same collectives after the same step.
"""

import logging
import time

import torch
import torch.distributed as dist

from sglang.srt.layers.moe.ergo_ep8 import ReplicaRefresh, _to_host

logger = logging.getLogger(__name__)

# Steps between the snapshot and the selection, so the host copy has landed.
SELECT_DELAY = 8
# Per-layer votes below which a window carries over to the next one.
MIN_VOTES = 8 * 2048


class _PhaseTimer:
    """Diagnostic only: hides the replica tables on alternate phases of `period` steps
    and accumulates the host time between consecutive steps per (phase, batch)."""

    def __init__(self, period: int, layers):
        self.period, self.layers = period, layers
        self.saved = None
        self.hidden = False
        self.left = period
        self.phases = 0
        self.prev = None
        self.acc = {}

    def save(self) -> None:
        self.saved = [
            (layer.replica_alt_phys.clone(), layer.replica_pairs.clone())
            for layer in self.layers
        ]

    def show(self) -> None:
        if self.hidden:
            for layer, (alt, pairs) in zip(self.layers, self.saved):
                layer.replica_alt_phys.copy_(alt)
                layer.replica_pairs.copy_(pairs)
            self.hidden = False

    def step(self, batch: int) -> None:
        now = time.perf_counter()
        if (
            self.prev is not None
            and self.prev[1] == batch
            and self.left < self.period - 20
        ):
            dt = now - self.prev[0]
            if dt < 0.2:
                cell = self.acc.setdefault((batch, self.hidden), [0, 0.0])
                cell[0] += 1
                cell[1] += dt
        self.prev = (now, batch)
        self.left -= 1
        if self.left > 0:
            return
        self.left = self.period
        self.phases += 1
        self.prev = None
        # ABBA order cancels linear drift.
        hide = self.phases % 4 in (1, 2)
        if hide and not self.hidden:
            for layer in self.layers:
                layer.replica_alt_phys.fill_(-1)
                layer.replica_pairs.fill_(-1)
            self.hidden = True
        elif not hide:
            self.show()
        if self.phases % 8 == 0:
            cells = []
            for b in sorted({b for b, _ in self.acc}):
                on, off = self.acc.get((b, False)), self.acc.get((b, True))
                if on and off:
                    cells.append(
                        f"{b}:{1e3 * on[1] / on[0]:.3f}/{1e3 * off[1] / off[0]:.3f}/{on[0]}/{off[0]}"
                    )
            logger.info(
                "Ergo EP8 replica ABBA step ms on/off/n_on/n_off: %s", " ".join(cells)
            )


class DecodeReplicaRefresh(ReplicaRefresh):
    """The first selection follows `first_rows` decode rows; each later window doubles
    up to `interval` rows. A refill copies `layers_per_pass` changed layers every
    `stride` steps."""

    def __init__(
        self,
        layers,
        *,
        first_rows: int,
        stride: int = 2,
        max_rows: int = 32,
        min_rows: int = 1,
        abba: int = 0,
        group=None,
        **kwargs,
    ):
        kwargs["step_mode"] = 2
        super().__init__(layers, **kwargs)
        # The inherited selection then treats the decode votes as its only window.
        self.step_mode = 0
        self.mode = 2
        self.first_rows = max(1, min(first_rows, self.interval))
        self.window = self.remaining = self.first_rows
        self.stride, self.max_rows, self.min_rows = (
            max(1, stride),
            max_rows,
            max(1, min_rows),
        )
        self.fixed_group = group
        self.votes = None
        self.carry = None
        self.steps = self.wait = 0
        self.timer = _PhaseTimer(abba, self.layers) if abba > 0 else None
        self.min_votes = min(MIN_VOTES, 4 * self.first_rows)

    @torch.no_grad()
    def attach(self) -> None:
        """Collective, before graph capture: one [layers, 257] block behind every
        layer's votes, and the first use of the collectives a refill needs."""
        if self.votes is not None:
            return
        device = self.layers[0].replica_alt_phys.device
        n = len(self.layers)
        self.votes = torch.zeros((n, 257), device=device, dtype=torch.int32)
        for layer, row in zip(self.layers, self.votes):
            layer.replica_step_votes = row
        self.counts = torch.zeros((n, 256), device=device, dtype=torch.int32)
        group = self._group()
        if group.size() != self.layout.num_ranks:
            raise ValueError(f"EP8 replicas on a group of {group.size()} ranks")
        # The first all-to-all on a group sets up its peer connections (about 1.5 s).
        start = time.perf_counter()
        ranks = self.layout.num_ranks
        dist.all_reduce(
            torch.zeros(n * 256, device=device, dtype=torch.int32), group=group
        )
        size = (32 << 20) if device.type == "cuda" else 64
        tx = torch.zeros((ranks, size), device=device, dtype=torch.uint8)
        rx = torch.empty_like(tx)
        dist.all_to_all_single(
            rx,
            tx,
            output_split_sizes=[1] * ranks,
            input_split_sizes=[1] * ranks,
            group=group,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        del tx, rx
        logger.info(
            "Ergo EP8 decode-driven replica refresh attached to %d layers (%.1f s)",
            n,
            time.perf_counter() - start,
        )

    def begin(self, forward_batch, num_rows: int, device) -> bool:
        return False

    def _group(self):
        if self.fixed_group is not None:
            return self.fixed_group
        from sglang.srt.runtime_context import get_parallel

        return get_parallel().moe_ep_group.device_group

    @torch.no_grad()
    def on_forward_end(self, forward_batch) -> None:
        mode = forward_batch.forward_mode
        if not (mode.is_target_verify() or mode.is_decode()):
            return
        if self.group is None:
            group = self._group()
            self.group, self.rank = group, group.rank()
            # Capture and warm-up launches ran with mode zero.
            self.votes.zero_()
            self.votes[:, 0].fill_(self.mode)
            logger.info(
                "Ergo EP8 decode-driven replica refresh on: first selection after %d rows, "
                "then up to %d rows apart, %d layer(s) every %d steps",
                self.first_rows,
                self.interval,
                self.layers_per_pass,
                self.stride,
            )
            return
        self.deferred.poll()
        rows = forward_batch.input_ids.shape[0]
        self.steps += 1
        if self.min_rows <= -(-rows // self.layout.num_ranks) <= self.max_rows:
            self.remaining -= rows
            self.rows += rows
        if self.plan is not None:
            if self.steps % self.stride == 0:
                self._refill_some()
                if self.plan is None and self.timer is not None:
                    self.timer.save()
            return
        if self.timer is not None and self.timer.saved is not None:
            self.timer.step(forward_batch.batch_size)
        if self.snapshot is not None:
            self.wait -= 1
            if self.wait <= 0:
                self._select()
        elif self.remaining <= 0:
            self._snapshot()

    def _snapshot(self) -> None:
        counts = self.votes[:, 1:].contiguous()
        dist.all_reduce(counts, group=self.group)
        self.votes[:, 1:].zero_()
        stale = None
        if self.refreshes == 0:
            tables = torch.stack([layer.replica_alt_phys for layer in self.layers])
            stale = _to_host((tables >= 0).sum())
        window = _to_host(counts)
        event = None
        if counts.device.type == "cuda":
            event = torch.cuda.Event()
            event.record()
        self.snapshot = dict(window=window, stale=stale, event=event, rows=self.rows)
        self.wait = SELECT_DELAY
        self.rows = 0
        self.window = min(self.interval, 2 * self.window)
        self.remaining = self.window

    def _select(self) -> None:
        snap = self.snapshot
        if snap["event"] is not None:
            snap["event"].synchronize()
            snap["event"] = None
        window = snap["window"].long()
        if self.carry is not None:
            window = window + self.carry
        totals = window.sum(dim=1)
        if int(totals.min()) < self.min_votes:
            self.snapshot, self.carry = None, window
            self.window = self.remaining = self.first_rows
            logger.warning(
                "Ergo EP8 decode replica window carried over: %d rows, per-layer votes %d..%d",
                snap["rows"],
                int(totals.min()),
                int(totals.max()),
            )
            return
        self.carry = None
        snap["window"] = window
        if self.timer is not None:
            self.timer.show()
            self.timer.prev = None
        start = time.perf_counter()
        super()._select()
        if self.rank == 0:
            logger.info(
                "Ergo EP8 decode replica selection %d planned in %.1f ms after %d steps",
                self.refreshes,
                1e3 * (time.perf_counter() - start),
                self.steps,
            )


def build(layers) -> DecodeReplicaRefresh:
    """The refresh configured by the SGLANG_OPT_ERGO_EP8_REPLICAS_DECODE* flags."""
    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import get_parallel

    slots = envs.SGLANG_OPT_ERGO_EP8_REPLICAS.get()
    if slots <= 0 or not envs.SGLANG_OPT_ERGO_EP8_REPLICAS_XOR.get():
        raise ValueError(
            "SGLANG_OPT_ERGO_EP8_REPLICAS_DECODE needs SGLANG_OPT_ERGO_EP8_REPLICAS "
            "and the XOR gate, which records the votes"
        )
    plan = layers[0].replica_plan
    return DecodeReplicaRefresh(
        layers,
        num_ranks=get_parallel().moe_ep_size,
        own=plan.num_local - plan.num_replicas,
        slots=slots,
        interval=envs.SGLANG_OPT_ERGO_EP8_REPLICAS_DECODE_REFRESH_ROWS.get(),
        first_rows=envs.SGLANG_OPT_ERGO_EP8_REPLICAS_DECODE_FIRST_ROWS.get(),
        stride=envs.SGLANG_OPT_ERGO_EP8_REPLICAS_DECODE_STRIDE.get(),
        min_rows=envs.SGLANG_OPT_ERGO_EP_REPLICAS_MIN_ROWS.get(),
        max_rows=envs.SGLANG_OPT_ERGO_EP_REPLICAS_MAX_ROWS.get(),
        abba=envs.SGLANG_OPT_ERGO_EP8_REPLICAS_DECODE_ABBA.get(),
        layers_per_pass=1,
        verify=envs.SGLANG_OPT_ERGO_EP8_REPLICAS_VERIFY.get(),
    )
