"""Hold prefill intake until shortly before the in-flight forward ends.

The overlap PD prefill loop plans the next step as soon as the current one is
launched, so requests arriving during that forward miss the next step. With
SGLANG_OPT_DISAGG_PREFILL_LATE_INTAKE_MS set, the rank that receives input waits
until about that many milliseconds of the forward remain. Other ranks follow
through the usual input broadcast, so control flow stays identical.

Progress comes from CUDA events the attention backend records at a few layers
of the forward. The time between two of them gives the rate of this forward.
"""

from __future__ import annotations

import time

import torch

_MARKS = 8
_POLL_S = 0.001
_MAX_HOLD_S = 2.0


class _Progress:
    __slots__ = ("marks", "armed", "every", "layers", "pool")

    def __init__(self):
        self.marks = []
        self.armed = False
        self.every = 0
        self.layers = 0
        self.pool = []


_progress = _Progress()


def enabled() -> bool:
    return _progress.every > 0


def mark(layer_id: int) -> None:
    """Called by the attention backend on the forward stream."""
    p = _progress
    if not p.armed or layer_id >= p.layers:
        return
    if p.marks and layer_id < p.marks[-1][0] + p.every:
        return
    if torch.cuda.is_current_stream_capturing():
        return
    ev = p.pool.pop() if p.pool else torch.cuda.Event(enable_timing=True)
    ev.record()
    p.marks.append((layer_id, ev))


class LateIntake:
    def __init__(self, lead_ms: float, num_layers: int):
        self.lead = lead_ms / 1e3
        _progress.layers = num_layers
        _progress.every = max(1, num_layers // _MARKS)
        self.marks = []
        self.clock_stream = torch.cuda.Stream()
        self.clock = torch.cuda.Event(enable_timing=True)

    def begin(self) -> None:
        """Arm marking for the forward about to be launched."""
        _progress.pool.extend(ev for _, ev in self.marks)
        self.marks = _progress.marks = []
        _progress.armed = True

    def end(self) -> None:
        _progress.armed = False

    def hold(self, copy_done) -> float:
        """Wait until about `lead` seconds of the forward remain. Returns the
        seconds waited."""
        marks = self.marks
        if self.lead <= 0 or copy_done is None or len(marks) < 3:
            return 0.0
        t0 = now = time.monotonic()
        deadline = t0 + _MAX_HOLD_S
        layers = _progress.layers
        first_layer, first = marks[0]
        seen = 0
        release = None
        while now < deadline and not copy_done.query():
            i = seen
            while i + 1 < len(marks) and marks[i + 1][1].query():
                i += 1
            if i != seen:
                seen = i
                layer, ev = marks[i]
                spent = first.elapsed_time(ev) / 1e3
                total = spent * (layers - first_layer) / (layer - first_layer)
                # An event on an idle stream places `now` on the device clock.
                self.clock.record(self.clock_stream)
                self.clock.synchronize()
                now = time.monotonic()
                release = now + total - first.elapsed_time(self.clock) / 1e3 - self.lead
            if release is not None and now >= release:
                break
            time.sleep(_POLL_S)
            now = time.monotonic()
        return time.monotonic() - t0
