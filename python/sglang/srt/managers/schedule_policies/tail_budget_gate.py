"""Tail-budget admission gate for aggregated serving (opt-in).

Keeps the decode batch near a soft cap ``k``. A request that arrives while the
batch is at the cap waits until just before its TTFT deadline. At the deadline
it is either admitted, or, while fewer than ``budget`` of all requests have
missed the deadline, held as a victim until the batch drains to ``release`` or
``max_wait`` seconds pass. The same deadline also ends a prefill-decode
interval early for a request that would otherwise miss it.

Every decision depends only on inputs that are identical on all TP ranks:
the shared clock, queue contents, uncached lengths and the batch size.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, fields


@dataclass
class GateConfig:
    k: int = 6  # soft cap on running decoders
    k_low: int = 0  # tighter cap used while budget is plentiful (0 = off)
    low_frac: float = 0.5  # use k_low while used budget < low_frac * allowed
    ttft: float = 1.0  # client-side TTFT target, s
    margin: float = 0.10  # safety margin before the target, s
    overhead: float = 0.03  # client-side time outside the scheduler, s
    budget: float = 0.08  # share of requests allowed to miss the target
    prior: float = 150.0  # prior request count added to the budget base
    window: int = 0  # rolling window of requests for accounting (0 = all)
    release: int = 2  # victims run again once the batch is at most this
    release_n: int = 2  # victims released per pass
    max_wait: float = 30.0  # bound on any victim's wait, s
    guard: int = 1  # deadline overrides the prefill-decode interval
    piggy: int = 1  # fill an early pass with other admissible requests
    # Prefill cost model in ms, fitted on TP8 GB300: fixed + per 1K new tokens
    # + per (1K new tokens x 100K context tokens).
    graph_max: int = 2047  # largest graph-captured pass
    g_fix: float = 20.5  # graph passes up to 2047 tokens
    g_per_k: float = 22.1
    g2_fix: float = 32.0  # graph passes above 2047 tokens
    g2_per_k: float = 13.0
    e_fix: float = 59.0  # eager passes
    e_per_k: float = 12.0
    e_floor: float = 104.0
    ctx_ms: float = 4.8
    scale: float = 1.0
    chunk: int = 16384
    max_batch: int = 8
    log_every: int = 200  # requests between summary lines (0 = off)

    @classmethod
    def parse(cls, text: str) -> "GateConfig":
        cfg = cls()
        types = {f.name: f.type for f in fields(cls)}
        for item in text.replace(";", ",").split(","):
            item = item.strip()
            if not item:
                continue
            key, sep, val = item.partition("=")
            key = key.strip()
            if key not in types or not sep:
                raise ValueError(f"bad tail-budget gate option {item!r}")
            v = int(val) if types[key] in ("int", int) else float(val)
            if not math.isfinite(v) or v < 0:
                raise ValueError(f"bad tail-budget gate option {item!r}")
            setattr(cfg, key, v)
        if (
            cfg.k < 1
            or cfg.budget >= 1
            or cfg.max_wait <= 0
            or cfg.chunk < 1
            or cfg.max_batch < 1
            or cfg.scale <= 0
            or cfg.ttft - cfg.margin - cfg.overhead <= 0
        ):
            raise ValueError(f"invalid tail-budget gate config {cfg}")
        return cfg

    def pass_s(self, n: float, ctx: float) -> float:
        k = n / 1e3
        a = self.ctx_ms * k * (ctx + n / 2) / 1e5
        if n <= 2047 and self.graph_max >= 1792:
            v = self.g_fix + self.g_per_k * k + a
        elif n <= self.graph_max:
            v = self.g2_fix + self.g2_per_k * k + a
        else:
            v = max(self.e_floor + 0.3 * a, self.e_fix + self.e_per_k * k + a)
        return v * self.scale * 1e-3

    def est_s(self, n: int, ctx: int) -> float:
        n = max(1, n)
        m = -(-n // self.chunk)
        return self.pass_s(n / m, ctx + (n - n / m) / 2) * m


class GateReq:
    __slots__ = ("arr", "work", "ctx", "est", "victim")

    def __init__(self, arr, work, ctx, est):
        self.arr = arr
        self.work = work
        self.ctx = ctx
        self.est = est
        self.victim = False


class TailBudgetGate:
    def __init__(self, cfg: GateConfig):
        self.cfg = cfg
        self.limit = cfg.ttft - cfg.margin - cfg.overhead
        self.seen = 0
        self.missed = 0
        self.victims = 0
        self.early = 0
        self.forced = 0
        self.state = {}  # key -> GateReq
        self.hist = []  # rolling outcomes when cfg.window
        self.hist_i = 0
        self.finished = 0
        self.longest = 0.0
        self.ratio = 1.0  # observed / estimated pass time
        self.samples = 0

    def arrive(self, key, now: float, work: int, ctx: int) -> GateReq:
        self.seen += 1
        g = GateReq(now, work, ctx, self.cfg.est_s(work, ctx))
        self.state[key] = g
        return g

    def get(self, key):
        return self.state.get(key)

    def observe(self, est: float, took: float) -> None:
        """Track observed over estimated pass time, for the log only."""
        if est < 0.04 or not 0.25 * est < took < 4 * est:
            return
        r = took / est
        self.samples += 1
        rate = max(0.05, 1.0 / (self.samples + 4))
        self.ratio += rate * (r - self.ratio)

    def done(self, key, now: float) -> None:
        """The request's last prefill chunk has been computed."""
        g = self.state.pop(key, None)
        if g is None:
            return
        waited = now - g.arr + self.cfg.overhead
        self.finished += 1
        self.longest = max(self.longest, waited)
        miss = g.victim or waited > self.cfg.ttft
        w = self.cfg.window
        if w:
            if len(self.hist) < w:
                self.hist.append(miss)
            else:
                self.missed -= self.hist[self.hist_i]
                self.hist[self.hist_i] = miss
                self.hist_i = (self.hist_i + 1) % w
        self.missed += miss

    def drop(self, key) -> None:
        if self.state.pop(key, None) is not None:
            self.seen -= 1

    def summary(self) -> str:
        return (
            f"seen={self.seen} done={self.finished} missed={self.missed} "
            f"victims={self.victims} early={self.early} forced={self.forced} "
            f"longest_s={self.longest:.1f} cost_ratio={self.ratio:.2f}/{self.samples}"
        )

    def _base(self) -> float:
        n = len(self.hist) if self.cfg.window else self.seen
        return n + self.cfg.prior

    def plan(self, now, batch, queue, chunked, interval_ok, slots):
        """Choose this pass's admissions.

        queue: waiting keys in arrival order. chunked: (key, remaining, ctx) or None.
        Returns (run_chunk, [keys to admit in order]).
        """
        cfg = self.cfg
        lim = self.limit
        if batch == 0:
            return chunked is not None, list(queue)
        st = self.state
        run_chunk = False
        if chunked is not None:
            key, rem, ctx = chunked
            g = st.get(key)
            run_chunk = interval_ok
            if not run_chunk and cfg.guard and g is not None and not g.victim:
                w = now - g.arr
                run_chunk = w < lim and w + cfg.est_s(rem, ctx) >= lim
        if (chunked is not None and not run_chunk) or not queue or slots <= 0:
            return run_chunk, []
        # Victims count from the moment they are chosen, queued or in prefill.
        held = 0
        for g in st.values():
            if g.victim:
                held += 1
        base = self._base()
        allowed = cfg.budget * base
        used = self.missed + held
        cap = cfg.k
        if cfg.k_low and used < cfg.low_frac * allowed:
            cap = cfg.k_low
        free = cap - batch - (1 if chunked is not None else 0)
        urgent, ok, victims, later = [], [], [], []
        ahead = 0.0
        for key in queue:
            g = st.get(key)
            if g is None:
                if interval_ok:
                    ok.append(key)
                continue
            if g.victim:
                victims.append(key)
                continue
            est = g.est
            if free > 0 and interval_ok:
                ok.append(key)
                free -= 1
                continue
            w = now - g.arr
            can = free <= 0 and used + 1 <= allowed
            if can and est > lim:
                self._hold(g, key, victims)
                used += 1
                continue
            if w + est + ahead < lim:
                if free > 0:
                    later.append(key)
                continue
            if can:
                self._hold(g, key, victims)
                used += 1
                continue
            if (cfg.guard or free <= 0) and est < lim and w < lim:
                urgent.append(key)
                ahead += 0.5 * est
                self.forced += free <= 0
                free -= 1
            elif interval_ok:
                ok.append(key)
                free -= 1
        n = 0
        for key in victims:
            g = st[key]
            if now - g.arr >= cfg.max_wait or (
                batch <= cfg.release and n < cfg.release_n and interval_ok
            ):
                ok.append(key)
                n += 1
        if urgent and not interval_ok:
            self.early += 1
            if cfg.piggy and free > 0:
                ok.extend(later[:free])
        return run_chunk, (urgent + ok)[: max(0, min(slots, cfg.max_batch))]

    def _hold(self, g, key, victims):
        g.victim = True
        self.victims += 1
        victims.append(key)


class SharedClock:
    """Rank 0's clock in milliseconds, carried by the per-step request broadcast."""

    def __init__(self):
        self.origin = None
        self.ms = 0

    def read_ms(self) -> int:
        now = time.monotonic()
        if self.origin is None:
            self.origin = now
        return int((now - self.origin) * 1000)

    @property
    def now(self) -> float:
        return self.ms / 1000.0


# Set on every rank when the gate is enabled.
CLOCK = None
