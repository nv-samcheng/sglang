"""Newest-first decode on one worker of a pooled fleet (decode pause add-on).

Select with SGLANG_OPT_ERGO_DECODE_PAUSE=newestfirst[,key=value...].

The fleet router normally keeps one request on each worker and owns the tail
budgets. When it places a second request on a busy worker, this policy lets
the newest request decode alone and pauses the older ones. The mark is sticky,
so the router can predict which request yields from dispatch order alone.

A paused request resumes when no protected request is left, or once it has
been paused for `maxpause` seconds. `budget` caps the share of requests that
may ever be marked, as a safety net behind the router. Sustained load above
`satload` requests, or a queue, switches to normal batching.

Runs on the controller's modeled clock, so it adds no cross-rank traffic to
the decode loop.
"""

import dataclasses

try:
    from ..decode_pause import Policy
except ImportError:  # loaded standalone by a simulator
    from decode_pause import Policy


@dataclasses.dataclass
class Params:
    maxpause: float = 45.0  # s, bound on total paused time per request
    vbatch: int = 2  # marked requests run together when none is protected
    budget: float = 0.15  # share of requests that may be marked
    bank: float = 200.0  # requests' worth of credit kept
    debt: float = 150.0  # requests' worth of credit that may be borrowed
    backlog: int = 2  # more waiting requests than this => overload
    satload: int = 3  # this many requests in flight ...
    sattime: float = 90.0  # ... continuously for this long => overload; 0 = off
    recover: float = 5.0  # s of calm before pausing resumes


class NewestFirstPolicy(Policy):
    Params = Params
    clock = "model"

    def __init__(self, params):
        super().__init__(params)
        p = params
        if p.maxpause <= 0 or p.vbatch < 1 or p.satload < 2:
            raise ValueError("newestfirst maxpause > 0, vbatch >= 1, satload >= 2")
        if not 0.0 <= p.budget <= 1.0 or min(
            p.bank, p.debt, p.sattime, p.recover, p.backlog
        ) < 0:
            raise ValueError("newestfirst budget in [0, 1] and other limits >= 0")
        self.top = p.budget * p.bank
        self.debt = p.budget * p.debt
        self.bal = 0.0
        self.over = False
        self.calm = self.sat = self.dip = None
        self.live = 0
        self.n = dict(iv=0, skip=0, ovl=0)

    def _resume(self):
        self.over = False
        self.calm = self.sat = self.dip = None

    def on_start(self, ctx, t):
        self.live += 1
        self.bal = min(self.top, self.bal + self.p.budget)

    def on_finish(self, ctx, t):
        self.live -= 1
        if self.live == 0 and ctx.waiting == 0:
            # The modeled clock stands still while idle; an empty worker is calm.
            self._resume()

    def _overloaded(self, nwait, tracks, now):
        p = self.p
        total = nwait + len(tracks)
        trip = nwait > p.backlog
        if p.sattime > 0:
            if total >= p.satload:
                self.dip = None
                if self.sat is None:
                    self.sat = now
                elif now - self.sat >= p.sattime:
                    trip = True
            elif self.sat is not None:
                if self.dip is None:
                    self.dip = now
                if total <= 1 or now - self.dip > 1.0:
                    self.sat = self.dip = None
        if trip:
            if not self.over:
                self.n["ovl"] += 1
            self.over = True
            self.calm = None
        elif self.over:
            if nwait > 0 or total >= p.satload:
                self.calm = None
            elif self.calm is None:
                self.calm = now
            elif now - self.calm >= p.recover:
                self._resume()
        return self.over

    def select(self, ctx, tracks):
        p = self.p
        if self._overloaded(ctx.waiting, tracks, ctx.now) or len(tracks) <= 1:
            return ()
        free = sorted((t for t in tracks if not t.low), key=lambda t: t.seq)
        keep = len(free)
        for v in free[:-1]:
            if not v.pausable:
                continue
            if self.bal + self.debt < 1.0:
                self.n["skip"] += 1
                break
            v.low = True
            ctx.num_low += 1
            self.bal -= 1.0
            self.n["iv"] += 1
            keep -= 1
        room = (1 if keep else p.vbatch) - keep
        out = []
        for v in sorted((t for t in tracks if t.low), key=lambda t: (t.gen, t.seq)):
            if room > 0:
                room -= 1
            elif v.paused_s < p.maxpause:
                out.append(v)
        return out

    def summary(self):
        return f"nf_bal={self.bal:.1f}" + "".join(f" {k}={v}" for k, v in self.n.items())


POLICY = NewestFirstPolicy
