"""Slack-aware pairing on one worker of a pooled fleet (decode pause add-on).

Select with SGLANG_OPT_ERGO_DECODE_PAUSE=slackpair[,key=value...].

Up to `cap` protected requests decode together while each is projected to stay
within the ITL target `gate`. Slack is the time a request may still spend
before its average ITL exceeds `gate`. When one of a pair falls behind and the
other has slack to spare, the richer one yields briefly. Otherwise the oldest
protected request is demoted. Demoted requests run when nothing protected is
decoding, or once they have been paused for `maxpause` seconds in total.

`budget` caps the share of requests that may be demoted. Sustained load or a
queue switches to normal batching.
"""

import dataclasses
from collections import deque

try:
    from ..decode_pause import Policy
except ImportError:  # loaded standalone by a simulator
    from decode_pause import Policy


@dataclasses.dataclass
class Params:
    gate: float = 1.69  # ITL target, ms per output token
    cap: int = 2  # most protected requests decoding together
    hor: float = 0.3  # s ahead over which a loss of slack is projected
    thr: float = 0.0  # s of projected slack required to keep sharing
    tol: float = 0.01  # extra allowance (s) for a fresh request, fading over `fade` tokens
    fade: float = 300.0
    lend: float = 0.3  # longest temporary yield that rescues a partner (s); 0 = off
    lres: float = 0.05  # slack the yielding partner keeps (s)
    learn: bool = True  # correct rates and the startup offset from observations
    lag: float = 0.0  # s added to elapsed time
    maxpause: float = 45.0  # s, bound on total paused time per request
    vbatch: int = 2  # demoted requests run together when none is protected
    budget: float = 0.12  # share of requests that may be demoted
    bank: float = 200.0  # requests' worth of credit kept
    debt: float = 150.0  # requests' worth of credit that may be borrowed
    backlog: int = 2  # more waiting requests than this => overload
    satload: int = 4  # this many requests in flight ...
    sattime: float = 90.0  # ... continuously for this long => overload; 0 = off
    recover: float = 5.0  # s of calm before pausing resumes


class SlackPairPolicy(Policy):
    Params = Params
    clock = "exact"

    def __init__(self, params):
        super().__init__(params)
        p = params
        if p.gate <= 0 or p.cap < 1 or p.maxpause <= 0 or p.vbatch < 1 or p.satload < 2 or p.fade <= 0:
            raise ValueError("slackpair needs gate > 0, cap >= 1, maxpause > 0, vbatch >= 1, satload >= 2")
        if not 0.0 <= p.budget <= 1.0 or min(p.bank, p.debt, p.sattime, p.recover, p.backlog, p.hor, p.lend) < 0:
            raise ValueError("slackpair budget in [0, 1] and other limits >= 0")
        self.g = p.gate / 1e3
        self.top = p.budget * p.bank
        self.debt = p.budget * p.debt
        self.bal = 0.0
        self.over = False
        self.calm = self.sat = self.dip = None
        self.live = 0
        self.lender = -1
        self.k = {}  # batch -> observed / modeled time per token
        self.acc = {}
        self.obs = None
        self.offs = deque(maxlen=50)
        self.off = 0.0
        self.n = dict(iv=0, skip=0, lend=0, ovl=0, miss=0)

    # -- lifecycle ---------------------------------------------------------
    def _resume(self):
        self.over = False
        self.calm = self.sat = self.dip = None

    def on_start(self, ctx, t):
        self.live += 1
        self.bal = min(self.top, self.bal + self.p.budget)
        t.state = ctx.prefill_passes

    def on_finish(self, ctx, t):
        self.live -= 1
        if t.gen > 1 and t.ended is not None and (t.ended - t.started) / (t.gen - 1) > self.g:
            self.n["miss"] += 1
        if self.live == 0 and ctx.waiting == 0:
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

    # -- estimates ---------------------------------------------------------
    def _rate(self, ctx, b):
        return ctx.cost.per_token(b) * self.k.get(b, 1.0)

    def _slack(self, t, now):
        if t.started is None:
            return self.p.tol
        g = max(t.gen - 1, 0)
        v = g * self.g - max(0.0, now - t.started - self.off) - self.p.lag
        if g < self.p.fade:
            v += self.p.tol * (1.0 - g / self.p.fade)
        return v

    def _learn(self, ctx, tracks):
        o = self.obs
        if o is not None:
            t0, passes, seen = o
            dt = ctx.now - t0
            if passes == ctx.prefill_passes and 0.0 < dt < 1.0:
                b = len(seen)
                acc = self.acc.setdefault(b, [0.0, 0.0])
                base = ctx.cost.per_token(b)
                for t in tracks:
                    g0 = seen.get(t.seq)
                    if g0 is not None:
                        acc[0] = acc[0] * 0.995 + dt
                        acc[1] = acc[1] * 0.995 + max(0, t.gen - g0) * base
                if acc[1] > 2.0:
                    self.k[b] = min(1.2, max(0.85, (acc[0] + 2.0) / (acc[1] + 2.0)))
        # Fixed offset between the first-token stamp and the tokens seen committed.
        for t in tracks:
            if t.state is not None and t.state >= 0 and t.gen > 16:
                clean = t.state == ctx.prefill_passes and t.paused_s == 0 and t.gen < 300
                t.state = -1
                if clean:
                    b = max(1, sum(1 for x in tracks if not x.paused))
                    d = (ctx.now - t.started) - (t.gen - 1) * self._rate(ctx, b)
                    if -0.03 < d < 0.03:
                        self.offs.append(d)
                        if len(self.offs) >= 10:
                            v = sorted(self.offs)
                            self.off = min(0.015, max(-0.01, v[len(v) // 2]))

    # -- decisions ---------------------------------------------------------
    def select(self, ctx, tracks):
        if not self.p.learn:
            return self._select(ctx, tracks)
        self._learn(ctx, tracks)
        out = self._select(ctx, tracks)
        off = {t.seq for t in out}
        act = [t for t in tracks if t.seq not in off]
        if act and all(t.started is not None for t in act):
            self.obs = (ctx.now, ctx.prefill_passes, {t.seq: t.gen for t in act})
        else:
            self.obs = None
        return out

    def _select(self, ctx, tracks):
        p = self.p
        # Under overlap the next step is chosen before an in-flight prefill ends.
        now = max(ctx.now, ctx.ready_at)
        if self._overloaded(ctx.waiting, tracks, ctx.now) or len(tracks) <= 1:
            self.lender = -1
            return ()
        free = sorted((t for t in tracks if not t.low), key=lambda t: t.seq)
        out = []
        lending = -1
        while len(free) > 1:
            if len(free) <= p.cap:
                loss = max(0.0, p.hor * (1.0 - self.g / self._rate(ctx, len(free))))
                s = [self._slack(t, now) for t in free]
                lo = min(range(len(free)), key=lambda i: (s[i], free[i].seq))
                short = s[lo] - loss < p.thr
                if p.lend > 0 and len(free) == 2:
                    hi = 1 - lo
                    gain = self.g / self._rate(ctx, 1) - 1.0
                    again = self.lender == free[hi].seq
                    goal = p.thr + loss + (0.02 if again else 0.0)
                    if (short or (again and s[lo] < goal)) and gain > 0 and free[hi].pausable:
                        d = max(0.0, goal - s[lo]) / gain
                        if d <= p.lend and s[hi] - d > p.lres:
                            lending = free[hi].seq
                            if not again:
                                self.n["lend"] += 1
                            out.append(free[hi])
                            break
                if not short:
                    break
            v = next((t for t in free[:-1] if t.pausable), None)
            if v is None:
                break
            if self.bal + self.debt < 1.0:
                self.n["skip"] += 1
                break
            v.low = True
            ctx.num_low += 1
            self.bal -= 1.0
            self.n["iv"] += 1
            free.remove(v)
        self.lender = lending
        keep = len(free)
        room = (1 if keep else p.vbatch) - keep
        for v in sorted((t for t in tracks if t.low), key=lambda t: (t.gen, t.seq)):
            if room > 0:
                room -= 1
            elif v.paused_s < p.maxpause:
                out.append(v)
        return out

    def summary(self):
        return (f"sp_bal={self.bal:.1f}" + "".join(f" {k}={v}" for k, v in self.n.items())
                + "".join(f" k{b}={v:.3f}" for b, v in sorted(self.k.items())) + f" off_ms={self.off * 1e3:.1f}")


POLICY = SlackPairPolicy
