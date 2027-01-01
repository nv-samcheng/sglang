"""Stall-aware dual tail-budget policy for low concurrency (decode_pause v2/v3).

Keeps at most `cap` protected decoders while two budgets last. A newcomer
waits in the queue until just before its TTFT deadline. Then it either stays
queued as a TTFT victim or is admitted and the most-generated decoder is
paused as an ITL victim. Prefills that would push a protected decoder past the
ITL target are deferred, and prefills that cannot meet the TTFT target anyway
run only when no protected decoder is active.

Only observable inputs: arrival and completion times, prompt and uncached
length, tokens generated so far. max_new_tokens is never read.
"""

import dataclasses
from collections import deque

try:
    from ..decode_pause import Policy
except ImportError:  # loaded standalone by a simulator
    from decode_pause import Policy

INF = float("inf")

# Prefill forward seconds on V3 TP8 with prefill graphs to 2047 tokens.
_CO = (0.01909, 0.02467, 0.03317, 0.02069, 0.00302, 0.00449, 0.01462, 0.02809, 0.00251)


def pass_cost(n, c, spg=False, peer=False):
    a, b, d, e, f, g, h, att, cx = _CO
    v = a + b * min(n, 1024) / 1e3 + d * max(0.0, min(n, 2048) - 1024) / 1e3
    if n >= 2048:
        v += e + f * (min(n, 6144) - 2048) / 1e3
        if n > 6144:
            v += g + h * (n - 6144) / 1e3
        elif spg:
            v -= max(0.0, 0.040 - 0.008 * (n - 2048) / 1e3)
    v += att * n * (c + n / 2) / 1e9 + cx * c / 1e5
    return v * 0.86 if peer and n >= 4096 else v


def _bucket(n):
    return 0 if n < 1024 else 1 if n < 2048 else 2 if n <= 6144 else 3


@dataclasses.dataclass
class Params:
    cap: int = 2  # protected decoders
    itl: float = 1.95  # ITL target, ms per token
    ttft: float = 0.345  # TTFT target, s
    ib: float = 0.09  # share of requests that may miss the ITL target
    ifloor: float = 0.07  # share of chosen ITL victims allowed whatever the misses
    tb: float = 0.088  # share that may miss the TTFT target
    gtb: float = 0.07  # TTFT share usable for stall-guard deferrals
    natx: float = 0.03  # extra TTFT share for prefills that miss anyway
    credit: float = 120.0  # fixed burst allowance, in requests
    repay: float = 0.5  # allowance repaid per observed request
    guard: float = 0.005  # defer a prefill leaving less slack (s); 0 = off
    gdoom: float = 0.3  # stop guarding decoders further behind than this (s)
    gq: bool = True
    soft: float = 0.0  # hold below cap while at least `softmin` decode (s)
    softmin: int = 1
    margin: float = 0.03  # fixed safety before the TTFT deadline (s)
    mq: float = 0.8  # quantile of observed prefill error added to the margin
    gap: float = 0.008  # client-side time the server does not see (s)
    ingress: float = 0.025  # assumed ingress without a measured stamp (s)
    ingk: float = 0.006  # ... plus this per 100K prompt tokens
    prefer: str = "q"  # q, p, bal
    maxwait: float = 40.0  # longest wait or pause of a victim (s)
    vbatch: int = 2  # ITL victims run together when nothing is protected
    qrel: int = 0  # release TTFT victims while protected <= qrel
    qbatch: int = 2  # requests admitted together when nothing is protected
    vrel: int = 0  # resume one ITL victim while protected <= vrel
    qcheap: float = 0.0  # release TTFT victims cheaper than this at qrel+1 (s)
    qwait: float = 0.0  # bound for TTFT victims (s); 0 = maxwait
    fill: bool = False
    nat: bool = True
    spg: bool = False  # SP prefill graphs beyond 2048 tokens
    peer: bool = False  # peer attention and replicated shared expert from 4096
    chunk: int = 16384
    learn: bool = True
    pscale: float = 1.0
    lead: float = 0.008  # the next launch trails the clock by about one step
    join: float = 0.12  # co-admit held requests due within this (s)
    space: bool = True  # let an in-flight prefill emit before the next launch
    ovh: bool = True  # learn the delay between a decision and its launch
    hold: float = -1.0  # longest wait at cap before deciding (s); <0 = deadline
    ghold: float = -1.0  # longest stall-guard deferral below cap (s)
    nap: float = 1.0  # longest skip between admission checks (s)
    backlog: int = 24  # more waiting than this beside decoders => stock mode
    sat: int = 0  # this many in flight for `sattime` s => stock mode; 0 = off
    sattime: float = 90.0
    recover: float = 5.0  # s of calm before leaving stock mode
    trace: bool = False  # append per-request records to the summary line


class _S:
    __slots__ = ("est", "q", "seen", "rel", "b", "n", "ver", "un", "dec", "why", "live")

    def __init__(self):
        self.est = 0.0
        self.q = False
        self.seen = None
        self.rel = False
        self.b = 0
        self.n = -1
        self.ver = -1
        self.un = -1.0
        self.dec = None
        self.why = 0
        self.live = False


class LowC(Policy):
    Params = Params
    gates_admission = True
    gates_idle = True
    clock = "exact"

    def __init__(self, p):
        super().__init__(p)
        if p.cap < 1 or p.itl <= 0 or p.ttft <= 0 or p.maxwait <= 0:
            raise ValueError("lowc needs cap >= 1 and positive itl, ttft, maxwait")
        if p.prefer not in ("q", "p", "bal"):
            raise ValueError(f"unknown lowc prefer {p.prefer!r}")
        if not (0 <= p.ib <= 1 and 0 <= p.tb <= 1 and 0 <= p.mq <= 1):
            raise ValueError("lowc budgets and mq must be in [0, 1]")
        if p.chunk < 1 or p.nap <= 0 or p.pscale <= 0:
            raise ValueError("lowc needs positive chunk, nap, pscale")
        self.gate = p.itl / 1e3
        self.n = 0
        self.imiss = 0
        self.tmiss = 0
        self.nlow = 0
        self.late = 0
        self.scale = [p.pscale] * 4
        self.err = [deque(maxlen=64) for _ in range(4)]
        self.ratio = [deque(maxlen=48) for _ in range(4)]
        self.pad = [0.005, 0.012, 0.012, 0.02]
        self.ver = 0
        self.ovh = 0.0
        self.noing = 0
        self.uerr = 0
        self.npass = 0
        self.nfit = 0
        self.bias = 0.0
        self.nbias = 0
        self.why = [0, 0, 0, 0]  # late: doomed, deferred, direct, unseen
        self.stuck = 0
        self.qw = p.qwait or p.maxwait
        self.live = 0
        self.sat = self.dip = self.calm = None
        self.stock = False
        self.nstock = 0
        self.rec = []
        self.last = None  # (seq, passes) of the previous pick
        self.fails = 0

    # -- helpers ---------------------------------------------------------
    def _st(self, t):
        s = t.state
        if s is None:
            s = t.state = _S()
        return s

    def _unseen(self, ctx, t, s):
        if s.un < 0:
            p = self.p
            s.un = p.gap
            if not ctx.exact or t.queued - t.arrived <= 1e-6:
                s.un += p.ingress + p.ingk * t.prompt_len / 1e5
                self.noing += 1
        return s.un

    def _cost(self, t, s):
        n = t.uncached
        if s.n == n and s.ver == self.ver:
            return s.est
        c = max(0, t.prompt_len - n)
        ch = self.p.chunk
        v, d = 0.0, 0
        while d < n:
            k = min(ch, n - d)
            v += pass_cost(k, c + d, self.p.spg, self.p.peer) * self.scale[_bucket(k)]
            d += k
        s.est, s.n, s.b, s.ver = v, n, _bucket(n), self.ver
        return v

    def _N(self):
        p = self.p
        return self.n + max(0.0, p.credit - p.repay * self.n)

    def _slack(self, t, now):
        if t.started is None:
            return 0.0
        return max(t.gen - 1, 0) * self.gate - (now - t.started)

    def _imisses(self, tracks):
        return self.imiss + sum(1 for t in tracks if t.low)

    def _iused(self, tracks, N):
        p = self.p
        u = self._imisses(tracks)
        if p.ifloor > 0:
            u = min(u, self.nlow + (p.ib - p.ifloor) * N)
        return u

    def _join(self, s):
        if not s.live:
            s.live = True
            self.live += 1

    def _leave(self, s):
        if s.live:
            s.live = False
            self.live -= 1
            if self.live == 0:
                self.sat = self.dip = None
                self.stock = False
                self.calm = None

    def _stock(self, now, nwait, nrun):
        """Fall back to stock scheduling under sustained overload."""
        p = self.p
        total = nwait + nrun
        trip = p.backlog > 0 and nwait > p.backlog and nrun > 0 and self.n > 0
        if p.sat > 0:
            if total >= p.sat:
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
            if not self.stock:
                self.nstock += 1
            self.stock = True
            self.calm = None
        elif self.stock:
            if nwait > 0 or (p.sat > 0 and total >= p.sat):
                self.calm = None
            elif self.calm is None:
                self.calm = now
            elif now - self.calm >= p.recover:
                self.stock = False
                self.sat = self.dip = self.calm = None
        return self.stock

    # -- lifecycle -------------------------------------------------------
    def on_arrive(self, ctx, t):
        self._join(self._st(t))

    def on_drop(self, ctx, t):
        s = self._st(t)
        self._leave(s)
        # One-token responses (warmup) calibrate the prefill model too.
        if t.gen == 1 and t.admitted is not None:
            self._fit(ctx, t, t.admitted)

    def on_prefill(self, ctx, d):
        self.npass += 1

    def _fit(self, ctx, t, end):
        """Rescale the prefill model from a request's own forward stamps."""
        p = self.p
        if not p.learn or not ctx.exact or t.launched is None:
            return
        if t.prefill_batch != 1 or t.prompt_len < 1024:
            return
        ch = p.chunk
        n = t.uncached
        if n <= 0 or (n <= ch and abs(t.prefill_tokens - n) > 256):
            return
        c = max(0, t.prompt_len - n)
        raw, d = 0.0, 0
        while d < n:
            k = min(ch, n - d)
            raw += pass_cost(k, c + d, p.spg, p.peer)
            d += k
        obs = end - t.launched
        if not 0.4 * raw < obs < 2.5 * raw:
            return
        self.nfit += 1
        b = _bucket(n)
        e, q = self.err[b], self.ratio[b]
        q.append(min(max(obs / raw, 0.6), 1.6))
        # Median of recent ratios, shrunk toward the prior while samples are few.
        med = sorted(q)[len(q) // 2]
        w = len(q) / (len(q) + 4.0)
        self.scale[b] = w * med + (1 - w) * p.pscale
        self.ver += 1
        e.append(obs - raw * self.scale[b])
        if len(e) >= 12:
            v = sorted(e)
            self.pad[b] = min(0.05, max(0.004, v[int(p.mq * (len(v) - 1))]))

    def on_start(self, ctx, t):
        s = self._st(t)
        self._join(s)
        self.n += 1
        self._fit(ctx, t, t.started)
        if s.n >= 0 and abs(s.n - t.uncached) > 512:
            self.uerr += 1
        if s.dec is not None and ctx.exact and t.launched is not None:
            d = t.launched - s.dec
            if -0.005 < d < 0.1:
                self.ovh += 0.1 * (min(max(d, 0.0), 0.03) - self.ovh)
            e = t.started - s.dec - s.est
            if t.prefill_batch == 1 and abs(e) < 0.2:
                self.bias += e
                self.nbias += 1
        if t.started - t.arrived + self._unseen(ctx, t, s) > self.p.ttft:
            self.tmiss += 1
            if not s.q:
                self.late += 1
                self.why[s.why if s.dec is not None else 3] += 1

    def on_finish(self, ctx, t):
        s = self._st(t)
        self._leave(s)
        if t.gen > 1 and (t.ended - t.started) / (t.gen - 1) > self.gate:
            self.imiss += 1
        if self.p.trace and len(self.rec) < 4000:
            a = t.arrived
            ms = lambda x: -1 if x is None else round((x - a) * 1e3)
            tag = ("p" if t.low else "") + ("q" if s.q else "") + "ngd"[min(s.why, 2)]
            self.rec.append(
                f"{a:.3f}:{t.prompt_len}:{s.n}:{t.uncached}:{t.gen}:{ms(t.queued)}:"
                f"{ms(s.dec)}:{ms(t.launched)}:{ms(t.started)}:{ms(t.ended)}:"
                f"{round(s.est * 1e3)}:{t.prefill_batch}:{t.paused_s:.2f}:{tag}"
            )

    def summary(self):
        out = (
            f"n={self.n} imiss={self.imiss} tmiss={self.tmiss} late={self.late} "
            f"scale={'/'.join(f'{x:.2f}' for x in self.scale)} "
            f"pad={'/'.join(f'{x * 1e3:.0f}' for x in self.pad)} "
            f"fit={self.nfit}/{self.npass} ovh={self.ovh * 1e3:.1f} "
            f"bias={self.bias / max(self.nbias, 1) * 1e3:.1f} "
            f"why={'/'.join(map(str, self.why))} noing={self.noing} "
            f"uerr={self.uerr} stuck={self.stuck} stock={self.nstock}"
        )
        if self.rec:
            out += " rec=" + ";".join(self.rec)
            self.rec = []
        return out

    # -- decode ----------------------------------------------------------
    def demoted(self, t):
        return t.low and not self._st(t).rel

    def _split(self, now, tracks):
        mw = self.p.maxwait
        free, vic = [], []
        for t in tracks:
            if t.low:
                s = self._st(t)
                if not s.rel and (now - t.started > mw or not t.pausable):
                    s.rel = True
                (free if s.rel else vic).append(t)
            else:
                free.append(t)
        return free, vic

    def select(self, ctx, tracks):
        p, now = self.p, ctx.now
        if self._stock(now, ctx.waiting, len(tracks)):
            for t in tracks:
                if t.low:
                    self._st(t).rel = True
            return ()
        free, vic = self._split(now, tracks)
        if len(free) > p.cap:
            N = self._N()
            lim = p.ib * N
            used = self._iused(tracks, N)
            if used + 1 <= lim:
                cand = sorted(
                    (t for t in free if not t.low and t.pausable),
                    key=lambda t: (-t.gen, t.seq),
                )
                for t in cand:
                    if len(free) <= p.cap or used + 1 > lim:
                        break
                    t.low = True
                    ctx.num_low += 1
                    self.nlow += 1
                    used += 1
                    free.remove(t)
                    vic.append(t)
        if not vic:
            return ()
        vic.sort(key=lambda t: (t.gen, t.seq))
        if free:
            k = max(0, p.cap - len(free)) if p.fill else 0
            if len(free) <= p.vrel:
                k = max(k, 1)
        else:
            k = max(1, p.vbatch)
        return vic[k:]

    # -- admission -------------------------------------------------------
    def admit(self, ctx, waiting, tracks):
        p = self.p
        now = max(ctx.now, ctx.ready_at)
        if self._stock(ctx.now, len(waiting), len(tracks) + ctx.prefilling):
            self.last = None
            return None
        if ctx.prefilling:
            return []
        if p.space and ctx.prefill_passes and ctx.prefill_step == ctx.step:
            for t in tracks:
                if t.started is None:
                    ctx.wake_step = ctx.step + 1
                    return []
        if self.last is not None:
            seq, passes = self.last
            self.last = None
            if passes == ctx.prefill_passes and any(t.seq == seq for t in waiting):
                self.fails += 1
                if self.fails >= 8:
                    # The engine keeps refusing our pick: use its own order.
                    self.fails = 0
                    self.stuck += 1
                    return None
            else:
                self.fails = 0
        out = self._admit(ctx, waiting, tracks, now)
        if out:
            self.last = (out[0].seq, ctx.prefill_passes)
            for t in out:
                t.state.dec = now
        return out

    def _admit(self, ctx, waiting, tracks, now):
        p = self.p
        ovh = self.ovh if p.ovh else 0.0
        free, vic = self._split(now, tracks)
        nf = len(free)
        cand, held = [], []
        for t in waiting:
            if not t.pausable:
                continue
            s = self._st(t)
            if s.seen is None:
                s.seen = now
                self._unseen(ctx, t, s)
            self._cost(t, s)
            (held if s.q else cand).append(t)
        cand.sort(key=lambda t: t.seq)
        held.sort(key=lambda t: t.seq)

        if nf == 0:
            for t in cand:
                if t.state.why == 0:
                    t.state.why = 2
            if not held:
                return cand
            out, tok = [], 0
            for t in cand + held:
                if out and (tok + t.uncached > p.chunk or len(out) >= p.qbatch):
                    break
                out.append(t)
                tok += t.uncached
            return out

        wake = INF
        for t in held:
            due = t.arrived + self.qw - t.state.un
            if nf <= p.qrel or now >= due:
                return [t]
            if nf == p.qrel + 1 and t.state.est < p.qcheap:
                return [t]
            wake = min(wake, due)
        for t in vic:
            wake = min(wake, t.started + p.maxwait + 0.01)

        N = self._N()
        ilim, tlim, glim, nlim = p.ib * N, p.tb * N, p.gtb * N, (p.tb + p.natx) * N
        tu = self.tmiss + len(held)
        for t in tracks:
            if t.started is None and t.state is not None and t.state.q:
                tu += 1
        iu = self._iused(tracks, N)
        ms = INF
        for t in free:
            x = self._slack(t, now)
            if x < ms and (p.gdoom <= 0 or x > -p.gdoom):
                ms = x

        def hold(t, s):
            nonlocal tu, wake
            s.q = True
            ctx.num_held += 1
            tu += 1
            wake = min(wake, t.arrived + self.qw - s.un)

        def can(lim):
            return tu + 1 <= lim

        live = []
        for t in cand:
            s = t.state
            if s.seen - t.arrived + s.un + s.est > p.ttft:
                s.why = 0
                if p.nat and can(nlim):
                    hold(t, s)
                    continue
            elif s.why == 0:
                s.why = 2
            left = (
                p.ttft - p.margin - self.pad[s.b] - ovh - s.est
                - (now - t.arrived + s.un)
            )
            live.append([left, t])
        if len(live) > 1:
            # Latest feasible start when the held requests run back to back.
            live.sort(key=lambda x: (x[0] + x[1].state.est, x[1].seq))
            for i in range(len(live) - 2, -1, -1):
                live[i][0] = min(live[i][0], live[i + 1][0] - live[i][1].state.est)

        guarded = False
        for i, (left, t) in enumerate(live):
            s = t.state
            cost = s.est
            hurt = p.guard != 0 and ms - cost < p.guard
            if nf < p.cap:
                soft = p.soft > 0 and nf >= p.softmin
                if not hurt and not soft:
                    return self._more(t, live, nf, ms - cost)
                wait = left if hurt else min(left, s.seen + p.soft - now)
                if hurt and p.ghold >= 0:
                    wait = min(wait, s.seen + p.ghold - now)
                if wait > p.lead:
                    s.why = 1
                    wake = min(wake, now + wait - p.lead)
                    guarded = guarded or hurt
                    continue
                if hurt and p.gq and can(glim):
                    hold(t, s)
                    continue
                return [t]
            wait = left if p.hold < 0 else min(left, s.seen + p.hold - now)
            if wait > p.lead:
                s.why = 1
                wake = min(wake, now + wait - p.lead)
                continue
            I, T = iu + 1 <= ilim, can(tlim)
            if I and T:
                if p.prefer == "q" or (hurt and p.gq):
                    useq = True
                elif p.prefer == "p":
                    useq = False
                else:
                    useq = tu / tlim < iu / ilim
            else:
                useq = T
            if useq:
                hold(t, s)
                continue
            out = [t]
            if p.join > 0 and not I and t.uncached < p.chunk:
                tok = t.uncached
                for l2, u in live[i + 1 :]:
                    if l2 > p.join or len(out) >= 4:
                        break
                    if tok + u.uncached <= p.chunk:
                        out.append(u)
                        tok += u.uncached
            return out
        if guarded:
            wake = min(wake, now + 0.03)  # slack recovers over time
        if wake < INF:
            ctx.wake_at = max(min(wake, ctx.now + p.nap), ctx.now + 1e-4)
        return []

    def _more(self, t, live, nf, slack):
        p = self.p
        out = [t]
        tok = t.uncached
        for _, u in live:
            if nf + len(out) >= p.cap:
                break
            if u is t or tok + u.uncached > p.chunk:
                continue
            extra = 0.6 * u.state.est
            if p.guard != 0 and slack - extra < p.guard:
                continue
            out.append(u)
            tok += u.uncached
            slack -= extra
        return out


POLICY = LowC
