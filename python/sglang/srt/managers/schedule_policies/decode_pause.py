"""Opt-in pausing of decoding requests (SGLANG_OPT_ERGO_DECODE_PAUSE).

A paused request keeps its KV cache and its place in the running batch, so it
still counts toward max-running-requests and the prefill memory budget. Each
decode step launches only the active subset.

This module is standard library only, so the same controller and policies can
run inside an offline simulator. Every tensor-parallel rank runs its own copy
and must reach the same decisions: policies may read only the fields of
`Track` and `Context`, and must break ties deterministically (use `Track.seq`).
The client's max_new_tokens is deliberately not exposed.
"""

from __future__ import annotations

import bisect
import dataclasses
import importlib
import importlib.util
import math
import os
import sys
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

# TP8 GB300 decode step in ms by batch size, from clean decode windows.
DEFAULT_STEP_MS = (
    (1, 7.5),
    (2, 9.3),
    (3, 10.7),
    (4, 11.8),
    (6, 13.4),
    (8, 15.0),
    (12, 17.8),
    (16, 19.5),
    (24, 23.0),
    (32, 25.6),
    (48, 31.0),
    (64, 35.7),
)


def parse_config(text: str) -> Dict[str, str]:
    """Parse ``name,key=value,key=value``; a leading bare word names the policy."""
    out: Dict[str, str] = {}
    for i, item in enumerate(p.strip() for p in text.split(",")):
        if not item:
            continue
        key, sep, value = item.partition("=")
        if not sep:
            if i != 0:
                raise ValueError(f"decode pause option {item!r} is not key=value")
            key, value = "policy", item
        key = key.strip()
        if key in out:
            raise ValueError(f"decode pause option {key!r} given twice")
        out[key] = value.strip()
    return out


def _coerce(name: str, default, raw: str):
    if isinstance(default, bool):
        low = raw.lower()
        if low in ("1", "true", "on", "yes"):
            return True
        if low in ("0", "false", "off", "no"):
            return False
        raise ValueError(f"decode pause option {name}={raw!r} is not a boolean")
    try:
        value = type(default)(raw)
    except ValueError:
        raise ValueError(f"decode pause option {name}={raw!r} is invalid") from None
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"decode pause option {name}={raw!r} is not finite")
    return value


def build_params(cls, options: Dict[str, str]):
    """Fill dataclass ``cls`` from ``options``, consuming the keys it knows."""
    kwargs = {}
    for f in dataclasses.fields(cls):
        if f.name in options:
            kwargs[f.name] = _coerce(f.name, f.default, options.pop(f.name))
    return cls(**kwargs)


class CostModel:
    """Deterministic estimate of step durations, in seconds."""

    def __init__(
        self,
        step_ms: Sequence[Tuple[int, float]] = DEFAULT_STEP_MS,
        step_scale: float = 1.0,
        prefill_ms: float = 25.0,
        prefill_us_per_token: float = 19.0,
        tokens_per_step: float = 4.0,
        attn_ns: float = 0.0,
    ):
        if not step_ms or any(b <= 0 or ms <= 0 for b, ms in step_ms):
            raise ValueError("decode pause step table needs positive entries")
        pts = sorted(step_ms)
        self._b = [b for b, _ in pts]
        self._s = [ms * step_scale / 1000.0 for _, ms in pts]
        self.prefill_fixed = prefill_ms / 1000.0
        self.prefill_per_token = prefill_us_per_token / 1e6
        self.tokens_per_step = tokens_per_step
        self.attn = attn_ns / 1e9
        self._cache: Dict[int, float] = {}

    @staticmethod
    def parse_table(text: str) -> List[Tuple[int, float]]:
        """``1:7.5/2:9.3/4:11.8`` -> [(1, 7.5), (2, 9.3), (4, 11.8)]."""
        return [
            (int(b), float(ms)) for b, ms in (p.split(":") for p in text.split("/"))
        ]

    def step(self, batch: int) -> float:
        hit = self._cache.get(batch)
        if hit is not None:
            return hit
        b, s = self._b, self._s
        if batch <= b[0] or len(b) == 1:
            v = s[0]
        else:
            i = min(max(bisect.bisect_left(b, batch), 1), len(b) - 1)
            v = s[i - 1] + (s[i] - s[i - 1]) * (batch - b[i - 1]) / (b[i] - b[i - 1])
        self._cache[batch] = v
        return v

    def per_token(self, batch: int) -> float:
        return self.step(max(batch, 1)) / self.tokens_per_step

    def prefill(self, tokens: int, context: int = 0) -> float:
        """One prefill of `tokens` new tokens after `context` cached ones."""
        tokens = max(tokens, 0)
        cost = self.prefill_fixed + self.prefill_per_token * tokens
        if self.attn:
            cost += self.attn * tokens * (max(context, 0) + tokens / 2)
        return cost


class Track:
    """What a policy knows about one request. Times are controller seconds."""

    __slots__ = (
        "seq",
        "prompt_len",
        "uncached",
        "arrived",
        "queued",
        "launched",
        "admitted",
        "prefill_batch",
        "prefill_tokens",
        "started",
        "ended",
        "gen",
        "steps",
        "paused",
        "paused_s",
        "pause_run_s",
        "pausable",
        "low",
        "state",
        "internal",
        "req",
    )

    def __init__(self, seq: int, prompt_len: int, now: float, req=None):
        self.seq = seq  # arrival order, identical on every rank
        self.prompt_len = prompt_len
        self.uncached = prompt_len  # prompt tokens not served from cache
        self.arrived = now  # clock=exact: when the server received it
        self.queued = now  # when the scheduler first saw it
        self.launched: Optional[float] = None  # start of its first prefill pass
        self.admitted: Optional[float] = None  # end of its final prefill pass
        self.prefill_batch = 0  # requests in its final prefill pass
        self.prefill_tokens = 0  # tokens computed in that pass
        self.started: Optional[float] = None  # first token; set once decoding
        self.ended: Optional[float] = None
        self.gen = 0  # output tokens committed so far
        self.steps = 0  # decode steps it ran
        self.paused = False
        self.paused_s = 0.0  # total time spent paused
        self.pause_run_s = 0.0  # length of the current pause
        self.pausable = True  # False: the controller will not pause it now
        self.low = False  # sticky low-priority mark, owned by the policy
        self.state = None  # free slot owned by the policy
        self.internal = False  # server warmup or health check: hidden, always runs
        self.req = req  # simulator handle; always None in the engine

    def ingress(self, default: float = 0.0) -> float:
        """Seconds between arrival and queueing: measured under clock=exact,
        else `default`."""
        return self.queued - self.arrived if self.queued > self.arrived else default

    def elapsed(self, now: float) -> float:
        return 0.0 if self.started is None else now - self.started

    def itl(self, now: float) -> float:
        """Seconds per output token since decode started."""
        return self.elapsed(now) / max(self.gen - 1, 1)


@dataclasses.dataclass
class Context:
    cost: CostModel
    max_running: int = 0
    now: float = 0.0
    step: int = 0  # decode steps launched
    seen: int = 0  # requests that joined decode
    finished: int = 0
    waiting: int = 0  # requests queued for prefill
    prefilling: int = 0  # requests mid chunked prefill, not yet in `tracks`
    num_low: int = 0  # requests ever marked low
    num_held: int = 0  # requests ever held past their TTFT target
    # clock=exact: estimated end of a prefill launched but not yet finished,
    # else `now`. The next pass cannot start before this.
    ready_at: float = 0.0
    exact: bool = False  # timestamps are measured
    prefill_step: int = -1  # `step` at the last prefill launch; -1 = none yet
    prefill_passes: int = 0  # prefill passes launched
    chunking: Optional[Track] = None  # the request mid chunked prefill
    chunk_left: int = 0  # its remaining tokens
    # Set by `admit` after holding everything: skip further `admit` calls
    # until `wake_at` or `wake_step`, or until the queue or batch changes.
    wake_at: float = 0.0
    wake_step: int = 0


@dataclasses.dataclass
class PrefillPass:
    """One finished prefill pass, for calibrating cost estimates."""

    tokens: int  # new tokens computed
    context: int  # mean cached tokens ahead of them
    batch: int  # requests in the pass
    decoding: int  # requests decoding when it launched
    begin: float
    end: float


class Policy:
    """Base policy: pause nothing and admit everything.

    Subclasses take their options in a dataclass named ``Params``.
    """

    Params = None
    # Whether the controller should call `admit`.
    gates_admission = False
    # Whether `admit` also runs while nothing decodes. It may then choose the
    # order and count, but at least one request is always let through.
    gates_idle = False
    # Clock used when the config leaves clock=auto; "" picks wall if gating.
    clock = ""

    def __init__(self, params=None):
        self.p = params

    def select(self, ctx: Context, tracks: List[Track]) -> Iterable[Track]:
        """Return the tracks to pause until the next decision."""
        return ()

    def admit(
        self, ctx: Context, waiting: List[Track], tracks: List[Track]
    ) -> Optional[List[Track]]:
        """Return the waiting tracks that may prefill now, in order, or None
        for the stock order. Called on each prefill opportunity while
        something decodes. A track with `pausable` False is admitted anyway."""
        return None

    def demoted(self, track: Track) -> bool:
        """Whether `track` is a low-priority decoder that yields its place."""
        return track.low

    def on_arrive(self, ctx: Context, track: Track) -> None:
        """A request entered the queue. Only for gating policies. `uncached`
        is not known until the first `admit`."""

    def on_prefill(self, ctx: Context, done: PrefillPass) -> None:
        """A prefill pass finished. Measured under clock=exact only."""

    def on_start(self, ctx: Context, track: Track) -> None:
        pass

    def on_drop(self, ctx: Context, track: Track) -> None:
        """A request seen by `on_arrive` left without starting: aborted before
        decoding (`gen` 0) or finished with its first token (`gen` 1)."""

    def on_finish(self, ctx: Context, track: Track) -> None:
        pass

    def summary(self) -> str:
        return ""


@dataclasses.dataclass
class CapParams:
    cap: int = 8  # active decoders to aim for
    budget: float = 0.08  # share of requests that may ever be marked low
    prior: float = 20.0  # requests credited to the budget up front
    min_tokens: int = 1000  # generated tokens before a request may be marked
    order: str = "gen"  # which low requests resume first: gen (fewest), fifo, lifo
    max_pause: float = 120.0  # total paused seconds per request; 0 = unbounded
    max_stretch: float = 0.0  # cap paused time at this multiple of active time
    trickle: int = 0  # run every low request on one decision in `trickle`
    max_low: int = 0  # most low requests alive at once; 0 = unbounded


class CapPolicy(Policy):
    """Soft cap on active decoders. The excess is absorbed by a budgeted,
    sticky set of requests chosen by tokens generated so far."""

    Params = CapParams

    def __init__(self, params: CapParams):
        super().__init__(params)
        if params.cap < 1:
            raise ValueError("decode pause cap must be >= 1")
        if not 0.0 <= params.budget <= 1.0:
            raise ValueError("decode pause budget must be in [0, 1]")
        if params.order not in ("gen", "fifo", "lifo"):
            raise ValueError(f"unknown decode pause order {params.order!r}")
        self._decisions = 0

    def _spent(self, ctx: Context, t: Track) -> bool:
        p = self.p
        if p.max_pause > 0 and t.paused_s >= p.max_pause:
            return True
        if p.max_stretch > 0:
            active = t.elapsed(ctx.now) - t.paused_s
            return t.paused_s > p.max_stretch * max(active, 0.5)
        return False

    def _resume_key(self, t: Track):
        if self.p.order == "fifo":
            return (t.seq,)
        if self.p.order == "lifo":
            return (-t.seq,)
        return (t.gen, t.seq)

    def select(self, ctx: Context, tracks: List[Track]) -> Iterable[Track]:
        p = self.p
        self._decisions += 1
        excess = len(tracks) - p.cap
        if excess <= 0:
            return ()
        if p.trickle > 0 and self._decisions % p.trickle == 0:
            return ()
        low = [t for t in tracks if t.low]
        alive_low = len(low)
        pool = [t for t in low if t.pausable and not self._spent(ctx, t)]
        if len(pool) < excess:
            limit = p.budget * (ctx.seen + p.prior)
            fresh = sorted(
                (
                    t
                    for t in tracks
                    if not t.low and t.pausable and t.gen >= p.min_tokens
                ),
                key=lambda t: (-t.gen, t.seq),
            )
            for t in fresh:
                if len(pool) >= excess or ctx.num_low + 1 > limit:
                    break
                if p.max_low and alive_low >= p.max_low:
                    break
                t.low = True
                ctx.num_low += 1
                alive_low += 1
                pool.append(t)
        pool.sort(key=self._resume_key)
        return pool[max(len(pool) - excess, 0) :]


@dataclasses.dataclass
class RotateParams:
    keep: int = 1  # requests kept active
    hold: int = 4  # decisions before the active window moves
    min_tokens: int = 1


class RotatePolicy(Policy):
    """Smoke-test policy: rotate which requests are active."""

    Params = RotateParams

    def __init__(self, params: RotateParams):
        super().__init__(params)
        if params.keep < 1 or params.hold < 1:
            raise ValueError("rotate keep and hold must be >= 1")
        self._decisions = 0

    def select(self, ctx: Context, tracks: List[Track]) -> Iterable[Track]:
        self._decisions += 1
        n = len(tracks)
        if n <= self.p.keep:
            return ()
        order = sorted(tracks, key=lambda t: t.seq)
        start = (self._decisions // self.p.hold) % n
        active = {order[(start + i) % n].seq for i in range(self.p.keep)}
        return [t for t in order if t.seq not in active and t.gen >= self.p.min_tokens]


@dataclasses.dataclass
class DualParams:
    cap: int = 8  # soft cap on active decoders
    itl: float = 0.0  # ITL target in ms; needed by acct=all
    ttft: float = 0.0  # TTFT target in s; 0 disables admission holding
    ib: float = 0.07  # share of requests that may miss the ITL target
    tb: float = 0.05  # share of requests that may miss the TTFT target
    prior: float = 50.0  # requests credited to both budgets up front
    credit: float = 0.0  # floor on the credited request count
    acct: str = "own"  # own: count chosen victims; all: count every miss
    tacct: str = ""  # accounting for the TTFT budget; empty follows acct
    maxpause: float = 120.0  # total paused seconds before a victim is released
    softduty: float = 0.0  # past maxpause, run the victim this share of decisions
    hardpause: float = 0.0  # release bound when softduty is set
    relcount: bool = True  # released victims count toward the cap
    mingen: int = 200  # generated tokens before a request may be demoted
    sel: str = "gen"  # victim choice: gen (most generated), new, rand
    wctx: float = 0.0  # exponent on context length in the victim score
    loworder: str = "gen"  # victims resume in order: gen, fifo, ctx, age, sticky
    fill: int = 0  # resume victims up to this many active; 0 = cap
    maxlive: int = 0  # most demoted requests alive at once; 0 = unbounded
    over: int = 0  # demote only when more than cap+over are protected
    hold: bool = False  # hold newcomers until their TTFT deadline while at cap
    hmargin: float = 0.1  # seconds kept in hand before the TTFT deadline
    ingress: float = 0.03  # seconds a request spent before reaching the queue
    qv: bool = False  # allow queue victims held past the TTFT deadline
    maxwait: float = 30.0  # longest queue wait for a queue victim
    prefer: str = "bal"  # q, d or bal: which budget absorbs an excess newcomer
    nat: bool = False  # newcomers whose prefill alone misses TTFT go first
    qorder: str = "fifo"  # queue victims leave in order: fifo, lifo, spf, ctx
    hcap: int = 0  # admission cap; 0 = cap
    qfill: int = 0  # release queue victims while fewer are active; 0 = hcap
    qmaxisl: int = 0  # queue victims only up to this prompt length; 0 = any
    qminunc: int = 0
    qmaxunc: int = 0  # 0 = any
    dbl: bool = False  # queue victims may also become decode victims


class _DualState:
    __slots__ = ("released", "held", "on")

    def __init__(self):
        self.released = False
        self.held = False
        self.on = True


def _dstate(t: Track) -> _DualState:
    s = t.state
    if s is None:
        s = t.state = _DualState()
    return s


def _check_choice(name: str, value: str, choices: Tuple[str, ...]) -> None:
    if value not in choices:
        raise ValueError(
            f"decode pause option {name}={value!r} is not one of {choices}"
        )


class DualPolicy(Policy):
    """Two tail budgets over a soft cap on active decoders.

    Decode victims are demoted stickily and run only in spare slots. With a
    TTFT target, newcomers wait for a free slot until their deadline and may
    then be held longer as queue victims.
    """

    Params = DualParams

    def __init__(self, params: DualParams):
        super().__init__(params)
        p = params
        if p.cap < 1:
            raise ValueError("decode pause cap must be >= 1")
        for name in ("ib", "tb", "softduty"):
            if not 0.0 <= getattr(p, name) <= 1.0:
                raise ValueError(f"decode pause {name} must be in [0, 1]")
        if p.maxpause <= 0 or p.maxwait <= 0:
            raise ValueError("decode pause maxpause and maxwait must be positive")
        if p.softduty > 0 and p.hardpause < p.maxpause:
            raise ValueError("decode pause softduty needs hardpause >= maxpause")
        _check_choice("acct", p.acct, ("own", "all"))
        _check_choice("tacct", p.tacct, ("", "own", "all"))
        _check_choice("sel", p.sel, ("gen", "new", "rand"))
        _check_choice("loworder", p.loworder, ("gen", "fifo", "ctx", "age", "sticky"))
        _check_choice("prefer", p.prefer, ("q", "d", "bal"))
        _check_choice("qorder", p.qorder, ("fifo", "lifo", "spf", "ctx"))
        self._tacct = p.tacct or p.acct
        self._itl = p.itl / 1000.0
        if p.acct == "all" and self._itl <= 0 and p.ib > 0:
            raise ValueError("decode pause acct=all needs an itl target")
        self.gates_admission = p.ttft > 0 and (p.hold or p.qv)
        self._exact = False
        self._tick = 0
        self._imiss = 0
        self._tmiss = 0
        self._held = 0

    def _allowed(self, ctx: Context, share: float) -> float:
        return share * max(ctx.seen + self.p.prior, self.p.credit)

    def _iused(self, ctx: Context, tracks: List[Track]) -> int:
        if self.p.acct == "own":
            return ctx.num_low
        return self._imiss + sum(1 for t in tracks if t.low)

    def _tused(self, waiting: List[Track]) -> int:
        if self._tacct == "own":
            return self._held
        return self._tmiss + sum(1 for t in waiting if _dstate(t).held)

    def demoted(self, track: Track) -> bool:
        return track.low and not _dstate(track).released

    def _ingress(self, t: Track) -> float:
        # With a measured arrival the ingress time is already counted.
        return 0.0 if self._exact else self.p.ingress

    def on_start(self, ctx: Context, track: Track) -> None:
        p = self.p
        self._exact = ctx.exact
        if p.ttft > 0:
            late = track.started - track.arrived + self._ingress(track) > p.ttft
            if late or _dstate(track).held:
                self._tmiss += 1

    def on_finish(self, ctx: Context, track: Track) -> None:
        if track.gen > 1 and self._itl > 0 and track.itl(track.ended) > self._itl:
            self._imiss += 1

    def summary(self) -> str:
        return f"imiss={self._imiss} tmiss={self._tmiss}"

    def _vscore(self, t: Track) -> float:
        p = self.p
        if p.sel == "gen":
            v = float(t.gen)
        elif p.sel == "new":
            v = 1e6 / (t.gen + 1)
        else:
            v = float(1 + (t.seq * 2654435761) % 997)
        if p.wctx:
            v *= (max(t.prompt_len, 20000) / 150000.0) ** p.wctx
        return v

    def _low_key(self, t: Track):
        o = self.p.loworder
        if o == "fifo":
            return (t.seq,)
        if o == "ctx":
            return (-t.prompt_len, t.seq)
        if o == "age":
            return (-t.paused_s, t.seq)
        if o == "sticky":
            return (not _dstate(t).on, t.gen, t.seq)
        return (t.gen, t.seq)

    def select(self, ctx: Context, tracks: List[Track]) -> Iterable[Track]:
        p = self.p
        self._tick += 1
        hi, lo, extra = [], [], []
        for t in tracks:
            s = _dstate(t)
            if t.low and not s.released:
                if not t.pausable and t.paused_s > 0:
                    s.released = True
                elif t.paused_s >= p.maxpause:
                    if not p.softduty or t.paused_s >= p.hardpause:
                        s.released = True
                    elif ((self._tick + t.seq) * 0.618) % 1 < p.softduty:
                        extra.append(t)
                        continue
            if t.low and s.released and not p.relcount:
                extra.append(t)
                continue
            (lo if t.low and not s.released else hi).append(t)

        need = len(hi) - p.cap
        if need > p.over:
            allowed = self._allowed(ctx, p.ib)
            used = self._iused(ctx, tracks)
            if used + 1 <= allowed:
                fresh = sorted(
                    (
                        t
                        for t in hi
                        if not t.low
                        and t.pausable
                        and t.gen >= p.mingen
                        and (p.dbl or not _dstate(t).held)
                    ),
                    key=lambda t: (-self._vscore(t), t.seq),
                )
                for t in fresh[:need]:
                    if used + 1 > allowed or (p.maxlive and len(lo) >= p.maxlive):
                        break
                    t.low = True
                    ctx.num_low += 1
                    used += 1
                    lo.append(t)
                hi = [t for t in hi if not t.low or _dstate(t).released]

        for t in hi:
            _dstate(t).on = True
        for t in extra:
            _dstate(t).on = True
        k = max(0, (p.fill or p.cap) - len(hi))
        if not hi and not extra:
            k = max(k, 1)
        if k >= len(lo):
            for t in lo:
                _dstate(t).on = True
            return ()
        lo.sort(key=self._low_key)
        for i, t in enumerate(lo):
            _dstate(t).on = i < k
        return lo[k:]

    def admit(
        self, ctx: Context, waiting: List[Track], tracks: List[Track]
    ) -> Optional[List[Track]]:
        p = self.p
        self._exact = ctx.exact
        now = ctx.now
        cap = p.hcap or p.cap
        nact = ctx.prefilling + sum(
            1 for t in tracks if not t.low or _dstate(t).released
        )
        tallowed = self._allowed(ctx, p.tb)
        iallowed = self._allowed(ctx, p.ib)
        tu = self._tused(waiting)
        iu = None
        out, held = [], []
        for t in waiting:
            s = _dstate(t)
            if not t.pausable:
                out.append(t)
                nact += 1
                continue
            if s.held:
                held.append(t)
                continue
            if nact < cap:
                out.append(t)
                nact += 1
                continue
            est = self._ingress(t) + ctx.cost.prefill(
                t.uncached, t.prompt_len - t.uncached
            )
            budget = p.qv and tu + 1 <= tallowed
            take = budget and p.nat and est > p.ttft
            if not take:
                if p.hold and now < t.arrived + p.ttft - est - p.hmargin:
                    continue
                if (
                    budget
                    and (not p.qmaxisl or t.prompt_len <= p.qmaxisl)
                    and t.uncached >= p.qminunc
                    and (not p.qmaxunc or t.uncached <= p.qmaxunc)
                ):
                    if iu is None:
                        iu = self._iused(ctx, tracks)
                    if p.ib <= 0 or iu + 1 > iallowed or p.prefer == "q":
                        take = True
                    elif p.prefer == "bal":
                        take = tu / tallowed <= iu / iallowed
            if take:
                s.held = True
                self._held += 1
                ctx.num_held += 1
                tu += 1
                held.append(t)
            else:
                out.append(t)
                nact += 1
        if held:
            if p.qorder == "spf":
                held.sort(key=lambda t: (t.uncached, t.seq))
            elif p.qorder == "ctx":
                held.sort(key=lambda t: (-t.prompt_len, t.seq))
            elif p.qorder == "lifo":
                held.reverse()
            lim = p.qfill or cap
            for t in held:
                if nact < lim or now - t.arrived >= p.maxwait:
                    out.append(t)
                    nact += 1
        return out


POLICIES: Dict[str, type] = {
    "cap": CapPolicy,
    "dual": DualPolicy,
    "rotate": RotatePolicy,
}


def _load_extension(module: str):
    if __package__:
        return importlib.import_module(f"{__package__}.decode_pause_ext.{module}")
    # Loaded standalone, as in a simulator: read the sibling directory.
    path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "decode_pause_ext", f"{module}.py"
    )
    if not os.path.isfile(path):
        raise ValueError(f"unknown decode pause policy {module!r}")
    name = f"decode_pause_ext_{module}"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_policy(name: str, options: Dict[str, str]) -> Policy:
    """A built-in name, or ``module`` / ``module:Class`` under
    sglang.srt.managers.schedule_policies.decode_pause_ext."""
    cls = POLICIES.get(name)
    if cls is None:
        module, _, attr = name.partition(":")
        if not module.isidentifier() or (attr and not attr.isidentifier()):
            raise ValueError(f"unknown decode pause policy {name!r}")
        cls = getattr(_load_extension(module), attr or "POLICY")
    params = build_params(cls.Params, options) if cls.Params is not None else None
    return cls(params)


@dataclasses.dataclass
class ControllerParams:
    policy: str = "cap"
    period: int = 8  # decode steps between decisions
    on_change: bool = True  # also decide when membership changes
    # model: cost table only. wall: rank 0's clock corrects the model.
    # exact: rank 0's clock plus each request's measured timestamps.
    # auto: the policy's choice, else wall if it gates admission, else model.
    clock: str = "auto"
    hard_pause: float = 600.0  # safety bound on total paused seconds per request
    hard_wait: float = 300.0  # safety bound on seconds the gate holds a request
    step_ms: str = ""  # cost table, e.g. 1:7.5/8:15/32:25.6
    step_scale: float = 1.0
    prefill_ms: float = 25.0
    prefill_us: float = 19.0
    attn_ns: float = 0.0  # prefill cost per (new token x context token)
    tps: float = 4.0  # tokens per decode step assumed by the cost model
    sync_every: int = 4  # decode steps between clock broadcasts
    log_every: int = 2000  # decode steps between summary lines; 0 = never
    interval_active: bool = False  # prefill interval min-bs counts active only
    own_interval: bool = False  # the gate replaces --prefill-decode-interval


# Ceilings on the safety bounds, whatever the config says.
MAX_HARD_PAUSE = 600.0
MAX_HARD_WAIT = 300.0


class DecodePauseController:
    """Tracks requests and turns policy choices into a safe active set."""

    def __init__(
        self,
        params: ControllerParams,
        policy: Policy,
        *,
        max_running: int = 0,
        wall_clock: Optional[Callable[[], float]] = None,
    ):
        if params.period < 1:
            raise ValueError("decode pause period must be >= 1")
        if params.clock not in ("auto", "model", "wall", "exact"):
            raise ValueError(f"unknown decode pause clock {params.clock!r}")
        if params.clock in ("wall", "exact") and wall_clock is None:
            raise ValueError(f"decode pause clock={params.clock} needs a shared clock")
        if not 0 < params.hard_pause <= MAX_HARD_PAUSE:
            raise ValueError(
                f"decode pause hard_pause must be in (0, {MAX_HARD_PAUSE}]"
            )
        if not 0 < params.hard_wait <= MAX_HARD_WAIT:
            raise ValueError(f"decode pause hard_wait must be in (0, {MAX_HARD_WAIT}]")
        if params.own_interval and not policy.gates_admission:
            raise ValueError("decode pause own_interval needs a gating policy")
        # Deadlines need real time; decode-only policies do well on the model.
        clock = params.clock
        if clock == "auto":
            clock = policy.clock or ("wall" if policy.gates_admission else "model")
            if clock not in ("model", "wall", "exact"):
                raise ValueError(f"unknown decode pause clock {clock!r}")
            if wall_clock is None:
                clock = "model"
        table = CostModel.parse_table(params.step_ms) if params.step_ms else None
        cost = CostModel(
            table or DEFAULT_STEP_MS,
            params.step_scale,
            params.prefill_ms,
            params.prefill_us,
            params.tps,
            params.attn_ns,
        )
        self.params = params
        self.policy = policy
        self.clock = clock
        self.exact = clock == "exact"
        self.ctx = Context(cost=cost, max_running=max_running, exact=self.exact)
        self._nap = None
        self._wall = None if clock == "model" else wall_clock
        self._wall_last = 0.0
        self._debt = 0.0  # model time charged since the last wall reading
        self._synced_step = -1
        self._tick = 0
        self._synced_tick = -1
        self._busy_until = 0.0
        self._seq = 0
        self._since = params.period
        self._members: Tuple[int, ...] = ()
        self._paused: List[Track] = []
        self.num_paused_steps = 0
        self.num_decisions = 0
        self.num_ever_paused = 0
        self.max_paused_s = 0.0
        self.total_paused_s = 0.0
        self.num_gate_holds = 0  # prefill opportunities the gate held something
        self.max_wait_s = 0.0
        self._ingress_s = 0.0

    @classmethod
    def from_config(cls, text: str, **kwargs) -> "DecodePauseController":
        options = parse_config(text)
        params = build_params(ControllerParams, options)
        policy = load_policy(params.policy, options)
        if options:
            raise ValueError(f"unknown decode pause options {sorted(options)}")
        return cls(params, policy, **kwargs)

    # -- clock -------------------------------------------------------------

    def _advance(self, dt: float) -> None:
        self.ctx.now += dt
        self._hold(dt)

    def _hold(self, dt: float) -> None:
        for t in self._paused:
            t.paused_s += dt
            t.pause_run_s += dt
        self.total_paused_s += dt * len(self._paused)

    def tick(self) -> None:
        """Mark a new scheduling iteration."""
        self._tick += 1

    def sync_due(self) -> bool:
        """Whether a non-forced `sync_clock` would read the clock now."""
        if self._wall is None:
            return False
        if self._synced_step < 0:
            return True
        if self._tick and self._synced_tick == self._tick:
            return False
        return self.ctx.step - self._synced_step >= self.params.sync_every

    def sync_clock(self, force: bool = False, wall: Optional[float] = None) -> None:
        """Pull the shared wall clock, at most once per tick. Collective under
        clock=wall or exact, so call it only at points every rank reaches
        together. `wall` passes a reading the caller already shared."""
        if self._wall is None:
            return
        if wall is None:
            if self._synced_step >= 0:
                if self._tick and self._synced_tick == self._tick:
                    return
                if not force and not self.sync_due():
                    return
            wall = self._wall()
        first = self._synced_step < 0
        self._synced_step = self.ctx.step
        self._synced_tick = self._tick
        if self.exact:
            dt = 0.0 if first else max(wall - self._wall_last, 0.0)
            self._wall_last = wall
            self.ctx.now = wall
            self._hold(dt)
            self.ctx.ready_at = max(wall, self._busy_until)
            return
        # Settle the difference between real and modeled time since the last
        # reading; the clock never runs backward.
        owed = (wall - self._wall_last) - self._debt
        self._wall_last = wall
        if owed >= 0:
            self._debt = 0.0
            self._advance(owed)
        else:
            self._debt = -owed

    def _charge(self, dt: float) -> None:
        if self.exact:
            # Between readings, run on the model; the next reading corrects it.
            self.ctx.now += dt
            self.ctx.ready_at = max(self.ctx.now, self._busy_until)
            return
        if self._wall is not None:
            self._debt += dt
        self._advance(dt)
        self.ctx.ready_at = self.ctx.now

    # -- lifecycle ---------------------------------------------------------

    def track(
        self, prompt_len: int, req=None, arrived: Optional[float] = None
    ) -> Track:
        self._seq += 1
        t = Track(self._seq, prompt_len, self.ctx.now, req)
        if arrived is not None:
            t.arrived = min(arrived, t.queued)
        return t

    def arrive(self, t: Track) -> None:
        if not t.internal:
            self.policy.on_arrive(self.ctx, t)

    def drop(self, t: Track) -> None:
        if t.started is None and not t.internal:
            self.policy.on_drop(self.ctx, t)

    def start(
        self,
        t: Track,
        at: Optional[float] = None,
        launched: Optional[float] = None,
    ) -> None:
        if t.started is None:
            if self._busy_until:
                self.prefill_done()
            if launched is not None:
                t.launched = launched
            if at is not None:
                t.admitted = at
            t.started = self.ctx.now if t.admitted is None else t.admitted
            if t.internal:
                return
            self.ctx.seen += 1
            self._ingress_s += t.queued - t.arrived
            self.policy.on_start(self.ctx, t)

    def finish(self, t: Track, at: Optional[float] = None) -> None:
        if t.started is None or t.internal:
            return
        self.ctx.finished += 1
        t.ended = self.ctx.now if at is None else max(at, t.started)
        self.max_paused_s = max(self.max_paused_s, t.paused_s)
        self.policy.on_finish(self.ctx, t)

    def on_prefill(
        self,
        tokens: int,
        completed: Iterable[Track] = (),
        context: int = 0,
        partial: Iterable[Track] = (),
    ) -> None:
        """A prefill pass of `tokens` launches; `completed` get their first
        token from it and `partial` have more chunks to go."""
        completed = list(completed)
        partial = list(partial)
        ctx = self.ctx
        ctx.prefill_step = ctx.step
        ctx.prefill_passes += 1
        ctx.chunking = partial[0] if partial else None
        self._nap = None
        begin = max(ctx.now, self._busy_until) if self.exact else ctx.now
        for t in completed + partial:
            if t.launched is None:
                t.launched = begin
                if self.policy.gates_admission and not t.internal:
                    self.max_wait_s = max(self.max_wait_s, begin - t.arrived)
        cost = ctx.cost.prefill(tokens, context)
        if self.exact:
            self._busy_until = end = ctx.ready_at = begin + cost
        else:
            self._charge(cost)
            end = ctx.now
        for t in completed:
            if t.admitted is None:
                t.admitted = end
                t.prefill_batch = len(completed) + len(partial)
                t.prefill_tokens = tokens

    def prefill_done(self, done: Optional[PrefillPass] = None) -> None:
        """clock=exact: the pass in flight has finished."""
        self._busy_until = 0.0
        self.ctx.ready_at = self.ctx.now
        if done is not None:
            self.policy.on_prefill(self.ctx, done)

    # -- decisions ---------------------------------------------------------

    def napping(self, key) -> bool:
        """Whether `admit` asked to be left alone and `key`, a fingerprint of
        the queue and batch, is unchanged."""
        if self._nap is None or self._nap != key:
            return False
        ctx = self.ctx
        if ctx.wake_step and ctx.step >= ctx.wake_step:
            return False
        return not (ctx.wake_at and ctx.now >= ctx.wake_at)

    def nap(self, key) -> None:
        ctx = self.ctx
        self._nap = key if (ctx.wake_at or ctx.wake_step) else None

    def admit(
        self, waiting: List[Track], tracks: List[Track], prefilling: int = 0
    ) -> Optional[List[Track]]:
        if not self.policy.gates_admission or not waiting:
            return None
        if not tracks and not self.policy.gates_idle:
            return None
        self.sync_clock()
        ctx = self.ctx
        ctx.waiting = len(waiting)
        ctx.prefilling = prefilling
        hard = self.params.hard_wait
        for t in waiting:
            if ctx.now - t.queued >= hard:
                t.pausable = False
        ctx.wake_at = 0.0
        ctx.wake_step = 0
        self._nap = None
        shown, live = waiting, tracks
        if any(t.internal for t in waiting) or any(t.internal for t in tracks):
            shown = [t for t in waiting if not t.internal]
            live = [t for t in tracks if not t.internal]
            for t in waiting:
                if t.internal:
                    t.pausable = False
            if not shown or (not live and not self.policy.gates_idle):
                return None
        chosen = self.policy.admit(ctx, shown, live)
        if chosen is None:
            ctx.wake_at = 0.0
            ctx.wake_step = 0
            return None
        # Requests the gate may not hold go first, in stock order. Then the
        # policy's picks, each once and only if it is really waiting.
        out = [t for t in waiting if not t.pausable]
        allowed = {t.seq for t in waiting if t.pausable}
        for t in chosen:
            if t.seq in allowed:
                allowed.discard(t.seq)
                out.append(t)
        if out or not tracks:
            ctx.wake_at = 0.0
            ctx.wake_step = 0
        if not out and not tracks and not prefilling:
            return [waiting[0]]
        if allowed:
            self.num_gate_holds += 1
        return out

    def decide(self, tracks: List[Track]) -> List[Track]:
        """Choose this decode step's active tracks, in the given order."""
        ctx, p = self.ctx, self.params
        members = tuple(t.seq for t in tracks)
        due = self._since >= p.period or (p.on_change and members != self._members)
        if due:
            self.sync_clock()
            self._since = 0
            self._members = members
            self.num_decisions += 1
            hard = p.hard_pause
            for t in tracks:
                if t.paused_s >= hard:
                    t.pausable = False
            shown = tracks
            if any(t.internal for t in tracks):
                shown = [t for t in tracks if not t.internal]
                for t in tracks:
                    if t.internal:
                        t.pausable = False
            chosen = {t.seq for t in self.policy.select(ctx, shown)} if shown else ()
            for t in tracks:
                self._set_paused(t, t.seq in chosen and t.pausable)
        else:
            for t in tracks:
                if t.paused and not t.pausable:
                    self._set_paused(t, False)
        active = [t for t in tracks if not t.paused]
        if not active and tracks:
            # Never idle while work exists: run the longest-waiting request.
            first = min(tracks, key=lambda t: t.seq)
            self._set_paused(first, False)
            active = [first]
        self._paused = [t for t in tracks if t.paused]
        self._since += 1
        ctx.step += 1
        if self._paused:
            self.num_paused_steps += 1
        for t in active:
            t.steps += 1
        self._charge(ctx.cost.step(len(active)))
        return active

    @property
    def num_paused(self) -> int:
        return len(self._paused)

    def _set_paused(self, t: Track, paused: bool) -> None:
        if paused == t.paused:
            return
        if paused and t.paused_s == 0.0:
            self.num_ever_paused += 1
            t.paused_s = 1e-9
        t.paused = paused
        t.pause_run_s = 0.0

    def release_all(self, tracks: Iterable[Track]) -> None:
        for t in tracks:
            self._set_paused(t, False)
        self._paused = []
        self._since = self.params.period

    def summary(self) -> str:
        c = self.ctx
        worst = max([self.max_paused_s] + [t.paused_s for t in self._paused])
        extra = self.policy.summary()
        if self.exact and c.seen:
            extra = f"ingress_ms={1e3 * self._ingress_s / c.seen:.1f} {extra}".strip()
        return (
            f"steps={c.step} paused_steps={self.num_paused_steps} "
            f"seen={c.seen} finished={c.finished} low={c.num_low} "
            f"ever_paused={self.num_ever_paused} paused_now={len(self._paused)} "
            f"paused_s={self.total_paused_s:.1f} max_paused_s={worst:.1f} "
            f"held={c.num_held} gate_holds={self.num_gate_holds} "
            f"max_wait_s={self.max_wait_s:.1f} clock_s={c.now:.1f}"
            + (f" {extra}" if extra else "")
        )
