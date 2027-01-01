"""Time-budgeted prefill chunking.

With a fixed token budget, a pass over a long cached prefix takes several
times longer than the same pass over a short one, and every short request
that shares or waits behind that pass pays for it. This module estimates how
long a prefill pass takes from its (extend, prefix) layout and picks the
longest chunk that keeps the pass inside a time budget.

Cuts sit on full attention waves. The context kernel runs one CTA per 256
query rows and head, so 8 heads per rank on 152 SMs fill a wave with
19 * 256 = 4864 query tokens.

While a chunked request is active, a waiting request too long to join its
pass is stepped over, so shorter requests ranked behind it still run.

Decisions depend only on token counts, so every TP rank makes the same one.
Standard library only.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

Layout = Sequence[Tuple[int, int]]  # (extend tokens, prefix tokens)

DEFAULTS = dict(
    ms=180.0,  # time budget of one pass
    fixed=15.0,  # fixed ms per pass
    us=11.4,  # us per extend token
    ps=36.3,  # ps per (query, key) pair with full waves
    wave=4864,  # query tokens per attention wave; 0 disables quantization
    tile=256,  # query rows per attention tile
    group=262144,  # cached tokens per attention launch; 0 = unlimited
    gen=2304,  # passes up to this size over a long prefix split KV
    genps=55.0,  # ps per pair on that path
    mink=2048,  # shortest cut beside other work
    start=0.0,  # ms a non-empty pass needs left to open a chunk; 0 = never
    bypass=1,  # 1: let short requests pass ones that cannot join a chunked pass
    heads=8,  # query heads per rank
    sms=152,  # SMs per GPU; 0 disables the kernel guard
    log=500,  # report every `log` cuts
)

# Measured on GB300 TP8 with the V3 prefill stack and its variants.
PRESETS = {
    "v3": {},
    "peer": dict(fixed=18.0, us=9.0, genps=57.0),
    "fa4": dict(fixed=19.0, us=11.4, ps=33.3, wave=0, genps=47.0),
    "peerfa4": dict(fixed=20.0, us=9.1, ps=33.2, wave=0, genps=52.0),
}


class TimeBudget:
    def __init__(self, **kw):
        unknown = set(kw) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown prefill time budget keys: {sorted(unknown)}")
        cfg = dict(DEFAULTS)
        for k, v in kw.items():
            v = float(v)
            if not math.isfinite(v) or v < 0:
                raise ValueError(f"prefill time budget {k}={v} is invalid")
            cfg[k] = type(DEFAULTS[k])(v)
        if (
            (cfg["ms"] and cfg["ms"] <= cfg["fixed"])
            or cfg["us"] <= 0
            or cfg["tile"] <= 0
            or cfg["mink"] <= 0
            or 0 < cfg["wave"] < cfg["tile"]
        ):
            raise ValueError(f"invalid prefill time budget {cfg}")
        for k, v in cfg.items():
            setattr(self, k, v)
        self.lanes = max(1, self.wave // self.tile)
        self.cfg = cfg
        self.cuts = 0
        self.cut_tokens = 0
        self.deferred = 0
        self.bypassed = 0

    @classmethod
    def parse(cls, spec: str) -> Optional["TimeBudget"]:
        """Parse ``"250"`` or ``"250,peer,mink=4096"``. Empty or 0 disables;
        ``"ms=0"`` keeps fixed-size chunks and only the bypass."""
        spec = (spec or "").strip()
        if not spec or spec == "0":
            return None
        kw = {}
        for i, part in enumerate(p.strip() for p in spec.split(",")):
            if not part:
                continue
            if "=" in part:
                k, v = part.split("=", 1)
                kw[k.strip()] = float(v)
            elif part in PRESETS:
                kw.update(PRESETS[part])
            elif i == 0:
                kw["ms"] = float(part)
            else:
                raise ValueError(f"bad prefill time budget item {part!r}")
        return cls(**kw)

    def _attn(self, lay: Layout, n: int) -> float:
        if n <= self.gen and max(p for _, p in lay) >= 16384:
            return self.genps * 1e-9 * sum(q * (p + q / 2) for q, p in lay)
        if not self.wave:
            return self.ps * 1e-9 * sum(q * (p + q / 2) for q, p in lay)
        per_wave = self.ps * 1e-9 * self.wave
        total = work = 0.0
        tiles = tok = 0
        for q, p in lay:
            if q <= 0:
                continue
            if self.group and tiles and tok + q + p > self.group:
                total += per_wave * -(-tiles // self.lanes) * work / tiles
                tiles, work, tok = 0, 0.0, 0
            t = -(-q // self.tile)
            tiles += t
            work += t * (p + q / 2)
            tok += q + p
        if tiles:
            total += per_wave * -(-tiles // self.lanes) * work / tiles
        return total

    def cost(self, lay: Layout) -> float:
        """Estimated duration of one pass in ms."""
        n = sum(q for q, _ in lay)
        if n <= 0:
            return self.fixed
        return self.fixed + self.us * 1e-3 * n + self._attn(lay, n)

    def candidates(self, lay: Layout, cap: int) -> List[int]:
        """Ascending cut lengths up to ``cap``."""
        if not self.wave:
            return list(range(self.mink, cap, 512)) + [cap]
        used = sum(-(-q // self.tile) for q, _ in lay)
        floor = min(self.mink, self.wave // 2)
        out = []
        w = 1
        while True:
            k = (w * self.lanes - used) * self.tile
            if k >= cap:
                break
            if k >= floor:
                out.append(k)
            w += 1
        out.append(cap)
        return out

    def few_tiles(self, lay: Layout) -> bool:
        """Whether the backend would run this pass on the generation kernels
        (mirrors trtllm_ctx_kv_split.few_q_tiles)."""
        if not self.sms or not lay:
            return False
        ctas = sum(-(-q // 256) * self.heads for q, _ in lay)
        gen = len(lay) * -(-max(q for q, _ in lay) * self.heads // 128)
        return (
            ctas < 0.5 * self.sms
            and gen <= self.sms
            and max(p for _, p in lay) >= 16384
        )

    def choose(
        self, lay: Layout, left: int, prefix: int, cap: int, first: bool = False
    ) -> int:
        """Tokens to run now for a request with ``left`` tokens to go after
        ``prefix`` cached ones, beside the work in ``lay``. ``first`` puts
        this chunk ahead of ``lay`` in the pass. Returns ``left`` when the
        request finishes in this pass."""

        def shape(k):
            me = (k, prefix)
            return [me, *lay] if first else [*lay, me]

        def cost(k):
            return self.cost(shape(k))

        if left <= cap:
            return left
        if cap <= 0:
            return 0
        # A cut must not move a pass onto the generation kernels, whose
        # arithmetic differs from the context kernel the full chunk uses.
        guard = not self.few_tiles(shape(cap))
        best = None
        for k in self.candidates(lay, cap):
            if guard and k < cap and self.few_tiles(shape(k // 64 * 64)):
                continue
            if best is None or cost(k) <= self.ms:
                best = k
            else:
                break
        return best

    def may_start(self, lay: Layout) -> bool:
        """Whether this pass may open a new chunked request."""
        if not lay:
            return True
        return self.start > 0 and self.ms - self.cost(lay) >= self.start

    def note_cut(self, k: int) -> Optional[str]:
        """Count a cut; returns a status line now and then."""
        self.cuts += 1
        self.cut_tokens += k
        if self.cuts == 1 or (self.log and self.cuts % self.log == 0):
            return (
                f"Prefill time budget: cuts={self.cuts} "
                f"mean_cut={self.cut_tokens / self.cuts:.0f} "
                f"deferred={self.deferred} bypassed={self.bypassed}"
            )
        return None

    def note_bypass(self, n: int) -> Optional[str]:
        first = not self.bypassed
        self.bypassed += n
        if first or (
            not self.ms
            and self.log
            and self.bypassed // self.log != (self.bypassed - n) // self.log
        ):
            return f"Prefill time budget: bypassed={self.bypassed}"
        return None


_shared: dict = {}


def shared(spec: str) -> Optional[TimeBudget]:
    """The process-wide budget for ``spec``, so counters span passes."""
    if not spec:
        return None
    if spec not in _shared:
        _shared[spec] = TimeBudget.parse(spec)
    return _shared[spec]
