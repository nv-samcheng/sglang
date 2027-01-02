# SPDX-License-Identifier: Apache-2.0
"""SGLANG_OPT_ERGO_EXACT_WALK: the fused Markov steps of a one-request draft block
(SGLANG_OPT_DSPARK_FUSED_MARKOV_STEP) as one cooperative launch.

The kernel (csrc/speculative/ergo_walk_exact.cuh) keeps the stock step's sum
order, rounding points, noise and selection. At startup its noise is compared
with Triton's and whole blocks with the stock steps; any differing bit turns it
off on every rank. Larger batches keep the stock steps.
"""

import logging
import os

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

logger = logging.getLogger(__name__)

VOCAB, WIDTH, RANK = 262144, 32768, 256
# Whether eligible blocks take this path; a same-boot A/B may switch it between
# graph captures.
ACTIVE = True
_WALK = None


@triton.jit
def _noise_kernel(B, O, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    bits = tl.load(B + i, i < N, 0).to(tl.uint32, bitcast=True)
    uniform = (bits.to(tl.float32) + 0.5) * 2.3283064365386963e-10
    exp_noise = -libdevice.log1p(-uniform)
    tl.store(O + i, tl.log(exp_noise), i < N)


def _agree(group, ok) -> bool:
    flag = torch.tensor([0 if ok else 1], dtype=torch.int64)
    torch.distributed.all_reduce(flag, group=group)
    return int(flag) == 0


def _differ(a, b) -> int:
    t = {2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
    return int((a.contiguous().view(t) != b.contiguous().view(t)).sum())


class ExactWalk:
    def __init__(self, head, gamma, dev, key=0x1234567890AB, stride=7):
        from sglang.kernels.jit.utils import load_jit
        from sglang.srt.distributed.device_communicators.symm_workspace import (
            SymmetricBuffer,
        )
        from sglang.srt.distributed.device_communicators.vocab_gather import (
            NVLinkVocabGather,
        )

        self.head, self.gamma, self.dev, self.ok = head, gamma, dev, False
        # The served key and anchor stride, so that the check runs the served
        # Triton specialization.
        self.key, self.stride = int(key), max(1, int(stride))
        sh = head.vocab_shard
        lease = getattr(sh.gather, "_lease", None)
        if lease is None:  # the same gather class on every rank
            logger.warning("Ergo exact walk off (no NVLink vocab gather)")
            return
        self.pg, self.rank = lease.group, lease.rank
        w1, w2 = head.markov_w1.weight, head.markov_w2.weight
        ok = (
            gamma == 7  # the verified depth
            and isinstance(sh.gather, NVLinkVocabGather)
            and lease.world_size == 8
            and lease.has_multicast
            and sh.width == WIDTH
            and sh.start == self.rank * WIDTH
            and head._w2_rows == slice(sh.start, sh.start + WIDTH)
            and tuple(torch.cuda.get_device_capability()) == (10, 3)
            and not os.environ.get("SGLANG_OPT_ERGO_PD_OVERLAP")
            and all(
                tuple(w.shape) == (VOCAB, RANK)
                and w.dtype == torch.bfloat16
                and w.is_contiguous()
                for w in (w1, w2)
            )
        )
        if ok:
            try:
                self.k = load_jit(
                    "ergo_walk_exact_v2",
                    str(gamma),
                    cuda_files=["speculative/ergo_walk_exact.cuh"],
                    cuda_wrappers=[
                        (n, f"ergo_walk_exact::{n}<{gamma}>") for n in ("run", "fits")
                    ]
                    + [("noise", "ergo_walk_exact::noise")],
                    cuda_arch_policy="specific",
                )
                ok = bool(self.k.fits())
            except Exception:  # noqa: BLE001 - optional kernel
                logger.exception("Ergo exact walk unavailable")
                ok = False
        if not _agree(self.pg, ok):
            logger.warning("Ergo exact walk off (unsupported head or kernel)")
            return
        self.w1, self.w2 = w1.data, w2.data[head._w2_rows]
        with torch.inference_mode(False):
            self.buf = SymmetricBuffer(self.pg, dev, gamma * 256 * 8)
            self.box = self.buf.slabs[self.rank].view(torch.int64).view(gamma, 256)
            self.calls = torch.zeros(1, dtype=torch.int64, device=dev)
        if not _agree(self.pg, bool(self.buf.multicast_ptr)):
            return
        with torch.no_grad():
            words, bad = self.check(18)
        self.ok = _agree(self.pg, bad == 0)
        logger.info(
            "Ergo exact walk %s: %d words per rank compared, %d differ",
            "on" if self.ok else "off",
            words,
            bad,
        )

    def run(self, base, anchor, temps, key, offset, out, tokens, w1=None, w2=None):
        self.k.run(
            anchor.contiguous(),
            self.w1 if w1 is None else w1,
            self.w2 if w2 is None else w2,
            base.contiguous(),
            out,
            temps,
            offset,
            self.calls,
            self.box,
            self.buf.multicast_ptr,
            tokens,
            key,
            self.rank,
        )
        return tokens

    def stock(self, base, anchor, temps, key, offset, out, w1=None, w2=None):
        from sglang.kernels.ops.speculative.dspark.markov_fused_step import (
            fused_markov_finish,
            fused_markov_step,
        )

        sh = self.head.vocab_shard
        tokens = torch.empty((1, self.gamma), dtype=torch.int64, device=self.dev)
        cand = None
        for step in range(self.gamma):
            part = fused_markov_step(
                base_logits=base[:, step],
                w1=self.w1 if w1 is None else w1,
                w2=self.w2 if w2 is None else w2,
                anchor=anchor,
                prev_candidates=cand,
                tokens_out=tokens,
                temperatures=temps,
                key=key,
                offset=offset,
                step=step,
                logits_out=out[:, step],
                vocab_start=sh.start,
            )
            cand = sh.gather.gather_stacked(part)
        fused_markov_finish(candidates=cand, tokens_out=tokens, col=self.gamma - 1)
        offset.add_(1)
        return tokens

    def check_noise(self, n=1 << 20):
        g = torch.Generator(device=self.dev).manual_seed(3 + self.rank)
        bits = torch.randint(-(2**31), 2**31, (n,), device=self.dev, generator=g)
        edge = torch.arange(4096, device=self.dev)
        bits[:4096] = edge
        bits[4096:8192] = 2**32 - 1 - edge
        bits[8192:12288] = (edge * 1048583) % 2**32
        bits = torch.where(bits >= 2**31, bits - 2**32, bits).to(torch.int32)
        ref = torch.empty(n, device=self.dev)
        got = torch.empty(n, device=self.dev)
        _noise_kernel[(n // 1024,)](bits, ref, n, 1024)
        self.k.noise(bits, got)
        return n, _differ(ref, got)

    def cases(self, n, seed=0):
        """(base, anchor, temps, key, offset, w1, w2) probes; identical anchors,
        temperatures and keys on every rank."""
        g = torch.Generator(device=self.dev).manual_seed(100 + seed + self.rank)
        c = torch.Generator(device=self.dev).manual_seed(7 + seed)
        temps = (1.0, 0.0, 0.7, 1.3, 0.2, 2.0)
        syn = None
        for i in range(n):
            kind = i % 6
            base = torch.randn(1, self.gamma, WIDTH, device=self.dev, generator=g) * 3
            w1 = w2 = None
            temp = temps[i % len(temps)]
            if kind == 2:
                base = base * 0.05  # the bias decides
            elif kind == 3:
                base = torch.zeros_like(base)  # ties at temperature 0
                temp = 0.0 if (i // 6) % 2 == 0 else 1.0
                if syn is None:
                    syn = torch.zeros_like(self.w1)
                w1 = syn
            elif kind == 4:
                # Wide dynamic range, so that another sum order shows.
                shape = (WIDTH, RANK)
                scale = torch.randint(-8, 6, shape, device=self.dev, generator=g)
                w2 = torch.randn(shape, device=self.dev, generator=g)
                w2 = (w2 * torch.exp2(scale.float())).bfloat16()
                base = base * 0.01
            elif kind == 5:
                base = base.round()
                base[..., :512] = float("-inf")
                base[..., 512:1024] = -0.0
            if kind == 4 and (i // 6) % 2 == 1:
                # Sums near a BF16 rounding midpoint, where one FP32 ulp shows.
                w1, w2 = self._midpoint(g)
                base = torch.zeros_like(base)
            ids = torch.zeros(1, self.stride, dtype=torch.int64, device=self.dev)
            ids[:, 0] = torch.randint(0, VOCAB, (1,), device=self.dev, generator=c)
            yield (
                base.bfloat16(),
                ids[:, 0],
                torch.full((1,), temp, device=self.dev),
                self.key if i < 12 else 0x1234567890AB + 7919 * i,
                (1 << 33) + 77 * i if i % 4 == 1 else 77 * i,
                w1,
                w2,
            )

    def _midpoint(self, g):
        """w1 of ones and w2 rows of mixed magnitudes whose exact sum lies near a
        BF16 rounding midpoint."""
        w1 = torch.ones_like(self.w1)
        e = torch.randint(-14, 4, (WIDTH, RANK), device=self.dev, generator=g)
        w2 = torch.randn(WIDTH, RANK, device=self.dev, generator=g)
        w2 = (w2 * torch.exp2(e.float())).bfloat16().float()
        # Two free columns per row, in random places, carry the correction.
        cols = torch.rand(WIDTH, RANK, device=self.dev, generator=g).argsort(1)[:, :2]
        w2.scatter_(1, cols, 0.0)
        total = w2.double().sum(1)
        mag = torch.exp2(torch.floor(torch.log2(total.abs().clamp_min(1.0))))
        ulp = mag / 128
        target = (torch.floor(total / ulp) + 0.5) * ulp
        d = target - total
        hi = d.float().bfloat16().float()
        lo = (d - hi.double()).float().bfloat16().float()
        w2.scatter_(1, cols, torch.stack([hi, lo], 1))
        return w1, w2.bfloat16()

    def check(self, n, seed=0):
        words, bad = self.check_noise()
        for base, anchor, temps, key, off0, w1, w2 in self.cases(n, seed):
            res = []
            for mine in (False, True):
                off = torch.full((1,), off0, dtype=torch.int64, device=self.dev)
                out = torch.full_like(base, float("nan"))
                if mine:
                    tok = torch.full(
                        (1, self.gamma), -1, dtype=torch.int64, device=self.dev
                    )
                    self.run(base, anchor, temps, key, off, out, tok, w1, w2)
                else:
                    tok = self.stock(base, anchor, temps, key, off, out, w1, w2)
                res.append((tok, out, off))
            for a, b in zip(*res):
                words += a.numel()
                bad += _differ(a, b)
        return words, bad


def try_walk(head, base, anchor, temps, noise, shard_logits):
    """The [1, gamma] tokens, with this rank's step logits in `shard_logits` and
    the noise counter advanced; None when the stock steps must run."""
    global _WALK
    if _WALK is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        _WALK = ExactWalk(head, base.shape[1], base.device, noise.key, anchor.stride(0))
    w = _WALK
    if not (
        ACTIVE
        and w.ok
        and w.head is head
        and base.shape[0] == 1
        and base.shape[1] == w.gamma
        and base.dtype == shard_logits.dtype == torch.bfloat16
        and shard_logits.is_contiguous()
        and anchor.dtype == torch.int64
        and temps.dtype == torch.float32
        and temps.shape == (1,)
        and temps.is_contiguous()
    ):
        return None
    tokens = torch.empty((1, w.gamma), dtype=torch.int64, device=base.device)
    return w.run(base, anchor, temps, noise.key, noise.offset, shard_logits, tokens)
