# SPDX-License-Identifier: Apache-2.0
"""SGLANG_OPT_ERGO_QKV_LEADER_LOADS: dense_bf16_gemm_warp_splitk_qkv in which only
the warp that runs the head epilogue loads its metadata (cache locations, RoPE
rows, norm weights). The 16 x 8 BF16 sliding-window specialization must
pass a bitwise comparison against the ordinary kernel before selection."""

import functools
import logging

import torch

from sglang.kernels.ops.gemm import dense_bf16_gemm_warp_splitk_qkv as stock

logger = logging.getLogger(__name__)

# Whether eligible calls take this path; a same-boot A/B may switch it.
ACTIVE = True
_READY = set()
_run_leader = functools.partial(stock.run_qkv_norm_rope_kv, leader_loads=True)


def eligible(key) -> bool:
    _, n, k, tactic, nq, nkv, _, rope, _, _, _, _, fp8 = key
    return (
        (n, k, nq, nkv) == (1280, 8192, 8, 1)
        and tactic.output_tile == 16
        and tactic.token_tile == 8
        and rope
        and not fp8
    )


def _bits(t):
    return t.contiguous().view(torch.int16)


def compare(key, weight=None, qw=None, kw=None, table=None, cases=6):
    """[words, differing words] of the leader kernel against the stock one."""

    dev_i, n, k, tactic, nq, nkv, eps, _, wdt, _, _, early, _ = key
    dev = f"cuda:{dev_i}"
    g = torch.Generator(device=dev).manual_seed(17)
    rn = lambda *s: torch.randn(s, device=dev, generator=g)  # noqa: E731
    weight = (rn(n, k) * 0.02).bfloat16() if weight is None else weight
    qw = (1 + 0.1 * rn(128)).to(wdt) if qw is None else qw
    kw = (1 + 0.1 * rn(128)).to(wdt) if kw is None else kw
    table = rn(4096, 128) if table is None else table
    words = bad = 0
    for i in range(cases):
        m = (8, 8, 7, 8, 1, 5)[i % 6]
        x = (rn(m, k) * (1.0, 0.05, 8.0)[i % 3]).bfloat16()
        if i == 3:
            x[:, :1024] = 0.0
        loc = torch.randperm(64, device=dev, generator=g)[:m].contiguous()
        pos = torch.randint(0, table.shape[0], (m,), device=dev, generator=g)
        res = []
        for fn in (stock.run_qkv_norm_rope_kv, _run_leader):
            kc = torch.zeros((64, 128), dtype=torch.bfloat16, device=dev)
            vc = torch.zeros_like(kc)
            qkv = torch.zeros((m, n), dtype=torch.bfloat16, device=dev)
            q = fn(
                x,
                weight.T,
                qkv,
                tactic,
                q_weight=qw,
                k_weight=kw,
                eps=eps,
                num_q_heads=nq,
                num_kv_heads=nkv,
                k_cache=kc,
                v_cache=vc,
                cache_loc=loc,
                k_scale=None,
                v_scale=None,
                positions=pos,
                cos_sin_cache=table,
                early_trigger=early,
            )
            res.append((q, kc, vc))
        for a, b in zip(*res):
            words += a.numel()
            bad += int((_bits(a) != _bits(b)).sum())
    return words, bad


def prepare(key) -> None:
    if not eligible(key):
        return
    try:
        stock.precompile_qkv_epilogue(key, leader_loads=True)
        words, bad = compare(key)
    except Exception:  # noqa: BLE001 - optional kernel
        logger.exception("Ergo QKV leader loads unavailable")
        return
    if not bad:
        _READY.add(key)
    logger.info(
        "Ergo QKV leader loads %s: %d words compared, %d differ",
        "off" if bad else "on",
        words,
        bad,
    )


def runner(key, default):
    return _run_leader if ACTIVE and key in _READY else default
