# SPDX-License-Identifier: Apache-2.0
"""Attention-DP adapter for the row-sharded Ergo verify (ergo_sp_verify.py).

Under SGLANG_OPT_ERGO_MEGA_MOE_DP each attention-TP group of eight ranks shards
its own rows, and MegaMoE spans every group. The row-sharded path launches
MegaMoE with rank-local output and T / 8 rows, while the replicated path may
broadcast and launches the widest group's rows. Every EP rank must make the
same launches, so the row-sharded path is taken only inside decode CUDA graph
capture, where every group records the same bucket in the same forward mode.
Eager passes keep the replicated path.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_logged = set()


def _mm():
    from sglang.srt.layers.moe import ergo_mega_moe

    return ergo_mega_moe


def active() -> bool:
    return getattr(_mm(), "_DP", None) is not None


def relax(need: dict, width: int) -> dict:
    """Replace the TP8 / EP8 layout requirements with one per attention group."""
    if not active():
        return need
    topo = _mm()._DP
    need = {
        k: v
        for k, v in need.items()
        if "attention DP" not in k and k != "--disable-attn-tp-gather"
    }
    need[f"attention TP {width} in every DP group"] = topo.attn_tp == width
    return need


def agrees(fb, n: int) -> bool:
    """Whether every EP rank may take the row-sharded path on this pass. Reads
    only state that is equal on all ranks."""
    mm = _mm()
    topo = getattr(mm, "_DP", None)
    if topo is None:
        return True
    if not mm._capturing():
        return False
    counts = getattr(fb, "global_num_tokens_cpu", None)
    ok = (
        n > 0
        and (n % topo.attn_tp == 0 or mm.dp_any_bucket())
        and counts is not None
        and len(counts) == topo.num_ranks // topo.attn_tp
        and all(int(c) == n for c in counts)
        and not getattr(fb, "is_extend_in_batch", False)
        and not getattr(fb, "dp_spec_prefill_coordination_applied", False)
        and getattr(fb, "num_token_non_padded", None) is not None
        and bool(getattr(fb, "attn_tp_sequence_sharded", False))
    )
    if ok not in _logged:
        _logged.add(ok)
        if ok:
            logger.info("Ergo SP verify under attention DP: capturing %d rows", n)
        else:
            logger.warning(
                "Ergo SP verify under attention DP: %d rows (groups %s) stay replicated",
                n,
                counts,
            )
    return ok


def live_rows(fb, n: int):
    """Device bound on this rank's live rows, or None without attention DP.
    Less busy groups replay padded buckets, so padding is always masked."""
    if not active():
        return None
    plan = _mm()._dp_plan(n, fb)
    if plan.launch_rows != plan.slice_rows or plan.bound is None:
        raise RuntimeError(
            "Ergo SP verify under attention DP needs equal rows in every group "
            "and a per-rank row bound."
        )
    return plan.bound


def keep_moe_flags() -> bool:
    """Whether rank-local launches keep the server's small-M flags. Under
    attention DP the only reason to extend SGLANG_OPT_ERGO_MEGA_MOE_SMALL_M_MAX_ROWS
    past 16 is a wide-EP tuned DeepGEMM header, which selects its tuned path
    through those flags. The `moe` knob still overrides this."""
    if not active():
        return False
    mm = _mm()
    if mm._SMALL_M_FLAGS and mm._SMALL_M_MAX_ROWS > 16:
        logger.info(
            "Ergo SP verify keeps small-M flags %d up to %d rows per rank",
            mm._SMALL_M_FLAGS,
            mm._SMALL_M_MAX_ROWS,
        )
    return True
