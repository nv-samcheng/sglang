# SPDX-License-Identifier: Apache-2.0
"""SGLANG_OPT_DSPARK_COMMIT_PROJ_COLUMNS_EXACT: keep the column-split commit
projection only where it reproduces the replicated projection bit for bit.

Whether cuBLAS picks the same K split for the full and the sliced fc depends on
the row count and the stream. The first call of each row count compares both on
that stream, over the live rows and three synthetic inputs, and every rank takes
the same decision.
"""

import logging

import torch

logger = logging.getLogger(__name__)

_DECISIONS: dict = {}


def _differ(a: torch.Tensor, b: torch.Tensor) -> int:
    if a.shape != b.shape or a.dtype != b.dtype or a.dtype != torch.bfloat16:
        return max(a.numel(), 1)
    return int(
        (a.contiguous().view(torch.int16) != b.contiguous().view(torch.int16)).sum()
    )


def compare(model, hidden: torch.Tensor, stream, split=None) -> tuple:
    """(words, differing words) of the split against the replicated projection."""
    split = split or model.project_target_hidden_tp_columns
    main = torch.cuda.current_stream()
    stream.wait_stream(main)
    words = bad = 0
    with torch.cuda.stream(stream), torch.inference_mode():
        gen = torch.Generator(device=hidden.device).manual_seed(hidden.shape[0])
        scale = float(hidden.float().std())
        if not scale > 1e-3:
            scale = 1.0
        probes = [hidden]
        for k in (1.0, 0.05, 8.0):
            noise = torch.randn(hidden.shape, device=hidden.device, generator=gen)
            probes.append((noise * (scale * k)).to(hidden.dtype))
        for x in probes:
            ref = model.project_target_hidden(x).clone()
            got = split(x)
            words += ref.numel()
            bad += _differ(ref, got)
    main.wait_stream(stream)
    return words, bad


def exact(model, hidden: torch.Tensor, stream, split=None, tag: str = "eager") -> bool:
    """Collective on the first call per (tag, rows)."""
    key = (tag, int(hidden.shape[0]))
    ok = _DECISIONS.get(key)
    if ok is None:
        from sglang.srt.runtime_context import get_parallel

        words, bad = compare(model, hidden, stream, split)
        total = torch.tensor([words, bad], dtype=torch.int64, device="cpu")
        group = get_parallel().tp_group
        if group.world_size > 1:
            torch.distributed.all_reduce(total, group=group.cpu_group)
        ok = _DECISIONS[key] = int(total[1]) == 0
        logger.info(
            "Commit projection columns check (%s, %d rows): %d words, %d differ -> %s",
            tag,
            key[1],
            int(total[0]),
            int(total[1]),
            "columns" if ok else "replicated",
        )
    return ok
