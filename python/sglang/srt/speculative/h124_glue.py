"""H124: B1 graph-seam trims (opt-in, bitwise identical; every switch defaults off).

* ``SGLANG_OPT_SMALL_EMBEDDING_GATHER``: a replicated (tp 1) embedding lookup of at most 64 rows is one Triton
  row gather that reads the int32/int64 ids directly (stock: an int64 cast + torch's
  indexSelectSmallIndex at <<<32, 128>>>, ~7 us for 6 rows at 6K hidden). Rows are copied bitwise.
"""

from __future__ import annotations

import logging
import os

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


def _on(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


EMBED = _on("SGLANG_OPT_SMALL_EMBEDDING_GATHER")
_MAX_EMBED_ROWS = 64
_logged = set()
stats = {"embed": 0}


def _log_once(key, msg, *args):
    if key not in _logged:
        _logged.add(key)
        logger.info("H124 " + msg, *args)


@triton.jit
def _embed_rows_kernel(ids, weight, out, H, w_stride, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    tok = tl.load(ids + r).to(tl.int64)
    m = c < H
    tl.store(out + r.to(tl.int64) * H + c, tl.load(weight + tok * w_stride + c, mask=m), mask=m)


def embed(weight: torch.Tensor, ids: torch.Tensor, out_alloc):
    """Rows ``weight[ids]`` (as ``F.embedding(ids.long(), weight)``), or None when not applicable.
    ``out_alloc(shape, dtype)`` allocates the output (the caller's symmetric-memory context)."""
    if not EMBED:
        return None
    if (
        ids.dim() != 1
        or ids.dtype not in (torch.int32, torch.int64)
        or not ids.is_cuda
        or not ids.is_contiguous()
        or ids.numel() == 0
        or ids.numel() > _MAX_EMBED_ROWS
        or weight.dim() != 2
        or weight.stride(1) != 1
        or weight.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or weight.device != ids.device
    ):
        return None
    n, H = ids.numel(), weight.shape[1]
    out = out_alloc((n, H), weight.dtype)
    wv, ov = weight, out
    if weight.dtype != torch.float32:
        wv, ov = weight.view(torch.int16), out.view(torch.int16)
    else:
        wv, ov = weight.view(torch.int32), out.view(torch.int32)
    block = 1024
    _embed_rows_kernel[(n, triton.cdiv(H, block))](ids, wv, ov, H, weight.stride(0), BLOCK=block, num_warps=4)
    stats["embed"] += 1
    _log_once("embed", "embed: %d-row replicated lookup as one Triton row gather (hidden %d)", n, H)
    return out
