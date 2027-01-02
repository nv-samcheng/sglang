"""In-place deny-list writes for strict Ergo verification masks."""

import torch
import triton
import triton.language as tl


@triton.jit
def _apply_sparse_mask(
    logits, packed, rows, stride_row, stride_col, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    count = tl.load(packed + row)
    off = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    valid = off < count
    col = tl.load(packed + rows + off, valid, other=0)
    tl.store(
        logits + row.to(tl.int64) * stride_row + col * stride_col,
        -float("inf"),
        valid,
    )


def apply_sparse_mask(logits: torch.Tensor, packed: torch.Tensor, width: int) -> None:
    rows = logits.shape[0]
    block = min(256, max(32, triton.next_power_of_2(width)))
    grid = (rows, triton.cdiv(width, block))
    _apply_sparse_mask[grid](
        logits, packed, rows, *logits.stride(), block, num_warps=block // 32
    )
