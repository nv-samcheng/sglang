# SPDX-License-Identifier: Apache-2.0
"""Direct TP8 row/head exchange for BF16 Ergo sequence-parallel prefill."""

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["rank", "rows", "tokens"])
def _exchange(
    src,
    ptrs,
    rank,
    rows,
    tokens,
    WORDS: tl.constexpr,
    WORLD: tl.constexpr,
    QKV: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One CTA per row and peer. Round-robin peers in both directions.
    pid = tl.program_id(0)
    i = pid // WORLD
    peer = pid % WORLD
    slot = tl.load(ptrs + peer).to(tl.pointer_type(tl.int32))
    slot = tl.multiple_of(slot, 16)
    cols = tl.arange(0, BLOCK)
    if QKV:
        # [local row, dest head group, width] -> [src rank, local row, width]
        x = tl.load(src + pid * WORDS + cols, cols < WORDS, other=0)
        dst_row = rank * rows + i
    else:
        # [dest rank, local row, width] -> [local row, src head group, width]
        row = peer * rows + i
        x = tl.load(src + row * WORDS + cols, (row < tokens) & (cols < WORDS), other=0)
        dst_row = i * WORLD + rank
    tl.store(slot + dst_row * WORDS + cols, x, cols < WORDS)


class ErgoSPExchange:
    """A dedicated receive buffer shared across layers on the compute stream.

    Call collectively at startup, before sizing the KV pool. Inputs and outputs
    must be consumed on the same stream before any subsequent exchange. At TP8
    and 16,384 tokens this reserves 40 MiB per GPU.
    """

    def __init__(self, group, device, max_tokens: int):
        self.world = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.logged_qkv = self.logged_wo = False
        if self.world != 8 or max_tokens < 1 or max_tokens > 1048576:
            raise ValueError((self.world, max_tokens))
        self.max_rows = (max_tokens + self.world - 1) // self.world
        self.storage = symm_mem.empty(
            (self.max_rows * 10240,), dtype=torch.bfloat16, device=device
        )
        self.handle = symm_mem.rendezvous(self.storage, group=group)
        ptrs = self.handle.buffer_ptrs
        if len(ptrs) != self.world or not all(p and p % 64 == 0 for p in ptrs):
            raise RuntimeError("Invalid or misaligned TP8 symmetric buffer")
        self.ptrs = torch.tensor(ptrs, dtype=torch.int64, device=device)

    def qkv(self, x, tokens):
        """Send full projection columns to head owners in token order."""
        rows = (tokens + self.world - 1) // self.world
        if x.shape != (rows, 10240):
            raise ValueError(x.shape)
        self._push(x, rows, tokens, 1280, True)
        return self.storage[: tokens * 1280].view(tokens, 1280)

    def wo(self, x, tokens):
        """Send local attention heads to row owners in head order."""
        rows = (tokens + self.world - 1) // self.world
        if x.numel() != tokens * 1024:
            raise ValueError(x.shape)
        self._push(x, rows, tokens, 1024, False)
        return self.storage[: rows * 8192].view(rows, 8192)

    def _push(self, x, rows, tokens, width, qkv):
        if (
            not (0 < rows <= self.max_rows)
            or x.dtype != torch.bfloat16
            or x.device != self.storage.device
            or not x.is_contiguous()
            or x.data_ptr() % 16
            or x.untyped_storage().data_ptr() == self.storage.data_ptr()
        ):
            raise ValueError("Invalid Ergo sequence-parallel exchange input")
        # Protect the previous consumer from overwrites and publish the
        # disjoint peer writes before any local consumer can start.
        self.handle.barrier(channel=0)
        _exchange[(rows * self.world,)](
            x.view(torch.int32),
            self.ptrs,
            self.rank,
            rows,
            tokens,
            WORDS=width // 2,
            WORLD=self.world,
            QKV=qkv,
            BLOCK=triton.next_power_of_2(width // 2),
        )
        self.handle.barrier(channel=0)
