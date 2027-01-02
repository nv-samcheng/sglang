# SPDX-License-Identifier: Apache-2.0
"""Ergo extend embedding without the FP32 all-reduce
(SGLANG_OPT_ERGO_PREFILL_PEER_EMBED).

VocabParallelEmbedding looks every token up in this rank's vocab shard and
all-reduces the FP32 [tokens, hidden] result (512 MB at 16K tokens), of which a
sequence-parallel extend keeps one eighth. Here each shard lives in symmetric
memory and one kernel copies the rows this rank needs from their owners. Every
value is one table entry, as the sum of one entry and zeros is; -0.0 becomes
+0.0 as that sum makes it. A startup comparison against the all-reduce path
turns the lookup off on any difference.
"""

from __future__ import annotations

import logging

import torch
import torch.distributed as dist
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_BLOCK = 1024


@triton.jit(do_not_specialize=["first_row", "num_rows"])
def _peer_rows_kernel(
    out_ptr,
    ids_ptr,
    ptrs,
    first_row,
    num_rows,
    shard_rows,
    vocab,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = c < H
    v = tl.zeros([BLOCK], tl.int32)
    if r < num_rows:
        tok = tl.load(ids_ptr + first_row + r).to(tl.int64)
        if (tok >= 0) & (tok < vocab):
            owner = tok // shard_rows
            src = tl.load(ptrs + owner).to(tl.pointer_type(tl.int32))
            src = tl.multiple_of(src, 16)
            v = tl.load(src + (tok - owner * shard_rows) * H + c, mask=m, other=0)
            # -0.0 -> +0.0, as adding +0.0 does.
            v = tl.where((v << 1) == 0, 0, v)
    tl.store(out_ptr + r * H + c, v, mask=m)


class PrefillPeerEmbed:
    def __init__(self, embed, group):
        w = embed.weight.data
        self.shard, self.hidden = w.shape
        self.vocab = int(embed.org_vocab_size)
        other = embed.__dict__.get("ergo_peer")
        peers = getattr(other, "peers", None)
        table = getattr(other, "table", None)
        if (
            isinstance(peers, torch.Tensor)
            and isinstance(table, torch.Tensor)
            and table.shape == w.shape
            and table.dtype == w.dtype
            and peers.numel() == group.world_size
        ):
            # Another feature already moved the table into symmetric memory.
            self._owner, self.ptrs, self.shared = other, peers, True
            return
        from sglang.srt.distributed.device_communicators.symm_workspace import (
            SymmetricBuffer,
        )

        buf = SymmetricBuffer(group.cpu_group, group.device, w.numel() * 4)
        local = buf.slabs[group.rank_in_group].view(torch.float32).view(w.shape)
        local.copy_(w)
        torch.cuda.synchronize()
        dist.barrier(group=group.cpu_group)
        self._owner, self.shared, self.table = buf, False, local
        self.ptrs = torch.tensor(
            [s.data_ptr() for s in buf.slabs], dtype=torch.int64, device=w.device
        )

    def rows(self, ids, first_row: int, num_rows: int, out_rows: int):
        """FP32 rows of ids[first_row : first_row + num_rows], zero-padded to
        out_rows."""
        out = torch.empty(
            (out_rows, self.hidden), dtype=torch.float32, device=ids.device
        )
        if out_rows:
            _peer_rows_kernel[(out_rows, triton.cdiv(self.hidden, _BLOCK))](
                out.view(torch.int32),
                ids.contiguous(),
                self.ptrs,
                first_row,
                num_rows,
                self.shard,
                self.vocab,
                H=self.hidden,
                BLOCK=_BLOCK,
                num_warps=4,
            )
        return out


def _supported(embed, group) -> bool:
    from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding

    if type(embed) is not VocabParallelEmbedding or group.world_size < 2:
        return False
    w, idx = embed.weight, embed.shard_indices
    n = embed.num_embeddings_per_partition
    return bool(
        embed.tp_size == group.world_size
        and not embed.use_attn_tp_group
        and embed.output_dtype is None
        and w.is_cuda
        and w.dtype == torch.float32
        and w.shape[0] == n
        and w.shape[1] % 4 == 0
        and idx.num_added_elements == 0
        and embed.org_vocab_size == n * group.world_size
        and idx.org_vocab_start_index == group.rank_in_group * n
        and idx.org_vocab_end_index == (group.rank_in_group + 1) * n
    )


def _total(group, value: int) -> int:
    t = torch.tensor([value], dtype=torch.int64)
    dist.all_reduce(t, group=group.cpu_group)
    return int(t)


@torch.no_grad()
def build(embed, group):
    """Collective over `group`, before graph capture. None keeps the all-reduce."""
    if _total(group, int(not _supported(embed, group))):
        logger.warning("Ergo prefill peer embedding: unsupported table, not used")
        return None
    pe = PrefillPeerEmbed(embed, group)
    g = torch.Generator().manual_seed(0)
    n = 2051
    ids = torch.randint(0, pe.vocab, (n,), generator=g)
    ids[: group.world_size] = torch.arange(group.world_size) * pe.shard
    ids[group.world_size] = pe.vocab - 1
    ids = ids.to(embed.weight.device)
    ref = embed(ids).float()
    rows = -(-n // group.world_size)
    first = group.rank_in_group * rows
    real = max(0, min(rows, n - first))
    want = torch.zeros((rows, pe.hidden), dtype=torch.float32, device=ids.device)
    want[:real] = ref[first : first + real]
    got = pe.rows(ids, first, real, rows)
    bad = _total(group, int((want.view(torch.int32) != got.view(torch.int32)).sum()))
    if bad:
        logger.warning("Ergo prefill peer embedding: %d words differ, not used", bad)
        return None
    if not pe.shared:
        embed.weight.data = pe.table
    if group.rank_in_group == 0:
        logger.info(
            "Ergo prefill peer embedding on (%s table, %d x %d FP32 per rank)",
            "shared" if pe.shared else "own",
            pe.shard,
            pe.hidden,
        )
    return pe
