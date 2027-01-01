# SPDX-License-Identifier: Apache-2.0
"""SGLANG_OPT_ERGO_OWNER_TAIL: read embedding rows straight from the owning rank's shard.

VocabParallelEmbedding gathers from the local shard, zero-fills the other rows and
all-reduces the FP32 [tokens, hidden] result. Here each shard lives in symmetric
memory and one kernel copies every row from its owner over NVLink. The table is
read-only, so the lookup needs no collective. Used for decode-sized lookups of the
target and of the draft that shares its table.
"""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)


class PeerEmbedding:
    def __init__(self, embed, group, max_tokens: int, hot_id: int = -1):
        from sglang.srt.distributed.device_communicators.vocab_gather import _alloc_symm
        from sglang.srt.speculative.dspark_components.ergo_owner_tail import (
            kernels,
            peer_table,
        )

        self.k = kernels()
        self.world = group.world_size
        w = embed.weight.data
        self.shard, self.hidden = w.shape
        self.vocab = self.shard * self.world
        self.max_tokens = max_tokens
        self.table, _ = _alloc_symm(group, (self.shard, self.hidden), w.dtype)
        self.table.copy_(w)
        self.handle, self.peers = peer_table(self.table)
        torch.cuda.synchronize()
        torch.distributed.barrier(group=group.cpu_group)
        self.stock = embed.forward
        self.enabled = True
        self.hot_id = -1
        self.hot = torch.zeros((self.hidden,), dtype=torch.float32, device=w.device)
        if 0 <= hot_id < self.vocab:
            # The draft's mask token fills most of its rows; keep a local copy.
            self.hot.copy_(
                self.lookup(torch.tensor([hot_id], device=w.device)).view(-1)
            )
            self.hot_id = hot_id

    def lookup(self, ids):
        out = torch.empty(
            (ids.numel(), self.hidden), dtype=torch.float32, device=ids.device
        )
        self.k.embed(
            ids.view(-1), self.peers, self.hot, self.hot_id, self.shard, self.world, out
        )
        return out.view(*ids.shape, self.hidden)

    def __call__(self, ids):
        if (
            self.enabled
            and 0 < ids.numel() <= self.max_tokens
            and ids.is_cuda
            and ids.is_contiguous()
            and ids.dtype in (torch.int32, torch.int64)
        ):
            return self.lookup(ids)
        return self.stock(ids)


def _supported(embed, group) -> bool:
    from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding

    if type(embed) is not VocabParallelEmbedding or group.world_size != 8:
        return False
    idx = embed.shard_indices
    w = embed.weight
    return bool(
        embed.tp_size == group.world_size
        and not embed.use_attn_tp_group
        and embed.output_dtype is None
        and w.dtype == torch.float32
        and w.is_cuda
        and w.dim() == 2
        and w.shape[1] % 4 == 0
        and embed.num_embeddings_padded == embed.org_vocab_size
        and embed.org_vocab_size == w.shape[0] * group.world_size
        and idx.org_vocab_start_index == group.rank_in_group * w.shape[0]
        and idx.org_vocab_end_index - idx.org_vocab_start_index == w.shape[0]
    )


def _total(group, value: int) -> int:
    flag = torch.tensor([value], dtype=torch.int64)
    torch.distributed.all_reduce(flag, group=group.cpu_group)
    return int(flag)


def install_peer_embedding(embed, max_tokens: int, hot_id: int = -1):
    """Collective over the TP group, before graph capture."""
    from sglang.srt.runtime_context import get_parallel

    group = get_parallel().tp_group
    if _total(group, int(not _supported(embed, group))):
        logger.warning("Ergo peer embedding: unsupported layout, keeping all-reduce")
        return None
    with torch.no_grad():
        peer = PeerEmbedding(embed, group, max_tokens, hot_id)
        # Every rank checks a spread of ids against the all-reduce path.
        g = torch.Generator().manual_seed(0)
        n = max(64, min(max_tokens, 1024))
        ids = torch.randint(0, peer.vocab, (n,), generator=g)
        ids[0] = min(max(hot_id, 0), peer.vocab - 1)
        ids[1] = peer.vocab - 1
        ids[2:10] = torch.arange(8) * peer.shard
        ids = ids.to(peer.table.device)
        bad = 0
        for probe in (ids, ids[:32]):
            ref = peer.stock(probe)
            got = peer.lookup(probe)
            if ref.shape != got.shape or ref.dtype != got.dtype:
                bad += 1
            else:
                bad += int((ref.view(torch.int32) != got.view(torch.int32)).sum())
        bad = _total(group, bad)
        if bad:
            logger.warning(
                "Ergo peer embedding mismatch (%d words), keeping all-reduce", bad
            )
            return None
        embed.weight.data = peer.table
    embed.forward = peer
    logger.info("Ergo peer embedding on for lookups of <= %d tokens", max_tokens)
    return peer
