# SPDX-License-Identifier: Apache-2.0
"""Test Ergo sequence-parallel BF16 peer exchange.

CPU layout check with the Triton interpreter::

    TRITON_INTERPRET=1 python test/manual/ergo/test_sp_peer.py

Device visibility and reuse on eight CUDA devices with mutual peer access::

    torchrun --standalone --nproc-per-node=8 test/manual/ergo/test_sp_peer.py

Multi-node torchrun works within an NVLink domain. No checkpoint is required.
"""

import os
from unittest.mock import Mock

import torch
import torch.distributed as dist

from sglang.srt.layers.communication.ergo_sp_exchange import ErgoSPExchange


def _inputs(rank, tokens, world, trial, device):
    # Integer patterns exercise all BF16 bits, including NaNs and signed zero.
    rows = (tokens + world - 1) // world

    def pattern(n, width, offset):
        x = torch.arange(n * width, device=device, dtype=torch.int32)
        x.mul_(173).add_(rank * 1507 + trial * 437 + offset)
        return x.view(n, width).to(torch.int16).view(torch.bfloat16)

    return pattern(rows, 10240, 0), pattern(tokens, 8192 // world, 1203)


def _exercise(exchanges, cases, collective):
    world = exchanges[0].world
    device = exchanges[0].storage.device
    errors = torch.zeros(2, dtype=torch.int64, device=device)
    for trial, tokens in enumerate(cases):
        rows = (tokens + world - 1) // world
        parts = [_inputs(i, tokens, world, trial, device) for i in range(world)]
        x = [parts[e.rank] for e in exchanges]
        received = [e.qkv(q, tokens) for e, (q, _) in zip(exchanges, x)]
        for e, got in zip(exchanges, received):
            expected = torch.cat([q.chunk(world, 1)[e.rank] for q, _ in parts])[:tokens]
            errors[0] += (got.view(torch.int16) != expected.view(torch.int16)).sum()
        # Reuse the same receive buffer immediately, without a device sync.
        received = [e.wo(o, tokens) for e, (_, o) in zip(exchanges, x)]
        for e, got in zip(exchanges, received):
            start = rows * e.rank
            expected = torch.cat([o[start : start + rows] for _, o in parts], dim=1)
            zeros = rows - expected.shape[0]
            expected = torch.nn.functional.pad(expected, (0, 0, 0, zeros))
            errors[1] += (got.view(torch.int16) != expected.view(torch.int16)).sum()
    if collective:
        dist.barrier()
    assert errors.tolist() == [0, 0], errors.tolist()


def _cpu(world=8):
    cases = list(range(1, world + 1)) + list(range(57, 65)) + [129, 129]
    rows = (max(cases) + world - 1) // world
    buffers = [torch.empty(rows * 10240, dtype=torch.bfloat16) for _ in range(world)]
    ptrs = torch.tensor([t.data_ptr() for t in buffers], dtype=torch.int64)
    exchanges = []
    for rank, storage in enumerate(buffers):
        e = ErgoSPExchange.__new__(ErgoSPExchange)
        e.world, e.rank, e.max_rows = world, rank, rows
        e.storage, e.ptrs, e.handle = storage, ptrs, Mock()
        exchanges.append(e)
    _exercise(exchanges, cases, False)
    for e in exchanges:
        assert e.handle.barrier.call_count == 4 * len(cases)


def _cuda():
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group(backend="gloo")
    try:
        e = ErgoSPExchange(dist.group.WORLD, device, 16384)
        cases = [*range(4096, 4096 + e.world), 8192, 16383, 16384, 16384]
        _exercise([e], cases, True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    if os.environ.get("TRITON_INTERPRET") == "1":
        _cpu()
    else:
        _cuda()
