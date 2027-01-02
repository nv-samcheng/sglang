# SPDX-License-Identifier: Apache-2.0
"""SM103 diagnostic: compare packaged kernels to stock FlashInfer at equal geometry.

Run with the installed wheels, one process per GPU. Cases shard by torchrun
or Slurm rank. A single process runs all cases. No distributed collectives.
"""

import hashlib
import json
import os

import torch
from cutlass import Float32

from sglang.srt.layers.attention.trtllm_mha_prims_ts import (
    PrimsTSFamily,
    PrimsTSVerifyAttention,
    parse_batch_splits,
)
from sglang.srt.layers.attention.trtllm_mha_prims_ts_draft import PackedDraft, segments

CASES = (
    ("postinit", 1),
    *(("swa", b) for b in (1, 12, 16, 17, 32, 40, 41, 64)),
    *(("draft", b) for b in (1, 7, 12)),
    *(("packed", b) for b in (8, 12, 32, 64)),
)
CAPACITY = 33792
BF16 = torch.bfloat16


def _sha(*tensors):
    digest = hashlib.sha256()
    for tensor in tensors:
        digest.update(tensor.contiguous().view(torch.uint8).cpu().numpy())
    return digest.hexdigest()


def _plans(device, kind, batch):
    draft = kind in ("draft", "packed")
    q_len = 7 if draft else 8
    family = PrimsTSFamily(
        name="swa",
        mask_type="causal",
        window_left=32767 if draft else 511,
        num_qo_heads=8,
        num_kv_heads=1,
        head_dim=128,
        launch_fields=(("use_pdl", True),),
        early_trigger=True,
        reducer="wide:trigger=1",
        splits=32 if draft else 0,
        split_kv_mode="gmem_reduction_with_separate_kernel" if draft else "",
        config_fields=(("tile_size_q", 16), ("kv_stages", 6)) if draft else (),
        batch_splits=()
        if draft
        else parse_batch_splits(
            "40:1:num_insts_kv=1+kv_stages=6,100000:1:num_insts_kv=1+kv_stages=4"
        ),
    )
    owner = PrimsTSVerifyAttention(
        [family],
        device=device,
        page_size=64,
        max_kv_len=CAPACITY,
        q_dtype=BF16,
        kv_dtype=BF16,
        out_dtype=BF16,
        strict=True,
    )
    if kind == "packed":
        owner.packed_draft = PackedDraft(owner, min_batch=8)
        family = owner.packed_draft.family
    candidate = owner._plan("swa", batch, q_len, "1" if kind == "postinit" else "")
    state = candidate.plan_state
    cfg = state.config
    if not (
        state.q_dtype == state.k_dtype == state.v_dtype == state.out_dtype == BF16
        and cfg.acc_dtype == Float32
        and cfg.use_pdl
        and state.packed_query == (kind == "packed")
        and state.requested_splits == (32 if draft else 1)
        and cfg.use_separate_reduction_kernel == draft
    ):
        raise AssertionError("Unexpected Prims-TS geometry, precision or PDL policy")

    # Keep split fanout and Q tiling. No early trigger, postinit or custom
    # reducer makes the planner call FlashInfer's own get_compiled_decode.
    prims = owner._prims_ts
    policy = owner._policy(family, state.batch_size, state.seq_len_q)
    stock = prims.BatchDecodePagedTSWrapper("HND")
    stock.plan(
        device,
        state.batch_size,
        8,
        1,
        128,
        64,
        state.max_kv_len,
        decode_policy=prims.DecodePolicy(make_config=policy.make_config),
        max_q_len=state.seq_len_q,
        packed_query=state.packed_query,
        q_dtype=BF16,
        kv_dtype=BF16,
        out_dtype=BF16,
        mask_type="causal",
        window_left=family.window_left,
    )
    if dict(candidate.policy) != dict(stock.policy):
        raise AssertionError("Plan geometry changed between candidates")
    if state.compiled_main is stock.plan_state.compiled_main or (
        draft and state.compiled_reducer is stock.plan_state.compiled_reducer
    ):
        raise AssertionError("Stock and specialized kernels share a compile result")
    return candidate, stock, q_len, prims.kernel_digest()


def compare(device, index, rank):
    family, batch = CASES[index]
    candidate, stock, q_len, kernel_sha = _plans(device, family, batch)
    rng = torch.Generator(device=device).manual_seed(1409 + index)
    pages = batch * (CAPACITY // 64)
    table = torch.randperm(pages, dtype=torch.int32, device=device, generator=rng)
    table = table.view(batch, -1)
    # Hit page, mask, split and packed crop boundaries with skewed lengths.
    lengths = (CAPACITY - 1, q_len, 64, 127, 512, 32509 + q_len, 33017 + q_len)
    seq = torch.tensor(
        [lengths[i % len(lengths)] for i in range(batch)],
        device=device,
        dtype=torch.int32,
    )
    q = torch.randn(batch, q_len, 8, 128, device=device, dtype=BF16, generator=rng)
    k, v = torch.randn(2, pages, 1, 64, 128, device=device, dtype=BF16, generator=rng)
    offsets = None
    if family == "packed":
        offsets, seq, table = segments(seq, table, q_len)
        q = q.view(-1, 8, 128)
    metadata = (seq, table) if offsets is None else (seq, table, offsets)
    inputs = _sha(q, k, v, *metadata)
    args = (q, (k, v), seq, table)
    out = torch.full_like(q, float("nan"))
    expected = torch.empty_like(q)
    stock.run(*args, qo_indptr=offsets, out=expected)
    candidate.run(*args, qo_indptr=offsets, out=out)
    if _sha(q, k, v, *metadata) != inputs:
        raise AssertionError("Attention modified the inputs")
    mismatches = int((out.view(torch.uint8) != expected.view(torch.uint8)).sum())
    finite = bool(torch.isfinite(out).all())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        candidate.run(*args, qo_indptr=offsets, out=out, validate=False)
    q.neg_()
    out.fill_(float("nan"))
    stock.run(*args, qo_indptr=offsets, out=expected)
    graph.replay()
    replay = int((out.view(torch.uint8) != expected.view(torch.uint8)).sum())
    finite &= bool(torch.isfinite(out).all())
    ok = finite and mismatches == replay == 0
    result = dict(
        status="pass" if ok else "fail",
        rank=rank,
        case=index,
        family=family,
        batch=batch,
        q_len=q_len,
        dtype="bfloat16",
        acc="float32",
        kernel_sha256=kernel_sha,
        input_sha256=inputs,
        replay_sha256=_sha(out),
        reference_sha256=_sha(expected),
        compared_bytes=2 * out.nbytes,
        mismatched_bytes=mismatches + replay,
        finite=finite,
    )
    print(json.dumps(result, sort_keys=True), flush=True)
    if not ok:
        raise AssertionError(f"Case {index}: eager={mismatches}, replay={replay}")


if __name__ == "__main__":
    rank = int(os.getenv("RANK", os.getenv("SLURM_PROCID", "0")))
    world = int(os.getenv("WORLD_SIZE", os.getenv("SLURM_NTASKS", "1")))
    local = int(os.getenv("LOCAL_RANK", os.getenv("SLURM_LOCALID", "0")))
    if not 0 <= rank < world <= len(CASES):
        raise ValueError(f"Invalid sharding: {rank=}, {world=}")
    gpu = torch.device("cuda", 0 if torch.cuda.device_count() == 1 else local)
    torch.cuda.set_device(gpu)
    if torch.cuda.get_device_capability(gpu) != (10, 3):
        raise RuntimeError("This diagnostic needs SM103")
    for index in range(rank, len(CASES), world):
        compare(gpu, index, rank)
