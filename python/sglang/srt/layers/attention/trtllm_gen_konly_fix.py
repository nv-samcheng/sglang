# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""K-only BF16Q/FP8KV transform on trtllm-gen's generation kernels: host-side V TMA fix and self-test.

FlashInfer's trtllm-gen host code (``include/flashinfer/trtllm/fmha/kernelParams.h``,
``setKernelParams``; unchanged from 0.7.4 through 0.7.7 and 0.7.8rc3) builds the K and V TMA descriptors with one ``swizzleKv`` flag, which is
false whenever K/V are transformed (dtype K != dtype Q). The K-only transform cubins
(``bf16q_fp8kv_transform_mode="k_only"``: K converted to BF16 in SMEM for BMM1, the softmax P in
FP8 E4M3 against the untransformed FP8 V in BMM2) read V as a non-transformed operand, i.e.
swizzled, so with the unswizzled V box every odd 16-byte chunk group of a V row is read from the
wrong column (GB300 L0: rel L2 1.3 vs an fp32 reference at every shape, token
mapping intact, head-dim 16-B chunks permuted per row). The fix keeps the V descriptor swizzled
when the selected kernel enables the K-only transform; the separate-K/V and all other kernels get
the same descriptors as before.

The SGLang launcher specializes the host parameter builder and loads the original
cubins. Refuse to start if one-hot attention does not recover the selected V row.
"""

from __future__ import annotations

import functools
import logging

import torch

from sglang.kernels.ops.attention.trtllm_gen_decode import (
    KONLY_MODULE,
    trtllm_gen_decode,
)

logger = logging.getLogger(__name__)


def _self_test(device: torch.device) -> None:
    """One 64-token page, 8 query heads / 1 KV head, head dim 128: for each of rows 0-7 and 37,
    attention one-hot onto that row must return that row of a structured FP8 V exactly (V values
    +-1..16, exact in E4M3; P of the selected row is 1.0 and the others underflow to 0)."""
    hd, page, fp8 = 128, 64, torch.float8_e4m3fn
    ws = torch.zeros(16 << 20, dtype=torch.uint8, device=device)
    cnt = torch.zeros(1 << 16, dtype=torch.int32, device=device)
    d = torch.arange(hd, device=device)
    t = torch.arange(page, device=device)
    # head dims in 16 groups of 8 (values 1..16) and the row parity in the sign: exact in E4M3
    v = ((d // 8 + 1)[None, :] * (1 - 2 * (t % 2))[:, None]).float()
    v = v.view(1, 1, page, hd).to(fp8)
    q = torch.zeros(1, 8, hd, device=device)
    q[:, :, 0] = 8.0
    q = q.to(torch.bfloat16)
    table = torch.zeros(1, 1, dtype=torch.int32, device=device)
    seq = torch.full((1,), page, dtype=torch.int32, device=device)
    for row in (0, 1, 2, 3, 4, 5, 6, 7, 37):
        k = torch.zeros(1, 1, page, hd, device=device)
        k[0, 0, row, 0] = 8.0
        o = trtllm_gen_decode(
            query=q,
            kv_cache=(k.to(fp8), v),
            workspace_buffer=ws,
            block_tables=table,
            seq_lens=seq,
            max_seq_len=page,
            bmm1_scale=hd**-0.5 * 16,
            bmm2_scale=1.0,
            window_left=-1,
            out_dtype=torch.bfloat16,
            q_len_per_req=1,
            multi_ctas_kv_counter_buffer=cnt,
            bf16q_fp8kv_transform_mode="k_only",
        )
        want = v[0, 0, row].float()
        got = o.float()[0]
        if not torch.equal(got, want.expand_as(got)):
            bad = (got[0] != want).nonzero().flatten()[:8].tolist()
            raise RuntimeError(
                "trtllm-gen K-only BF16Q/FP8KV self-test failed (attention onto V row "
                f"{row} returned other V columns at head dims {bad}): the loaded "
                "trtllm-gen FMHA module reads V with the wrong TMA swizzle. Use "
                "SGLANG_ATTN_BF16Q_FP8KV_TRANSFORM=separate_kv or fix the FlashInfer JIT "
                "cache."
            )
    torch.cuda.synchronize(device)


@functools.cache
def ensure_konly_fmha(device: torch.device) -> str:
    """Test the actual K-only decode path once per device."""
    _self_test(device)
    logger.info(
        "trtllm-gen K-only BF16Q/FP8KV transform: %s; self-test PASS", KONLY_MODULE
    )
    return KONLY_MODULE
