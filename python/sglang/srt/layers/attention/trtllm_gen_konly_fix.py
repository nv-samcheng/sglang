# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""Check the native K-only tensor maps before admitting requests."""

import logging

import torch

logger = logging.getLogger(__name__)


def _self_test(device: torch.device) -> None:
    """One 64-token page, 8 query heads / 1 KV head, head dim 128: for each of rows 0-7 and 37,
    attention one-hot onto that row must return that row of a structured FP8 V exactly (V values
    +-1..16, exact in E4M3; P of the selected row is 1.0 and the others underflow to 0)."""

    from sgl_nvidia_mega.ergo.fmha import decode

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
        o = decode(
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
                "native FMHA module reads V with the wrong TMA swizzle."
            )
    torch.cuda.synchronize(device)


_checked: set = set()


def ensure_konly_fmha(device: torch.device) -> str:
    key = str(device)
    if key not in _checked:
        _self_test(device)
        _checked.add(key)
        logger.info("Native K-only BF16Q/FP8KV row check passed on %s", device)
    return "ergo_fmha_konly_077_v1"
