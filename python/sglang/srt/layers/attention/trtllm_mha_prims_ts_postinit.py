# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""Validate the one-split BF16 window that reads KV length after PDL acquire."""

import functools

import torch

# The verified shape: one request of eight rows.
_BATCHES = {8: frozenset((1,))}


@functools.cache
def select_batches(value: str, q_len: int) -> frozenset[int]:
    """Opt in only explicitly named graph batches."""
    if not value:
        return frozenset()
    batches = frozenset(int(token) for token in value.split(","))
    supported = _BATCHES.get(q_len, frozenset())
    if not batches <= supported:
        raise ValueError(
            f"Unsupported SWA postinit batches {sorted(batches - supported)} at Q{q_len}"
        )
    return batches


def eligible(owner, fam, batch_size, q_len):
    return (
        fam.name == "swa"
        and batch_size in _BATCHES.get(q_len, ())
        and owner.page_size == 64
        and fam.mask_type == "causal"
        and fam.window_left == 511
        and (fam.num_qo_heads, fam.num_kv_heads, fam.head_dim) == (8, 1, 128)
        and fam.uses_pdl()
        and fam.early_trigger
        and fam.splits_for(batch_size, q_len) <= 1
        and owner._dtypes(fam) == (torch.bfloat16, torch.bfloat16)
        and owner.out_dtype == torch.bfloat16
        and torch.cuda.get_device_capability(owner.device) == (10, 3)
    )


def check_plan(owner, wrapper, batch_size, q_len):
    cfg = wrapper.plan_state.config
    dtypes = (cfg.q_dtype, cfg.k_dtype, cfg.v_dtype, cfg.pv_dtype, cfg.out_dtype)
    policy = dict(wrapper.policy)
    if not (
        cfg.use_pdl
        and cfg.kv_stages == (6 if batch_size <= 40 else 4)
        and all(str(dtype) == "BFloat16" for dtype in dtypes)
        and str(cfg.acc_dtype) == "Float32"
        and policy["splits_kv"] == 1
        and policy["tile_size_q"]
        == (8 if batch_size <= 16 else 16 if batch_size <= 32 else 32)
        and policy["seq_len_q"] == q_len
        and policy["tile_size_kv"] == 128
        and policy["num_insts_kv"] == 1
        and not policy["use_persistent_scheduler"]
    ):
        raise RuntimeError("Unexpected SWA postinit plan or dtype")

    owner._log_once(
        ("swa_postinit", batch_size, q_len),
        "SWA_POSTINIT active sm103 target batch=%d q=%d qheads=8 kvheads=1 "
        "page=64 tile=%dx128 qstages=%d kvstages=%d BF16 acc=FP32 "
        "kernel_sha256=%s",
        batch_size,
        q_len,
        dict(wrapper.policy)["tile_size_q"],
        wrapper.plan_state.config.q_stages,
        wrapper.plan_state.config.kv_stages,
        owner._prims_ts.kernel_digest(),
    )
