# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""Delay the one-split BF16 window length predicate until the PDL acquire.

Only the launch entry during single-threaded Prims-TS planning is redirected.
Planning must be single-threaded, as with the forced split planner.
The private CuTe module shares FlashInfer's configuration and helpers and
inherits the existing early release. No installation files are modified.
Inactive CTAs use FlashInfer's existing TMEM teardown and release protocol.
"""

import contextlib
import functools
import hashlib
import importlib.util
import sys
import tempfile
from pathlib import Path

import torch

from sglang.srt.layers.attention import trtllm_mha_prims_ts_fi as pts_fi

_LAUNCH_SHA = "40553090cf120cb346a4605e7d1a2dd5199a3c98a6fdc6fb8b8d740f2c995d43"
_OUTPUT_SHA = "ebbc11e537f029e6c37540e2e2ab52bd3937b2f5be803771eec007f597dd9f2a"
SHA = "b50464094a364fbbdcab45ff7c2423d20f67d8babf2cd0205916475465f156b1"
FIRST = """    if cutlass.const_expr(not cfg.use_persistent_scheduler):
        if cutlass.const_expr(
            cfg.use_pdl
"""
BEFORE = """    assert cutlass.const_expr(cfg.use_pdl)
    assert cutlass.const_expr(kv_len_prunes_q_tiles)
    assert cutlass.const_expr(cfg.use_sliding_window_causal)
    assert cutlass.const_expr(not cfg.use_split_kv)
    assert cutlass.const_expr(not cfg.use_persistent_scheduler)
    assert cutlass.const_expr(not cfg.use_block_sparse)
    assert cutlass.const_expr(not cfg.use_q_token_kv_block_sparse_route)
    assert cutlass.const_expr(use_native_paged_kv)
    assert cutlass.const_expr(not use_static_native_seqlens_kv)
    assert cutlass.const_expr(not cfg.use_variable_seqlens_q or isinstance(g_cu_seqlens_q, UniformQueryOffsets))
    kv_len_prunes_q_tiles = False
"""
SECOND = """        prims.griddepcontrol(kind=prims.GridDepAction.WAIT)
    if cutlass.const_expr(defer_runtime_split_pruning):
"""
AFTER = """        prims.griddepcontrol(kind=prims.GridDepAction.WAIT)
        # Every CTA must retire exactly once. This is the first dynamic KV read.
        nonempty09 = cute.arch.make_warp_uniform(Int32(g_seqlens_kv[b_idx]) > Int32(0))
        retire_inactive_pdl_split(nonempty09, tmem_ptr_i32, Int32(tmem_alloc_cols), cfg)
    if cutlass.const_expr(defer_runtime_split_pruning):
"""


def _transform(data: bytes) -> bytes:
    if hashlib.sha256(data).hexdigest() != SHA:
        raise RuntimeError("Unsupported Prims-TS kernel source for SWA postinit")
    src = data.decode()
    patched = src.replace(FIRST, BEFORE + FIRST).replace(SECOND, AFTER)
    patched = patched.replace("decode_gen_kernel(", "decode_swa_postinit09(")
    result = patched.encode()
    if hashlib.sha256(result).hexdigest() != _OUTPUT_SHA:
        raise RuntimeError("Unexpected transformed SWA postinit source")
    return result


@functools.cache
def _private_kernel(kernel, launch):
    import flashinfer

    if (
        flashinfer.__version__ != "0.7.7"
        or hashlib.sha256(Path(launch.__file__).read_bytes()).hexdigest() != _LAUNCH_SHA
    ):
        raise RuntimeError("SWA postinit requires stock FlashInfer 0.7.7")
    # CuTe inspects the source at JIT time. Retain its private directory
    # for as long as the module is cached, including subsequent plans.
    source = _transform(Path(kernel.__file__).read_bytes())
    work = tempfile.TemporaryDirectory(prefix="sglang-prims-swa-")
    path = Path(work.name) / "kernel_postinit.py"
    path.write_bytes(source)
    name = kernel.__package__ + "._sglang_postinit_" + _OUTPUT_SHA
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    module._sglang_source_dir = work
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[name]
        work.cleanup()
        raise
    return module


_BATCHES = {
    7: frozenset(range(1, 9)),
    8: frozenset((*range(1, 17), 20, 24, 32, 40, 48, 64)),
}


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


def _eligible(owner, fam, batch_size, q_len):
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


def _check_plan(wrapper, batch_size, q_len):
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


@contextlib.contextmanager
def plan_postinit(owner, wrapper, fam, batch_size, q_len):
    """Run inside _forced, after early_release. Restore all bindings on error."""
    if not _eligible(owner, fam, batch_size, q_len):
        raise RuntimeError("Unsupported SWA postinit configuration")
    kernel, launch = pts_fi.module("kernel"), pts_fi.module("launch")
    private = _private_kernel(kernel, launch)
    original_entry = kernel.launch_decode_kernel
    original_build = launch.build_and_load_attention_kernel
    original_prims = private.prims
    requests = 0

    def keyed(family, kind, spec, options, compile_fn, *, extra=()):
        nonlocal requests
        if kind == "main":
            requests += 1
            extra = (*extra, ("sglang_prims_ts_swa_postinit", _OUTPUT_SHA))
        return original_build(family, kind, spec, options, compile_fn, extra=extra)

    # get_compiled_decode imports launch_decode_kernel on a cache miss.
    # Preserve early_release's prims proxy and segregate persistent artifacts.
    launch.get_compiled_decode.cache_clear()
    try:
        private.prims = kernel.prims
        kernel.launch_decode_kernel = private.launch_decode_kernel
        launch.build_and_load_attention_kernel = keyed
        yield
        if requests != 1:
            raise RuntimeError(
                f"Expected one SWA postinit compile request, got {requests}"
            )
        _check_plan(wrapper, batch_size, q_len)
    finally:
        launch.build_and_load_attention_kernel = original_build
        kernel.launch_decode_kernel = original_entry
        private.prims = original_prims
        launch.get_compiled_decode.cache_clear()
    owner._log_once(
        ("swa_postinit", batch_size, q_len),
        "SWA_POSTINIT active sm103 target batch=%d q=%d qheads=8 kvheads=1 "
        "page=64 tile=%dx128 qstages=%d kvstages=%d BF16 acc=FP32 "
        "kernel_sha256=%s source_sha256=%s",
        batch_size,
        q_len,
        dict(wrapper.policy)["tile_size_q"],
        wrapper.plan_state.config.q_stages,
        wrapper.plan_state.config.kv_stages,
        _OUTPUT_SHA,
        SHA,
    )
