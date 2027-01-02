# SPDX-License-Identifier: Apache-2.0
"""FlashInfer 0.7.7 paged HND generation with an explicit per-call grid."""

import dataclasses
import functools

import torch

KONLY_MODULE = "fmha_gen_sgl_konly2"


@functools.cache
def _konly_module():
    from flashinfer.jit.attention.modules import gen_trtllm_gen_fmha_module
    from flashinfer.jit.cubin_loader import setup_cubin_loader

    from sglang.kernels.jit.utils import KERNEL_PATH

    base = gen_trtllm_gen_fmha_module()
    launcher, *sources = base.sources
    if launcher.name != "trtllm_fmha_kernel_launcher.cu":
        raise RuntimeError(f"Unexpected FlashInfer FMHA launcher: {launcher}")
    # The specialization includes the stock launcher. Keep the original spec,
    # reduction sources, cubins and all FlashInfer entry points untouched.
    source = KERNEL_PATH / "csrc" / "attention" / "trtllm_konly.cu"
    spec = dataclasses.replace(base, name=KONLY_MODULE, sources=[source, *sources])
    op = spec.build_and_load()
    for library_path in spec.get_library_paths():
        setup_cubin_loader(library_path)
    return op


def trtllm_gen_decode(
    *,
    query,
    kv_cache,
    workspace_buffer,
    block_tables,
    seq_lens,
    max_seq_len,
    bmm1_scale,
    bmm2_scale,
    window_left,
    multi_ctas_kv_counter_buffer,
    sm_count=None,
    out=None,
    out_dtype=None,
    sinks=None,
    q_len_per_req=1,
    max_q_len=None,
    cum_seq_lens_q=None,
    skip_softmax_threshold_scale_factor=None,
    kv_cache_sf=None,
    bf16q_fp8kv_transform_mode=None,
):
    """Use the same grid for counter validation and the actual FFI launch."""
    import flashinfer
    from flashinfer import decode, utils

    if flashinfer.__version__.split("+")[0] != "0.7.7":
        raise RuntimeError("Explicit trtllm-gen decode requires FlashInfer 0.7.7")
    k, v = kv_cache
    if sm_count is None:
        sm_count = utils.get_device_sm_count(query.device)
    if q_len_per_req is None:
        if max_q_len is None or cum_seq_lens_q is None:
            raise ValueError("Ragged decode needs max_q_len and cum_seq_lens_q")
        batch_size = cum_seq_lens_q.size(0) - 1
    else:
        max_q_len = q_len_per_req
        batch_size = query.size(0) // q_len_per_req
    utils._check_block_tables_shape(
        block_tables, True, num_kv_heads=k.size(-3), batch_size=batch_size
    )
    if out_dtype is None:
        out_dtype = out.dtype if out is not None else query.dtype
    if out_dtype not in (query.dtype, torch.float16, torch.bfloat16):
        raise ValueError(f"Unsupported trtllm-gen output dtype: {out_dtype}")
    if out is None:
        out = torch.empty_like(query, dtype=out_dtype)
    utils.check_shape_dtype_device(out, query.shape, out_dtype, query.device, "out")
    k_scale = v_scale = None
    if k.dtype == torch.uint8 or v.dtype == torch.uint8:
        if kv_cache_sf is None:
            raise ValueError("NVFP4 KV cache needs scale factors")
        k_scale, v_scale = kv_cache_sf
        if k_scale.dtype != torch.float8_e4m3fn or v_scale.dtype != torch.float8_e4m3fn:
            raise TypeError("Expected E4M3 KV block scales")
    transform = bf16q_fp8kv_transform_mode
    if (
        transform is None
        and query.dtype == out_dtype == torch.bfloat16
        and k.dtype == v.dtype == torch.float8_e4m3fn
    ):
        transform = "separate_kv"
    mode = decode._get_bf16q_fp8kv_transform_mode(transform) if transform else 0
    op = (
        _konly_module()
        if transform == "k_only"
        else decode.get_trtllm_gen_fmha_module()
    )
    bmm1_scale = decode._get_trtllm_gen_bmm1_scale_arg(bmm1_scale, None, query.device)
    if isinstance(bmm2_scale, torch.Tensor) and bmm2_scale.dtype != torch.float32:
        raise TypeError("Expected float32 bmm2_scale")
    counters = utils._resolve_trtllm_gen_multi_ctas_kv_counter_buffer(
        multi_ctas_kv_counter_buffer, batch_size, query.size(1), sm_count, query.device
    )
    op.trtllm_paged_attention_decode(
        out,
        None,  # no FP4 output
        query,
        k,
        v,
        workspace_buffer,
        counters,
        block_tables,
        seq_lens,
        max_q_len,
        max_seq_len,
        bmm1_scale,
        bmm2_scale,
        -1.0,
        -1,
        0,  # output scale parameters
        batch_size,
        window_left,
        0,  # sparse_top_k
        sm_count,
        utils.device_support_pdl(query.device),
        workspace_buffer.numel() * workspace_buffer.element_size(),
        sinks,
        cum_seq_lens_q,
        k_scale,
        v_scale,
        skip_softmax_threshold_scale_factor,
        True,  # shared K/V page indices
        None,
        1.0,
        0,
        0,  # no LSE
        False,
        None,  # no block sparsity
        mode,
        None,  # stock softmax precision
    )
    return out
