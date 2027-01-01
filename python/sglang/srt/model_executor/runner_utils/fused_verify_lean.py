"""Lower host cost for the verify segment of a fused prefill + verify pass.

Same kernels and arguments as TRTLLMHAAttnBackend.forward_extend picks for a
static target verify (bqv on global layers, Prims-TS on window layers), bound
once per verify bucket. One K/V store covers both segments and the verify
kernels write straight into the pass's attention output.
"""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)


class _Layer:
    __slots__ = ("window", "store", "attend", "kind", "fp8")


def _store_fn(backend, layer, kvl, k_raw, v_raw, fp8):
    """(k [rows, kv_dim], v, loc, loc_info) -> None, as forward_extend stores."""
    if fp8:
        from sglang.kernels.jit.utils import is_arch_support_pdl
        from sglang.kernels.ops.kvcache.fused_fp8_qkv_kv_cache import (
            _jit_fused_fp8_qkv_kv_cache_module,
            _scale_to_f32,
        )

        dim = layer.tp_k_head_num * layer.head_dim
        page, hd = k_raw.shape[2:] if k_raw.dim() == 4 else (1, dim)
        kc, vc = k_raw.view(-1, dim), v_raw.view(-1, dim)
        dev = k_raw.device
        ks = _scale_to_f32(
            layer.k_scale if layer.k_scale is not None else backend._default_kv_scale,
            dev,
        )
        vs = _scale_to_f32(
            layer.v_scale if layer.v_scale is not None else backend._default_kv_scale,
            dev,
        )
        fn = _jit_fused_fp8_qkv_kv_cache_module(
            torch.bfloat16, is_arch_support_pdl()
        ).fused_fp8_qkv_kv_cache

        def store(k, v, loc, info):
            fn(None, k, v, None, kc, vc, loc, ks, vs, page, hd)

        return store

    from sglang.kernels.ops.kvcache.kvcache import (
        _jit_kvcache_module,
        can_use_store_cache,
    )
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

    pool = kvl.view
    if (
        isinstance(pool, MHATokenToKVPool)
        and type(pool)._store_kv_layer is MHATokenToKVPool._store_kv_layer
        and type(pool).set_kv_buffer is MHATokenToKVPool.set_kv_buffer
        and not pool.is_quantized_kv_cache
        and not pool.use_hnd
        and pool.kv_cache_layout != "vectorized_5d"
        and pool.dtype == pool.store_dtype == torch.bfloat16
        and pool.row_dim == pool.v_row_dim
        and can_use_store_cache(pool.row_dim * 2, pool.row_dim * 2)
    ):
        idx = kvl.view_layer_id - pool.start_layer
        kc = pool.k_buffer[idx].view(-1, pool.row_dim)
        vc = pool.v_buffer[idx].view(-1, pool.row_dim)
        limit = pool.size + pool.page_size
        fn = _jit_kvcache_module(pool.row_dim * 2, pool.row_dim * 2, 0).store_cache

        def store(k, v, loc, info):
            fn(k, v, kc, vc, loc, limit, 0)

        return store

    scales = backend._kv_write_scales(layer)
    shape = (-1, layer.tp_k_head_num, layer.head_dim)

    def store(k, v, loc, info):
        kvl.store(layer, info, k.view(shape), v.view(shape), *scales)

    return store


def _bqv_fn(backend, layer, kv, md):
    mod, _ = backend._bqv
    s1, s2 = backend._get_bmm_scales(layer, 1.0)
    lens = md.cache_seqlens_int32
    bs, ql = lens.shape[0], md.max_seq_len_q
    table = md.page_table
    if (
        kv[0].dtype != torch.float8_e4m3fn
        or not isinstance(s1, float)
        or not isinstance(s2, float)
        or table.stride(-1) != 1
    ):
        return None
    k4 = mod.paged_view(kv[0], layer.tp_k_head_num)
    v4 = mod.paged_view(kv[1], layer.tp_k_head_num)
    if mod.unsupported(k4, v4, ql, layer.tp_q_head_num, bs) is not None:
        return None
    dev, kvh = k4.device.index, k4.shape[2]
    ctas = mod._sm_count(dev)
    kernel = mod._compile(ql, kvh, bs * kvh > 1, ctas, dev, mod._merge_rows(bs * kvh))
    kb, vb, ws = mod._bytes(k4), mod._bytes(v4), mod._workspace(dev, ctas)
    st = [x * k4.element_size() // 16 for x in k4.stride()]
    table = table[:bs]
    pages, scale = k4.shape[0], s1 * 1.0 * mod.LOG2E

    def attend(q, out):
        kernel(q, kb, vb, table, lens, out, ws, pages, st[1], st[2], st[0], scale, s2)

    return attend


def _prims_fn(backend, layer, kv, md):
    pts = backend._prims_ts
    lens = md.cache_seqlens_int32
    bs, ql = lens.shape[0], md.max_seq_len_q
    fam = pts.families.get("swa")
    if fam is None or pts.packed_draft is not None:
        return None
    if backend._swa_tg_spec and any(
        lo <= bs <= hi for lo, hi in backend._swa_tg_ranges_for(layer.tp_k_head_num)
    ):
        return None
    q_dtype, kv_dtype = pts._dtypes(fam)
    s1, s2 = backend._get_bmm_scales(layer, 1.0)
    heads, dim = layer.tp_q_head_num, layer.head_dim
    if (
        q_dtype != torch.bfloat16
        or pts.out_dtype != torch.bfloat16
        or kv[0].dtype != kv_dtype
        or (heads, layer.tp_k_head_num, dim)
        != (fam.num_qo_heads, fam.num_kv_heads, fam.head_dim)
        or layer.sliding_window_size != fam.window_left
        or not isinstance(s1, (int, float))
        or not isinstance(s2, (int, float))
    ):
        return None
    wrapper = pts._plan("swa", bs, ql)
    if wrapper is None:
        return None
    run = wrapper.run
    table = md.swa_page_table if md.swa_page_table is not None else md.page_table
    s1, s2 = float(s1), float(s2)
    shape = (bs, ql, heads, dim)

    def attend(q, out):
        run(
            q.view(shape),
            kv,
            lens,
            table,
            softmax_scale=s1,
            output_scale=s2,
            out=out.view(shape),
            validate=False,
        )

    return attend


def _bind(runner, backend, md):
    from sglang.srt.layers.radix_attention import AttentionType

    if (
        backend._bqv is None
        or backend._prims_ts is None
        or backend.use_fmha_v2
        or backend.q_data_type != torch.bfloat16
        or md.is_ragged_verify
        or md.swa_out_cache_loc is None
    ):
        return None
    layers = {}
    for block in runner.model.model.layers:
        layer = block.attention.attn
        if layer.attn_type != AttentionType.DECODER:
            return None
        kvl = backend.kv_layers.layer(layer.layer_id)
        k_raw, v_raw = kvl.kv()
        kv = backend._reshape_paged_kv_cache(k_raw, v_raw, layer, layer.head_dim)
        window = layer.sliding_window_size >= 0
        if window != backend._is_window_layer(layer):
            return None
        fp8 = backend.layer_kv_dtype(layer) == torch.float8_e4m3fn
        b = _Layer()
        b.window, b.fp8 = window, fp8
        b.kind = "swa_prims" if window else "full_bqv"
        b.attend = (_prims_fn if window else _bqv_fn)(backend, layer, kv, md)
        if b.attend is None:
            return None
        b.store = _store_fn(backend, layer, kvl, k_raw, v_raw, fp8)
        layers[layer.layer_id] = b
    return layers


class LeanPass:
    def __init__(self, fp, layers):
        self.fp = fp
        self.layers = layers
        self.bound = False
        self.router = fp.backend.kv_layers

    def _locs(self, forward_batch):
        from sglang.srt.mem_cache.memory_pool import KVWriteLoc, window_write_locs
        from sglang.srt.model_executor.runner_utils.fused_verify import merged_locs

        fp = self.fp
        backend, n = fp.backend, fp.prefill_rows
        self.n, self.end = n, n + fp.rows
        self.full, self.win = merged_locs(fp, forward_batch)
        self.info = KVWriteLoc(
            self.full,
            physical=True,
            window_locs=window_write_locs(backend.runner_ids, self.win),
        )
        self.bound = True

    def run(self, layer, q, k, v, output, forward_batch, zero_tail):
        fp = self.fp
        if not self.bound:
            self._locs(forward_batch)
        lid = layer.layer_id
        b = self.layers[lid]
        n, end, rows = self.n, self.end, q.shape[0]
        if k is not None:
            if b.fp8:
                # The stock FP8 store reads the layer (and so waits) first.
                self.router.read(lid)
            b.store(
                k.view(rows, -1)[:end],
                v.view(rows, -1)[:end],
                self.win if b.window else self.full,
                self.info,
            )
        # The prefill rows through the stock path; its read waits for any
        # layer-wise load-back before either segment's attention.
        head = output[:n]
        forward_batch._attn_output = head
        try:
            res = fp.backend.forward_extend(
                q[:n], None, None, layer, forward_batch, False
            )
        finally:
            forward_batch._attn_output = None
        if res.data_ptr() != head.data_ptr():
            head.view(res.shape).copy_(res)
        b.attend(q[n:end], output[n:end])
        if zero_tail and end < rows:
            output[end:].zero_()
        fp.attn_calls += 1
        if fp.check:
            fp.kernels[b.kind] = fp.kernels.get(b.kind, 0) + 1


def lean_pass(fp):
    """A LeanPass for this step, or None where the stock calls must run."""
    runner = fp.runner
    cache = getattr(runner, "_fused_verify_lean", None)
    if cache is None:
        cache = runner._fused_verify_lean = {}
    bs = fp.attn_batch.batch_size
    if bs not in cache:
        try:
            cache[bs] = _bind(runner, fp.backend, fp.metadata)
        except Exception as e:  # noqa: BLE001
            logger.warning("Fused verify lean attention unavailable: %r", e)
            cache[bs] = None
        if len(cache) == 1 or cache[bs] is None:
            logger.info(
                "Fused verify lean attention at bs %d: %s",
                bs,
                "on" if cache[bs] is not None else "off",
            )
    layers = cache[bs]
    return None if layers is None else LeanPass(fp, layers)
