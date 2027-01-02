"""SGLANG_OPT_ERGO_DRAFT stages `qkv`, `o`, `up`, `down`: draft projections on the tcgen05
kernels of sgl_nvidia_mega.ergo.dchain. BF16 operands and outputs, FP32 accumulation and
split-K partials; the fused epilogues round to BF16 where the unfused kernels do."""

import logging

import torch

logger = logging.getLogger(__name__)

_compiled = set()
_failed = set()
_logged = set()


def _plain(t, align=16):
    return t.is_contiguous() and t.data_ptr() % align == 0


def _skip(what, why, *ts):
    if (what, why) not in _logged:
        _logged.add((what, why))
        logger.info("Ergo draft: %s skipped (%s) %s", what, why,
                    [(tuple(t.shape), tuple(t.stride()), str(t.dtype)) for t in ts])  # fmt: skip
    return None


def _ready(fn, *key):
    k = (fn, *key)
    if k in _compiled:
        return True
    if k in _failed:
        return False
    if torch.cuda.is_current_stream_capturing():
        return _skip("kernel", "not compiled before capture") is not None
    try:
        fn(*key)
    except Exception:  # noqa: BLE001 - optional kernel
        logger.exception("Ergo draft: %s%s failed to compile", fn.__name__, key)
        _failed.add(k)
        return False
    _compiled.add(k)
    return True


def _pick(v, n):
    if isinstance(v, list):
        for hi, val in v:
            if n <= hi:
                return val
        return v[-1][1]
    return v


def _linear_ok(lin, shape):
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    w = getattr(lin, "weight", None)
    return (w is not None and tuple(w.shape) == shape and w.dtype == torch.bfloat16 and _plain(w)
            and getattr(lin, "bias", None) is None and isinstance(lin.quant_method, UnquantizedLinearMethod))  # fmt: skip


class Proj:
    def __init__(self, model):
        from sgl_nvidia_mega.ergo.dchain import fc1, gemm, qkv

        from sglang.srt.layers.activation import SiluAndMul
        from sglang.srt.models.dflash import DFlashAttention, DFlashMLP

        self.qkv_mod, self.gemm_mod, self.fc1_mod = qkv, gemm, fc1
        self.ok = True
        for layer in model.layers:
            a, m = layer.self_attn, layer.mlp
            r = a.rotary_emb
            self.ok &= (
                type(a) is DFlashAttention and type(m) is DFlashMLP and type(m.act_fn) is SiluAndMul
                and _linear_ok(a.qkv_proj, (1280, 8192)) and _linear_ok(a.o_proj, (8192, 1024))
                and _linear_ok(m.gate_up_proj, (4096, 8192)) and _linear_ok(m.down_proj, (8192, 2048))
                and a.use_table_qk_norm_rope and a.v_scale is None and a.attention_sink_bias is None
                and a.save_kv_cache and type(r).__name__ == "RotaryEmbedding"
                and r.cos_sin_cache.dtype in (torch.float32, torch.bfloat16)
                and r.cos_sin_cache.shape[1] == 128 and _plain(r.cos_sin_cache)
                and a.q_norm.variance_epsilon == a.k_norm.variance_epsilon
            )  # fmt: skip
        if not self.ok:
            logger.warning("Ergo draft: unsupported projections, keeping stock")
            return
        for layer in model.layers:
            a = layer.self_attn
            a._d_qn, a._d_kn = (
                a.q_norm.weight.data.float(),
                a.k_norm.weight.data.float(),
            )
        self.ok = self._check(model.layers[0])

    def _gemm(self, x, w, early=None, split=0, swiglu=False):
        if x.dtype != torch.bfloat16 or not _plain(x):
            return _skip("gemm", "input", x)
        n, k = w.shape
        early, split = _pick(early, x.shape[0]), _pick(split, x.shape[0])
        if swiglu and x.shape[0] <= self.fc1_mod.MMA_SYNC_ROWS and not split:
            if not _ready(self.fc1_mod.compile_fc1, 8 if x.shape[0] <= 8 else 16, n, k):
                return None
            return self.fc1_mod.fc1(x, w.data, x.new_empty((x.shape[0], n // 2)))
        cfg = self.gemm_mod.default_cfg(x.shape[0], n)
        if split:
            cfg = (cfg[0], split, cfg[2])
        if not _ready(self.gemm_mod.compile_gemm, cfg, n, k, early, 99, swiglu):
            return None
        out = x.new_empty((x.shape[0], n // 2 if swiglu else n))
        return self.gemm_mod.gemm(x, w.data, out, cfg=cfg, early=early, swiglu=swiglu)

    def _qkv(self, a, x, pos, loc, kc, vc, split=0):
        cs = a.rotary_emb.cos_sin_cache
        cfg = self.qkv_mod.default_cfg(x.shape[0])
        split = _pick(split, x.shape[0])
        if split:
            cfg = (cfg[0], split, self.qkv_mod._stage_capacity(cfg[0], split))
        if not _ready(
            self.qkv_mod.compile_qkv,
            cfg,
            8192,
            False,
            True,
            True,
            True,
            cs.dtype == torch.bfloat16,
        ):
            return None
        return self.qkv_mod.fused_qkv(x, a.qkv_proj.weight.data, a._d_qn, a._d_kn, pos, cs, loc, kc, vc,
                                      x.new_empty((x.shape[0], 1024)), float(a.q_norm.variance_epsilon), cfg=cfg)  # fmt: skip

    def _check(self, layer):
        from sglang.kernels.ops.attention.table_qk_norm_rope import table_qk_norm_rope_

        a, m = layer.self_attn, layer.mlp
        dev = a._d_qn.device
        g = torch.Generator(device=dev).manual_seed(3)
        rel = lambda u, v: float(
            (u.float() - v.float()).norm() / v.float().norm().clamp_min(1e-30)
        )  # noqa: E731
        worst = 0.0
        for rows in (7, 14, 112):
            x = torch.randn(rows, 8192, device=dev, generator=g).bfloat16()
            pos = torch.randint(
                0,
                min(100000, a.rotary_emb.cos_sin_cache.shape[0]),
                (rows,),
                device=dev,
                generator=g,
            )
            loc = torch.arange(rows, device=dev)
            kc, vc = x.new_zeros((rows, 128)), x.new_zeros((rows, 128))
            q = self._qkv(a, x, pos, loc, kc, vc)
            if q is None:
                return False
            ref = torch.nn.functional.linear(x, a.qkv_proj.weight)
            table_qk_norm_rope_(ref, pos, a.q_norm.weight, a.k_norm.weight, a.rotary_emb.cos_sin_cache,
                                8, 1, 128, a.q_norm.variance_epsilon)  # fmt: skip
            up = self._gemm(x, m.gate_up_proj.weight, swiglu=True)
            up_ref = m.act_fn(torch.nn.functional.linear(x, m.gate_up_proj.weight))
            dn = self._gemm(up_ref, m.down_proj.weight)
            if up is None or dn is None:
                return False
            dn_ref = torch.nn.functional.linear(up_ref, m.down_proj.weight)
            errs = [rel(q, ref[:, :1024]), rel(kc, ref[:, 1024:1152]), rel(vc, ref[:, 1152:]),
                    rel(up, up_ref), rel(dn, dn_ref)]  # fmt: skip
            worst = max(worst, *(e if e == e else 1.0 for e in errs))
        ok = worst < 1e-2
        logger.info(
            "Ergo draft: projections %s (max rel %.1e)",
            "on" if ok else "self-check failed, off",
            worst,
        )
        return ok

    def attention(self, cfg, a, pos, x, fb):
        """o_proj's partial, or None."""
        on, rows = cfg["on"], x.shape[0]
        q = None
        if "qkv" in on and cfg["qkv_min"] <= rows <= cfg["qkv_max"]:
            q = self._fused_qkv(a, pos, x, fb, cfg["qkv_split"])
        use_o = "o" in on and cfg["o_min"] <= rows <= cfg["o_max"]
        if q is None and not use_o:
            return None
        if q is None:
            from sglang.kernels.ops.attention.table_qk_norm_rope import (
                table_qk_norm_rope_,
            )

            qkv, _ = a.qkv_proj(x)
            q = qkv.new_empty((rows, 1024))
            table_qk_norm_rope_(qkv, pos, a.q_norm.weight, a.k_norm.weight, a.rotary_emb.cos_sin_cache,
                                8, 1, 128, a.q_norm.variance_epsilon, kv_out=None, q_out=q)  # fmt: skip
            out = a.attn(q, qkv[:, 1024:1152], qkv[:, 1152:], fb)
        else:
            out = a.attn(q, None, None, fb, save_kv_cache=False)
        y = (
            self._gemm(out, a.o_proj.weight, cfg["o_early"], cfg["o_split"])
            if use_o
            else None
        )
        if y is None:
            return a.o_proj(out, skip_all_reduce=True)[0]
        return y

    def _fused_qkv(self, a, pos, x, fb, split=0):
        from sglang.srt.layers.attention.trtllm_mha_backend import TRTLLMHAAttnBackend
        from sglang.srt.mem_cache.memory_pool import KVWriteLoc, window_write_locs
        from sglang.srt.model_executor.forward_context import get_attn_backend

        be = get_attn_backend()
        rows = x.shape[0]
        if (
            type(be) is not TRTLLMHAAttnBackend
            or be._draft_kv_ring is not None
            or fb.out_cache_loc is None
        ):
            return _skip("qkv", "backend")
        layer = be.kv_layers.read(a.attn.layer_id)
        kc, vc = layer.kv()
        if kc.dtype != torch.bfloat16 or vc.dtype != torch.bfloat16 or not (_plain(kc) and _plain(vc)) \
                or tuple(kc.shape[1:]) != (1, 128) or kc.shape != vc.shape:  # fmt: skip
            return _skip("qkv", "cache", kc)
        # The ids the backend's own store would use.
        loc = fb.out_cache_loc
        if not layer.plain:
            loc = layer._write_loc(
                a.attn,
                KVWriteLoc.for_batch(
                    fb,
                    window_locs=window_write_locs(
                        be.runner_ids, be.forward_metadata.swa_out_cache_loc
                    ),
                ),
            ).loc
        elif be._swa_kv_pool is not None:
            return _skip("qkv", "pool")
        for t in (loc, pos):
            if t.dtype != torch.int64 or t.shape != (rows,) or not t.is_contiguous():
                return _skip("qkv", "index", t)
        if x.dtype != torch.bfloat16 or not _plain(x):
            return _skip("qkv", "input", x)
        return self._qkv(a, x, pos, loc, kc.view(-1, 128), vc.view(-1, 128), split)

    def mlp(self, cfg, m, x):
        """down_proj's partial, or None."""
        on, rows = cfg["on"], x.shape[0]
        use_up = "up" in on and cfg["up_min"] <= rows <= cfg["up_max"]
        use_dn = "down" in on and cfg["down_min"] <= rows <= cfg["down_max"]
        if not (use_up or use_dn):
            return None
        h = (
            self._gemm(x, m.gate_up_proj.weight, cfg["up_early"], cfg["up_split"], True)
            if use_up
            else None
        )
        if h is None:
            h = m.act_fn(m.gate_up_proj(x)[0])
        y = (
            self._gemm(h, m.down_proj.weight, cfg["down_early"], cfg["down_split"])
            if use_dn
            else None
        )
        if y is None:
            return m.down_proj(h, skip_all_reduce=True)[0]
        return y
