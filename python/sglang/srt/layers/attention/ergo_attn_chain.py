"""SGLANG_OPT_ERGO_ATTN_CHAIN: TP8 Ergo target-verify kernels from sgl_nvidia_mega.ergo.achain,
adapted from vLLM's Ergo specialized decode (vllm-project/vllm#78632).

The value is "1" (qkv, swa, wo, shared), "all" or a comma list of stages:
  qkv     projection + q/k norm + RoPE + K/V store in one tcgen05 kernel
  swa     cluster-split sliding-window attention
  wo      o-proj GEMM
  shared  shared-expert up (+relu2) and down GEMMs on few SMs, only beside
          TP-sharded experts (SGLANG_OPT_ERGO_TP_EXPERTS)
Each stage covers a row range; any call it does not cover runs the stock path.
"""

import copy
import functools
import json
import logging

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

ALL = ("qkv", "swa", "wo", "shared")


def _parse(s):
    s = s.replace(" ", "")
    if s in ("1", "all"):
        return frozenset(ALL)
    got = frozenset(p for p in s.split(",") if p and p != "0")
    if got - set(ALL):
        raise ValueError(f"SGLANG_OPT_ERGO_ATTN_CHAIN: unknown stages {sorted(got - set(ALL))}")
    return got


def _env(name):
    return getattr(envs, "SGLANG_OPT_ERGO_ATTN_CHAIN" + name).get()


# Module globals are read at every forward, so a capture-time override can switch them.
STAGES = _parse(_env(""))
_cross = None
# The A/B harness installs the hooks with no stage on and switches STAGES per captured graph.
EXPERIMENT = _cross is not None and _cross.ENABLED
ENABLED = bool(STAGES) or EXPERIMENT
QKV_MIN, QKV_MAX = _env("_QKV_MIN_ROWS"), _env("_QKV_MAX_ROWS")
SWA_MIN, SWA_MAX = _env("_SWA_MIN_BS"), _env("_SWA_MAX_BS")
WO_MIN, WO_MAX = _env("_WO_MIN_ROWS"), _env("_WO_MAX_ROWS")
SH_MIN, SH_MAX = _env("_SHARED_MIN_ROWS"), _env("_SHARED_MAX_ROWS")
if (
    envs.SGLANG_OPT_ERGO_TP_EXPERTS_SCHED.get()
    and not envs.SGLANG_OPT_ERGO_ATTN_CHAIN_SHARED_MIN_ROWS.is_set()
):
    # The TP-expert schedule was tuned beside the wide shared split at 1-8 rows.
    SH_MIN = 1
# Kernel knobs for experiments: {"qkv": {...}, "swa": {...}, "wo": {...}, "shared": {...}}.
# A stage's value may also be a list of [max_rows, {...}]; the first fitting entry applies.
KNOBS = json.loads(_env("_KNOBS") or "{}")
# Few CTAs leave SMs to the routing front and the routed experts running beside them.
SHARED_DEFAULT = {"up_split": 4, "dn_split": 1}
# Up to 8 rows the shared expert is on the critical path, so it takes the full split (64 and 128 CTAs).
SHARED_WIDE = {"up_split": 8, "dn_split": 2}
SHARED_WIDE_ROWS = 8

_mods = None
_compiled = set()
_logged = set()
_active = False  # inside a target-verify forward of the Ergo model
_beside = False  # inside a TP-sharded expert block of that forward

def _hit(tag):
    if _cross is not None:
        _cross.hit(tag)


def _load():
    global _mods
    if _mods is None:
        from sgl_nvidia_mega.ergo.achain import qkv, swa, wo

        _mods = (qkv, swa, wo)
    return _mods


def _log(key, msg, *args):
    if key not in _logged:
        _logged.add(key)
        logger.info(msg, *args)


def _skip(stage, why, *ts):
    key = ("skip", stage, why)
    if key not in _logged:
        info = [(tuple(t.shape), tuple(t.stride()), str(t.dtype), t.data_ptr() % 32) for t in ts]
        _log(key, "Ergo attention chain: %s skipped (%s) %s", stage, why, info)
    return None


def _ready(key, build, *args):
    """Compile outside capture only; False when a captured call has no kernel."""
    key = (key, *args)
    if key in _compiled:
        return True
    if torch.cuda.is_current_stream_capturing():
        _log(("miss", key), "Ergo attention chain: %s not compiled before capture, using stock", key)
        return False
    build(*args)
    _compiled.add(key)
    return True


def _plain(t, align=16):
    return t.is_contiguous() and t.data_ptr() % align == 0


def _flat_kv(t):
    return t if t.dim() == 2 and t.shape[1] == 128 and _plain(t, 32) else None


def _bf16_linear(lin, shape):
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    w = getattr(lin, "weight", None)
    return (
        w is not None
        and tuple(w.shape) == shape
        and w.dtype == torch.bfloat16
        and _plain(w)
        and getattr(lin, "bias", None) is None
        and isinstance(lin.quant_method, UnquantizedLinearMethod)
    )


def _wanted(stage):
    return EXPERIMENT or stage in STAGES


def attach(ns):
    """Wrap the entry points of the sglang.srt.models.ergo namespace `ns`."""
    lm, model, attention = ns["ErgoForCausalLM"], ns["ErgoModel"], ns["ErgoAttention"]
    precompile, model_fwd, attn_fwd, up_fwd = (
        lm.precompile_kernels_after_loading, model.forward, attention.forward, ns["_up_relu2"],
    )  # fmt: skip

    @functools.wraps(precompile)
    def precompile_kernels_after_loading(self, *a, **kw):
        out = precompile(self, *a, **kw)
        install(self.model.layers)
        return out

    @functools.wraps(model_fwd)
    def model_forward(self, input_ids, positions, forward_batch, *a, **kw):
        global _active
        _active = bool(STAGES) and forward_batch.forward_mode.is_target_verify()
        try:
            return model_fwd(self, input_ids, positions, forward_batch, *a, **kw)
        finally:
            _active = False

    @functools.wraps(attn_fwd)
    def attn_forward(self, hidden_states, positions, forward_batch, sp=None, skip_all_reduce=False, *a, **kw):
        if _active and sp is None and not a and not kw and ns["_FUSE_QK_NORM_ROPE_KV"]:
            q = qkv(self, hidden_states, positions, forward_batch)
            if q is not None:
                out = self.attn(q, None, None, forward_batch, save_kv_cache=False)
                return self.wo(out, skip_all_reduce=skip_all_reduce)[0]
        return attn_fwd(self, hidden_states, positions, forward_batch, sp, skip_all_reduce, *a, **kw)

    @functools.wraps(up_fwd)
    def up_forward(up_proj, x, *a, **kw):
        if _active:
            out = up_relu2(up_proj, x)
            if out is not None:
                return out
        return up_fwd(up_proj, x, *a, **kw)

    lm.precompile_kernels_after_loading = precompile_kernels_after_loading
    model.forward = model_forward
    attention.forward = attn_forward
    tpx = ns.get("_tpx")
    if _wanted("shared") and tpx is not None and hasattr(tpx, "forward"):
        tpx_fwd = tpx.forward

        @functools.wraps(tpx_fwd)
        def tpx_forward(*a, **kw):
            global _beside
            _beside = _active and "shared" in STAGES
            try:
                return tpx_fwd(*a, **kw)
            finally:
                _beside = False

        tpx.forward = tpx_forward
        ns["_up_relu2"] = up_forward


def install(layers):
    """After loading: mark the layers this module serves and wrap their GEMMs."""
    if torch.cuda.get_device_capability() != (10, 3):
        raise ValueError("SGLANG_OPT_ERGO_ATTN_CHAIN needs SM103")
    n = 0
    for layer in layers:
        attn, ff = layer.attention, layer.feed_forward
        attn.achain = _bf16_linear(attn.wqkv, (1280, 8192)) and all(
            w.dtype == torch.float32 and _plain(w) for w in (attn.q_norm.weight, attn.k_norm.weight)
        )
        if not attn.achain:
            continue
        n += 1
        if _wanted("wo") and _bf16_linear(attn.wo, (8192, 1024)):
            _wrap(attn.wo, "wo")
        up, dn = getattr(ff, "shared_up_proj", None), getattr(ff, "shared_down_proj", None)
        if (
            _wanted("shared")
            and up is not None
            and _bf16_linear(up, (1024, 8192))
            and _bf16_linear(dn, (8192, 1024))
        ):
            up.achain_up = True
            _wrap(dn, "shared")
    if not n:
        raise ValueError("SGLANG_OPT_ERGO_ATTN_CHAIN needs TP8 attention with BF16 projections")
    _load()
    logger.info(
        "Ergo attention chain on %d layers: stages=%s qkv rows %d..%d, swa bs %d..%d, wo rows %d..%d, shared rows %d..%d",
        n, sorted(STAGES), QKV_MIN, QKV_MAX, SWA_MIN, SWA_MAX, WO_MIN, WO_MAX, SH_MIN, SH_MAX,
    )  # fmt: skip


def _wrap(lin, stage):
    base = lin.quant_method
    if getattr(base, "achain", False):
        return
    meth = copy.copy(base)
    stock = base.apply

    def apply(layer, x, bias=None):
        if _active and bias is None and stage in STAGES:
            y = _linear(stage, x, layer.weight)
            if y is not None:
                return y
        return stock(layer, x, bias)

    meth.apply = apply
    meth.achain = True
    lin.quant_method = meth


def _knobs(stage, m, default=None):
    kw = KNOBS.get(stage)
    if isinstance(kw, list):
        kw = next((k for hi, k in kw if m <= hi), None)
    if default is None:
        return kw or {}
    return {**default, **kw} if kw else default


def _shared_knobs(m):
    return _knobs("shared", m, SHARED_WIDE if m <= SHARED_WIDE_ROWS else SHARED_DEFAULT)


def _gemm(x, w, kw, pre="", early=None, relu2=False):
    """Knobs (after `pre`): on, early, split (K splits), stages (pipeline depth)."""
    if not kw.get(pre + "on", True):
        return None
    if x.dim() != 2 or x.dtype != torch.bfloat16 or not _plain(x):
        return _skip("gemm", "input", x)
    mod = _load()[2]
    n, k = w.shape
    cfg = mod.default_cfg(x.shape[0], n)
    if pre + "split" in kw:
        cfg = (cfg[0], kw[pre + "split"], cfg[2])
    early, depth = kw.get(pre + "early", early), kw.get(pre + "stages", 99)
    if not _ready("gemm", mod.compile_gemm, cfg, n, k, early, depth, relu2):
        return None
    return mod.gemm(x, w.data, x.new_empty((x.shape[0], n)), cfg=cfg, early=early, max_stages=depth, relu2=relu2)


def _linear(stage, x, w):
    m = x.shape[0]
    if stage == "wo":
        if not WO_MIN <= m <= WO_MAX:
            return None
        y = _gemm(x, w, _knobs("wo", m))
    else:
        if not (_beside and SH_MIN <= m <= SH_MAX):
            return None
        y = _gemm(x, w, _shared_knobs(m), "dn_", False)
    if y is not None:
        _hit("achain_" + stage)
    return y


def up_relu2(up, x):
    """relu2(up(x)) for the shared expert, or None."""
    m = x.shape[0]
    if not (_beside and getattr(up, "achain_up", False) and SH_MIN <= m <= SH_MAX):
        return None
    y = _gemm(x, up.weight, _shared_knobs(m), "up_", True, True)
    if y is not None:
        _hit("achain_up")
    return y


def _inv_scales(attn, target):
    """1/scale of the FP32 scales the stock store divides by, read once per layer outside capture."""
    sc = getattr(attn, "achain_scales", 0)
    if sc == 0:
        if torch.cuda.is_current_stream_capturing():
            return None
        ks, vs = float(target.k_scale.item()), float(target.v_scale.item())
        sc = attn.achain_scales = (1.0 / ks, 1.0 / vs) if ks > 0 and vs > 0 else None
    return sc


def qkv(attn, x, positions, fb):
    """BF16 Q with K/V stored in the layer's cache, or None."""
    m = x.shape[0]
    if not (_active and "qkv" in STAGES and QKV_MIN <= m <= QKV_MAX and getattr(attn, "achain", False)):
        return None
    w = attn.wqkv.weight
    if x.dtype != torch.bfloat16 or not _plain(x):
        return _skip("qkv", "input", x)
    if positions.dtype != torch.int64 or positions.shape != (m,) or not positions.is_contiguous():
        return _skip("qkv", "positions", positions)
    target = attn._fused_kv_write_target(fb)
    if target is None:
        return _skip("qkv", "no fused store target")
    kc, vc, loc = _flat_kv(target.k_cache), _flat_kv(target.v_cache), target.cache_loc
    if kc is None or vc is None or kc.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
        return _skip("qkv", "cache layout", target.k_cache)
    if loc.dtype != torch.int64 or loc.shape != (m,) or not loc.is_contiguous():
        return _skip("qkv", "cache loc", loc)
    rope = attn.rotary_emb
    cs = None if rope is None else rope.cos_sin_cache
    mod = _load()[0]
    kw = _knobs("qkv", m)
    cfg = tuple(kw["cfg"]) if "cfg" in kw else mod.default_cfg(m)
    if "split" in kw:
        cfg = (cfg[0], kw["split"], mod._stage_capacity(cfg[0], kw["split"]))
    rnd, early = kw.get("rnd", True), kw.get("early", True)
    fp8 = kc.dtype != torch.bfloat16
    ik = iv = 1.0
    if fp8:
        sc = _inv_scales(attn, target)
        if sc is None:
            return _skip("qkv", "kv scale")
        ik, iv = sc
    if not _ready("qkv", mod.compile_qkv, cfg, 8192, fp8, cs is not None, rnd, early):
        return None
    _log(("qkv", m), "Ergo attention chain: qkv rows=%d cfg=%s", m, cfg)
    _hit("achain_qkv")
    return mod.fused_qkv(x, w.data, attn.q_norm.weight.data, attn.k_norm.weight.data, positions, cs, loc,
                         kc, vc, x.new_empty((m, 1024)), attn.q_norm.eps, ik, iv,
                         cfg=cfg, rnd=rnd, early=early)  # fmt: skip


def swa(backend, q, k_raw, v_raw, page_table, layer, scale, out_scale):
    """[tokens, 1024] BF16 sliding-window verify attention, or None."""
    if not (_active and "swa" in STAGES) or layer.sliding_window_size != 511 or backend.is_draft_runner:
        return None
    md = backend.forward_metadata
    lens = md.cache_seqlens_int32
    bs, ql = lens.shape[0], md.max_seq_len_q
    if md.is_ragged_verify or not (SWA_MIN <= bs <= SWA_MAX) or not 1 <= ql <= 10:
        return None
    if bs * ((ql + 1) // 2) > 32:  # one cluster per two query tokens; slower than stock beyond this
        return None
    if q.shape[0] != bs * ql:
        return _skip("swa", "rows", q, lens)
    if layer.tp_q_head_num != 8 or layer.tp_k_head_num != 1 or layer.head_dim != 128 or backend.page_size != 64:
        return _skip("swa", "heads")
    if q.dtype != torch.bfloat16 or k_raw.dtype != torch.bfloat16 or out_scale != 1.0:
        return _skip("swa", "dtype", q, k_raw)
    if k_raw.dim() > 3 or not (k_raw.is_contiguous() and v_raw.is_contiguous()):
        return _skip("swa", "cache layout", k_raw)
    kc, vc = _flat_kv(k_raw.view(-1, 128)), _flat_kv(v_raw.view(-1, 128))
    q2 = q.reshape(bs * ql, 1024)
    if kc is None or vc is None or not _plain(q2, 32):
        return _skip("swa", "alignment", q2, k_raw)
    if page_table.dtype != torch.int32 or page_table.stride(-1) != 1 or lens.dtype != torch.int32 or lens.stride(0) != 1:
        return _skip("swa", "metadata", page_table, lens)
    mod = _load()[1]
    kw = _knobs("swa", bs)
    warps, cluster, trig = kw.get("warps", mod.WARPS), kw.get("cluster", mod.HEADS), kw.get("trig", 1)
    if not _ready("swa", mod.compile_swa, 512, 64, ql, warps, cluster, trig):
        return None
    _log(("swa", bs), "Ergo attention chain: swa bs=%d q_len=%d", bs, ql)
    _hit("achain_swa")
    return mod.swa(q2, kc, vc, page_table[:bs], lens, torch.empty_like(q2), float(scale),
                   warps=warps, cluster=cluster, trig=trig)  # fmt: skip
