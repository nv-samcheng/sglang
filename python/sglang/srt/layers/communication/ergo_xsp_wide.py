# SPDX-License-Identifier: Apache-2.0
"""Extends ergo_xsp from 512 to 1024 rows (SGLANG_OPT_ERGO_XSP_WIDE=1).

Above 8 MiB (512 rows) stock's all-reduce on TP8 is the multicast 2-shot pull kernel: rank r reduces chunk r with
multimem.ld_reduce. ergo_xsp_wide.cuh issues that instruction for the same chunk from the same rank and keeps
ergo_xsp's Triton-exact boundary arithmetic. Rows up to 512 stay on ergo_xsp unchanged.

wo and the shared expert's down GEMM write their partials straight into the staging buffer. The first pass of each
row count checks that this keeps the bits of the stock call; a GEMM that differs has its partials copied instead.

The first pass of each row count also compares the boundaries with the stock path on raw bits, as ergo_xsp does.
A row count that differs stays on the replicated path.
"""

from __future__ import annotations

import logging

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

logger = logging.getLogger(__name__)

W, H = 8, 8192
ROW = H * 2
LO, HI = 520, 1024
MC = 2  # mode code beside ergo_xsp's FUSED and TRITON
FUSED_SUM, PRE = 1, 2
WO, DOWN = 1, 2
_ENV = "SGLANG_OPT_ERGO_XSP_WIDE"

# Schedule above 512 rows. It replaces ergo_xsp's defaults there and is fixed; other values are reachable only
# through ergo_xsp.DIAG (test harnesses).
BASE = dict(over=2, g=24, pre=16, tile=0, c=2, c2=2, bar=2, early=1, late=1, delay=0)
#   cp, cps  CTAs of the staging copy on the main stream / beside MegaMoE, used where a GEMM cannot write directly
#   dw       GEMMs that write straight into the staging buffer: 1 wo, 2 shared down
WIDE = dict(cp=1024, cps=64, dw=WO | DOWN)

V = None
V_HI = 512  # ergo_xsp's own limit
_orig = {}
_w = None
_dw = 0  # direct writes active in the forward in progress
_rows = 0


class _Wide:
    pass


@cache_once
def _mod():
    ns = "host::distributed::push::ergo_xspw_"
    return load_jit(
        "ergo_xsp_wide",
        cuda_files=["distributed/fused_all_reduce/push/ergo_xsp_wide.cuh"],
        cuda_wrappers=[(n, ns + n) for n in ("bind", "stage", "reduce", "prenorm", "boundary")],
    )


def _resolve(cfg, n):
    own = {k: v for k, v in cfg.items() if k not in WIDE}
    if n <= V_HI:
        return _orig["_resolve"](own, n)
    base = dict(BASE)
    if own.get("over", base["over"]) == 0:
        base.update(g=0, pre=0)
    elif "g" in own and own["g"] != base["g"]:
        base["pre"] = min(own["g"] or 24, 16)
    out = _orig["_resolve"]({**base, **own}, n)
    out.update({k: cfg.get(k, v) for k, v in WIDE.items()})
    out["c"] = out["c2"] = 2
    if out["bar"] not in (1, 2):
        out["bar"] = 2  # the closing barrier also frees the staging buffer
    return out


def _setup(model):
    global _w
    fresh = V._state is None
    _orig["setup"](model)
    st = V._state
    if not fresh or st is None or st.max_tokens <= V_HI:
        return
    from sglang.kernels.ops.communication.all_reduce import Communicator, PullPlane
    from sglang.srt.distributed.device_communicators.symm_workspace import SymmetricBuffer

    w = _Wide()
    w.mod = _mod()
    size, nsem = st.max_tokens * ROW, 8
    w.buf = SymmetricBuffer(st.grp.cpu_group, st.grp.device, size + nsem * 128)
    mc = w.buf.multicast_ptr
    if not mc:
        raise RuntimeError(f"{_ENV} needs a multicast mapping on the attention TP group")
    s = w.buf.slabs
    w.comm = Communicator(pull=PullPlane(st.rank, W, workspaces=[x[:size] for x in s],
                                         semaphores=[x[size:].view(nsem, 128) for x in s],
                                         mc_workspace=mc, mc_semaphore=mc + size, default_blocks=nsem))
    w.mod.bind(w.comm)
    w.stage = s[st.rank][:size].view(torch.bfloat16).view(-1, H)
    w.dw = {}  # n -> GEMMs that keep their bits when writing into the staging buffer
    w.can = WO | DOWN
    for l in model.layers[st.first:]:
        if not _plain(l.attention.wo):
            w.can &= ~WO
        if not _plain(l.feed_forward.shared_down_proj):
            w.can &= ~DOWN
    w.can = (0 if st.total(not w.can & WO) else WO) | (0 if st.total(not w.can & DOWN) else DOWN)
    if w.can & WO:
        for l in model.layers[st.first:]:
            _hook(l.attention.wo)
    _w = w
    logger.info("Ergo exact SP verify wide on: tokens %d-%d", LO, st.max_tokens)


def _stock_mc(n):
    """Whether stock's all-reduce of n rows is the multicast 2-shot pull kernel, eager and captured."""
    from sglang.kernels.ops.communication.all_reduce import AllReduceAlgo
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import CustomAllReduceV2, choose_algo

    st = V._state
    grp, ca = st.grp, getattr(st.grp, "ca_comm", None)
    if not isinstance(ca, CustomAllReduceV2) or ca.disabled or ca.forced_algo is not None:
        return False
    if ca.world_size != W or ca.rank != st.rank or n * ROW > ca._max_pull_size:
        return False
    probe = torch.zeros((n, H), dtype=torch.bfloat16, device=st.dev)
    if grp._can_use_flashinfer_allreduce(probe) or grp._resolve_outplace_all_reduce_method(probe) != "ca":
        return False
    for g in (False, True):
        ch = choose_algo(ca.config, n * ROW, can_use_graph=g)
        if ch is None or ch.algo != AllReduceAlgo.TWO_SHOT_PULL or not ch.use_multicast or ch.use_graph \
                or ch.use_hier or ch.use_ring:
            return False
    return True


def stock_mode(model, fb, n):
    if n <= V_HI:
        return _orig["stock_mode"](model, fb, n)
    if _w is None or n > HI or model._ar_norm_comm(fb, n) is not None \
            or model._shared_split_comm(fb, n) is not None or not _stock_mc(n):
        return None
    return (MC, MC)


# ------------------------------------------------------------------ kernels
def _stage(part, ctas):
    if part.data_ptr() % 32:
        part = part.clone()
    _w.mod.stage(part, ctas)


def _launch(source, src, routed, sw, res, bn, blend, nn_, nxt, off, bar, flags, aux, raw):
    st = V._state
    out = torch.empty_like(res)
    _w.mod.boundary(st.comm, source, 2, src, routed, sw, res, bn.weight, blend.branch_coefficient,
                    blend.residual_coefficient, nn_.weight, out, nxt, raw, float(bn.eps), st.arrive, off, bar,
                    flags, *aux)
    return out


def _boundary(arith, source, c, src, routed, sw, res, bn, blend, nn_, nxt, off, bar, flags=0, aux=(0, 0, 0),
              raw=None):
    if arith != MC:
        return _orig["_boundary"](arith, source, c, src, routed, sw, res, bn, blend, nn_, nxt, off, bar, flags,
                                  aux, raw)
    _stage(src, WIDE["cp"])
    return _launch(FUSED_SUM, None, routed, sw, res, bn, blend, nn_, nxt, off, bar, flags, aux, raw)


def _send(sh, sw, eps, R, cfg, delay, raw=None):
    if cfg["mm"] != MC:
        return _orig["_send"](sh, sw, eps, R, cfg, delay, raw)
    _stage(sh, cfg.get("cps", WIDE["cps"]))
    if not cfg["pre"]:
        return sh
    out = sh.new_empty((R, H))
    _w.mod.prenorm(sw, out, raw, float(eps), cfg["pre"], cfg["flags"])
    return out


def _finish(sent, routed, sw, res, cfg, tail, raw=None):
    if cfg["mm"] != MC:
        return _orig["_finish"](sent, routed, sw, res, cfg, tail, raw)
    if cfg["pre"]:
        return _launch(PRE, sent, routed, sw, res, *tail, raw)
    return _launch(FUSED_SUM, None, routed, sw, res, *tail, raw)


# ------------------------------------------------------------------ direct writes
def _plain(lin):
    """A bias-free BF16 row-parallel linear that can write into caller-owned storage."""
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    w = getattr(lin, "weight", None)
    return (type(getattr(lin, "quant_method", None)) is UnquantizedLinearMethod
            and hasattr(lin.quant_method, "apply_into") and getattr(lin, "bias", None) is None
            and getattr(lin, "input_is_parallel", False) and w is not None and w.dim() == 2
            and w.shape[0] == H and w.dtype == torch.bfloat16)


def _into(lin, x):
    return lin.quant_method.apply_into(lin, x, _w.stage[:x.shape[0]])


def _fits(x):
    return x.dim() == 2 and x.shape[0] == _rows and x.dtype == torch.bfloat16 and x.is_contiguous()


def _check_dw(model, n):
    """Which GEMMs give the bits of the stock call when they write into the staging buffer."""
    st = V._state
    layers = model.layers[st.first:]
    main, side = torch.cuda.current_stream(), st.side2
    bad = torch.zeros(2, dtype=torch.int64, device=st.dev)
    err, words = [0, 0], 0
    # every layer: the comparison stays on the device until the end
    for j, bit in enumerate((WO, DOWN)):
        if not _w.can & bit:
            err[j] = 1
            continue
        try:
            s = main if bit == WO else side
            x = None
            for l in layers:
                lin = l.attention.wo if bit == WO else l.feed_forward.shared_down_proj
                if x is None or x.shape[1] != lin.weight.shape[1]:
                    x = V._rnd(300 + 7 * j + n + 131 * st.rank, n, lin.weight.shape[1])
                ref = lin(x, skip_all_reduce=True)[0]
                _w.stage[:n].zero_()
                s.wait_stream(main)
                with torch.cuda.stream(s):
                    got = _into(lin, x)
                main.wait_stream(s)
                if got.shape != ref.shape or got.dtype != ref.dtype or got.data_ptr() != _w.stage.data_ptr():
                    err[j] = 1
                    break
                bad[j] += (V._iv(ref) != V._iv(got)).sum()
                words += ref.numel()
        except Exception:  # noqa: BLE001
            logger.exception("Ergo exact SP verify wide: direct write failed at %d rows", n)
            err[j] = 1
    V._fence()
    torch.cuda.synchronize()
    bad = [st.total(b + e) for b, e in zip(bad.tolist(), err)]
    words = st.total(words)
    st.report.append(dict(n=n, dw=bad, bad=sum(bad), words=words))
    (logger.warning if any(bad) else logger.info)(
        "Ergo exact SP verify wide direct-write check: %d rows, %d (wo) and %d (shared down) of %d words differ%s",
        n, bad[0], bad[1], words, " -> copied" if any(bad) else "")
    return (0 if bad[0] else WO) | (0 if bad[1] else DOWN)


def _hook(wo):
    inner = wo.forward

    def fwd(x, skip_all_reduce=False, **kw):
        if _dw & WO and skip_all_reduce and not kw and _fits(x):
            return _into(wo, x), None
        return inner(x, skip_all_reduce=skip_all_reduce, **kw)

    wo.forward = fwd


def _down(ff, a, tile):
    if _dw & DOWN and not tile and _fits(a):
        return _into(ff.shared_down_proj, a)
    return _orig["_down"](ff, a, tile)


# ------------------------------------------------------------------ planning
def _plan(model, fb, n, cfg):
    out = _orig["plan"](model, fb, n, cfg)
    if out is None or out["am"] != MC:
        return out
    if out["dw"] and n not in _w.dw:
        if torch.cuda.is_current_stream_capturing():
            return None
        _w.dw[n] = _check_dw(model, n)
    out["dw"] &= _w.dw.get(n, 0)
    return out


def _forward(model, input_ids, positions, fb, cfg):
    global _dw, _rows
    if cfg.get("am") != MC:
        return _orig["forward"](model, input_ids, positions, fb, cfg)
    _dw, _rows = cfg["dw"], input_ids.shape[0]
    try:
        return _orig["forward"](model, input_ids, positions, fb, cfg)
    finally:
        _dw = _rows = 0


def install(mod):
    global V, V_HI
    V, V_HI = mod, mod.HI
    for name, fn in (("_resolve", _resolve), ("setup", _setup), ("stock_mode", stock_mode),
                     ("_boundary", _boundary), ("_send", _send), ("_finish", _finish), ("_down", _down),
                     ("plan", _plan), ("forward", _forward)):
        _orig[name] = getattr(V, name)
        setattr(V, name, fn)
    V.HI = HI
