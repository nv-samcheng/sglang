# SPDX-License-Identifier: Apache-2.0
"""Row-sharded (sequence-parallel) Ergo target verify on TP8 / EP8 with fused boundaries.

With SGLANG_OPT_ERGO_SP_VERIFY_MIN_TOKENS > 0, decode and target-verify passes of at least that many tokens keep
the FP32 residual stream and the norms of each token on one rank only. Rank r owns rows [r * R, (r + 1) * R) with
R = ceil(T / 8), the slice it already routes for MegaMoE. Per layer:

    wo partial [T, H] -> reduce-scatter + attention boundary (+ gather for the shared expert)
    -> router and MegaMoE on this rank's rows (rank-local output), shared expert beside MegaMoE (or the router)
    -> (reduce-scatter +) MoE boundary + all-gather -> next wqkv [T, H]

One all-gather at the end returns every token's hidden states and aux captures.

Arithmetic: partials are summed in FP32 in rank order and rounded once to BF16; the boundary math is that of
`epilogue/ergo_norm.cuh`; gathers are plain stores.

SGLANG_OPT_ERGO_SP_VERIFY_SHARED = G (8, 4, 2, 1): the shared expert is split over groups of G ranks. G = 8 reuses
the TP shards. A smaller G keeps 1/G of the weights on each rank (views of the full copies when
SGLANG_ERGO_SP_REPLICATED_SHARED is on) and applies from SGLANG_OPT_ERGO_SP_VERIFY_SHARED_MIN_TOKENS tokens up.
"""

from __future__ import annotations

import inspect
import json
import logging
import os
from contextlib import contextmanager

import torch
import torch.nn.functional as F

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.activation.activation import relu2

try:  # Optional adapter for attention DP (MegaMoE across several attention-TP groups).
    from sglang.srt.layers.communication import ergo_sp_verify_dp as _dp
except ImportError:
    _dp = None

try:  # Optional channel-split experts in place of MegaMoE.
    from sglang.srt.layers.moe import ergo_split_experts as _spx
except ImportError:
    _spx = None

logger = logging.getLogger(__name__)

W, H = 8, 8192
ROW = H * 2
_ENV = "SGLANG_OPT_ERGO_SP_VERIFY_"


def _int(name, default):
    return int(os.environ.get(_ENV + name, "") or default)


MIN_TOKENS = _int("MIN_TOKENS", 0)
MAX_TOKENS = _int("MAX_TOKENS", 0)
SHARED = _int("SHARED", 8)
SHARED_MIN_TOKENS = _int("SHARED_MIN_TOKENS", 0)

# Tuning knobs (SGLANG_OPT_ERGO_SP_VERIFY_CFG, a JSON object). Defaults marked auto follow the row count per rank.
#   over     2: run the shared expert beside MegaMoE with DeepGEMM's BF16 GEMM on the SMs MegaMoE leaves free;
#            0: before MegaMoE. -1 (auto): 2 for 6 to 128 rows per rank.
#   sms, gsms  SMs of MegaMoE / of the shared expert under `over` (0: auto)
#   fork     under `over`, start the shared branch after routing (1) or before it (0); -1: auto
#   pre      CTAs of the side-stream reduce + shared norm (0: off, -1: auto)
#   c, c2    CTAs per row of the attention / MoE boundary (0: auto)
#   bar      2 closes a gather in a trailing one-CTA kernel, 1 inside the boundary kernel
#   early    start routing before that barrier
#   split    without `over`, push the shared partials beside MegaMoE (ctas, delay in us)
#   gemv     largest row count per rank for the GEMV router, above it the BF16 -> FP32 GEMM; tm: token-major GEMV
#   fgate    fused top-k + pre-dispatch up to 128 rows per rank
#   aux      store aux captures into the output gather buffer as they are produced
#   moe      small-M flags of rank-local MegaMoE launches above 16 rows (-1: auto, -2: the server's)
#   mask     give padded graph rows no routes
#   fp32red  FP32 split-K partials in cuBLAS for G < 8 without `over`
DEFAULT = dict(g=0, c=0, c2=0, bar=2, flags=0, split=1, ctas=0, delay=20, side=1, early=1, mask=0, aux=1,
               gout=32, gemv=8, tm=1, fgate=1, moe=-1, sms=0, over=-1, gsms=0, pre=-1, fork=-1, nact=0,
               fp32red=1, mid=1)
_USER = json.loads(os.environ.get(_ENV + "CFG", "") or "{}")
if set(_USER) - set(DEFAULT):
    raise ValueError(f"{_ENV}CFG: unknown keys {sorted(set(_USER) - set(DEFAULT))}")
DEFAULT.update(_USER)

# Set by a diagnostic harness only: an object with `configs()` and `active()`.
DIAG = None
_state = None


@cache_once
def _mod():
    ns = "host::distributed::push::ergo_sp_"
    return load_jit(
        "ergo_sp_verify",
        cuda_files=["distributed/fused_all_reduce/push/ergo_sp.cuh"],
        cuda_wrappers=[(n, ns + n) for n in ("push", "boundary", "gather", "fence", "prenorm", "relu2")],
    )


def requested():
    return MIN_TOKENS > 0


def _all_cfgs():
    return [DEFAULT] + (DIAG.configs() if DIAG is not None else [])


def _groups():
    gs = {SHARED} | {c.get("g") or W for c in _all_cfgs()}
    if not gs <= {1, 2, 4, 8}:
        raise ValueError(f"{_ENV}SHARED must be 1, 2, 4 or 8")
    return gs


def _resolve(cfg, n):
    cfg = {**DEFAULT, **cfg}
    R = -(-n // W)
    if not cfg["g"]:
        cfg["g"] = SHARED if n >= SHARED_MIN_TOKENS else W
    if cfg["over"] < 0:
        cfg["over"] = 2 if 6 <= R <= 128 else 0
    over = cfg["over"]
    if over:
        total = getattr(_state, "total_sms", 152)
        if not cfg["sms"]:
            if cfg["g"] < W:
                cfg["sms"] = 136
            else:
                cfg["sms"] = 140 if R <= 16 else 136 if R <= 64 else 132
            cfg["sms"] -= 152 - total
        if not cfg["gsms"]:
            cfg["gsms"] = total - cfg["sms"]
        if cfg["fork"] < 0:
            cfg["fork"] = 1 if cfg["g"] == W and 36 <= R <= 64 else 0
    if cfg["pre"] < 0:
        cfg["pre"] = min(16 if R > 64 else 12, cfg["gsms"]) if over else 0
    if not cfg["ctas"]:
        cfg["ctas"] = 8 if over else 2
    if not cfg["c"]:
        cfg["c"] = 4 if R < (72 if over else 40) else 2
    if not cfg["c2"]:
        cfg["c2"] = cfg["c"]
    return cfg


def config(fb, n):
    """The settings for this pass, or None for the replicated path. The same on every rank."""
    st = _state
    if st is None or not (fb.forward_mode.is_decode() or fb.forward_mode.is_target_verify()):
        return None
    if DIAG is not None:
        cfg = DIAG.active()
        if cfg is None:
            return None
    else:
        if n < MIN_TOKENS:
            return None
        cfg = {}
    if n == 0 or n > st.max_tokens or (_dp is not None and not _dp.agrees(fb, n)):
        return None
    return _resolve(cfg, n)


class _State:
    def __init__(self, max_tokens, n_aux=6):
        from sglang.kernels.ops.communication.all_reduce import Communicator, PullPlane, PushPlane
        from sglang.srt.distributed.device_communicators.symm_workspace import SymmetricBuffer
        from sglang.srt.runtime_context import get_parallel

        grp = get_parallel().attn_tp_group
        self.rank, self.grp = grp.rank_in_group, grp
        self.max_tokens = -(-max_tokens // W) * W
        slot = (self.max_tokens // W) * ROW
        push_b = 2 * W * slot
        self.region = self.max_tokens * ROW
        self.n_aux = n_aux
        # two alternating layer buffers, then the hidden and aux outputs
        pull_b = self.region * (3 + n_aux)
        nsem = 256
        self.nbytes = push_b + pull_b + nsem * 128
        self.buf = SymmetricBuffer(grp.cpu_group, grp.device, self.nbytes)
        mc = self.buf.multicast_ptr
        if not mc:
            raise RuntimeError(f"{_ENV}MIN_TOKENS needs a multicast mapping on the TP group")
        s = self.buf.slabs
        self.epoch = torch.zeros(1, dtype=torch.int64, device=grp.device)
        self.arrive = torch.zeros(32, dtype=torch.int32, device=grp.device)
        push = PushPlane(self.rank, W, workspaces=[x[:push_b].view(2 * W, slot) for x in s],
                         counter=self.epoch, default_blocks=152, mc_workspace=mc)
        pull = PullPlane(self.rank, W, workspaces=[x[push_b:push_b + pull_b] for x in s],
                         semaphores=[x[push_b + pull_b:].view(nsem, 128) for x in s],
                         mc_workspace=mc + push_b, mc_semaphore=mc + push_b + pull_b, default_blocks=nsem)
        self.comm = Communicator(push=push, pull=pull)
        self.pull = s[self.rank][push_b:push_b + pull_b].view(torch.bfloat16)
        self.side = torch.cuda.Stream(device=grp.device)
        self.side2 = torch.cuda.Stream(device=grp.device)
        self.mod = _mod()

    def view(self, off, rows, width=H):
        o = off // 2
        return self.pull[o:o + rows * width].view(rows, width)


@torch.no_grad()
def _build_weights(ff, groups):
    """This rank's 1/g of the shared expert for every g in use."""
    from sglang.srt.runtime_context import get_parallel

    grp = get_parallel().attn_tp_group
    ff.spv_w = {W: (ff.shared_up_proj.weight.data, ff.shared_down_proj.weight.data)}
    wide = [k for k in groups if k < W]
    if not wide:
        return
    shared = getattr(ff, "sp_replicated_shared", False)
    if shared:
        up, down = ff.shared_up_full, ff.shared_down_full
    else:
        up = grp.all_gather(ff.shared_up_proj.weight.data.contiguous(), dim=0)
        down = grp.all_gather(ff.shared_down_proj.weight.data.contiguous(), dim=1)
    for k in wide:
        m = up.shape[0] // k
        j = grp.rank_in_group % k
        u, d = up[j * m:(j + 1) * m], down[:, j * m:(j + 1) * m]
        if not shared:
            u, d = u.clone(), d.clone(memory_format=torch.contiguous_format)
        ff.spv_w[k] = (u, d)


def _check_supported(model, E):
    from sglang.kernels.arch import current_arch
    from sglang.srt.layers.dp_attention import is_dp_attention_enabled, require_gathered_buffer
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    from sglang.srt.runtime_context import get_parallel

    p = get_parallel()
    moe = [l.feed_forward for l in model.layers if isinstance(l.feed_forward, E.ErgoMoEFeedForward)]
    dense = [l.feed_forward for l in model.layers if not isinstance(l.feed_forward, E.ErgoMoEFeedForward)]
    need = {
        "TP8 / EP8 without attention DP": p.tp_size == p.attn_tp_size == p.moe_ep_size == W
        and not is_dp_attention_enabled(),
        "--disable-attn-tp-gather": not require_gathered_buffer(),
        "an SM90+ GPU": current_arch().is_sm_at_least(9),
        "hidden size 8192 in BF16": model.config.hidden_size == H and model.compute_dtype == torch.bfloat16,
        "DeepGEMM MegaMoE": bool(moe) and all(f.use_mega_moe and not f.allreduce_ep for f in moe),
        "--enable-shared-experts-attn-tp": all(f.shard_shared_expert for f in moe),
        "BF16 shared experts": all(isinstance(f.shared_down_proj.quant_method, UnquantizedLinearMethod)
                                   and f.shared_up_proj.weight.dtype == torch.bfloat16 for f in moe),
        "ungated dense blocks": not any(f._gated for f in dense),
    }
    if _dp is not None:
        need = _dp.relax(need, W)
    missing = [k for k, ok in need.items() if not ok]
    if missing:
        raise ValueError(f"{_ENV}MIN_TOKENS needs " + ", ".join(missing))
    return moe


def _auto_max_tokens():
    from sglang.srt.runtime_context import get_exec, get_schedule, get_spec

    gc = get_exec().graph.cuda_graph_config
    dec = gc.decode if gc is not None else None
    bs = max([(dec.max_bs or 0) if dec else 0, get_schedule().max_running_requests or 0]
             + list((dec.bs or []) if dec else []))
    return min(max(bs * (get_spec().speculative_num_draft_tokens or 1), 256), 2048)


def _tuned_local_moe():
    """Whether the DeepGEMM header in use tunes the small-M kernel for rank-local output."""
    import deep_gemm

    path = os.path.join(os.path.dirname(deep_gemm.__file__), "include/deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh")
    try:
        with open(path) as f:
            return "kErgoTP8Local" in f.read()
    except OSError:
        return False


def setup(model):
    """Collective over the TP group; runs after loading and before the KV cache is sized."""
    global _state
    if not requested() or _state is not None:
        return
    from sglang.srt.layers.moe import ergo_mega_moe as mm
    from sglang.srt.models import ergo as E

    moe = _check_supported(model, E)
    st = _State(MAX_TOKENS or _auto_max_tokens())
    gs = _groups()
    for ff in moe:
        _build_weights(ff, gs)
    st.view_kw = "global_view" in inspect.signature(mm._route_into_buffer).parameters
    st.phys_kw = "phys_ids" in inspect.signature(mm._try_fused_gate_dispatch).parameters
    st.mid = "tp8_side_route" in inspect.signature(E._up_relu2).parameters
    st.small_flags = mm._SMALL_M_FLAGS
    st.small_rows = mm._SMALL_M_MAX_ROWS
    st.tuned = _tuned_local_moe()
    st.dp_keep = _dp is not None and _dp.keep_moe_flags()
    st.dg_ok = True
    st.total_sms = torch.cuda.get_device_properties(st.grp.device).multi_processor_count
    _state = st
    if _int("SELFTEST", 1):
        _selftest(model, moe[0], gs)
    st.replicas = getattr(moe[0], "replica_plan", None) is not None
    if any(c.get("over", DEFAULT["over"]) for c in _all_cfgs()):
        if DEFAULT["over"] < 0 and DIAG is None and st.total_sms < 148:
            st.dg_ok = False  # the split was tuned on 152 SMs
        else:
            _probe_dg(moe[0], moe)
    logger.info("Ergo SP verify on: tokens %d-%d, shared groups %s from %d, %.0f MiB, tuned MegaMoE %s, cfg %s",
                MIN_TOKENS, st.max_tokens, sorted(gs), SHARED_MIN_TOKENS, st.nbytes / 2**20, st.tuned, _USER)


def _boundary(src_mode, gin, c, src, routed, sw, res, bn, blend, nn_, nxt, gout, off, bar, flags=0, aux=(0, 0, 0)):
    st = _state
    out = torch.empty_like(res)
    st.mod.boundary(st.comm, src_mode, gin, c, src, routed, sw, res, bn.weight, blend.branch_coefficient,
                    blend.residual_coefficient, nn_.weight, out, nxt, float(bn.eps), st.arrive, gout, off, bar,
                    flags, *aux)
    return out


def _fence():
    _state.mod.fence(_state.comm, _state.arrive, W)


def _gather(x, off, ctas=32):
    st = _state
    x = x.contiguous()
    st.mod.gather(st.comm, x, st.arrive, W, off, ctas)
    return st.view(off, x.shape[0] * W, x.shape[1])


@contextmanager
def _sms(n):
    if not n:
        yield
        return
    import deep_gemm

    prev = deep_gemm.get_num_sms()
    deep_gemm.set_num_sms(n)
    try:
        yield
    finally:
        deep_gemm.set_num_sms(prev)


@contextmanager
def _cublas(fp32red):
    """cuBLAS with FP32 split-K partials only."""
    mm = torch.backends.cuda.matmul
    prev = mm.allow_bf16_reduced_precision_reduction
    if fp32red:
        mm.allow_bf16_reduced_precision_reduction = False
    try:
        yield
    finally:
        if fp32red:
            mm.allow_bf16_reduced_precision_reduction = prev


def _dg_linear(x, w, sms):
    import deep_gemm

    out = x.new_empty((x.shape[0], w.shape[0]))
    with _sms(sms):
        deep_gemm.bf16_gemm_nt(x, w, out)
    return out


def _probe_dg(ff, moe):
    st = _state

    def probe(up, down):
        x = torch.randn(256, H, device=up.device).to(torch.bfloat16)
        for w in (up, down):
            a, b = _dg_linear(x, w, 16), F.linear(x, w)
            if not float((a.float() - b.float()).norm() / b.float().norm()) < 1e-2:
                raise RuntimeError("DeepGEMM BF16 GEMM mismatch")
            x = a
        torch.cuda.synchronize()

    try:
        for g, (up, down) in list(ff.spv_w.items()):
            if down.is_contiguous():
                probe(up, down)
                continue
            try:
                probe(up, down)
            except Exception as e:  # noqa: BLE001
                logger.warning("Ergo SP verify: copying the strided shared weights of group %d (%s)", g, e)
                for f in moe:
                    u, d = f.spv_w[g]
                    f.spv_w[g] = (u, d.clone(memory_format=torch.contiguous_format))
                probe(*ff.spv_w[g])
    except Exception as e:  # noqa: BLE001
        if DIAG is None:
            raise
        logger.warning("Ergo SP verify: DeepGEMM BF16 GEMM unavailable (%s)", e)
        st.dg_ok = False


def _up(ff, x, cfg, E, dg=0):
    g = cfg["g"]
    if dg:
        a = _dg_linear(x, ff.spv_w[g][0], dg)
        if cfg["nact"]:
            _state.mod.relu2(a, a, dg)
            return a
        return relu2(a, fast_math=False)
    if g == W:
        kw = {"tp8_side_route": True} if _state.mid and cfg["mid"] and cfg["side"] else {}
        return E._up_relu2(ff.shared_up_proj, x, E._UP_RELU2_EARLY_TRIGGER, **kw)
    with _cublas(cfg["fp32red"]):
        return relu2(F.linear(x, ff.spv_w[g][0]), fast_math=False)


def _down(ff, a, cfg, dg=0):
    g = cfg["g"]
    if dg:
        return _dg_linear(a, ff.spv_w[g][1], dg)
    if g == W:
        return ff.shared_down_proj(a, skip_all_reduce=True)[0].contiguous()
    with _cublas(cfg["fp32red"]):
        return F.linear(a, ff.spv_w[g][1])


def _route(ff, buf, x, live, cfg, E, mm, view=None, logits_only=False):
    st = _state
    R = x.shape[0]
    if view is not None:
        # The replica router picks its own front.
        mm._route_into_buffer(ff, buf, x[:R], launch_rows=R, global_view=view)
        return
    if R > cfg["gemv"]:
        # The default BF16 -> FP32 GEMM router in place of the optional GEMV.
        logits_fn = lambda rows: E.linear_bf16_fp32(rows, ff.gate_kernel)
    elif cfg["tm"] and R <= 64 and E._ROUTER_GEMV and tuple(ff.gate_kernel.shape) == (256, H):
        from sgl_nvidia_mega.ergo.router_gemv import token_major_router as tm

        logits_fn = lambda rows: tm(rows, ff.gate_kernel)
    else:
        logits_fn = None
    if logits_only:
        return (logits_fn or ff.compute_router_logits)(x)
    dp = _dp is not None and _dp.active()
    phys = {}
    fused = cfg["fgate"] and R <= 128
    if fused and st.replicas:
        # Outside the balanced range: owner slots, unless this pass records votes.
        fused = st.phys_kw and getattr(ff, "replica_votes", None) is None
        phys = {"phys_ids": ff.replica_prim_phys}
    if fused:
        logits = (logits_fn or ff.compute_router_logits)(x)
        if dp:
            done = mm._try_fused_gate_dispatch(ff, buf, x, logits, R, live)
        elif live is None:
            done = mm._try_fused_gate_dispatch(ff, buf, x, logits, R, **phys)
        else:
            # Hand the gate this rank's bound in place of the pass's.
            router = ff.topk_router
            placement = router.routing_inputs()[1]
            router.routing_inputs = lambda: (live, placement)
            try:
                done = mm._try_fused_gate_dispatch(ff, buf, x, logits, R, **phys)
            finally:
                del router.routing_inputs
        if done:
            return
        logits_fn = lambda rows: logits
    kw = {}
    if live is None:
        kw["launch_rows"] = R
    else:
        kw["num_token_non_padded"] = live
    if logits_fn is None:
        mm._route_into_buffer(ff, buf, x, **kw)
        return
    ff.compute_router_logits = logits_fn
    try:
        mm._route_into_buffer(ff, buf, x, **kw)
    finally:
        del ff.compute_router_logits


def _moe_flags(cfg, R):
    """Small-M flags for a rank-local launch above 16 rows, or None to keep the server's (moe=-2 forces that)."""
    st = _state
    if R <= 16 or not st.small_flags or cfg["moe"] == -2:
        return None
    if cfg["moe"] >= 0:
        return cfg["moe"]
    if getattr(st, "dp_keep", False):
        return None
    if st.tuned:
        return 3 if R <= 96 else 0
    # Untuned, the small-M combine is slower than the default one for rank-local output.
    return 0 if R <= st.small_rows else None


def _launch(ff, buf, y, cfg, mm, flags):
    with _sms(cfg["sms"]):
        if flags is None:
            mm._launch(ff, buf, y, broadcast_y=False)
            return
        a, b = os.environ.get("DG_MEGA_MOE_SMALL_M"), os.environ.get("DG_MEGA_MOE_SMALL_M_MAX_TOKENS")
        os.environ["DG_MEGA_MOE_SMALL_M"], os.environ["DG_MEGA_MOE_SMALL_M_MAX_TOKENS"] = str(flags), "4096"
        try:
            mm._launch(ff, buf, y, broadcast_y=False)
        finally:
            os.environ["DG_MEGA_MOE_SMALL_M"], os.environ["DG_MEGA_MOE_SMALL_M_MAX_TOKENS"] = a, b


@torch.no_grad()
def forward(model, input_ids, positions, fb, cfg):
    from sglang.srt.layers.moe import ergo_mega_moe as mm
    from sglang.srt.models import ergo as E

    st = _state
    n = input_ids.shape[0]
    R = -(-n // W)
    r0 = st.rank * R
    real = min(max(n - r0, 0), R)
    g, c, c2, bar, flags = cfg["g"], cfg["c"], cfg["c2"], cfg["bar"], cfg["flags"]
    layers = model.layers
    nxt_norms = [l.attention_norm for l in layers[1:]] + [model.norm]
    turn = [0]

    def region():
        turn[0] ^= 1
        return turn[0] * st.region

    live = None
    bound = fb.num_token_non_padded
    if _dp is not None and _dp.active():
        live = _dp.live_rows(fb, n)
    elif cfg["mask"] and bound is not None and not getattr(fb, "attn_tp_sequence_sharded", False):
        # Without --attn-tp-gather the count covers every rank's rows.
        live = (bound.reshape(1) - r0).clamp(min=0, max=real)
    elif real < R:
        live = torch.full((1,), real, dtype=torch.int32, device=input_ids.device)

    emb = model.tok_embeddings(input_ids)[r0:r0 + real]
    if real < R:
        res = torch.zeros((R, H), dtype=torch.float32, device=emb.device)
        res[:real] = emb
    else:
        res = emb.float().contiguous()
    x = layers[0].attention_norm(res).to(model.compute_dtype)
    full = _gather(x, region())[:n]

    caps = list(model.aux_capture_layer_ids)
    K = len(caps)
    if K > st.n_aux:
        raise RuntimeError(f"Ergo SP verify holds at most {st.n_aux} aux captures")
    aux_off = 3 * st.region
    fused_aux = bool(cfg["aux"])
    aux = torch.empty((R, K * H), dtype=torch.bfloat16, device=res.device) if K and not fused_aux else None

    main = torch.cuda.current_stream()
    last = len(layers) - 1
    moe_flags = _moe_flags(cfg, R)
    over = cfg["over"] if st.dg_ok else 0
    if over:
        from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode

        if not get_is_capture_mode():
            over = 0  # a CUDA graph schedule; eager passes run the shared expert first
    spx = None
    if _spx is not None and _spx.ENABLED and not st.replicas:
        cfg = dict(cfg)
        spx = _spx.plan(cfg, R)
    gsms = cfg["gsms"]
    if not over and cfg["over"]:
        cfg = {**cfg, "sms": 0, "pre": 0, "ctas": 2}
    pre = cfg["pre"]
    gbase = (st.rank - st.rank % g) * R
    buf = None
    # Routers that balance replicas across ranks read every token's rows and apply the pass's own bound.
    wide = bool(g == W and st.replicas and st.view_kw and n % W == 0
                and max(1, getattr(mm, "_REPLICA_MIN_ROWS", 1)) <= R <= getattr(mm, "_REPLICA_MAX_ROWS", 0))

    if spx is not None and live is not None and live.dtype != torch.int32:
        live = live.to(torch.int32)

    def route(ff):
        if spx is None:
            return _route(ff, buf, x, live, cfg, E, mm, view)

        return _spx.route(ff, x, live, spx, lambda v: _route(ff, buf, v, live, cfg, E, mm, None, True))

    def launch(ff, routed, tile):
        if spx is None:
            _launch(ff, buf, routed, cfg, mm, moe_flags)
        else:
            _spx.run(ff, tile, routed, spx, cfg["sms"])

    def send(sh, sw, eps, delay):
        """Side-stream half of the MoE boundary; returns what `_finish` consumes."""
        if pre:
            out = sh.new_empty((R, H))
            st.mod.prenorm(st.comm, sh, g, sw, out, float(eps), pre)
            return out
        if g > 1:
            st.mod.push(st.comm, sh, g, R, cfg["ctas"], delay)
        return sh

    def finish(sh, routed, sw, res, tail):
        if pre:
            return _boundary(3, 1, c2, sh, routed, sw, res, *tail)
        if g > 1:
            return _boundary(1, g, c2, None, routed, sw, res, *tail)
        return _boundary(2, 1, c2, sh, routed, sw, res, *tail)

    for lid, layer in enumerate(layers):
        ff = layer.feed_forward
        part = layer.attention(full, positions, fb, skip_all_reduce=True).contiguous()
        moe = isinstance(ff, E.ErgoMoEFeedForward)
        gin = g if moe else W
        x = torch.empty((R, H), dtype=torch.bfloat16, device=res.device) if moe else None
        off = region() if gin > 1 else 0
        early = moe and gin > 1 and cfg["early"] and (cfg["side"] or over) and not wide
        res = _boundary(0, W, c, part, None, None, res, layer.post_attention_norm, layer.post_attention_residual,
                        layer.ffn_norm, x, gin, off, 0 if early else bar, flags)
        if gin == 1:
            xs = x
        elif gin < W and flags & 1:
            xs = st.view(off, W * R)[gbase:gbase + g * R]
        else:
            xs = st.view(off, gin * R)
        view = (xs[:n], r0, R) if wide and moe else None
        gout = W if lid < last else 1
        off2 = region() if gout > 1 else 0
        y = torch.empty((R, H), dtype=torch.bfloat16, device=res.device) if gout == 1 else None
        k = caps.index(lid) if lid in caps else -1
        tail = (layer.post_ffn_norm, layer.post_ffn_residual, nxt_norms[lid], y, gout, off2, bar, flags,
                (aux_off, k, K) if k >= 0 and fused_aux else (0, 0, 0))
        if not moe:
            sp = ff.down(E._up_relu2(ff.up, xs[:n]), skip_all_reduce=True)[0].contiguous()
            res = _boundary(0, W, c2, sp, None, None, res, *tail)
        else:
            if buf is None:
                buf = mm.get_ergo_mega_moe_buffer(ff)
            routed = torch.empty_like(x)
            sw = ff.shared_expert_output_norm.scale
            eps = layer.post_ffn_norm.eps
            if over:
                # The shared expert beside MegaMoE, on the SMs MegaMoE leaves free.
                if not cfg["fork"]:
                    st.side2.wait_stream(main)
                tile = route(ff)
                if cfg["fork"]:
                    st.side2.wait_stream(main)
                launch(ff, routed, tile)
                with torch.cuda.stream(st.side2):
                    if early:
                        _fence()
                    sh = send(_down(ff, _up(ff, xs, cfg, E, gsms), cfg, gsms), sw, eps, 0)
                main.wait_stream(st.side2)
                sh.record_stream(main)
                res = finish(sh, routed, sw, res, tail)
            else:
                if cfg["side"]:
                    st.side.wait_stream(main)
                    with torch.cuda.stream(st.side):
                        tile = route(ff)
                    x.record_stream(st.side)
                else:
                    tile = route(ff)
                if early:
                    _fence()
                sh = _down(ff, _up(ff, xs, cfg, E), cfg)
                split = (g > 1 and cfg["split"]) or pre
                if split:
                    st.side2.wait_stream(main)
                    with torch.cuda.stream(st.side2):
                        sent = send(sh, sw, eps, cfg["delay"] * 1000)
                    sh.record_stream(st.side2)
                if cfg["side"]:
                    main.wait_stream(st.side)
                launch(ff, routed, tile)
                if split:
                    main.wait_stream(st.side2)
                    sent.record_stream(main)
                    res = finish(sent, routed, sw, res, tail)
                else:
                    res = _boundary(0 if g > 1 else 2, g, c2, sh, routed, sw, res, *tail)
        full = st.view(off2, n) if gout > 1 else y
        if k >= 0 and not fused_aux:
            aux[:, k * H:(k + 1) * H] = res
    hidden = _gather(full, 2 * st.region, cfg["gout"])[:n]
    packed = None
    if K:
        # With fused aux the barriers of the hidden gather above publish the aux stores.
        packed = (st.view(aux_off, W * R, K * H) if fused_aux else _gather(aux, aux_off, cfg["gout"]))[:n]
    if not torch.cuda.is_current_stream_capturing():
        # Eager callers may keep the outputs past the next pass.
        hidden = hidden.clone()
        packed = packed.clone() if packed is not None else None
    return hidden, packed


@torch.no_grad()
def _selftest(model, ff, gs):
    """Compare the kernel paths in use with the stock Triton norms on random data."""
    from sglang.kernels.ops.layernorm.ergo_norm_residual import (
        ergo_moe_out_norm_residual_norm, ergo_norm_residual_norm)
    from sglang.srt.models import ergo as E

    st = _state
    layer = next(l for l in model.layers if isinstance(l.feed_forward, E.ErgoMoEFeedForward))
    bn, bl, nn_ = layer.post_ffn_norm, layer.post_ffn_residual, layer.attention_norm
    sw = ff.shared_expert_output_norm.scale
    dev = bn.weight.device
    w = (bn.weight, bl.branch_coefficient, bl.residual_coefficient, nn_.weight)

    def rnd(seed, *shape, dt=torch.bfloat16):
        gen = torch.Generator(device=dev).manual_seed(seed)
        return torch.randn(*shape, generator=gen, device=dev).to(dt)

    errs = []

    def err(a, b, tag):
        e = float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-20))
        errs.append((e if e == e else 1e9, tag))

    rmax = st.max_tokens // W
    for R, cut in ((8, 0), (min(48, rmax), 0), (min(21, rmax), 3)):
        n = R * W
        sl = slice(st.rank * R, (st.rank + 1) * R)
        parts = [rnd(100 + i + R, n, H) for i in range(W)]
        parts[0][::3, :64] = 0
        for p in parts:
            p[n - cut:] = 0
        res = rnd(7, n, H, dt=torch.float32)
        routed = rnd(9, n, H)
        mine, lres, lrt = parts[st.rank][:n - cut].contiguous(), res[sl].contiguous(), routed[sl].contiguous()
        tot = sum(p.float() for p in parts).to(torch.bfloat16)
        r1, y1 = ergo_norm_residual_norm(tot, res, *w, eps=bn.eps)
        for c in (2, 4, 8):
            for bar, fl in ((2, 0), (1, 0), (2, 7)):
                tag = f"R{R}-{cut} c{c} bar{bar} f{fl}"
                y = torch.empty_like(lrt)
                o = _boundary(0, W, c, mine, None, None, lres, bn, bl, nn_, y, W, 0, bar, fl)
                err(o, r1[sl], tag)
                err(y, y1[sl], tag)
                err(st.view(0, n), y1, tag)
        for g in sorted(gs | {W}):
            base = st.rank - st.rank % g
            gsl = slice(base * R, (base + g) * R)
            tot = sum(parts[base + i].float() for i in range(g)).to(torch.bfloat16)
            r2, y2 = ergo_moe_out_norm_residual_norm(
                tot, routed, res, shared_norm_weight=sw, branch_norm_weight=w[0], branch_coefficient=w[1],
                residual_coefficient=w[2], next_norm_weight=w[3], eps=bn.eps)
            tag = f"R{R}-{cut} g{g}"
            aux = (3 * st.region, 1, 2)
            if g > 1:
                gp = parts[st.rank][gsl][:min(g * R, n - cut - base * R)].contiguous()
                st.mod.push(st.comm, gp, g, R, 2, 1000)
                o = _boundary(1, g, 2, None, lrt, sw, lres, bn, bl, nn_, None, W, st.region, 2, 0, aux)
                err(o, r2[sl], tag)
                err(st.view(st.region, n)[gsl], y2[gsl], tag)
                _boundary(0, g, 4, gp, lrt, sw, lres, bn, bl, nn_, None, g, 0, 2)
                err(st.view(0, g * R), y2[gsl], tag)
                _boundary(0, g, 4, gp, lrt, sw, lres, bn, bl, nn_, None, g, st.region, 2, 1)
                err(st.view(st.region, n)[gsl], y2[gsl], tag)
            else:
                o = _boundary(2, 1, 4, tot[sl].contiguous(), lrt, sw, lres, bn, bl, nn_, None, W, st.region, 2, 0,
                              aux)
                err(o, r2[sl], tag)
                err(st.view(st.region, n)[gsl], y2[gsl], tag)
            err(st.view(3 * st.region, n, 2 * H)[sl, H:], r2[sl].to(torch.bfloat16), tag + " aux")
            pn = torch.empty_like(lrt)
            st.mod.prenorm(st.comm, gp if g > 1 else tot[sl].contiguous(), g, sw, pn, float(bn.eps), 8)
            o = _boundary(3, 1, 4, pn, lrt, sw, lres, bn, bl, nn_, None, W, 0, 2)
            err(o, r2[sl], tag + " pre")
            err(st.view(0, n)[gsl], y2[gsl], tag + " pre")
        src = parts[1]
        got = _gather(src[sl], 2 * st.region)
        if not torch.equal(got.view(torch.int16), src.view(torch.int16)):
            raise RuntimeError("Ergo SP verify selftest: gather is not bit-exact")
    a = parts[2][:64, :1024].contiguous()
    b = torch.empty_like(a)
    st.mod.relu2(a, b, 8)
    if not torch.equal(b.view(torch.int16), relu2(a, fast_math=False).view(torch.int16)):
        raise RuntimeError("Ergo SP verify selftest: relu2 differs")
    torch.cuda.synchronize()
    errs.sort()
    logger.info("Ergo SP verify selftest rank=%d worst=%s median=%.2e", st.rank, errs[-2:], errs[len(errs) // 2][0])
    if not errs[-1][0] < 2e-3:
        raise RuntimeError(f"Ergo SP verify selftest failed: {errs[-1]}")
