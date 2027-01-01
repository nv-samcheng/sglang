# SPDX-License-Identifier: Apache-2.0
"""Fused row-sharded Ergo prefill on TP8 / EP8 (SGLANG_OPT_ERGO_SP_FUSED_MIN_TOKENS).

EXTEND passes of at least that many tokens run their layers on each rank's R = ceil(T / 8) rows, the layout of
`ergo_seq_parallel`, with a schedule chosen by pass size:

* small passes: TP-sharded attention projections with the reduce-scatter and all-gather fused into the boundary
  norms, and the shared expert split over groups of 8, 4 or 2 ranks;
* larger passes (with SGLANG_ERGO_SP_ATTN_PEER_MIN_TOKENS set): attention projections on the full weights with a
  double-buffered head exchange, the replicated shared expert, and one-launch bit-identical boundaries;
* the shared expert runs beside MegaMoE on the SMs MegaMoE leaves free, or before it with routing alongside;
* inside breakable prefill graphs the QK norm, RoPE and KV store are one launch that skips padded rows.

Arithmetic: cross-rank sums accumulate in FP32 and round once to BF16; routed + shared is an explicit FP32 add;
cuBLAS keeps FP32 split-K partials; gathers and exchanges are plain copies. Attention and routing take the stock
calls, so context kernels and expert remapping apply unchanged.
"""

from __future__ import annotations

import functools
import json
import logging
import os
import sys
from contextlib import contextmanager

import torch
import torch.nn.functional as F

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.activation.activation import relu2

logger = logging.getLogger(__name__)

W, H = 8, 8192
ROW = H * 2
_ENV = "SGLANG_OPT_ERGO_SP_FUSED_"


def _int(name, default):
    return int(os.environ.get(_ENV + name, "") or default)


MIN_TOKENS = _int("MIN_TOKENS", 0)
MAX_TOKENS = _int("MAX_TOKENS", 0)
QK_STORE = _int("QK_STORE", 1)
# 1: overlap where the table says so, choosing the split for large passes by whether prefill expert placement is on;
# 2 / 3: the split for checkpoint order / for a balanced placement; 0: serial everywhere.
OVERLAP = _int("OVERLAP", 1)
TILES = _int("TILES", 1)
DIRECT = _int("DIRECT_BF16", 1)
_USER = json.loads(os.environ.get(_ENV + "CFG", "") or "{}")

# peer: full-weight attention projections; g: ranks per copy of the shared expert; sms: MegaMoE SMs when the shared
# expert runs beside it (0: before it); pre: CTAs of the side-stream reduce + norm; tile: MegaMoE BLOCK_M;
# c: CTAs per row of the fused boundary; vn: bit-identical one-launch local boundaries.
DEFAULT = dict(peer=0, g=1, sms=0, pre=0, tile=0, c=2, vn=1)
_TILE = {96: "2,96,24,128,2"}
# From here up stock runs the replicated shared expert, so a split would add a rounding inside its K.
_SPLIT_LIMIT = 2048
# Rows per rank the one-launch boundaries were validated for.
_VN_ROWS = (129, 2048)


def _validate(cfg):
    bad = set(cfg) - set(DEFAULT)
    if bad:
        raise ValueError(f"{_ENV}CFG: unknown keys {sorted(bad)}")
    c = {**DEFAULT, **cfg}
    if (c["g"] not in (1, 2, 4, 8) or c["c"] not in (2, 4, 8) or (c["tile"] and c["tile"] not in _TILE)
            or (c["sms"] and (c["sms"] % 2 or not 64 <= c["sms"] <= 144)) or c["pre"] < 0):
        raise ValueError(f"{_ENV}CFG: invalid settings {cfg}")


_validate(_USER)

# (largest pass in tokens, settings), measured on GB300 TP8.
_SMALL = [
    (256, dict(g=8, sms=136, pre=16)),
    (576, dict(g=4, sms=136, pre=16)),
    (640, dict(g=4, sms=136, pre=16, tile=96)),
    (1024, dict(g=2, sms=136, pre=16, tile=96)),
]
# Above ~2.5K tokens the best split moves with MegaMoE's duration, and one notch too few SMs for the shared expert
# costs more than the overlap saves. The middle bands take the split that holds with and without balanced experts.
_MID = _SMALL[:3] + [
    (896, dict(g=2, sms=136, pre=16, tile=96)),
    (1280, dict(peer=1, g=2, sms=128, pre=16, tile=96)),
    (1800, dict(peer=1, g=1, sms=128, tile=96)),
    (2304, dict(peer=1, g=1, sms=128)),
    (3584, dict(peer=1, g=1, sms=120)),
    (5632, dict(peer=1, g=1, sms=0)),
    (6144, dict(peer=1, g=1, sms=120)),
]
_PEER = _MID + [(1 << 30, dict(peer=1, g=1, sms=120))]
_PEER_BALANCED = _MID + [
    (10240, dict(peer=1, g=1, sms=0)),
    (1 << 30, dict(peer=1, g=1, sms=112)),
]
_NOPEER = _SMALL + [
    (1800, dict(g=2, sms=128, pre=16, tile=96)),
    (2304, dict(g=1, sms=128)),
    (1 << 30, dict(g=1, sms=0)),
]
_NOPEER_MAX = 6144

# Diagnostic hooks: a callable (n) -> dict of overrides, or None to bypass; and the largest pass it overrides.
DIAG = None
DIAG_COMM = 0
_state = None
_FV = "sglang.srt.model_executor.runner_utils.fused_verify"
_PDO = "sglang.srt.layers.communication.ergo_overlap"


@cache_once
def _mod():
    ns = "host::distributed::push::ergo_spf_"
    return load_jit(
        "ergo_sp_fused",
        cuda_files=["distributed/fused_all_reduce/push/ergo_spf.cuh"],
        cuda_wrappers=[(n, ns + n) for n in ("push", "boundary", "gather", "fence", "prenorm")],
    )


def _pick(table, n, over=None):
    cfg = dict(DEFAULT)
    for hi, c in table:
        if n <= hi:
            cfg.update(c)
            break
    cfg.update(_USER)
    if over:
        cfg.update(over)
    if n >= _SPLIT_LIMIT:
        cfg["g"] = 1
    if not OVERLAP:
        cfg["sms"] = 0
    if not TILES:
        cfg["tile"] = 0
    if not cfg["sms"]:
        cfg["pre"] = 0
    return cfg


def _ranges(table, cap):
    """(first, last) pass size of every table entry up to `cap`."""
    lo = 0
    for hi, _ in table:
        if lo >= cap:
            break
        yield lo + 1, min(hi, cap)
        lo = hi


def _comm_tokens(table, cap):
    """Largest pass that uses the push plane or the gather regions."""
    top = min(DIAG_COMM, cap) if DIAG is not None else 0
    for lo, hi in _ranges(table, cap):
        cfg = _pick(table, lo)
        if not cfg["peer"]:
            top = max(top, hi)
        elif cfg["g"] > 1:
            top = max(top, min(hi, _SPLIT_LIMIT - 1))
    return top


class _State:
    def __init__(self, max_tokens, comm_tokens, n_aux=6):
        from sglang.kernels.ops.communication.all_reduce import Communicator, PullPlane, PushPlane
        from sglang.srt.distributed.device_communicators.symm_workspace import SymmetricBuffer
        from sglang.srt.runtime_context import get_parallel

        grp = get_parallel().attn_tp_group
        self.rank, self.grp = grp.rank_in_group, grp
        self.max_tokens = -(-max_tokens // W) * W
        self.comm_tokens = -(-comm_tokens // W) * W
        slot = max(self.comm_tokens // W, 8) * ROW
        push_b = 2 * W * slot
        self.region = self.comm_tokens * ROW
        self.out_off = 2 * self.region
        self.out_bytes = self.max_tokens * ROW
        self.aux_off = self.out_off + self.out_bytes
        self.n_aux = n_aux
        pull_b = self.aux_off + self.region * n_aux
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
        self.dg_ok = False
        self.cache = {}
        self.slots = None
        self.qk_ok = {}

    def view(self, off, rows, width=H):
        o = off // 2
        return self.pull[o:o + rows * width].view(rows, width)


class _Xchg:
    """The head exchange of ergo_sp_exchange on two receive buffers. Consecutive exchanges alternate, so the exit
    barrier of one proves that every rank has consumed the previous contents of the other."""

    def __init__(self, base, grp):
        import triton

        from sglang.kernels.ops.layernorm.ergo_spf_norm import Launcher
        from sglang.srt.layers.communication.ergo_sp_exchange import ErgoSPExchange, _exchange

        self.k = {q: Launcher(_exchange, dict(WORDS=w // 2, WORLD=W, QKV=q, BLOCK=triton.next_power_of_2(w // 2)))
                  for w, q in ((1280, True), (1024, False))}
        self.bufs = [base, ErgoSPExchange(grp.cpu_group, grp.device, base.max_rows * W)]
        self.i = 0

    def start(self):
        # The private buffer first: a stock exchange may have left readers on the shared one.
        self.i = 0

    def _push(self, x, rows, tokens, qkv):
        self.i ^= 1
        b = self.bufs[self.i]
        self.k[qkv](rows * W, x.view(torch.int32), b.ptrs, b.rank, rows, tokens)
        b.handle.barrier(channel=0)
        return b.storage

    def qkv(self, x, n):
        return self._push(x, x.shape[0], n, True)[:n * 1280].view(n, 1280)

    def wo(self, x, n, rows):
        return self._push(x, rows, n, False)[:rows * H].view(rows, H)

    def check(self, grp, fast):
        if not fast:
            for k in self.k.values():
                k.disable()
        if any(grp.all_gather_object(self.selftest())):
            raise RuntimeError("Ergo fused SP prefill selftest: head exchange differs from the stock one")

    @torch.no_grad()
    def selftest(self):
        """Whether both buffers carry what the stock exchange carries. Collective."""
        base = self.bufs[0]
        gen = torch.Generator(device=base.storage.device).manual_seed(base.rank)
        bad = 0
        for n in (min(1000, base.max_rows * W), min(2048, base.max_rows * W)):
            R = -(-n // W)
            x = torch.randn(R, 10240, device=base.storage.device, generator=gen).to(torch.bfloat16)
            o = torch.randn(n, 1024, device=base.storage.device, generator=gen).to(torch.bfloat16)
            q0, w0 = base.qkv(x, n).clone(), base.wo(o, n).clone()
            for i in (0, 1):
                self.i = i
                bad += _words(self.qkv(x, n), q0) + _words(self.wo(o, n, R), w0)
        torch.cuda.synchronize()
        return bad


def _unsupported(model, E):
    from sglang.kernels.arch import current_arch
    from sglang.srt.layers.dp_attention import is_dp_attention_enabled, require_gathered_buffer
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    from sglang.srt.runtime_context import get_parallel

    p = get_parallel()
    moe = [l.feed_forward for l in model.layers if isinstance(l.feed_forward, E.ErgoMoEFeedForward)]
    dense = [i for i, l in enumerate(model.layers) if not isinstance(l.feed_forward, E.ErgoMoEFeedForward)]
    need = {
        "TP8 / EP8 without attention DP": p.tp_size == p.attn_tp_size == p.moe_ep_size == W
        and not is_dp_attention_enabled(),
        "--disable-attn-tp-gather": not require_gathered_buffer(),
        "an SM100 GPU": current_arch().is_sm_at_least(10),
        "hidden size 8192 in BF16": model.config.hidden_size == H and model.compute_dtype == torch.bfloat16,
        "sequence-parallel MegaMoE extends": bool(model.seq_parallel) and bool(moe)
        and all(f.use_mega_moe and not f.allreduce_ep for f in moe),
        "--enable-shared-experts-attn-tp": all(f.shard_shared_expert for f in moe),
        "SGLANG_ERGO_SP_REPLICATED_SHARED=1": all(f.sp_replicated_shared for f in moe),
        "BF16 projections": all(isinstance(l.attention.wo.quant_method, UnquantizedLinearMethod)
                                for l in model.layers),
        "ungated dense blocks before the MoE blocks": dense == list(range(len(dense)))
        and not any(model.layers[i].feed_forward._gated for i in dense),
        "SGLANG_ERGO_FUSE_QK_NORM=1": bool(E._FUSE_QK_NORM),
        "no expert replicas": all(getattr(f, "replica_plan", None) is None for f in moe)
        and os.environ.get("SGLANG_OPT_ERGO_EP8_REPLICAS", "0") in ("", "0"),
    }
    return [k for k, ok in need.items() if not ok], moe


@torch.no_grad()
def setup(lm):
    """Collective over the TP group; runs after loading and before the KV cache is sized."""
    global _state
    if not MIN_TOKENS or _state is not None:
        return
    from sglang.srt.layers.communication import ergo_seq_parallel as sp
    from sglang.srt.layers.moe import ergo_mega_moe as mm
    from sglang.srt.models import ergo as E

    model = lm.model
    missing, moe = _unsupported(model, E)
    if missing:
        raise ValueError(f"{_ENV}MIN_TOKENS needs " + ", ".join(missing))
    cap = MAX_TOKENS or sp._max_pass_rows(W)
    cap = min(cap, mm.envs.SGLANG_OPT_ERGO_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get() * W)
    ex = model.layers[0].attention.sp_peer
    balanced = OVERLAP == 3 or (OVERLAP == 1 and int(os.environ.get("SGLANG_OPT_ERGO_EXPERT_BALANCE_PREFILL") or 0) > 0)
    table = _NOPEER if ex is None else _PEER_BALANCED if balanced else _PEER
    if ex is None:
        cap = min(cap, _NOPEER_MAX)
    else:
        cap = min(cap, ex.max_rows * W)
    if cap < MIN_TOKENS:
        raise ValueError(f"{_ENV}MIN_TOKENS={MIN_TOKENS} is above the largest supported pass ({cap})")
    st = _State(cap, _comm_tokens(table, cap))
    st.E, st.mm, st.sp, st.table, st.model, st.ff0 = E, mm, sp, table, model, moe[0]
    groups = {_pick(table, lo)["g"] for lo, _ in _ranges(table, cap)}
    if DIAG is not None:
        groups |= {1, 2, 4, 8}
    for ff in moe:
        up, down = ff.shared_up_full, ff.shared_down_full
        ff.spf_w = {W: (ff.shared_up_proj.weight.data, ff.shared_down_proj.weight.data)}
        for k in groups - {W}:
            m, j = up.shape[0] // k, st.rank % k
            ff.spf_w[k] = (up[j * m:(j + 1) * m], down[:, j * m:(j + 1) * m])
    _state = st
    st.xchg = _Xchg(ex, st.grp) if ex is not None else None
    st.total = torch.cuda.get_device_properties(st.grp.device).multi_processor_count
    st.user_tiles = bool(os.environ.get("DG_MEGA_MOE_TILES"))
    _selftest(model, moe[0], groups | {W})
    if OVERLAP:
        _probe_dg(moe[0])
    _setup_norms(model, moe)
    if st.xchg is not None:
        # The rank-local norm selftest proves the cached launcher before a collective uses it.
        st.xchg.check(st.grp, st.fast)
    _setup_qk()
    logger.info("Ergo fused SP prefill on: tokens %d-%d, peer %s, shared groups %s, overlap %s, strict norms %s, "
                "QK store %s, %.0f MiB", MIN_TOKENS, st.max_tokens, ex is not None, sorted(groups),
                ("balanced" if balanced else "on") if st.dg_ok else "off",
                st.vn is not None, st.slots is not None, st.nbytes / 2**20)


def _setup_norms(model, moe):
    from sglang.kernels.ops.layernorm import ergo_spf_norm as vn

    st = _state
    ws, eps = [], set()
    for l in model.layers:
        for bn, bl in ((l.post_attention_norm, l.post_attention_residual), (l.post_ffn_norm, l.post_ffn_residual)):
            ws += [bn.weight, bl.branch_coefficient, bl.residual_coefficient]
            eps.add(bn.eps)
        ws += [l.attention_norm.weight, l.ffn_norm.weight]
    ws += [model.norm.weight] + [f.shared_expert_output_norm.scale for f in moe]
    eps |= {f.rms_norm_eps for f in moe}
    ok = len(eps) == 1 and vn.supported(next(iter(eps)), ws[0].device, ws)
    st.vn = vn if ok else None
    st.vn_kw = vn._pdl_kwargs() if ok else {}
    diff = 0
    st.fast = ok
    if ok:
        try:
            diff = _selftest_norms(model, moe[0])
        except Exception as e:  # noqa: BLE001
            logger.warning("Ergo fused SP prefill: cached Triton launch failed (%s)", e)
            diff = -1
        if any(st.grp.all_gather_object(diff)):
            st.fast = False
            vn.slow()
            diff = _selftest_norms(model, moe[0])
    if any(st.grp.all_gather_object(diff)):
        logger.warning("Ergo fused SP prefill: one-launch boundaries differ from the unfused chain (%d words); "
                       "not used", diff)
        st.vn = None


def _setup_qk():
    from sglang.srt.runtime_context import get_exec

    st = _state
    gc = get_exec().graph.cuda_graph_config
    pc = gc.prefill if gc is not None else None
    if not QK_STORE or pc is None or not st.mm.envs.SGLANG_OPT_ERGO_SP_PREFILL_GRAPH.get():
        return
    from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import PrefillCudaGraphRunner as Rn

    st.qk_max = st.max_tokens
    # KV write slots read by the fused QK store inside graphs; one more cell holds the live token count.
    st.slots = torch.zeros((2, st.qk_max + 8), dtype=torch.int64, device=st.grp.device)
    st.qk_live = st.slots[0, st.qk_max:st.qk_max + 1]
    init0, prep0 = Rn._init_forward_metadata_for_capture, Rn._prepare_forward_metadata_for_replay

    @functools.wraps(init0)
    def init(self, forward_batch, shape_key):
        out = init0(self, forward_batch, shape_key)
        if self.layer_model is st.model:
            _on_capture(self, forward_batch, shape_key.size)
        return out

    @functools.wraps(prep0)
    def prep(self, forward_batch, static_forward_batch, shape_key):
        # The runner publishes the shared-read fence after this returns.
        out = prep0(self, forward_batch, static_forward_batch, shape_key)
        if self.layer_model is st.model and st.qk_ok.get(shape_key.size):
            _on_replay(self, forward_batch, shape_key.size)
        return out

    Rn._init_forward_metadata_for_capture = init
    Rn._prepare_forward_metadata_for_replay = prep


def _on_capture(runner, fb, n):
    st = _state
    if n > st.qk_max or (DIAG is None and n < MIN_TOKENS):
        return
    st.slots.zero_()
    st.qk_live.fill_(n)
    if n not in st.qk_ok:
        st.qk_ok[n] = all(st.grp.all_gather_object(_qk_supported(runner, fb, n)))


def _on_replay(runner, fb, n):
    st = _state
    live = fb.global_num_token_non_padded_cpu
    full, swa = fb.out_cache_loc, runner.model_runner.attn_backend.forward_metadata.swa_out_cache_loc
    fv = sys.modules.get(_FV)
    fp = getattr(fv, "active", None)
    if fp is not None:
        # Verify rows ride behind the prefill rows of this pass.
        full, swa = fv.merged_locs(fp, fb)
        live = fp.prefill_rows + fp.rows
    if type(live) is not int or not 0 <= live <= n or swa is None or min(full.shape[0], swa.shape[0]) < live:
        raise RuntimeError(f"Ergo fused SP prefill: no KV write slots for {live} of {n} graph rows")
    st.slots[0, :live].copy_(full[:live])
    st.slots[1, :live].copy_(swa[:live])
    st.qk_live.fill_(live)


def _qk_supported(runner, fb, n):
    """The checks of ErgoAttention._prefill_norm_rope_store_kv, for a graph that will hold this bucket."""
    be = runner.model_runner.attn_backend
    try:
        if (runner.num_dp_ranks != 1 or runner._is_full_backend or runner.use_captured_attn_metadata
                or runner._dcp_extend_active or runner.enable_cp_bcg_capture or runner.enable_lora
                or runner.model_runner.attn_tp_sequence_sharded(n)):
            return False
        if getattr(be, "_swa_kv_pool", None) is None or getattr(be.forward_metadata, "swa_out_cache_loc", None) is None:
            return False
        if type(fb.global_num_token_non_padded_cpu) is not int:
            return False
        pos = fb.positions
        if pos.shape != (n,) or pos.stride(0) != 1 or pos.dtype not in (torch.int32, torch.int64):
            return False
        with runner._prefill_forward_context(fb):
            for l in runner.layer_model.layers:
                a = l.attention
                t = a._fused_kv_write_target(fb, extend=True)
                qs, kvs = a.wqkv.q_proj_shard_size, a.wqkv.kv_proj_shard_size
                if (t is None or a.head_dim != 128 or kvs != 128 or (qs // 128) & (qs // 128 - 1)
                        or t.cache_loc.shape != (n,) or t.k_cache.shape != t.v_cache.shape
                        or t.k_cache.dtype not in (torch.float8_e4m3fn, torch.bfloat16)):
                    return False
                a.spf_slot = int(be._is_window_layer(a.attn))
        return True
    except Exception as e:  # noqa: BLE001
        logger.warning("Ergo fused SP prefill: no fused QK store in graphs (%s)", e)
        return False


def _boundary(src_mode, gin, c, src, routed, sw, res, bn, blend, nn_, nxt, gout, off, bar, aux=(0, 0, 0)):
    st = _state
    out = torch.empty_like(res)
    st.mod.boundary(st.comm, src_mode, gin, c, src, routed, sw, res, bn.weight, blend.branch_coefficient,
                    blend.residual_coefficient, nn_.weight, out, nxt, float(bn.eps), st.arrive, gout, off, bar,
                    0, *aux)
    return out


def _fence():
    _state.mod.fence(_state.comm, _state.arrive, W)


def _gather(x, off, ctas=64):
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
def _fp32_partials():
    mm = torch.backends.cuda.matmul
    prev = mm.allow_bf16_reduced_precision_reduction
    if prev:
        mm.allow_bf16_reduced_precision_reduction = False
    try:
        yield
    finally:
        if prev:
            mm.allow_bf16_reduced_precision_reduction = prev


@contextmanager
def _tiles(tile):
    if not tile or _state.user_tiles:
        yield
        return
    os.environ["DG_MEGA_MOE_TILES"] = _TILE[tile]
    try:
        yield
    finally:
        os.environ.pop("DG_MEGA_MOE_TILES", None)


_gemm = None


def _dg_linear(x, w):
    out = torch.empty((x.shape[0], w.shape[0]), dtype=torch.bfloat16, device=x.device)
    _gemm(x, w, out)
    return out


def _probe_dg(ff):
    global _gemm
    st = _state
    ok = st.total >= 148  # the split was tuned on 152 SMs
    try:
        import deep_gemm

        _gemm = deep_gemm.bf16_gemm_nt
        for up, down in ff.spf_w.values():
            x = torch.randn(256, H, device=up.device).to(torch.bfloat16)
            with _sms(24):
                for w in (up, down):
                    a, b = _dg_linear(x, w), F.linear(x, w)
                    if not float((a.float() - b.float()).norm() / b.float().norm()) < 1e-2:
                        raise RuntimeError("mismatch")
                    x = a
        torch.cuda.synchronize()
    except Exception as e:  # noqa: BLE001
        logger.warning("Ergo fused SP prefill: DeepGEMM BF16 GEMM unavailable (%s); serial schedule", e)
        ok = False
    st.dg_ok = all(st.grp.all_gather_object(ok))


def _peer_linear(x, w):
    if DIRECT:
        return F.linear(x, w)
    return _state.E._sp_peer_linear(x, w)


def _shared(ff, x, g, dg):
    up, down = ff.spf_w[g]
    if dg:
        return _dg_linear(relu2(_dg_linear(x, up), fast_math=False), down)
    if g == W:
        return ff.shared_down_proj(_state.E._up_relu2(ff.shared_up_proj, x), skip_all_reduce=True)[0].contiguous()
    return F.linear(relu2(F.linear(x, up), fast_math=False), down)


def _route(ff, buf, x, live):
    """The stock routing front, so that expert remapping and its guards apply."""
    st = _state
    if 16 < x.shape[0] <= 64 and "compute_router_logits" not in ff.__dict__:
        ff.compute_router_logits = lambda rows: st.E.linear_bf16_fp32(rows, ff.gate_kernel)
        try:
            st.mm._route_into_buffer(ff, buf, x, num_token_non_padded=live)
        finally:
            del ff.compute_router_logits
        return
    st.mm._route_into_buffer(ff, buf, x, num_token_non_padded=live)


def _attend(att, qkv, positions, fb, mode):
    st = _state
    E = st.E
    qs, kvs = att.wqkv.q_proj_shard_size, att.wqkv.kv_proj_shard_size
    t = att._fused_kv_write_target(fb, extend=True) if mode == 2 and qkv.dtype == torch.bfloat16 else None
    if t is not None:
        from sglang.kernels.ops.layernorm.ergo_spf_qk import fused_qk_rope_kv_rows

        rope = att.rotary_emb
        q = fused_qk_rope_kv_rows(
            qkv, att.q_norm.weight, att.k_norm.weight, att.q_norm.eps, q_size=qs, k_size=kvs,
            head_dim=att.head_dim, k_cache=t.k_cache, v_cache=t.v_cache,
            cache_loc=st.slots[att.spf_slot, :qkv.shape[0]], k_scale=t.k_scale, v_scale=t.v_scale,
            positions=positions if rope is not None else None,
            cos_sin_cache=rope.cos_sin_cache if rope is not None else None,
            rows=E._PREFILL_QK_ROPE_KV_ROWS, live_tokens=st.qk_live)
        return att.attn(q, None, None, fb, save_kv_cache=False)
    if mode == 1:
        q = att._prefill_norm_rope_store_kv(qkv, positions, fb)
        if q is not None:
            return att.attn(q, None, None, fb, save_kv_cache=False)
    qn = att.q_norm
    q, k = E.fused_qk_rmsnorm_from_qkv(qkv, qn.weight, att.k_norm.weight, qn.eps, q_size=qs, k_size=kvs,
                                       head_dim=att.head_dim)
    if att.rotary_emb is not None:
        q, k = att.rotary_emb(positions, q, k)
    return att.attn(q, k, qkv[:, qs + kvs:], fb)


def config(fb, n):
    """Settings for this pass, or None to keep the stock path. The same on every rank."""
    st = _state
    if st is None or fb.forward_mode != st.E.ForwardMode.EXTEND or n > st.max_tokens or n < 8:
        return None
    over = None
    if DIAG is not None:
        over = DIAG(n)
        if over is None:
            return None
    elif n < MIN_TOKENS:
        return None
    if not st.sp._pass_allows_seq_parallel() or st.sp.is_in_tc_piecewise_cuda_graph():
        return None
    pdo = sys.modules.get(_PDO)
    if pdo is not None and getattr(pdo, "ENABLED", False) and (pdo.armed() or getattr(pdo, "_active", None)):
        return None  # this pass shares the GPU with decode steps
    cfg = st.cache.get(n) if over is None else None
    if cfg is None:
        cfg = _pick(st.table, n, over)
        if not st.dg_ok:
            cfg["sms"] = cfg["pre"] = 0
        if st.xchg is None:
            cfg["peer"] = 0
        if (not cfg["peer"] or cfg["g"] > 1) and n > st.comm_tokens:
            cfg = {}
        if over is None:
            if len(st.cache) > 4096:
                st.cache.clear()
            st.cache[n] = cfg
    return cfg or None


def _shard(model, fb, n):
    """The stock row layout of this pass, through the model's hook so that installed extensions apply."""
    sp = _state.sp
    if n >= sp.min_tokens():
        return model._seq_shard(fb, n)
    stock = sp.min_tokens
    sp.min_tokens = lambda: 1
    try:
        return model._seq_shard(fb, n)
    finally:
        sp.min_tokens = stock


@torch.no_grad()
def forward(model, input_ids, positions, fb, cfg):
    with _fp32_partials(), _tiles(cfg["tile"]):
        return _forward(model, input_ids, positions, fb, cfg)


def _forward(model, input_ids, positions, fb, cfg):
    st = _state
    E, mm = st.E, st.mm
    graph = E.is_in_breakable_cuda_graph()
    n = input_ids.shape[0]
    sp = _shard(model, fb, n)
    R, real = sp.rows, sp.num_real_rows
    g, c, peer, sms, pre = cfg["g"], cfg["c"], cfg["peer"], cfg["sms"], cfg["pre"]
    gsms = st.total - sms if sms else 0
    vn = st.vn if cfg["vn"] and _VN_ROWS[0] <= R <= _VN_ROWS[1] else None
    kw = st.vn_kw
    layers = model.layers
    last = len(layers) - 1
    nxt_norms = [l.attention_norm for l in layers[1:]] + [model.norm]
    dev = input_ids.device
    turn = [0]
    ex = st.xchg
    if peer:
        ex.start()
    if graph:
        mode = 2 if st.qk_ok.get(n) else 0
    else:
        mode = 1 if E._PREFILL_QK_ROPE_KV else 0

    def region():
        turn[0] ^= 1
        return turn[0] * st.region

    def rows():
        return torch.empty((R, H), dtype=torch.bfloat16, device=dev)

    live = sp.live_rows
    if live is not None:
        live = live.reshape(1)
    elif real < R:
        live = torch.full((1,), real, dtype=torch.int32, device=dev)

    if "_embed" in model.__dict__:
        res = model._embed(input_ids, None, sp).contiguous()
    else:
        res = sp.shard(model.tok_embeddings(input_ids)).float().contiguous()
    if res.data_ptr() % 32:
        vn = None
    x = layers[0].attention_norm(res).to(model.compute_dtype)
    full = None if peer else _gather(x, region(), 32)[:n]

    caps = list(model.aux_capture_layer_ids)
    K = len(caps)
    hooked = "gather_outputs" in sp.__dict__
    tail_last = getattr(sp, "ergo_tail", None) is not None and last not in caps
    # The dense layer's weights stay TP-sharded; without gather regions it takes the stock collectives.
    dense_stock = n > st.comm_tokens
    fused_aux = bool(K) and not hooked and not (vn and peer and g == 1) and not dense_stock and K <= st.n_aux
    aux = torch.empty((R, K * H), dtype=torch.bfloat16, device=dev) if K and not fused_aux else None

    main = torch.cuda.current_stream()
    side2 = st.side2
    if sms:
        import deep_gemm

        prev = deep_gemm.get_num_sms()
        set_sms, set_stream = deep_gemm.set_num_sms, torch.cuda.set_stream
    buf = mm.get_ergo_mega_moe_buffer(st.ff0)
    gout_next = 1 if peer else W

    for lid, layer in enumerate(layers):
        ff, att = layer.feed_forward, layer.attention
        moe = isinstance(ff, E.ErgoMoEFeedForward)
        if lid == last and tail_last:
            res, x = layer(res, x, nxt_norms[lid], positions, fb, sp)
            break
        if not moe and dense_stock:
            res, x = layer(res, x, nxt_norms[lid], positions, fb, sp)
            if lid in caps:
                k = caps.index(lid)
                aux[:, k * H:(k + 1) * H] = res
            continue
        qkv = ex.qkv(_peer_linear(x, att.wqkv_full), n) if peer else att.wqkv(full)[0]
        o = _attend(att, qkv, positions, fb, mode)
        if peer:
            src, gin_a, part = 2, 1, _peer_linear(ex.wo(o.contiguous(), n, R), att.wo_full).contiguous()
        else:
            src, gin_a, part = 0, W, att.wo(o, skip_all_reduce=True)[0].contiguous()
        gin = g if moe else W
        an, ar, fn_ = layer.post_attention_norm, layer.post_attention_residual, layer.ffn_norm
        early = moe and gin > 1
        off = region() if gin > 1 else 0
        if vn is not None and src == 2 and gin == 1:
            res, x = vn.blend(part, res, an.weight, ar.branch_coefficient, ar.residual_coefficient, fn_.weight,
                              an.eps, kw)
        else:
            x = rows() if moe else None
            res = _boundary(src, gin_a, c, part, None, None, res, an, ar, fn_, x, gin, off, 0 if early else 2)
        xs = x if gin == 1 else st.view(off, gin * R)
        gout = gout_next if lid < last and not (tail_last and lid == last - 1) else 1
        off2 = region() if gout > 1 else 0
        k = caps.index(lid) if lid in caps else -1
        bn, bl, nn_ = layer.post_ffn_norm, layer.post_ffn_residual, nxt_norms[lid]
        strict = vn is not None and moe and g == 1 and gout == 1 and not pre
        y = rows() if gout == 1 and not strict else None
        tail = (bn, bl, nn_, y, gout, off2, 2, (st.aux_off, k, K) if k >= 0 and fused_aux else (0, 0, 0))
        if not moe:
            part = ff.down(E._up_relu2(ff.up, xs[:n]), skip_all_reduce=True)[0].contiguous()
            res = _boundary(0, W, c, part, None, None, res, *tail)
        else:
            routed = torch.empty_like(x)
            sw = ff.shared_expert_output_norm.scale
            if sms:
                side2.wait_stream(main)
                _route(ff, buf, x, live)
                try:
                    set_sms(sms)
                    mm._launch(ff, buf, routed, broadcast_y=False)
                    set_sms(gsms)
                    set_stream(side2)
                    if early:
                        _fence()
                    sh = _shared(ff, xs, g, True)
                    if pre:
                        pn = rows()
                        st.mod.prenorm(st.comm, sh, g, sw, pn, float(bn.eps), pre)
                        sh = pn
                    elif g > 1:
                        st.mod.push(st.comm, sh, g, R, 8, 0)
                finally:
                    set_stream(main)
                    set_sms(prev)
                main.wait_stream(side2)
                sh.record_stream(main)
            else:
                st.side.wait_stream(main)
                with torch.cuda.stream(st.side):
                    _route(ff, buf, x, live)
                x.record_stream(st.side)
                if early:
                    _fence()
                sh = _shared(ff, xs, g, False)
                if g > 1:
                    st.side2.wait_stream(main)
                    with torch.cuda.stream(st.side2):
                        st.mod.push(st.comm, sh, g, R, 2, 20000)
                    sh.record_stream(st.side2)
                main.wait_stream(st.side)
                mm._launch(ff, buf, routed, broadcast_y=False)
                if g > 1:
                    main.wait_stream(st.side2)
            if strict:
                res, y = vn.moe_blend(sh, routed, res, sw, bn.weight, bl.branch_coefficient,
                                      bl.residual_coefficient, nn_.weight, bn.eps, kw)
            elif pre:
                res = _boundary(3, 1, c, sh, routed, sw, res, *tail)
            elif g > 1:
                res = _boundary(1, g, c, None, routed, sw, res, *tail)
            else:
                res = _boundary(2, 1, c, sh, routed, sw, res, *tail)
        if gout > 1:
            full = st.view(off2, n)
        else:
            x = y
        if k >= 0 and not fused_aux:
            aux[:, k * H:(k + 1) * H] = res

    if hooked:
        hidden, packed = sp.gather_outputs(x, list(aux.split(H, dim=-1)) if K else [])
    else:
        hidden = _gather(x, st.out_off)[:n]
        if not graph:
            hidden = hidden.clone()
        packed = None
        if fused_aux:
            packed = st.view(st.aux_off, W * R, K * H)[:n]
            if not graph:
                packed = packed.clone()
        elif K:
            from sglang.srt.layers import layernorm_sp

            packed = layernorm_sp.all_gather_token_rows(aux, group=st.grp)[:n]
    if graph and packed is not None:
        # The per-layer list of the stock path; one entry when an extension projected the captures.
        return hidden, list(packed.split(H, dim=-1))
    return hidden, packed


def install(E):
    """Route eligible passes of ErgoModel.forward through this loop."""
    if not MIN_TOKENS:
        return
    fwd0 = E.ErgoModel.forward
    pre0 = E.ErgoForCausalLM.precompile_kernels_after_loading

    @functools.wraps(fwd0)
    def fwd(self, input_ids, positions, forward_batch, input_embeds=None):
        if _state is not None and input_embeds is None and input_ids is not None and self is _state.model:
            cfg = config(forward_batch, input_ids.shape[0])
            if cfg is not None:
                return forward(self, input_ids, positions, forward_batch, cfg)
        return fwd0(self, input_ids, positions, forward_batch, input_embeds)

    @functools.wraps(pre0)
    def pre(self):
        pre0(self)
        setup(self)

    E.ErgoModel.forward = fwd
    E.ErgoForCausalLM.precompile_kernels_after_loading = pre


@torch.no_grad()
def _selftest(model, ff, gs):
    from sglang.kernels.ops.layernorm.ergo_norm_residual import (
        ergo_moe_out_norm_residual_norm, ergo_norm_residual_norm)

    st = _state
    layer = next(l for l in model.layers if isinstance(l.feed_forward, st.E.ErgoMoEFeedForward))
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

    rmax = st.comm_tokens // W
    for R in sorted({min(32, rmax), min(128, rmax), min(512, rmax)} - {0}):
        n = R * W
        sl = slice(st.rank * R, (st.rank + 1) * R)
        parts = [rnd(100 + i + R, n, H) for i in range(W)]
        res = rnd(7, n, H, dt=torch.float32)
        routed = rnd(9, n, H)
        lres, lrt = res[sl].contiguous(), routed[sl].contiguous()
        tot = sum(p.float() for p in parts).to(torch.bfloat16)
        r1, y1 = ergo_norm_residual_norm(tot, res, *w, eps=bn.eps)
        y = torch.empty_like(lrt)
        o = _boundary(0, W, 2, parts[st.rank].contiguous(), None, None, lres, bn, bl, nn_, y, W, 0, 2)
        err(o, r1[sl], f"R{R}")
        err(st.view(0, n), y1, f"R{R}")
        for g in sorted(gs):
            base = st.rank - st.rank % g
            gsl = slice(base * R, (base + g) * R)
            tot = sum(parts[base + i].float() for i in range(g)).to(torch.bfloat16)
            r2, y2 = ergo_moe_out_norm_residual_norm(
                tot, routed, res, shared_norm_weight=sw, branch_norm_weight=w[0], branch_coefficient=w[1],
                residual_coefficient=w[2], next_norm_weight=w[3], eps=bn.eps)
            tag = f"R{R} g{g}"
            aux = (st.aux_off, 1, 2)
            gp = parts[st.rank][gsl].contiguous() if g > 1 else tot[sl].contiguous()
            if g > 1:
                st.mod.push(st.comm, gp, g, R, 2, 1000)
                o = _boundary(1, g, 2, None, lrt, sw, lres, bn, bl, nn_, None, W, st.region, 2, aux)
                err(o, r2[sl], tag)
                err(st.view(st.region, n)[gsl], y2[gsl], tag)
                _boundary(0, g, 4, gp, lrt, sw, lres, bn, bl, nn_, None, g, 0, 2)
                err(st.view(0, g * R), y2[gsl], tag)
            else:
                o = _boundary(2, 1, 2, gp, lrt, sw, lres, bn, bl, nn_, None, W, st.region, 2, aux)
                err(o, r2[sl], tag)
            err(st.view(st.aux_off, n, 2 * H)[sl, H:], r2[sl].to(torch.bfloat16), tag + " aux")
            pn = torch.empty_like(lrt)
            st.mod.prenorm(st.comm, gp, g, sw, pn, float(bn.eps), 16)
            o = _boundary(3, 1, 2, pn, lrt, sw, lres, bn, bl, nn_, y, 1, 0, 2)
            err(o, r2[sl], tag + " pre")
            err(y, y2[sl], tag + " pre")
        got = _gather(parts[1][sl], st.out_off)
        if not torch.equal(got.view(torch.int16), parts[1].view(torch.int16)):
            raise RuntimeError("Ergo fused SP prefill selftest: gather is not bit-exact")
    torch.cuda.synchronize()
    st.selftest = max(errs) if errs else (0.0, "")
    if errs:
        errs.sort()
        logger.info("Ergo fused SP prefill selftest rank=%d worst=%s", st.rank, errs[-1])
        if not errs[-1][0] < 2e-3:
            raise RuntimeError(f"Ergo fused SP prefill selftest failed: {errs[-1]}")


def _words(a, b):
    t = torch.int32 if a.element_size() == 4 else torch.int16
    return int((a.contiguous().view(t) != b.contiguous().view(t)).sum())


@torch.no_grad()
def _selftest_norms(model, ff):
    """Words in which the one-launch boundaries differ from the unfused stock chain."""
    st = _state
    E, vn, kw = st.E, st.vn, st.vn_kw
    layer = next(l for l in model.layers if isinstance(l.feed_forward, E.ErgoMoEFeedForward))
    bn, bl, nn_ = layer.post_ffn_norm, layer.post_ffn_residual, layer.attention_norm
    sw = ff.shared_expert_output_norm.scale
    w = (bn.weight, bl.branch_coefficient, bl.residual_coefficient, nn_.weight)
    gen = torch.Generator(device=sw.device).manual_seed(48 + st.rank)
    bad = 0
    for R in (_VN_ROWS[0], 300, 512):
        sh = (torch.randn(R, H, device=sw.device, generator=gen) * 3).to(torch.bfloat16)
        rt = (torch.randn(R, H, device=sw.device, generator=gen) * 3).to(torch.bfloat16)
        res = torch.randn(R, H, device=sw.device, generator=gen) * 20
        sh[0] = 0
        got = vn.moe_blend(sh, rt, res, sw, *w, bn.eps, kw) + vn.blend(rt, res, *w, bn.eps, kw)
        ref = E._blend(ff.moe_output(sh.clone(), rt, torch.bfloat16), res, bn, bl, nn_)
        ref = tuple(ref) + tuple(E._blend(rt, res, bn, bl, nn_))
        bad += sum(_words(a, b) for a, b in zip(got, ref))
    logger.info("Ergo fused SP prefill norm selftest rank=%d differing words=%d", st.rank, bad)
    return bad
