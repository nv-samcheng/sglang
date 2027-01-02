# SPDX-License-Identifier: Apache-2.0
"""Opt-in savings in Ergo's sequence-parallel extend passes.

SGLANG_OPT_ERGO_PREFILL_DRAFT_FC_ROWS
    Run the DSpark draft's context projection (fc + norm) on this rank's rows and
    gather the hidden-wide result, where stock gathers the K x hidden captures
    and projects every token on every rank.
SGLANG_OPT_ERGO_PREFILL_PEER_EMBED
    Read this rank's embedding rows from their owners (ergo_prefill_embed.py).
SGLANG_OPT_ERGO_PREFILL_STRICT_NORMS
    One-launch, bit-identical boundaries with an explicit FP32 add
    (kernels/ops/layernorm/ergo_strict_norms.py).
SGLANG_OPT_ERGO_PREFILL_LAST_ROWS
    In an eager pass, write the last layer's K/V for every token but finish that
    layer only for the rows something reads: each request's last row, and the
    verify rows a fused pass carries.
SGLANG_ERGO_SP_PEER_DIRECT_BF16
    Peer-exchange projections round to BF16 in the GEMM epilogue
    (layers/communication/ergo_sp_direct.py).

`setup` prepares per-model state before capture. The model selects paths using
only host values that all ranks share.
"""

from __future__ import annotations

import bisect
import copy
import itertools
import logging
import sys
from contextlib import contextmanager

import torch

from sglang.srt.environ import envs
from sglang.srt.layers import layernorm_sp
from sglang.srt.layers.communication import ergo_seq_parallel as _sp
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_utils.prefill_graph import (
    is_in_prefill_graph_scope,
)
from sglang.srt.runtime_context import get_observability, get_parallel

logger = logging.getLogger(__name__)

FC_ROWS = envs.SGLANG_OPT_ERGO_PREFILL_DRAFT_FC_ROWS.get()
FC_MIN_TOKENS = envs.SGLANG_ERGO_PREFILL_DRAFT_FC_MIN_TOKENS.get()
PEER_EMBED = envs.SGLANG_OPT_ERGO_PREFILL_PEER_EMBED.get()
STRICT_NORMS = envs.SGLANG_OPT_ERGO_PREFILL_STRICT_NORMS.get()
LAST_ROWS = envs.SGLANG_OPT_ERGO_PREFILL_LAST_ROWS.get()
LAST_MIN_TOKENS = envs.SGLANG_ERGO_PREFILL_LAST_ROWS_MIN_TOKENS.get()
FA4_WIDE = envs.SGLANG_OPT_ERGO_CTX_FA4_WIDE.get()
if STRICT_NORMS not in (0, 1, 2, 3):
    raise ValueError(f"SGLANG_OPT_ERGO_PREFILL_STRICT_NORMS={STRICT_NORMS}: 0..3")
if LAST_ROWS not in (0, 1, 2):
    raise ValueError(f"SGLANG_OPT_ERGO_PREFILL_LAST_ROWS={LAST_ROWS}: 0, 1 or 2")
if STRICT_NORMS & 2 and envs.SGLANG_OPT_ERGO_PREFILL_FUSE_FFN_OUT_NORMS.get():
    raise ValueError(
        "SGLANG_OPT_ERGO_PREFILL_STRICT_NORMS replaces "
        "SGLANG_OPT_ERGO_PREFILL_FUSE_FFN_OUT_NORMS; set only one"
    )
DIRECT = envs.SGLANG_ERGO_SP_PEER_DIRECT_BF16.get()
ENABLED = bool(FC_ROWS or PEER_EMBED or STRICT_NORMS or LAST_ROWS or FA4_WIDE or DIRECT)

# Live switches, equal to the flags above outside diagnostics.
ON = {
    "fc": bool(FC_ROWS),
    "embed": bool(PEER_EMBED),
    "norm": STRICT_NORMS,
    "last": LAST_ROWS,
}
# Diagnostic observer: called as AUDIT(kind, ...) with same-input operands.
AUDIT = None

# Below 512 rows cuBLAS may split the K of the 40960 -> 8192 projection. Padding
# smaller shards keeps every row on the unsplit kernel the full pass would use.
_FC_PAD_ROWS = 512
# Query rows per request the pruned attention computes.
_TAIL_Q = 32
_TAIL_ALIGN = 64

_logged = set()


def _log_once(key, msg, *args):
    if key not in _logged:
        _logged.add(key)
        if get_parallel().tp_rank == 0:
            logger.info(msg, *args)


def _ergo():
    return sys.modules["sglang.srt.models.ergo"]


def _fused():
    m = sys.modules.get("sglang.srt.model_executor.runner_utils.fused_verify")
    return m if m is not None and m.active is not None else None


@contextmanager
def _fp32_reduction():
    mm = torch.backends.cuda.matmul
    old = mm.allow_bf16_reduced_precision_reduction
    if old:
        mm.allow_bf16_reduced_precision_reduction = False
    try:
        yield
    finally:
        if old:
            mm.allow_bf16_reduced_precision_reduction = old


# ------------------------------------------------------------------ setup


class State:
    def __init__(self):
        self.projector = None
        self.embed = None
        self.last_ok = False
        self.ready = False


def state(model) -> State:
    st = model.__dict__.get("_prefill_opt")
    if st is None:
        st = model.__dict__["_prefill_opt"] = State()
    return st


def install_projector(lm, projector, num_context_features: int) -> bool:
    if not FC_ROWS:
        return False
    m, lp = lm.model, lm.logits_processor
    draft = getattr(projector, "__self__", None)
    fc = getattr(draft, "fc", None)
    why = None
    if not m.seq_parallel or m.compute_dtype != torch.bfloat16:
        why = "needs BF16 sequence-parallel extends"
    elif num_context_features < 2 or num_context_features != len(
        m.aux_capture_layer_ids
    ):
        why = (
            f"{num_context_features} features, {len(m.aux_capture_layer_ids)} captures"
        )
    elif lp.keep_last_hidden_states or lp.expected_aux_hidden_states is not None:
        why = "aux captures are returned to the client"
    elif (
        type(fc) is not torch.nn.Linear
        or fc.bias is not None
        or fc.weight.dtype != torch.bfloat16
        or fc.out_features != lm.config.hidden_size
        or fc.in_features != num_context_features * lm.config.hidden_size
        or getattr(draft, "fc_tp_columns", None) is not None
    ):
        why = "needs a plain replicated BF16 fc"
    if why:
        logger.warning("SGLANG_OPT_ERGO_PREFILL_DRAFT_FC_ROWS not used: %s", why)
        return False
    state(m).projector = projector
    return True


def projects(forward_mode, capture_hidden_mode) -> bool:
    return (
        forward_mode == ForwardMode.EXTEND
        and capture_hidden_mode is not None
        and capture_hidden_mode.is_full()
    )


def setup(lm, backend) -> None:
    """Collective, once, after the draft worker exists and before graph capture."""
    if not ENABLED:
        return
    m = lm.model
    st = state(m)
    if st.ready:
        return
    st.ready = True
    if PEER_EMBED and m.seq_parallel:
        from sglang.srt.layers.communication import ergo_prefill_embed

        st.embed = ergo_prefill_embed.build(m.tok_embeddings, get_parallel().tp_group)
    if FA4_WIDE:
        logger.warning("SGLANG_OPT_ERGO_CTX_FA4_WIDE not used: no FA4 context backend")
    if LAST_ROWS:
        why = _last_unsupported(lm, backend)
        if why:
            logger.warning("SGLANG_OPT_ERGO_PREFILL_LAST_ROWS not used: %s", why)
        else:
            st.last_ok = True
            m.layers[-1].prefill_last_rows = True
    ex = getattr(m.layers[0].attention, "sp_peer", None)
    if DIRECT and ex is not None:
        from sglang.srt.layers.communication.ergo_sp_direct import DirectBF16

        ex.direct = DirectBF16(ex.storage.device)
    if m.seq_parallel and STRICT_NORMS:
        for layer in m.layers:
            layer.prefill_strict_norms = True
    _log_once(
        "setup",
        "Ergo prefill savings: draft fc rows %s, peer embed %s, strict norms %d, "
        "last rows %d",
        st.projector is not None,
        st.embed is not None,
        STRICT_NORMS,
        LAST_ROWS if st.last_ok else 0,
    )


# ------------------------------------------------------------------ embed


def embed(model, input_ids, input_embeds, sp):
    st = model.__dict__.get("_prefill_opt")
    if st is None or st.embed is None or not ON["embed"] or input_embeds is not None:
        return None
    out = st.embed.rows(input_ids, sp.first_row, sp.num_real_rows, sp.rows)
    if AUDIT is not None:
        AUDIT("embed", out, sp.shard(model.tok_embeddings(input_ids).float()))
    return out


# ------------------------------------------------------------------ norms


def blend(x, res, bn, br, nn_):
    if not ON["norm"] & 1:
        return None
    from sglang.kernels.ops.layernorm.ergo_strict_norms import strict_blend

    out = strict_blend(
        x,
        res,
        bn.weight,
        br.branch_coefficient,
        br.residual_coefficient,
        nn_.weight,
        eps=bn.eps,
    )
    if out is not None and AUDIT is not None:
        AUDIT("blend", out, _ergo()._blend(x, res, bn, br, nn_))
    return out


def moe_blend(block, ffn_in, res, next_norm, sp):
    """The MoE half of `block` with the one-launch boundary, or None before any
    work when it does not apply."""
    ff, fn, fr = block.feed_forward, block.post_ffn_norm, block.post_ffn_residual
    if (
        not ON["norm"] & 2
        or ffn_in.dtype != torch.bfloat16
        or ff.rms_norm_eps != fn.eps
    ):
        return None
    from sglang.kernels.ops.layernorm.ergo_strict_norms import strict_moe_blend

    sh, routed = ff.seq_parallel_parts(ffn_in, sp)
    out = strict_moe_blend(
        sh,
        routed,
        res,
        ff.shared_expert_output_norm.scale,
        fn.weight,
        fr.branch_coefficient,
        fr.residual_coefficient,
        next_norm.weight,
        eps=fn.eps,
    )
    E = _ergo()
    if out is None:
        return E._blend(ff.moe_output(sh, routed, ffn_in.dtype), res, fn, fr, next_norm)
    if AUDIT is not None:
        ref = ff.moe_output(sh.clone(), routed, ffn_in.dtype)
        AUDIT("moe_blend", out, E._blend(ref, res, fn, fr, next_norm))
    return out


def block(blk, res, x, next_norm, pos, fb, sp):
    """ErgoBlock.forward of a sequence-parallel extend with strict boundaries."""
    E = _ergo()
    moe = isinstance(blk.feed_forward, E.ErgoMoEFeedForward)
    an, ar = blk.post_attention_norm, blk.post_attention_residual
    attn = blk.attention(x, pos, fb, sp)
    out = blend(attn, res, an, ar, blk.ffn_norm)
    if out is None:
        out = E._blend(attn, res, an, ar, blk.ffn_norm)
    res, ffn_in = out
    if moe:
        out = moe_blend(blk, ffn_in, res, next_norm, sp)
        if out is not None:
            return out
        if E._PREFILL_FUSE_FFN_OUT_NORMS:
            return blk._seq_parallel_moe_blend(ffn_in, res, next_norm, sp)
    out = blk.feed_forward(ffn_in, fb, sp)
    return E._blend(out, res, blk.post_ffn_norm, blk.post_ffn_residual, next_norm)


# ------------------------------------------------------------------ outputs


def _project(projector, aux):
    rows = aux[0].shape[0]
    width = sum(a.shape[1] for a in aux)
    if rows >= _FC_PAD_ROWS:
        packed = torch.cat(aux, dim=-1)
    else:
        packed = aux[0].new_zeros((_FC_PAD_ROWS, width))
        torch.cat(aux, dim=-1, out=packed[:rows])
    with _fp32_reduction():
        out = projector(packed)
    return out[:rows]


def _gather(sp, local):
    """Every token's rows of a hidden-wide tensor, in storage the caller owns."""
    if sp.multimem is not None and local.dtype == torch.bfloat16:
        return sp.multimem.all_gather(local)[: sp.num_tokens].clone()
    return layernorm_sp.all_gather_token_rows(local, group=sp.group)[: sp.num_tokens]


def gather_outputs(model, fb, sp, hidden, aux):
    """Finish any deferred last layer and gather every token's hidden and aux rows."""
    st = model.__dict__.get("_prefill_opt")
    if st is None or not st.ready:
        return sp.gather_outputs(hidden, aux)
    tail = getattr(sp, "ergo_tail", None)
    if tail is not None:
        if tail.pending is not None:
            args, tail.pending = tail.pending, None
            last_layer(tail, *args)
        if tail.out is None:
            tail = None
    project = (
        st.projector is not None
        and ON["fc"]
        and aux
        and sp.num_tokens >= FC_MIN_TOKENS
        and projects(fb.forward_mode, fb.capture_hidden_mode)
    )
    if not project and tail is None:
        return sp.gather_outputs(hidden, aux)
    full = tail.expand() if tail is not None else _gather(sp, hidden)
    if not aux:
        return full, None
    if not project:
        packed = layernorm_sp.all_gather_token_rows(torch.cat(aux, -1), group=sp.group)
        return full, packed[: sp.num_tokens]
    out = _gather(sp, _project(st.projector, aux))
    _log_once(
        "fc", "Ergo draft fc on local rows: %d of %d tokens", sp.rows, sp.num_tokens
    )
    if AUDIT is not None:
        packed = layernorm_sp.all_gather_token_rows(torch.cat(aux, -1), group=sp.group)
        AUDIT("fc", out, st.projector(packed[: sp.num_tokens].contiguous()))
    return full, out


def local_embed(model, input_ids, first_row, num_rows, out_rows):
    """For other row-sharded extend loops: the FP32 embedding rows
    ids[first_row : first_row + num_rows], zero-padded to out_rows, or None."""
    st = model.__dict__.get("_prefill_opt")
    if st is None or st.embed is None or not ON["embed"]:
        return None
    return st.embed.rows(input_ids, first_row, num_rows, out_rows)


def local_projection(model, fb, num_tokens, aux):
    """For other row-sharded extend loops: this rank's projected draft rows
    [rows, hidden] of its captures (a list, or one packed tensor), or None.
    The caller gathers them and returns them as the pass's aux output."""
    st = model.__dict__.get("_prefill_opt")
    if (
        st is None
        or st.projector is None
        or not ON["fc"]
        or num_tokens < FC_MIN_TOKENS
        or not projects(fb.forward_mode, fb.capture_hidden_mode)
    ):
        return None
    return _project(st.projector, [aux] if isinstance(aux, torch.Tensor) else aux)


# ------------------------------------------------------------------ last rows


def _last_unsupported(lm, backend):
    E, m = _ergo(), lm.model
    last = m.layers[-1]
    lp = lm.logits_processor
    if not m.seq_parallel or m.compute_dtype != torch.bfloat16:
        return "needs BF16 sequence-parallel extends"
    if type(backend).__name__ != "TRTLLMHAAttnBackend":
        return f"attention backend {type(backend).__name__}"
    if not isinstance(last.feed_forward, E.ErgoMoEFeedForward):
        return "last layer is dense"
    if not last.feed_forward.use_mega_moe:
        return "needs MegaMoE"
    if last.attention.rotary_emb is not None:
        return "last layer is not global"
    if m.aux_capture_layer_ids and max(m.aux_capture_layer_ids) >= len(m.layers) - 1:
        return "the last layer is captured"
    if lp.keep_last_hidden_states or lp.return_full_logits:
        return "full hidden states or logits are returned"
    if backend.layer_kv_dtype(last.attention.attn) != torch.float8_e4m3fn:
        return "needs an FP8 global cache"
    if envs.SGLANG_SKIP_SOFTMAX_PREFILL_THRESHOLD_SCALE_FACTOR.get():
        return "skip-softmax prefill"
    if get_observability().forward_hooks:
        return "forward hooks"
    return None


def _h2d(values, device, dtype=torch.int64):
    from sglang.srt.utils.device import async_h2d

    return async_h2d(values, dtype=dtype, device=device)


class Tail:
    """The kept rows of one pass and, once computed, their outputs."""

    def __init__(self, sp, q_lens, extra, backend, mode):
        self.sp, self.q_lens = sp, q_lens
        self.backend, self.mode = backend, mode
        self.n = sum(q_lens)
        ends = list(itertools.accumulate(q_lens))
        self.keep = [e - 1 for e in ends] + list(range(self.n, self.n + extra))
        k = self.k = len(self.keep)
        size = -(-k // _TAIL_ALIGN) * _TAIL_ALIGN
        self.small = _sp.SeqShard(
            size, sp.group, hidden_size=sp.hidden_size, multimem=sp.multimem
        )
        self.live = max(0, min(self.small.rows, k - self.small.first_row))
        self.out = None
        self.pending = None
        self.kind = "full"

    def expand(self):
        rows = _gather(self.small, self.out)[: self.k]
        full = rows.new_zeros((self.sp.num_tokens, rows.shape[1]))
        full.index_copy_(0, self.keep_t, rows)
        return full


def plan(model, fb, sp):
    """A Tail when this pass may finish its last layer on kept rows only."""
    st = model.__dict__.get("_prefill_opt")
    mode = ON["last"]
    if (
        not mode
        or st is None
        or not st.last_ok
        or sp.num_tokens < LAST_MIN_TOKENS
        or sp.multimem is None
        or is_in_breakable_cuda_graph()
        or is_in_prefill_graph_scope()
        or fb.forward_mode != ForwardMode.EXTEND
        or not fb.rids
        or fb.spec_info is not None
        or fb.eager_mixed_as_extend
        or fb.attn_cp_metadata is not None
        or fb.is_prefill_only
        or fb.token_indices_to_pool is not None
        or fb.multi_item_delimiter_indices is not None
        or fb.input_candidate_selectors is not None
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    if fb.return_logprob:
        from sglang.srt.layers.logits_processor import extend_reads_input_logprobs

        if extend_reads_input_logprobs(fb):
            return None
    cap = fb.capture_hidden_mode
    if cap is not None and cap.is_full() and not model.aux_capture_layer_ids:
        return None
    q_lens, prefix = fb.extend_seq_lens_cpu, fb.extend_prefix_lens_cpu
    if not q_lens or prefix is None or len(q_lens) != fb.batch_size:
        return None
    q_lens = [int(q) for q in q_lens]
    n = sum(q_lens)
    fv = _fused()
    extra = fv.active.rows if fv is not None else 0
    if (
        n + extra != sp.num_tokens
        or min(q_lens) < 1
        or fb.out_cache_loc.shape[0] != n
        or (fv is not None and (fv.active.graph or fv.active.prefill_rows != n))
    ):
        return None
    if (len(q_lens) + extra) * 4 > sp.num_tokens:
        return None
    from sglang.srt.model_executor.forward_context import get_attn_backend

    backend = get_attn_backend()
    md = getattr(backend, "forward_metadata", None)
    if (
        md is None
        or md.cache_seqlens_int32 is None
        or md.cache_seqlens_int32.shape[0] != len(q_lens)
        or md.cu_seqlens_k is None
    ):
        return None
    kv_lens = [int(p) + q for p, q in zip(prefix, q_lens)]
    cpu = fb.seq_lens_cpu
    if cpu is not None and [int(x) for x in cpu.tolist()] != kv_lens:
        return None
    if md.mixed_prefill_reqs >= 0 or cpu is None:
        mode = 1  # trailing one-token requests take their own path
    if fv is not None and fv.active.lean is not None:
        mode = 1
    return Tail(sp, q_lens, extra, backend, mode)


def _store_kv(att, backend, qkv, positions, fb):
    """Store every row's K/V as ErgoAttention.forward would; return Q."""
    E = _ergo()
    if E._PREFILL_QK_ROPE_KV:
        q = att._prefill_norm_rope_store_kv(qkv, positions, fb)
        if q is not None:
            return q
    qs, kvs = att.wqkv.q_proj_shard_size, att.wqkv.kv_proj_shard_size
    if E._FUSE_QK_NORM:
        q, k = E.fused_qk_rmsnorm_from_qkv(
            qkv,
            att.q_norm.weight,
            att.k_norm.weight,
            att.q_norm.eps,
            q_size=qs,
            k_size=kvs,
            head_dim=att.head_dim,
        )
        v = qkv[:, qs + kvs :]
    else:
        q, k, v = qkv.split([qs, kvs, kvs], dim=-1)
        q, k = att._norm_heads(q, att.q_norm), att._norm_heads(k, att.k_norm)
    layer = att.attn
    shape = (-1, layer.tp_k_head_num, layer.qk_head_dim)
    k, v = k.view(shape), v.view(shape)
    n = fb.out_cache_loc.shape[0]
    backend._fused_fp8_qkv_kv_cache(None, k[:n], v[:n], layer, fb)
    fv = _fused()
    if fv is not None:
        fp = fv.active
        saved = backend.forward_metadata
        backend.forward_metadata = fp.metadata
        try:
            backend._fused_fp8_qkv_kv_cache(
                None, k[fp.prefill_rows :], v[fp.prefill_rows :], layer, fp.attn_batch
            )
        finally:
            backend.forward_metadata = saved
    return q


def _attention(tail, att, qkv, positions, fb):
    """Attention output of the kept rows, [k, width]."""
    backend, layer, dev = tail.backend, att.attn, qkv.device
    width = layer.tp_q_head_num * layer.v_head_dim
    if tail.mode == 1:
        E = _ergo()
        q = None
        if E._PREFILL_QK_ROPE_KV:
            q = att._prefill_norm_rope_store_kv(qkv, positions, fb)
        if q is not None:
            out = layer(q, None, None, fb, save_kv_cache=False)
        else:
            qs, kvs = att.wqkv.q_proj_shard_size, att.wqkv.kv_proj_shard_size
            q, k, v = qkv.split([qs, kvs, kvs], dim=-1)
            q = att._norm_heads(q, att.q_norm)
            k = att._norm_heads(k, att.k_norm)
            out = layer(q, k, v, fb)
        return out.reshape(-1, width).index_select(0, tail.keep_t)

    q = _store_kv(att, backend, qkv, positions, fb).reshape(-1, width)
    md = backend.forward_metadata
    use_gen = backend._pf_ctx_use_gen_kernel(fb, layer.tp_q_head_num, tail.n)
    t_lens = [min(n, 2 if use_gen else _TAIL_Q) for n in tail.q_lens]
    idx, last, end, acc = [], [], 0, 0
    for n, t in zip(tail.q_lens, t_lens):
        end += n
        acc += t
        idx.extend(range(end - t, end))
        last.append(acc - 1)
    cu = [0, *itertools.accumulate(t_lens)]
    meta = _h2d(idx + last, dev)
    cu_q = _h2d(cu, dev, torch.int32)
    qt = q.index_select(0, meta[:acc])
    kind = "gen" if use_gen else "ctx"
    sub = copy.copy(md)
    sub.cu_seqlens_q, sub.max_seq_len_q = cu_q, max(t_lens)
    sub.ctx_use_gen_kernel = use_gen
    if hasattr(sub, "cu_seqlens_q_host"):
        sub.cu_seqlens_q_host = cu
    prev = fb._attn_output
    backend.forward_metadata = sub
    fb._attn_output = None
    try:
        o = backend.forward_extend(qt, None, None, layer, fb, save_kv_cache=False)
    finally:
        backend.forward_metadata = md
        fb._attn_output = prev
    o = o.reshape(acc, width)
    tail.kind = kind
    _log_once(
        "att" + kind, "Ergo last rows: %s attention on %d of %d rows", kind, acc, tail.n
    )
    out = o.index_select(0, meta[acc:])
    fv = _fused()
    if fv is not None:
        fp = fv.active
        # verify_attention writes at rows [prefill_rows, +rows) of its output.
        scratch = q.new_empty((tail.n + fp.rows, width))
        fv.verify_attention(fp, layer, q, None, None, scratch)
        return torch.cat((out, scratch[tail.n :]))
    return out


def _kept_residual(tail, res):
    """This rank's rows of the kept residual rows in the compact layout."""
    sp, small = tail.sp, tail.small
    R, W = sp.rows, sp.group.world_size
    cuts = [bisect.bisect_left(tail.keep, r * R) for r in range(W)] + [tail.k]
    cap = max(b - a for a, b in zip(cuts, cuts[1:]))
    r = sp.group.rank_in_group
    mine = [i - sp.first_row for i in tail.keep[cuts[r] : cuts[r + 1]]]
    buf = res.new_zeros((cap, res.shape[1]))
    if mine:
        buf[: len(mine)] = res.index_select(0, _h2d(mine, res.device))
    got = layernorm_sp.all_gather_token_rows(buf, group=sp.group)
    local = res.new_zeros((small.rows, res.shape[1]))
    if tail.live:
        order = []
        for j in range(small.first_row, small.first_row + tail.live):
            o = bisect.bisect_right(cuts, j) - 1
            order.append(o * cap + j - cuts[o])
        local[: tail.live] = got.index_select(0, _h2d(order, res.device))
    return local


def last_layer(tail, block, res, x, next_norm, positions, fb):
    E = _ergo()
    sp, small, att = tail.sp, tail.small, block.attention
    dev = x.device
    tail.keep_t = _h2d(tail.keep, dev)
    small.live_rows = _h2d([tail.live], dev, torch.int32)
    peer = att._use_sp_peer(sp, x)
    qkv = att._project_qkv(x, sp)
    o = _attention(tail, att, qkv, positions, fb)
    if AUDIT is not None:
        AUDIT("last_attn", o, tail, att, qkv, positions, fb)
    del qkv
    padded = o.new_zeros((small.num_tokens, o.shape[1]))
    padded[: tail.k] = o
    # The same projection and reduction the full pass takes.
    with _fp32_reduction():
        if peer:
            heads = att.sp_peer.wo(padded, small.num_tokens)
            a = E._sp_peer_linear(att.sp_peer, heads, att.wo_full)
        else:
            a = small.row_parallel(att.wo, padded)
    r = _kept_residual(tail, res)
    r, ffn_in = E._blend(
        a, r, block.post_attention_norm, block.post_attention_residual, block.ffn_norm
    )
    ff = block.feed_forward
    with _fp32_reduction():
        sh, routed = ff.seq_parallel_parts(ffn_in, small)
    out = ff.moe_output(sh, routed, ffn_in.dtype)
    _, tail.out = E._blend(
        out, r, block.post_ffn_norm, block.post_ffn_residual, next_norm
    )
    _log_once("last", "Ergo last rows: finishing %d of %d rows", tail.k, sp.num_tokens)
    if AUDIT is not None:
        AUDIT("last_out", tail, block, res, x, next_norm, positions, fb)
