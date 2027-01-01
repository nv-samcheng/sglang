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
SGLANG_OPT_ERGO_CTX_FA4_WIDE
    With SGLANG_OPT_ERGO_CTX_FA4, also serve passes of more than 1M KV rows or
    8 requests, in groups that each fit those limits.

SGLANG_ERGO_SP_PEER_DIRECT_BF16
    Peer-exchange projections round to BF16 in the GEMM epilogue
    (layers/communication/ergo_sp_direct.py).

`setup` installs these on the model's instances, so any driver that runs the
layers through `_seq_shard`, `_embed`, `layers[i](...)` and `sp.gather_outputs`
gets them. Every decision below depends only on host values that all ranks share.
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
    "wide": bool(FA4_WIDE),
}
# Diagnostic observer: called as AUDIT(kind, ...) with same-input operands.
AUDIT = None

# Below 512 rows cuBLAS may split the K of the 40960 -> 8192 projection. Padding
# smaller shards keeps every row on the unsplit kernel the full pass would use.
_FC_PAD_ROWS = 512
# Query rows per request the pruned attention computes. More than 16 keeps FA4
# on the two-stage kernel of the full pass.
_TAIL_Q = 32
_TAIL_ALIGN = 64
_FA4_KV_LIMIT = 1 << 20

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
        _widen_fa4(backend)
    if LAST_ROWS:
        why = _last_unsupported(lm, backend)
        if why:
            logger.warning("SGLANG_OPT_ERGO_PREFILL_LAST_ROWS not used: %s", why)
        else:
            st.last_ok = True
            if LAST_ROWS == 2 and getattr(backend, "_bf16q_fp8kv_ctx_fa4", 0):
                _watch_fa4(backend)
                _prewarm_fa4(m.tok_embeddings.weight.device)
    ex = getattr(m.layers[0].attention, "sp_peer", None)
    if DIRECT and ex is not None:
        _install_direct(ex)
    if m.seq_parallel:
        _install(m, st)
    _log_once(
        "setup",
        "Ergo prefill savings: draft fc rows %s, peer embed %s, strict norms %d, "
        "last rows %d, wide FA4 %s",
        st.projector is not None,
        st.embed is not None,
        STRICT_NORMS,
        LAST_ROWS if st.last_ok else 0,
        getattr(backend, "_ergo_fa4_wide", False),
    )


def _install_direct(ex):
    from sglang.srt.layers.communication.ergo_sp_direct import DirectBF16

    E = _ergo()
    stock = E._sp_peer_linear
    ex.direct = DirectBF16(ex.storage.device)

    def linear(x, weight):
        direct = ex.direct
        if direct is not None:
            out = direct(x, weight)
            if out is not None:
                return out
        return stock(x, weight)

    E._sp_peer_linear = linear


def _install(m, st):
    seq_shard, stock_embed = m._seq_shard, m._embed

    def shard(fb, num_tokens):
        sp = seq_shard(fb, num_tokens)
        if sp is None:
            return None
        tail = plan(m, fb, sp) if st.last_ok else None
        project = (
            st.projector is not None
            and ON["fc"]
            and sp.num_tokens >= FC_MIN_TOKENS
            and projects(fb.forward_mode, fb.capture_hidden_mode)
        )
        if tail is None and not project:
            return sp
        stock = sp.gather_outputs
        sp.ergo_tail = tail

        def gather_outputs(hidden, aux):
            if tail is not None and tail.pending is not None:
                args, tail.pending = tail.pending, None
                last_layer(tail, *args)
            out = outputs(
                m,
                fb,
                sp,
                hidden,
                aux,
                tail if tail is not None and tail.out is not None else None,
            )
            return stock(hidden, aux) if out is None else out

        sp.gather_outputs = gather_outputs
        return sp

    m._seq_shard = shard
    if st.embed is not None:

        def embed_rows(input_ids, input_embeds, sp):
            if sp is not None:
                x = embed(m, input_ids, input_embeds, sp)
                if x is not None:
                    return x
            return stock_embed(input_ids, input_embeds, sp)

        m._embed = embed_rows
    if STRICT_NORMS or st.last_ok:
        last = len(m.layers) - 1
        for lid, layer in enumerate(m.layers):
            if STRICT_NORMS or lid == last:
                layer.forward = _layer_forward(layer, lid == last and st.last_ok)


def _layer_forward(layer, last):
    stock = layer.forward

    def forward(res, x, next_norm, pos, fb, sp=None, **kw):
        if sp is None:
            return stock(res, x, next_norm, pos, fb, sp, **kw)
        if last:
            tail = getattr(sp, "ergo_tail", None)
            if tail is not None:
                # Finished in gather_outputs, on the stream that gathers.
                tail.pending = (layer, res, x, next_norm, pos, fb)
                return res, x
        if ON["norm"]:
            return block(layer, res, x, next_norm, pos, fb, sp)
        return stock(res, x, next_norm, pos, fb, sp, **kw)

    return forward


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


def outputs(model, fb, sp, hidden, aux, tail):
    """(hidden, aux) of every token, or None to take the stock gather."""
    st = model.__dict__.get("_prefill_opt")
    if st is None:
        return None
    project = (
        st.projector is not None
        and ON["fc"]
        and aux
        and sp.num_tokens >= FC_MIN_TOKENS
        and projects(fb.forward_mode, fb.capture_hidden_mode)
    )
    if not project and tail is None:
        return None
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

    def __init__(self, sp, q_lens, kv_lens, extra, backend, mode):
        self.sp, self.q_lens, self.kv_lens = sp, q_lens, kv_lens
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
    if mode == 2:
        backend._ergo_fa4_served = False
    return Tail(sp, q_lens, kv_lens, extra, backend, mode)


def _fa4_call(q, kv, table, cu_q, cu_k, q_lens, kv_lens, s1, s2, splits, out):
    from sglang.kernels.ops.attention.bf16_causal_context import flat
    from sglang.kernels.ops.attention.flash_attn.cute.interface import _flash_attn_fwd

    shape = (len(kv_lens), 1)
    one = torch.ones(shape, device=q.device, dtype=torch.float32)
    scale = torch.full(shape, s2, device=q.device, dtype=torch.float32)
    key, value = flat(kv[0], kv[1], table, cu_k, kv_lens)
    y, _ = _flash_attn_fwd(
        q,
        key,
        value,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        max_seqlen_q=max(q_lens),
        max_seqlen_k=max(kv_lens),
        softmax_scale=s1,
        causal=True,
        out=out,
        q_descale=one,
        k_descale=one,
        v_descale=scale,
        pack_gqa=False,
        num_splits=splits,
        _bf16_context_descale=True,
    )
    return y


def _prewarm_fa4(device):
    """Compile the split and unsplit kernels before serving."""
    kv = torch.zeros((16, 1, 64, 128), dtype=torch.uint8, device=device)
    kv = kv.view(torch.float8_e4m3fn)
    table = torch.arange(16, dtype=torch.int32, device=device).view(1, 16)
    for t in (8, _TAIL_Q):
        q = torch.zeros((t, 8, 128), dtype=torch.bfloat16, device=device)
        cu_q = torch.tensor([0, t], dtype=torch.int32, device=device)
        cu_k = torch.tensor([0, 1024], dtype=torch.int32, device=device)
        for s in (1, 4):
            _fa4_call(q, (kv, kv), table, cu_q, cu_k, [t], [1024], 0.1, 1.0, s, None)
    torch.cuda.synchronize()


def kv_groups(kv_lens, limit=_FA4_KV_LIMIT, max_reqs=8):
    """Contiguous request groups of at most `limit` KV rows, balanced."""
    total = sum(kv_lens)
    parts = max(-(-total // limit), -(-len(kv_lens) // max_reqs))
    while True:
        target = total / parts
        groups, start, acc = [], 0, 0
        for i, n in enumerate(kv_lens):
            if i > start and (
                acc + n > limit
                or i - start >= max_reqs
                or (acc + n / 2 > target and len(groups) < parts - 1)
            ):
                groups.append((start, i))
                start, acc = i, 0
            acc += n
        groups.append((start, len(kv_lens)))
        if len(groups) <= parts or parts >= len(kv_lens):
            return groups
        parts += 1


def _widen_fa4(backend):
    """Serve oversized passes through the backend's own FA4 call, group by group."""
    if not getattr(backend, "_bf16q_fp8kv_ctx_fa4", 0):
        logger.warning("SGLANG_OPT_ERGO_CTX_FA4_WIDE needs SGLANG_OPT_ERGO_CTX_FA4")
        return
    from sglang.kernels.ops.attention.bf16_causal_context import try_causal_context

    inner = backend._try_bf16q_fp8kv_ctx_fa4

    def wide(q, kv_cache, page_table, fb, s1, s2, out):
        res = inner(q, kv_cache, page_table, fb, s1, s2, out)
        if res is not None or not ON["wide"]:
            return res
        md = backend.forward_metadata
        qs, ps = fb.extend_seq_lens_cpu, fb.extend_prefix_lens_cpu
        lens = backend._extend_seq_lens_cpu(fb, md.cache_seqlens_int32)
        if qs is None or ps is None or lens is None or page_table is None:
            return None
        if len(lens) <= 8 and sum(lens) <= _FA4_KV_LIMIT:
            return None  # declined for another reason
        if (
            len(qs) != len(lens)
            or len(ps) != len(lens)
            or sum(qs) != q.shape[0]
            or min(qs) < 2
            or max(lens) > _FA4_KV_LIMIT
            or fb.forward_mode != ForwardMode.EXTEND
            or fb.spec_info is not None
            or backend._draft_kv_ring is not None
            or backend.q_data_type != torch.bfloat16
            or envs.SGLANG_SKIP_SOFTMAX_PREFILL_THRESHOLD_SCALE_FACTOR.get()
            or torch.cuda.is_current_stream_capturing()
            or (
                is_in_breakable_cuda_graph()
                and not backend._allow_bf16q_context_replay(q, out, fb)
            )
        ):
            return None
        cu_q, cu_k = [0, *itertools.accumulate(qs)], [0, *itertools.accumulate(lens)]
        groups = kv_groups(lens)
        # Every group must be one the reviewed call accepts.
        if any(not 256 <= cu_q[b] - cu_q[a] <= 16384 for a, b in groups):
            return None
        y = out if out is not None else torch.empty_like(q)
        for a, b in groups:
            sl = slice(cu_q[a], cu_q[b])
            r = try_causal_context(
                q[sl],
                kv_cache,
                page_table[a:b],
                y[sl],
                md.cu_seqlens_q[a : b + 1] - cu_q[a],
                md.cu_seqlens_k[a : b + 1] - cu_k[a],
                list(qs[a:b]),
                list(ps[a:b]),
                lens[a:b],
                s1,
                s2,
                backend._bf16q_fp8kv_ctx_fa4,
            )
            if r is None:
                return None
        _log_once(
            "wide",
            "Ergo wide FA4: %d requests, %d KV rows, %d groups",
            len(lens),
            cu_k[-1],
            len(groups),
        )
        return y

    backend._try_bf16q_fp8kv_ctx_fa4 = wide
    backend._ergo_fa4_wide = True


def _tail_splits(batch, kv_max):
    # 8 heads per request over 152 SMs; at least 1K KV rows per split.
    return max(1, min(32, 152 // (8 * batch), kv_max // 1024))


def _watch_fa4(backend):
    """Note whether FA4 served the full pass's global layers."""
    inner = backend._try_bf16q_fp8kv_ctx_fa4

    def watched(*args, **kwargs):
        res = inner(*args, **kwargs)
        backend._ergo_fa4_served = res is not None
        return res

    backend._try_bf16q_fp8kv_ctx_fa4 = watched
    backend._ergo_fa4_served = False


def _fa4_ok(backend, layer, fb, tail):
    # Follow the context kernel the earlier global layers of this pass took.
    if not getattr(backend, "_bf16q_fp8kv_ctx_fa4", 0) or not getattr(
        backend, "_ergo_fa4_served", False
    ):
        return False
    if layer.tp_q_head_num != 8 or layer.tp_k_head_num != 1 or backend.page_size != 64:
        return False
    s1, s2 = backend._get_bmm_scales(layer, 1.0)
    return (
        isinstance(s1, float)
        and isinstance(s2, float)
        and max(tail.kv_lens) <= _FA4_KV_LIMIT
    )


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
    if not use_gen and _fa4_ok(backend, layer, fb, tail):
        kind = "fa4"
        kc, vc = backend.kv_layers.read(layer.layer_id).kv()
        kv = backend._reshape_paged_kv_cache(kc, vc, layer, layer.head_dim)
        table = backend._get_layer_page_table(layer, fb)
        s1, s2 = backend._get_bmm_scales(layer, 1.0)
        q3 = qt.view(acc, layer.tp_q_head_num, layer.head_dim)
        o = torch.empty_like(q3)
        groups = kv_groups(tail.kv_lens)
        for a, b in groups:
            kvl = tail.kv_lens[a:b]
            if len(groups) == 1:
                cq, ck = cu_q, md.cu_seqlens_k
            else:
                cq = cu_q[a : b + 1] - cu[a]
                ck = md.cu_seqlens_k[a : b + 1] - sum(tail.kv_lens[:a])
            sl = slice(cu[a], cu[b])
            _fa4_call(
                q3[sl],
                kv,
                table[a:b],
                cq,
                ck,
                t_lens[a:b],
                kvl,
                s1,
                s2,
                _tail_splits(b - a, max(kvl)),
                o[sl],
            )
        o = o.view(acc, width)
    else:
        kind = "gen" if use_gen else "ctx"
        sub = copy.copy(md)
        sub.cu_seqlens_q, sub.max_seq_len_q = cu_q, max(t_lens)
        sub.ctx_use_gen_kernel = use_gen
        if hasattr(sub, "cu_seqlens_q_host"):
            sub.cu_seqlens_q_host = cu
        fa4 = getattr(backend, "_bf16q_fp8kv_ctx_fa4", 0)
        prev = fb._attn_output
        backend.forward_metadata = sub
        fb._attn_output = None
        if fa4:
            backend._bf16q_fp8kv_ctx_fa4 = 0
        try:
            o = backend.forward_extend(qt, None, None, layer, fb, save_kv_cache=False)
        finally:
            backend.forward_metadata = md
            fb._attn_output = prev
            if fa4:
                backend._bf16q_fp8kv_ctx_fa4 = fa4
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
            a = E._sp_peer_linear(att.sp_peer.wo(padded, small.num_tokens), att.wo_full)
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
