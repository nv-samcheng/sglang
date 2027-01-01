"""SGLANG_OPT_ERGO_DRAFT: faster stages of the TP8 Ergo DSpark draft graph on SM103.

The value is "1" (the tuned set), "all" or a comma list of stages:
  attn   trtllm-gen instead of Prims-TS from `tg_min` requests up
  ar     all-reduce + residual + RMSNorm from `ar_min` to `ar_max` rows (two-shot from 8 rows)
  embed  embedding lookup, exchange, BF16 cast and first RMSNorm in one kernel
  walk   Markov walk whose token selection also loads the next w1 row
  fused  the whole Markov walk in one launch up to `fused_max` requests
  glue   the sampler's per-request parameters in one kernel
  qkv, o, up, down   projections on sgl_nvidia_mega.ergo.dchain (models/ergo_draft_proj.py)
SGLANG_OPT_ERGO_DRAFT_CFG overrides knobs as a JSON object. Calls a stage does not
cover run the stock path. Everything attaches from the end of models/dflash.py.
"""

import functools
import json
import logging
import os

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

PROJ = ("qkv", "o", "up", "down")
ALL = ("attn", "ar", "embed", "walk", "glue", "fused", *PROJ)
TUNED = ("attn", "ar", "embed", "walk", "glue", "fused", "qkv", "up")
DEFAULTS = dict(
    tg_min=3,  # smallest batch on trtllm-gen
    tg_splits=0,  # KV splits per request on trtllm-gen (0 = FlashInfer's choice)
    tg_scale=0.0,  # or a multiple of FlashInfer's choice
    ar_min=1,
    ar_max=512,
    ar_c=8,  # CTAs per row up to 64 rows (8 keeps the stock norm tree)
    ar_c2=8,  # CTAs per row above 64 rows
    ar_f=3,  # 1 = early PDL release, 2 = multicast, 4 = one-shot (always below 8 rows)
    embed_max=512,
    walk_max=256,
    fused_max=16,
    fused_fma=3,  # up to this many requests the fused walk uses FMAs
    qkv_min=1, qkv_max=512, qkv_split=0,
    o_min=1, o_max=256, o_early=None, o_split=0,
    up_min=1, up_max=512, up_early=None, up_split=0,
    down_min=1, down_max=256, down_early=None, down_split=0,
)
HIDDEN, VOCAB, WIDTH, RANK = 8192, 262144, 32768, 256
FUSED_CAP = 32


def _parse(s):
    s = s.replace(" ", "")
    if s in ("1", "all"):
        return frozenset(TUNED if s == "1" else ALL)
    got = frozenset(p for p in s.split(",") if p and p != "0")
    if got - set(ALL):
        raise ValueError(f"SGLANG_OPT_ERGO_DRAFT: unknown stages {sorted(got - set(ALL))}")
    return got


def _merge(base, extra):
    unknown = set(extra) - set(DEFAULTS) - {"on"}
    if unknown:
        raise ValueError(f"Unknown SGLANG_OPT_ERGO_DRAFT_CFG keys {sorted(unknown)}")
    cfg = {**base, **extra}
    if isinstance(cfg["on"], str):
        cfg["on"] = _parse(cfg["on"])
    return cfg


CFG = _merge({**DEFAULTS, "on": _parse(envs.SGLANG_OPT_ERGO_DRAFT.get())},
             json.loads(envs.SGLANG_OPT_ERGO_DRAFT_CFG.get() or "{}"))  # fmt: skip
try:
    from sglang.srt import g13_cross as _cross  # A/B harness only
except ImportError:
    _cross = None
# The A/B harness gives each captured draft graph its own {"draft": {...}} cfg.
EXPERIMENT = _cross is not None and _cross.ENABLED and any("draft" in c for c in _cross.cfgs("draft"))
ENABLED = bool(CFG["on"]) or EXPERIMENT

_state = None  # _Draft once installed; False when unsupported
_ns = None
_sampler = None


def _cfg():
    if EXPERIMENT and _cross.SCOPE == "draft" and _cross.ACTIVE_CFG:
        return _merge(CFG, _cross.ACTIVE_CFG.get("draft", {}))
    return CFG


def _wanted(stage):
    return stage in CFG["on"] or (
        EXPERIMENT and any(stage in _merge(CFG, c.get("draft", {}))["on"] for c in _cross.cfgs("draft"))
    )


def _hit(tag):
    if _cross is not None:
        _cross.hit(tag)


def _pick(v, n):
    """A knob is a value or a list of [max_n, value]; the first fitting entry applies."""
    if isinstance(v, list):
        for hi, val in v:
            if n <= hi:
                return val
        return v[-1][1]
    return v


def _all_ok(group, ok):
    flag = torch.tensor([0 if ok else 1], dtype=torch.int64)
    torch.distributed.all_reduce(flag, group=group)
    return int(flag) == 0


def _rel(a, b):
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def _differ(a, b):
    return int((a.contiguous().view(torch.int16) != b.contiguous().view(torch.int16)).sum())


class _Draft:
    def __init__(self, model):
        from sglang.kernels.jit.utils import load_jit
        from sglang.srt.distributed.device_communicators.configs.custom_all_reduce_v2 import (
            get_all_reduce_config,
        )

        self.model = model
        self.lease = lease = model._ar_norm_lease
        c = get_all_reduce_config(lease.world_size)
        self.comm = lease.get_communicator(push_blocks=c.num_push_blocks, pull_blocks=c.num_pull_blocks)
        self.pg = lease.group  # the attention-TP group under attention DP
        slot = lease.capacity.push_slot_bytes
        self.ar_cap = slot // (2 * HIDDEN * 2) * 8
        self.embed_cap = (slot * 8 - 128) // (HIDDEN * 2)
        self.dev = model.norm.weight.device
        self.ar = self.embed = self.walk = False
        self.fused = None
        self.k = None
        if _wanted("ar") or _wanted("embed"):
            self.k = load_jit(
                "ergo_draft_v2",
                cuda_files=["distributed/fused_all_reduce/push/ergo_draft.cuh"],
                cuda_wrappers=[(n, f"ergo_draft::Kernels::{n}") for n in ("ar_norm", "embed_norm")],
            )
        if _wanted("ar"):
            self.ar = self._check_ar()
        if _wanted("embed"):
            self.embed = self._setup_embed()
        self.proj = None
        if any(_wanted(p) for p in PROJ):
            try:
                from sglang.srt.models.ergo_draft_proj import Proj

                proj = Proj(model, _hit)
            except Exception:  # noqa: BLE001 - optional kernels
                logger.exception("Ergo draft: projections unavailable")
                proj = None
            self.proj = proj if _all_ok(self.pg, proj is not None and proj.ok) else None
        if _wanted("walk") or _wanted("fused"):
            self.walk = _all_ok(self.pg, self._walk_ok())

    # ---- all-reduce + norm ----
    def ar_norm(self, partial, residual, norm, cluster, flags):
        partial = partial.contiguous()
        out, res = torch.empty_like(residual), torch.empty_like(residual)
        self.k.ar_norm(self.comm, out, partial, residual, res, norm.weight, float(norm.variance_epsilon),
                       cluster, flags)  # fmt: skip
        return out, res

    def _check_ar(self):
        from sglang.kernels.ops.communication.fused_all_reduce import push

        norm = self.model.norm
        g = torch.Generator(device=self.dev).manual_seed(100 + self.lease.rank)
        s = torch.Generator(device=self.dev).manual_seed(7)
        bad = 0
        for rows in (7, 14, 56):
            x = torch.randn(rows, HIDDEN, device=self.dev, generator=g).bfloat16()
            r = torch.randn(rows, HIDDEN, device=self.dev, generator=s).bfloat16()
            x[:, :64] = 0  # exact zero sums
            r[:, :32] = -0.0
            ref = push.all_reduce_residual_norm(self.comm, x, r, norm.weight, norm.variance_epsilon,
                                                cluster_size=8, two_shot=False, residual_out=torch.empty_like(r))  # fmt: skip
            for flags in (5, 7) if rows < 8 else (0, 3, 7):
                got = self.ar_norm(x, r, norm, 8, flags)
                bad += _differ(got[0], ref[0]) + _differ(got[1], ref[1])
            if rows < 8:
                continue
            for c in (4, 2, 1):
                got = self.ar_norm(x, r, norm, c, 1)
                bad += _differ(got[1], ref[1]) + int(not _rel(got[0], ref[0]) < 5e-3)
        rows = min(self.ar_cap, 512) - 3  # more CTAs than one wave
        x = torch.randn(rows, HIDDEN, device=self.dev, generator=g).bfloat16()
        r = torch.randn(rows, HIDDEN, device=self.dev, generator=s).bfloat16()
        ref = torch.cat([push.all_reduce_residual_norm(
            self.comm, xs, rs, norm.weight, norm.variance_epsilon, cluster_size=8, two_shot=False,
            residual_out=torch.empty_like(rs))[1] for xs, rs in zip(x.split(64), r.split(64))])  # fmt: skip
        for c in (8, 4):
            bad += _differ(self.ar_norm(x, r, norm, c, 1)[1], ref)
        ok = _all_ok(self.pg, bad == 0)
        if not ok:
            logger.warning("Ergo draft: all-reduce self-check failed (%d), keeping stock", bad)
        return ok

    # ---- embedding ----
    def embed_norm(self, ids):
        norm = self.model.layers[0].input_layernorm
        res = torch.empty((ids.shape[0], HIDDEN), dtype=torch.bfloat16, device=self.dev)
        out = torch.empty_like(res)
        self.k.embed_norm(self.comm, ids, self.model.embed_tokens.weight, self.hot, self.hot_id, res, out,
                          norm.weight, float(norm.variance_epsilon))  # fmt: skip
        return out, res

    def _setup_embed(self):
        from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
        from sglang.srt.runtime_context import get_spec
        from sglang.srt.speculative.dspark_components.dspark_config import resolve_runtime_config

        m, e = self.model, self.model.embed_tokens
        w = getattr(e, "weight", None)
        ok = (
            type(e) is VocabParallelEmbedding
            and m._embed_cast_dtype == torch.bfloat16
            and e.tp_size == 8
            and list(e.tp_group.ranks) == torch.distributed.get_process_group_ranks(self.pg)
            and e.output_dtype is None
            and w.dtype == torch.float32
            and tuple(w.shape) == (WIDTH, HIDDEN)
            and w.is_contiguous()
            and e.num_embeddings_padded == e.org_vocab_size == VOCAB
            and e.shard_indices.org_vocab_start_index == self.lease.rank * WIDTH
        )
        if not _all_ok(self.pg, ok):
            logger.warning("Ergo draft: unsupported embedding, keeping stock")
            return False
        # The wire escape 0x7f817f81 must not occur in the table.
        clash = False
        for part in w.data.split(2048):
            clash |= bool((part.bfloat16().view(torch.int32) == 0x7F817F81).any())
        if not _all_ok(self.pg, not clash):
            return False
        try:
            self.hot_id = int(resolve_runtime_config(
                draft_hf_config=m.config,
                speculative_num_draft_tokens=get_spec().speculative_num_draft_tokens,
                target_vocab_size=VOCAB,
            ).mask_token_id)  # fmt: skip
        except Exception:  # noqa: BLE001 - the cached row is optional
            self.hot_id = -1
        if not 0 <= self.hot_id < VOCAB:
            self.hot_id = -1
        self.hot = e(torch.tensor([max(self.hot_id, 0)], device=self.dev)).bfloat16().view(-1).contiguous()
        g = torch.Generator().manual_seed(0)
        ids = torch.randint(0, VOCAB, (70,), generator=g)
        ids[1::7] = max(self.hot_id, 0)
        ids[2:10:2] = torch.arange(4) * WIDTH
        ids = ids.to(self.dev)
        ref = e(ids).bfloat16()
        out, res = self.embed_norm(ids)
        _, res1 = self.embed_norm(torch.full((14,), max(self.hot_id, 0), device=self.dev))
        ok = (_differ(res, ref) == 0 and _differ(res1, self.hot.expand(14, -1)) == 0
              and _rel(out, m.layers[0].input_layernorm(ref.clone())) < 5e-3)  # fmt: skip
        ok = _all_ok(self.pg, ok)
        if not ok:
            logger.warning("Ergo draft: embedding self-check failed, keeping stock")
        return ok

    # ---- forward ----
    def forward(self, cfg, ids, positions, fb):
        from sglang.srt.runtime_context import get_forward

        m, rows, on = self.model, ids.shape[0], cfg["on"]
        ar = ("ar" in on and self.ar and max(1, cfg["ar_min"]) <= rows <= min(cfg["ar_max"], self.ar_cap))
        embed = ("embed" in on and self.embed and 0 < rows <= min(cfg["embed_max"], self.embed_cap)
                 and ids.dim() == 1 and ids.is_contiguous() and ids.dtype in (torch.int32, torch.int64))  # fmt: skip
        proj = self.proj if self.proj is not None and any(p in on for p in PROJ) else None
        if not (ar or embed or proj) or get_forward().sp_active:
            return None
        layers = m.layers
        if embed:
            x, res = self.embed_norm(ids)
            _hit("d_embed")
        else:
            res = m.embed_tokens(ids).to(m._embed_cast_dtype)
            x = layers[0].input_layernorm(res)
        if ar:
            cluster = _pick(cfg["ar_c"] if rows <= 64 else cfg["ar_c2"], rows)
            flags = _pick(cfg["ar_f"], rows) | (4 if rows < 8 else 0)
            if flags & 4 and rows > self.ar_cap // 4:
                flags &= 3

            def boundary(partial, res, norm):
                return self.ar_norm(partial, res, norm, cluster, flags)

            _hit("d_ar")
        else:
            comm = m._ar_norm_comm(res)
            if comm is None:  # the unfused layer loop, without the projection stages
                for i, layer in enumerate(layers):
                    if i:
                        x, res = layer.input_layernorm(x, res)
                    x, res = layer.post_attention_layernorm(layer.self_attn(positions, x, fb), res)
                    x = layer.mlp(x)
                return m.norm(x, res)[0]
            from sglang.kernels.ops.communication.fused_all_reduce import push

            def boundary(partial, res, norm):
                return push.all_reduce_residual_norm(
                    comm, partial.contiguous(), res, norm.weight, norm.variance_epsilon,
                    cluster_size=8, two_shot=False, residual_out=torch.empty_like(res),
                )  # fmt: skip

        for i, layer in enumerate(layers):
            attn, mlp = layer.self_attn, layer.mlp
            partial = None if proj is None else proj.attention(cfg, attn, positions, x, fb)
            if partial is None:
                attn.skip_o_proj_all_reduce = True
                try:
                    partial = attn(positions=positions, hidden_states=x, forward_batch=fb)
                finally:
                    attn.skip_o_proj_all_reduce = False
            x, res = boundary(partial, res, layers[i].post_attention_layernorm)
            partial = None if proj is None else proj.mlp(cfg, mlp, x)
            if partial is None:
                mlp.skip_down_all_reduce = True
                try:
                    partial = mlp(x)
                finally:
                    mlp.skip_down_all_reduce = False
            x, res = boundary(partial, res, layers[i + 1].input_layernorm if i + 1 < len(layers) else m.norm)
        return x

    # ---- Markov walk ----
    def _walk_ok(self):
        from sglang.srt.distributed.device_communicators.vocab_gather import NVLinkVocabGather
        from sglang.srt.models.dspark import VanillaMarkov

        h = getattr(self.model, "markov_head", None)
        if type(h) is not VanillaMarkov or h.vocab_shard is None:
            return False
        sh, w1, w2 = h.vocab_shard, h.markov_w1.weight, h.markov_w2.weight
        return (
            sh.width == WIDTH
            and sh.start == self.lease.rank * WIDTH
            and h._w2_rows == slice(sh.start, sh.start + WIDTH)
            and isinstance(sh.gather, NVLinkVocabGather)
            and sh.gather.world_size == 8
            and type(h.markov_w1) is torch.nn.Embedding
            and h.markov_w1.max_norm is None
            and h.step_logits_activation is None
            and h.step_softcap is None
            and h.step_vocab_limit is None
            and all(tuple(w.shape) == (VOCAB, RANK) and w.dtype == torch.bfloat16 and w.is_contiguous()
                    for w in (w1, w2))
        )  # fmt: skip


class _FusedWalk:
    """csrc/speculative/ergo_walk.cuh and its mailbox. Built collectively."""

    def __init__(self, st, gamma):
        from sglang.kernels.jit.utils import load_jit
        from sglang.srt.distributed.device_communicators.symm_workspace import SymmetricBuffer

        self.gamma, self.rank, self.dev, self.ok = gamma, st.lease.rank, st.dev, False
        h = st.model.markov_head
        self.w1, self.w2 = h.markov_w1.weight.data, h.markov_w2.weight.data[h._w2_rows]
        try:
            self.k = load_jit("ergo_walk_v1", str(gamma), cuda_files=["speculative/ergo_walk.cuh"],
                              cuda_wrappers=[(n, f"ergo_walk::{n}<{gamma}>") for n in ("run", "fits")],
                              cuda_arch_policy="specific")  # fmt: skip
            fits = bool(self.k.fits())
        except Exception:  # noqa: BLE001 - optional kernel
            logger.exception("Ergo draft: fused walk unavailable")
            fits = False
        # A grid that needs 128 SMs at once cannot share the GPU with a concurrent prefill.
        fits = fits and not os.environ.get("SGLANG_OPT_ERGO_PD_OVERLAP")
        if not _all_ok(st.pg, fits and st.lease.has_multicast):
            logger.warning("Ergo draft: fused walk off (kernel or multicast unavailable)")
            return
        shape = (FUSED_CAP, gamma, 256)
        self.buf = SymmetricBuffer(st.pg, self.dev, FUSED_CAP * gamma * 256 * 8)
        self.box = self.buf.slabs[self.rank].view(torch.int64).view(shape)
        self.calls = torch.zeros(FUSED_CAP, dtype=torch.int64, device=self.dev)
        self.ok = _all_ok(st.pg, bool(self.buf.multicast_ptr)) and self._check(st, h.vocab_shard)

    def __call__(self, base, anchor, temps, key, offset, out, tokens, fma=3):
        self.k.run(anchor, self.w1, self.w2, base.contiguous(), out, temps, offset, self.calls, self.box,
                   self.buf.multicast_ptr, tokens, key, anchor.stride(0), self.rank, fma)  # fmt: skip
        return tokens

    def _check(self, st, shard):
        from sglang.kernels.ops.speculative.dspark import ergo_draft_glue as glue

        g = torch.Generator(device=self.dev).manual_seed(11 + self.rank)
        c = torch.Generator(device=self.dev).manual_seed(5)
        ok, worst, same, seen = True, 0.0, 0, 0
        for bs, fma in ((3, 3), (3, 0), (11, 3), (2, 3), (3, 3)):
            base = (torch.randn(bs, self.gamma, WIDTH, device=self.dev, generator=g) * 3).bfloat16()
            ids = torch.randint(0, VOCAB, (bs, self.gamma), device=self.dev, generator=c)
            temps = torch.full((bs,), 0.8, device=self.dev)
            temps[0] = 0.0
            res = []
            for fused in (False, True):
                off = torch.full((1,), 77, dtype=torch.int64, device=self.dev)
                out = torch.full_like(base, float("nan"))
                tok = torch.full((bs, self.gamma), -1, dtype=torch.int64, device=self.dev)
                if fused:
                    self(base, ids[:, 0], temps, 0x1234567890AB, off, out, tok, fma)
                else:
                    glue.markov_walk(base, self.w1, self.w2, ids[:, 0], temps, 0x1234567890AB, off, out,
                                     shard.start, shard.gather.gather_stacked, tok)  # fmt: skip
                res.append((tok, out, int(off)))
            (t0, o0, n0), (t1, o1, n1) = res
            eq = t0 == t1
            # Compare each step whose earlier tokens agree.
            live = torch.cat([torch.ones_like(eq[:, :1]), eq[:, :-1].int().cumprod(1).bool()], 1)
            err = _rel(o1[live], o0[live])
            worst = max(worst, err)
            same, seen = same + int(eq[live].sum()), seen + int(live.sum())
            ok &= err < 5e-3 and n0 == n1 == 78 and bool(torch.isfinite(o1).all())
        ok = _all_ok(st.pg, ok and same >= 0.9 * seen)
        logger.info("Ergo draft: fused walk %s (rel %.1e, %d/%d tokens equal)",
                    "on" if ok else "self-check failed, off", worst, same, seen)  # fmt: skip
        return ok


def _supported(model):
    from sglang.srt.models.dspark import DSparkDraftModel

    lease = getattr(model, "_ar_norm_lease", None)
    return (
        isinstance(model, DSparkDraftModel)
        and lease is not None
        and lease.world_size == 8
        and int(model.config.hidden_size) == HIDDEN
        and model._embed_cast_dtype == torch.bfloat16
        and all(l.mlp is not None for l in model.layers)
        and tuple(torch.cuda.get_device_capability()) == (10, 3)
    )


def _install(model):
    global _state
    if not _supported(model):
        _state = False
        logger.warning("SGLANG_OPT_ERGO_DRAFT ignored: needs the TP8 Ergo draft with "
                       "SGLANG_OPT_DFLASH_AR_NORM_FUSION=1 on SM103")  # fmt: skip
        return
    _state = _Draft(model)
    if _wanted("attn"):
        _hook_attention()
    if _wanted("walk") or _wanted("glue") or _wanted("fused"):
        _hook_sampler()
    logger.info("Ergo draft on: stages=%s ar=%s(<=%d rows) embed=%s walk=%s cfg=%s",
                ",".join(sorted(CFG["on"])) or "-", _state.ar, _state.ar_cap, _state.embed, _state.walk,
                {k: v for k, v in CFG.items() if k != "on"})  # fmt: skip


def _tuning():
    """FlashInfer's autotune pass runs the stock path, so that path gets its tactics."""
    if torch.cuda.is_current_stream_capturing():
        return False
    from flashinfer.autotuner import AutoTuner

    return bool(AutoTuner.get().is_tuning_mode)


def attach(ns):
    """Wrap DFlashDraftModel.forward in the models.dflash namespace `ns`."""
    global _ns
    _ns = ns
    cls = ns["DFlashDraftModel"]
    fwd = cls.forward

    @functools.wraps(fwd)
    @torch.no_grad()
    def forward(self, input_ids, positions, forward_batch, input_embeds=None, *a, **kw):
        if _tuning():
            return fwd(self, input_ids, positions, forward_batch, input_embeds, *a, **kw)
        if (_state is None and input_ids.numel() and getattr(self, "lm_head", None) is not None
                and not torch.cuda.is_current_stream_capturing()):  # fmt: skip
            _install(self)
        if (_state and _state.model is self and input_embeds is None and not a and not any(kw.values())
                and forward_batch.forward_mode.is_target_verify()):  # fmt: skip
            cfg = _cfg()
            if cfg["on"]:
                out = _state.forward(cfg, input_ids, positions, forward_batch)
                if out is not None:
                    return ns["LogitsProcessorOutput"](next_token_logits=None, hidden_states=out)
        return fwd(self, input_ids, positions, forward_batch, input_embeds, *a, **kw)

    cls.forward = forward


def _hook_attention():
    from sglang.srt.layers.attention import trtllm_mha_backend as be

    cls = be.TRTLLMHAAttnBackend
    prims, decode = cls._run_prims_ts_verify, cls._run_fixed_q_len_decode

    @functools.wraps(prims)
    def run_prims(self, q, kv_cache, page_table, layer, bmm1_scale, bmm2_scale):
        if self.is_draft_runner:
            cfg = _cfg()
            md = self.forward_metadata
            if "attn" in cfg["on"] and not md.is_ragged_verify and layer.sliding_window_size >= 0:
                bs = md.cache_seqlens_int32.shape[0]
                if bs >= cfg["tg_min"] and q.shape[0] == bs * md.max_seq_len_q:
                    _hit("d_tg")
                    return None  # the caller runs trtllm-gen
        return prims(self, q, kv_cache, page_table, layer, bmm1_scale, bmm2_scale)

    @functools.wraps(decode)
    def run_decode(self, query, kv_cache, block_tables, seq_lens, **kw):
        if self.is_draft_runner and kw.get("q_len_per_req", 1) > 1:
            cfg = _cfg()
            bs = seq_lens.shape[0]
            splits, scale = _pick(cfg["tg_splits"], bs), _pick(cfg["tg_scale"], bs)
            if "attn" in cfg["on"] and (splits or scale):
                if not hasattr(self, "_device_sm_count"):
                    self._init_full_attn_kv_splits(v_head_dim=128)
                heads = kv_cache[0].shape[-3]
                auto = max(1, self._device_sm_count // (bs * heads))
                sm = be._full_attn_kv_split_sm_count(
                    splits=splits or max(1, round(auto * scale)), batch_size=bs, num_kv_heads=heads,
                    device_sm_count=self._device_sm_count, max_split_ctas=self._full_attn_kv_split_max_ctas,
                    exact=True,
                )  # fmt: skip
                if sm is not None:
                    _hit("d_splits")
                    with be._trtllm_decode_sm_count(sm):
                        return decode(self, query, kv_cache, block_tables, seq_lens, **kw)
        return decode(self, query, kv_cache, block_tables, seq_lens, **kw)

    cls._run_prims_ts_verify = run_prims
    cls._run_fixed_q_len_decode = run_decode


def _hook_sampler():
    from sglang.kernels.ops.speculative.dspark import ergo_draft_glue as glue
    from sglang.srt.speculative.dspark_components import dspark_draft as dd
    from sglang.srt.speculative.dspark_components import dspark_draft_sampler as ds
    from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite

    params, walk, block = ds.resolve_draft_params_by_slot, ds.draft_markov_block, ds.DsparkDraftSampler._markov_block

    def resolve(table, slots, *, force_greedy, out):
        if "glue" in _cfg()["on"] and slots.is_cuda and slots.numel() and table.TEMPERATURE == 0:
            _hit("d_glue")
            return glue.draft_params(table, slots, force_greedy, out)
        return params(table, slots, force_greedy=force_greedy, out=out)

    @functools.wraps(block)
    def markov_block(self, *a, **kw):
        global _sampler
        _sampler = self
        try:
            return block(self, *a, **kw)
        finally:
            _sampler = None

    def draft_block(**kw):
        cfg = _cfg()
        base, head = kw["base_logits"], kw["markov_head"]
        bs, gamma, width = base.shape
        logits = kw.get("logits_out")
        if (_state.fused is None and _state.walk and _wanted("fused") and gamma > 0
                and not torch.cuda.is_current_stream_capturing()):  # fmt: skip
            _state.fused = _FusedWalk(_state, gamma)
        fused = ("fused" in cfg["on"] and bs <= min(cfg["fused_max"], FUSED_CAP) and _state.fused is not None
                 and _state.fused.ok and _state.fused.gamma == gamma)  # fmt: skip
        if not ((fused or ("walk" in cfg["on"] and bs <= cfg["walk_max"])) and _state.walk and _sampler is not None
                and head is _state.model.markov_head and 0 < bs and gamma > 0
                and width == WIDTH and base.dtype == torch.bfloat16 and base.stride(2) == 1
                and logits is not None and logits.dtype == torch.bfloat16
                and not kw.get("greedy_draft") and not kw.get("sharded_accept")
                and not kw["tp_sync"].enabled(SpecTpSyncSite.DSPARK_DRAFT)
                and (fused or not dd._fused_markov_applies(head, base, kw["tp_sync"]))):  # fmt: skip
            return walk(**kw)
        source = kw.get("publish_source")
        shards = source if source is not None else dd._deferred_shard_logits(head, base, logits)
        if shards is None:
            return walk(**kw)
        noise, sh = kw["noise"], head.vocab_shard
        tokens = _sampler.out[: bs * gamma].view(bs, gamma)
        args = (kw["anchor_tokens"], kw["step_temperatures"], noise.key, noise.offset, shards)
        if fused:
            _hit("d_fused")
            _state.fused(base, *args, tokens, cfg["fused_fma"])
        else:
            _hit("d_walk")
            glue.markov_walk(base, head.markov_w1.weight, head.markov_w2.weight[head._w2_rows], *args,
                             sh.start, sh.gather.gather_stacked, tokens)  # fmt: skip
        if source is None:
            dd._gather_step_logits(head, shards, logits, bs * gamma)
        return tokens, logits

    ds.resolve_draft_params_by_slot = resolve
    ds.draft_markov_block = draft_block
    ds.DsparkDraftSampler._markov_block = markov_block
