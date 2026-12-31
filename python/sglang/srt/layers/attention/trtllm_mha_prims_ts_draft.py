# SPDX-License-Identifier: Apache-2.0
"""Opt-in exact tile regrouping for DSpark's BF16 draft attention.

A 16-row tile covers two queries. Group two such tiles only if they
cover identical 128-key tile intervals. For window_left 32767 the first
group can differ when prefix mod 128 is 125 or 126, the second at 121
or 122. Split the request at the affected pair boundary. This keeps two
nonempty packed rows and preserves the key partition of every query.
All transformations are on integer metadata after rotary embeddings.
"""

import dataclasses
import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

# Crop in whole 128-key tiles. Keep up to 32768 + 127 + 8 tokens.
PAGES = 516
MAX_KV = PAGES * 64


@triton.jit
def _make_segments(
    lengths,
    table,
    offsets,
    spans,
    pages,
    stride,
    cols,
    Q: tl.constexpr,
    N: tl.constexpr,
    WIDTH: tl.constexpr,
):
    b = tl.program_id(0)
    total = tl.load(lengths + b)
    p = total - Q
    # Align the crop to two 64-token pages to preserve the split layout.
    skip = tl.maximum(p - 32768, 0) & (-128)
    prefix = p - skip
    first = ((p + 3) & 126) == 0
    second = ((p + 7) & 126) == 0
    a = tl.where(first, 2, 4)
    if Q != 6:
        a = tl.where(second, 6, a)
    r = b * N
    tl.store(offsets + r, b * Q)
    tl.store(offsets + r + 1, b * Q + a)
    tl.store(spans + r, prefix + a)
    tl.store(spans + r + 1, prefix + Q)
    if b == tl.num_programs(0) - 1:
        tl.store(offsets + r + N, (b + 1) * Q)
    i = tl.arange(0, 1024)
    j = (skip >> 6) + i
    pg = tl.load(
        table + b * stride + j,
        mask=(j < cols) & (j * 64 < total),
        other=0,
    )
    for k in tl.static_range(N):
        tl.store(pages + (r + k) * WIDTH + i, pg, mask=i < WIDTH)


def segments(seq, table, q):
    assert q in (6, 7, 8) and seq.ndim == 1 and seq.is_contiguous()
    assert table.ndim == 2 and table.shape[0] == len(seq) and table.stride(1) == 1
    assert table.dtype == seq.dtype == torch.int32 and table.device == seq.device
    b, n = len(seq), 2
    offsets = seq.new_empty((b * n + 1,))
    spans = seq.new_empty((b * n,))
    pages = seq.new_empty((b * n, PAGES))
    _make_segments[(b,)](
        seq,
        table,
        offsets,
        spans,
        pages,
        table.stride(0),
        table.shape[1],
        q,
        n,
        PAGES,
        num_warps=4,
    )
    return offsets, spans, pages


class PackedDraft:
    """The original owner caches these plans and shares its workspace."""

    def __init__(self, owner, min_batch):
        import flashinfer

        fam = owner.families.get("swa")
        if not (
            min_batch > 0
            and owner.strict
            and flashinfer.__version__.split("+")[0] == "0.7.7"
            and tuple(torch.cuda.get_device_capability(owner.device)) == (10, 3)
            and owner.page_size == 64
            and fam is not None
            and owner._dtypes(fam) == (torch.bfloat16, torch.bfloat16)
            and owner.out_dtype == torch.bfloat16
            and fam.window_left == 32767
            and fam.mask_type == "causal"
            and fam.head_dim == 128
            and (fam.num_qo_heads, fam.num_kv_heads) in ((8, 1), (16, 2))
            and fam.splits == 32
            and fam.split_kv_mode == "gmem_reduction_with_separate_kernel"
            and dict(fam.config_fields) == {"tile_size_q": 16, "kv_stages": 6}
            and not fam.per_batch()
            and fam.early_trigger
            and fam.uses_pdl()
            and fam.reducer == "wide:trigger=1"
        ):
            raise ValueError("unsupported DSpark packed draft geometry or policy")
        self.min_batch = min_batch
        self.family = dataclasses.replace(
            fam, config_fields=(("tile_size_q", 32), ("kv_stages", 5))
        )

    def covers(self, name, batch, q_len):
        return name == "swa" and self.min_batch <= batch <= 64 and q_len in (6, 7, 8)

    def metadata(self, metadata, table):
        # Graph capture records this once per forward. The recorded kernel reads
        # the freshly updated length and page table on every graph replay.
        cache = metadata.packed_draft
        if cache is None or cache[0] is not table:
            cache = (
                table,
                segments(metadata.cache_seqlens_int32, table, metadata.max_seq_len_q),
            )
            metadata.packed_draft = cache
        return cache[1]

    def configure(self, owner, batch, q_len, *, size_only):
        from cutlass import Float32

        fam = self.family
        vrows = batch * 2
        qcap = 4 if q_len == 6 else 6
        args = (vrows, fam.num_qo_heads, fam.num_kv_heads, 128, 64, MAX_KV)
        kwargs = dict(
            max_q_len=qcap,
            q_dtype=torch.bfloat16,
            kv_dtype=torch.bfloat16,
            out_dtype=torch.bfloat16,
            mask_type="causal",
            window_left=fam.window_left,
        )
        with owner._forced(fam, vrows, qcap):
            # Workspace sizing selects packed mode from a concrete indptr.
            # This synthetic one is used outside capture only, never at launch.
            offsets = (
                torch.arange(vrows + 1, device=owner.device, dtype=torch.int32) * qcap
            )
            size = owner._prims_ts.get_prims_ts_batch_decode_workspace_size(
                *args, qo_indptr=offsets, device=owner.device, **kwargs
            )
            if size_only:
                return size
            workspace = owner._ensure_workspace(size)
            wrapper = owner._prims_ts.BatchDecodePagedTSWrapper("HND")
            wrapper.plan(
                owner.device,
                *args,
                packed_query=True,
                workspace_buffer=workspace,
                **kwargs,
            )
        state = wrapper.plan_state
        cfg = state.config
        if not (
            state.packed_query
            and state.requested_splits == 32
            and state.window_left == 32767
            and state.q_dtype
            == state.k_dtype
            == state.v_dtype
            == state.out_dtype
            == torch.bfloat16
            and cfg.tile_size_q == 32
            and cfg.kv_stages == 5
            and cfg.tile_size_kv == 128
            and cfg.use_pdl
            and cfg.use_separate_reduction_kernel
            and cfg.uses_compact_split_grid
            and cfg.acc_dtype == Float32
            and cfg.use_bf16_separate_partial_o
            and dict(wrapper.policy)["mma_variant"] == "swaps_mma_ab"
        ):
            raise RuntimeError("unexpected packed DSpark draft plan")
        if workspace is not None:
            owner._workspace_bound = True
        logger.info(
            "Prims-TS packed draft verify attention: q_len %d, q %s, kv %s, "
            "mask causal, window_left %d, forced splits %d at batch %d "
            "(splits=%d swaps_mma_ab tq%d tkv%d separate_reduce=True reducer=%s%s), "
            "packed_rows=%d qcap=%d kv_stages=%d acc=%s BF16 partials, workspace %s B.",
            q_len,
            state.q_dtype,
            state.k_dtype,
            state.window_left,
            state.requested_splits,
            batch,
            state.requested_splits,
            cfg.tile_size_q,
            cfg.tile_size_kv,
            fam.reducer,
            owner._plan_note(wrapper, fam),
            vrows,
            qcap,
            cfg.kv_stages,
            cfg.acc_dtype,
            size if workspace is not None else "private",
        )
        return wrapper
