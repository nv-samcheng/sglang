// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// `ergo_pe_raw_moe_out_all_reduce_norm_residual_norm` with only the first kPre picks' outputs and gains loaded
// before the barrier (SGLANG_OPT_ERGO_PE_RAW_PRELOAD). Picks are packed in order, so later ones are rarely present.
// The arithmetic and its order are those of `ErgoPeRawPackLoad`.
#pragma once
#include "ergo_norm.cuh"

namespace sglang::device::distributed::push {

template <uint32_t kHiddenSize, uint32_t kClusterSize, uint32_t kPre>
struct ErgoPeRawPackLoadPre {
 public:
  using Vec = VecStorage<bf16_t>;
  using Layout = ErgoPackLayout<kHiddenSize, kClusterSize>;
  using Params = ErgoPeRawParams;
  static constexpr uint32_t kPicks = 8;
  static constexpr uint32_t kTiles = 64;  // FC2 tiles of 128 rows: the sums of squares of one (slot, token)
  static constexpr uint32_t kTokens = 8;
  static_assert(kHiddenSize == kTiles * 128, "the persistent experts' geometry");

  SGL_DEVICE ErgoPeRawPackLoadPre(const Params& p, uint32_t row, uint32_t col, uint32_t /*vid*/)
      : m_params(p),
        m_row(row),
        m_routed(Layout::half(col) != 0),
        m_col(Layout::real_col(col)),
        m_idx(row * Layout::kRowVecs + Layout::real_col(col)) {}

  SGL_DEVICE Vec load() const {
    __shared__ float s_rstd[kPicks];
    const uint32_t warp = threadIdx.x / 32, lane = threadIdx.x % 32, warps = blockDim.x / 32;
    int4 m[kPicks];
#pragma unroll
    for (uint32_t j = 0; j < kPicks; ++j) {
      m[j] = __ldcg(m_params.meta + m_row * kPicks + j);
    }
    Vec v;
    uint4 yv[kPicks];
    float4 g0[kPicks], g1[kPicks];
    if (m_routed) {
#pragma unroll
      for (uint32_t j = 0; j < kPre; ++j) {
        if (m[j].x >= 0) {
          const size_t yo = (static_cast<size_t>(m[j].x) * kTokens + m_row) * kHiddenSize + 8 * m_col;
          yv[j] = __ldcg(reinterpret_cast<const uint4*>(m_params.y + yo));
          const auto* g =
              reinterpret_cast<const float4*>(m_params.gain + static_cast<size_t>(m[j].y) * kHiddenSize + 8 * m_col);
          g0[j] = __ldg(g);
          g1[j] = __ldg(g + 1);
        }
      }
    } else {
      v.load(assume_global(m_params.shared), m_idx);
    }
    for (uint32_t j = warp; j < kPicks; j += warps) {
      const int4 e = __ldcg(m_params.meta + m_row * kPicks + j);
      if (e.x >= 0) {
        const float* sq = m_params.ssq + (static_cast<size_t>(e.x) * kTokens + m_row) * kTiles;
        float s = __ldcg(sq + lane) + __ldcg(sq + 32 + lane);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          s += __shfl_xor_sync(0xffffffffu, s, o);
        }
        if (lane == 0) {
          s_rstd[j] = rsqrtf(s / static_cast<float>(kHiddenSize) + m_params.eps);
        }
      }
    }
    __syncthreads();
    if (m_routed) {
      float acc[8];
#pragma unroll
      for (uint32_t i = 0; i < 8; ++i) {
        acc[i] = 0.0f;
      }
#pragma unroll
      for (uint32_t j = 0; j < kPicks; ++j) {
        if (m[j].x >= 0) {
          if (j >= kPre) {
            const size_t yo = (static_cast<size_t>(m[j].x) * kTokens + m_row) * kHiddenSize + 8 * m_col;
            yv[j] = __ldcg(reinterpret_cast<const uint4*>(m_params.y + yo));
            const auto* g =
                reinterpret_cast<const float4*>(m_params.gain + static_cast<size_t>(m[j].y) * kHiddenSize + 8 * m_col);
            g0[j] = __ldg(g);
            g1[j] = __ldg(g + 1);
          }
          const float rstd = s_rstd[j];
          const float w = __int_as_float(m[j].z);
          const uint32_t yw[4] = {yv[j].x, yv[j].y, yv[j].z, yv[j].w};
          const float g[8] = {g0[j].x, g0[j].y, g0[j].z, g0[j].w, g1[j].x, g1[j].y, g1[j].z, g1[j].w};
#pragma unroll
          for (uint32_t i = 0; i < 4; ++i) {
            const float y0 = __uint_as_float(yw[i] << 16);
            const float y1 = __uint_as_float(yw[i] & 0xffff0000u);
            const float n0 = __bfloat162float(__float2bfloat16_rn(y0 * rstd * g[2 * i]));
            const float n1 = __bfloat162float(__float2bfloat16_rn(y1 * rstd * g[2 * i + 1]));
            acc[2 * i] += n0 * w;
            acc[2 * i + 1] += n1 * w;
          }
        }
      }
#pragma unroll
      for (uint32_t i = 0; i < 4; ++i) {
        v[i] = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
      }
    }
    return v;
  }

  static Params make_params(
      CallShape& shape, TensorView shared, TensorView y, TensorView ssq, TensorView gain, TensorView meta, float eps) {
    shape.verify_tensor(shared, kHiddenSize);
    return {
        .shared = get_pointer<const bf16_t>(shared),
        .y = get_pointer<const bf16_t>(y),
        .ssq = get_pointer<const float>(ssq),
        .gain = get_pointer<const float>(gain),
        .meta = get_pointer<const int4>(meta),
        .eps = eps,
    };
  }

 private:
  const Params& m_params;
  uint32_t m_row;
  bool m_routed;
  uint32_t m_col;
  uint32_t m_idx;
};

}  // namespace sglang::device::distributed::push

namespace sglang::host::distributed::push {

template <uint32_t kWorldSize, uint32_t kHiddenSize, uint32_t kClusterSize, bool kUsePDL, bool kTriggerAfterPush,
          uint32_t kPre, uint32_t kOcc>
void ergo_pe_raw_pre_moe_out_all_reduce_norm_residual_norm(
    CommunicatorRef comm,
    TensorView shared,
    TensorView y,
    TensorView ssq,
    TensorView gain,
    TensorView meta,
    double pe_eps,
    TensorView residual,
    TensorView shared_norm_weight,
    TensorView branch_norm_weight,
    TensorView branch_coefficient,
    TensorView residual_coefficient,
    TensorView next_norm_weight,
    TensorView residual_out,
    TensorView next_input,
    float eps) {
  using Pro = ErgoPeRawPackLoadPre<kHiddenSize, kClusterSize, kPre>;
  using Epi = ErgoMoeOutNormResidualNorm<kHiddenSize, kClusterSize>;
  CallShape shape;
  const auto pro = Pro::make_params(shape, shared, y, ssq, gain, meta, static_cast<float>(pe_eps));
  TensorMatcher({64 * 8 * static_cast<int64_t>(kHiddenSize)})
      .with_dtype<bf16_t>()
      .with_device(shape.m_device)
      .ensure_alignment(16)
      .verify(y);
  TensorMatcher({64 * 8 * 64}).with_dtype<float>().with_device(shape.m_device).ensure_alignment(16).verify(ssq);
  TensorMatcher({-1, static_cast<int64_t>(kHiddenSize)})
      .with_dtype<float>()
      .with_device(shape.m_device)
      .ensure_alignment(16)
      .verify(gain);
  TensorMatcher({8 * 8 * 4}).with_dtype<int32_t>().with_device(shape.m_device).ensure_alignment(16).verify(meta);
  RuntimeCheck(shape.get_num_tokens() <= 8, "ergo_pe_raw: at most 8 rows");
  ergo_detail::verify_f32_weight(shape, shared_norm_weight, kHiddenSize);
  const auto epi = ergo_detail::make_params<kHiddenSize>(
      shape,
      residual_out,
      next_input,
      residual,
      get_pointer<const float>(shared_norm_weight),
      branch_norm_weight,
      branch_coefficient,
      residual_coefficient,
      next_norm_weight,
      eps);
  using Tile = RowTile<2 * kHiddenSize, kClusterSize>;
  const auto& plane = comm.get()->get_push_obj();
  const int64_t num_tokens = shape.get_num_tokens();
  const int64_t nbytes = num_tokens * 2 * kHiddenSize * static_cast<int64_t>(sizeof(bf16_t));
  CHECK_HOST(num_tokens > 0);
  CHECK_HOST(plane.world_size == kWorldSize) << plane.world_size << " != " << kWorldSize;
  CHECK_HOST(nbytes <= plane.slot_bytes) << nbytes << " > " << plane.slot_bytes;
  const auto params = PushParams<kWorldSize, Pro, Epi>{
      .prologue = pro,
      .epilogue = epi,
      .ws = plane.get_workspace<kWorldSize>(nbytes),
      .rank = plane.rank,
  };
  const auto grid = dim3(static_cast<uint32_t>(num_tokens), kClusterSize);
  const auto device = shape.get_device();
  const auto launch = [&](auto kernel) {
    LaunchKernel(grid, Tile::kNumThreads, device).enable_pdl(kUsePDL)(kernel, params);
  };
  if (comm.get()->get_push_obj().mc_workspace != nullptr) {
    launch(fused_all_reduce_1shot<kWorldSize, 2 * kHiddenSize, kClusterSize, kUsePDL, kTriggerAfterPush, true, kOcc, Pro, Epi>);
  } else {
    launch(fused_all_reduce_1shot<kWorldSize, 2 * kHiddenSize, kClusterSize, kUsePDL, kTriggerAfterPush, false, kOcc, Pro, Epi>);
  }
}

}  // namespace sglang::host::distributed::push
