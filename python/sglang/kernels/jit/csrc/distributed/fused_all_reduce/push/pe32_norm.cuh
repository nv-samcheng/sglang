// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
#pragma once

#include "ergo_norm.cuh"

namespace sglang::device::distributed::push::pe32 {

using Pro = ErgoPeRawPackLoad<8192, 8>;
using Epi = ErgoMoeOutNormResidualNorm<8192, 8>;
using Params = PushParams<8, Pro, Epi>;
using Vec = VecStorage<bf16_t>;

// One CTA covers 128 shared and 128 routed bf16 vectors. Route arithmetic
// follows the MegaMoE gain and rounding boundaries. The factor includes the
// top-k weight, and the owner of each expert sums its slots in pick order.
// All warps participate in the eight per-pick reductions and block barrier.
template <uint32_t Tokens, uint32_t Preload>
SGL_DEVICE ergo::F8 local_sum(const ErgoPeRawParams& p, uint32_t row, uint32_t col, bool routed) {
  static_assert(Preload > 0 && Preload <= 8 && (Preload == 8 || Tokens == 32));
  constexpr uint32_t H = 8192;
  __shared__ float factors[8];
  const auto warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const auto* meta = p.meta + row * 8;
  const int4 entry = __ldcg(meta + warp);
  uint4 y[8];
  float4 lo[8], hi[8];
  bool present[8];
  if (routed) {
#pragma unroll
    for (uint32_t j = 0; j < Preload; ++j) {
      const int4 m = __ldcg(meta + j);
      present[j] = m.x >= 0;
      if (present[j]) {
        const auto* src = p.y + (m.x * Tokens + row) * H + col * 8;
        const auto* gain = reinterpret_cast<const float4*>(p.gain + m.y * H + col * 8);
        y[j] = __ldcg(reinterpret_cast<const uint4*>(src));
        lo[j] = __ldg(gain);
        hi[j] = __ldg(gain + 1);
      }
    }
  }
  if (entry.x >= 0) {
    const float* sq = p.ssq + (entry.x * Tokens + row) * 64;
    float s = __ldcg(sq + lane) + __ldcg(sq + 32 + lane);
#pragma unroll
    for (int delta = 16; delta > 0; delta /= 2)
      s += __shfl_xor_sync(0xffffffffu, s, delta);
    if (lane == 0) factors[warp] = __fmul_rn(__int_as_float(entry.z), rsqrtf(s / float(H) + p.eps));
  }
  __syncthreads();
  ergo::F8 acc{};
  if (routed) {
#pragma unroll
    for (uint32_t j = 0; j < 8; ++j) {
      if (j >= Preload) {
        const int4 m = __ldcg(meta + j);
        present[j] = m.x >= 0;
        if (present[j]) {
          const auto* src = p.y + (m.x * Tokens + row) * H + col * 8;
          const auto* gain = reinterpret_cast<const float4*>(p.gain + m.y * H + col * 8);
          y[j] = __ldcg(reinterpret_cast<const uint4*>(src));
          lo[j] = __ldg(gain);
          hi[j] = __ldg(gain + 1);
        }
      }
      if (present[j]) {
        const float factor = factors[j];
        const uint32_t words[4] = {y[j].x, y[j].y, y[j].z, y[j].w};
        const float g[8] = {lo[j].x, lo[j].y, lo[j].z, lo[j].w, hi[j].x, hi[j].y, hi[j].z, hi[j].w};
#pragma unroll
        for (uint32_t i = 0; i < 8; ++i) {
          const auto word = words[i / 2];
          const float value = __uint_as_float((i & 1) ? (word & 0xffff0000u) : (word << 16));
          const float gained = __bfloat162float(__float2bfloat16_rn(__fmul_rn(value, g[i])));
          acc.v[i] = __fmaf_rn(gained, factor, acc.v[i]);
        }
      }
    }
  }
  return acc;
}

// A 32-bit zero word denotes an empty Lamport slot. Preserve both signs of
// zero by reserving a signaling NaN, which cannot be a result of the FP32
// FMAs above. These functions only encode arithmetic results.
constexpr uint32_t kEscapedZero = 0x7f800001u;
struct alignas(16) Packet {
  uint32_t word[4];
};

template <typename Port>
SGL_DEVICE void send_fp32(const Port& port, uint32_t vid, const ergo::F8& x) {
#pragma unroll
  for (uint32_t half = 0; half < 2; ++half) {
    Packet data;
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      const uint32_t bits = __float_as_uint(x.v[4 * half + j]);
      data.word[j] = bits == 0 ? kEscapedZero : bits;
    }
    // The raw sixteen-byte port leaves all nonzero words unchanged.
    port.store(vid + half * 128, std::bit_cast<Vec>(data));
  }
}

SGL_DEVICE Vec receive_fp32(uint8_t* base, uint32_t stride, uint32_t vid) {
  Packet recv[8][2];
  bool pending;
  do {
    pending = false;
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
#pragma unroll
      for (uint32_t half = 0; half < 2; ++half) {
        ptx::ld_relaxed_16B(recv[i][half], base + i * stride, vid + half * 128);
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j)
          pending |= recv[i][half].word[j] == 0;
      }
    }
  } while (pending);
  ergo::F8 total{};
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) {
#pragma unroll
    for (uint32_t j = 0; j < 8; ++j) {
      const uint32_t word = recv[i][j / 4].word[j % 4];
      total.v[j] = __fadd_rn(total.v[j], __uint_as_float(word == kEscapedZero ? 0u : word));
    }
  }
  // FP32 rank order may differ from MegaMoE's slot order. No BF16 rank partial.
  return total.to_bf16();
}

// The shared owner sends its rounded final BF16 pair. Preserve a +0
// word by reserving a pair of signaling NaNs in this arithmetic output.
template <bool Encode>
SGL_DEVICE void escape_bf16(Vec& value) {
  constexpr uint32_t marker = 0x7f817f81u;
  auto* words = reinterpret_cast<uint32_t*>(value.data());
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    if (words[i] == (Encode ? 0u : marker)) words[i] = Encode ? marker : 0u;
  }
}

template <bool UsePDL, bool TriggerAfterPush, bool Multicast, uint32_t Tokens, bool Mixed, uint32_t Preload>
__global__ __cluster_dims__(1, 8, 1) __launch_bounds__(256, (Preload < 8 ? 2 : 1)) void kernel(const __grid_constant__ Params p) {
  __shared__ Epi::Smem<8, 8> smem;
  smem.init();
  const auto row = blockIdx.x;
  const auto col = blockIdx.y * 128 + threadIdx.x % 128;
  const auto packed_col = blockIdx.y * 256 + threadIdx.x;
  const bool routed = threadIdx.x >= 128;
  // Physical layout per CTA in 16-byte vectors: 128 shared, 128 route
  // low halves and 128 route high halves. Epilogue still sees two bf16 rows.
  const auto vid = (row * 8 + blockIdx.y) * 384 + threadIdx.x;
  PDLWaitPrimary<UsePDL>();
  const auto epoch = PushEpoch<8>{p.ws};
  const uint32_t owner = (blockIdx.y + row) % 8;
  const auto uc = PushPort<bf16_t, 8>{p.ws.workspaces.data(), epoch.slot_offset(p.rank)};
  const auto send = [&](const auto& port) {
    if (!routed) {
      Vec shared;
      shared.load(assume_global(p.prologue.shared), row * 1024 + col);
      if constexpr (Mixed)
        uc.store(owner, vid, shared);
      else
        port.store(vid, shared);
    }
    const auto sum = local_sum<Tokens, Preload>(p.prologue, row, col, routed);
    if (routed) send_fp32(port, vid, sum);
  };
  if constexpr (Multicast) {
    send(MulticastPushPort<bf16_t>{p.ws.mc_workspace, epoch.slot_offset(p.rank)});
  } else {
    send(PushPort<bf16_t, 8>{p.ws.workspaces.data(), epoch.slot_offset(p.rank)});
  }
  if constexpr (TriggerAfterPush) PDLTriggerSecondary<UsePDL>();
  const auto epilogue = Epi{p.epilogue, row, packed_col, row * 2048 + packed_col};
  auto* base = p.ws.workspaces[p.rank] + epoch.slot_offset();
  const auto poll = PollPort<bf16_t, 8>{base, p.ws.slot_bytes};
  Vec x;
  if (routed) {
    x = receive_fp32(base, p.ws.slot_bytes, vid);
    poll.reset(vid);
    poll.reset(vid + 128);
  } else if (!Mixed || p.rank == owner) {
    x = poll.wait_reduce(vid);
    if constexpr (Mixed) {
      Vec y = x;
      escape_bf16<true>(y);
#pragma unroll
      for (uint32_t i = 1; i < 8; ++i)
        uc.store((p.rank + i) % 8, vid, y);
    }
    poll.reset(vid);
  } else {
    x = poll.wait(owner, vid);
    escape_bf16<false>(x);
    poll.reset(owner, vid);
  }
  epilogue.store(x, smem);
  if constexpr (!TriggerAfterPush) PDLTriggerSecondary<UsePDL>();
  __syncthreads();
  epoch.commit(row * 8 + blockIdx.y, gridDim.x * 8);
}
}  // namespace sglang::device::distributed::push::pe32

namespace sglang::host::distributed::push {
template <
    uint32_t kWorldSize,
    uint32_t kHiddenSize,
    uint32_t kClusterSize,
    bool kUsePDL,
    bool kTriggerAfterPush,
    uint32_t kTokens,
    bool kMixed,
    uint32_t kPreload>
void ergo_pe32_raw_moe_out_all_reduce_norm_residual_norm(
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
  static_assert(kWorldSize == 8 && kHiddenSize == 8192 && kClusterSize == 8);
  static_assert(kTokens == 32 && kPreload == 4);
  using Pro = ErgoPeRawPackLoad<kHiddenSize, kClusterSize>;
  CallShape shape;
  const auto pro = Pro::make_params(shape, shared, y, ssq, gain, meta, static_cast<float>(pe_eps));
  TensorMatcher({64 * kTokens * static_cast<int64_t>(kHiddenSize)})
      .with_dtype<bf16_t>()
      .with_device(shape.m_device)
      .ensure_alignment(16)
      .verify(y);
  TensorMatcher({64 * kTokens * 64}).with_dtype<float>().with_device(shape.m_device).ensure_alignment(16).verify(ssq);
  TensorMatcher({64, static_cast<int64_t>(kHiddenSize)})
      .with_dtype<float>()
      .with_device(shape.m_device)
      .ensure_alignment(16)
      .verify(gain);
  TensorMatcher({kTokens * 8 * 4}).with_dtype<int32_t>().with_device(shape.m_device).ensure_alignment(16).verify(meta);
  RuntimeCheck(shape.get_num_tokens() <= kTokens, "ergo_pe32_raw: insufficient physical token capacity");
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
  const auto& plane = comm.get()->get_push_obj();
  const auto rows = shape.get_num_tokens();
  if constexpr (kPreload < 8) {
    static_assert(kTokens == 32 && kUsePDL && kTriggerAfterPush && kMixed);
    CHECK_HOST(rows == 18 || rows == 21 || rows == 24 || rows == 28 || rows == 30 || rows == 32);
  }
  const int64_t bytes = rows * kHiddenSize * (sizeof(bf16_t) + sizeof(float));
  CHECK_HOST(rows > 0 && plane.world_size == kWorldSize && bytes <= plane.slot_bytes);
  const pe32::Params params{pro, epi, plane.get_workspace<kWorldSize>(bytes), plane.rank};
  const auto launch = [&](auto kernel) {
    LaunchKernel(dim3(static_cast<uint32_t>(rows), 8), 256, shape.get_device()).enable_pdl(kUsePDL)(kernel, params);
  };
  if (plane.mc_workspace) {
    launch(pe32::kernel<kUsePDL, kTriggerAfterPush, true, kTokens, kMixed, kPreload>);
  } else {
    launch(pe32::kernel<kUsePDL, kTriggerAfterPush, false, kTokens, kMixed, kPreload>);
  }
}
}  // namespace sglang::host::distributed::push

// Query the exact rank-reduction specialization on this rank before graph capture.
// Physical flags and grid geometry must match the launch above.
namespace sglang::host::distributed::push {
template <uint32_t Preload>
int64_t pe_wide_capacity(bool multicast) {
  static_assert(Preload == 4);
  auto query = [](auto fn) -> int64_t {
    cudaFuncAttributes attr{};
    CHECK_HOST(cudaFuncGetAttributes(&attr, fn) == cudaSuccess);
    CHECK_HOST(attr.requiredClusterWidth == 1 && attr.requiredClusterHeight == 8 && attr.requiredClusterDepth == 1);
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(1024, 8, 1);
    config.blockDim = dim3(256, 1, 1);
    int clusters = 0;
    CHECK_HOST(cudaOccupancyMaxActiveClusters(&clusters, fn, &config) == cudaSuccess);
    CHECK_HOST(clusters > 0 && clusters < 1024);
    return (int64_t(attr.numRegs) << 16) | clusters;
  };
  if (multicast) return query(pe32::kernel<true, true, true, 32, true, Preload>);
  return query(pe32::kernel<true, true, false, 32, true, Preload>);
}
}  // namespace sglang::host::distributed::push
