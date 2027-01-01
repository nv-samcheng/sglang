// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
#pragma once

#include "ergo_norm.cuh"

namespace sglang::device::distributed::push {

/// One or two CTAs per rank-local row. Keep the original eight groups of
/// four warps so the FP32 and BF16 results match the replicated CUDA epilogue.
template <uint32_t CTAs, uint32_t Sums>
struct ErgoVerifySums {
  static constexpr uint32_t Warps = 32 / CTAs;
  alignas(16) float warp_sum[Sums][Warps];
  alignas(16) float group_sum[Sums][8];
  uint64_t ready[Sums];

  SGL_DEVICE void init() {
    if constexpr (CTAs > 1) {
      if (threadIdx.x == 0) {
#pragma unroll
        for (uint32_t i = 0; i < Sums; ++i) {
          ptx::mbar_init(&ready[i], 1);
          ptx::mbar_arrive_expect_tx(&ready[i], 8 * sizeof(float));
        }
        ptx::fence_barrier_init();
      }
      ptx::bar_cluster_arrive_relaxed();
    }
  }
  // The epilogue is called only after wait_input has synchronized the CTAs.
  SGL_DEVICE void wait_peers() const {}
  SGL_DEVICE void wait_input() const {
    if constexpr (CTAs > 1)
      ptx::bar_cluster_wait_acquire();
    else
      __syncthreads();
  }
  SGL_DEVICE float sum(float value, uint32_t index) {
    static_assert(CTAs * Warps == 32 && (CTAs & (CTAs - 1)) == 0);
    value = warp::reduce_sum(value);
    if (threadIdx.x % 32 == 0) warp_sum[index][threadIdx.x / 32] = value;
    __syncthreads();
    if (threadIdx.x < 8) {
      // One sender per local four-warp sum and destination CTA.
      const uint32_t group = threadIdx.x / CTAs;
      const uint32_t peer = threadIdx.x % CTAs;
      float subtotal = 0.0f;
#pragma unroll
      for (uint32_t w = 0; w < 4; ++w)
        subtotal = __fadd_rn(subtotal, warp_sum[index][4 * group + w]);
      if constexpr (CTAs == 1) {
        group_sum[index][group] = subtotal;
      } else {
        const auto g = ptx::cluster_ctarank() * (8 / CTAs) + group;
        const auto dst = ptx::mapa_shared(&group_sum[index][g], peer);
        const auto bar = ptx::mapa_shared(&ready[index], peer);
        ptx::st_async_4B(dst, subtotal, bar);
      }
    }
    if constexpr (CTAs == 1)
      __syncthreads();
    else
      ptx::mbar_wait_parity(&ready[index], 0);
    float total = 0.0f;
#pragma unroll
    for (uint32_t g = 0; g < 8; ++g)
      total = __fadd_rn(total, group_sum[index][g]);
    return total;
  }
};

template <typename Epi, uint32_t kNumSums, uint32_t CTAs, bool kMulticast>
__global__ __cluster_dims__(1, CTAs, 1) __launch_bounds__(1024 / CTAs) void ergo_verify_rs_norm_kernel(
    Semaphore* local, Semaphore* mc, const uint8_t* input_mc, const __grid_constant__ typename Epi::Params epi) {
  __shared__ ErgoVerifySums<CTAs, kNumSums> smem;
  const auto row = blockIdx.x;
  const auto col = blockIdx.y * (1024 / CTAs) + threadIdx.x;
  const auto vid = row * 1024 + col;
  const auto barrier = McBarrier(local, mc, 8, row * CTAs + blockIdx.y);
  PDLWaitPrimary<true>();
  barrier.arrive_relaxed();
  smem.init();
  smem.wait_input();
  VecStorage<bf16_t> x;
  device::ptx::ld_multimem_16B(x, input_mc, vid);
  Epi{epi, row, col, vid}.template store<kMulticast>(x, smem);
  PDLTriggerSecondary<true>();
  __syncthreads();
  barrier.arrive_rel_acq();
}
}  // namespace sglang::device::distributed::push

namespace sglang::host::distributed::push {

template <typename Epi, uint32_t kNumSums>
void launch_ergo_verify_rs(
    CommunicatorRef comm,
    CallShape& shape,
    TensorView partial,
    int64_t input_mc,
    int64_t gathered_mc,
    typename Epi::Params epi) {
  const auto rows = static_cast<uint32_t>(shape.get_num_tokens());
  const auto& pull = comm.get()->get_pull_obj();
  CHECK_HOST(rows >= 17 && rows <= 96 && pull.world_size == 8);
  // Bound the grid to 152 CTAs. All rank-to-rank waits need a resident peer.
  const bool split = rows <= 76;
  CHECK_HOST(rows * (split ? 2 : 1) <= comm.get()->get_pull_blocks());
  CHECK_HOST(input_mc != 0 && pull.mc_semaphore != nullptr);
  TensorMatcher({int64_t(rows) * 8, 8192})
      .with_dtype<bf16_t>()
      .with_device(shape.m_device)
      .ensure_alignment(16)
      .verify(partial);
  const auto* shard =
      reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(input_mc)) + pull.rank * rows * 8192 * sizeof(bf16_t);
  const auto launch = [&]<uint32_t CTAs, bool kMulticast>() {
    LaunchKernel(dim3(rows, CTAs), 1024 / CTAs, shape.get_device())
        .enable_pdl(true)(
            ergo_verify_rs_norm_kernel<Epi, kNumSums, CTAs, kMulticast>,
            pull.semaphores[pull.rank],
            pull.mc_semaphore,
            shard,
            epi);
  };
  if (gathered_mc) {
    // The two planes are contiguous slices of one allocation. The peer
    // barrier also protects the previous readers of the gathered plane.
    const auto rank_bytes = int64_t(rows) * 8192 * int64_t(sizeof(bf16_t));
    CHECK_HOST(gathered_mc > input_mc && gathered_mc - input_mc >= rank_bytes * 8 && gathered_mc % 16 == 0);
    auto* dst = reinterpret_cast<bf16_t*>(static_cast<uintptr_t>(gathered_mc + pull.rank * rank_bytes));
    if constexpr (kNumSums == 2) {
      epi.next_input = dst;
    } else {
      epi.b.next_input = dst;
    }
    if (split) {
      launch.template operator()<2, true>();
    } else {
      launch.template operator()<1, true>();
    }
  } else if (split) {
    launch.template operator()<2, false>();
  } else {
    launch.template operator()<1, false>();
  }
}

inline void ergo_verify_rs_norm(
    CommunicatorRef comm,
    TensorView partial,
    int64_t input_mc,
    TensorView residual,
    TensorView branch_norm_weight,
    TensorView branch_coefficient,
    TensorView residual_coefficient,
    TensorView next_norm_weight,
    TensorView residual_out,
    TensorView next_input,
    int64_t gathered_mc,
    float eps) {
  CallShape shape;
  shape.verify_tensor(next_input, 8192);
  const auto epi = ergo_detail::make_params<8192>(
      shape,
      residual_out,
      next_input,
      residual,
      nullptr,
      branch_norm_weight,
      branch_coefficient,
      residual_coefficient,
      next_norm_weight,
      eps);
  launch_ergo_verify_rs<ErgoNormResidualNorm<8192>, 2>(comm, shape, partial, input_mc, gathered_mc, epi);
}

inline void ergo_verify_moe_rs_norm(
    CommunicatorRef comm,
    TensorView partial,
    int64_t input_mc,
    TensorView routed,
    TensorView residual,
    TensorView shared_norm_weight,
    TensorView branch_norm_weight,
    TensorView branch_coefficient,
    TensorView residual_coefficient,
    TensorView next_norm_weight,
    TensorView residual_out,
    TensorView next_input,
    int64_t gathered_mc,
    float eps) {
  CallShape shape;
  shape.verify_tensor(next_input, 8192);
  shape.verify_tensor(routed, 8192);
  ergo_detail::verify_f32_weight(shape, shared_norm_weight, 8192);
  const auto boundary = ergo_detail::make_params<8192>(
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
  using Epi = ErgoMoeOutLocalRoutedNormResidualNorm<8192>;
  const typename Epi::Params epi{boundary, get_pointer<const bf16_t>(routed)};
  launch_ergo_verify_rs<Epi, 3>(comm, shape, partial, input_mc, gathered_mc, epi);
}
}  // namespace sglang::host::distributed::push
