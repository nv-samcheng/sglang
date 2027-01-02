// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// The immediately preceding M24-64 BF16 WO launch wrote into owner slots.
// Every local row/feature uses the original index on both legs. Only owner
// row%8 ever receives partials for the row. Others only receive the result.
#pragma once

#include "ergo_split.cuh"

namespace sglang::device::distributed::push::ergo_direct {
using Epi = ErgoNormResidualNorm<8192>;
using Params = PushParams<8, Load, Epi>;

__global__ __cluster_dims__(1, 8, 1) __launch_bounds__(128, 5) void finish(const __grid_constant__ Params p) {
  __shared__ Epi::Smem<8, 4> smem;
  smem.init();
  const auto row = blockIdx.x;
  const auto col = blockIdx.y * 128 + threadIdx.x;
  const auto vid = row * 1024 + col;
  const auto owner = row % 8;

  PDLWaitPrimary<true>();
  const auto epoch = PushEpoch<8>{p.ws};
  const auto port = PushPort<bf16_t, 8>{p.ws.workspaces.data(), epoch.slot_offset(p.rank)};
  PDLTriggerSecondary<true>();
  auto reduce = [&]() {
    const auto poll = PollPort<bf16_t, 8>{p.ws.workspaces[p.rank] + epoch.slot_offset(), p.ws.slot_bytes};
    VecStorage<bf16_t> x;
    if (p.rank == owner) {
      x = poll.wait_reduce(vid);
      VecLamport<bf16_t>::clear_pos_zero(x.data());
#pragma unroll
      for (uint32_t i = 1; i < 8; ++i)
        port.store((p.rank + i) % 8, vid, x);
    } else {
      x = poll.wait(owner, vid);
    }
    return x;
  };

  const auto x = reduce();
  asm volatile("" ::: "memory");
  Epi{p.epilogue, row, col, vid}.store(x, smem);
  const auto poll = PollPort<bf16_t, 8>{p.ws.workspaces[p.rank] + epoch.slot_offset(), p.ws.slot_bytes};
  if (p.rank == owner) poll.reset(vid);
  if (p.rank != owner) poll.reset(owner, vid);
  __syncthreads();
  epoch.commit(row * 8 + blockIdx.y, gridDim.x * 8);
}
}  // namespace sglang::device::distributed::push::ergo_direct

namespace sglang::host::distributed::push {
void wo_consume(
    CommunicatorRef comm,
    TensorView residual,
    TensorView branch_norm_weight,
    TensorView branch_coefficient,
    TensorView residual_coefficient,
    TensorView next_norm_weight,
    TensorView residual_out,
    TensorView next_input,
    float eps) {
  constexpr uint32_t kH = 8192;
  CallShape shape;
  const auto& plane = comm.get()->get_push_obj();
  CHECK_HOST(plane.world_size == 8 && plane.slot_bytes == 2097152);
  shape.verify_tensor(next_input, kH);
  const auto rows = shape.get_num_tokens();
  CHECK_HOST(rows >= 24 && rows <= 64 && rows % 8 == 0);
  const auto epi = ergo_detail::make_params<kH>(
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
  const auto ws = plane.get_workspace<8>(rows * kH * sizeof(bf16_t));
  const ergo_direct::Params params{{nullptr}, epi, ws, plane.rank};
  constexpr auto kernel = ergo_direct::finish;
  LaunchKernel(dim3(rows, 8), 128, shape.get_device()).enable_pdl(true)(kernel, params);
}
}  // namespace sglang::host::distributed::push
