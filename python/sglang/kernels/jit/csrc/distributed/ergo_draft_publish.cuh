// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// Multicast the full BF16 logits only for post-Markov pulls. The sole
// participant in the pull communicator remains the main stream.
#pragma once

#include <sgl_kernel/ffi.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/distributed/communicator.cuh>
#include <dlpack/dlpack.h>
#include <tvm/ffi/extra/stl.h>
#include <tvm/ffi/object.h>
#include <bit>
#include <cstdint>

namespace sglang {

// No PDL. Once each on the main stream before the fork and after its join.
// Exactly one CTA on each rank. No semaphore is accessed from the publisher.
__global__ void draft_publish_fence_kernel(
    device::distributed::Semaphore* local, device::distributed::Semaphore* mc, uint32_t world_size) {
  const auto barrier = device::distributed::McBarrier{local, mc, world_size};
  barrier.arrive_rel_acq();
}

struct DraftPublishParams {
  const void* input;
  uint8_t* output_mc;
  uint32_t rows;
  uint32_t rank;
};

// No rendezvous or dependency on a target collective. All peers write
// disjoint 32768-column slices of a dedicated [rows, 262144] BF16 output.
__global__ __launch_bounds__(512, 1) void draft_publish_kernel(const __grid_constant__ DraftPublishParams p) {
  using namespace device;
  using vec_t = AlignedVector<packed_t<bf16_t>, 4>;
  constexpr uint32_t kUnroll = 4, kVecsPerChunk = kUnroll * kWarpThreads;
  constexpr uint32_t kChunksPerRank = 32768 / 8 / kVecsPerChunk;
  const auto warp = blockIdx.x + gridDim.x * (threadIdx.x / kWarpThreads);
  const auto lane = threadIdx.x % kWarpThreads;
  for (auto chunk = warp; chunk < p.rows * kChunksPerRank; chunk += gridDim.x * (512 / kWarpThreads)) {
    const auto row = chunk / kChunksPerRank;
    const auto col = chunk % kChunksPerRank;
    const auto src = chunk * kVecsPerChunk + lane;
    const auto dst = ((row * 8 + p.rank) * kChunksPerRank + col) * kVecsPerChunk + lane;
    vec_t vecs[kUnroll];
#pragma unroll
    for (uint32_t i = 0; i < kUnroll; ++i) {
      ptx::ld_global_16B(vecs[i], p.input, src + i * kWarpThreads);
    }
#pragma unroll
    for (uint32_t i = 0; i < kUnroll; ++i) {
      ptx::st_multimem_16B(vecs[i], p.output_mc, dst + i * kWarpThreads);
    }
  }
}


struct PeerRowsParams {
  const void* input;
  const int64_t* peers;
  uint32_t rank;
  uint32_t full;
  uint32_t extra;
};

// The source always has physical stride 32768 BF16 on TP8. Keep each row's
// original global index and rotate destinations across the senders. The
// leading extra ranks each own one additional seven-row request.
__global__ __launch_bounds__(512, 1) void draft_owner_rows_kernel(const __grid_constant__ PeerRowsParams p) {
  using namespace device;
  using vec_t = AlignedVector<packed_t<bf16_t>, 4>;
  constexpr uint32_t kGamma = 7, kPeers = 8;
  constexpr uint32_t kUnroll = 4, kVecsPerChunk = kUnroll * kWarpThreads;
  constexpr uint32_t kChunksPerRank = 32768 / 8 / kVecsPerChunk;
  const auto warp = blockIdx.x + gridDim.x * (threadIdx.x / kWarpThreads);
  const auto lane = threadIdx.x % kWarpThreads;
  const auto total = (p.full + (p.extra != 0)) * kGamma * kPeers * kChunksPerRank;
  for (auto chunk = warp; chunk < total; chunk += gridDim.x * (512 / kWarpThreads)) {
    const auto stripe = chunk / kChunksPerRank;
    const auto owner = (stripe + p.rank) % kPeers;
    const auto local = stripe / kPeers;
    if (local >= (p.full + (owner < p.extra)) * kGamma) continue;
    const auto row = (owner * p.full + min(owner, p.extra)) * kGamma + local;
    const auto col = chunk % kChunksPerRank;
    const auto src = (row * kChunksPerRank + col) * kVecsPerChunk + lane;
    const auto dst = ((row * kPeers + p.rank) * kChunksPerRank + col) * kVecsPerChunk + lane;
    auto* output = reinterpret_cast<uint8_t*>(p.peers[owner]);
    vec_t vecs[kUnroll];
#pragma unroll
    for (uint32_t i = 0; i < kUnroll; ++i) {
      ptx::ld_global_16B(vecs[i], p.input, src + i * kWarpThreads);
    }
#pragma unroll
    for (uint32_t i = 0; i < kUnroll; ++i) {
      ptx::st_global_16B(vecs[i], output, dst + i * kWarpThreads);
    }
  }
}

struct DraftPublish {
  using TensorView = tvm::ffi::TensorView;
  using CommunicatorRef = host::distributed::CommunicatorRef;

  static void fence(CommunicatorRef comm, TensorView shard) {
    using namespace host;
    const auto& pull = comm->get_pull_obj();
    auto dev = SymbolicDevice{};
    check(shard, dev);
    CHECK_HOST(pull.world_size == 8 && pull.capacity > 0 && pull.mc_semaphore != nullptr)
        << "draft publish requires TP8 multicast";
    LaunchKernel(1, 32, dev.unwrap())(
        draft_publish_fence_kernel, pull.semaphores[pull.rank], pull.mc_semaphore, pull.world_size);
  }

  static void send(CommunicatorRef comm, TensorView shard, int64_t output_mc, uint32_t blocks) {
    using namespace host;
    const auto& pull = comm->get_pull_obj();
    auto dev = SymbolicDevice{};
    const auto rows = check(shard, dev);
    CHECK_HOST(pull.world_size == 8 && pull.rank < 8 && pull.mc_semaphore != nullptr) << "invalid TP8 communicator";
    CHECK_HOST(output_mc != 0 && output_mc % 16 == 0) << "invalid multicast alias";
    CHECK_HOST(blocks == 1 || blocks == 2 || blocks == 4 || blocks == 8) << "unsupported CTA count";
    const auto p = DraftPublishParams{
        shard.data_ptr(), std::bit_cast<uint8_t*>(output_mc), rows, static_cast<uint32_t>(pull.rank)};
    LaunchKernel(blocks, 512, dev.unwrap())(draft_publish_kernel, p);
  }

  static void rows(CommunicatorRef comm, TensorView shard, TensorView peers, uint32_t raw_bs, uint32_t blocks) {
    using namespace host;
    const auto& pull = comm->get_pull_obj();
    auto dev = SymbolicDevice{};
    const auto rows = check(shard, dev);
    TensorMatcher({8}).with_dtype<int64_t>().with_device(dev).verify(peers);
    CHECK_HOST(pull.world_size == 8 && pull.rank < 8 && pull.mc_semaphore != nullptr) << "invalid TP8 communicator";
    CHECK_HOST(raw_bs >= 24 && raw_bs <= 64 && rows % 7 == 0 && rows >= 7 * raw_bs) << "invalid owner batch";
    CHECK_HOST(blocks == 1 || blocks == 2 || blocks == 4 || blocks == 8) << "unsupported CTA count";
    const auto p = PeerRowsParams{
        shard.data_ptr(), static_cast<const int64_t*>(peers.data_ptr()), static_cast<uint32_t>(pull.rank),
        raw_bs / 8, raw_bs % 8};
    LaunchKernel(blocks, 512, dev.unwrap())(draft_owner_rows_kernel, p);
  }

 private:
  static uint32_t check(TensorView shard, host::SymbolicDevice& dev) {
    using namespace host;
    auto rows = SymbolicSize{"rows"};
    auto width = SymbolicSize{"width"};
    auto dtype = SymbolicDType{};
    dtype.set_options<bf16_t>();
    dev.set_options<kDLGPU>();
    TensorMatcher({rows, width}).with_dtype(dtype).with_device(dev).verify(shard);
    CHECK_HOST(rows.unwrap() > 32 && rows.unwrap() <= 448 && width.unwrap() == 32768)
        << "draft publication needs 33..448 TP8 BF16 shards";
    CHECK_HOST(std::bit_cast<uintptr_t>(shard.data_ptr()) % 16 == 0) << "unaligned input";
    return static_cast<uint32_t>(rows.unwrap());
  }
};
}  // namespace sglang
