// SPDX-License-Identifier: Apache-2.0
// Request-owner exchanges for TP8 DSpark verification (vocab 262144, 32768 columns per rank).
// Rank r owns requests [r * full + min(r, extra), ...) of the batch. Every kernel that
// touches the pull plane's semaphores runs on the main stream with the same grid on all ranks.
// Data movement is a raw 16-byte copy.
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

#include <algorithm>
#include <bit>
#include <cstdint>

namespace sglang::ergo_owner {

using vec_t = device::AlignedVector<uint32_t, 4>;
inline constexpr uint32_t kPeers = 8;
inline constexpr uint32_t kVocab = 262144;
inline constexpr uint32_t kWidth = kVocab / kPeers;
inline constexpr uint32_t kCTA = 512;
inline constexpr uint32_t kUnroll = 4;
inline constexpr uint32_t kChunkVecs = kUnroll * 32;
inline constexpr uint32_t kMaxBatch = 256;

struct ExchangeParams {
  const void* src;
  const int64_t* peers;
  device::distributed::Semaphore* sem_local;
  device::distributed::Semaphore* sem_mc;
  uint32_t rank;
  uint32_t full;
  uint32_t extra;
  uint32_t rows_per_req;
};

// Send each owner its rows of this rank's [rows, 32768] shard, into the original row
// position of the owner's [rows, 262144] buffer.
template <uint32_t kElemBytes, bool kFenced>
__global__ __launch_bounds__(kCTA, 1) void exchange_rows_kernel(const __grid_constant__ ExchangeParams p) {
  using namespace device;
  constexpr uint32_t kChunks = kWidth * kElemBytes / 16 / kChunkVecs;
  const auto barrier = distributed::McBarrier{p.sem_local, p.sem_mc, kPeers};
  if constexpr (kFenced) {
    barrier.arrive_relaxed();
    __syncthreads();
  }
  const uint32_t warp = blockIdx.x + gridDim.x * (threadIdx.x / kWarpThreads);
  const uint32_t lane = threadIdx.x % kWarpThreads;
  const uint32_t nwarps = gridDim.x * (kCTA / kWarpThreads);
  const uint32_t total = (p.full + (p.extra != 0)) * p.rows_per_req * kPeers * kChunks;
  for (uint32_t chunk = warp; chunk < total; chunk += nwarps) {
    const uint32_t stripe = chunk / kChunks;
    const uint32_t col = chunk - stripe * kChunks;
    const uint32_t owner = (stripe + p.rank) % kPeers;
    const uint32_t local = stripe / kPeers;
    if (local >= (p.full + (owner < p.extra)) * p.rows_per_req) continue;
    const int64_t row = static_cast<int64_t>(owner * p.full + min(owner, p.extra)) * p.rows_per_req + local;
    const int64_t src = (row * kChunks + col) * kChunkVecs + lane;
    const int64_t dst = ((row * kPeers + p.rank) * kChunks + col) * kChunkVecs + lane;
    auto* out = reinterpret_cast<uint8_t*>(p.peers[owner]);
    vec_t v[kUnroll];
#pragma unroll
    for (uint32_t i = 0; i < kUnroll; ++i) ptx::ld_global_16B(v[i], p.src, src + i * kWarpThreads);
#pragma unroll
    for (uint32_t i = 0; i < kUnroll; ++i) ptx::st_global_16B(v[i], out, dst + i * kWarpThreads);
  }
  if constexpr (kFenced) {
    __syncthreads();
    barrier.arrive_rel_acq();
  }
}

// Both exchanges of one step in a single launch: FP32 target rows and BF16 draft rows.
struct DualParams {
  ExchangeParams target;
  ExchangeParams draft;
};

template <uint32_t kElemBytes>
SGL_DEVICE void exchange_body(const ExchangeParams& p, uint32_t warp, uint32_t nwarps) {
  using namespace device;
  constexpr uint32_t kChunks = kWidth * kElemBytes / 16 / kChunkVecs;
  const uint32_t lane = threadIdx.x % kWarpThreads;
  const uint32_t total = (p.full + (p.extra != 0)) * p.rows_per_req * kPeers * kChunks;
  for (uint32_t chunk = warp; chunk < total; chunk += nwarps) {
    const uint32_t stripe = chunk / kChunks;
    const uint32_t col = chunk - stripe * kChunks;
    const uint32_t owner = (stripe + p.rank) % kPeers;
    const uint32_t local = stripe / kPeers;
    if (local >= (p.full + (owner < p.extra)) * p.rows_per_req) continue;
    const int64_t row = static_cast<int64_t>(owner * p.full + min(owner, p.extra)) * p.rows_per_req + local;
    const int64_t src = (row * kChunks + col) * kChunkVecs + lane;
    const int64_t dst = ((row * kPeers + p.rank) * kChunks + col) * kChunkVecs + lane;
    auto* out = reinterpret_cast<uint8_t*>(p.peers[owner]);
    vec_t v[kUnroll];
#pragma unroll
    for (uint32_t i = 0; i < kUnroll; ++i) ptx::ld_global_16B(v[i], p.src, src + i * kWarpThreads);
#pragma unroll
    for (uint32_t i = 0; i < kUnroll; ++i) ptx::st_global_16B(v[i], out, dst + i * kWarpThreads);
  }
}

__global__ __launch_bounds__(kCTA, 1) void exchange_dual_kernel(const __grid_constant__ DualParams p) {
  using namespace device;
  const auto barrier = distributed::McBarrier{p.target.sem_local, p.target.sem_mc, kPeers};
  barrier.arrive_relaxed();
  __syncthreads();
  const uint32_t warp = blockIdx.x + gridDim.x * (threadIdx.x / kWarpThreads);
  const uint32_t nwarps = gridDim.x * (kCTA / kWarpThreads);
  exchange_body<4>(p.target, warp, nwarps);
  exchange_body<2>(p.draft, warp, nwarps);
  __syncthreads();
  barrier.arrive_rel_acq();
}

// ---- simulated bonus: argmax(probs[row] / noise[row]) ----
inline constexpr uint32_t kBonusSplits = 16;
inline constexpr uint32_t kBonusThreads = 256;

struct Best {
  float v;
  int i;
};

// torch.argmax order: NaN wins, then the larger value, then the lower index.
SGL_DEVICE Best better(Best a, Best b) {
  const bool an = isnan(a.v), bn = isnan(b.v);
  if (an || bn) {
    if (an && bn) return a.i < b.i ? a : b;
    return an ? a : b;
  }
  if (b.v > a.v) return b;
  if (a.v > b.v) return a;
  return a.i < b.i ? a : b;
}

template <uint32_t kThreads>
SGL_DEVICE Best block_best(Best x) {
  __shared__ float sv[kThreads / 32];
  __shared__ int si[kThreads / 32];
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    Best y{__shfl_xor_sync(0xffffffff, x.v, o), __shfl_xor_sync(0xffffffff, x.i, o)};
    x = better(x, y);
  }
  const uint32_t w = threadIdx.x / 32, l = threadIdx.x % 32;
  if (l == 0) {
    sv[w] = x.v;
    si[w] = x.i;
  }
  __syncthreads();
  x = Best{sv[0], si[0]};
#pragma unroll
  for (uint32_t k = 1; k < kThreads / 32; ++k) x = better(x, Best{sv[k], si[k]});
  return x;
}

struct BonusParams {
  const float* probs;  // [n, stride, vocab]
  const float* noise;  // [n, vocab]
  const int64_t* len;  // [1]
  float* part_v;       // [n, splits]
  int* part_i;
  int64_t* out;        // [n]
  uint32_t stride;
};

__global__ __launch_bounds__(kBonusThreads) void bonus_partial_kernel(const __grid_constant__ BonusParams p) {
  constexpr uint32_t kVecs = kVocab / 4 / kBonusSplits;
  const uint32_t req = blockIdx.y;
  const int64_t row = static_cast<int64_t>(req) * p.stride + p.len[0];
  const float4* pr = reinterpret_cast<const float4*>(p.probs + row * kVocab) + blockIdx.x * kVecs;
  const float4* nz = reinterpret_cast<const float4*>(p.noise + static_cast<int64_t>(req) * kVocab) + blockIdx.x * kVecs;
  Best best{-INFINITY, 0x7fffffff};
#pragma unroll 4
  for (uint32_t k = threadIdx.x; k < kVecs; k += kBonusThreads) {
    const float4 a = pr[k], b = nz[k];
    const int base = (blockIdx.x * kVecs + k) * 4;
    best = better(best, Best{__fdiv_rn(a.x, b.x), base});
    best = better(best, Best{__fdiv_rn(a.y, b.y), base + 1});
    best = better(best, Best{__fdiv_rn(a.z, b.z), base + 2});
    best = better(best, Best{__fdiv_rn(a.w, b.w), base + 3});
  }
  best = block_best<kBonusThreads>(best);
  if (threadIdx.x == 0) {
    p.part_v[req * kBonusSplits + blockIdx.x] = best.v;
    p.part_i[req * kBonusSplits + blockIdx.x] = best.i;
  }
}

__global__ void bonus_final_kernel(const __grid_constant__ BonusParams p) {
  const uint32_t req = blockIdx.x;
  const uint32_t k = req * kBonusSplits + (threadIdx.x % kBonusSplits);
  Best x{p.part_v[k], p.part_i[k]};
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) {
    Best y{__shfl_xor_sync(0xffffffff, x.v, o), __shfl_xor_sync(0xffffffff, x.i, o)};
    x = better(x, y);
  }
  if (threadIdx.x == 0) p.out[req] = x.i;
}

// ---- result exchange ----
struct ResultParams {
  const int32_t* correct;     // [n] native accept length
  const int64_t* bonus;       // [n] native bonus, or simulated bonus when sim != nullptr
  const int64_t* sim;         // [1] or nullptr
  const int64_t* peers;       // int4 [kMaxBatch] per rank
  device::distributed::Semaphore* sem_local;
  device::distributed::Semaphore* sem_mc;
  int32_t* out_correct;
  int64_t* out_bonus;
  int32_t* out_trim;
  uint32_t rank, first, n, bs;
};

__global__ void exchange_results_kernel(const __grid_constant__ ResultParams p) {
  const auto barrier = device::distributed::McBarrier{p.sem_local, p.sem_mc, kPeers};
  barrier.arrive_relaxed();
  __syncthreads();
  for (uint32_t t = threadIdx.x; t < p.n * kPeers; t += blockDim.x) {
    const uint32_t i = t / kPeers, peer = t % kPeers;
    const int c = p.sim != nullptr ? static_cast<int>(p.sim[0]) : p.correct[i];
    const int4 rec = make_int4(c, static_cast<int>(p.bonus[i]), 0, 0);
    reinterpret_cast<int4*>(p.peers[peer])[p.first + i] = rec;
  }
  __syncthreads();
  barrier.arrive_rel_acq();
  __syncthreads();
  const int4* mine = reinterpret_cast<const int4*>(p.peers[p.rank]);
  for (uint32_t i = threadIdx.x; i < p.bs; i += blockDim.x) {
    const int4 rec = __ldcg(mine + i);
    p.out_correct[i] = rec.x;
    p.out_bonus[i] = rec.y;
    p.out_trim[i] = rec.z;
  }
}

// ---- embedding rows read from the owning rank's shard ----
struct EmbedParams {
  const void* ids;
  const int64_t* peers;
  const uint32_t* hot;
  uint32_t* out;
  int64_t hot_id;
  uint32_t shard, vocab, vecs;
  bool wide;
};

__global__ void peer_embed_kernel(const __grid_constant__ EmbedParams p) {
  const int64_t row = blockIdx.x;
  const uint32_t c = blockIdx.y * blockDim.x + threadIdx.x;
  if (c >= p.vecs) return;
  const int64_t tok = p.wide ? static_cast<const int64_t*>(p.ids)[row] : static_cast<const int32_t*>(p.ids)[row];
  uint4 v = make_uint4(0, 0, 0, 0);
  if (tok >= 0 && tok < p.vocab) {
    const uint4* src;
    if (tok == p.hot_id) {
      src = reinterpret_cast<const uint4*>(p.hot);
    } else {
      const uint32_t owner = static_cast<uint32_t>(tok) / p.shard;
      src = reinterpret_cast<const uint4*>(p.peers[owner]) + static_cast<int64_t>(tok - owner * p.shard) * p.vecs;
    }
    v = __ldg(src + c);
    // The all-reduce adds +0.0 to every value, which turns -0.0 into +0.0.
    constexpr uint32_t kNegZero = 0x80000000u;
    if (v.x == kNegZero) v.x = 0;
    if (v.y == kNegZero) v.y = 0;
    if (v.z == kNegZero) v.z = 0;
    if (v.w == kNegZero) v.w = 0;
  }
  reinterpret_cast<uint4*>(p.out)[row * p.vecs + c] = v;
}

struct Kernels {
  using TensorView = tvm::ffi::TensorView;
  using CommunicatorRef = host::distributed::CommunicatorRef;

  static ExchangeParams make(
      CommunicatorRef comm, TensorView src, TensorView peers, uint32_t bs, uint32_t rows_per_req, bool fp32,
      host::SymbolicDevice& dev) {
    using namespace host;
    const auto& pull = comm->get_pull_obj();
    CHECK_HOST(pull.world_size == kPeers && pull.capacity > 0 && pull.mc_semaphore != nullptr)
        << "owner exchange needs the TP8 multicast pull plane";
    CHECK_HOST(bs >= 1 && bs <= kMaxBatch && rows_per_req >= 1 && rows_per_req <= 16) << "bad owner batch";
    auto rows = SymbolicSize{"rows"};
    dev.set_options<kDLGPU>();
    if (fp32) {
      TensorMatcher({rows, kWidth}).with_dtype<fp32_t>().with_device(dev).verify(src);
    } else {
      TensorMatcher({rows, kWidth}).with_dtype<bf16_t>().with_device(dev).verify(src);
    }
    TensorMatcher({kPeers}).with_dtype<int64_t>().with_device(dev).verify(peers);
    CHECK_HOST(rows.unwrap() >= static_cast<int64_t>(bs) * rows_per_req) << "too few rows";
    CHECK_HOST(std::bit_cast<uintptr_t>(src.data_ptr()) % 16 == 0) << "unaligned input";
    return ExchangeParams{
        src.data_ptr(), static_cast<const int64_t*>(peers.data_ptr()), pull.semaphores[pull.rank],
        pull.mc_semaphore, static_cast<uint32_t>(pull.rank), bs / kPeers, bs % kPeers, rows_per_req};
  }

  // fenced: barriers inside the launch (main stream). Otherwise the caller fences around it.
  static void rows(
      CommunicatorRef comm, TensorView src, TensorView peers, uint32_t bs, uint32_t rows_per_req, uint32_t blocks,
      bool fenced) {
    using namespace host;
    auto dev = SymbolicDevice{};
    const bool fp32 = is_type<fp32_t>(src.dtype());
    const auto p = make(comm, src, peers, bs, rows_per_req, fp32, dev);
    CHECK_HOST(blocks >= 1 && blocks <= 256) << "bad CTA count";
    if (fenced) blocks = std::min(blocks, comm->get_pull_obj().capacity);
    auto* k = fp32 ? (fenced ? exchange_rows_kernel<4, true> : exchange_rows_kernel<4, false>)
                   : (fenced ? exchange_rows_kernel<2, true> : exchange_rows_kernel<2, false>);
    LaunchKernel(blocks, kCTA, dev.unwrap())(k, p);
  }

  static void dual(
      CommunicatorRef comm, TensorView tsrc, TensorView tpeers, uint32_t trows, TensorView dsrc, TensorView dpeers,
      uint32_t drows, uint32_t bs, uint32_t blocks) {
    using namespace host;
    auto dev = SymbolicDevice{};
    DualParams p{make(comm, tsrc, tpeers, bs, trows, true, dev), make(comm, dsrc, dpeers, bs, drows, false, dev)};
    blocks = std::max(1u, std::min(blocks, comm->get_pull_obj().capacity));
    LaunchKernel(blocks, kCTA, dev.unwrap())(exchange_dual_kernel, p);
  }

  static void bonus(
      TensorView probs, TensorView noise, TensorView len, TensorView part_v, TensorView part_i, TensorView out) {
    using namespace host;
    auto n = SymbolicSize{"n"};
    auto s = SymbolicSize{"stride"};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLGPU>();
    TensorMatcher({n, s, kVocab}).with_dtype<fp32_t>().with_device(dev).verify(probs);
    TensorMatcher({n, kVocab}).with_dtype<fp32_t>().with_device(dev).verify(noise);
    TensorMatcher({1}).with_dtype<int64_t>().with_device(dev).verify(len);
    TensorMatcher({n, kBonusSplits}).with_dtype<fp32_t>().with_device(dev).verify(part_v);
    TensorMatcher({n, kBonusSplits}).with_dtype<int32_t>().with_device(dev).verify(part_i);
    TensorMatcher({n}).with_dtype<int64_t>().with_device(dev).verify(out);
    BonusParams p{
        static_cast<const float*>(probs.data_ptr()), static_cast<const float*>(noise.data_ptr()),
        static_cast<const int64_t*>(len.data_ptr()), static_cast<float*>(part_v.data_ptr()),
        static_cast<int*>(part_i.data_ptr()),        static_cast<int64_t*>(out.data_ptr()),
        static_cast<uint32_t>(s.unwrap())};
    LaunchKernel(dim3(kBonusSplits, static_cast<uint32_t>(n.unwrap())), kBonusThreads, dev.unwrap())(
        bonus_partial_kernel, p);
    LaunchKernel(static_cast<uint32_t>(n.unwrap()), 32, dev.unwrap())(bonus_final_kernel, p);
  }

  static void embed(
      TensorView ids, TensorView peers, TensorView hot, int64_t hot_id, uint32_t shard, uint32_t world,
      TensorView out) {
    using namespace host;
    auto n = SymbolicSize{"n"};
    auto h = SymbolicSize{"h"};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLGPU>();
    TensorMatcher({n, h}).with_dtype<fp32_t>().with_device(dev).verify(out);
    TensorMatcher({h}).with_dtype<fp32_t>().with_device(dev).verify(hot);
    TensorMatcher({world}).with_dtype<int64_t>().with_device(dev).verify(peers);
    const bool wide = is_type<int64_t>(ids.dtype());
    if (wide) {
      TensorMatcher({n}).with_dtype<int64_t>().with_device(dev).verify(ids);
    } else {
      TensorMatcher({n}).with_dtype<int32_t>().with_device(dev).verify(ids);
    }
    CHECK_HOST(h.unwrap() % 4 == 0 && shard > 0) << "bad embedding shape";
    const uint32_t vecs = static_cast<uint32_t>(h.unwrap() / 4);
    EmbedParams p{
        ids.data_ptr(),
        static_cast<const int64_t*>(peers.data_ptr()),
        static_cast<const uint32_t*>(hot.data_ptr()),
        static_cast<uint32_t*>(out.data_ptr()),
        hot_id,
        shard,
        shard * world,
        vecs,
        wide};
    LaunchKernel(dim3(static_cast<uint32_t>(n.unwrap()), (vecs + 255) / 256), 256, dev.unwrap())(peer_embed_kernel, p);
  }

  static void results(
      CommunicatorRef comm, TensorView correct, TensorView bonus, TensorView sim, bool simulated, TensorView peers,
      uint32_t bs, TensorView out_correct, TensorView out_bonus, TensorView out_trim) {
    using namespace host;
    const auto& pull = comm->get_pull_obj();
    CHECK_HOST(pull.world_size == kPeers && pull.capacity > 0 && pull.mc_semaphore != nullptr) << "needs TP8";
    CHECK_HOST(bs >= 1 && bs <= kMaxBatch) << "bad owner batch";
    const uint32_t rank = pull.rank, full = bs / kPeers, extra = bs % kPeers;
    const uint32_t n = full + (rank < extra);
    // Below eight requests the later ranks own none and pass one ignored entry.
    const uint32_t given = std::max(n, 1u);
    auto dev = SymbolicDevice{};
    dev.set_options<kDLGPU>();
    TensorMatcher({given}).with_dtype<int32_t>().with_device(dev).verify(correct);
    TensorMatcher({given}).with_dtype<int64_t>().with_device(dev).verify(bonus);
    TensorMatcher({kPeers}).with_dtype<int64_t>().with_device(dev).verify(peers);
    TensorMatcher({bs}).with_dtype<int32_t>().with_device(dev).verify(out_correct);
    TensorMatcher({bs}).with_dtype<int64_t>().with_device(dev).verify(out_bonus);
    TensorMatcher({bs}).with_dtype<int32_t>().with_device(dev).verify(out_trim);
    if (simulated) TensorMatcher({1}).with_dtype<int64_t>().with_device(dev).verify(sim);
    ResultParams p{
        static_cast<const int32_t*>(correct.data_ptr()),
        static_cast<const int64_t*>(bonus.data_ptr()),
        simulated ? static_cast<const int64_t*>(sim.data_ptr()) : nullptr,
        static_cast<const int64_t*>(peers.data_ptr()),
        pull.semaphores[rank],
        pull.mc_semaphore,
        static_cast<int32_t*>(out_correct.data_ptr()),
        static_cast<int64_t*>(out_bonus.data_ptr()),
        static_cast<int32_t*>(out_trim.data_ptr()),
        rank,
        rank * full + std::min(rank, extra),
        n,
        bs};
    LaunchKernel(1, 256, dev.unwrap())(exchange_results_kernel, p);
  }
};

}  // namespace sglang::ergo_owner
