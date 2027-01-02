// SPDX-License-Identifier: Apache-2.0
// SGLANG_OPT_ERGO_DRAFT: push kernels of the TP8 Ergo DSpark draft (hidden 8192).
// Both run on the shared push plane, on the main stream, with the same grid on every rank.
#pragma once

#include <sgl_kernel/distributed/push/epilogue/residual_rms_norm.cuh>
#include <sgl_kernel/distributed/push/prologue/load.cuh>

#include "launch.cuh"
#include <cstdint>

namespace sglang::ergo_draft {

using namespace sglang::device;
using namespace sglang::device::distributed;
using namespace sglang::device::distributed::push;
namespace io = sglang::device::ptx;

inline constexpr uint32_t kWorld = 8;
inline constexpr uint32_t kHidden = 8192;
inline constexpr uint32_t kRowVecs = kHidden / 8;
using Vec = VecStorage<bf16_t>;
using Lamport = VecLamport<bf16_t>;

// Reversible stand-in for an all-zero word on the wire: two signaling NaNs, which no
// rounded fp32 result carries (the embedding table is checked for it at startup).
template <bool kEncode>
SGL_DEVICE void escape_zero(Vec& v) {
  constexpr uint32_t kEscape = 0x7f817f81u;
  auto* w = reinterpret_cast<uint32_t*>(v.data());
#pragma unroll
  for (uint32_t i = 0; i < 4; ++i) {
    if (w[i] == (kEncode ? 0u : kEscape)) w[i] = kEncode ? kEscape : 0u;
  }
}

SGL_DEVICE Vec poll_one(const void* base, uint32_t idx) {
  Vec v;
  do {
    io::ld_relaxed_16B(v, base, idx);
  } while (Lamport::has_pos_zero(v.data()));
  return v;
}

SGL_DEVICE void clear_one(void* base, uint32_t idx) {
  Vec zero;
  Lamport::fill_pos_zero(zero.data());
  io::st_global_16B(zero, base, idx);
}

#define DRAFT_KERNEL(C)                                                                                  \
  __global__ __cluster_dims__(1, C, 1) __launch_bounds__(kRowVecs / (C)) void

using Epi = ResidualRMSNorm<kHidden>;

struct ArParams {
  const bf16_t* partial;
  Epi::Params epi;
  PushWorkSpace<kWorld> ws;
  uint32_t rank;
  uint32_t chunk;  // vectors of one rank's rows: ceil(rows / 8) * kRowVecs
};

// Row r belongs to rank r % 8. Slot (dst, src) holds [0, chunk): src's partials of dst's
// rows, and [chunk, 2 chunk): src's reduced rows. Every rank launches the rows in the same
// order, so a grid larger than one wave still makes progress.
// The sum is the 1-shot kernel's: same input remap, rank order and rounding.
template <uint32_t kC, bool kEarly, bool kMulticast>
DRAFT_KERNEL(kC) ar_norm_kernel(const __grid_constant__ ArParams p) {
  using Tile = RowTile<kHidden, kC>;
  __shared__ typename Epi::template Smem<kC, Tile::kNumWarps> smem;
  smem.init();

  const uint32_t row = blockIdx.x, owner = row % kWorld, k = row / kWorld;
  const uint32_t col = blockIdx.y * Tile::kNumThreads + threadIdx.x;
  const uint32_t vid = row * kRowVecs + col;
  const uint32_t idx = k * kRowVecs + col;
  const bool mine = owner == p.rank;

  PDLWaitPrimary<true>();
  const auto epoch = PushEpoch<kWorld>{p.ws};
  Vec part;
  part.load(assume_global(p.partial), vid);
  Lamport::clear_pos_zero(part.data());
  io::st_relaxed_16B(part, epoch.slot_ptr(owner, p.rank), idx);
  if constexpr (kEarly) PDLTriggerSecondary<true>();
  const auto epi = Epi{p.epi, row, col, vid};

  Vec x;
  if (mine) {
    const auto poll = PollPort<bf16_t, kWorld>{p.ws.workspaces[p.rank] + epoch.slot_offset(), p.ws.slot_bytes};
    x = poll.wait_reduce(idx);
    poll.reset(idx);
    Vec wire = x;
    escape_zero<true>(wire);
    if constexpr (kMulticast) {
      io::st_multimem_16B(wire, p.ws.mc_workspace + epoch.slot_offset(p.rank), p.chunk + idx);
    } else {
#pragma unroll
      for (uint32_t s = 1; s < kWorld; ++s) {
        io::st_relaxed_16B(wire, epoch.slot_ptr((p.rank + s) % kWorld, p.rank), p.chunk + idx);
      }
    }
  } else {
    void* src = epoch.slot_ptr(p.rank, owner);
    x = poll_one(src, p.chunk + idx);
    escape_zero<false>(x);
    clear_one(src, p.chunk + idx);
  }

  epi.store(x, smem);
  if constexpr (!kEarly) PDLTriggerSecondary<true>();
  if constexpr (kMulticast) {
    if (mine) {  // the multicast copy that landed here
      void* self = epoch.slot_ptr(p.rank, p.rank);
      poll_one(self, p.chunk + idx);
      clear_one(self, p.chunk + idx);
    }
  }
  __syncthreads();
  epoch.commit(blockIdx.x * kC + blockIdx.y, gridDim.x * kC);
}

struct EmbedParams {
  const void* ids;
  const float* table;  // this rank's [shard, kHidden]
  const bf16_t* hot;   // [kHidden], the row of `hot_id`
  bf16_t* residual;
  bf16_t* out;
  const bf16_t* weight;
  PushWorkSpace<kWorld> ws;
  int64_t hot_id;
  uint32_t shard;
  uint32_t rank;
  float eps;
  bool wide;
};

// bf16(embedding[id] + 0): what the fp32 all-reduce and the cast after it produce.
SGL_DEVICE Vec embed_vec(const float* row, uint32_t col) {
  const float4 a = reinterpret_cast<const float4*>(row)[2 * col];
  const float4 b = reinterpret_cast<const float4*>(row)[2 * col + 1];
  Vec v;
  v[0] = __floats2bfloat162_rn(__fadd_rn(a.x, 0.0f), __fadd_rn(a.y, 0.0f));
  v[1] = __floats2bfloat162_rn(__fadd_rn(a.z, 0.0f), __fadd_rn(a.w, 0.0f));
  v[2] = __floats2bfloat162_rn(__fadd_rn(b.x, 0.0f), __fadd_rn(b.y, 0.0f));
  v[3] = __floats2bfloat162_rn(__fadd_rn(b.z, 0.0f), __fadd_rn(b.w, 0.0f));
  return v;
}

// residual = bf16(embedding[id]), out = rmsnorm(residual). The owning rank sends the row to
// its peers; `hot_id` (the mask token) is read locally. One phase of the plane is used as a
// flat [rows, kHidden] buffer followed by one marker per rank. The markers make every rank
// hear from every peer even when no row travels, which the two-phase plane relies on.
template <uint32_t kC>
DRAFT_KERNEL(kC) embed_norm_kernel(const __grid_constant__ EmbedParams p) {
  using Tile = RowTile<kHidden, kC>;
  __shared__ ClusterRowSum<kC, Tile::kNumWarps, 1> smem;
  smem.init();
  const uint32_t row = blockIdx.x;
  const uint32_t col = blockIdx.y * Tile::kNumThreads + threadIdx.x;
  const uint32_t vid = row * kRowVecs + col;
  Vec w;
  w.load(assume_global(p.weight), col);

  PDLWaitPrimary<true>();
  const auto epoch = PushEpoch<kWorld>{p.ws};
  const bool sync = blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x < kWorld && threadIdx.x != p.rank;
  const uint32_t marks = gridDim.x * kRowVecs;
  if (sync) {
    Vec one;
    one.fill(__float2bfloat162_rn(1.0f));
    io::st_relaxed_16B(one, epoch.slot_ptr(threadIdx.x), marks + p.rank);
  }
  const int64_t id = p.wide ? static_cast<const int64_t*>(p.ids)[row] : static_cast<const int32_t*>(p.ids)[row];
  Vec x;
  if (id == p.hot_id) {
    x.load(assume_global(p.hot), col);
  } else if (id < 0 || id >= int64_t{p.shard} * kWorld) {
    Lamport::fill_pos_zero(x.data());
  } else {
    const uint32_t owner = static_cast<uint32_t>(id) / p.shard;
    if (owner == p.rank) {
      x = embed_vec(p.table + (id - int64_t{owner} * p.shard) * kHidden, col);
      Vec wire = x;
      escape_zero<true>(wire);
#pragma unroll
      for (uint32_t s = 1; s < kWorld; ++s) {
        io::st_relaxed_16B(wire, epoch.slot_ptr((p.rank + s) % kWorld), vid);
      }
    } else {
      void* src = epoch.slot_ptr(p.rank);
      x = poll_one(src, vid);
      escape_zero<false>(x);
      clear_one(src, vid);
    }
  }
  x.store(assume_global(p.residual), vid);
  smem.wait_peers();
  smem.rms_norm(x, w, p.eps, 1.0f / kHidden).store(assume_global(p.out), vid);
  PDLTriggerSecondary<true>();
  if (sync) {
    void* src = epoch.slot_ptr(p.rank);
    poll_one(src, marks + threadIdx.x);
    clear_one(src, marks + threadIdx.x);
  }
  __syncthreads();
  epoch.commit(blockIdx.x * kC + blockIdx.y, gridDim.x * kC);
}

#undef DRAFT_KERNEL

struct Kernels {
  using TensorView = tvm::ffi::TensorView;
  using CommunicatorRef = host::distributed::CommunicatorRef;

  template <uint32_t kC>
  static void launch_ar(const ArParams& p, uint32_t rows, uint32_t flags, DLDevice dev) {
    constexpr auto pick = [](uint32_t f) {
      switch (f & 3) {
        case 0: return ar_norm_kernel<kC, false, false>;
        case 1: return ar_norm_kernel<kC, true, false>;
        case 2: return ar_norm_kernel<kC, false, true>;
        default: return ar_norm_kernel<kC, true, true>;
      }
    };
    host::LaunchKernel(dim3(rows, kC), kRowVecs / kC, dev).enable_pdl(true)(pick(flags), p);
  }

  // flags: 1 = release the dependent grid after the push, 2 = multicast the sums,
  // 4 = the stock 1-shot kernel (cluster of 8).
  static void ar_norm(
      CommunicatorRef comm, TensorView out, TensorView partial, TensorView residual, TensorView residual_out,
      TensorView weight, float eps, uint32_t cluster, uint32_t flags) {
    CallShape shape;
    const auto pro = Load::make_params(shape, partial, kHidden);
    const auto epi = Epi::make_params(shape, out, residual, residual_out, weight, eps);
    if (flags & 4) {
      namespace hp = host::distributed::push;
      using L = hp::PushLauncher<kWorld, kHidden, 8, true, false>;
      constexpr uint32_t kOne = hp::ONE_WAVE, kTrig = hp::ONE_WAVE | hp::TRIGGER_AFTER_PUSH;
      switch (flags & 3) {
        case 0: return L::launch<kOne, Load, Epi>(comm, shape, pro, epi);
        case 1: return L::launch<kTrig, Load, Epi>(comm, shape, pro, epi);
        case 2: return L::launch_multicast_if_available<kOne, Load, Epi>(comm, shape, pro, epi);
        default: return L::launch_multicast_if_available<kTrig, Load, Epi>(comm, shape, pro, epi);
      }
    }
    const auto& plane = comm->get_push_obj();
    const uint32_t rows = shape.get_num_tokens();
    const uint32_t chunk = (rows + kWorld - 1) / kWorld * kRowVecs;
    // Every rank owns a row, so every rank hears from every peer in this round.
    CHECK_HOST(rows >= kWorld && plane.world_size == kWorld) << "ergo draft ar: bad shape";
    if (plane.mc_workspace == nullptr) flags &= ~2u;
    const ArParams p{pro.partial, epi, plane.get_workspace<kWorld>(int64_t{chunk} * 32), plane.rank, chunk};
    const auto dev = shape.get_device();
    switch (cluster) {
      case 8: return launch_ar<8>(p, rows, flags, dev);
      case 4: return launch_ar<4>(p, rows, flags, dev);
      case 2: return launch_ar<2>(p, rows, flags, dev);
      case 1: return launch_ar<1>(p, rows, flags, dev);
      default: CHECK_HOST(false) << "ergo draft ar: bad cluster size";
    }
  }

  static void embed_norm(
      CommunicatorRef comm, TensorView ids, TensorView table, TensorView hot, int64_t hot_id, TensorView residual,
      TensorView out, TensorView weight, float eps) {
    using namespace host;
    CallShape shape;
    shape.verify_tensor(residual, kHidden);
    shape.verify_tensor(out, kHidden);
    shape.verify_weight(weight, kHidden);
    shape.verify_weight(hot, kHidden);
    const uint32_t rows = shape.get_num_tokens();
    auto shard = SymbolicSize{"shard"};
    TensorMatcher({shard, kHidden}).with_dtype<fp32_t>().with_device(shape.m_device).ensure_alignment(16).verify(table);
    const bool wide = is_type<int64_t>(ids.dtype());
    if (wide) {
      TensorMatcher({rows}).with_dtype<int64_t>().with_device(shape.m_device).verify(ids);
    } else {
      TensorMatcher({rows}).with_dtype<int32_t>().with_device(shape.m_device).verify(ids);
    }
    const auto& plane = comm->get_push_obj();
    CHECK_HOST(rows > 0 && plane.world_size == kWorld) << "ergo draft embed: bad shape";
    CHECK_HOST(int64_t{rows} * kHidden * 2 + kWorld * 16 <= plane.slot_bytes * kWorld) << "ergo draft embed: too many rows";
    const EmbedParams p{
        ids.data_ptr(),
        get_pointer<const float>(table),
        get_pointer<const bf16_t>(hot),
        get_pointer<bf16_t>(residual),
        get_pointer<bf16_t>(out),
        get_pointer<const bf16_t>(weight),
        plane.get_workspace<kWorld>(0),
        hot_id,
        static_cast<uint32_t>(shard.unwrap()),
        plane.rank,
        eps,
        wide};
    LaunchKernel(dim3(rows, 8), kRowVecs / 8, shape.get_device()).enable_pdl(true)(embed_norm_kernel<8>, p);
  }
};

}  // namespace sglang::ergo_draft
