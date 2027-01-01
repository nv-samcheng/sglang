// SPDX-License-Identifier: Apache-2.0
// Fused boundaries of Ergo's row-sharded (sequence-parallel) target verify, TP8, hidden 8192.
//
// Every rank owns R = T / 8 consecutive token rows. One boundary kernel, one row per cluster:
//   1. forms this rank's branch row: the rank-ordered FP32 sum (rounded to BF16) of the partials of the G ranks of
//      its group, pushed inline by this kernel or earlier by `ergo_sp_push`, or a row already complete locally;
//   2. runs Ergo's attention or MoE boundary arithmetic (the epilogues of ergo_norm.cuh, same widths);
//   3. stores the next input locally and, optionally, into every group member's gather buffer with plain
//      (bit-preserving) stores, then closes with one cross-rank release/acquire barrier.
//
// When T is not a multiple of 8, R = ceil(T / 8) and the partials past row T read as zero.
//
// The kernels run on a private communicator: its push plane carries the partials, its pull plane holds the gather
// buffers and the semaphores. All calls on it are ordered on one stream (a side-stream push joins before its
// consumer).
#pragma once
#include <sgl_kernel/activation.cuh>

#include <sgl_kernel/distributed/push/split.cuh>

#include "ergo_norm.cuh"
#include "launch.cuh"
#include <cstdint>

namespace sglang::device::distributed::push::ergo_sp {

using Vec = VecStorage<bf16_t>;
using Marker = VecLamport<bf16_t>;
constexpr uint32_t kW = 8;
constexpr uint32_t kH = 8192;
constexpr uint32_t kRowVecs = kH / 8;

enum Source : uint32_t { kInline = 0, kPushed = 1, kLocal = 2, kPre = 3 };

struct Gather {
  std::array<uint8_t*, kW> peers;  // gather buffer on every rank
  uint8_t* mc;                     // its multicast VA
  Semaphore* sem_local;
  Semaphore* sem_mc;
  uint32_t* arrive;  // rank-local arrival counter, zero between kernels
  uint32_t group;    // 1: no gather
  uint32_t sem_idx;
  uint32_t barrier;  // 1: close inside this kernel
  uint32_t flags;    // kFlags*
};

enum Flags : uint32_t {
  kMulticastSub = 1,  // gather a subgroup with one multicast store into the full [T, H] layout
  kPreload = 2,       // load the static weights before the PDL wait
  kLateTrigger = 4,   // release the dependent grid after the epilogue
};

struct Params {
  ErgoBoundaryParams b;
  const bf16_t* src;     // [gin * R, H] partials (inline) or [R, H] rows (local)
  const bf16_t* routed;  // [R, H]
  PushWorkSpace<kW> ws;
  Gather g;
  uint8_t* aux_mc;  // multicast VA of this capture's column in the packed [T, K * H] aux output, or null
  uint32_t aux_stride;
  uint32_t src_vecs;  // vectors of `src` that exist (inline)
  uint32_t rank;
  uint32_t gin;
  uint32_t rows;
};

struct PushArgs {
  const bf16_t* src;
  PushWorkSpace<kW> ws;
  uint32_t rank;
  uint32_t gin;
  uint32_t chunk;  // vectors per rank
  uint32_t src_vecs;
  uint32_t delay_ns;
};

struct CopyArgs {
  const bf16_t* src;
  Gather g;
  uint32_t rank;
  uint32_t chunk;
};

SGL_DEVICE void delay(uint32_t ns) {
  if (ns == 0) return;
  uint64_t t0, t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  do {
    __nanosleep(256);
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  } while (t - t0 < ns);
}

SGL_DEVICE void load_or_zero(Vec& v, const bf16_t* src, uint32_t i, uint32_t limit) {
  if (i < limit) {
    v.load(src, i);
  } else {
    Marker::fill_pos_zero(v.data());
  }
}

SGL_DEVICE void push_one(void* slot, uint32_t vid, Vec v) {
  Marker::encode_payload(v.data());
  ptx::st_relaxed_16B(v, slot, vid);
}

// Rank-ordered FP32 sum of the group's partials, rounded once to BF16; restores the markers.
template <uint32_t gin>
SGL_DEVICE Vec reduce_group(const Params& p, uint32_t phase, uint32_t vid) {
  const uint32_t rank = p.rank;
  const uint32_t base = rank & ~(gin - 1);
  uint8_t* round = p.ws.workspaces[rank] + phase;
  const auto slot = [&](uint32_t i) { return round + (base + i) * p.ws.slot_bytes; };
  Vec v[gin];
  bool pending;
  do {
    pending = false;
#pragma unroll
    for (uint32_t i = 0; i < gin; ++i)
      ptx::ld_relaxed_16B(v[i], slot(i), vid);
#pragma unroll
    for (uint32_t i = 0; i < gin; ++i)
      pending |= Marker::poll_payload(v[i].data());
  } while (pending);
  Vec out, zero;
  Marker::fill_pos_zero(zero.data());
#pragma unroll
  for (uint32_t j = 0; j < kVecPairs<bf16_t>; ++j) {
    auto acc = cast<fp32x2_t>(v[0][j]);
#pragma unroll
    for (uint32_t i = 1; i < gin; ++i) {
      acc.x = math::fma_f32_bf16(v[i][j].x, bf16_t{1.0f}, acc.x);
      acc.y = math::fma_f32_bf16(v[i][j].y, bf16_t{1.0f}, acc.y);
    }
    out[j] = cast<packed_t<bf16_t>>(acc);
  }
#pragma unroll
  for (uint32_t i = 0; i < gin; ++i)
    ptx::st_global_16B(zero, slot(i), vid);
  return out;
}

SGL_DEVICE void gather_store(const Gather& g, uint32_t rank, int64_t vid, const Vec& v) {
  if (g.group == kW) {
    ptx::st_multimem_16B(v, g.mc, vid);
  } else {
    const uint32_t base = rank & ~(g.group - 1);
#pragma unroll
    for (uint32_t i = 0; i < kW; ++i) {
      if ((i & ~(g.group - 1)) == base) ptx::st_relaxed_16B(v, g.peers[i], vid);
    }
  }
}

// Cross-rank barrier over all ranks, whatever the group, so alternating buffers stay safe across group sizes.
SGL_DEVICE void group_barrier(const Gather& g, uint32_t rank) {
  McBarrier{g.sem_local, g.sem_mc, kW, g.sem_idx}.arrive_rel_acq();
}

// Exit barrier of a grid of `n` CTAs: the last arriver meets the peers. The grid's completion then orders every
// later reader after the peers' stores.
SGL_DEVICE void exit_barrier(const Gather& g, uint32_t rank, uint32_t n) {
  __syncthreads();
  __shared__ uint32_t last;
  if (threadIdx.x == 0) {
    __threadfence_system();
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;" : "=r"(old) : "l"(g.arrive), "r"(n - 1) : "memory");
    last = old == n - 1;
  }
  __syncthreads();
  if (last) group_barrier(g, rank);
}

template <uint32_t kC, uint32_t kSrc, bool kMoe>
__global__ __cluster_dims__(1, kC, 1) __launch_bounds__(kRowVecs / kC) void boundary(const __grid_constant__ Params p) {
  constexpr uint32_t kThreads = kRowVecs / kC;
  __shared__ ClusterRowSum<kC, kThreads / 32, kMoe ? 3 : 2> smem;
  smem.init();
  const uint32_t row = blockIdx.x;
  const uint32_t col = blockIdx.y * kThreads + threadIdx.x;
  const uint32_t vid = row * kRowVecs + col;
  const uint32_t chunk = p.rows * kRowVecs;

  ergo::BlendInputs in;
  ergo::F8 sw;
  const auto load_static = [&] {
    in.branch_norm_weight.load(p.b.branch_norm_weight, col);
    in.branch_coefficient.load(p.b.branch_coefficient, col);
    in.residual_coefficient.load(p.b.residual_coefficient, col);
    in.next_norm_weight.load(p.b.next_norm_weight, col);
    if constexpr (kMoe) sw.load(p.b.shared_norm_weight, col);
  };
  if (p.g.flags & kPreload) load_static();

  PDLWaitPrimary<true>();
  const auto epoch = PushEpoch<kW>{p.ws};

  if constexpr (kSrc == kInline) {
    const uint32_t base = p.rank & ~(p.gin - 1);
    const uint32_t me = p.rank - base;
    const auto* src = assume_global(p.src);
    const uint32_t mine = epoch.slot_offset(p.rank);
    Vec v[kW];
#pragma unroll
    for (uint32_t i = 0; i < kW; ++i) {
      if (i < p.gin) load_or_zero(v[i], src, ((me + 1 + i) & (p.gin - 1)) * chunk + vid, p.src_vecs);
    }
#pragma unroll
    for (uint32_t i = 0; i < kW; ++i) {
      if (i < p.gin) {
        const uint32_t d = base + ((me + 1 + i) & (p.gin - 1));
        uint8_t* dst = nullptr;
#pragma unroll
        for (uint32_t k = 0; k < kW; ++k)
          dst = k == d ? p.ws.workspaces[k] : dst;
        push_one(dst + mine, vid, v[i]);
      }
    }
  }
  if (!(p.g.flags & kLateTrigger)) PDLTriggerSecondary<true>();

  in.residual.load(p.b.residual, vid);
  if (!(p.g.flags & kPreload)) load_static();
  Vec routed;
  if constexpr (kMoe) routed.load(assume_global(p.routed), vid);

  Vec x;
  if constexpr (kSrc == kLocal || kSrc == kPre) {
    x.load(assume_global(p.src), vid);
  } else {
    const uint32_t phase = epoch.slot_offset();
    if (p.gin == 8)
      x = reduce_group<8>(p, phase, vid);
    else if (p.gin == 4)
      x = reduce_group<4>(p, phase, vid);
    else
      x = reduce_group<2>(p, phase, vid);
  }
  smem.wait_peers();

  auto branch = ergo::F8::from_bf16(x);
  constexpr uint32_t k0 = (kMoe && kSrc != kPre) ? 1 : 0;
  if constexpr (kMoe && kSrc == kPre) {
    // `src` is the shared row already reduced and normalized by `prenorm`.
    const auto rt = ergo::F8::from_bf16(routed);
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i)
      branch.v[i] = float(bf16_t(__fadd_rn(rt.v[i], branch.v[i])));
  } else if constexpr (kMoe) {
    const float ssum = smem.sum(branch.square_sum(), 0);
    const float rms = ergo::sqrt_approx(__fadd_rn(ergo::div_full(ssum, float(kH)), p.b.eps));
    const auto rt = ergo::F8::from_bf16(routed);
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
      const float s = float(bf16_t(__fmul_rn(ergo::div_full(branch.v[i], rms), sw.v[i])));
      branch.v[i] = float(bf16_t(__fadd_rn(rt.v[i], s)));
    }
  }
  const float r = ergo::rms_factor<kH>(smem.sum(branch.square_sum(), k0), p.b.eps);
  const auto residual = ergo::blend(branch, r, in);
  residual.store(p.b.residual_out, vid);
  if (p.aux_mc != nullptr) {
    ptx::st_multimem_16B(residual.to_bf16(), p.aux_mc, int64_t(p.rank * p.rows + row) * p.aux_stride + col);
  }
  const float r2 = ergo::rms_factor<kH>(smem.sum(residual.square_sum(), k0 + 1), p.b.eps);
  const Vec out = ergo::next_norm(residual, r2, in.next_norm_weight);

  if (p.g.group > 1) gather_store(p.g, p.rank, int64_t(p.rank & (p.g.group - 1)) * chunk + vid, out);
  if (p.b.next_input != nullptr) out.store(p.b.next_input, vid);
  if (p.g.flags & kLateTrigger) PDLTriggerSecondary<true>();

  if constexpr (kSrc == kInline || kSrc == kPushed) {
    __syncthreads();
    epoch.commit(blockIdx.x * kC + blockIdx.y, gridDim.x * kC);
  }
  if (p.g.group > 1 && p.g.barrier) exit_barrier(p.g, p.rank, gridDim.x * kC);
}

// Producer half: sends each group member its chunk. Polls nothing, commits nothing.
template <uint32_t kThreads>
__global__ __launch_bounds__(kThreads) void send_chunks(const __grid_constant__ PushArgs p) {
  const auto epoch = PushEpoch<kW>{p.ws};
  delay(p.delay_ns);
  const uint32_t base = p.rank & ~(p.gin - 1);
  const uint32_t me = p.rank - base;
  const uint32_t warps = gridDim.x * (kThreads / 32);
  const uint32_t w = blockIdx.x + gridDim.x * (threadIdx.x / 32);
  const uint32_t lane = threadIdx.x % 32;
  const uint32_t j = (me + 1 + w % p.gin) & (p.gin - 1);
  const uint32_t gw = warps / p.gin + (w % p.gin < warps % p.gin ? 1 : 0);
  const uint32_t stride = gw * 32;
  const auto* src = assume_global(p.src);
  const uint32_t first = j * p.chunk;
  void* dst = epoch.slot_ptr(base + j, p.rank);
  constexpr uint32_t kU = 4;
  uint32_t i = (w / p.gin) * 32 + lane;
  for (; i + (kU - 1) * stride < p.chunk; i += kU * stride) {
    Vec v[kU];
#pragma unroll
    for (uint32_t u = 0; u < kU; ++u)
      load_or_zero(v[u], src, first + i + u * stride, p.src_vecs);
#pragma unroll
    for (uint32_t u = 0; u < kU; ++u)
      push_one(dst, i + u * stride, v[u]);
  }
  for (; i < p.chunk; i += stride) {
    Vec v;
    load_or_zero(v, src, first + i, p.src_vecs);
    push_one(dst, i, v);
  }
}

struct PreArgs {
  const bf16_t* src;  // [gin * R, H]
  const float* sw;
  bf16_t* out;  // [R, H]
  PushWorkSpace<kW> ws;
  uint32_t rank, rows, src_vecs;
  float eps;
};

// Side-stream first half of the MoE boundary: push the partials to their owners, then reduce this rank's rows and
// apply the shared expert's RMS norm. A narrow persistent grid; every CTA pushes before it waits.
template <uint32_t gin>
__global__ __launch_bounds__(1024) void prenorm(const __grid_constant__ PreArgs p) {
  __shared__ float part[32];
  const uint32_t chunk = p.rows * kRowVecs;
  const uint32_t base = p.rank & ~(gin - 1);
  const uint32_t me = p.rank - base;
  const auto* src = assume_global(p.src);
  const auto epoch = PushEpoch<kW>{p.ws};
  const uint32_t mine = epoch.slot_offset(p.rank);
  for (uint32_t k = 1; k < gin; ++k) {
    const uint32_t j = (me + k) & (gin - 1);
    uint8_t* dst = p.ws.workspaces[base + j] + mine;
    for (uint32_t i = blockIdx.x * 1024 + threadIdx.x; i < chunk; i += gridDim.x * 1024) {
      Vec v;
      load_or_zero(v, src, j * chunk + i, p.src_vecs);
      push_one(dst, i, v);
    }
  }
  uint8_t* round = p.ws.workspaces[p.rank] + epoch.slot_offset();
  ergo::F8 sw;
  sw.load(p.sw, threadIdx.x);
  Vec zero;
  Marker::fill_pos_zero(zero.data());
  for (uint32_t row = blockIdx.x; row < p.rows; row += gridDim.x) {
    const uint32_t vid = row * kRowVecs + threadIdx.x;
    Vec x;
    Vec self;
    load_or_zero(self, src, me * chunk + vid, p.src_vecs);
    if constexpr (gin == 1) {
      x = self;
    } else {
      Marker::encode_payload(self.data());
      Vec v[gin];
      bool pending;
      do {
        pending = false;
#pragma unroll
        for (uint32_t i = 0; i < gin; ++i) {
          if (i == me)
            v[i] = self;
          else
            ptx::ld_relaxed_16B(v[i], round + (base + i) * p.ws.slot_bytes, vid);
        }
#pragma unroll
        for (uint32_t i = 0; i < gin; ++i)
          pending |= Marker::poll_payload(v[i].data());
      } while (pending);
#pragma unroll
      for (uint32_t j = 0; j < kVecPairs<bf16_t>; ++j) {
        auto acc = cast<fp32x2_t>(v[0][j]);
#pragma unroll
        for (uint32_t i = 1; i < gin; ++i) {
          acc.x = math::fma_f32_bf16(v[i][j].x, bf16_t{1.0f}, acc.x);
          acc.y = math::fma_f32_bf16(v[i][j].y, bf16_t{1.0f}, acc.y);
        }
        x[j] = cast<packed_t<bf16_t>>(acc);
      }
#pragma unroll
      for (uint32_t i = 0; i < gin; ++i)
        if (i != me) ptx::st_global_16B(zero, round + (base + i) * p.ws.slot_bytes, vid);
    }
    auto f = ergo::F8::from_bf16(x);
    float s = warp::reduce_sum(f.square_sum());
    __syncthreads();
    if (threadIdx.x % 32 == 0) part[threadIdx.x / 32] = s;
    __syncthreads();
    s = warp::reduce_sum(part[threadIdx.x % 32]);
    const float rms = ergo::sqrt_approx(__fadd_rn(ergo::div_full(s, float(kH)), p.eps));
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i)
      f.v[i] = __fmul_rn(ergo::div_full(f.v[i], rms), sw.v[i]);
    f.to_bf16().store(p.out, vid);
  }
  if constexpr (gin > 1) {
    __syncthreads();
    epoch.commit();
  }
}

// relu2 on a narrow grid, the arithmetic of act_kernel.
__global__ __launch_bounds__(512) void relu2_narrow(const bf16_t* in, bf16_t* out, uint32_t n) {
  PDLWaitPrimary<true>();
  for (uint32_t i = blockIdx.x * 512 + threadIdx.x; i < n; i += gridDim.x * 512) {
    Vec v;
    v.load(assume_global(in), i);
#pragma unroll
    for (uint32_t j = 0; j < kVecPairs<bf16_t>; ++j) {
      auto f = cast<fp32x2_t>(v[j]);
      f.x = activation::relu2<false>(f.x);
      f.y = activation::relu2<false>(f.y);
      v[j] = cast<packed_t<bf16_t>>(f);
    }
    v.store(out, i);
  }
  PDLTriggerSecondary<true>();
}

// Plain gather of `chunk` vectors per rank; per-CTA barriers (entry and exit).
__global__ __launch_bounds__(512) void gather_copy(const __grid_constant__ CopyArgs p) {
  const McBarrier bar{p.g.sem_local, p.g.sem_mc, kW, p.g.sem_idx + blockIdx.x};
  PDLWaitPrimary<true>();
  bar.arrive_rel_acq();
  __syncthreads();
  const int64_t off = int64_t(p.rank & (p.g.group - 1)) * p.chunk;
  for (uint32_t i = blockIdx.x * 512 + threadIdx.x; i < p.chunk; i += gridDim.x * 512) {
    Vec v;
    v.load(assume_global(p.src), i);
    gather_store(p.g, p.rank, off + i, v);
  }
  PDLTriggerSecondary<true>();
  __syncthreads();
  bar.arrive_rel_acq();
}

__global__ void fence_only(const __grid_constant__ CopyArgs p) {
  PDLWaitPrimary<true>();
  PDLTriggerSecondary<true>();
  group_barrier(p.g, p.rank);
}

}  // namespace sglang::device::distributed::push::ergo_sp

namespace sglang::host::distributed::push {

namespace sp_detail {
using namespace sglang::device::distributed::push::ergo_sp;

inline void check_group(int64_t g) {
  CHECK_HOST(g == 1 || g == 2 || g == 4 || g == 8) << "bad group " << g;
}

inline PushWorkSpace<kW> workspace(const PushPlaneObj& plane, int64_t rows) {
  CHECK_HOST(rows > 0 && plane.world_size == kW);
  return plane.get_workspace<kW>(rows * kH * 2);
}

inline Gather gather(
    CommunicatorRef comm,
    TensorView arrive,
    int64_t group,
    int64_t offset,
    int64_t bytes,
    int64_t sem_idx,
    int64_t nsem,
    bool barrier) {
  check_group(group);
  Gather g{};
  g.group = group;
  if (group == 1) return g;
  const auto& pull = comm.get()->get_pull_obj();
  CHECK_HOST(pull.mc_workspace != nullptr && pull.mc_semaphore != nullptr);
  CHECK_HOST(sem_idx >= 0 && sem_idx + nsem <= pull.capacity);
  CHECK_HOST(offset % 16 == 0);
  const auto ws = pull.get_workspace<kW>(bytes, offset);
  g.peers = ws.workspaces;
  g.mc = ws.mc_workspace;
  g.sem_local = ws.semaphores[pull.rank];
  g.sem_mc = ws.mc_semaphore;
  g.arrive = static_cast<uint32_t*>(arrive.data_ptr());
  g.sem_idx = sem_idx;
  g.barrier = barrier;
  return g;
}

template <uint32_t kC, bool kMoe>
void launch(const Params& p, int64_t source, DLDevice dev) {
  const dim3 grid(p.rows, kC);
  auto l = LaunchKernel(grid, kRowVecs / kC, dev);
  l.enable_pdl(true);
  if (source == kInline)
    l(boundary<kC, kInline, kMoe>, p);
  else if (source == kPushed)
    l(boundary<kC, kPushed, kMoe>, p);
  else if (source == kLocal)
    l(boundary<kC, kLocal, kMoe>, p);
  else if constexpr (kMoe)
    l(boundary<kC, kPre, true>, p);
}
}  // namespace sp_detail

// `rows`: R, the rows of one rank. `partial` holds at most gin * R rows.
inline void
ergo_sp_push(CommunicatorRef comm, TensorView partial, int64_t gin, int64_t rows, int64_t ctas, int64_t delay_ns) {
  using namespace sp_detail;
  check_group(gin);
  CallShape shape;
  shape.verify_tensor(partial, kH);
  const int64_t n = shape.get_num_tokens();
  CHECK_HOST(gin > 1 && rows > 0 && n <= gin * rows && ctas >= 1);
  const auto& plane = comm.get()->get_push_obj();
  PushArgs a{
      get_pointer<const bf16_t>(partial),
      workspace(plane, rows),
      plane.rank,
      uint32_t(gin),
      uint32_t(rows * kRowVecs),
      uint32_t(n * kRowVecs),
      uint32_t(delay_ns)};
  auto l = LaunchKernel(dim3(ctas), 1024, shape.get_device());
  if (ctas == 2) l.enable_cluster(dim3(2, 1, 1));
  l(send_chunks<1024>, a);
}

// barrier: 0 none, 1 inside the kernel, 2 in a trailing one-CTA kernel.
// aux_stride > 0 also stores bf16(residual_out) into column `aux_idx` of the packed [8 * R, aux_stride * H] output at
// `aux_offset`. The caller closes that with a later barrier.
inline void ergo_sp_boundary(
    CommunicatorRef comm,
    int64_t source,
    int64_t gin,
    int64_t cluster,
    Optional<TensorView> src,
    Optional<TensorView> routed,
    Optional<TensorView> sw,
    TensorView residual,
    TensorView bw,
    TensorView bc,
    TensorView rc,
    TensorView nw,
    TensorView residual_out,
    Optional<TensorView> next_input,
    float eps,
    TensorView arrive,
    int64_t gout,
    int64_t offset,
    int64_t barrier,
    int64_t flags,
    int64_t aux_offset,
    int64_t aux_idx,
    int64_t aux_stride) {
  using namespace sp_detail;
  check_group(gin);
  CallShape shape;
  ergo_detail::verify_f32_rows(shape, residual, kH);
  ergo_detail::verify_f32_rows(shape, residual_out, kH);
  for (auto w : {bw, bc, rc, nw})
    ergo_detail::verify_f32_weight(shape, w, kH);
  if (next_input.has_value()) shape.verify_tensor(next_input.value(), kH);
  const int64_t rows = shape.get_num_tokens();
  const auto& plane = comm.get()->get_push_obj();
  Params p{};
  p.b = ErgoBoundaryParams{
      .residual_out = get_pointer<float>(residual_out),
      .next_input = get_pointer<bf16_t>(next_input),
      .residual = get_pointer<const float>(residual),
      .shared_norm_weight = get_pointer<const float>(sw),
      .branch_norm_weight = get_pointer<const float>(bw),
      .branch_coefficient = get_pointer<const float>(bc),
      .residual_coefficient = get_pointer<const float>(rc),
      .next_norm_weight = get_pointer<const float>(nw),
      .eps = eps,
  };
  CHECK_HOST(source >= 0 && source <= 3);
  CHECK_HOST(source != kPre || routed.has_value());
  CHECK_HOST(next_input.has_value() || gout > 1);
  if (source == kInline) {
    CHECK_HOST(src.has_value() && gin > 1);
    CallShape part;
    part.verify_tensor(src.value(), kH);
    CHECK_HOST(part.get_num_tokens() <= rows * gin);
    p.src_vecs = uint32_t(part.get_num_tokens() * kRowVecs);
  } else if (source == kLocal || source == kPre) {
    CHECK_HOST(src.has_value());
    shape.verify_tensor(src.value(), kH);
  } else {
    CHECK_HOST(gin > 1);
  }
  p.src = get_pointer<const bf16_t>(src);
  const bool moe = routed.has_value();
  if (moe) {
    shape.verify_tensor(routed.value(), kH);
    CHECK_HOST(sw.has_value());
    ergo_detail::verify_f32_weight(shape, sw.value(), kH);
    p.routed = get_pointer<const bf16_t>(routed.value());
  }
  p.ws = workspace(plane, rows);
  if ((flags & kMulticastSub) && gout > 1) gout = kW;
  p.g = gather(comm, arrive, gout, offset, gout * rows * kH * 2, 0, 1, barrier == 1);
  p.g.flags = uint32_t(flags);
  if (aux_stride > 0) {
    CHECK_HOST(aux_idx >= 0 && aux_idx < aux_stride && aux_offset % 16 == 0);
    const auto& pull = comm.get()->get_pull_obj();
    CHECK_HOST(pull.mc_workspace != nullptr);
    p.aux_mc = pull.get_workspace<kW>(kW * rows * aux_stride * kH * 2, aux_offset).mc_workspace + aux_idx * kH * 2;
    p.aux_stride = uint32_t(aux_stride * kRowVecs);
  }
  p.rank = plane.rank;
  p.gin = gin;
  p.rows = rows;
  const auto dev = shape.get_device();
  switch (cluster * 2 + (moe ? 1 : 0)) {
    case 4:
      launch<2, false>(p, source, dev);
      break;
    case 5:
      launch<2, true>(p, source, dev);
      break;
    case 8:
      launch<4, false>(p, source, dev);
      break;
    case 9:
      launch<4, true>(p, source, dev);
      break;
    case 16:
      launch<8, false>(p, source, dev);
      break;
    case 17:
      launch<8, true>(p, source, dev);
      break;
    default:
      CHECK_HOST(false) << "bad cluster " << cluster;
  }
  if (gout > 1 && barrier == 2) {
    CopyArgs a{nullptr, p.g, p.rank, 0};
    LaunchKernel(dim3(1), 32, dev).enable_pdl(true)(fence_only, a);
  }
}

inline void
ergo_sp_gather(CommunicatorRef comm, TensorView src, TensorView arrive, int64_t group, int64_t offset, int64_t ctas) {
  using namespace sp_detail;
  check_group(group);
  CHECK_HOST(group > 1 && src.IsContiguous() && src.numel() % 8 == 0 && src.dtype().bits == 16);
  const int64_t bytes = src.numel() * 2;
  CopyArgs a{
      get_pointer<const bf16_t>(src),
      gather(comm, arrive, group, offset, bytes * group, 8, ctas, true),
      comm.get()->get_rank(),
      uint32_t(bytes / 16)};
  LaunchKernel(dim3(ctas), 512, src.device()).enable_pdl(true)(gather_copy, a);
}

inline void ergo_sp_fence(CommunicatorRef comm, TensorView arrive, int64_t group) {
  using namespace sp_detail;
  CopyArgs a{nullptr, gather(comm, arrive, group, 0, 0, 0, 1, true), comm.get()->get_rank(), 0};
  LaunchKernel(dim3(1), 32, arrive.device()).enable_pdl(true)(fence_only, a);
}

inline void ergo_sp_prenorm(
    CommunicatorRef comm, TensorView src, int64_t gin, TensorView sw, TensorView out, float eps, int64_t ctas) {
  using namespace sp_detail;
  check_group(gin);
  CallShape shape, part;
  shape.verify_tensor(out, kH);
  part.verify_tensor(src, kH);
  ergo_detail::verify_f32_weight(shape, sw, kH);
  const int64_t rows = shape.get_num_tokens();
  CHECK_HOST(part.get_num_tokens() <= gin * rows && ctas >= 1);
  const auto& plane = comm.get()->get_push_obj();
  PreArgs a{
      get_pointer<const bf16_t>(src),
      get_pointer<const float>(sw),
      get_pointer<bf16_t>(out),
      workspace(plane, rows),
      plane.rank,
      uint32_t(rows),
      uint32_t(part.get_num_tokens() * kRowVecs),
      eps};
  auto l = LaunchKernel(dim3(ctas < rows ? ctas : rows), 1024, shape.get_device());
  switch (gin) {
    case 8:
      l(prenorm<8>, a);
      break;
    case 4:
      l(prenorm<4>, a);
      break;
    case 2:
      l(prenorm<2>, a);
      break;
    default:
      l(prenorm<1>, a);
  }
}

inline void ergo_sp_relu2(TensorView in, TensorView out, int64_t ctas) {
  using namespace sp_detail;
  CHECK_HOST(
      in.IsContiguous() && out.IsContiguous() && in.numel() == out.numel() && in.numel() % 8 == 0 &&
      in.dtype().bits == 16 && ctas >= 1);
  LaunchKernel(dim3(ctas), 512, in.device())
      .enable_pdl(true)(
          relu2_narrow, get_pointer<const bf16_t>(in), get_pointer<bf16_t>(out), uint32_t(in.numel() / 8));
}

}  // namespace sglang::host::distributed::push
