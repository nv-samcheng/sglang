// SPDX-License-Identifier: Apache-2.0
// Bit-exact row-sharded boundaries for Ergo target verify, TP8, hidden 8192.
//
// Rank r owns rows [r * R, (r + 1) * R) of a pass of T = 8 * R rows. One cluster per owned row forms the
// all-reduced branch row, runs the boundary arithmetic and stores the next input into every rank's gather buffer.
// The transport follows g14's ergo_sp.cuh. The arithmetic reproduces, bit for bit, the stock path of the same T:
//
//   kFused   the fused push kernels (fused_all_reduce_2shot for attention, fused_all_reduce_1shot_consume for MoE)
//            with ClusterRowSum<8, 4>: every partial carries the +0 -> -0 remap, the attention sum carries it too.
//   kTriton  all_reduce_2shot_push_kernel (own partial unremapped, sum remapped) followed by the 32-warp Triton
//            kernels of ergo_norm_residual.py, with their per-thread tree, butterflies and contractions.
//
// The number of CTAs per row (kC) changes only the schedule: the 32 warp sums are combined in the stock order.
#pragma once
#include <sgl_kernel/distributed/push/split.cuh>

#include "ergo_norm.cuh"
#include "launch.cuh"
#include <cstdint>

namespace sglang::device::distributed::push::ergo_xsp {

using Vec = VecStorage<bf16_t>;
using Marker = VecLamport<bf16_t>;
using ergo::F8;
constexpr uint32_t kW = 8;
constexpr uint32_t kH = 8192;
constexpr uint32_t kRowVecs = kH / 8;

enum Source : uint32_t { kInline = 0, kPushed = 1, kPre = 2 };
enum Arith : uint32_t { kFused = 0, kTriton = 1 };
enum Flags : uint32_t {
  kPreload = 2,      // load the static weights before the PDL wait
  kLateTrigger = 4,  // release the dependent grid after the epilogue
  kNegOrder = 8,     // negative control: combine the warp sums in another order
  kNegZero = 16,     // negative control: drop the +0 -> -0 remap of the reduced sum
  kNegSelf = 32,     // negative control: flip whether the own partial is remapped
  kDumpR2 = 64,      // tests: `raw` receives the second norm factor of each row
};

struct Params {
  ErgoBoundaryParams b;
  const bf16_t* src;     // [T, H] partials (inline, pushed) or [R, H] normalized shared rows (pre)
  const bf16_t* routed;  // [R, H]
  bf16_t* raw;           // optional [R, H] copy of the reduced row (tests)
  PushWorkSpace<kW> ws;
  uint8_t* mc;      // multicast VA of the [T, H] gather buffer
  uint8_t* aux_mc;  // multicast VA of this capture's column in the packed [T, K * H] aux output, or null
  Semaphore* sem_local;
  Semaphore* sem_mc;
  uint32_t* arrive;
  uint32_t aux_stride;
  uint32_t rank;
  uint32_t rows;
  uint32_t barrier;
  uint32_t flags;
};

struct PushArgs {
  const bf16_t* src;
  PushWorkSpace<kW> ws;
  uint32_t rank;
  uint32_t chunk;
  uint32_t delay_ns;
};

struct FenceArgs {
  Semaphore* sem_local;
  Semaphore* sem_mc;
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

SGL_DEVICE void push_one(void* slot, uint32_t vid, Vec v) {
  Marker::clear_pos_zero(v.data());
  ptx::st_relaxed_16B(v, slot, vid);
}

// ---------------------------------------------------------------- cross-rank sum

// `self`: this rank's own partial, never pushed. `remap_out`: the 2-shot kernels remap the sum.
template <uint32_t kA>
SGL_DEVICE Vec reduce_row(uint8_t* round, uint32_t slot_bytes, uint32_t rank, uint32_t vid, Vec self,
                          bool remap_out, uint32_t flags) {
  if ((kA == kFused) != ((flags & kNegSelf) != 0)) Marker::clear_pos_zero(self.data());
  Vec v[kW];
  bool pending;
  do {
    pending = false;
#pragma unroll
    for (uint32_t i = 0; i < kW; ++i) ptx::ld_relaxed_16B(v[i], round + i * slot_bytes, vid);
#pragma unroll
    for (uint32_t i = 0; i < kW; ++i) {
      if (i == rank) v[i] = self;
      else pending |= Marker::has_pos_zero(v[i].data());
    }
  } while (pending);
  Vec out;
  if constexpr (kA == kFused) {
#pragma unroll
    for (uint32_t j = 0; j < kVecPairs<bf16_t>; ++j) {
      auto acc = cast<fp32x2_t>(v[0][j]);
#pragma unroll
      for (uint32_t i = 1; i < kW; ++i) {
        acc.x = math::fma_f32_bf16(v[i][j].x, bf16_t{1.0f}, acc.x);
        acc.y = math::fma_f32_bf16(v[i][j].y, bf16_t{1.0f}, acc.y);
      }
      out[j] = cast<packed_t<bf16_t>>(acc);
    }
  } else {
    out = reduce_vec(v);
  }
  if (remap_out && !(flags & kNegZero)) Marker::clear_pos_zero(out.data());
  Vec zero;
  Marker::fill_pos_zero(zero.data());
#pragma unroll
  for (uint32_t i = 0; i < kW; ++i) ptx::st_global_16B(zero, round + i * slot_bytes, vid);
  return out;
}

// ---------------------------------------------------------------- arithmetic

SGL_DEVICE float rsqrt_ftz(float x) {
  float y;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

SGL_DEVICE float sqrt_ftz(float x) {
  float y;
  asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

SGL_DEVICE uint32_t add_bf16x2(uint32_t a, uint32_t b) {
  uint32_t y;
  asm("add.bf16x2 %0, %1, %2;" : "=r"(y) : "r"(a), "r"(b));
  return y;
}

SGL_DEVICE uint32_t bits(bf16x2_t v) { return *reinterpret_cast<uint32_t*>(&v); }
SGL_DEVICE bf16x2_t unbits(uint32_t v) { return *reinterpret_cast<bf16x2_t*>(&v); }

template <uint32_t kA>
SGL_DEVICE float thread_sq(const F8& x) {
  if constexpr (kA == kFused) {
    return x.square_sum();
  } else {
    const float a0 = __fmaf_rn(x.v[0], x.v[0], __fmul_rn(x.v[2], x.v[2]));
    const float a1 = __fmaf_rn(x.v[1], x.v[1], __fmul_rn(x.v[3], x.v[3]));
    const float b0 = __fmaf_rn(x.v[4], x.v[4], __fmul_rn(x.v[6], x.v[6]));
    const float b1 = __fmaf_rn(x.v[5], x.v[5], __fmul_rn(x.v[7], x.v[7]));
    return __fadd_rn(__fadd_rn(a0, b0), __fadd_rn(a1, b1));
  }
}

// The first sum of the Triton MoE kernel multiplies and adds separately.
template <uint32_t kA>
SGL_DEVICE float shared_sq(const F8& x) {
  if constexpr (kA == kFused) {
    return x.square_sum();
  } else {
    float q[8];
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) q[i] = __fmul_rn(x.v[i], x.v[i]);
    return __fadd_rn(__fadd_rn(__fadd_rn(q[0], q[2]), __fadd_rn(q[4], q[6])),
                     __fadd_rn(__fadd_rn(q[1], q[3]), __fadd_rn(q[5], q[7])));
  }
}

constexpr float kInvH = 1.0f / 8192.0f;

template <uint32_t kA>
SGL_DEVICE float rstd(float s, float eps) {
  if constexpr (kA == kFused) return ergo::rms_factor<kH>(s, eps);
  else return rsqrt_ftz(__fmaf_rn(kInvH, s, eps));
}

template <uint32_t kA>
SGL_DEVICE float rms(float s, float eps) {
  if constexpr (kA == kFused) return ergo::sqrt_approx(__fadd_rn(ergo::div_full(s, float(kH)), eps));
  else return sqrt_ftz(__fmaf_rn(kInvH, s, eps));
}

// bf16(shared / rms * sw)
SGL_DEVICE Vec shared_norm(const F8& sh, float r, const F8& sw) {
  Vec out;
#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) {
    const float a = __fmul_rn(ergo::div_full(sh.v[2 * j], r), sw.v[2 * j]);
    const float b = __fmul_rn(ergo::div_full(sh.v[2 * j + 1], r), sw.v[2 * j + 1]);
    out[j] = cast<bf16x2_t>(fp32x2_t{a, b});
  }
  return out;
}

// bf16(routed + shared)
template <uint32_t kA>
SGL_DEVICE F8 moe_sum(const Vec& routed, const Vec& sh) {
  F8 out;
#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) {
    fp32x2_t f;
    if constexpr (kA == kFused) {
      const auto a = cast<fp32x2_t>(routed[j]);
      const auto b = cast<fp32x2_t>(sh[j]);
      f.x = float(bf16_t(__fadd_rn(a.x, b.x)));
      f.y = float(bf16_t(__fadd_rn(a.y, b.y)));
    } else {
      f = cast<fp32x2_t>(unbits(add_bf16x2(bits(routed[j]), bits(sh[j]))));
    }
    out.v[2 * j] = f.x;
    out.v[2 * j + 1] = f.y;
  }
  return out;
}

// ClusterRowSum<8, 4>: four warps in order from +0, then the eight groups in order from +0.
SGL_DEVICE float group4(const float* w) {
  float s = 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < 4; ++i) s = __fadd_rn(s, w[i]);
  return s;
}

SGL_DEVICE float groups8(const float* g, bool neg) {
  float s = 0.0f;
  if (neg) {
    for (int i = 7; i >= 0; --i) s = __fadd_rn(s, g[i]);
    return s;
  }
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) s = __fadd_rn(s, g[i]);
  return s;
}

SGL_DEVICE float warp_sum(float v, bool neg) {
  if (neg) {
    for (uint32_t m = 1; m < 32; m <<= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, m));
    return v;
  }
  return warp::reduce_sum(v);
}

// Row sums over a cluster of kC CTAs. Every CTA receives all partials of the row (8 group sums or 32 warp sums).
template <uint32_t kA, uint32_t kC, uint32_t kN>
struct RowSum {
  static constexpr uint32_t kWarps = 32 / kC;
  static constexpr uint32_t kMine = kA == kFused ? kWarps / 4 : kWarps;  // partials this CTA publishes
  static constexpr uint32_t kAll = kMine * kC;
  static_assert(kWarps % 4 == 0);

  alignas(16) float w[kN][kWarps];
  alignas(16) float all[kN][kAll];
  uint64_t full[kN];

  SGL_DEVICE void init() {
    if constexpr (kC > 1) {
      if (threadIdx.x == 0) {
#pragma unroll
        for (uint32_t i = 0; i < kN; ++i) {
          ptx::mbar_init(&full[i], 1);
          ptx::mbar_arrive_expect_tx(&full[i], kMine * (kC - 1) * sizeof(float));
        }
        ptx::fence_barrier_init();
      }
      ptx::bar_cluster_arrive_relaxed();
    }
  }

  SGL_DEVICE void wait_peers() const {
    if constexpr (kC > 1) ptx::bar_cluster_wait_acquire();
  }

  SGL_DEVICE float sum(float v, uint32_t idx, bool neg) {
    const uint32_t me = blockIdx.y;
    v = warp::reduce_sum(v);
    if (threadIdx.x % 32 == 0) {
      if constexpr (kA == kFused) w[idx][threadIdx.x / 32] = v;
      else all[idx][me * kWarps + threadIdx.x / 32] = v;
    }
    __syncthreads();
    if constexpr (kA == kFused) {
      if (threadIdx.x < kMine) all[idx][me * kMine + threadIdx.x] = group4(&w[idx][threadIdx.x * 4]);
      __syncthreads();
    }
    if constexpr (kC > 1) {
      for (uint32_t t = threadIdx.x; t < kMine * (kC - 1); t += kWarps * 32) {
        const uint32_t k = me * kMine + t % kMine;
        uint32_t peer = t / kMine;
        peer += peer >= me;
        ptx::st_async_4B(ptx::mapa_shared(&all[idx][k], peer), all[idx][k], ptx::mapa_shared(&full[idx], peer));
      }
      ptx::mbar_wait_parity(&full[idx], 0);
    }
    if constexpr (kA == kFused) return groups8(all[idx], neg);
    else return warp_sum(all[idx][threadIdx.x % 32], neg);
  }
};

// ---------------------------------------------------------------- boundary

SGL_DEVICE void exit_barrier(const Params& p, uint32_t n) {
  __syncthreads();
  __shared__ uint32_t last;
  if (threadIdx.x == 0) {
    __threadfence_system();
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;" : "=r"(old) : "l"(p.arrive), "r"(n - 1) : "memory");
    last = old == n - 1;
  }
  __syncthreads();
  if (last) McBarrier{p.sem_local, p.sem_mc, kW, 0}.arrive_rel_acq();
}

template <uint32_t kA, uint32_t kC, uint32_t kSrc, bool kMoe>
__global__ __cluster_dims__(1, kC, 1) __launch_bounds__(kRowVecs / kC) void boundary(
    const __grid_constant__ Params p) {
  constexpr uint32_t kThreads = kRowVecs / kC;
  constexpr uint32_t k0 = (kMoe && kSrc != kPre) ? 1 : 0;
  __shared__ RowSum<kA, kC, k0 + 2> smem;
  smem.init();
  const uint32_t row = blockIdx.x;
  const uint32_t col = blockIdx.y * kThreads + threadIdx.x;
  const uint32_t vid = row * kRowVecs + col;
  const uint32_t chunk = p.rows * kRowVecs;
  const bool neg = (p.flags & kNegOrder) != 0;

  ergo::BlendInputs in;
  F8 sw;
  const auto load_static = [&] {
    in.branch_norm_weight.load(p.b.branch_norm_weight, col);
    in.branch_coefficient.load(p.b.branch_coefficient, col);
    in.residual_coefficient.load(p.b.residual_coefficient, col);
    in.next_norm_weight.load(p.b.next_norm_weight, col);
    if constexpr (k0 == 1) sw.load(p.b.shared_norm_weight, col);
  };
  if (p.flags & kPreload) load_static();

  PDLWaitPrimary<true>();
  const auto epoch = PushEpoch<kW>{p.ws};
  const auto* src = assume_global(p.src);

  Vec self;
  if constexpr (kSrc == kPre) self.load(src, vid);
  else self.load(src, p.rank * chunk + vid);
  if constexpr (kSrc == kInline) {
    const uint32_t mine = epoch.slot_offset(p.rank);
    Vec v[kW - 1];
#pragma unroll
    for (uint32_t i = 0; i < kW - 1; ++i) v[i].load(src, ((p.rank + 1 + i) & 7) * chunk + vid);
#pragma unroll
    for (uint32_t i = 0; i < kW - 1; ++i) push_one(p.ws.workspaces[(p.rank + 1 + i) & 7] + mine, vid, v[i]);
  }
  if (!(p.flags & kLateTrigger)) PDLTriggerSecondary<true>();

  in.residual.load(p.b.residual, vid);
  if (!(p.flags & kPreload)) load_static();
  Vec routed;
  if constexpr (kMoe) routed.load(assume_global(p.routed), vid);

  Vec x = self;
  if constexpr (kSrc != kPre) {
    x = reduce_row<kA>(p.ws.workspaces[p.rank] + epoch.slot_offset(), p.ws.slot_bytes, p.rank, vid, self,
                       kA == kTriton || !kMoe, p.flags);
    if (p.raw != nullptr && !(p.flags & kDumpR2)) x.store(p.raw, vid);
  }
  smem.wait_peers();

  F8 branch;
  if constexpr (kMoe) {
    Vec s = x;
    if constexpr (kSrc != kPre) {
      const F8 f = F8::from_bf16(x);
      s = shared_norm(f, rms<kA>(smem.sum(shared_sq<kA>(f), 0, neg), p.b.eps), sw);
    }
    branch = moe_sum<kA>(routed, s);
  } else {
    branch = F8::from_bf16(x);
  }
  const float r = rstd<kA>(smem.sum(thread_sq<kA>(branch), k0, neg), p.b.eps);
  const F8 residual = ergo::blend(branch, r, in);
  residual.store(p.b.residual_out, vid);
  if (p.aux_mc != nullptr) {
    ptx::st_multimem_16B(residual.to_bf16(), p.aux_mc, int64_t(p.rank * p.rows + row) * p.aux_stride + col);
  }
  const float r2 = rstd<kA>(smem.sum(thread_sq<kA>(residual), k0 + 1, neg), p.b.eps);
  if ((p.flags & kDumpR2) && p.raw != nullptr && col == 0) reinterpret_cast<float*>(p.raw)[row * (kH / 2)] = r2;
  const Vec out = ergo::next_norm(residual, r2, in.next_norm_weight);
  ptx::st_multimem_16B(out, p.mc, int64_t(p.rank) * chunk + vid);
  if (p.b.next_input != nullptr) out.store(p.b.next_input, vid);
  if (p.flags & kLateTrigger) PDLTriggerSecondary<true>();

  if constexpr (kSrc != kPre) {
    __syncthreads();
    epoch.commit(blockIdx.x * kC + blockIdx.y, gridDim.x * kC);
  }
  if (p.barrier) exit_barrier(p, gridDim.x * kC);
}

// Producer half: sends every other rank its chunk. Polls nothing, commits nothing.
__global__ __launch_bounds__(1024) void send_chunks(const __grid_constant__ PushArgs p) {
  const auto epoch = PushEpoch<kW>{p.ws};
  delay(p.delay_ns);
  constexpr uint32_t kFan = kW - 1;
  const uint32_t warps = gridDim.x * 32;
  const uint32_t w = blockIdx.x + gridDim.x * (threadIdx.x / 32);
  const uint32_t lane = threadIdx.x % 32;
  const uint32_t j = (p.rank + 1 + w % kFan) & 7;
  const uint32_t gw = warps / kFan + (w % kFan < warps % kFan ? 1 : 0);
  const uint32_t stride = gw * 32;
  const auto* src = assume_global(p.src);
  const uint32_t first = j * p.chunk;
  void* dst = epoch.slot_ptr(j, p.rank);
  constexpr uint32_t kU = 4;
  uint32_t i = (w / kFan) * 32 + lane;
  for (; i + (kU - 1) * stride < p.chunk; i += kU * stride) {
    Vec v[kU];
#pragma unroll
    for (uint32_t u = 0; u < kU; ++u) v[u].load(src, first + i + u * stride);
#pragma unroll
    for (uint32_t u = 0; u < kU; ++u) push_one(dst, i + u * stride, v[u]);
  }
  for (; i < p.chunk; i += stride) {
    Vec v;
    v.load(src, first + i);
    push_one(dst, i, v);
  }
}

struct PreArgs {
  const bf16_t* src;  // [T, H]
  const float* sw;
  bf16_t* out;  // [R, H]
  bf16_t* raw;
  PushWorkSpace<kW> ws;
  uint32_t rank, rows, flags;
  float eps;
};

// Side-stream first half of the MoE boundary: push, reduce this rank's rows, apply the shared expert's norm.
// A narrow persistent grid on an unconfined stream; every CTA pushes before it waits.
template <uint32_t kA>
__global__ __launch_bounds__(1024) void prenorm(const __grid_constant__ PreArgs p) {
  __shared__ float part[2][32];
  const uint32_t chunk = p.rows * kRowVecs;
  const auto* src = assume_global(p.src);
  const auto epoch = PushEpoch<kW>{p.ws};
  const uint32_t mine = epoch.slot_offset(p.rank);
  for (uint32_t k = 1; k < kW; ++k) {
    const uint32_t j = (p.rank + k) & 7;
    uint8_t* dst = p.ws.workspaces[j] + mine;
    for (uint32_t i = blockIdx.x * 1024 + threadIdx.x; i < chunk; i += gridDim.x * 1024) {
      Vec v;
      v.load(src, j * chunk + i);
      push_one(dst, i, v);
    }
  }
  uint8_t* round = p.ws.workspaces[p.rank] + epoch.slot_offset();
  F8 sw;
  sw.load(p.sw, threadIdx.x);
  const bool neg = (p.flags & kNegOrder) != 0;
  uint32_t turn = 0;
  for (uint32_t row = blockIdx.x; row < p.rows; row += gridDim.x, turn ^= 1) {
    const uint32_t vid = row * kRowVecs + threadIdx.x;
    Vec self;
    self.load(src, p.rank * chunk + vid);
    const Vec x = reduce_row<kA>(round, p.ws.slot_bytes, p.rank, vid, self, kA == kTriton, p.flags);
    if (p.raw != nullptr) x.store(p.raw, vid);
    const F8 f = F8::from_bf16(x);
    float s = warp::reduce_sum(shared_sq<kA>(f));
    if (threadIdx.x % 32 == 0) part[turn][threadIdx.x / 32] = s;
    __syncthreads();
    if constexpr (kA == kFused) {
      s = 0.0f;
#pragma unroll
      for (uint32_t c = 0; c < 8; ++c) s = __fadd_rn(s, group4(&part[turn][(neg ? 7 - c : c) * 4]));
    } else {
      s = warp_sum(part[turn][threadIdx.x % 32], neg);
    }
    shared_norm(f, rms<kA>(s, p.eps), sw).store(p.out, vid);
  }
  __syncthreads();
  epoch.commit();
}

__global__ void fence_only(const __grid_constant__ FenceArgs p) {
  PDLWaitPrimary<true>();
  PDLTriggerSecondary<true>();
  McBarrier{p.sem_local, p.sem_mc, kW, 0}.arrive_rel_acq();
}

}  // namespace sglang::device::distributed::push::ergo_xsp

namespace sglang::host::distributed::push {

namespace xsp_detail {
using namespace sglang::device::distributed::push::ergo_xsp;

inline PushWorkSpace<kW> workspace(const PushPlaneObj& plane, int64_t rows) {
  CHECK_HOST(rows > 0 && plane.world_size == kW);
  return plane.get_workspace<kW>(rows * kH * 2);
}

inline FenceArgs fence(CommunicatorRef comm) {
  const auto& pull = comm.get()->get_pull_obj();
  CHECK_HOST(pull.mc_workspace != nullptr && pull.mc_semaphore != nullptr && pull.capacity > 0);
  return FenceArgs{pull.semaphores[pull.rank], pull.mc_semaphore};
}

template <uint32_t kA, uint32_t kC>
void launch(const Params& p, int64_t source, bool moe, DLDevice dev) {
  auto l = LaunchKernel(dim3(p.rows, kC), kRowVecs / kC, dev);
  l.enable_pdl(true);
  if (!moe) l(boundary<kA, kC, kInline, false>, p);
  else if (source == kInline) l(boundary<kA, kC, kInline, true>, p);
  else if (source == kPushed) l(boundary<kA, kC, kPushed, true>, p);
  else l(boundary<kA, kC, kPre, true>, p);
}

template <uint32_t kA>
void launch_c(const Params& p, int64_t c, int64_t source, bool moe, DLDevice dev) {
  switch (c) {
    case 2: launch<kA, 2>(p, source, moe, dev); break;
    case 4: launch<kA, 4>(p, source, moe, dev); break;
    case 8: launch<kA, 8>(p, source, moe, dev); break;
    default: CHECK_HOST(false) << "bad cluster " << c;
  }
}
}  // namespace xsp_detail

inline void ergo_xsp_push(CommunicatorRef comm, TensorView partial, int64_t ctas, int64_t delay_ns) {
  using namespace xsp_detail;
  CallShape shape;
  shape.verify_tensor(partial, kH);
  const int64_t n = shape.get_num_tokens();
  CHECK_HOST(n % kW == 0 && ctas >= 1);
  const auto& plane = comm.get()->get_push_obj();
  PushArgs a{get_pointer<const bf16_t>(partial), workspace(plane, n / kW), plane.rank,
             uint32_t(n / kW * kRowVecs), uint32_t(delay_ns)};
  auto l = LaunchKernel(dim3(ctas), 1024, shape.get_device());
  if (ctas == 2) l.enable_cluster(dim3(2, 1, 1));
  l(send_chunks, a);
}

// barrier: 0 none, 1 inside the kernel, 2 in a trailing one-CTA kernel.
inline void ergo_xsp_boundary(
    CommunicatorRef comm, int64_t arith, int64_t source, int64_t cluster, TensorView src,
    Optional<TensorView> routed, Optional<TensorView> sw, TensorView residual, TensorView bw, TensorView bc,
    TensorView rc, TensorView nw, TensorView residual_out, Optional<TensorView> next_input,
    Optional<TensorView> raw, float eps, TensorView arrive, int64_t offset, int64_t barrier, int64_t flags,
    int64_t aux_offset, int64_t aux_idx, int64_t aux_stride) {
  using namespace xsp_detail;
  CallShape shape;
  ergo_detail::verify_f32_rows(shape, residual, kH);
  ergo_detail::verify_f32_rows(shape, residual_out, kH);
  for (auto w : {bw, bc, rc, nw}) ergo_detail::verify_f32_weight(shape, w, kH);
  if (next_input.has_value()) shape.verify_tensor(next_input.value(), kH);
  if (raw.has_value()) shape.verify_tensor(raw.value(), kH);
  const int64_t rows = shape.get_num_tokens();
  const auto& plane = comm.get()->get_push_obj();
  const auto& pull = comm.get()->get_pull_obj();
  const bool moe = routed.has_value();
  CHECK_HOST(source >= 0 && source <= 2 && (moe || source == kInline) && (arith == 0 || arith == 1));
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
  if (source == kPre) {
    shape.verify_tensor(src, kH);
  } else {
    CallShape part;
    part.verify_tensor(src, kH);
    CHECK_HOST(part.get_num_tokens() == rows * kW);
  }
  p.src = get_pointer<const bf16_t>(src);
  p.raw = get_pointer<bf16_t>(raw);
  if (moe) {
    shape.verify_tensor(routed.value(), kH);
    CHECK_HOST(sw.has_value());
    ergo_detail::verify_f32_weight(shape, sw.value(), kH);
    p.routed = get_pointer<const bf16_t>(routed.value());
  }
  p.ws = workspace(plane, rows);
  const auto f = fence(comm);
  CHECK_HOST(offset % 16 == 0);
  p.mc = pull.get_workspace<kW>(kW * rows * kH * 2, offset).mc_workspace;
  p.sem_local = f.sem_local;
  p.sem_mc = f.sem_mc;
  p.arrive = static_cast<uint32_t*>(arrive.data_ptr());
  p.barrier = barrier == 1;
  p.flags = uint32_t(flags);
  if (aux_stride > 0) {
    CHECK_HOST(aux_idx >= 0 && aux_idx < aux_stride && aux_offset % 16 == 0);
    p.aux_mc = pull.get_workspace<kW>(kW * rows * aux_stride * kH * 2, aux_offset).mc_workspace + aux_idx * kH * 2;
    p.aux_stride = uint32_t(aux_stride * kRowVecs);
  }
  p.rank = plane.rank;
  p.rows = rows;
  if (arith == kFused) launch_c<kFused>(p, cluster, source, moe, shape.get_device());
  else launch_c<kTriton>(p, cluster, source, moe, shape.get_device());
  if (barrier == 2) LaunchKernel(dim3(1), 32, shape.get_device()).enable_pdl(true)(fence_only, f);
}

inline void ergo_xsp_fence(CommunicatorRef comm, TensorView arrive) {
  using namespace xsp_detail;
  LaunchKernel(dim3(1), 32, arrive.device()).enable_pdl(true)(fence_only, fence(comm));
}

inline void ergo_xsp_prenorm(CommunicatorRef comm, int64_t arith, TensorView src, TensorView sw, TensorView out,
                             Optional<TensorView> raw, float eps, int64_t ctas, int64_t flags) {
  using namespace xsp_detail;
  CallShape shape, part;
  shape.verify_tensor(out, kH);
  if (raw.has_value()) shape.verify_tensor(raw.value(), kH);
  part.verify_tensor(src, kH);
  ergo_detail::verify_f32_weight(shape, sw, kH);
  const int64_t rows = shape.get_num_tokens();
  CHECK_HOST(part.get_num_tokens() == kW * rows && ctas >= 1);
  const auto& plane = comm.get()->get_push_obj();
  PreArgs a{get_pointer<const bf16_t>(src), get_pointer<const float>(sw), get_pointer<bf16_t>(out),
            get_pointer<bf16_t>(raw), workspace(plane, rows), plane.rank, uint32_t(rows), uint32_t(flags), eps};
  auto l = LaunchKernel(dim3(ctas < rows ? ctas : rows), 1024, shape.get_device());
  if (arith == kFused) l(prenorm<kFused>, a);
  else l(prenorm<kTriton>, a);
}

}  // namespace sglang::host::distributed::push
