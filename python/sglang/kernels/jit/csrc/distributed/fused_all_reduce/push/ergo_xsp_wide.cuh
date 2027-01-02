// SPDX-License-Identifier: Apache-2.0
// ergo_xsp boundaries above 512 rows, where stock reduces with all_reduce_2shot_pull_kernel<MultiCastImpl>.
//
// Stock copies every rank's partials to offset 0 of a symmetric buffer, meets a barrier, and rank r issues
// multimem.ld_reduce .add.acc::f32.v4.bf16x2 for chunk r of the flat tensor. That chunk is the rows rank r owns
// in ergo_xsp. The kernels here issue the same instruction, from the same rank, for the same elements at the same
// offset, and then run ergo_xsp's kTriton arithmetic.
//
// Protocol per boundary: this rank's partials land in the staging buffer (written by the GEMM itself or copied by
// `stage`); `gate` waits for every rank; the consumer reads. The gather barrier that closes the boundary follows
// every read, so one staging buffer serves consecutive boundaries.
#pragma once
#include "ergo_xsp.cuh"

namespace sglang::device::distributed::push::ergo_xsp::wide {

enum WSource : uint32_t { wMc = 1, wPre = 2 };

struct Stage {
  const uint8_t* mc;  // multicast VA of this rank's chunk
  const uint8_t* peer[kW];
};

// Negative controls: kNegSelf sums in software in rank order; kNegZero applies the push kernels' +0 -> -0 remap.
SGL_DEVICE Vec sum(const Stage& s, uint32_t vid, uint32_t flags) {
  Vec x;
  if (flags & kNegSelf) {
    Vec v[kW];
#pragma unroll
    for (uint32_t i = 0; i < kW; ++i) ptx::ld_relaxed_16B(v[i], s.peer[i], vid);
    x = reduce_vec(v);
  } else {
    ptx::ld_multimem_16B(x, s.mc, vid);
  }
  if (flags & kNegZero) Marker::clear_pos_zero(x.data());
  return x;
}

struct StageArgs {
  const bf16_t* src;
  uint8_t* dst;
  uint32_t n;  // 32-byte vectors
};

__global__ __launch_bounds__(256) void stage(const __grid_constant__ StageArgs p) {
  using V2 = AlignedVector<uint32_t, 8>;
  PDLWaitPrimary<true>();
  PDLTriggerSecondary<true>();
  const uint32_t stride = gridDim.x * 256;
  uint32_t i = blockIdx.x * 256 + threadIdx.x;
  for (; i + stride < p.n; i += 2 * stride) {
    V2 v[2];
#pragma unroll
    for (uint32_t u = 0; u < 2; ++u) v[u].load(p.src, i + u * stride);
#pragma unroll
    for (uint32_t u = 0; u < 2; ++u) v[u].store(p.dst, i + u * stride);
  }
  for (; i < p.n; i += stride) {
    V2 v;
    v.load(p.src, i);
    v.store(p.dst, i);
  }
}

__global__ void gate(const __grid_constant__ FenceArgs p) {
  PDLWaitPrimary<true>();
  PDLTriggerSecondary<true>();
  McBarrier{p.sem_local, p.sem_mc, kW, 0}.arrive_rel_acq();
}

struct SumArgs {
  Stage s;
  bf16_t* out;
  uint32_t n, flags;
};

// Tests only: this rank's chunk of the sum.
__global__ __launch_bounds__(512) void reduce(const __grid_constant__ SumArgs p) {
  PDLWaitPrimary<true>();
  for (uint32_t i = blockIdx.x * 512 + threadIdx.x; i < p.n; i += gridDim.x * 512) sum(p.s, i, p.flags).store(p.out, i);
}

struct WParams {
  Params p;
  Stage s;
};

// ergo_xsp::boundary<kTriton, kC, ...> with the sum taken from `s` (wMc) or read from p.src [R, H].
template <uint32_t kC, uint32_t kSrc, bool kMoe>
__global__ __cluster_dims__(1, kC, 1) __launch_bounds__(kRowVecs / kC) void wboundary(
    const __grid_constant__ WParams w) {
  constexpr uint32_t kA = kTriton;
  constexpr uint32_t kThreads = kRowVecs / kC;
  constexpr uint32_t k0 = (kMoe && kSrc != wPre) ? 1 : 0;
  const Params& p = w.p;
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
  if (!(p.flags & kLateTrigger)) PDLTriggerSecondary<true>();

  Vec x;
  if constexpr (kSrc == wMc) x = sum(w.s, vid, p.flags);
  else x.load(assume_global(p.src), vid);
  in.residual.load(p.b.residual, vid);
  if (!(p.flags & kPreload)) load_static();
  Vec routed;
  if constexpr (kMoe) routed.load(assume_global(p.routed), vid);
  if constexpr (kSrc != wPre) {
    if (p.raw != nullptr && !(p.flags & kDumpR2)) x.store(p.raw, vid);
  }
  smem.wait_peers();

  F8 branch;
  if constexpr (kMoe) {
    Vec s = x;
    if constexpr (kSrc != wPre) {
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
  if (p.barrier) exit_barrier(p, gridDim.x * kC);
}

struct WPreArgs {
  Stage s;
  bf16_t* out;  // [R, H]
  const float* sw;
  bf16_t* raw;
  uint32_t rows, flags;
  float eps;
};

// ergo_xsp::prenorm<kTriton>: reduce this rank's rows and apply the shared expert's norm on a narrow grid.
// The next row's sum is issued before this row's norm.
__global__ __launch_bounds__(1024) void wprenorm(const __grid_constant__ WPreArgs p) {
  __shared__ float part[2][32];
  F8 sw;
  sw.load(p.sw, threadIdx.x);
  PDLWaitPrimary<true>();
  const bool neg = (p.flags & kNegOrder) != 0;
  Vec next = sum(p.s, blockIdx.x * kRowVecs + threadIdx.x, p.flags);
  uint32_t turn = 0;
  for (uint32_t row = blockIdx.x; row < p.rows; row += gridDim.x, turn ^= 1) {
    const uint32_t vid = row * kRowVecs + threadIdx.x;
    const Vec x = next;
    if (row + gridDim.x < p.rows) next = sum(p.s, vid + gridDim.x * kRowVecs, p.flags);
    if (p.raw != nullptr) x.store(p.raw, vid);
    const F8 f = F8::from_bf16(x);
    float s = warp::reduce_sum(shared_sq<kTriton>(f));
    if (threadIdx.x % 32 == 0) part[turn][threadIdx.x / 32] = s;
    __syncthreads();
    s = warp_sum(part[turn][threadIdx.x % 32], neg);
    shared_norm(f, rms<kTriton>(s, p.eps), sw).store(p.out, vid);
  }
}

}  // namespace sglang::device::distributed::push::ergo_xsp::wide

namespace sglang::host::distributed::push {

namespace xspw_detail {
using namespace sglang::device::distributed::push::ergo_xsp;
using namespace sglang::device::distributed::push::ergo_xsp::wide;

// The staging buffer, bound once at setup.
struct Bound {
  uint8_t* mc;
  uint8_t* peer[kW];
  Semaphore* sem_local;
  Semaphore* sem_mc;
  int64_t bytes;
  uint32_t rank;
};
inline Bound g_b{};

inline const Bound& bound(int64_t bytes) {
  CHECK_HOST(g_b.mc != nullptr && bytes <= g_b.bytes) << bytes << " bytes do not fit the staging buffer";
  return g_b;
}

inline Stage staged(int64_t rows) {
  const int64_t chunk = rows * kH * 2;
  const Bound& b = bound(kW * chunk);
  Stage s{};
  s.mc = b.mc + b.rank * chunk;
  for (uint32_t i = 0; i < kW; ++i) s.peer[i] = b.peer[i] + b.rank * chunk;
  return s;
}

template <uint32_t kC>
void launch(const WParams& w, int64_t source, bool moe, DLDevice dev) {
  auto l = LaunchKernel(dim3(w.p.rows, kC), kRowVecs / kC, dev);
  l.enable_pdl(true);
  if (!moe) l(wboundary<kC, wMc, false>, w);
  else if (source == wMc) l(wboundary<kC, wMc, true>, w);
  else l(wboundary<kC, wPre, true>, w);
}
}  // namespace xspw_detail

// Binds the pull workspace of `comm`, from offset 0, as the staging buffer.
inline void ergo_xspw_bind(CommunicatorRef comm) {
  using namespace xspw_detail;
  const auto& pull = comm.get()->get_pull_obj();
  CHECK_HOST(pull.world_size == kW && pull.mc_workspace != nullptr && pull.mc_semaphore != nullptr &&
             pull.capacity > 0);
  g_b.mc = pull.mc_workspace;
  for (uint32_t i = 0; i < kW; ++i) g_b.peer[i] = pull.workspaces[i];
  g_b.sem_local = pull.semaphores[pull.rank];
  g_b.sem_mc = pull.mc_semaphore;
  g_b.bytes = pull.num_bytes;
  g_b.rank = pull.rank;
}

// Puts `partial` [T, H] into the staging buffer unless it is already there, then waits for every rank.
inline void ergo_xspw_stage(TensorView partial, int64_t ctas) {
  using namespace xspw_detail;
  CallShape shape;
  shape.verify_tensor(partial, kH);
  const int64_t n = shape.get_num_tokens();
  CHECK_HOST(n > 0 && n % kW == 0 && ctas >= 1);
  const Bound& b = bound(n * kH * 2);
  if (partial.data_ptr() != static_cast<void*>(b.peer[b.rank])) {
    CHECK_HOST(reinterpret_cast<uintptr_t>(partial.data_ptr()) % 32 == 0);
    StageArgs a{get_pointer<const bf16_t>(partial), b.peer[b.rank], uint32_t(n * kRowVecs / 2)};
    LaunchKernel(dim3(ctas), 256, shape.get_device()).enable_pdl(true)(stage, a);
  }
  LaunchKernel(dim3(1), 32, shape.get_device()).enable_pdl(true)(gate, FenceArgs{b.sem_local, b.sem_mc});
}

inline void ergo_xspw_reduce(TensorView out, int64_t ctas, int64_t flags) {
  using namespace xspw_detail;
  CallShape shape;
  shape.verify_tensor(out, kH);
  const int64_t rows = shape.get_num_tokens();
  CHECK_HOST(rows > 0 && ctas >= 1);
  SumArgs a{staged(rows), get_pointer<bf16_t>(out), uint32_t(rows * kRowVecs), uint32_t(flags)};
  LaunchKernel(dim3(ctas), 512, shape.get_device()).enable_pdl(true)(reduce, a);
}

inline void ergo_xspw_prenorm(TensorView sw, TensorView out, Optional<TensorView> raw, float eps, int64_t ctas,
                              int64_t flags) {
  using namespace xspw_detail;
  CallShape shape;
  shape.verify_tensor(out, kH);
  if (raw.has_value()) shape.verify_tensor(raw.value(), kH);
  ergo_detail::verify_f32_weight(shape, sw, kH);
  const int64_t rows = shape.get_num_tokens();
  CHECK_HOST(rows > 0 && ctas >= 1);
  if (ctas > rows) ctas = rows;
  WPreArgs a{staged(rows), get_pointer<bf16_t>(out), get_pointer<const float>(sw), get_pointer<bf16_t>(raw),
             uint32_t(rows), uint32_t(flags), eps};
  LaunchKernel(dim3(ctas), 1024, shape.get_device()).enable_pdl(true)(wprenorm, a);
}

// As ergo_xsp_boundary. source: 1 reduce from the staging buffer, 2 `src` holds normalized shared rows.
inline void ergo_xspw_boundary(
    CommunicatorRef comm, int64_t source, int64_t cluster, Optional<TensorView> src,
    Optional<TensorView> routed, Optional<TensorView> sw, TensorView residual, TensorView bw, TensorView bc,
    TensorView rc, TensorView nw, TensorView residual_out, Optional<TensorView> next_input,
    Optional<TensorView> raw, float eps, TensorView arrive, int64_t offset, int64_t barrier, int64_t flags,
    int64_t aux_offset, int64_t aux_idx, int64_t aux_stride) {
  using namespace xspw_detail;
  CallShape shape;
  ergo_detail::verify_f32_rows(shape, residual, kH);
  ergo_detail::verify_f32_rows(shape, residual_out, kH);
  for (auto t : {bw, bc, rc, nw}) ergo_detail::verify_f32_weight(shape, t, kH);
  if (next_input.has_value()) shape.verify_tensor(next_input.value(), kH);
  if (raw.has_value()) shape.verify_tensor(raw.value(), kH);
  const int64_t rows = shape.get_num_tokens();
  const auto& pull = comm.get()->get_pull_obj();
  const bool moe = routed.has_value();
  CHECK_HOST(rows > 0 && source >= 1 && source <= 2 && (moe || source != wPre));
  WParams w{};
  Params& p = w.p;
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
  if (source == wMc) {
    w.s = staged(rows);
  } else {
    CHECK_HOST(src.has_value());
    shape.verify_tensor(src.value(), kH);
    p.src = get_pointer<const bf16_t>(src);
  }
  p.raw = get_pointer<bf16_t>(raw);
  if (moe) {
    shape.verify_tensor(routed.value(), kH);
    CHECK_HOST(sw.has_value());
    ergo_detail::verify_f32_weight(shape, sw.value(), kH);
    p.routed = get_pointer<const bf16_t>(routed.value());
  }
  const auto f = xsp_detail::fence(comm);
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
  p.rank = pull.rank;
  p.rows = rows;
  switch (cluster) {
    case 2: launch<2>(w, source, moe, shape.get_device()); break;
    default: CHECK_HOST(false) << "bad cluster " << cluster;
  }
  if (barrier == 2) LaunchKernel(dim3(1), 32, shape.get_device()).enable_pdl(true)(fence_only, f);
}

}  // namespace sglang::host::distributed::push
