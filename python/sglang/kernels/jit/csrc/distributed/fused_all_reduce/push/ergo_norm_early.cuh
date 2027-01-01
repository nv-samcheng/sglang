// SPDX-License-Identifier: Apache-2.0
// The eight-row TP8 boundaries of Ergo with less on the critical path. Same arithmetic and sum order as
// ergo_norm.cuh.
//
// moe_boundary (SGLANG_OPT_ERGO_PE8_EARLY_SHARED): the producer has already pushed the shared half
// (moe/ergo_pe8_early.cuh), which is normalized while the routed half travels. One thread holds the same columns
// of both halves, so the row sums run over four warps per CTA; the stock kernel's other four warps add zeros.
// attn_boundary (SGLANG_OPT_ERGO_AR_NORM_SMALL_ATTN): the consumed slots are cleared before the epilogue and the
// round is committed once per row.
#pragma once
#include "ergo_norm.cuh"

namespace sglang::device::distributed::push::ergo_early {

constexpr uint32_t kH = 8192, kRowVecs = kH / 8, kBase = 8 * kRowVecs;
using Vec = VecStorage<bf16_t>;
using F8 = ergo::F8;

struct MoeParams {
  ErgoPeRawParams raw;
  ErgoBoundaryParams b;
  PushWorkSpace<8> ws;
  uint32_t rank;
};

// This rank's routed partial at (row, col), as ErgoPeRawPackLoad forms it. Every warp forms the factors itself.
template <uint32_t kPre>
SGL_DEVICE Vec routed_partial(const ErgoPeRawParams& p, uint32_t row, uint32_t col) {
  const uint32_t lane = threadIdx.x % 32;
  const int4 mine = __ldcg(p.meta + row * 8 + (lane & 7));
  const uint32_t n = __popc(__ballot_sync(0xffffffffu, mine.x >= 0) & 0xffu);
  Vec v;
  if (n == 0) {
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) v[i] = __floats2bfloat162_rn(0.0f, 0.0f);
    return v;
  }
  int4 m[kPre];
  uint4 yv[kPre];
  float4 g0[kPre], g1[kPre];
  float sq[kPre];
  const auto load = [&](int4 e, uint4& y, float4& a, float4& b, float& s) {
    const size_t at = static_cast<size_t>(e.x) * 8 + row;
    y = __ldcg(reinterpret_cast<const uint4*>(p.y + at * kH + 8 * col));
    const auto* g = reinterpret_cast<const float4*>(p.gain + static_cast<size_t>(e.y) * kH + 8 * col);
    a = __ldg(g);
    b = __ldg(g + 1);
    const float* q = p.ssq + at * 64;
    s = __ldcg(q + lane) + __ldcg(q + 32 + lane);
  };
#pragma unroll
  for (uint32_t j = 0; j < kPre; ++j) {
    m[j].x = __shfl_sync(0xffffffffu, mine.x, j);
    m[j].y = __shfl_sync(0xffffffffu, mine.y, j);
    m[j].z = __shfl_sync(0xffffffffu, mine.z, j);
    if (j < n) load(m[j], yv[j], g0[j], g1[j], sq[j]);
  }
  float acc[8];
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) acc[i] = 0.0f;
  const auto add = [&](int4 e, uint4 y, float4 a, float4 b, float s) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    const float rstd = rsqrtf(s / static_cast<float>(kH) + p.eps);
    const float w = __int_as_float(e.z);
    const uint32_t yw[4] = {y.x, y.y, y.z, y.w};
    const float g[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
      const float y0 = __uint_as_float(yw[i] << 16);
      const float y1 = __uint_as_float(yw[i] & 0xffff0000u);
      const float n0 = __bfloat162float(__float2bfloat16_rn(y0 * rstd * g[2 * i]));
      const float n1 = __bfloat162float(__float2bfloat16_rn(y1 * rstd * g[2 * i + 1]));
      acc[2 * i] += n0 * w;
      acc[2 * i + 1] += n1 * w;
    }
  };
#pragma unroll
  for (uint32_t j = 0; j < kPre; ++j) {
    if (j < n) add(m[j], yv[j], g0[j], g1[j], sq[j]);
  }
#pragma unroll 1
  for (uint32_t j = kPre; j < n; ++j) {
    int4 e;
    e.x = __shfl_sync(0xffffffffu, mine.x, j);
    e.y = __shfl_sync(0xffffffffu, mine.y, j);
    e.z = __shfl_sync(0xffffffffu, mine.z, j);
    uint4 y;
    float4 a, b;
    float s;
    load(e, y, a, b, s);
    add(e, y, a, b, s);
  }
#pragma unroll
  for (uint32_t i = 0; i < 4; ++i) v[i] = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
  return v;
}

// The blend inputs with rc * residual formed ahead.
struct Inputs {
  F8 scaled, bw, bc, nw;
  SGL_DEVICE void load(const ErgoBoundaryParams& b, uint32_t col, uint32_t vid) {
    F8 r, rc;
    r.load(b.residual, vid);
    rc.load(b.residual_coefficient, col);
    bw.load(b.branch_norm_weight, col);
    bc.load(b.branch_coefficient, col);
    nw.load(b.next_norm_weight, col);
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) scaled.v[i] = __fmul_rn(rc.v[i], r.v[i]);
  }
};

template <typename S>
SGL_DEVICE void finish(
    const ErgoBoundaryParams& b, const Inputs& in, const F8& branch, S& smem, uint32_t at, uint32_t vid) {
  const float r = ergo::rms_factor<kH>(smem.sum(branch.square_sum(), at), b.eps);
  F8 res;
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) {
    const float nb = __fmul_rn(__fmul_rn(branch.v[i], r), in.bw.v[i]);
    res.v[i] = __fmaf_rn(in.bc.v[i], nb, in.scaled.v[i]);
  }
  res.store(b.residual_out, vid);
  const float r2 = ergo::rms_factor<kH>(smem.sum(res.square_sum(), at + 1), b.eps);
  ergo::next_norm(res, r2, in.nw).store(b.next_input, vid);
}

template <uint32_t kPre>
__global__ __cluster_dims__(1, 8, 1) __launch_bounds__(128, 1) void moe_boundary(const __grid_constant__ MoeParams p) {
  __shared__ ClusterRowSum<8, 4, 3> smem;
  smem.init();
  const uint32_t row = blockIdx.x;
  const uint32_t col = blockIdx.y * 128 + threadIdx.x;
  const uint32_t vid = row * kRowVecs + col;
  PDLWaitPrimary<true>();
  const auto epoch = PushEpoch<8>{p.ws};
  const Vec part = routed_partial<kPre>(p.raw, row, col);
  MulticastPushPort<bf16_t>{p.ws.mc_workspace, epoch.slot_offset(p.rank)}.store(vid, part);
  PDLTriggerSecondary<true>();
  const auto poll = PollPort<bf16_t, 8>{p.ws.workspaces[p.rank] + epoch.slot_offset(), p.ws.slot_bytes};
  Inputs in;
  in.load(p.b, col, vid);
  F8 s, sw;
  sw.load(p.b.shared_norm_weight, col);
  const F8 x = F8::from_bf16(poll.wait_reduce(kBase + vid));
  poll.reset(kBase + vid);
  smem.wait_peers();
  const float rms = ergo::sqrt_approx(__fadd_rn(ergo::div_full(smem.sum(x.square_sum(), 2), float(kH)), p.b.eps));
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) {
    s.v[i] = float(bf16_t(__fmul_rn(ergo::div_full(x.v[i], rms), sw.v[i])));
  }
  const Vec rv = poll.wait_reduce(vid);
  poll.reset(vid);
  const F8 routed = F8::from_bf16(rv);
  F8 branch;
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) branch.v[i] = float(bf16_t(__fadd_rn(routed.v[i], s.v[i])));
  finish(p.b, in, branch, smem, 0, vid);
  // Every thread read the epoch before the first sum's barriers.
  if (blockIdx.y == 0) epoch.commit(row, gridDim.x);
}

struct AttnParams {
  const bf16_t* partial;
  ErgoBoundaryParams b;
  PushWorkSpace<8> ws;
  uint32_t rank;
};

__global__ __cluster_dims__(1, 8, 1) __launch_bounds__(128, 1) void attn_boundary(const __grid_constant__ AttnParams p) {
  __shared__ ClusterRowSum<8, 4, 2> smem;
  smem.init();
  const uint32_t row = blockIdx.x;
  const uint32_t col = blockIdx.y * 128 + threadIdx.x;
  const uint32_t vid = row * kRowVecs + col;
  PDLWaitPrimary<true>();
  const auto epoch = PushEpoch<8>{p.ws};
  Vec part;
  part.load(assume_global(p.partial), vid);
  MulticastPushPort<bf16_t>{p.ws.mc_workspace, epoch.slot_offset(p.rank)}.store(vid, part);
  PDLTriggerSecondary<true>();
  Inputs in;
  in.load(p.b, col, vid);
  const auto poll = PollPort<bf16_t, 8>{p.ws.workspaces[p.rank] + epoch.slot_offset(), p.ws.slot_bytes};
  const Vec x = poll.wait_reduce(vid);
  poll.reset(vid);
  smem.wait_peers();
  finish(p.b, in, F8::from_bf16(x), smem, 0, vid);
  if (blockIdx.y == 0) epoch.commit(row, gridDim.x);
}

}  // namespace sglang::device::distributed::push::ergo_early

namespace sglang::host::distributed::push {

inline bool ergo_early_supported(CommunicatorRef comm) {
  const auto& plane = comm.get()->get_push_obj();
  return plane.world_size == 8 && plane.mc_workspace != nullptr && plane.slot_bytes >= 2 * 8 * 8192 * 2;
}

template <uint32_t kPre>
void ergo_early_moe(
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
  namespace ee = ergo_early;
  CallShape shape;
  const auto raw = ErgoPeRawPackLoad<8192, 8>::make_params(shape, shared, y, ssq, gain, meta, static_cast<float>(pe_eps));
  ergo_detail::verify_f32_weight(shape, shared_norm_weight, 8192);
  const auto epi = ergo_detail::make_params<8192>(
      shape, residual_out, next_input, residual, get_pointer<const float>(shared_norm_weight), branch_norm_weight,
      branch_coefficient, residual_coefficient, next_norm_weight, eps);
  const auto& plane = comm.get()->get_push_obj();
  const uint32_t rows = shape.get_num_tokens();
  CHECK_HOST(rows >= 1 && rows <= 8 && ergo_early_supported(comm));
  const ee::MoeParams p{raw, epi, plane.get_workspace<8>(2 * 8 * 8192 * 2), plane.rank};
  LaunchKernel(dim3(rows, 8), 128, shape.get_device()).enable_pdl(true)(ee::moe_boundary<kPre>, p);
}

inline void ergo_early_attn(
    CommunicatorRef comm,
    TensorView partial,
    TensorView residual,
    TensorView branch_norm_weight,
    TensorView branch_coefficient,
    TensorView residual_coefficient,
    TensorView next_norm_weight,
    TensorView residual_out,
    TensorView next_input,
    float eps) {
  namespace ee = ergo_early;
  CallShape shape;
  const auto pro = Load::make_params(shape, partial, 8192);
  const auto epi = ergo_detail::make_params<8192>(
      shape, residual_out, next_input, residual, nullptr, branch_norm_weight, branch_coefficient,
      residual_coefficient, next_norm_weight, eps);
  const auto& plane = comm.get()->get_push_obj();
  const uint32_t rows = shape.get_num_tokens();
  CHECK_HOST(rows >= 1 && rows <= 8 && ergo_early_supported(comm));
  const ee::AttnParams p{pro.partial, epi, plane.get_workspace<8>(rows * 8192 * 2), plane.rank};
  LaunchKernel(dim3(rows, 8), 128, shape.get_device()).enable_pdl(true)(ee::attn_boundary, p);
}

}  // namespace sglang::host::distributed::push
