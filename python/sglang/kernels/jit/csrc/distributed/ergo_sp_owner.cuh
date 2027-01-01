// SPDX-License-Identifier: Apache-2.0
// Kernels for ergo_sp_owner.py.
//
// `sum` reproduces multimem.ld_reduce.add.acc::f32.v4.bf16x2 over 8 ranks on GB300 NVLink, bit for bit:
//  - Per element the operands are aligned in a fixed-point window. With emax the largest biased exponent among
//    them, the window's lowest bit is 2^(16 * floor(emax / 16) - 32); each operand drops the bits below it. The
//    window sum is exact and independent of rank order.
//  - Per aligned group of 4 elements, element i gets a dither whose bits, from the top down, interleave the
//    fraction bits of the normalized sums of elements i+1, i+2, i+3. The dither is added to the unrounded
//    magnitude and the result truncated to BF16.
//  - A sum whose exponent lies more than 23 below that block start gives +0 (its fraction still feeds the dither).
//    Sums below the normal range are aligned at exponent 1. Overflow gives inf. Zero is always +0.
//  - NaN: the operand with the largest (sign, low 6 payload bits) wins, quieted; inf - inf gives 0x7fc0.
//
// `xchg` sends each owner's rows of this rank's [tokens, 1024] slice to plane `rank` of that owner's [8, rows, 1024].
#pragma once
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <cuda_bf16.h>
#include <cstdint>

namespace sglang::ergo_sp_owner {

typedef unsigned long long u64;
typedef long long i64;
typedef unsigned int u32;

struct Acc {
  u64 m;   // normalized magnitude, leading one at bit 62
  int e;   // biased exponent of the leading one
  u32 s;   // 0x8000 or 0
  u32 sp;  // nonzero: special output (inf / nan), or 0x10000 for zero
};

__device__ __forceinline__ Acc accum(const u32* x) {
  Acc A;
  A.m = 0; A.e = 0; A.s = 0; A.sp = 0;
  int emax = 0;
  u32 flags = 0, nan = 0;
#pragma unroll
  for (int r = 0; r < 8; r++) {
    int e = (x[r] >> 7) & 255;
    emax = max(emax, e);
  }
  if (emax == 255) {
    for (int r = 0; r < 8; r++) {
      u32 v = x[r];
      if ((v & 0x7f80) == 0x7f80) {
        if (v & 127) {
          u32 key = 0x10000 | ((v >> 15) << 6) | (v & 63);
          if (key > nan) nan = key;
          flags |= 4;
        } else flags |= (v >> 15) ? 2 : 1;
      }
    }
    if (flags & 4) {
      u32 p = nan & 63;
      A.sp = ((nan & 64) << 9) | 0x7fc0 | p;
      A.m = (u64)p << 56;
    } else if (flags == 3) A.sp = 0x7fc0;
    else A.sp = flags == 2 ? 0xff80 : 0x7f80;
    return A;
  }
  int lsb = (emax & ~15) - 32;
  i64 t = 0;
#pragma unroll
  for (int r = 0; r < 8; r++) {
    int e = (x[r] >> 7) & 255;
    i64 m = x[r] & 127;
    if (e) m |= 128; else e = 1;
    int sh = e - 7 - lsb;
    i64 a = sh >= 0 ? (m << sh) : (sh > -8 ? (m >> -sh) : 0);
    t += (x[r] & 0x8000) ? -a : a;
  }
  if (t == 0) { A.sp = 0x10000; return A; }
  A.s = t < 0 ? 0x8000 : 0;
  u64 g = t < 0 ? (u64)(-t) : (u64)t;
  int lz = __clzll((long long)g);
  A.e = lsb + 63 - lz;
  A.m = (g << lz) >> 1;
  if (A.e < 1) { A.m >>= (1 - A.e); A.e = 0; }
  else if (A.e < lsb + 9) A.sp = 0x10000;
  return A;
}

// Spread the top 15 fraction bits of m to every third bit, highest at bit 42.
__device__ __forceinline__ u64 spread15(u64 m) {
  u64 v = (m >> 47) & 0x7fff;
  v = (v | (v << 16)) & 0xff0000ffull;
  v = (v | (v << 8)) & 0x0f00f00f00full;
  v = (v | (v << 4)) & 0xc30c30c30c3ull;
  v = (v | (v << 2)) & 0x249249249249ull;
  return v;
}

template <bool RNE>
__device__ __forceinline__ void group(const u32 (*x)[8], u32* o) {
  Acc A[4];
  u64 S[4];
#pragma unroll
  for (int i = 0; i < 4; i++) { A[i] = accum(x[i]); S[i] = spread15(A[i].m); }
#pragma unroll
  for (int i = 0; i < 4; i++) {
    if (A[i].sp) { o[i] = A[i].sp & 0xffff; continue; }
    u64 d;
    if (RNE) d = 1ull << 54;
    else d = ((S[(i + 1) & 3] << 2) | (S[(i + 2) & 3] << 1) | S[(i + 3) & 3]) << 10;
    u32 top = (u32)((A[i].m + d) >> 55);
    u32 r = A[i].e == 0 ? top : ((u32)A[i].e << 7) + top - 128;
    if (A[i].e > 254 || r >= 0x7f80) r = 0x7f80;
    o[i] = A[i].s | r;
  }
}


__device__ __forceinline__ u32 spread6(u32 v) {
  v = (v | (v << 8)) & 0x0f00f;
  v = (v | (v << 4)) & 0xc30c3;
  v = (v | (v << 2)) & 0x49249;
  return v;
}

__device__ __forceinline__ void unpack(uint2 q, int r, u32 (*v)[8]) {
  v[0][r] = q.x & 0xffff; v[1][r] = q.x >> 16; v[2][r] = q.y & 0xffff; v[3][r] = q.y >> 16;
}
__device__ __forceinline__ uint2 pack(const u32* o) { return make_uint2(o[0] | o[1] << 16, o[2] | o[3] << 16); }

template <bool RNE>
__global__ void exact_k(const uint2* x, long long stride, uint2* out, int n) {
  int g = blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= n) return;
  u32 v[4][8], o[4];
#pragma unroll
  for (int r = 0; r < 8; r++) unpack(x[r * stride + g], r, v);
  group<RNE>(v, o);
  out[g] = pack(o);
}

__device__ __forceinline__ __nv_bfloat162 as_b2(u32 w) { return *reinterpret_cast<__nv_bfloat162*>(&w); }
__device__ __forceinline__ u32 as_u32(__nv_bfloat162 w) { return *reinterpret_cast<u32*>(&w); }

// When all eight operands of an element are normal, lie within 13 binades and stay below 2^124, every partial
// sum fits in 24 bits and inside the window, so the FP32 sum is the exact window sum. Other groups are queued.
__global__ void __launch_bounds__(256) fast_k(const uint2* __restrict__ x, long long stride, uint2* __restrict__ out,
                                              int n, int* list) {
  int g = blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= n) return;
  uint2 q[8];
#pragma unroll
  for (int r = 0; r < 8; r++) q[r] = x[r * stride + g];
  u32 s[4], sp[4], o[4];
  bool ok = true;
#pragma unroll
  for (int h = 0; h < 2; h++) {
    __nv_bfloat162 mx = as_b2(0), mn = as_b2(0x7f807f80u);
    float f0 = 0.f, f1 = 0.f;
#pragma unroll
    for (int r = 0; r < 8; r++) {
      u32 w = h ? q[r].y : q[r].x;
      __nv_bfloat162 m = as_b2(w & 0x7fff7fffu);
      mx = __hmax2(mx, m);
      mn = __hmin2(mn, m);
      f0 = __fadd_rn(f0, __uint_as_float(w << 16));
      f1 = __fadd_rn(f1, __uint_as_float(w & 0xffff0000u));
    }
    u32 X = as_u32(mx), N = as_u32(mn);
    int h0 = (X >> 7) & 255, l0 = (N >> 7) & 255, h1 = X >> 23, l1 = N >> 23;
    s[2 * h] = __float_as_uint(f0);
    s[2 * h + 1] = __float_as_uint(f1);
    // A NaN operand is ignored by the min/max but reaches the sum.
    ok &= l0 >= 32 && h0 <= 250 && h0 - l0 <= 13 && l1 >= 32 && h1 <= 250 && h1 - l1 <= 13 &&
          (s[2 * h] & 0x7f800000u) != 0x7f800000u && (s[2 * h + 1] & 0x7f800000u) != 0x7f800000u;
  }
  if (!ok) {
    list[2 + atomicAdd(list, 1)] = g;
    return;
  }
#pragma unroll
  for (int i = 0; i < 4; i++) sp[i] = spread6((s[i] >> 17) & 63);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    u32 d = ((sp[(i + 1) & 3] << 2) | (sp[(i + 2) & 3] << 1) | sp[(i + 3) & 3]) >> 2;
    o[i] = (s[i] + d) >> 16;
  }
  out[g] = pack(o);
}

// Finishes the queued groups and leaves the queue empty.
__global__ void fix_k(const uint2* x, long long stride, uint2* out, int* list) {
  __shared__ int n;
  if (threadIdx.x == 0) {
    n = list[0];
    __threadfence();
    if (atomicAdd(list + 1, 1) == gridDim.x - 1) { list[0] = 0; list[1] = 0; }
  }
  __syncthreads();
  for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < n; k += gridDim.x * blockDim.x) {
    int g = list[2 + k];
    u32 v[4][8], o[4];
#pragma unroll
    for (int r = 0; r < 8; r++) unpack(x[r * stride + g], r, v);
    group<false>(v, o);
    out[g] = pack(o);
  }
}

__global__ void xchg_k(const uint4* __restrict__ src, const long long* peers, long long off, int rank, int rows,
                       int tokens) {
  const long long per = (long long)rows * 128, n = per * 8;
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
    int row = int(i >> 10), c = int(i & 127), dst = (rank + int((i >> 7) & 7)) & 7;
    int t = dst * rows + row;
    uint4 v = t < tokens ? src[(long long)t * 128 + c] : make_uint4(0, 0, 0, 0);
    reinterpret_cast<uint4*>(peers[dst])[off + rank * per + (long long)row * 128 + c] = v;
  }
}

// Barrier over the 8 ranks. `bar` (bytes) locates one counter per sender on every rank.
__global__ void bar_k(const long long* peers, unsigned* epoch, long long bar, int rank) {
  __shared__ unsigned e;
  if (threadIdx.x == 0) e = ++*epoch;
  __syncthreads();
  int t = threadIdx.x;
  if (t < 8) {
    unsigned* r = reinterpret_cast<unsigned*>(peers[t] + bar) + rank;
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(r), "r"(e) : "memory");
    unsigned* l = reinterpret_cast<unsigned*>(peers[rank] + bar) + t;
    unsigned v;
    do {
      asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(l) : "memory");
    } while (int(v - e) < 0);
  }
}

using View = tvm::ffi::TensorView;

struct Kern {
  // x [8, rows, 8192] -> out [rows, 8192]. mode 0 served, 1 exact path only, 2 round-half-up control.
  static void sum(const View x, const View out, const View list, int64_t mode) {
    using namespace host;
    auto dev = SymbolicDevice{};
    dev.set_options<kDLGPU>();
    auto m = SymbolicSize{"rows"};
    TensorMatcher({8, m, 8192}).with_dtype<bf16_t>().with_device(dev).ensure_alignment(16).verify(x);
    TensorMatcher({m, 8192}).with_dtype<bf16_t>().with_device(dev).ensure_alignment(16).verify(out);
    int n = int(m.unwrap()) * 2048;
    if (n == 0) return;
    auto X = static_cast<const uint2*>(x.data_ptr());
    auto O = static_cast<uint2*>(out.data_ptr());
    auto L = static_cast<int*>(list.data_ptr());
    DLDevice d = dev.unwrap();
    int grid = (n + 255) / 256;
    if (mode == 0) {
      RuntimeCheck(list.numel() >= n + 2, "ergo_sp_owner: queue too small");
      LaunchKernel(grid, 256, d)(fast_k, X, (long long)n, O, n, L);
      LaunchKernel(152, 128, d)(fix_k, X, (long long)n, O, L);
    } else if (mode == 1) LaunchKernel(grid, 256, d)(exact_k<false>, X, (long long)n, O, n);
    else if (mode == 2) LaunchKernel(grid, 256, d)(exact_k<true>, X, (long long)n, O, n);
    else RuntimeCheck(false, "ergo_sp_owner: bad mode");
  }

  // Each peer's buffer holds two halves of `half` 16-byte vectors followed by the barrier counters.
  static void xchg(const View src, const View peers, const View epoch, int64_t half, int64_t slot, int64_t rank,
                   int64_t rows, int64_t guard) {
    using namespace host;
    auto dev = SymbolicDevice{};
    dev.set_options<kDLGPU>();
    auto m = SymbolicSize{"tokens"};
    TensorMatcher({m, 1024}).with_dtype<bf16_t>().with_device(dev).ensure_alignment(16).verify(src);
    TensorMatcher({8}).with_dtype<int64_t>().with_device(dev).verify(peers);
    TensorMatcher({1}).with_dtype<int32_t>().with_device(dev).verify(epoch);
    int t = int(m.unwrap());
    RuntimeCheck(rows * 8 >= t && (rows - 1) * 8 < t && rows * 1024 <= half, "ergo_sp_owner: bad rows");
    auto P = static_cast<const long long*>(peers.data_ptr());
    auto E = static_cast<unsigned*>(epoch.data_ptr());
    DLDevice d = dev.unwrap();
    if (guard) LaunchKernel(1, 32, d)(bar_k, P, E, (long long)half * 32, int(rank));
    LaunchKernel(304, 256, d)(xchg_k, static_cast<const uint4*>(src.data_ptr()), P, (long long)(slot * half),
                              int(rank), int(rows), t);
    LaunchKernel(1, 32, d)(bar_k, P, E, (long long)half * 32, int(rank));
  }
};

}  // namespace sglang::ergo_sp_owner
