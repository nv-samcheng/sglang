// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Adapted from vllm-project/vllm#79498 csrc/ergo/draft_sampler.cu (through ergo_walk.cuh).
//
// One request's STEPS Markov draws on 8 GPUs in one launch, with the bits of the stock fused step
// (SGLANG_OPT_DSPARK_FUSED_MARKOV_STEP, markov_fused_step.py as Triton 3.9 lowers it on sm_103 for a 256 x 256 tile on
// 8 warps):
//   - each lane holds 8 consecutive columns of a w2 row and sums their products as
//     ((p0 + p2) + (p4 + p6)) + ((p1 + p3) + (p5 + p7)); the lanes then add by xor 16, 8, 4, 2, 1;
//   - the noise is Triton's instruction sequence for log(-log1p(-(u + 0.5) * 2^-32));
//   - the key is div.full(logit, temperature) - noise; NaN wins, then the largest key, then the lowest token.
// The caller compares this kernel with the stock steps at startup.
//
// Exchange as in ergo_walk.cuh: warp -> cluster (st.async to CTA 0) -> all GPUs (multicast, one tagged 64-bit word
// per cluster). All GPUs must run the kernel for the same steps. The launch is cooperative.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__

namespace sglang::ergo_walk_exact {

constexpr int CTAS = 128, CLUSTER = 4, CLUSTERS = CTAS / CLUSTER;
constexpr int WARPS = 8, LANES = 32;
constexpr int THREADS = WARPS * LANES;
constexpr int GPUS = 8;
constexpr int RANK = 256;
constexpr int SHARD = 32768;
constexpr int WORDS = GPUS * CLUSTERS;
static_assert(CLUSTER * WARPS == LANES && RANK == 8 * LANES && SHARD == CTAS * THREADS);

constexpr int TOKEN_BITS = 18, TAG_SHIFT = TOKEN_BITS + 32;
constexpr uint64_t TOKEN_MASK = (1ull << TOKEN_BITS) - 1;

struct Params {
  const int64_t* anchor;
  const uint4* w1;
  const uint4* w2;
  const __nv_bfloat16* base;  // [STEPS, SHARD]
  __nv_bfloat16* out;         // [STEPS, SHARD]
  const float* temperature;
  int64_t* offset;
  int64_t* calls;
  const uint64_t* box;  // [STEPS, GPUS, CLUSTERS]
  uint64_t* multicast;
  int64_t* tokens;
  uint32_t key0, key1;
  int gpu;
};

DEVI uint32_t shared_address(const void* p) {
  return uint32_t(__cvta_generic_to_shared(p));
}
// Where CTA 0 of the cluster has what this CTA has at p.
DEVI uint32_t mapa_leader(const void* p) {
  uint32_t v;
  asm("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(v) : "r"(shared_address(p)));
  return v;
}
DEVI void st_async(uint32_t p, uint64_t v, uint32_t mbar) {
  asm volatile(
      "st.async.shared::cluster.mbarrier::complete_tx::bytes.u64 [%0], %1, "
      "[%2];"
      :
      : "r"(p), "l"(v), "r"(mbar)
      : "memory");
}
DEVI void mbarrier_init(uint64_t* mbar, int arrivals) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
               :
               : "r"(shared_address(mbar)), "r"(arrivals)
               : "memory");
}
DEVI void mbarrier_arrive_expect_tx(uint64_t* mbar, int bytes) {
  asm volatile(
      "mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;"
      :
      : "r"(shared_address(mbar)), "r"(bytes)
      : "memory");
}
DEVI void mbarrier_wait(const uint64_t* mbar, int parity) {
  asm volatile(
      "{ .reg .pred done; WAIT_%=:"
      " mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 done, [%0], %1;"
      " @!done bra WAIT_%=; }"
      :
      : "r"(shared_address(mbar)), "r"(parity)
      : "memory");
}
// Two words per load, for half the loads per poll. The box is in this GPU's
// memory, so GPU scope sees what the others store there.
DEVI void ld_relaxed_gpu(const uint64_t* p, uint64_t& a, uint64_t& b) {
  asm volatile("ld.relaxed.gpu.global.L1::no_allocate.v2.u64 {%0, %1}, [%2];"
               : "=l"(a), "=l"(b)
               : "l"(p)
               : "memory");
}
DEVI void multimem_st_relaxed_sys(uint64_t* p, uint64_t v) {
  asm volatile("multimem.st.relaxed.sys.global.b64 [%0], %1;"
               :
               : "l"(p), "l"(v)
               : "memory");
}
// True on one lane of the warp.
DEVI bool elect_one() {
  int elected;
  asm("{ .reg .pred p; elect.sync _|p, 0xffffffff; "
      "selp.b32 %0, 1, 0, p; }"
      : "=r"(elected));
  return elected;
}

DEVI uint64_t warp_max(uint64_t v) {
#pragma unroll
  for (int m = 16; m; m >>= 1) v = max(v, __shfl_xor_sync(0xffffffff, v, m));
  return v;
}

// Order of the FP32 keys as unsigned integers. Adding 0 makes -0 tie with +0;
// NaN ranks above +inf, as the stock selection prefers NaN.
DEVI uint64_t key_order(float key) {
  const uint32_t bits = __float_as_uint(key + 0.f);
  if (key != key) return 0xffffffffu;
  return bits >> 31 ? ~bits : bits | 0x80000000u;
}
DEVI float div_full(float a, float b) {
  float v;
  asm("div.full.f32 %0, %1, %2;" : "=f"(v) : "f"(a), "f"(b));
  return v;
}
// tl.philox(key, c0, c1, c2, c3, 10)
DEVI uint4 philox(uint32_t k0, uint32_t k1, uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3) {
#pragma unroll
  for (int i = 0; i < 10; i++) {
    const uint32_t a = c0, b = c2;
    c0 = __umulhi(0xCD9E8D57u, b) ^ c1 ^ k0;
    c1 = 0xCD9E8D57u * b;
    c2 = __umulhi(0xD2511F53u, a) ^ c3 ^ k1;
    c3 = 0xD2511F53u * a;
    k0 += 0x9E3779B9u;
    k1 += 0xBB67AE85u;
  }
  return make_uint4(c0, c1, c2, c3);
}
// log(-log1p(-(float(bits) + 0.5) * 2^-32)) in the instructions Triton emits.
DEVI float gumbel(uint32_t bits) {
  float v;
  asm(
      "{\n"
      ".reg .b32 r1333, r1334, r1335, r1336, r1337, r1338, r1339, r1340, r1341, r1342, r1343, r1344, r1345, r1346, r1347, r1348, r1349, r1350, r1351, r1352, r1353, r1354, r1355, r1356, r1357, r1358, r1359, r1360, r1361, r1362, r1363, r1364, r1365, r1366, r1367, r1368, r1369, r1370, r1403, r1404, r1405, r1406, r1407, r1408, r1409, r1410, r1411, r1412, r1413, r1414, r1415, r1416, r1417, r1418, r1419, r1420, r1421, r1422, r1423, r1424, r1425, r1426, r1427, r1428, r1429, r1430, r1798, r1799, r20, r53;\n"
      ".reg .pred p71, p72, p73, p74, p75;\n"
      "mov.b32 r1333, %1;\n"
      "cvt.rn.f32.u32 r1334, r1333;\n"
      "add.f32 r1335, r1334, 0f3F000000;\n"
      "mul.f32 r20, r1335, 0fAF800000;\n"
      "mov.b32 r1336, 0f3F800000;\n"
      "add.rz.ftz.f32 r1337, r20, r1336;\n"
      "add.s32 r1338, r1337, -1061158912;\n"
      "and.b32 r1339, r1338, -8388608;\n"
      "cvt.rn.f32.s32 r1340, r1339;\n"
      "mul.f32 r1341, r1340, 0f34000000;\n"
      "sub.s32 r1342, 1082130432, r1339;\n"
      "mov.b32 r1343, 0fBF800000;\n"
      "mov.b32 r1344, 0f3E800000;\n"
      "fma.rn.ftz.f32 r1345, r1344, r1342, r1343;\n"
      "sub.s32 r1346, r20, r1339;\n"
      "add.f32 r1347, r1345, r1346;\n"
      "mov.b32 r1348, 0f3DD80012;\n"
      "mov.b32 r1349, 0fBD39BF78;\n"
      "fma.rn.ftz.f32 r1350, r1349, r1347, r1348;\n"
      "mov.b32 r1351, 0fBE0778E0;\n"
      "fma.rn.ftz.f32 r1352, r1350, r1347, r1351;\n"
      "mov.b32 r1353, 0f3E146475;\n"
      "fma.rn.ftz.f32 r1354, r1352, r1347, r1353;\n"
      "mov.b32 r1355, 0fBE2A68DD;\n"
      "fma.rn.ftz.f32 r1356, r1354, r1347, r1355;\n"
      "mov.b32 r1357, 0f3E4CAF9E;\n"
      "fma.rn.ftz.f32 r1358, r1356, r1347, r1357;\n"
      "mov.b32 r1359, 0fBE800042;\n"
      "fma.rn.ftz.f32 r1360, r1358, r1347, r1359;\n"
      "mov.b32 r1361, 0f3EAAAAE6;\n"
      "fma.rn.ftz.f32 r1362, r1360, r1347, r1361;\n"
      "mov.b32 r1363, 0fBF000000;\n"
      "fma.rn.ftz.f32 r1364, r1362, r1347, r1363;\n"
      "mul.f32 r1365, r1347, r1364;\n"
      "fma.rn.ftz.f32 r1366, r1365, r1347, r1347;\n"
      "mov.b32 r1367, 0f3F317218;\n"
      "fma.rn.ftz.f32 r1798, r1341, r1367, r1366;\n"
      "setp.lt.u32 p71, r20, -1082130431;\n"
      "mov.b32 r1368, 0f7F800000;\n"
      "@p71 bra L%=_5;\n"
      "fma.rn.ftz.f32 r1798, r20, r1368, r1368;\n"
      "L%=_5: // __nv_log1pf.exit\n"
      "setp.eq.f32 p72, r20, 0f00000000;\n"
      "selp.f32 r1369, 0f80000000, r1798, p72;\n"
      "neg.f32 r1370, r1369;\n"
      "setp.gt.f32 p73, r1369, 0f80800000;\n"
      "mul.f32 r1403, r1369, 0fCB000000;\n"
      "selp.f32 r53, r1403, r1370, p73;\n"
      "selp.f32 r1404, 0fC1B80000, 0f00000000, p73;\n"
      "add.s32 r1405, r53, -1059760811;\n"
      "and.b32 r1406, r1405, -8388608;\n"
      "sub.s32 r1407, r53, r1406;\n"
      "cvt.rn.f32.s32 r1408, r1406;\n"
      "mov.b32 r1409, 0f34000000;\n"
      "fma.rn.ftz.f32 r1410, r1408, r1409, r1404;\n"
      "add.f32 r1411, r1407, 0fBF800000;\n"
      "mov.b32 r1412, 0f3E1039F6;\n"
      "mov.b32 r1413, 0fBE055027;\n"
      "fma.rn.ftz.f32 r1414, r1413, r1411, r1412;\n"
      "mov.b32 r1415, 0fBDF8CDCC;\n"
      "fma.rn.ftz.f32 r1416, r1414, r1411, r1415;\n"
      "mov.b32 r1417, 0f3E0F2955;\n"
      "fma.rn.ftz.f32 r1418, r1416, r1411, r1417;\n"
      "mov.b32 r1419, 0fBE2AD8B9;\n"
      "fma.rn.ftz.f32 r1420, r1418, r1411, r1419;\n"
      "mov.b32 r1421, 0f3E4CED0B;\n"
      "fma.rn.ftz.f32 r1422, r1420, r1411, r1421;\n"
      "mov.b32 r1423, 0fBE7FFF22;\n"
      "fma.rn.ftz.f32 r1424, r1422, r1411, r1423;\n"
      "mov.b32 r1425, 0f3EAAAA78;\n"
      "fma.rn.ftz.f32 r1426, r1424, r1411, r1425;\n"
      "fma.rn.ftz.f32 r1427, r1426, r1411, r1363;\n"
      "mul.f32 r1428, r1411, r1427;\n"
      "fma.rn.ftz.f32 r1429, r1428, r1411, r1411;\n"
      "fma.rn.ftz.f32 r1799, r1410, r1367, r1429;\n"
      "setp.lt.u32 p74, r53, 2139095040;\n"
      "@p74 bra L%=_7;\n"
      "fma.rn.ftz.f32 r1799, r53, r1368, r1368;\n"
      "L%=_7: // __nv_logf.exit\n"
      "setp.eq.f32 p75, r53, 0f00000000;\n"
      "selp.f32 r1430, 0fFF800000, r1799, p75;\n"
      "mov.b32 %0, r1430;\n"
      "}\n"
      : "=f"(v)
      : "r"(bits));
  return v;
}
// FP32(a * b) + c on BF16 operands. The product of two BF16 values is exact in FP32, so with c = -0 this is the
// rounded product, signed zeros included.
DEVI float fma_bf16(uint16_t a, uint16_t b, float c) {
  float v;
  asm("fma.rn.f32.bf16 %0, %1, %2, %3;" : "=f"(v) : "h"(a), "h"(b), "f"(c));
  return v;
}
DEVI float pair_lo(uint32_t a, uint32_t b, uint32_t ea, uint32_t eb) {
  return fma_bf16(uint16_t(a), uint16_t(ea), fma_bf16(uint16_t(b), uint16_t(eb), -0.f));
}
DEVI float pair_hi(uint32_t a, uint32_t b, uint32_t ea, uint32_t eb) {
  return fma_bf16(uint16_t(a >> 16), uint16_t(ea >> 16), fma_bf16(uint16_t(b >> 16), uint16_t(eb >> 16), -0.f));
}
// The lane's 8 products, summed in Triton's order.
DEVI float dot8(const uint4& w, const uint4& e) {
  const float a0 = pair_lo(w.x, w.y, e.x, e.y), a1 = pair_hi(w.x, w.y, e.x, e.y);
  const float b0 = pair_lo(w.z, w.w, e.z, e.w), b1 = pair_hi(w.z, w.w, e.z, e.w);
  return __fadd_rn(__fadd_rn(a0, b0), __fadd_rn(a1, b1));
}

// The noise of the CTA's 256 entries for step t, one quad per thread of the first two warps.
DEVI void fill_noise(const Params& p, float* dst, int t, uint32_t offset) {
  if (threadIdx.x < THREADS / 4) {
    const int q = threadIdx.x;
    const uint4 w = philox(p.key0, p.key1, (p.gpu * SHARD + blockIdx.x * THREADS) / 4 + q, 0, t, offset);
    reinterpret_cast<float4*>(dst)[q] = make_float4(gumbel(w.x), gumbel(w.y), gumbel(w.z), gumbel(w.w));
  }
}

template <int STEPS>
__global__ void __launch_bounds__(THREADS, 1) walk(const __grid_constant__ Params p) {
  __shared__ struct {
    alignas(16) float noise[2][THREADS];
    uint64_t best[LANES];  // CTA 0: of each warp of the cluster
    uint64_t best_full;
  } sm;
  const int lane = threadIdx.x % LANES;
  const int warp = __shfl_sync(0xffffffff, threadIdx.x / LANES, 0);
  const int cta = blockIdx.x, member = cta % CLUSTER;
  const int first = (cta * WARPS + warp) * LANES;
  const bool leader = elect_one();

  uint4 w[LANES];
#pragma unroll
  for (int r = 0; r < LANES; r++) w[r] = (p.w2 + int64_t(first + r) * LANES)[lane];
  const uint32_t leader_best = mapa_leader(&sm.best[member * WARPS + warp]);
  const uint32_t leader_full = mapa_leader(&sm.best_full);
  if (warp == 0 && leader) {
    mbarrier_init(&sm.best_full, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" : : : "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" : : : "memory");
  cudaGridDependencySynchronize();
  asm volatile("barrier.cluster.wait.acquire.aligned;" : : : "memory");

  const int64_t call = *p.calls;
  const uint32_t offset = uint32_t(*p.offset);
  const float temp = *p.temperature;
  const bool sampled = temp != 0.f;
  int64_t token = *p.anchor;
  if (token < 0 || token >= GPUS * SHARD) token = 0;
  uint4 emb = p.w1[token * LANES + lane];
  const int entry = first + lane;
  float base = __bfloat162float(p.base[entry]);
  if (sampled) fill_noise(p, sm.noise[0], 0, offset);
  __syncthreads();
  const uint64_t tag = uint64_t(call + 1) << TAG_SHIFT;

#pragma unroll 1
  for (int t = 0; t < STEPS; t++) {
    // The butterfly over the lanes; each lane keeps half its rows, down to its own.
    float acc[LANES / 2];
    {
      const bool upper = lane & 16;
#pragma unroll
      for (int i = 0; i < 16; i++) {
        const float a = dot8(w[i], emb), b = dot8(w[i + 16], emb);
        acc[i] = __fadd_rn(upper ? b : a, __shfl_xor_sync(0xffffffff, upper ? a : b, 16));
      }
    }
#pragma unroll
    for (int half = 8; half; half >>= 1) {
      const bool upper = lane & half;
#pragma unroll
      for (int i = 0; i < half; i++) {
        const float keep = upper ? acc[i + half] : acc[i];
        const float give = upper ? acc[i] : acc[i + half];
        acc[i] = __fadd_rn(keep, __shfl_xor_sync(0xffffffff, give, half));
      }
    }
    const float bias = __bfloat162float(__float2bfloat16_rn(acc[0]));
    const __nv_bfloat16 stored = __float2bfloat16_rn(__fadd_rn(base, bias));
    p.out[t * SHARD + entry] = stored;
    float key = __bfloat162float(stored);
    if (sampled) key = __fsub_rn(div_full(key, temp), sm.noise[t & 1][warp * LANES + lane]);
    const uint64_t best = warp_max(key_order(key) << TOKEN_BITS | (TOKEN_MASK - (p.gpu * SHARD + entry)));
    if (leader) st_async(leader_best, best, leader_full);
    if (member == 0 && warp == 0) {
      if (leader) mbarrier_arrive_expect_tx(&sm.best_full, sizeof(sm.best));
      mbarrier_wait(&sm.best_full, t & 1);
      const uint64_t word = warp_max(sm.best[lane]);
      if (leader) multimem_st_relaxed_sys(p.multicast + (t * GPUS + p.gpu) * CLUSTERS + cta / CLUSTER, tag | word);
    }
    // While the words travel.
    if (t + 1 < STEPS) {
      base = __bfloat162float(p.base[(t + 1) * SHARD + entry]);
      if (sampled) fill_noise(p, sm.noise[(t + 1) & 1], t + 1, offset);
    }
    const uint64_t* words = p.box + t * WORDS + 2 * lane;
    uint64_t top, stale;
    do {
      stale = top = 0;
#pragma unroll
      for (int i = 0; i < WORDS; i += 2 * LANES) {
        uint64_t a, b;
        ld_relaxed_gpu(words + i, a, b);
        stale |= (a ^ tag) | (b ^ tag);
        top = max(top, max(a, b));
      }
    } while (!__all_sync(0xffffffff, stale >> TAG_SHIFT == 0));
    token = TOKEN_MASK - (warp_max(top) & TOKEN_MASK);
    if (cta == 0 && warp == 0 && leader) p.tokens[t] = token;
    if (t + 1 < STEPS) {
      emb = p.w1[token * LANES + lane];
      if (sampled) __syncthreads();
    }
  }
  // Every CTA has read both counters: the last token depends on words of all CTAs.
  if (cta == 0 && warp == 0 && leader) {
    *p.calls = call + 1;
    *p.offset += 1;
  }
}

// Test entry: the noise of given Philox words.
__global__ void noise_of(const uint32_t* bits, float* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = gumbel(bits[i]);
}
void noise(tvm::ffi::TensorView bits, tvm::ffi::TensorView out) {
  using namespace host;
  const int n = static_cast<int>(bits.numel());
  CHECK_HOST(out.numel() == n && bits.dtype().bits == 32 && out.dtype().bits == 32);
  LaunchKernel((n + 255) / 256, 256, bits.device())(
      noise_of, static_cast<const uint32_t*>(bits.data_ptr()), static_cast<float*>(out.data_ptr()), n);
}

template <int STEPS>
bool fits() {
  cudaLaunchAttribute attr[1] = {};
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = CLUSTER;
  attr[0].val.clusterDim.y = attr[0].val.clusterDim.z = 1;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(CTAS);
  cfg.blockDim = dim3(THREADS);
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  int n = 0;
  if (cudaOccupancyMaxActiveClusters(&n, (const void*)walk<STEPS>, &cfg) != cudaSuccess || n < CLUSTERS) {
    cudaGetLastError();
    return false;
  }
  return true;
}

template <int STEPS>
void run(tvm::ffi::TensorView anchor, tvm::ffi::TensorView w1, tvm::ffi::TensorView w2, tvm::ffi::TensorView base,
         tvm::ffi::TensorView out, tvm::ffi::TensorView temperature, tvm::ffi::TensorView offset,
         tvm::ffi::TensorView calls, tvm::ffi::TensorView box, int64_t multicast, tvm::ffi::TensorView tokens,
         int64_t key, int gpu) {
  using namespace host;
  auto dev = SymbolicDevice{};
  dev.set_options<kDLGPU>();
  TensorMatcher({1, STEPS, SHARD}).with_dtype<bf16_t>().with_device(dev).verify(base).verify(out);
  TensorMatcher({GPUS * SHARD, RANK}).with_dtype<bf16_t>().with_device(dev).ensure_alignment(16).verify(w1);
  TensorMatcher({SHARD, RANK}).with_dtype<bf16_t>().with_device(dev).ensure_alignment(16).verify(w2);
  TensorMatcher({1}).with_dtype<fp32_t>().with_device(dev).verify(temperature);
  TensorMatcher({1}).with_dtype<int64_t>().with_device(dev).verify(anchor).verify(offset).verify(calls);
  TensorMatcher({STEPS, WORDS}).with_dtype<int64_t>().with_device(dev).verify(box);
  TensorMatcher({1, STEPS}).with_dtype<int64_t>().with_device(dev).verify(tokens);
  CHECK_HOST(multicast != 0) << "ergo walk: no multicast";
  const Params p{static_cast<const int64_t*>(anchor.data_ptr()),
                 static_cast<const uint4*>(w1.data_ptr()),
                 static_cast<const uint4*>(w2.data_ptr()),
                 static_cast<const __nv_bfloat16*>(base.data_ptr()),
                 static_cast<__nv_bfloat16*>(out.data_ptr()),
                 static_cast<const float*>(temperature.data_ptr()),
                 static_cast<int64_t*>(offset.data_ptr()),
                 static_cast<int64_t*>(calls.data_ptr()),
                 static_cast<const uint64_t*>(box.data_ptr()),
                 reinterpret_cast<uint64_t*>(multicast),
                 static_cast<int64_t*>(tokens.data_ptr()),
                 static_cast<uint32_t>(key),
                 static_cast<uint32_t>(static_cast<uint64_t>(key) >> 32),
                 gpu};
  LaunchKernel(CTAS, THREADS, dev.unwrap()).config({.use_pdl = true, .cluster_dim = dim3(CLUSTER), .cooperative = true})(
      walk<STEPS>, p);
}

}  // namespace sglang::ergo_walk_exact
#undef DEVI
