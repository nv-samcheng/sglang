/*
 * Copyright (c) 2026 by FlashInfer team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
// SPDX-License-Identifier: Apache-2.0
// Modifications Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// Derived from FlashInfer 0.7.7 (7ac8e6a88583dbb9ca027ba25e1787a8305cfd08)
// include/flashinfer/top_p_renorm_specialized.cuh. The wrapper verifies
// this upstream header at JIT build time. SM103, aligned float4 rows only.
//
// Each CTA processes the same 16384 or 32768 probabilities as the stock
// launch. For config 1 two sums per thread recover the original order of
// all 1024 logical threads, including the FP64 cutoff recheck. For configs
// 3, 7 and 8 the original thread count is unchanged. Mass bounds, exact integer
// target, tie handling, and IEEE renormalisation use the stock rule.
// The fallback covers all exponents on its first pass. Each CTA scans
// its contiguous bin range and shares its subtotal across the cluster.
// A single winning bin replaces a complete histogram read per CTA.
#pragma once

#include <flashinfer/top_p_renorm_specialized.cuh>

namespace sglang::sampling::sm103_radix {
namespace cg = cooperative_groups;
using flashinfer::sampling::top_p_renorm_specialized::BIG_MASS;
using flashinfer::sampling::top_p_renorm_specialized::cand_add;
using flashinfer::sampling::top_p_renorm_specialized::CAP;
using flashinfer::sampling::top_p_renorm_specialized::cl_arrive;
using flashinfer::sampling::top_p_renorm_specialized::cl_wait;
using flashinfer::sampling::top_p_renorm_specialized::exp2i;
using flashinfer::sampling::top_p_renorm_specialized::FIX_SCALE;
using flashinfer::sampling::top_p_renorm_specialized::head_fix;
using flashinfer::sampling::top_p_renorm_specialized::kept_f64;
using flashinfer::sampling::top_p_renorm_specialized::NBINS;
using flashinfer::sampling::top_p_renorm_specialized::radix_keep;
using flashinfer::sampling::top_p_renorm_specialized::row_target;
using flashinfer::sampling::top_p_renorm_specialized::to_fix;
using flashinfer::sampling::top_p_renorm_specialized::u64;
using flashinfer::sampling::top_p_renorm_specialized::warp_sum;

constexpr int NT = 512;
constexpr int V = 262144;
static_assert(NBINS == 2048);

// One fixed bin key implies the same exponent for all members. Because
// scale and scale2 are powers of two, every positive finite bin member's
// integer mass has at least bin_shift() trailing zero bits. The exponent
// for a subnormal is treated like exponent field 1. Clamp the shift only
// to make empty high bins harmless (no occupied bin needs more than 63).
__device__ __forceinline__ unsigned bin_shift(unsigned bits, int q) {
  int exponent = max(1, int(bits >> 23));
  return unsigned(min(63, max(0, exponent - 150 + q)));
}

__device__ __forceinline__ void
include_one(float x, unsigned low, unsigned span, int shift, unsigned mask,
            int q, float scale, float scale2, unsigned *lo, unsigned *hi) {
  const unsigned bits = __float_as_uint(x);
  if (bits - low >= span)
    return;
  const unsigned key = (bits >> shift) & mask;
  const unsigned r = bin_shift(bits, q);
  unsigned units;
  // Multiplying a finite float with strictly positive bin_shift by
  // the two powers of two is exact and yields significand << r.
  // Otherwise, the fixed mass fits exactly into a uint32.
  unsigned significand =
      (bits & 0x7fffffu) | (bits >= 0x800000u ? 0x800000u : 0u);
  units = r > 0 ? significand : __float2uint_rn(x * scale * scale2);

  // Each CTA sees <=32768 x 24-bit significands. 16b + 8b split
  // gives two sums <= 2^31-1, exact in unsigned 32-bit atomics.
  atomicAdd(lo + key, units & 0xffffu);
  atomicAdd(hi + key, units >> 16);
}

template <int C, int UNR, int GROUPS>
__global__ void __launch_bounds__(NT, 2)
    sm103_top_p_radix(const float *__restrict__ probs,
                      const float *__restrict__ top_p,
                      float *__restrict__ out) {
  constexpr int STOCK_NT = NT * GROUPS;
  constexpr int chunk = V / C;
  static_assert((C == 8 || C == 16) && (GROUPS == 1 || GROUPS == 2));
  static_assert(chunk <= 32768 && chunk % (4 * STOCK_NT) == 0 &&
                UNR % GROUPS == 0);
  constexpr int S = NBINS / C; // reduced bins owned by each CTA (fallback)

  __shared__ unsigned lo_mass[NBINS], hi_mass[NBINS];
  __shared__ u64 gmass[3 * S];
  __shared__ float s_cv[CAP]; // this CTA's head entries (value, row index)
  __shared__ int s_ci[CAP];
  __shared__ float s_all[CAP]; // all head entries of the row (gathered)
  __shared__ int s_n;
  __shared__ int s_off[C + 1];
  __shared__ u64 s_wsum[NT / 32];
  __shared__ float s_wmass[STOCK_NT / 32]; // per-warp float32 slice mass
  __shared__ float
      s_rmass; // this CTA's float32 slice mass (read by the cluster)
  __shared__ float s_fmass;    // the row's float32 mass
  __shared__ u64 s_tlo, s_thi; // bounds of the row's target (head paths)
  __shared__ int s_big;        // the row's mass is >= BIG_MASS
  __shared__ int s_amb; // a head prefix sum lies within the target's bounds
  __shared__ int s_best;
  __shared__ u64 s_above, s_bmass;
  __shared__ float s_thr;
  __shared__ u64 s_ksum;
  __shared__ int s_small;
  __shared__ double
      s_dsum[STOCK_NT / 32 + 2]; // float64 kept-mass recheck: warps, CTA, row

  cg::cluster_group cluster = cg::this_cluster();
  const int rank = (int)cluster.block_rank();
  const int row = blockIdx.x / C;
  const int t = threadIdx.x;
  const unsigned lane = t & 31, w = t >> 5;
  const int cstart = rank * chunk;
  constexpr int len = chunk;
  const float *psrc = probs + (long long)row * V + cstart;
  float *odst = out + (long long)row * V + cstart;

  if (t == 0)
    s_n = 0;
  const float tp = top_p[row];
  __syncthreads();

  // single streaming pass: collect head entries, add up the slice and zero the
  // output slice The output is a fresh (uninitialised) buffer: every element is
  // written here, the kept entries are overwritten by the scatter below
  // (ordered by the barriers in between).
  float part_sum[GROUPS] =
      {}; // positive mass (NaN and p <= 0 add 0, as in to_fix)
  {
    const float4 *p4 = reinterpret_cast<const float4 *>(psrc);
    float4 *o4 = reinterpret_cast<float4 *>(odst);
    const int len4 = len >> 2;
    const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int base = 0; base < len4; base += NT * UNR) {
      float4 x[UNR];
#pragma unroll
      for (int u = 0; u < UNR; ++u) {
        const int i = base + u * NT + t;
        if (i < len4) {
          x[u] = __ldg(p4 + i);
          o4[i] = z;
        } else {
          x[u] = z;
        }
      }
#pragma unroll
      for (int u = 0; u < UNR; ++u) {
        const int gi = cstart + 4 * (base + u * NT + t);
        cand_add(x[u].x, gi + 0, &s_n, s_cv, s_ci);
        part_sum[u % GROUPS] += fmaxf(x[u].x, 0.f);
        cand_add(x[u].y, gi + 1, &s_n, s_cv, s_ci);
        part_sum[u % GROUPS] += fmaxf(x[u].y, 0.f);
        cand_add(x[u].z, gi + 2, &s_n, s_cv, s_ci);
        part_sum[u % GROUPS] += fmaxf(x[u].z, 0.f);
        cand_add(x[u].w, gi + 3, &s_n, s_cv, s_ci);
        part_sum[u % GROUPS] += fmaxf(x[u].w, 0.f);
      }
    }
  }
#pragma unroll
  for (int g = 0; g < GROUPS; ++g) {
    float fsum = warp_sum(part_sum[g]);
    if (lane == 0)
      s_wmass[w + g * (NT / 32)] = fsum;
  }
  __syncthreads();
  if (t < 32) {
    const float f = warp_sum((t < STOCK_NT / 32) ? s_wmass[t] : 0.f);
    if (t == 0)
      s_rmass = f;
  }
  cluster.sync();

  // gather the row's head entries (one DSMEM exchange for the counts and slice
  // masses, one for the values) and bound the target
  if (t < 32) {
    int n = (t < C) ? *cluster.map_shared_rank(&s_n, t) : 0;
    // the same values in the same order in every CTA: the row's float32 mass is
    // uniform
    const float f =
        warp_sum((t < C) ? *cluster.map_shared_rank(&s_rmass, t) : 0.f);
    int incl = n;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      int x = __shfl_up_sync(0xffffffffu, incl, off);
      if ((int)lane >= off)
        incl += x;
    }
    if (t < C)
      s_off[t] = incl - n;
    if (t == C - 1)
      s_off[C] = incl;
    const bool heavy = !(f < BIG_MASS); // also an inf entry
    if (t == 0) {
      s_fmass = f;
      s_big = heavy;
    }
    if (t < 2) {
      u64 tg = ~0ULL; // a heavy row never takes the head paths
      if (!heavy) {
        // f is a sum tree of positive terms of height <= per_thread + 15, so it
        // is within (per_thread + 24) * 2^-24 of the exact sum of the entries;
        // to_fix rounds each entry by at most half a unit. M (the fixed-point
        // mass the radix path sums) lies in [mlo - V, mhi + V]; lane 0 bounds
        // the target from below, lane 1 from above.
        constexpr int per_thread = chunk / STOCK_NT;
        const float d = (float)(per_thread + 24) * 5.9604645e-8f;
        const u64 mlo = __float2ull_rd(
            __fmul_rd(__fmul_rd(f, __fsub_rd(1.f, d)), FIX_SCALE));
        const u64 mhi = __float2ull_ru(
            __fmul_ru(__fmul_ru(f, __fadd_ru(1.f, d)), FIX_SCALE));
        tg = row_target(tp, t == 0 ? (mlo > (u64)V ? mlo - (u64)V : 0ULL)
                                   : mhi + (u64)V);
      }
      if (t == 0) {
        s_tlo = tg;
      } else {
        s_thi = tg;
      }
    }
  }
  __syncthreads();
  const int ntot = s_off[C];
  const bool big =
      s_big; // uniform across the cluster, like every decision derived from f
  // The exact target lies in [tlo, thi]: an entry whose prefix sum is below tlo
  // is in the nucleus, one at or above thi is out, one in between makes the row
  // ambiguous on the head path.
  const u64 tlo = s_tlo, thi = s_thi;
  bool fast = !big && ntot <= CAP;
  if (!big && ntot <= 32) {
    // Small head set (serving rows hold 1-4): warp 0 gathers and resolves it
    // with shuffles while the rest of the block waits at the barrier below.
    if (t < 32) {
      float v = 0.f;
      if (t < ntot) {
        int r = 0;
#pragma unroll
        for (int q = 1; q < C; ++q)
          r += (t >= s_off[q]);
        v = *(cluster.map_shared_rank(s_cv, r) + (t - s_off[r]));
        s_all[t] = v;
      }
      if (ntot >= 2) {
        const u64 fv = (t < ntot) ? head_fix(v) : 0ULL;
        u64 wtot = fv, excl = 0;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
          wtot += __shfl_xor_sync(0xffffffffu, wtot, off);
        for (int j = 0; j < ntot; ++j) {
          const float y = __shfl_sync(0xffffffffu, v, j);
          const u64 fy = __shfl_sync(0xffffffffu, fv, j);
          if (y > v || (y == v && j < t))
            excl += fy;
        }
        const int cb =
            (t < ntot && excl < tlo) ? __float_as_int(v) : 0x7fffffff;
        const int bst = __reduce_min_sync(0xffffffffu, cb);
        const float thr = __int_as_float(bst);
        const bool amb =
            __any_sync(0xffffffffu, t < ntot && excl >= tlo && excl < thi);
        u64 ks = (t < ntot && v >= thr) ? fv : 0ULL;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
          ks += __shfl_xor_sync(0xffffffffu, ks, off);
        if (t == 0) {
          s_small = (wtot >= thi && !amb) ? 1 : 0;
          s_thr = thr;
          s_ksum = ks;
        }
      }
    }
  } else if (fast && t < ntot) {
    int r = 0;
#pragma unroll
    for (int q = 1; q < C; ++q)
      r += (t >= s_off[q]);
    s_all[t] = *(cluster.map_shared_rank(s_cv, r) + (t - s_off[r]));
  }
  __syncthreads();
  cl_arrive(); // DSMEM reads of the fast path are done (waited on before any
               // further DSMEM use)

  // One-entry nucleus (the common serving case): every CTA holds the same sole
  // head entry, so its exact fixed-point mass decides without further block
  // reductions or atomics.
  if (!big && ntot == 1 && head_fix(s_all[0]) >= thi) {
    if (s_n == 1 && t == 0) {
      const float x = s_cv[0];
      out[(long long)row * V + s_ci[0]] = x / x;
    }
    cl_wait();
    return;
  }
  if (!big && ntot >= 2 && ntot <= 32 && s_small) {
    const float thr = s_thr;
    const float sumf = __ull2float_rn(s_ksum) * (1.0f / FIX_SCALE);
    const int n = min(s_n, CAP);
    for (int i = t; i < n; i += NT) {
      const float x = s_cv[i];
      if (x >= thr)
        out[(long long)row * V + s_ci[i]] = x / sumf;
    }
    cl_wait();
    return;
  }

  // exact resolve: element e is in the prefix iff (sum of strictly-earlier
  // entries) < target
  u64 tot = 0;
  if (fast && ntot > 32) {
    float v = 0.f;
    u64 excl = 0;
    if (t == 0) {
      s_ksum = 0;
      s_best = 0x7fffffff;
      s_amb = 0;
    }
    __syncthreads();
    if (t < ntot) {
      v = s_all[t];
      for (int j = 0; j < ntot; ++j) {
        const float y = s_all[j];
        const u64 fy = head_fix(y);
        tot += fy;
        if (y > v || (y == v && j < t))
          excl += fy;
      }
      if (excl < tlo) {
        atomicMin(&s_best, __float_as_int(v));
      } else if (excl < thi) {
        s_amb = 1;
      }
    }
    __syncthreads();
    // total mass of the head entries (identical in every thread that computed
    // it; thread 0 always does)
    if (t == 0)
      s_above = tot;
    __syncthreads();
    tot = s_above;
    fast = (ntot > 0) && (tot >= thi) && !s_amb;
    if (fast) {
      // Positive float bit patterns are monotonically ordered, including
      // threshold ties.
      const float thr = __int_as_float(s_best);
      if (t < ntot && v >= thr)
        atomicAdd(&s_ksum, to_fix(v));
      __syncthreads();
      const float sumf = __ull2float_rn(s_ksum) * (1.0f / FIX_SCALE);
      const int n = min(s_n, CAP);
      for (int i = t; i < n; i += NT) {
        const float x = s_cv[i];
        if (x >= thr)
          out[(long long)row * V + s_ci[i]] = x / sumf;
      }
      cl_wait();
      return;
    }
  }
  cl_wait(); // uniform across the cluster: every CTA reached the same decision

  // exact fallback: radix histogram over float bits, reduced through DSMEM
  // Initialize fallback-only storage only for rows that actually need radix
  // selection.
  for (int i = t; i < 3 * S; i += NT)
    gmass[i] = 0;
  cluster.sync();
  u64 above = 0, sumfix = 0;
  int prefix = 0, kshift = 0, kprefix = 0;
  const float4 *sd4 = reinterpret_cast<const float4 *>(psrc);
  const int len4 = len >> 2;
  // The radix path's fixed point is 2^-q per row, q chosen from the row's
  // float32 mass f = 2^e * [1, 2) so that its exact mass lies in [2^58, 2^61)
  // units (below 2^(e+2) allowing for f's rounding): the resolution follows the
  // row's own mass (an entry of at least 2^-35 of it converts exactly, a
  // smaller one to the nearest unit), whatever the row's scale, so a vanishing
  // row (all entries below 2^-57) is selected like any other instead of having
  // zero mass. A row the head paths may resolve (mass < 64) keeps q >= 56,
  // their fixed point, so both paths resolve the same target. An all-zero row
  // (f = 0, ilogbf = INT_MIN) has no mass at any scale. (A row of mass in [8,
  // 64) keeps 2^-56; computing the scale only in the branch below keeps ptxas
  // from spilling more in the streaming loop of the 40-register launch
  // configurations.)
  int q = 56;
  float scale = FIX_SCALE,
        scale2 = 1.f; // 2^q = scale * scale2, each factor a normal float
  if (big || s_fmass < 8.f) {
    const int e = min(max(ilogbf(s_fmass), -149), 185);
    q = 59 - e; // in [-126, 53] for a heavy row, [57, 208] otherwise
    const int q1 = min(q, 127);
    scale = exp2i(q1);
    scale2 = exp2i(q - q1);
  }
  u64 target = 1; // the exact target, set on level 0
  for (int lvl = 0; lvl < 3; ++lvl) {
    // Partition every positive finite value at level zero. Later
    // levels refine the single crossing prefix selected by the cluster.
    const int shift = lvl == 0 ? 20 : (lvl == 1 ? 9 : 0);
    const unsigned low =
        lvl == 0 ? 1u : (unsigned(prefix) << (lvl == 1 ? 20 : 9));
    const unsigned span = lvl == 0 ? 0x7f800000u : 1u << (lvl == 1 ? 20 : 9);
    const unsigned mask = lvl < 2 ? 2047u : 511u;
    const unsigned base = lvl == 0 ? 0u : low;
    for (int i = t; i < NBINS; i += NT) {
      lo_mass[i] = 0;
      hi_mass[i] = 0;
    }
    __syncthreads();
#pragma unroll 4
    for (int i = t; i < len4; i += NT) {
      float4 x = sd4[i];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float value = j == 0 ? x.x : (j == 1 ? x.y : (j == 2 ? x.z : x.w));
        include_one(value, low, span, shift, mask, q, scale, scale2, lo_mass,
                    hi_mass);
      }
    }
    __syncthreads();
    u64 *gm = gmass + lvl * S;
    for (int b = t; b < NBINS; b += NT) {
      const unsigned bits = base | (unsigned(b) << shift);
      const unsigned r = bin_shift(bits, q);
      u64 local = (lo_mass[b] + (u64(hi_mass[b]) << 16)) << r;
      if (local) {
        atomicAdd(cluster.map_shared_rank(gm, b / S) + b % S, local);
      }
    }
    cluster.sync();

    // Each CTA owns S consecutive (ordered) bins. Share only one subtotal
    // per CTA, then fetch the winning bin. No per-CTA reread of NBINS bins.
    static_assert(S <= NT && S % 32 == 0);
    __shared__ u64 subtotal[3];
    __shared__ u64 before[3], selected[3];
    __shared__ int this_bin[3];
    __shared__ int selected_rank;
    __shared__ u64 from_other_ranks, row_sum, goal;

    u64 pm = t < S ? gm[t] : 0;
    u64 suffix = pm;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      u64 next = __shfl_down_sync(0xffffffffu, suffix, off);
      if (lane + off < 32)
        suffix += next;
    }
    if (lane == 0 && t < S)
      s_wsum[w] = suffix;
    __syncthreads();
    u64 total = 0, prior_warps = 0;
#pragma unroll
    for (int j = 0; j < S / 32; ++j) {
      u64 x = s_wsum[j];
      total += x;
      if (j > (int)w)
        prior_warps += x;
    }
    if (t == 0)
      subtotal[lvl] = total;
    cluster.sync();

    if (t < 32) {
      u64 a = (t < C) ? *cluster.map_shared_rank(subtotal + lvl, t) : 0;
      u64 scan = a;
#pragma unroll
      for (int off = 1; off < C; off <<= 1) {
        u64 next = __shfl_down_sync(0xffffffffu, scan, off);
        if (lane + off < C)
          scan += next;
      }
      u64 row = __shfl_sync(0xffffffffu, scan, 0);
      u64 tgt = target;
      if (lvl == 0) {
        tgt = row_target(tp, row);
      }
      unsigned bits = __ballot_sync(0xffffffffu, t < C && above + scan >= tgt);
      // Highest inclusive suffix reaching tgt. Handles empty bins and ties.
      if (t == 0) {
        selected_rank = 31 - __clz(bits);
        row_sum = row;
        goal = tgt;
      }
      if (t == rank)
        from_other_ranks = scan - a;
    }
    __syncthreads();
    const u64 ftot = row_sum;
    target = goal;
    int src = selected_rank;
    u64 upto = above + from_other_ranks + prior_warps + suffix;
    if (t < S && upto >= target && upto - pm < target) {
      before[lvl] = upto - pm;
      selected[lvl] = pm;
      this_bin[lvl] = rank * S + t;
    }
    cluster.sync();
    if (t == 0) {
      if (src >= 0) {
        s_best = *cluster.map_shared_rank(this_bin + lvl, src);
        s_above = *cluster.map_shared_rank(before + lvl, src);
        s_bmass = *cluster.map_shared_rank(selected + lvl, src);
      } else {
        s_best = -1;
      }
    }
    __syncthreads();
    const int best = s_best;

    if (best < 0) {
      kshift = 0;
      kprefix = 0;
      sumfix = above + ftot;
      break;
    }
    above = s_above;
    const int fullprefix =
        lvl == 0 ? best : ((prefix << (lvl == 1 ? 11 : 9)) | best);
    // No count histogram is needed. When twice the smallest fixed
    // mass in the bin strictly exceeds its actual fixed mass, there
    // can be only one contributing entry (and no zero-mass entries).
    const u64 minimum =
        to_fix(__int_as_float(fullprefix << shift), scale, scale2);
    if (lvl == 2 || (s_bmass >> 1) < minimum) {
      kshift = shift;
      kprefix = fullprefix;
      sumfix = above + s_bmass;
      break;
    }
    prefix = fullprefix;
  }

  // Like the stock AIR apply pass, a row whose kept mass is <= 1e-8 is left
  // unnormalised (norm 1.0): an all-zero (or vanishing) row stays as it is
  // instead of becoming 0/0 = NaN or x/0 = inf. The head paths above never get
  // here with such a row (their entries are >= 2^-8). The cutoff 1e-8f is
  // exactly KEEP_CUT units of 2^-56, a multiple of 2^6, so exactly KEEP_CUT *
  // 2^(q - 56) units of 2^-q for q in [50, 90]. A row with q < 50 has a mass of
  // at least 2^9 (kept mass >= its maximum >= 2^9 / V: always normalised), one
  // with q > 90 a mass below 2^-29 (never normalised). sumfix carries up to 1/2
  // unit of rounding per kept entry (at most V of them), so a sum within V
  // units of the cutoff can land on the wrong side of it: such a row re-sums
  // its kept entries in float64 (relative error below V * 2^-53, in a fixed
  // order) and decides on that. A probability row never gets here (its kept
  // mass is at least its maximum,
  // >= 1/V), so the served rows pay one integer comparison.
  constexpr u64 KEEP_CUT = 720575936ULL;
  const u64 cut = (q < 50 || q > 90) ? 0ULL
                  : (q >= 56)        ? (KEEP_CUT << (q - 56))
                                     : (KEEP_CUT >> (56 - q));
  bool normalise = (q < 50) || (q <= 90 && sumfix > cut);
  float sumf = (q <= 90) ? __ull2float_rn(sumfix) * exp2i(-q) : 1.0f;
  // q and sumfix are identical in every CTA of the cluster, so this branch (and
  // its barrier) is uniform.
  if (q >= 50 && q <= 90 &&
      (sumfix > cut ? sumfix - cut : cut - sumfix) < (u64)V) {
#pragma unroll
    for (int g = 0; g < GROUPS; ++g) {
      double part = 0.0;
      for (int i = t + g * NT; i < len4; i += STOCK_NT) {
        const float4 x = sd4[i];
        part += kept_f64(x.x, kshift, kprefix) +
                kept_f64(x.y, kshift, kprefix) +
                kept_f64(x.z, kshift, kprefix) + kept_f64(x.w, kshift, kprefix);
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        part += __shfl_xor_sync(0xffffffffu, part, off);
      if (lane == 0)
        s_dsum[w + g * (NT / 32)] = part;
    }
    __syncthreads();
    if (t == 0) {
      double cta = 0.0;
      for (int ww = 0; ww < STOCK_NT / 32; ++ww)
        cta += s_dsum[ww];
      s_dsum[STOCK_NT / 32] = cta;
    }
    cluster.sync();
    if (t == 0) {
      double row_sum = 0.0; // the same values in the same order in every CTA
      for (int r = 0; r < C; ++r)
        row_sum += *cluster.map_shared_rank(&s_dsum[STOCK_NT / 32], r);
      s_dsum[STOCK_NT / 32 + 1] = row_sum;
    }
    __syncthreads();
    const double row_sum = s_dsum[STOCK_NT / 32 + 1];
    normalise = row_sum > (double)1e-8f;
    sumf = (float)row_sum;
  }
  cl_arrive(); // all DSMEM traffic of this CTA is done
  if (!normalise)
    sumf = 1.0f;
  {
    float4 *o4 = reinterpret_cast<float4 *>(odst);
    for (int i = t; i < len4; i += NT) {
      float4 x = sd4[i], o = make_float4(0.f, 0.f, 0.f, 0.f);
      if (radix_keep(x.x, kshift, kprefix))
        o.x = x.x / sumf;
      if (radix_keep(x.y, kshift, kprefix))
        o.y = x.y / sumf;
      if (radix_keep(x.z, kshift, kprefix))
        o.z = x.z / sumf;
      if (radix_keep(x.w, kshift, kprefix))
        o.w = x.w / sumf;
      o4[i] = o;
    }
  }
  cl_wait(); // keep this CTA's shared memory alive until the cluster is done
             // with it
}

template <int C, int UNR, int GROUPS>
inline cudaError_t launch_rows(const float *probs, const float *top_p,
                               float *out, int B, cudaStream_t stream) {
  auto kernel = sm103_top_p_radix<C, UNR, GROUPS>;
  // Cluster size 16 exceeds the portable limit of 8. Set on every launch (a
  // host-side attribute of the current device, legal during stream capture)
  // rather than memoised once per process, so every device of a multi-GPU
  // process gets it.
  cudaError_t status = cudaFuncSetAttribute(
      kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  if (status != cudaSuccess)
    return status;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(B * C, 1, 1);
  cfg.blockDim = dim3(NT, 1, 1);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = C;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  return cudaLaunchKernelEx(&cfg, kernel, probs, top_p, out);
}

// For this fixed vocabulary FlashInfer 0.7.7 chooses configs 1/3/7/8.
// Match its cluster size, unroll and logical thread assignment in each case.
// B is local. The unsplit row count selects the summation order, even if
// this rank owns a single request. Launch only B clusters.
inline cudaError_t launch(const float *probs, const float *top_p, float *out,
                          int B, int plan_rows, cudaStream_t stream) {
  if (plan_rows <= 9)
    return launch_rows<16, 4, 2>(probs, top_p, out, B, stream);
  if (plan_rows <= 20)
    return launch_rows<16, 8, 1>(probs, top_p, out, B, stream);
  if (plan_rows <= 40)
    return launch_rows<8, 16, 1>(probs, top_p, out, B, stream);
  return launch_rows<8, 8, 1>(probs, top_p, out, B, stream);
}
} // namespace sglang::sampling::sm103_radix
