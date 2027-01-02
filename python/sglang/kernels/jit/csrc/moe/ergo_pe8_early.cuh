// SPDX-License-Identifier: Apache-2.0
// The shared expert's push, moved into the eight-row producer (SGLANG_OPT_ERGO_PE8_EARLY_SHARED).
// Included inside namespace ergo_persistent of ergo_persistent_experts_front.cuh.
//
// Warp 2 of each of the first 16 T CTAs is idle until the CTA's FC1 MMAs end. It pushes 64 vectors of this rank's
// shared partial into the push plane, behind the 8 rows the consumer uses for the routed half.

namespace early {
namespace dp = ::sglang::device::distributed::push;
using Vec = ::sglang::device::distributed::VecStorage<bf16_t>;
constexpr uint32_t kRowVecs = kHidden / 8;
constexpr uint32_t kBase = kTok * kRowVecs;  // first vector of the shared half in a push slot
constexpr int kPerRow = 16;                  // CTAs per row, two 32-vector groups each

__device__ __forceinline__ void push(Params const& p) {
  int const cta = blockIdx.x;
  if (cta >= p.T * kPerRow) return;
  int const lane = threadIdx.x & 31;
  uint32_t const vid = cta * 64 + lane;
  const auto epoch = ::sglang::device::distributed::PushEpoch<8>{p.ws};
  const auto port = dp::MulticastPushPort<bf16_t>{p.ws.mc_workspace, epoch.slot_offset(p.rank)};
  Vec a, b;
  a.load(p.earlyIn, vid);
  b.load(p.earlyIn, vid + 32);
  port.store(kBase + vid, a);
  port.store(kBase + vid + 32, b);
}
}  // namespace early
