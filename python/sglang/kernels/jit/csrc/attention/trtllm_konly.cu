// SPDX-License-Identifier: Apache-2.0

#include <flashinfer/trtllm/common.h>
#include <flashinfer/trtllm/fmha/decoder_impl_common.h>
#include <flashinfer/trtllm/fmha/fmhaRunnerParams.h>

#include <flashInferMetaInfo.h>

namespace sglang {
// A distinct template argument delegates all common fields to FlashInfer.
struct StockFmhaMeta : tensorrt_llm::kernels::TllmGenFmhaKernelMetaInfo {};
}  // namespace sglang

template <>
inline KernelParams KernelParams::setKernelParams(
    const TllmGenFmhaRunnerParams& options,
    const tensorrt_llm::kernels::TllmGenFmhaKernelMetaInfo& meta,
    int32_t max_ctas_q,
    int32_t max_ctas_kv,
    int32_t total_ctas) {
  auto params = setKernelParams(options, sglang::StockFmhaMeta{meta}, max_ctas_q, max_ctas_kv, total_ctas);
  if (!meta.mEnablesBf16QFp8KvKOnlyTransform) {
    return params;
  }

  // Only K is widened. The second MMA consumes V in swizzled E4M3, so the
  // two operands cannot share the reshaped, unswizzled descriptor geometry.
  FLASHINFER_CHECK(
      isPagedKv(options.mQkvLayout) && meta.mDataTypeK == DATA_TYPE_E4M3 && meta.mDataTypeV == DATA_TYPE_E4M3,
      "K-only FMHA requires paged E4M3 keys and values");
  const int32_t width = std::min(128, std::max(options.mHeadDimQk, options.mHeadDimV));
  const int32_t rows = std::min(options.mNumTokensPerPage, meta.mTileSizeKv);
  auto descriptor = [&](bool key) {
    auto [shape, stride] = makeTmaShapeStrideKv(options, params, DATA_TYPE_E4M3, key, false, 1);
    std::vector<uint32_t> tile(shape.size(), 1);
    tile[0] = width;
    tile[1] = rows;
    return buildNdTmaDescriptor(
        options, DATA_TYPE_E4M3, shape, stride, tile, const_cast<void*>(key ? options.kPtr : options.vPtr), !key);
  };
  if (params.mReshapeFactorKv != 1) {
    params.mReshapeFactorKv = 1;
    params.tmaK_ = descriptor(true);
  }
  params.tmaV_ = descriptor(false);
  return params;
}

// Instantiate the pinned launcher's host dispatch with this specialization.
#include <trtllm_fmha_kernel_launcher.cu>
