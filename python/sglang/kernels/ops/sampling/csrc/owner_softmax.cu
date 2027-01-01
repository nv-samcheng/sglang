// SPDX-License-Identifier: Apache-2.0
// Select the original FlashInfer 0.7.7 kernel for the logical row count,
// then submit only this rank's rows. All reductions stay inside one cluster.
#include "cake_blackwell_softmax.cu"

int64_t rank_softmax(TensorView logits, TensorView output,
                     TensorView temperature, int64_t logical_rows, bool pdl) {
  CHECK_INPUT(logits);
  CHECK_INPUT(temperature);
  CHECK_INPUT(output);
  CHECK_DIM(2, logits);
  CHECK_DIM(2, output);
  CHECK_DIM(1, temperature);
  CHECK_INPUT_TYPE(logits, dl_float32);
  CHECK_INPUT_TYPE(temperature, dl_float32);
  CHECK_INPUT_TYPE(output, dl_float32);
  CHECK_DEVICE(output, logits);
  CHECK_DEVICE(temperature, logits);
  CHECK_SHAPE(output, logits);
  TVM_FFI_ICHECK_NE(output.data_ptr(), logits.data_ptr());
  TVM_FFI_ICHECK_GT(logits.size(0), 0);
  TVM_FFI_ICHECK_LE(logits.size(0), logical_rows);
  TVM_FFI_ICHECK_LE(logical_rows, 1024);
  TVM_FFI_ICHECK_EQ(logits.size(1), 262144);
  TVM_FFI_ICHECK_EQ(logits.size(0), temperature.size(0));
  float* x = static_cast<float*>(logits.data_ptr());
  float* out = static_cast<float*>(output.data_ptr());
  float* temp = static_cast<float*>(temperature.data_ptr());
  TVM_FFI_ICHECK(buffers_aligned(x, out));
  int device = logits.device().device_id;
  ffi::CUDADeviceGuard guard(device);
  int rows = static_cast<int>(logits.size(0));
  int vocab = static_cast<int>(logits.size(1));
  int kind = static_cast<int>(ParameterKind::kPerRow);
  float fallback_temperature = 0.f;
  CachedLaunch launch{};
  TVM_FFI_ICHECK(select_softmax_route(logical_rows, vocab,
                                      ParameterKind::kPerRow,
                                      true) == SoftmaxRoute::kCachedCluster);
  auto status =
      select_cached_launch(static_cast<uint32_t>(logical_rows), vocab,
                           ParameterKind::kPerRow, pdl, device, &launch);
  TVM_FFI_ICHECK(status == cudaSuccess);
  TVM_FFI_ICHECK(launch.kernel != nullptr);
  TVM_FFI_ICHECK_EQ(launch.variant.cluster_ctas, 16);
  TVM_FFI_ICHECK_EQ(launch.variant.max_tiles, 8);
  TVM_FFI_ICHECK_EQ(launch.chunk_elements, 16384);
  int chunk = static_cast<int>(launch.chunk_elements);
  int clusters = rows;
  if (launch.route == SoftmaxRoute::kCachedClusterPersistent) {
    // A persistent cluster can walk several independent rows.
    clusters = std::min(rows, static_cast<int>(launch.clusters));
    if (pdl) kind |= 4;
  } else {
    TVM_FFI_ICHECK(launch.route == SoftmaxRoute::kCachedCluster ||
                   launch.route == SoftmaxRoute::kCachedClusterSharedTiles);
    TVM_FFI_ICHECK_EQ(launch.clusters, static_cast<uint64_t>(logical_rows));
  }
  TVM_FFI_ICHECK_GT(clusters, 0);
  void* args[] = {&x,     &temp,  &out,  &rows,
                  &vocab, &chunk, &kind, &fallback_temperature};
  status = launch_cached_cluster_kernel(
      launch.kernel, launch.variant.cluster_ctas,
      dim3(clusters * launch.variant.cluster_ctas), dim3(kCachedThreads), args,
      launch.dynamic_smem_bytes, pdl, get_stream(logits.device()));
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "rank_softmax: " << cudaGetErrorString(status);
  return static_cast<int64_t>(launch.route);
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(rank_softmax, rank_softmax);
