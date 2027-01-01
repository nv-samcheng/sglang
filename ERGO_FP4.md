# Amazon Ergo FP4 on GB300 NVL72

The runtime includes DSpark verification, TP-sharded experts, attention kernels,
admission control, decode scheduling and disaggregated KV transfer. The AgentX
recipes select these options per worker. Keep the original FP4 target, BF16
draft, activation, accumulation and cache settings.

The eight Ergo DeepGEMM sources in
[docker/ergo/deepgemm/dg-0.2.9/src](docker/ergo/deepgemm/dg-0.2.9/src)
build against the pinned DeepGEMM 0.2.9 checkout. Verify the inputs with
`(cd docker/ergo/deepgemm/dg-0.2.9/src && sha256sum -c ../SHA256SUMS)`.
The Dockerfile packages the base ABI into `/dg`. For reproduction, use the
pinned ARM64 image in InferenceX and build this checkout's wheel offline.
The matching Mega wheel ships the per-role JIT headers.

See the [six AgentX recipes and build commands](https://github.com/nv-samcheng/InferenceX/tree/agentx/ergo-fp4-runtime-review-0101/inferencex-e2e/benchmarks/multi_node/srt-slurm-recipes/ergo/sglang/gb300-fp4/agentx/runtime) for source pins,
GPU accounting, native validation and replay.
