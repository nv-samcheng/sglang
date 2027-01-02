# Amazon Ergo on GB300

Use the three sibling checkouts specified in the matching InferenceX release.
For a source installation follow the [receiver guide](https://github.com/nv-samcheng/InferenceX/blob/agentx/ergo-fp4-gb300-source-handoff-0102/inferencex-e2e/docs/ergo-gb300.md).
The SGLang wheel version is `1.0.0.dev0+ergo.2`. The matching mega package
`0.1.0.dev0+ergo.2` takes the KV split budget as a per-call argument. The
target keeps K-only FP8 attention and the draft uses the upstream BF16
kernel. Neither path changes the installed FlashInfer functions. The
optional serving build below does not provision native evaluation tools.

The kernel checkout for this image is nv-samcheng/sgl-nvidia-mega at
`649d6a7dc30f1a6ecdb099b2e80e86ba31065710`. Run this from the parent directory
on a native Arm64 builder with BuildKit and access to the public package indexes,
GitHub and the NVIDIA CUDA image.

```sh
docker buildx build --platform linux/arm64 --build-context mega=./sgl-nvidia-mega --build-context inferencex=./InferenceX -f sglang/docker/Dockerfile.ergo -t ergo-sglang:gb300-ttft16-v2 --load ./sglang
```

The image builds the router and Python extensions from this checkout, both
kernel distributions from the mega context, and a separate Python 3.11
AgentX client from the InferenceX context. For source pins, cluster setup,
launch and benchmark instructions see `inferencex-e2e/docs/ergo-gb300.md` in
the matching InferenceX checkout. Use clean, non-editable installs. The
preinstalled public FlashInfer cubins supply the kernel metadata. Shape-specific
CUDA and CuTe code is JIT compiled by the framework on first use. Allow a
writable default home and CUDA development tools in the runtime image.

## Runtime selection

The standard server command detects GB300 SM103, Amazon-FMR/Ergo MXFP4 and
Amazon-FMR/Ergo-dspark at revision
`dd6ea892381880c614a3b6167efb37ebd6dc781f`. The role and request capacity
select the defaults before Torch or the SGLang environment registry is loaded.
The selector uses only deployment parameters. It does not read benchmark
traffic, client concurrency, time remaining or trace identifiers.

| Server preset | TP / EP | Attention DP | Request cap | DSPARK block | Cache or placement |
| --- | --- | --- | --- | --- | --- |
| single | 8 / 8 | 1 | 1 | 7 | Direct worker |
| pool | 8 / 8 | 1 | 8 | 7 | Two workers sharing a Mooncake store |
| serve | 8 / 8 | 1 | 64 | 8 | HiCache |
| prefill | 8 / 8 | 1 | 64 | 8 | HiCache with remote host memory |
| decode | 16 / 16 | 2 | 128 | 8 | Four memory lenders |

The disaggregated placement requires one contiguous Slurm allocation ordered
as two prefill nodes, four decode nodes and an optional dedicated client.
Ranks inherit the job node list. The server logs its selected preset, validates
installed module locations and versions, and rejects conflicting precision
settings. Full KV uses the existing E4M3 format. SWA and draft KV stay in
BF16, attention uses BF16 queries and the K-only transform, and FP32 head
and strict reduction settings stay enabled. The native tensor-map probe
checks exact V values before serving. A failed probe must stop startup.

Run `python test/test_ergo_presets.py -v` in the matching environment for
the host checks. Before promotion verify each role log, run cold-start GPU
tests and compare target and draft logits, KV tensors, acceptance and quality
with the reference. Passing the host tests does not establish GPU parity or
throughput.
