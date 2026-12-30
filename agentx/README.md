# GLM-5.3-Flash on GB300

This local release pairs SGLang and SGL NVIDIA Mega on `agentx/glm53-flash-prune32-r1`. Both branches descend from the original unified tips and retain each original profile as an ancestor of its cleaned package. The default package tree is C61. Select a profile before installing or building.

| Profile | Workers | GPUs |
| --- | --- | ---: |
| `c61` | Two TP2 prefill and four TP4 decode | 20 |
| `tp4-c1` | One TP4 | 4 |
| `tp8-c1` | One TP8 | 8 |
| `tp16-c1` | One TP16 | 16 |

## Restore and verify

The release bundles are incremental. Start in a new directory with Git 2.31+ and Python 3.10+ on Linux. Set `RELEASE` to the absolute directory holding `heads.json`, `SHA256SUMS` and both bundles. Set `HISTORY` to the parent of the original local repositories containing the original Git objects through SGLang `ba0ee9717e453548e227e18bad66a081f6663afc` and Mega `698bfc46129d0aac724572ea14ffaba2276363c6`. An offline restore guide is available separately for obtaining those objects.

```bash
set -eu
PYTHON=${PYTHON:-python3.11}
(cd "$RELEASE" && sha256sum --check SHA256SUMS)
branch=agentx/glm53-flash-prune32-r1
for repo in sglang sgl-nvidia-mega
do
    git clone --no-hardlinks --no-checkout "$HISTORY/$repo" "$repo"
    git -C "$repo" bundle verify "$RELEASE/$repo.bundle"
    git -C "$repo" fetch --no-tags "$RELEASE/$repo.bundle" "refs/heads/$branch:refs/heads/$branch"
    git -C "$repo" switch "$branch"
    expected=$("$PYTHON" -c 'import json, sys
print(json.load(open(sys.argv[1]))[sys.argv[2]]["commit"])' "$RELEASE/heads.json" "$repo")
    test "$(git -C "$repo" rev-parse HEAD)" = "$expected"
done
"$PYTHON" -B sglang/agentx/prepare.py --mega sgl-nvidia-mega --verify
"$PYTHON" -B sglang/agentx/prepare.py --mega sgl-nvidia-mega tp16-c1 --output ready/tp16-c1
```

Replace `tp16-c1` in both arguments for other profiles. Always use a new output directory. The exporter reads committed package sources and the matching manifests in the two working trees. It applies the C61 → TP4 → TP8 → TP16 differences through a temporary Git index, checking the intermediate tree IDs and patch hashes. Each `commit` and `tree` in the emitted `profile.json` identifies the cleaned package. The corresponding `baseline_commit` and `baseline_tree` identify the original package.

Install the two packages **from the same export** into the original runtime image. The Dockerfile Mega pins do not select this pair. Start fresh workers with isolated build and JIT caches per revision and profile. Verify the imported package paths and effective flags on every worker. TP8 and TP16 share a preset with explicit benchmark overrides. Keep the benchmark overrides, including those for draft MoE and indexer projection. Timed and native launches have different settings. Remove all simulated acceptance controls for native evaluation. Source verification alone establishes neither accuracy nor performance.

## Compatibility limits

These branches target the four original deployments. Leave retired controls unset. Some settings selected valid alternatives in the original packages. Use both original unified repositories for those experiments. Most retired settings are ignored. The explicit errors below protect dispatch choices that would otherwise change silently.

### SGLang

The H53 diagnostic used to serve stock metadata while checking the kernel in shadow buffers. Importing H53 now rejects `SGLANG_OPT_DSA_STAGE_METADATA_KERNEL_CHECK` values of 1, true, yes or on after trimming and case folding. The shared verify-table guard still reads `CHECK = False`. The H53 stage kernel, calibration, destination lifetimes, top-k plan refresh and stock fallback remain.

The following suffixes share the `SGLANG_OPT_` prefix. Their experimental paths were removed.

| Area | Retired suffixes |
| --- | --- |
| DSA | `DSA_FMHA_ONE_ROW_SMS`, `DSA_DRAFT_PAD_PAGE_TABLE_REUSE`, `DSA_STAGE_METADATA_KERNEL_DIAG`, `DSA_DRAFT_EXTEND_EARLY_TOPK_METADATA`, `DSA_DRAFT_EXTEND_EARLY_TOPK_METADATA_CHECK` |
| DSA ordering | `DSA_INDEXER_K_CHAIN_AFTER_FUSED_A`, `DSA_INDEXER_FUSED_K_GATE_GEMM_STAGES`, `DSA_TOPK_METADATA_ONCE_PER_FORWARD`, `MLA_FUSED_A_SPLITK_STAGES` |
| Graphs and diagnostics | `GRAPH_CAPTURE_SMALL_COPY`, `SPEC_VERIFY_META_FOLD`, `SPEC_DRAFT_EXTEND_FUSED_ROW_COPY`, `SPEC_ACCEPT_GLUE_PDL`, `SPEC_VERIFY_EVENT_FORK`, `SPEC_STEP_GRAPH_STAMPS`, `SPEC_DECODE_TRACE`, `SPEC_DRAFT_GLUE_CHECK` |
| Communication and KDA | `SYMM_MEM_ALL_GATHER_MIN_BLOCKS`, `KDA_VERIFY_FUSED_ONORM` |

The prefill ladder controlled by `SGLANG_SERVING_WARMUP_PREFILL` and its startup request hook were retired. The ladder previously ran by default on workers that performed prefill and enabled serving warmup. The original deployment enables serving warmup only for C61 decode. Decode warmup, its flush retries and the separate mHC prewarm remain.

The H89 indexer keeps both MR8 and MR16 after removal of two unused device helpers. The public sparse MLA selector retains both 32-wide and 64-wide MUV kernels and the MVC fallback. Private CM and UV exports, a standalone merge variant, the H117 v1 occupancy probe, H98's unused flush wrapper, the H143 and H146 synthetic timing kernels and several unused CUDA helpers were retired. H145 retains all ten self-test candidates and rejects private nonzero norm orders. The internal `try_small_copy` helper now takes two arguments. The H79 A/B list override and H137 ordinary and disaggregated replay paths remain available. The upstream-only manual AgentX image workflow was removed.

### Mega

MoE initialization rejects a nonblank `SGLANG_NVIDIA_MEGA_MOE_UNION_DUMP` path, even `0`. It also rejects enabled `SGLANG_NVIDIA_MEGA_MOE_UNION_STATS` (1, true, yes or on) and `SGLANG_NVIDIA_MEGAKERNEL_ROUTER_FUSED_CHECK` (1). These diagnostics previously changed route selection.

The following suffixes share the `SGLANG_NVIDIA_MEGA_` prefix. Their tuning parameters have also been retired.

| Area | Retired suffixes |
| --- | --- |
| State and projection | `KDA_EARLY_HANDBACK`, `GEMM_PLAN_TP2_SHAPES`, `EH_PROJ_TP8_ROW_PARALLEL` |
| Preload and prefetch | `PRELOAD_GEMV`, `IDXK_L2PF`, `TOPK_CODE_L2_PREFETCH` |
| MoE and shared experts | `MOE_FIRST_CALL_WARM`, `SE_MODE`, `SE_EARLY_MAX_M` |

The persistent KDA diagnostics with prefix `SGLANG_NVIDIA_MEGAKERNEL_KDA_PERSIST_` and suffixes `CHECK`, `GRAPH_CHECK` and `BITWISE_CHECK` were retired. The persistent KDA loader rejects `DYNT`, `SEARLY`, `SL2PF`, `PAIR` and `LON`, including `NAME=value` spellings even when the value is zero. The private `pair_grid` helper has also been removed. The unused H54 per-device router factory and attributes helper were removed. Shared experts retain the default alternate stream order. The fused router requires fast top-k. The Python loader rejects `fast_topk=False` and direct CUDA builds reject `RR_FAST_TOPK=0`. Both repositories remove H53 check reporting and H88 graph stamps. Keep the original KDA state transfer, router build checks, C61 QuantRoute and GateQuant12, Q6/H109, L2 weight prefetch, TP8 replicated FlashInfer EH projection and H137 ring and PD settings.
