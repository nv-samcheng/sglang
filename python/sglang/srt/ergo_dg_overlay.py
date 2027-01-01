# SPDX-License-Identifier: Apache-2.0
"""Opt-in tuned DeepGEMM MegaMoE header for Ergo TP8 decode
(SGLANG_OPT_ERGO_MEGA_MOE_DG_TUNE).

The first import of ``deep_gemm`` in a process loads a private copy of the
installed package whose MegaMoE JIT header carries three measured policies for
the EP8 kernel with 256 or 320 physical experts, broadcast or rank-local output:

* mailbox dispatch, 16-row tiles: 112/40/176 registers, weights and weight
  scales evicted first;
* mailbox dispatch, 64-row tiles: the same registers, input scales evicted last;
* 17 to 96 rows per rank, 64-row tiles: eight-chunk combine behind the original
  grid barrier, with the same registers and input-scale hint.

With rank-local output the mailbox kernels keep the original grid barrier too.

No arithmetic changes. Other launches keep the stock kernel. Standard library
only: ``sglang/__init__.py`` installs the hook before torch is imported.
"""

import hashlib
import importlib.machinery
import importlib.util
import os
import shutil
import sys
import tempfile
from pathlib import Path

HEADER = Path("include/deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh")
STOCK_SHA256 = "c4da0235ef0ccb52b68a1560cb0ddc2a6ed9b30510a8f99d614740c0bf85863e"
# Rows per rank through which the tuned header takes the small-M flags.
MAX_ROWS = 96
_CACHE_TAG = "ergo-tune-"

_GUARD = """    // SGLANG_OPT_ERGO_MEGA_MOE_DG_TUNE: Ergo TP8 decode policies.
    constexpr bool kErgoModel =
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1000 || __CUDA_ARCH__ == 1030)
        kUseReLU2 and kUseSimtPull and
        kMmaKind == MmaKind::MXFP8FP4 and kPerExpertPostNormWeight and
        not kUseFp8Combine and not kUseXScales and kNumTopk == 8 and
        (kNumExperts == 256 or kNumExperts == 320) and kNumSharedExperts == 0 and kHidden == 8192 and
        kIntermediateHidden == 4096 and kNumMaxTokensPerRank == 3840 and kNumRanks == 8;
#else
        false;
#endif
    // Rank-local launches may leave SMs free for work beside MegaMoE.
    constexpr bool kErgoShape = kErgoModel and (kNumSMs == 150 or (not kBroadcastY and kNumSMs >= 112 and kNumSMs <= 150)) and
        kNumDispatchThreads == 128 and kNumNonEpilogueThreads == 128 and
        kNumEpilogueThreads == 256 and (BLOCK_M == 16 or BLOCK_M == 64) and
        BLOCK_N == 128 and BLOCK_K == 128;
    // Row-sharded verify looks for this name before it passes small-M flags to rank-local launches.
    constexpr bool kErgoTP8Local = not kBroadcastY;
    constexpr bool kErgoMailbox = kErgoShape and (kBroadcastY or kErgoTP8Local) and kSmallMFlags == 19u;
    constexpr bool kErgoGrid = kErgoShape and (kBroadcastY or kErgoTP8Local) and kSmallMFlags == 3u and BLOCK_M == 64;
    // With mask 19 these flags only arise past the mailbox's 16 rows, where stock runs without them.
    constexpr bool kErgoPlain = kErgoModel and kSmallMFlags == 3u and not kErgoGrid;
    constexpr bool kErgoTP8 = kErgoMailbox or kErgoGrid;
    using ErgoHint = cute::TMA::CacheHintSm100;
    constexpr uint64_t kErgoWeight = static_cast<uint64_t>(
        kErgoTP8 and BLOCK_M == 16 ? ErgoHint::EVICT_FIRST : ErgoHint::EVICT_NORMAL);
    constexpr uint64_t kErgoInputScale = static_cast<uint64_t>(
        kErgoTP8 and BLOCK_M == 64 ? ErgoHint::EVICT_LAST : ErgoHint::EVICT_NORMAL);
"""

_state = {"root": None, "sha256": None, "error": None}


def _once(code: str, old: str, new: str) -> str:
    if code.count(old) != 1:
        raise ValueError(f"DeepGEMM header anchor not unique: {old!r}")
    return code.replace(old, new)


def tune_header(original: bytes) -> bytes:
    if hashlib.sha256(original).hexdigest() != STOCK_SHA256:
        raise ValueError(
            "SGLANG_OPT_ERGO_MEGA_MOE_DG_TUNE needs the stock Ergo DeepGEMM 0.2.9 "
            f"MegaMoE header {STOCK_SHA256[:12]}"
        )
    code = original.decode()
    start = code.index("    constexpr uint32_t kNumDispatchRegisters =")
    end = code.index("    DG_STATIC_ASSERT(kNumDispatchRegisters", start)
    budgets = code[start:end]
    for group, nregs in (("Dispatch", 112), ("Epilogue", 176)):
        key = f"kNum{group}Registers = "
        budgets = _once(budgets, key, key + f"kErgoTP8 ? {nregs} :\n        ")
    # Keep stock line numbers so untouched kernels compile to the same bytes.
    code = (
        code[:start] + budgets + f"#line {code[:end].count(chr(10)) + 1}\n" + code[end:]
    )
    combine = "    constexpr bool kSmallMCombine = (kSmallMFlags & 1u) != 0;"
    sync = "    constexpr bool kSmallMLastArriver = (kSmallMFlags & 2u) != 0;"
    line = code[: code.index(combine)].count("\n") + 1
    code = _once(
        code,
        combine + "\n" + sync,
        _GUARD
        + f"#line {line}\n"
        + combine[:-1]
        + " and not kErgoPlain;\n"
        + sync[:-1]
        + " and not kErgoGrid and not kErgoPlain and not (kErgoMailbox and kErgoTP8Local);",
    )
    # The last call of each kind loads the routed experts' tiles.
    for call, args in (
        (
            "tma::copy_nd<BLOCK_K_BYTES, LOAD_BLOCK_N, kSwizzleBMode, b_dtype_t, 4>",
            "kErgoWeight",
        ),
        ("tma::copy<BLOCK_N, 1, 0>", "uint32_t, false, kErgoWeight"),
        ("tma::copy<SF_BLOCK_M, 1, 0>", "uint32_t, false, kErgoInputScale"),
    ):
        pos = code.rindex(call + "(")
        code = code[:pos] + code[pos:].replace(call, call[:-1] + ", " + args + ">", 1)
    return code.encode()


def materialize(source: Path, cache: Path) -> tuple[Path, str]:
    """(directory holding the tuned ``deep_gemm`` copy, tuned header digest)."""
    tuned = tune_header((source / HEADER).read_bytes())
    digest = hashlib.sha256(tuned).hexdigest()
    lib = source / "_C.so"
    stamp = f"{source.resolve()}:{lib.stat().st_size}:{lib.stat().st_mtime_ns}"
    key = hashlib.sha256((digest + stamp).encode()).hexdigest()[:16]
    root = cache / "ergo_dg" / key
    target = root / "deep_gemm"
    if not (target / HEADER).is_file():
        root.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix=key + ".", dir=root.parent))
        try:
            shutil.copytree(
                source, tmp / "deep_gemm", ignore=shutil.ignore_patterns("__pycache__")
            )
            header = tmp / "deep_gemm" / HEADER
            header.parent.chmod(header.parent.stat().st_mode | 0o700)
            header.unlink()
            header.write_bytes(tuned)
            try:
                os.rename(tmp, root)
            except OSError:
                if not (target / HEADER).is_file():
                    raise
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    if hashlib.sha256((target / HEADER).read_bytes()).hexdigest() != digest:
        raise ValueError(f"Tuned DeepGEMM header mismatch in {target}")
    return root, digest


def _isolate_jit_cache(digest: str) -> None:
    from sglang.srt.environ import envs

    base = envs.SGLANG_DG_CACHE_DIR.get()
    tag = _CACHE_TAG + digest[:12]
    if os.path.basename(base) != tag:
        base = os.path.join(base, tag)
    envs.SGLANG_DG_CACHE_DIR.set(base)
    os.environ["DG_JIT_CACHE_DIR"] = base


class _Finder:
    def find_spec(self, fullname, path=None, target=None):
        if fullname != "deep_gemm" or path is not None:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, sys.path)
        if spec is None or not spec.submodule_search_locations:
            return None
        try:
            from sglang.srt.environ import envs

            cache = Path(os.path.expanduser(envs.SGLANG_CACHE_DIR.get())).resolve()
            source = Path(next(iter(spec.submodule_search_locations)))
            root, digest = materialize(source, cache)
            _isolate_jit_cache(digest)
        except Exception as exc:  # reported by require() where MegaMoE starts
            _state["error"] = f"{type(exc).__name__}: {exc}"
            return None
        _state.update(root=root, sha256=digest, error=None)
        pkg = root / "deep_gemm"
        return importlib.util.spec_from_file_location(
            fullname, pkg / "__init__.py", submodule_search_locations=[str(pkg)]
        )


def install() -> None:
    if "deep_gemm" in sys.modules:
        _state["error"] = "deep_gemm was imported before sglang"
    elif not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())


def require(deep_gemm) -> str:
    """Digest of the tuned header the loaded ``deep_gemm`` compiles from."""
    root = _state["root"]
    loaded = Path(deep_gemm.__file__).resolve().parent
    if root is None or loaded != (root / "deep_gemm").resolve():
        raise RuntimeError(
            "SGLANG_OPT_ERGO_MEGA_MOE_DG_TUNE is set but deep_gemm was loaded from "
            f"{loaded}: {_state['error'] or 'overlay hook not installed'}"
        )
    return _state["sha256"]
