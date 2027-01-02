"""Host-side checks for the native Ergo launch contract, runnable without a GPU."""

import ast
import os
import re
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1] / "python" / "sglang"
sys.path.insert(0, str(ROOT))
from srt.presets import ergo  # noqa: E402

COMMON = [
    "--model-path",
    "Amazon-FMR/Ergo",
    "--speculative-algorithm",
    "DSPARK",
    "--speculative-draft-model-path",
    "Amazon-FMR/Ergo-dspark",
    "--speculative-draft-model-revision",
    "dd6ea892381880c614a3b6167efb37ebd6dc781f",
    "--dtype=bfloat16",
    "--kv-cache-dtype=fp8_e4m3",
    "--swa-kv-cache-dtype=bf16",
    "--speculative-draft-kv-cache-dtype=bf16",
    "--enable-fp32-lm-head",
]
TP8 = ["--tensor-parallel-size=8", "--expert-parallel-size=8"]
SINGLE = (
    COMMON + TP8 + ["--max-running-requests=1", "--speculative-dspark-block-size=7"]
)
SERVE = (
    COMMON
    + TP8
    + [
        "--max-running-requests=64",
        "--speculative-dspark-block-size=8",
        "--enable-hierarchical-cache",
    ]
)
PD = ["--disaggregation-transfer-backend=mooncake"]
CASES = {
    "single": SINGLE,
    "serve": SERVE,
    "pool": COMMON
    + TP8
    + [
        "--max-running-requests=8",
        "--speculative-dspark-block-size=7",
        "--enable-unified-cache-external-linker",
        "--unified-cache-external-linker-backend=mooncake",
    ],
    "prefill": SERVE + PD + ["--disaggregation-mode=prefill"],
    "decode": COMMON
    + PD
    + [
        "--disaggregation-mode=decode",
        "--max-running-requests=128",
        "--speculative-dspark-block-size=8",
        "--tp-size=16",
        "--ep-size=16",
        "--attn-dp-size=2",
    ],
}


class TestPreset(unittest.TestCase):
    def test_selection_and_precision(self):
        for name, argv in CASES.items():
            with self.subTest(name):
                self.assertEqual(ergo.select(argv, lambda: True), name)
                self.assertIsNone(ergo.select(argv, lambda: False))
                self.assertIsNone(
                    ergo.select(argv + ["--model-path=other"], lambda: True)
                )
                self.assertIsNone(
                    ergo.select(argv + ["--tensor-parallel-size=4"], lambda: True)
                )
                for key in (
                    "dtype",
                    "speculative-draft-kv-cache-dtype",
                    "swa-kv-cache-dtype",
                    "kv-cache-dtype",
                    "speculative-draft-model-quantization",
                ):
                    with self.assertRaises(ValueError):
                        ergo.select(argv + [f"--{key}=fp4"], lambda: True)

    def test_activation(self):
        for name, argv in CASES.items():
            with (
                self.subTest(name),
                patch.dict(os.environ, {"SLURM_JOB_NODELIST": "gb[01-07]"}, clear=True),
            ):
                try:
                    ergo.activate(argv, gpu_probe=lambda: True)
                    applied = ergo.with_defaults(argv + ["--watchdog-timeout=710"])
                    self.assertEqual(applied.count("--watchdog-timeout"), 0)
                    self.assertEqual(ergo.with_defaults(applied), applied)
                    self.assertEqual(
                        ergo._flags(applied)["attention-backend"], "trtllm_mha"
                    )
                    self.assertTrue(ergo.ENV[name].items() <= os.environ.items())
                    self.assertFalse(
                        any("SIMULATE" in k or "CACHE_DIR" in k for k in os.environ)
                    )
                    if name == "prefill":
                        self.assertEqual(
                            os.environ["SGLANG_OPT_HICACHE_FABRIC_LENDERS"],
                            "gb03,gb04,gb05,gb06",
                        )
                finally:
                    ergo._selected = None
        self.assertEqual(ergo.with_defaults([]), [])

    def test_role_mismatch(self):
        with self.assertRaises(RuntimeError):
            ergo._fabric(
                "decode", {"SLURM_JOB_NODELIST": "gb[01-07]", "SLURMD_NODENAME": "gb01"}
            )

    def test_native_dispatch(self):
        methods = {
            "apply", "forward", "_embed", "_seq_shard", "gather_outputs",
            "post_load_weights", "precompile_kernels_after_loading",
            "_try_bf16q_fp8kv_ctx_fa4", "_sp_peer_linear",
            "compute_router_logits", "routing_inputs",
        }
        for path in (ROOT / "srt").rglob("ergo*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Attribute) and isinstance(node.ctx, (ast.Store, ast.Del)):
                    self.assertNotIn(node.attr, methods, f"{path}:{node.lineno}")

    def test_consumers(self):
        # Exclude the preset itself and declarations. Check dynamic selectors separately.
        keys = {
            key
            for settings in ergo.ENV.values()
            for key in settings
            if key.startswith("SGLANG_")
        }
        used = set()
        for path in ROOT.rglob("*.py"):
            if path.name == "environ.py" or "presets" in path.parts:
                continue
            used.update(
                re.findall(r"envs\.(SGLANG_\w+)\.(?:get|is_set)\(", path.read_text())
            )
        dynamic = {
            "srt/environ.py": ("SGLANG_OPT_FREEZE_ENV_READS.get()",),
            "srt/tokenizer/ergo_tokenizer.py": (
                'os.environ.get("SGLANG_OPT_ERGO_BATCH_ENCODE_THREADS"',
            ),
            "srt/layers/attention/ergo_attn_chain.py": (
                '"SGLANG_OPT_ERGO_ATTN_CHAIN" + name',
                '_env("")',
                '_env("_QKV_MAX_ROWS")',
            ),
            "srt/layers/communication/ergo_sp_verify.py": (
                '_ENV = "SGLANG_OPT_ERGO_SP_VERIFY_"',
                '_int("MIN_TOKENS"',
                '_int("MAX_TOKENS"',
            ),
        }
        for path, patterns in dynamic.items():
            for pattern in patterns:
                self.assertIn(pattern, (ROOT / path).read_text())
        self.assertEqual(
            keys - used,
            {
                "SGLANG_OPT_FREEZE_ENV_READS",
                "SGLANG_OPT_ERGO_BATCH_ENCODE_THREADS",
                "SGLANG_OPT_ERGO_ATTN_CHAIN",
                "SGLANG_OPT_ERGO_ATTN_CHAIN_QKV_MAX_ROWS",
                "SGLANG_OPT_ERGO_SP_VERIFY_MIN_TOKENS",
                "SGLANG_OPT_ERGO_SP_VERIFY_MAX_TOKENS",
            },
        )


if __name__ == "__main__":
    unittest.main()
