# SPDX-License-Identifier: Apache-2.0
"""Early defaults for the Ergo MXFP4 + DSPARK server on GB300.

Some kernels and the argument registry read environment fields at import time.
Select once in the server parent, before importing torch or the registry.
"""

import json
import os
import subprocess
import sys
from importlib import metadata, util
from pathlib import Path

from .ergo_defaults import ARGS, ENV

_selected = None


def _flags(argv):
    result = {}
    for i, word in enumerate(argv):
        if not word.startswith("--"):
            continue
        flag, sep, value = word[2:].partition("=")
        if not sep:
            value = (
                argv[i + 1]
                if i + 1 < len(argv) and not argv[i + 1].startswith("--")
                else True
            )
        result[flag.replace("_", "-")] = value
    return result


def _gb300():
    try:
        lines = (
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=8,
            )
            .strip()
            .splitlines()
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return bool(lines) and all(
        "GB300" in name and name.endswith("10.3") for name in lines
    )


def _ergo(model):
    if model == "Amazon-FMR/Ergo":
        return True
    if not isinstance(model, str):
        return False
    try:
        config = json.loads((Path(model) / "config.json").read_text())
    except (OSError, ValueError):
        return False
    return (
        "ErgoForCausalLM" in config.get("architectures", [])
        and (config.get("quantization_config") or {}).get("quant_method") == "mxfp4"
    )


def select(argv, gpu_probe=_gb300):
    flags = _flags(argv)
    if flags.get("speculative-algorithm") != "DSPARK" or not _ergo(
        flags.get("model-path", flags.get("model"))
    ):
        return None
    if (
        flags.get("speculative-draft-model-revision")
        != "dd6ea892381880c614a3b6167efb37ebd6dc781f"
    ):
        return None
    if flags.get("speculative-draft-model-path") != "Amazon-FMR/Ergo-dspark":
        return None
    tp = flags.get("tensor-parallel-size", flags.get("tp-size", flags.get("tp")))
    ep = flags.get("expert-parallel-size", flags.get("ep-size", flags.get("ep")))
    if (
        tp != ep
        or flags.get("quantization", "mxfp4") != "mxfp4"
        or flags.get("dp-size", "1") != "1"
    ):
        return None
    layout = (
        flags.get("disaggregation-mode", "null"),
        tp,
        flags.get("attn-dp-size", "1"),
        flags.get("max-running-requests"),
        flags.get("speculative-dspark-block-size"),
    )
    profile = {
        ("null", "8", "1", "1", "7"): "single",
        ("null", "8", "1", "8", "7"): "pool",
        ("null", "8", "1", "64", "8"): "serve",
        ("prefill", "8", "1", "64", "8"): "prefill",
        ("decode", "16", "2", "128", "8"): "decode",
    }.get(layout)
    if not profile or not gpu_probe():
        return None
    if (
        profile == "pool"
        and flags.get("unified-cache-external-linker-backend") != "mooncake"
    ):
        return None
    if profile in ("serve", "prefill") and not flags.get("enable-hierarchical-cache"):
        return None
    if (
        profile in ("decode", "prefill")
        and flags.get("disaggregation-transfer-backend") != "mooncake"
    ):
        return None
    for key, allowed in {
        "dtype": ("bfloat16", "bf16"),
        "kv-cache-dtype": ("fp8_e4m3",),
        "swa-kv-cache-dtype": ("bf16", "bfloat16"),
        "speculative-draft-kv-cache-dtype": ("bf16", "bfloat16"),
        "enable-fp32-lm-head": (True,),
        "speculative-draft-model-quantization": (None,),
    }.items():
        if flags.get(key) not in allowed:
            raise ValueError(f"Ergo production precision requires --{key} in {allowed}")
    return profile


def check_install():
    for dist, package, expected in (
        ("sgl-nvidia-mega", "sgl_nvidia_mega", "0.1.0.dev0+ergo.2"),
        ("sgl-deep-gemm", "deep_gemm", "0.2.9+ergo.1"),
        ("flashinfer-python", "flashinfer", "0.7.7"),
    ):
        installed = metadata.distribution(dist)
        spec = util.find_spec(package)
        source = installed.locate_file(f"{package}/__init__.py")
        if (
            installed.version != expected
            or not spec
            or not spec.origin
            or not source.samefile(spec.origin)
        ):
            raise RuntimeError(
                f"Requires unshadowed {dist}=={expected} in the server environment"
            )


def _fabric(profile, environ):
    if profile not in ("prefill", "decode"):
        return {}
    from hostlist import expand_hostlist

    hosts = expand_hostlist(environ.get("SLURM_JOB_NODELIST", ""))
    # In SRT, the allocation has two prefill nodes, four decode nodes and
    # optionally a final, dedicated benchmark client.
    if len(hosts) not in (6, 7) or len(set(hosts)) != len(hosts):
        raise RuntimeError("Ergo PD requires a single 2P + 4D Slurm allocation")
    current = environ.get("SLURMD_NODENAME")
    if current and current not in (hosts[2:6] if profile == "decode" else hosts[:2]):
        raise RuntimeError("Slurm role placement does not match the Ergo PD topology")
    if profile == "decode":
        return {"SGLANG_OPT_HICACHE_FABRIC_LEND_GB": "610"}
    return {
        "SGLANG_OPT_HICACHE_FABRIC_GB": "300",
        "SGLANG_OPT_HICACHE_FABRIC_LOCAL_GB": "144",
        "SGLANG_OPT_HICACHE_FABRIC_LENDERS": ",".join(hosts[2:6]),
    }


def activate(argv, *, gpu_probe=_gb300):
    global _selected
    profile = select(argv, gpu_probe)
    if profile is None:
        return
    check_install()
    if os.environ.get("SGLANG_ATTN_BF16Q_FP8KV_TRANSFORM", "k_only") != "k_only":
        raise RuntimeError("Ergo requires the K-only attention transform")
    settings = {**ENV[profile], **_fabric(profile, os.environ)}
    for key in ("SGLANG_REDUCTION_FP32_STRICT", "SGLANG_ATTN_Q_BF16_STRICT"):
        if os.environ.get(key, "1").lower() not in ("1", "true"):
            raise RuntimeError(f"Cannot disable {key} in Ergo production")
    for key, value in settings.items():
        if key.startswith(("SGLANG_", "DG_")) and os.environ.get(key, value) != value:
            raise RuntimeError(f"Conflicting {key} for Ergo {profile}")
    os.environ.update(settings)
    # Resolve the actual environment reader once for every registered field.
    # Direct os.environ readers and C++ switches are already set above.
    from ..environ import envs

    for key, raw in settings.items():
        field = getattr(envs, key, None)
        if field is not None and field.get() != field.parse(raw):
            raise RuntimeError(f"Inactive Ergo setting {key}")
    _selected = profile
    print(
        f"Ergo GB300 preset={profile} TP/EP={'16' if profile == 'decode' else '8'} ",
        f"native settings={len(settings)}",
        file=sys.stderr,
    )


def with_defaults(argv):
    if _selected is None:
        return argv
    flags = _flags(argv)
    result = list(argv)
    for key, value in ARGS[_selected].items():
        if key in flags:
            continue
        result.append(f"--{key}")
        if value is not True:
            result.extend(map(str, value if isinstance(value, list) else [value]))
    return result
