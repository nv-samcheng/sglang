# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""Resolve the native Ergo planner and the upstream arithmetic helpers."""

from __future__ import annotations

import functools
import importlib
from types import ModuleType
from typing import Optional

_DECODE = "sgl_nvidia_mega.ergo.decode"

_MODULES = {
    "config": f"{_DECODE}.kernel.config",
    "selection": f"{_DECODE}.kernel.selection",
    "kernel": f"{_DECODE}.kernel.kernel",
    "launch": f"{_DECODE}.launch",
    "reduction": f"{_DECODE}.kernel.reduction",
    "constants": f"{_DECODE}.kernel.device.constants",
    "q_rows": f"{_DECODE}.kernel.device.q_rows",
    "sparse_metadata": f"{_DECODE}.kernel.device.direct_sparse_metadata",
    "lse_merge": "flashinfer.attention.prims_ts.device.lse_merge",
}


@functools.cache
def available() -> bool:
    """Whether the native Ergo decode planner loads with this FlashInfer."""
    try:
        importlib.import_module(_MODULES["config"])
    except Exception:  # noqa: BLE001 - experimental API, probe only
        return False
    return True


def module(role: str) -> ModuleType:
    """The module implementing ``role`` (see _MODULES)."""
    if not available():
        raise ImportError(
            "Ergo decode requires sgl-nvidia-mega 0.1.0.dev0+ergo.1 and FlashInfer 0.7.7"
        )
    return importlib.import_module(_MODULES[role])


def decode_config_class() -> Optional[type]:
    try:
        return getattr(module("config"), "FmhaDecodeConfig", None)
    except Exception:  # noqa: BLE001 - experimental API
        return None


def describe() -> str:
    try:
        import flashinfer

        version = getattr(flashinfer, "__version__", "?")
    except Exception:  # noqa: BLE001
        version = "?"
    return (
        f"FlashInfer {version} Prims-TS decode "
        f"{'native Ergo planner' if available() else 'absent'}"
    )
