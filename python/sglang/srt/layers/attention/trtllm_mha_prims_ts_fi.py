# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""Read-only access to FlashInfer's Prims-TS decode helpers."""

from __future__ import annotations

import functools
import importlib
from types import ModuleType
from typing import Optional

_DECODE = "flashinfer.attention.prims_ts.variants.decode"

_MODULES = {
    "config": f"{_DECODE}.kernel.config",
    "selection": f"{_DECODE}.kernel.selection",
    "reduction": f"{_DECODE}.kernel.reduction",
    "constants": f"{_DECODE}.kernel.device.constants",
    "q_rows": f"{_DECODE}.kernel.device.q_rows",
    "sparse_metadata": f"{_DECODE}.kernel.device.direct_sparse_metadata",
    "lse_merge": "flashinfer.attention.prims_ts.device.lse_merge",
}


@functools.cache
def available() -> bool:
    """Whether the installed FlashInfer has the 0.7.7 Prims-TS decode layout."""
    try:
        importlib.import_module(_MODULES["config"])
    except Exception:  # noqa: BLE001 - experimental API, probe only
        return False
    return True


def module(role: str) -> ModuleType:
    """The installed FlashInfer's module for ``role`` (see _MODULES)."""
    if not available():
        raise ImportError(
            "this FlashInfer has no Prims-TS decode under "
            "attention/prims_ts/variants/decode (needs FlashInfer >= 0.7.7)"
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
        f"{'variants layout' if available() else 'absent'}"
    )
