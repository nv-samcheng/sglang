# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""Check the private ABI used by the packaged Prims-TS planner."""

import functools
import hashlib
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


@functools.cache
def packaged_decode():
    import flashinfer
    from flashinfer.attention.prims_ts.variants import decode
    from sgl_nvidia_mega.ergo import prims_ts

    if flashinfer.__version__ != "0.7.7":
        raise RuntimeError("Ergo Prims-TS requires FlashInfer 0.7.7")
    root = Path(decode.__file__).parent
    for name, expected in (
        (
            "__init__.py",
            "efecdc97ca9c8b213aa56df104d34abb053a5d6511d2e946fa12cb5a07a90112",
        ),
        (
            "launch.py",
            "40553090cf120cb346a4605e7d1a2dd5199a3c98a6fdc6fb8b8d740f2c995d43",
        ),
        (
            "kernel/kernel.py",
            "b50464094a364fbbdcab45ff7c2423d20f67d8babf2cd0205916475465f156b1",
        ),
        (
            "kernel/reduction.py",
            "6720048c50890af12abd62c60d483da6656e5eea4646d9b70bbea07e6a539df0",
        ),
    ):
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Unexpected FlashInfer Prims-TS source: {name}")
    logger.info(
        "Prims-TS packaged decode: %s kernel_sha256=%s FlashInfer=%s",
        prims_ts.__file__,
        prims_ts.kernel_digest(),
        decode.__file__,
    )
    return prims_ts
