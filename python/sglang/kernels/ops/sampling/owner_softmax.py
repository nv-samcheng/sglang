# SPDX-License-Identifier: Apache-2.0
"""Use the original CAKE launch variant on an interval of independent rows.

For TP8 DSpark with 262144 vocabulary entries the plan uses 16 CTAs per
cluster and eight tiles. Only the number of independent clusters can shrink.
The opt-in path needs the exact FlashInfer private launch ABI. Leave other
versions on their native full-batch path.
"""
from __future__ import annotations

import functools
import hashlib
import logging
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

_SOURCES = {
    "cake_blackwell_softmax.cu": "79005a3cb7c76146cfa1a9e7fc01466ce212366b1e9b973c2dd03124936da2ea",
    "cake_blackwell_softmax_bootstrap.cu": "2cbfa3d325cd4cca5852713e308b88d9287a639604c8a35d02601095f49ca870",
    "cake_blackwell_softmax_rowwise.cu": "d599767b36da9d99aafdbff04a241de8a66177f734795300cd993a8d92133190",
    "cake_blackwell_softmax_warp.cu": "460b86ff42d4ad8218ba13e7b2d71e6b904492280a5462285dfe72b94d9a981e",
    "cake_blackwell_softmax_cached_cluster.cu": "afa09b8cb272f701d2d46f8f6a1005b85664ab4fc0366fa80f9f935c731e9f61",
    "cake_blackwell_softmax_cached_cluster_persistent.cu": "214af8e03fc8a731c4b2b49640c83e877cfb07aa67f09ee88c30b05f24f2c606",
}


def _matches(path, expected):
    return hashlib.sha256(path.read_bytes()).hexdigest() == expected


@functools.lru_cache(maxsize=1)
def load_owner_softmax():
    """Check the pinned ABI and build once before graph capture."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        return None
    try:
        import flashinfer
        from flashinfer import sampling
        from flashinfer.jit import core, env

        if flashinfer.__version__ != "0.7.7":
            return None
        if not _matches(
            Path(sampling.__file__),
            "17d5b7fc995354a70384f8f8890f3f00bea7c24b3c57beb09b213a36e0118b32",
        ):
            return None
        device = torch.cuda.current_device()
        if (
            not sampling._supports_blackwell_softmax(device)
            or not sampling._blackwell_softmax_launches_with_pdl(device)
            or not sampling.device_support_pdl(torch.device("cuda", device))
        ):
            return None
        src = env.FLASHINFER_CSRC_DIR
        if not all(_matches(src / name, digest) for name, digest in _SOURCES.items()):
            return None
        if not _matches(
            src.parent / "include/flashinfer/cake_blackwell_softmax.cuh",
            "eda4f59ad9fb871a521baad9f476add064ba564c03033a78a4f7a341f79f430c",
        ):
            return None
        sources = [Path(__file__).resolve().parent / "csrc" / "owner_softmax.cu"]
        sources.extend(src / name for name in list(_SOURCES)[1:])
        flags = core.current_compilation_context.get_nvcc_flags_list(
            supported_major_versions=[10]
        )
        module = core.gen_jit_spec(
            "sgl_owner_cake_sm103",
            sources,
            extra_cuda_cflags=flags,
            extra_include_paths=[src],
        ).build_and_load()
        logger.info("Using FlashInfer CAKE on owned DSpark rows")
        return functools.partial(_apply, module)
    except Exception:
        logger.warning(
            "Owner softmax unavailable, using the full launch", exc_info=True
        )
        return None


def _apply(module, logits, temperatures, logical_rows):
    x = logits.float().contiguous()
    t = temperatures.reshape(-1).float().contiguous()
    out = torch.empty_like(x)
    module.rank_softmax(x, out, t, logical_rows, True)
    return out
