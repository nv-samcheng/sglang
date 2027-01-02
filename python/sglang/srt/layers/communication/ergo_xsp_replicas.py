# SPDX-License-Identifier: Apache-2.0
"""EP8 expert replicas inside bit-exact row-sharded verify (ergo_xsp).

Active when both SGLANG_OPT_ERGO_XSP_MIN_TOKENS and SGLANG_OPT_ERGO_EP8_REPLICAS are set. Each rank routes its
own rows with the router call ergo_xsp already makes. Inside the replica row range the ranks exchange their
chosen expert ids and pick one slot per active expert (route_ergo_replicas_local); outside it every route goes
to its owner's slot. Routes, weights and quantized inputs keep the bits of the plain fused gate; only the slot
that serves an expert changes. No rank reads another rank's rows, so routing may still start before the
attention gather's barrier.
"""

import logging

logger = logging.getLogger(__name__)


def supported(mm, moe, dp):
    """Whether ergo_xsp can serve these layers' replica layout."""
    return (
        dp is None
        and mm.ergo_replicas_exchange_on()
        and mm._GEMM_ROUTER_MIN_ROWS <= 0
        and all(f.replica_plan is not None and f.replica_dynamic for f in moe)
    )


def setup(st):
    st.replicas = any(f.replica_plan is not None for f in st.moe)
    if not st.replicas:
        return
    if st.split is not None:
        raise ValueError(
            "SGLANG_OPT_ERGO_EP8_REPLICAS and the output-split experts cannot serve one worker"
        )
    mm = st.mm
    # The exchange inboxes are created with the MegaMoE buffer, collectively and before capture.
    mm.get_ergo_mega_moe_buffer(st.moe[0])
    if not mm._EXCHANGE:
        raise RuntimeError(
            "Ergo exact SP verify: the replica route exchange was not created"
        )
    logger.info(
        "Ergo exact SP verify with expert replicas: route exchange for %d-%d rows/rank",
        max(1, mm._REPLICA_MIN_ROWS),
        min(mm._REPLICA_MAX_ROWS, mm._EXCHANGE_MAX_ROWS),
    )
