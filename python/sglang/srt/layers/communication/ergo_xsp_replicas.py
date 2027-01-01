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

V = None
_orig = {}


def supported(mm, moe, dp):
    """Whether ergo_xsp can serve these layers' replica layout."""
    return (dp is None and hasattr(mm, "route_ergo_replicas_local") and getattr(mm, "_EXCHANGE_MIN_ROWS", 0) > 0
            and getattr(mm, "_GEMM_ROUTER_MIN_ROWS", 0) <= 0
            and all(getattr(f, "replica_plan", None) is not None and getattr(f, "replica_dynamic", False)
                    for f in moe))


def _setup(model):
    fresh = V._state is None
    _orig["setup"](model)
    st = V._state
    if not fresh or st is None:
        return
    st.replicas = any(getattr(f, "replica_plan", None) is not None for f in st.moe)
    if not st.replicas:
        return
    if getattr(st, "split", None) is not None:
        raise ValueError("SGLANG_OPT_ERGO_EP8_REPLICAS and the output-split experts cannot serve one worker")
    mm = st.mm
    # The exchange inboxes are created with the MegaMoE buffer, collectively and before capture.
    mm.get_ergo_mega_moe_buffer(st.moe[0])
    if not mm._EXCHANGE:
        raise RuntimeError("Ergo exact SP verify: the replica route exchange was not created")
    logger.info("Ergo exact SP verify with expert replicas: route exchange for %d-%d rows/rank",
                max(1, mm._REPLICA_MIN_ROWS), min(mm._REPLICA_MAX_ROWS, mm._EXCHANGE_MAX_ROWS))


def _exchange(mm, ff, buf, x, R):
    # SGLANG_OPT_ERGO_EP8_REPLICAS_EXCHANGE marks where the replicated path leaves its all-row gate. This path
    # has no all-row view, so the exchange gate serves the whole replica range.
    keep = mm._EXCHANGE_MIN_ROWS
    mm._EXCHANGE_MIN_ROWS = 1
    try:
        return mm.route_ergo_replicas_local(ff, buf, x, R)
    finally:
        mm._EXCHANGE_MIN_ROWS = keep


def _route_rows(ff, buf, x, R, bound, cfg):
    st = V._state
    if not getattr(st, "replicas", False):
        return _orig["_route_rows"](ff, buf, x, R, bound, cfg)
    mm, E = st.mm, st.E
    gate = cfg["gate"]
    keep = E._ROUTER_GEMV_TOKEN_MAJOR
    if gate in (1, 2):
        E._ROUTER_GEMV_TOKEN_MAJOR = True
    try:
        if _exchange(mm, ff, buf, x, R):
            return
        if not gate:
            mm._route_into_buffer(ff, buf, x, launch_rows=R)
            return
        logits = ff.compute_router_logits(x)
        if (R <= 8 or gate >= 2) and mm._try_fused_gate_dispatch(ff, buf, x, logits, R,
                                                                 phys_ids=ff.replica_prim_phys):
            return
        ff.compute_router_logits = lambda rows: logits
        try:
            mm._route_into_buffer(ff, buf, x, launch_rows=R)
        finally:
            del ff.compute_router_logits
    finally:
        E._ROUTER_GEMV_TOKEN_MAJOR = keep


def install(mod):
    global V
    V = mod
    for name, fn in (("setup", _setup), ("_route_rows", _route_rows)):
        _orig[name] = getattr(V, name)
        setattr(V, name, fn)
