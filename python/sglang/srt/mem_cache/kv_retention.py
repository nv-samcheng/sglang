"""Checkpoint-aware retention for a write-back HiCache on hybrid-SWA models.

A checkpoint is a point where a request published its KV: the end of a prompt,
of an intermediate prefill chunk, or of a branch. Two opt-in features use them.

1. Stale-window filtering (SGLANG_OPT_KV_RETAIN_KEEP_BACK=N). When a sliding
   window leaves the device, it is dropped instead of written to host if a
   later request extended more than N tokens past it, or if it only marks an
   intermediate chunk. The first window in each span of SPARSE tokens along a
   chain is kept as an anchor, whichever window leaves the device first.

2. Window-scoped host draft KV (SGLANG_OPT_HICACHE_DRAFT_WINDOW_RATIO=R). The
   host copy of a sliding-window draft's KV holds R pages per host FULL page
   and stores only pages inside the draft window behind checkpoints. The
   device layout is unchanged and copies are byte-exact. Validity is tracked
   per page; a hit whose trailing draft window is incomplete is shortened to
   the deepest earlier point with a complete window. A PD decode worker with
   the same flag keeps a guard, since only the trailing window of a received
   prompt is known to hold draft rows. A guarded decode worker advertises that
   it needs only the window; prefill refuses a peer that caches draft KV
   without the guard.

3. Prompt-only caching on an aggregated server
   (SGLANG_OPT_KV_RETAIN_PROMPT_ONLY=1). Generated tokens are not cached and a
   request that finishes during prefill keeps one window, as on PD prefill.

Every decision derives from tree state and a logical clock, so TP ranks agree.
"""

from __future__ import annotations

import heapq
import logging
from collections import deque
from dataclasses import dataclass, replace
from typing import Optional

import numpy as np
import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

LEAF, CHUNK, FORK = 0, 1, 2
# "prefill" or "decode" once this process runs window-scoped draft KV under PD.
PD_ROLE = ""


def peer_mismatch() -> Optional[str]:
    """Why a decode peer that reuses draft KV outside the window is refused."""
    if PD_ROLE != "prefill":
        return None
    return (
        "this prefill worker keeps only draft KV windows "
        "(SGLANG_OPT_HICACHE_DRAFT_WINDOW_RATIO) but the decode peer caches and "
        "reuses all draft KV; set the same flag on decode or disable its radix cache"
    )


_EMPTY = np.zeros(0, dtype=np.int32)
_SECONDARY = -(10**12)
_STATS = (
    "ckpts",
    "swa_dropped",
    "swa_kept",
    "swa_unknown",
    "anchors",
    "matches",
    "demoted",
    "demoted_tokens",
    "refused",
    "backed",
    "backed2",
    "skipped",
    "backfilled",
    "loaded",
    "unloaded",
    "repaired",
    "relinked",
    "evicted",
    "no_room",
)


@dataclass
class RetentionConfig:
    keep_back: int = 0
    min_len: int = 0
    sparse: int = 0
    prompt_only: bool = False
    draft_ratio: float = 0.0
    draft_guard: int = 2048
    draft_keep_back: int = 8192
    draft_secondary: int = 65536
    log_every: int = 2000

    @classmethod
    def from_env(cls) -> RetentionConfig:
        return cls(
            keep_back=envs.SGLANG_OPT_KV_RETAIN_KEEP_BACK.get(),
            min_len=envs.SGLANG_OPT_KV_RETAIN_MIN_LEN.get(),
            sparse=envs.SGLANG_OPT_KV_RETAIN_SPARSE.get(),
            prompt_only=envs.SGLANG_OPT_KV_RETAIN_PROMPT_ONLY.get(),
            draft_ratio=envs.SGLANG_OPT_HICACHE_DRAFT_WINDOW_RATIO.get(),
            draft_guard=envs.SGLANG_OPT_HICACHE_DRAFT_WINDOW_GUARD.get(),
            draft_keep_back=envs.SGLANG_OPT_HICACHE_DRAFT_KEEP_BACK.get(),
            draft_secondary=envs.SGLANG_OPT_HICACHE_DRAFT_SECONDARY.get(),
            log_every=envs.SGLANG_OPT_KV_RETAIN_LOG_EVERY.get(),
        )

    @property
    def enabled(self) -> bool:
        return self.keep_back > 0 or self.draft_ratio > 0 or self.prompt_only


def _pop(stack: list, n: int) -> np.ndarray:
    k = len(stack) - n
    out = np.array(stack[k:], dtype=np.int32)[::-1].copy()
    del stack[k:]
    return out


class DraftLedger:
    """Per-page state of window-scoped host draft KV.

    A logical page follows one page of cached content across its device page
    and its host page. `l_ok` says the device copy holds valid draft rows;
    `l_slot` names the host draft slot holding them. `l_ref` counts the
    checkpoints wanting a page and `l_pri` those in the primary tier.
    """

    def __init__(self, n_dev: int, n_host: int, n_slots: int):
        cap = n_dev + n_host + 1
        self.n_slots = n_slots
        self.d2l = np.full(n_dev, -1, np.int32)
        self.h2l = np.full(n_host, -1, np.int32)
        self.l_dev = np.full(cap, -1, np.int32)
        self.l_host = np.full(cap, -1, np.int32)
        self.l_slot = np.full(cap, -1, np.int32)
        self.l_ok = np.zeros(cap, bool)
        self.l_ref = np.zeros(cap, np.int32)
        self.l_pri = np.zeros(cap, np.int32)
        self.l_gen = np.zeros(cap, np.int32)
        self.l_pin = np.zeros(cap, np.int32)
        # A checkpoint parked on this page until the page gets a slot.
        self.l_own = np.full(cap, -1, np.int64)
        self._free_l = list(range(cap - 1, -1, -1))
        self._free_slots = list(range(n_slots - 1, -1, -1))
        # Released slots. Every write to them was already submitted on the one
        # write stream, so a later write to the same slot lands after it.
        self._held: list = []
        self._stale: deque = deque()
        self.n_bad = 0
        # Bumped whenever an invalid page may have become valid.
        self.epoch = 0

    def _kill(self, ls):
        if len(ls):
            self.l_gen[ls] += 1
            self.l_ref[ls] = 0
            self.l_pri[ls] = 0
            self.l_pin[ls] = 0
            self.l_ok[ls] = False
            self._free_l.extend(ls.tolist())

    def for_dev(self, d):
        ls = self.d2l[d]
        miss = ls < 0
        k = int(miss.sum())
        if k:
            new = _pop(self._free_l, k)
            self.d2l[d[miss]] = new
            self.l_dev[new] = d[miss]
            self.l_ok[new] = True
            ls[miss] = new
        return ls

    def for_host(self, h):
        ls = self.h2l[h]
        miss = ls < 0
        k = int(miss.sum())
        if k:
            new = _pop(self._free_l, k)
            self.h2l[h[miss]] = new
            self.l_host[new] = h[miss]
            ls[miss] = new
        return ls

    def bind_host(self, ls, h):
        self.h2l[h] = ls
        self.l_host[ls] = h

    def bind_dev(self, ls, d, ok):
        self.d2l[d] = ls
        self.l_dev[ls] = d
        self.l_ok[ls] = ok
        self.n_bad += int(np.count_nonzero(~ok))

    def move_dev(self, ls, d):
        """Rebind device-resident pages to fresh, valid device copies."""
        self.d2l[self.l_dev[ls]] = -1
        self.n_bad -= int(np.count_nonzero(~self.l_ok[ls]))
        self.d2l[d] = ls
        self.l_dev[ls] = d
        self.l_ok[ls] = True

    def set_ok(self, ls, ok: bool):
        flip = ls[self.l_ok[ls] != ok]
        self.l_ok[flip] = ok
        self.n_bad += -len(flip) if ok else len(flip)
        if ok and len(flip):
            self.epoch += 1

    def free_dev(self, d):
        # A page freed, reused privately and freed again can appear twice.
        d = np.unique(d)
        ls = self.d2l[d]
        m = ls >= 0
        if not m.any():
            return
        ls = ls[m]
        self.d2l[d[m]] = -1
        self.n_bad -= int(np.count_nonzero(~self.l_ok[ls]))
        self.l_dev[ls] = -1
        self.l_ok[ls] = False
        self._kill(ls[self.l_host[ls] < 0])

    def free_host(self, h):
        ls = self.h2l[h]
        m = ls >= 0
        if not m.any():
            return
        ls = ls[m]
        self.release_slots(ls)
        self.h2l[h[m]] = -1
        self.l_host[ls] = -1
        self._kill(ls[self.l_dev[ls] < 0])

    def valid(self, ls):
        return np.where(self.l_dev[ls] >= 0, self.l_ok[ls], self.l_slot[ls] >= 0)

    def unbacked(self, ls):
        return (
            (self.l_pri[ls] > 0)
            & (self.l_dev[ls] >= 0)
            & self.l_ok[ls]
            & (self.l_host[ls] >= 0)
            & (self.l_slot[ls] < 0)
        )

    # ---- host draft slots
    def avail(self) -> int:
        return len(self._free_slots)

    def held(self) -> int:
        return len(self._held)

    def take_slots(self, ls):
        # Ascending slots let the staged write-back coalesce its copies.
        s = np.sort(_pop(self._free_slots, len(ls)))
        self.l_slot[ls] = s
        return s

    def release_slots(self, ls):
        s = self.l_slot[ls]
        m = s >= 0
        if m.any():
            self._held.extend(s[m].tolist())
            self.l_slot[ls[m]] = -1

    def recycle(self):
        if self._held:
            self._free_slots.extend(sorted(self._held, reverse=True))
            self._held = []

    def incref(self, ls, primary: bool):
        self.l_ref[ls] += 1
        if primary:
            self.l_pri[ls] += 1

    def decref(self, ls, gens, primary: bool):
        ls = ls[self.l_gen[ls] == gens]
        self.l_ref[ls] -= 1
        if primary:
            self.l_pri[ls] -= 1
        dead = ls[(self.l_ref[ls] <= 0) & (self.l_slot[ls] >= 0)]
        if len(dead):
            self._stale.append((dead, self.l_gen[dead].copy()))

    def reclaim_stale(self, need: int):
        keep = []
        while self.avail() + self.held() < need and self._stale:
            ls, gens = self._stale.popleft()
            m = (
                (self.l_gen[ls] == gens)
                & (self.l_ref[ls] <= 0)
                & (self.l_slot[ls] >= 0)
            )
            pin = m & (self.l_pin[ls] > 0)
            if pin.any():
                keep.append((ls[pin], gens[pin]))
            self.release_slots(ls[m & ~pin])
        self._stale.extend(keep)


class _Ckpt:
    __slots__ = (
        "node",
        "end",
        "kind",
        "t",
        "sup",
        "anchor",
        "saved",
        "settled",
        "pages",
        "gens",
        "active",
        "primary",
        "ver",
        "parked",
        "cover",
    )

    def __init__(self, node, end, kind, t):
        self.node, self.end, self.kind, self.t = node, end, kind, t
        self.sup = 0
        self.anchor = False
        self.saved = False
        self.settled = False
        self.pages = self.gens = _EMPTY
        self.active = False
        self.primary = True
        self.ver = 0
        self.parked = False
        self.cover = ()


def _limit_key(key, n: int):
    from sglang.srt.mem_cache.radix_cache import RadixKey

    return RadixKey(
        key.token_ids,
        key.extra_key,
        False,
        n,
        key.cache_salt,
        key.request_cache_salt,
        key.media_identity,
    )


def _needs_load(result) -> bool:
    return result.host_hit_length > 0 or any(result.window_host_hit_lengths.values())


def _served_node(result):
    """The node a request admitted on `result` extends from."""
    return result.best_match_node if _needs_load(result) else result.last_device_node


def _carry_branch(orig, result, end: int):
    """Keep the original FULL reach so the recompute republishes a window there."""
    full = max(orig.full_kv_hit_length, result.full_kv_hit_length)
    return result._replace(
        full_kv_hit_length=full,
        swa_branching_seqlen=full if full > end else None,
        last_visited_node_id=orig.last_visited_node_id,
    )


def _zero(cache, result, params):
    from sglang.srt.mem_cache.base_prefix_cache import zero_match_result

    return zero_match_result(cache, result, extra_key=params.key.extra_key)


class KVRetention:
    def __init__(self, cache, cfg: RetentionConfig, mode: str = "null"):
        from sglang.srt.mem_cache.kv.plan import TREE_TOKEN, TREE_WINDOW

        self.cache = cache
        self.core = cache.tree_core
        self.cfg = cfg
        self.mode = mode
        self.ps = cache.page_size
        self.full_ct = cache.slot_id(TREE_TOKEN)
        self.swa_ct = cache.slot_id(TREE_WINDOW)
        self.swa_window = cache.components[self.swa_ct].sliding_window_size
        self.ledger: Optional[DraftLedger] = None
        self.draft_pool = None
        self.pool_name = None
        self.decode_guard = False
        self.prompt_only = cfg.prompt_only and mode == "null"
        self.tracks = cfg.keep_back > 0 or cfg.draft_ratio > 0
        self.forward_stream = None
        self.device = None
        self.W = self.G = 0
        self._dims = None
        self._arange = np.arange(self.ps, dtype=np.int64)
        from sglang.srt.mem_cache.unified_cache.cache_action import (
            FreeComponentDeviceSlot,
            FreeDeviceKV,
            FreeDeviceKVFullOnly,
        )

        self._free_slot_t = FreeComponentDeviceSlot
        self._free_kv_t = (FreeDeviceKV, FreeDeviceKVFullOnly)
        self.reset()

    def draft_capacity(self, n_host: int, window_pages: int) -> int:
        """Host draft tokens for a host FULL pool of `n_host` tokens."""
        pages = max(int(n_host // self.ps * self.cfg.draft_ratio), 4 * window_pages)
        return min(pages, n_host // self.ps) * self.ps

    def attach_draft(self, draft_pool, pool_name, n_dev, n_host, n_slots, window_pages):
        ps = self.ps
        self.draft_pool, self.pool_name = draft_pool, pool_name
        self.device = torch.device(draft_pool.device)
        self.W = window_pages
        self.G = -(-self.cfg.draft_guard // ps)
        self._dims = (n_dev // ps + 2, n_host // ps + 2, n_slots // ps)
        self.ledger = DraftLedger(*self._dims)
        global PD_ROLE
        if self.mode == "prefill":
            PD_ROLE = "prefill"
        cc = self.cache.cache_controller
        if cc is not None and pool_name is not None:
            self._submit = cc.start_writing
            cc.start_writing = self._start_writing
        logger.info(
            "kv_retention: draft window %d pages (+%d guard), %d host draft pages "
            "for %d host FULL pages",
            self.W,
            self.G,
            n_slots // ps,
            n_host // ps,
        )

    def attach_decode_guard(self, draft_pool, n_dev, window_pages, forward_stream=None):
        self.attach_draft(draft_pool, None, n_dev, 0, 0, window_pages)
        global PD_ROLE
        self.decode_guard = True
        self.forward_stream = forward_stream
        PD_ROLE = "decode"

    def reset(self):
        self.clock = 0
        self.ckpts: dict = {}
        self.cover: dict = {}
        self.heap: list = []
        self.n_parked = 0
        self._swept = 0
        self._decided = None
        self.ncache: dict = {}
        self._memo: dict = {}
        self._frees: list = []
        self._pending: list = []
        self._inflight: dict = {}
        self._protect = (_EMPTY, _EMPTY)
        self._gc_at = 16384
        self.stats = dict.fromkeys(_STATS, 0)
        if self._dims is not None:
            self.ledger = DraftLedger(*self._dims)

    def log_stats(self):
        from sglang.srt.runtime_context import get_parallel

        try:
            if get_parallel().tp_rank != 0:
                return
        except (AttributeError, ValueError, RuntimeError):
            pass
        L = self.ledger
        extra = ""
        if L is not None:
            used = L.n_slots - L.avail() - L.held()
            extra = f" slots={used}/{L.n_slots} bad_dev={L.n_bad}"
        logger.info(
            "kv_retention live=%d%s %s",
            len(self.ckpts),
            extra,
            " ".join(f"{k}={v}" for k, v in self.stats.items()),
        )

    # ------------------------------------------------------------ helpers
    def _pages(self, idx) -> np.ndarray:
        if idx is None or idx.numel() == 0:
            return _EMPTY
        return (idx[:: self.ps].cpu().numpy() // self.ps).astype(np.int32)

    def _rows(self, pages) -> torch.Tensor:
        p = np.asarray(pages, dtype=np.int64)
        return torch.from_numpy((p[:, None] * self.ps + self._arange).reshape(-1))

    def _to_dev(self, t: torch.Tensor) -> torch.Tensor:
        from sglang.srt.utils.device import async_h2d_tensor

        return async_h2d_tensor(t, device=self.device)

    def _path(self, node):
        return self.core.collect_path_info([node])[0]

    def _xfer(self, ls):
        from sglang.srt.mem_cache.hicache_storage import PoolTransfer

        L = self.ledger
        return PoolTransfer(
            name=self.pool_name,
            host_indices=self._rows(L.l_slot[ls]),
            device_indices=self._to_dev(self._rows(L.l_dev[ls])),
        )

    # -------------------------------------------------------------- frees
    def on_action(self, action):
        if self.ledger is None:
            return
        if isinstance(action, self._free_slot_t):
            if action.component_type == self.full_ct:
                self.on_free_dev(action.indices)
        elif isinstance(action, self._free_kv_t):
            self.on_free_dev(action.indices)

    def on_free_dev(self, indices):
        if self.ledger is None:
            return
        ps = self.ps
        for idx in indices:
            if idx is not None and idx.numel():
                self._frees.append(idx[::ps])
        if len(self._frees) >= 4096:
            self._flush()

    def _cat_pages(self, parts) -> np.ndarray:
        t = parts[0] if len(parts) == 1 else torch.cat(parts)
        return (t.cpu().numpy() // self.ps).astype(np.int32)

    def _flush(self):
        if self._frees:
            frees, self._frees = self._frees, []
            self.ledger.free_dev(self._cat_pages(frees))

    def _flush_with(self, parts):
        """Apply pending frees and read `parts` back in one transfer."""
        frees = self._frees
        if not frees:
            return self._cat_pages(parts)
        self._frees = []
        both = self._cat_pages(frees + parts)
        k = len(both) - sum(len(t) for t in parts)
        self.ledger.free_dev(both[:k])
        return both[k:]

    def on_free_host(self, indices):
        # Pending device frees may stay queued: every path that binds a
        # device page applies them first.
        if self.ledger is None or not indices:
            return
        parts = [idx[:: self.ps] for idx in indices if idx is not None and idx.numel()]
        if parts:
            self.ledger.free_host(self._cat_pages(parts))

    # --------------------------------------------------------- resolution
    def _cached(self, info):
        e = self.ncache.get(info.node_id)
        if e is None:
            return None
        end, ls, gens = e
        n = (info.path_end - info.path_start) // self.ps
        if end * self.ps != info.path_end or len(ls) < n:
            return None
        if len(ls) > n:
            ls, gens = ls[-n:], gens[-n:]
        L = self.ledger
        if (L.l_gen[ls] != gens).any():
            return None
        on_dev = L.l_dev[ls] >= 0
        if info.full_value_len is not None:
            return ls if on_dev.all() else None
        return ls if not on_dev.any() and (L.l_host[ls] >= 0).all() else None

    def _remember(self, node, end_tok, ls):
        self.ncache[node] = (end_tok // self.ps, ls, self.ledger.l_gen[ls].copy())

    def _resolve(self, path, lo: int, hi: int):
        """Logical pages for absolute pages [lo, hi) along `path`."""
        self._flush()
        if hi <= lo:
            return _EMPTY
        ps = self.ps
        i1 = len(path)
        while i1 > 0 and path[i1 - 1].path_start >= hi * ps:
            i1 -= 1
        i0 = i1
        while i0 > 0 and path[i0 - 1].path_end > lo * ps:
            i0 -= 1
        nodes = path[i0:i1]
        got = [self._cached(n) for n in nodes]
        src = self.ncache.get(path[i1].node_id) if i1 < len(path) else None
        for j in range(len(nodes) - 1, -1, -1):
            n = nodes[j]
            if got[j] is not None:
                src = self.ncache[n.node_id]
            elif src is not None:
                # The head of a split inherits the mapping cached for the span.
                end, ls, gens = src
                start = end - len(ls)
                if n.path_start // ps >= start:
                    k = n.path_end // ps - start
                    self.ncache[n.node_id] = (n.path_end // ps, ls[:k], gens[:k])
                    got[j] = self._cached(n)
                else:
                    src = None
        dev = [
            j
            for j, n in enumerate(nodes)
            if got[j] is None and n.full_value_len is not None
        ]
        if dev:
            a, b = dev[0], dev[-1]
            d = self._pages(
                self.core.collect_full_device_indices(
                    nodes[b].node_id, nodes[a].parent_id
                )
            )
            base = nodes[a].path_start // ps
            for j in dev:
                n = nodes[j]
                got[j] = self.ledger.for_dev(
                    d[n.path_start // ps - base : n.path_end // ps - base]
                )
                self._remember(n.node_id, n.path_end, got[j])
        host = [j for j in range(len(nodes)) if got[j] is None]
        if host:
            from sglang.srt.mem_cache.unified_cache.components.base import (
                CacheTransferPhase,
            )

            b = nodes[host[-1]]
            x = self.core.build_hicache_transfers(
                self.full_ct, b.node_id, CacheTransferPhase.LOAD_BACK
            )[0]
            h = self._pages(x.host_indices)
            base = b.path_end // ps - len(h)
            for j in host:
                n = nodes[j]
                got[j] = self.ledger.for_host(
                    h[n.path_start // ps - base : n.path_end // ps - base]
                )
                self._remember(n.node_id, n.path_end, got[j])
        ls = got[0] if len(got) == 1 else np.concatenate(got)
        base = nodes[0].path_start // ps
        return ls[lo - base : hi - base]

    def _window(self, path, end, guard=0):
        hi = end // self.ps
        return self._resolve(path, max(0, hi - self.W - guard), hi)

    def window_valid(self, node) -> bool:
        if self.ledger is None or self.decode_guard or self.core.is_root(node):
            return True
        path = self._path(node)
        return bool(self.ledger.valid(self._window(path, path[-1].path_end)).all())

    # ----------------------------------------------------------- matching
    def filter_match(self, params, result, rematch):
        if self.ledger is None:
            return result
        req = params.req
        if req is not None:
            req._kvr_reach = result.full_kv_hit_length
        node = _served_node(result)
        if self.core.is_root(node):
            return result
        self.stats["matches"] += 1
        self._flush()
        if self.decode_guard:
            return self._filter_decode(params, result, rematch)
        L = self.ledger
        if L.n_bad == 0 and node == result.last_device_node:
            self._touch(node)
            return result
        path = self._path(node)
        end = path[-1].path_end
        ls = self._window(path, end)
        if L.valid(ls).all():
            self._accept(node, ls)
            return result

        orig, limit, out, got = result, end, None, 0
        memo = self._memo.get(node)
        if memo is not None and memo[0] == L.epoch:
            limit = memo[1] + self.ps
        for _ in range(8):
            limit = self._deepest_valid(path, limit)
            if limit <= 0:
                break
            r = rematch(replace(params, key=_limit_key(params.key, limit)))
            n2 = _served_node(r)
            if self.core.is_root(n2):
                break
            path = self._path(n2)
            limit = path[-1].path_end
            ls = self._window(path, limit)
            if L.valid(ls).all():
                self._accept(n2, ls)
                out, got = r, limit
                break
        if len(self._memo) > 4096:
            self._memo.clear()
        self._memo[node] = (L.epoch, got)
        if out is None:
            out = _zero(self.cache, orig, params)
        if req is None or not getattr(req, "_kvr_demoted", False):
            if req is not None:
                req._kvr_demoted = True
            self.stats["demoted"] += 1
            self.stats["demoted_tokens"] += end - got
        return _carry_branch(orig, out, got)

    def _accept(self, node, ls):
        self._touch(node)
        self._protect = (ls, self.ledger.l_gen[ls].copy())

    def _touch(self, node):
        c = self.ckpts.get(node)
        if c is not None and c.active and c.t != self.clock:
            c.t = self.clock
            self._push(c)

    def _deepest_valid(self, path, limit: int) -> int:
        """Deepest position below `limit` whose trailing window is complete."""
        ps, W = self.ps, self.W
        hi = limit // ps - 1
        step = 4 * W
        while hi > 0:
            lo = max(0, hi - step - W)
            v = self.ledger.valid(self._resolve(path, lo, hi))
            idx = np.arange(len(v))
            last_bad = np.maximum.accumulate(np.where(v, -1, idx))
            ok = (idx - last_bad >= W) | ((lo == 0) & (last_bad < 0))
            cand = np.flatnonzero(ok)
            if len(cand):
                return int(lo + cand[-1] + 1) * ps
            if lo == 0:
                break
            hi = lo + W
            step *= 2
        return 0

    def _filter_decode(self, params, result, rematch):
        req, hit = params.req, result.device_prefix_len
        if req is None or hit == 0 or self.ledger.n_bad == 0:
            return result
        ps = self.ps
        lo = max(0, len(req.origin_input_ids) // ps - self.W)
        hi = hit // ps
        if hi <= lo:
            return result
        v = self.ledger.valid(
            self._resolve(self._path(result.last_device_node), lo, hi)
        )
        if v.all():
            return result
        cut = (lo + int(np.argmin(v))) * ps
        if not getattr(req, "_kvr_demoted", False):
            req._kvr_demoted = True
            self.stats["demoted"] += 1
            self.stats["demoted_tokens"] += hit - cut
        if cut <= 0:
            return _zero(self.cache, result, params)
        return rematch(replace(params, key=_limit_key(params.key, cut)))

    # ------------------------------------------------------ prompt-only
    def cache_limit(self, req, n: int) -> int:
        if not self.prompt_only:
            return n
        return min(n, max(len(req.origin_input_ids), req.kv.cache_protected_len))

    def trims_finished(self, req, up_to: int) -> bool:
        return (
            self.prompt_only
            and up_to == len(req.origin_input_ids)
            and req.kv.cache_protected_len < up_to
            and req.swa_branching_seqlen is None
            and req.bidir_prefix_len < 0
            and not self.cache.decoder_swa_bounded_replay
        )

    # -------------------------------------------------------- checkpoints
    def _prio(self, c):
        if c.primary:
            return c.t
        # Among secondary windows, deeper ones save more recompute.
        return _SECONDARY + c.t + c.end // 50

    def _push(self, c):
        c.ver += 1
        if c.parked:
            c.parked = False
            self.n_parked -= 1
        heapq.heappush(self.heap, (self._prio(c), c.ver, c.node))

    def _live(self, c):
        return c.pages[self.ledger.l_gen[c.pages] == c.gens]

    def _activate(self, c, path, primary=True):
        L = self.ledger
        ls = self._window(path, c.end, self.G).copy()
        if c.active:
            if (
                c.primary == primary
                and np.array_equal(ls, c.pages)
                and np.array_equal(L.l_gen[ls], c.gens)
            ):
                self._push(c)
                return
            L.incref(ls, primary)
            L.decref(c.pages, c.gens, c.primary)
        else:
            L.incref(ls, primary)
        c.pages, c.gens, c.active, c.primary = ls, L.l_gen[ls].copy(), True, primary
        self._push(c)
        if primary:
            self._backfill(ls[L.unbacked(ls)])

    def _demote_tier(self, c):
        if c.active and c.primary:
            L = self.ledger
            L.l_pri[self._live(c)] -= 1
            c.primary = False
            self._push(c)

    def _deactivate(self, c):
        if c.active:
            self.ledger.decref(c.pages, c.gens, c.primary)
            c.active = False
            c.pages = c.gens = _EMPTY
            c.ver += 1
            if c.parked:
                c.parked = False
                self.n_parked -= 1

    def _tier(self, c) -> Optional[bool]:
        """True for a primary draft window, False for a secondary one."""
        cfg = self.cfg
        if c.end < cfg.min_len:
            return None
        if c.kind != CHUNK and c.sup <= cfg.draft_keep_back:
            return True
        if cfg.draft_secondary <= 0:
            return None
        if (
            c.anchor
            or c.kind == FORK
            or (c.kind == LEAF and c.sup <= cfg.draft_secondary)
        ):
            return False
        return None

    def _retier(self, c):
        if not c.active:
            return
        tier = self._tier(c)
        if tier is None:
            self._deactivate(c)
        elif not tier:
            self._demote_tier(c)

    def before_insert(self, req, key, prev: int, end: int):
        """Snapshot the pages already cached in [prev, end) of `key`, so pages
        the insert replaces or restores keep their host copies and owners."""
        if self.ledger is None or self.decode_guard:
            return None
        reach = min(end, getattr(req, "_kvr_reach", 0))
        if reach // self.ps <= prev // self.ps:
            return None
        from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams

        r = self.core.match_prefix(MatchPrefixParams(key=key))
        self.cache._apply_cache_actions(r.cache_actions)
        node = r.last_visited_node_id
        if node is None:
            return None
        path = self._path(node)
        lo, hi = prev // self.ps, path[-1].path_end // self.ps
        if hi <= lo:
            return None
        ls = self._resolve(path, lo, hi).copy()
        return ls, self.ledger.l_gen[ls].copy()

    def on_insert(
        self, req, node, incoming, tree_idx, prev, overlap, end, up_to, fork, snap=None
    ):
        """A request published [prev, end) of its row; `incoming` and `tree_idx`
        are its own and the tree's row indices for [0, end)."""
        if end <= 0 or not (self.tracks or self.decode_guard):
            return
        ps, cfg = self.ps, self.cfg
        prompt = len(req.origin_input_ids)
        if not self.decode_guard and end <= prev and getattr(req, "_kvr_end", 0) == end:
            # The release after a PD transfer republishes the same leaf.
            return
        req._kvr_end = end
        self.clock += 1
        if cfg.log_every and self.clock % cfg.log_every == 0:
            self.log_stats()
        if self.decode_guard:
            self._decode_insert(incoming, tree_idx, prev, overlap, end, prompt)
            return
        path = self._path(node)
        reach = prompt // ps * ps
        if fork and end < reach:
            kind = FORK
        elif up_to < prompt and not req.finished():
            kind = CHUNK
        else:
            kind = LEAF
        if self.ledger is not None:
            self._sync_insert(path, incoming, tree_idx, prev, overlap, end, snap)

        horizon = max(
            cfg.keep_back, cfg.draft_keep_back, cfg.sparse, cfg.draft_secondary
        )
        # A branch point is superseded by the request that publishes it. A
        # request's own output supersedes nothing.
        sup = reach - end if kind == FORK else 0
        front = max(end, reach) if kind == FORK else min(end, reach)
        if kind != CHUNK:
            for i in range(len(path) - 2, -1, -1):
                c = self.ckpts.get(path[i].node_id)
                if c is None:
                    continue
                if c.settled:
                    break
                dist = front - c.end
                if dist > c.sup:
                    c.sup = dist
                    self._retier(c)
                if dist > horizon:
                    c.settled = True

        c = self.ckpts.get(node)
        if c is None:
            c = self.ckpts[node] = _Ckpt(node, end, kind, self.clock)
            c.sup = sup
            self.stats["ckpts"] += 1
            if cfg.keep_back > 0:
                cover = []
                for i in range(len(path) - 1, -1, -1):
                    if path[i].path_end <= end - self.swa_window - ps:
                        break
                    cover.append(path[i].node_id)
                    self.cover.setdefault(path[i].node_id, []).append(c)
                c.cover = tuple(cover)
                if cfg.sparse > 0 and end >= cfg.min_len:
                    lo = end - (end - cfg.min_len) % cfg.sparse
                    c.anchor = True
                    for i in range(len(path) - 2, -1, -1):
                        if path[i].path_end < lo:
                            break
                        if path[i].node_id in self.ckpts:
                            c.anchor = False
                            break
        elif kind != CHUNK:
            if kind == LEAF or c.kind == CHUNK:
                c.kind = kind
            if kind == LEAF:
                c.sup, c.settled = 0, False
            c.t = self.clock
        if self.ledger is not None and kind != CHUNK:
            tier = self._tier(c)
            if tier is not None:
                self._activate(c, path, tier)

        if len(self.ckpts) + len(self.ncache) > self._gc_at:
            self._gc()

    def _fetch(self, tree_idx, incoming, start, p0, p1):
        ps = self.ps
        both = self._flush_with(
            [tree_idx[start * ps : p1 * ps : ps], incoming[p0 * ps : p1 * ps : ps]]
        )
        return both[: p1 - start], both[p1 - start :]

    def _sync_insert(self, path, incoming, tree_idx, prev, overlap, end, snap):
        """Bind fresh pages, relink replaced ones, and repair kept invalid pages."""
        ps, L = self.ps, self.ledger
        lo = max(0, end // ps - self.W - self.G)
        p0, p1, ov = prev // ps, end // ps, overlap // ps
        has_ov = ov > p0
        start = min(lo, p0) if has_ov else lo
        if start < p0:
            # Stop at the deepest node whose mapping is already known.
            for i in range(len(path) - 1, -1, -1):
                n = path[i]
                if n.path_end <= start * ps:
                    break
                if n.path_end <= p0 * ps and n.node_id in self.ncache:
                    start = n.path_end // ps
                    break
        if start >= p1:
            self._flush()
            return
        s0 = max(start, p0)
        tree, inc = self._fetch(tree_idx, incoming, start, s0, p1)
        if has_ov:
            n_ov = ov - p0
            t_ov, i_ov = tree[p0 - start : p0 - start + n_ov], inc[:n_ov]
            adopted = t_ov == i_ov
            if snap is not None and adopted.any():
                old, gens = snap
                k = min(len(old), n_ov)
                old, gens, d = old[:k], gens[:k], t_ov[:k]
                m = adopted[:k] & (L.l_gen[old] == gens) & (L.d2l[d] < 0)
                old, d = old[m], d[m]
                on_dev = L.l_dev[old] >= 0
                if on_dev.any():
                    L.move_dev(old[on_dev], d[on_dev])
                if (~on_dev).any():
                    L.bind_dev(
                        old[~on_dev], d[~on_dev], np.ones(int((~on_dev).sum()), bool)
                    )
                L.epoch += 1
                self.stats["relinked"] += len(old)
            if L.n_bad:
                kept = np.flatnonzero(~adopted)
                ls = L.d2l[t_ov[kept]]
                bad = ls >= 0
                bad[bad] = ~L.l_ok[ls[bad]]
                kept = kept[bad]
                if len(kept):
                    self._copy_draft(t_ov[kept], i_ov[kept])
                    L.set_ok(L.d2l[t_ov[kept]], True)
                    self.stats["repaired"] += len(kept)
        # Cache the mapping of every node fully inside the fetched span.
        ls_all = L.for_dev(tree)
        for i in range(len(path) - 1, -1, -1):
            n = path[i]
            a, b = n.path_start // ps, n.path_end // ps
            if a < start:
                break
            self._remember(n.node_id, n.path_end, ls_all[a - start : b - start])

    def _copy_draft(self, dst, src):
        """Copy whole draft pages between device pages in forward-stream order."""
        pool = self.draft_pool
        cc = self.cache.cache_controller
        stream = cc.write_fence_stream if cc is not None else self.forward_stream
        cur = torch.cuda.current_stream()
        hnd = pool.use_hnd
        if hnd:
            idx = [torch.from_numpy(np.asarray(x, dtype=np.int64)) for x in (dst, src)]
        else:
            idx = [self._rows(dst), self._rows(src)]
        tgt, srcl = (self._to_dev(t) for t in idx)
        run = stream if stream is not None else cur
        if run is not cur:
            run.wait_stream(cur)
            tgt.record_stream(run)
            srcl.record_stream(run)
        with torch.cuda.stream(run):
            for buf in (*pool.k_buffer, *pool.v_buffer):
                raw = buf.view(torch.uint8) if buf.dtype != torch.uint8 else buf
                raw[tgt] = raw[srcl]
        if self.mode != "null" or stream is None:
            # A PD transfer reads these pages without waiting on this stream.
            run.synchronize()
        elif run is not cur and not cc.forward_on_fence_stream:
            cur.wait_stream(run)

    def _decode_insert(self, incoming, tree_idx, prev, overlap, end, prompt):
        """Only the trailing window of a received prompt is known to be valid."""
        ps, L = self.ps, self.ledger
        p0, p1, ov = prev // ps, end // ps, overlap // ps
        if p1 <= p0:
            return
        cut = max(p0, min(p1, prompt // ps - self.W))
        stop = min(p1, max(cut, ov)) if L.n_bad else cut
        if stop <= p0:
            return
        tree, inc = self._fetch(tree_idx, incoming, p0, p0, stop)
        fresh = tree == inc
        k = cut - p0
        new_bad = tree[:k][fresh[:k]]
        if len(new_bad):
            L.set_ok(L.for_dev(new_bad), False)
        if stop > cut:
            kept = np.flatnonzero(~fresh[k:]) + k
            ls = L.d2l[tree[kept]]
            bad = ls >= 0
            bad[bad] = ~L.l_ok[ls[bad]]
            kept = kept[bad]
            if len(kept):
                self._copy_draft(tree[kept], inc[kept])
                L.set_ok(L.d2l[tree[kept]], True)
                self.stats["repaired"] += len(kept)

    def _gc(self):
        for node in [n for n in self.ckpts if not self._alive(n)]:
            self._forget(node)
        for node in [n for n in self.ncache if not self._alive(n)]:
            del self.ncache[node]
        self.heap = [
            h for h in self.heap if h[2] in self.ckpts and self.ckpts[h[2]].ver == h[1]
        ]
        heapq.heapify(self.heap)
        self._memo.clear()
        self._gc_at = max(16384, 2 * (len(self.ckpts) + len(self.ncache)))

    def _alive(self, node) -> bool:
        try:
            self.core.is_root(node)
            return True
        except KeyError:
            return False

    def _forget(self, node):
        c = self.ckpts.pop(node, None)
        if c is None:
            return
        self._deactivate(c)
        for n in c.cover:
            lst = self.cover.get(n)
            if lst is not None:
                lst.remove(c)
                if not lst:
                    del self.cover[n]

    # ------------------------------------------------------ SWA admission
    def _stale(self, c) -> bool:
        cfg = self.cfg
        if c.end < cfg.min_len or c.kind == CHUNK:
            return True
        return c.kind == LEAF and c.sup > cfg.keep_back

    def drop_swa(self, node, covered=(), internal=False) -> bool:
        """Whether the SWA rows leaving the device with `node` may be dropped."""
        cfg = self.cfg
        if not internal and self._decided == node:
            self._decided = None
            return False
        if cfg.keep_back <= 0 or self.decode_guard:
            return False
        cs = list(self.cover.get(node, ()))
        for n in covered:
            for c in self.cover.get(n, ()):
                if c not in cs:
                    cs.append(c)
        if not cs:
            self.stats["swa_unknown"] += 1
            return self._keep(node, internal)
        for c in cs:
            if not self._stale(c):
                c.saved = True
                self.stats["swa_kept"] += 1
                return self._keep(node, internal)
        for c in cs:
            if c.anchor:
                if not c.saved:
                    c.saved = True
                    self.stats["anchors"] += 1
                self.stats["swa_kept"] += 1
                if self.ledger is not None and not c.active and self._tier(c) is False:
                    self._activate(c, self._path(c.node), False)
                return self._keep(node, internal)
        self.stats["swa_dropped"] += 1
        return True

    def _keep(self, node, internal):
        # The backup that follows an internal eviction asks again.
        self._decided = node if internal else None
        return False

    # ------------------------------------------------------------- backup
    def _make_room(self, need: int, primary: bool) -> int:
        """Free up to `need` slots; returns how many are available."""
        L = self.ledger
        if L.avail() >= need:
            return need
        prot, pg = self._protect
        prot = prot[L.l_gen[prot] == pg]
        L.l_pin[prot] += 1
        try:
            L.reclaim_stale(need)
            self._evict(need, primary)
            if (
                L.avail() + L.held() < need
                and self.n_parked
                and (primary or self.clock - self._swept >= 256)
            ):
                # A page names one parked owner; sweep for the others.
                self._swept = self.clock
                for c in list(self.ckpts.values()):
                    if c.parked and (L.l_slot[self._live(c)] >= 0).any():
                        self._push(c)
                self._evict(need, primary)
        finally:
            L.l_pin[prot] -= 1
        if L.avail() < need and L.held():
            # Queued writes carry their draft rows only from submission on, and
            # one submission never reuses a slot, so held slots are free here.
            L.recycle()
        return min(need, L.avail())

    def _evict(self, need, primary):
        L = self.ledger
        while L.avail() + L.held() < need and self.heap:
            prio, ver, node = self.heap[0]
            if not primary and prio > _SECONDARY // 2:
                break
            heapq.heappop(self.heap)
            c = self.ckpts.get(node)
            if c is None or c.ver != ver or not c.active:
                continue
            ls = self._live(c)
            if not (L.l_slot[ls] >= 0).any():
                if len(ls):
                    c.parked = True
                    self.n_parked += 1
                    L.l_own[ls] = node
                else:
                    self._deactivate(c)
                continue
            self._deactivate(c)
            self.stats["evicted"] += 1
            L.reclaim_stale(need)

    def _take(self, ls, primary=True):
        """Allocate slots for wanted pages `ls`; returns the pages served."""
        if len(ls) == 0:
            return ls
        L = self.ledger
        ref = L.l_pri if primary else L.l_ref
        ls = ls[ref[ls] > 0]
        if len(ls) == 0:
            return ls
        L.l_pin[ls] += 1
        try:
            n = self._make_room(len(ls), primary)
        finally:
            L.l_pin[ls] -= 1
        if n < len(ls):
            if primary:
                self.stats["no_room"] += len(ls)
            return _EMPTY
        # Making room may have evicted the last owner of some of these pages.
        ls = ls[ref[ls] > 0]
        if len(ls) == 0:
            return ls
        L.take_slots(ls)
        if self.n_parked:
            own = L.l_own[ls]
            for node in np.unique(own[own >= 0]).tolist():
                c = self.ckpts.get(node)
                if c is not None and c.parked:
                    self._push(c)
            L.l_own[ls] = -1
        return ls

    def backup(self, node, device_value):
        """A FULL backup of `node` was just queued; its draft rows join it
        when the write queue is submitted."""
        op = self.cache.cache_controller.write_queue[-1]
        self._pending.append(op)

    def _start_writing(self):
        if self._pending:
            self._attach_backups()
        self._submit()

    def _attach_backups(self):
        """Bind the host copies of every queued FULL backup and attach one
        transfer for their wanted draft rows."""
        ops, self._pending = self._pending, []
        ps, L = self.ps, self.ledger
        ls = L.for_dev(self._flush_with([op.device_indices[::ps] for op in ops]))
        host = [op.host_indices[::ps] for op in ops]
        h = host[0] if len(host) == 1 else torch.cat(host)
        L.bind_host(ls, (h // ps).numpy().astype(np.int32))
        cand = ls[(L.l_ref[ls] > 0) & L.l_ok[ls] & (L.l_slot[ls] < 0)]
        want = _EMPTY
        if len(cand):
            pri = L.l_pri[cand] > 0
            want = self._take(cand[pri], True)
            # Survivors of `want` keep a primary owner, which the secondary
            # pass cannot evict.
            want2 = self._take(cand[~pri], False)
            self.stats["backed"] += len(want)
            self.stats["backed2"] += len(want2)
            if len(want2):
                want = np.concatenate([want, want2])
        self.stats["skipped"] += len(ls) - len(want)
        if len(want):
            op = ops[-1]
            op.pool_transfers = list(op.pool_transfers or []) + [self._xfer(want)]

    def _solo_op(self, ls):
        from sglang.srt.managers.cache_controller import CacheOperation

        op = CacheOperation(
            torch.empty((0,), dtype=torch.int64),
            torch.empty((0,), dtype=torch.int64, device=self.device),
            -1,
            pool_transfers=[self._xfer(ls)],
        )
        op.node_ids = []
        return op

    def _backfill(self, ls):
        """Save draft rows of dual-resident pages that became wanted after
        their FULL backup; a later demote writes nothing for them."""
        want = self._take(ls, True)
        if len(want) == 0:
            return
        cache, cc = self.cache, self.cache.cache_controller
        cc.write_queue.append(self._solo_op(want))
        if cache._can_fence_write_back_on_streams():
            cache._fence_write_back_on_streams()
        else:
            cache.writing_check(write_back=True)
            for ack in cc.ack_write_queue:
                ack.finish_event.synchronize()
                cache._log_write_ack_metrics(ack)
            cc.ack_write_queue.clear()
        self.stats["backfilled"] += len(want)

    # --------------------------------------------------------------- load
    def begin_load(self, node) -> bool:
        """Pin the draft window of `node` while its load-back makes room."""
        if self.ledger is None or self.decode_guard or self.core.is_root(node):
            return True
        path = self._path(node)
        ls = self._window(path, path[-1].path_end)
        if not self.ledger.valid(ls).all():
            self.stats["refused"] += 1
            return False
        self._protect = (ls, self.ledger.l_gen[ls].copy())
        return True

    def refuse(self):
        self.stats["refused"] += 1

    def load(self, node, host_indices, device_indices):
        """Attach draft restores to the load just queued for `node`."""
        if host_indices.numel() == 0:
            return
        L = self.ledger
        h = self._pages(host_indices)
        d = self._flush_with([device_indices[:: self.ps]])
        ls = L.for_host(h)
        ok = L.l_slot[ls] >= 0
        L.bind_dev(ls, d, ok)
        got = ls[ok]
        self.stats["loaded"] += len(got)
        self.stats["unloaded"] += len(ls) - len(got)
        if len(got):
            op = self.cache.cache_controller.load_queue[-1]
            op.pool_transfers = list(op.pool_transfers or []) + [self._xfer(got)]
            L.l_pin[got] += 1
            self._inflight.setdefault(node, []).append((got, L.l_gen[got].copy()))

    def load_done(self, node):
        for ls, gens in self._inflight.pop(node, ()):
            self.ledger.l_pin[ls[self.ledger.l_gen[ls] == gens]] -= 1


def maybe_create(cache) -> Optional[KVRetention]:
    cfg = RetentionConfig.from_env()
    if not cfg.enabled:
        return None
    from sglang.srt.runtime_context import get_disagg, get_memory, get_parallel

    mode = get_disagg().disaggregation_mode
    if mode == "decode" and (cfg.draft_ratio <= 0 or cache.disable):
        return None
    if mode == "prefill" and cfg.keep_back <= 0 and cfg.draft_ratio <= 0:
        return None
    why = None
    if cache.disable or len(cache.window_slots()) != 1 or cache.is_mamba_enabled:
        why = "needs a FULL + single-window tree"
    elif (
        cache.tree_core.is_eagle
        or cache.enable_session_radix_cache
        or cache.pp_size > 1
        or get_parallel().dcp_enabled
    ):
        why = "unsupported with EAGLE keys, session caching, PP or DCP"
    elif (
        get_memory().enable_unified_memory
        or cache.token_to_kv_pool_allocator.hands_out_virtual_ids
    ):
        why = "unsupported with unified memory"
    elif cache.linker is not None or cache.evicts_by_joint_lru:
        why = "unsupported with an external linker or joint LRU"
    elif (
        mode != "null"
        and cfg.draft_ratio > 0
        and get_disagg().disaggregation_transfer_backend
        not in ("mooncake", "mooncake_tcp", "fake")
    ):
        why = "window-scoped draft KV under PD needs the mooncake backend"
    elif mode == "decode":
        if cache.cache_controller is not None:
            why = "unsupported with decode-side HiCache"
    elif cache.cache_controller is None or not cache.is_write_back:
        why = "needs --hicache-write-policy write_back"
    elif (
        cache.enable_storage
        or cache.buffer_pipeline is not None
        or get_memory().hicache_storage_backend
    ):
        why = "unsupported with an L3 storage backend"
    elif cache.cache_controller.io_backend != "kernel" or cache.sidecar_pool_specs:
        why = "needs the kernel IO backend and no other sidecars"
    if why is not None:
        raise ValueError(
            f"SGLANG_OPT_KV_RETAIN_*/SGLANG_OPT_HICACHE_DRAFT_WINDOW_RATIO: {why}"
        )
    r = KVRetention(cache, cfg, mode)
    logger.info("kv_retention enabled: %s", cfg)
    return r


def check_draft_pool(pool):
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

    if type(pool) is not MHATokenToKVPool or pool.kv_cache_layout not in ("nhd", "hnd"):
        raise ValueError(
            "SGLANG_OPT_HICACHE_DRAFT_WINDOW_RATIO needs a plain MHA draft pool, "
            f"got {type(pool).__name__}."
        )


def finish_setup(cache, draft_plan, forward_stream=None):
    """After the cache is built: install the decode guard, or confirm the
    draft window was attached."""
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    cfg = RetentionConfig.from_env()
    if not isinstance(cache, UnifiedRadixCache):
        raise ValueError("kv_retention needs UnifiedRadixCache.")
    if cache.kv_retention is None:
        cache.kv_retention = maybe_create(cache)
    r = cache.kv_retention
    if r is None or cfg.draft_ratio <= 0 or r.ledger is not None:
        return
    pages = getattr(draft_plan, "window_pages", 0)
    if r.mode != "decode" or pages <= 0:
        raise ValueError(
            "SGLANG_OPT_HICACHE_DRAFT_WINDOW_RATIO needs a sidecar draft KV pool."
        )
    pool = draft_plan.window_pool
    check_draft_pool(pool)
    r.attach_decode_guard(pool, pool.size, pages, forward_stream)
