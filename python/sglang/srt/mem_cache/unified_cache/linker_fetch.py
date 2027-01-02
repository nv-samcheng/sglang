"""Cheaper read path for the direct external cache linker in prefetch mode.

Restoring a long prefix on the stock path spends much of its time in Python:
the lookup issues its existence queries one after another and scans every
candidate window in a loop, and the load builds one address per page and layer
before the first read starts.

``SGLANG_OPT_LINKER_FETCH=1`` returns the same restorable prefixes, leases the
same keys and moves the same bytes to the same addresses:

* :meth:`Fetcher.lookup` queries all pools at once in parallel slices,
  evaluates the hit policies in numpy and then leases the chosen window, as
  ``MooncakeStore.batch_exists_v2`` does.
* :meth:`Fetcher.load` reads page indices back once and lets each I/O thread
  build the addresses of its own slice, so the first reads start at once.
* :class:`FetchAgreement` carries the cross-rank agreement on the prefix and on
  load progress over shared memory when ``SGLANG_OPT_SCHEDULER_SHM_SYNC``
  allows it.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, wait

import numpy as np
import torch

from sglang.srt.mem_cache.hicache_storage import PoolHitPolicy, PoolTransfer

logger = logging.getLogger(__name__)

LOOKUP_SLICES = 8
LOOKUP_MIN_KEYS = 128  # fewest keys in one lookup slice
LOAD_THREADS = 12
LOAD_CHUNK = 128  # most objects in one read call
# Prefetches one exchange may cover; their progress travels as bitmasks.
PROGRESS_LIMIT = 32


class _Layout:
    """Addresses of the per-layer ranges that make up one object of a pool."""

    def __init__(self, entry, prefix: str, suffix: str):
        table = np.array(
            [m for component in entry.buffer_meta for m in component], dtype=np.int64
        )
        self.name = entry.name
        self.base = table[:, 0].copy()
        self.stride = table[:, 1].copy()
        self.sizes = table[:, 2].tolist()
        self.nbytes = sum(self.sizes)
        self.page = entry.page_size
        self.span = entry._row_span
        self.rows = entry._row_count
        self.ramp = np.arange(self.page, dtype=np.int64)
        self.prefix, self.suffix = prefix, suffix

    def keys(self, hashes) -> list[str]:
        prefix, suffix = self.prefix, self.suffix
        if prefix:
            return [prefix + h + suffix for h in hashes]
        return [h + suffix for h in hashes]

    def starts(self, slots: np.ndarray, count: int) -> np.ndarray:
        """First row of each page, checked like ``DevicePoolEntry._rows``."""
        if slots.size != count * self.page:
            raise ValueError(
                f"Pool {self.name} got {slots.size} indices for {count} pages."
            )
        pages = slots.reshape(count, self.page)
        starts = pages[:, 0]
        if (starts % self.page).any() or not np.array_equal(
            pages, starts[:, None] + self.ramp
        ):
            raise ValueError(f"Pool {self.name} requires aligned contiguous pages.")
        rows = starts // self.page if self.span == 1 else starts
        if rows.min() < 0 or rows.max() + self.span > self.rows:
            raise ValueError(f"Pool {self.name} row range exceeds its buffers.")
        return rows

    def grid(self, rows: np.ndarray) -> np.ndarray:
        return rows[:, None] * self.stride + self.base


def _unsupported(linker) -> str | None:
    storage = linker.storage
    for attr in (
        "_get_hybrid_page_component_keys",
        "_get_batch_zero_copy_impl",
        "_batch_exist",
        "batch_exists_v2",
        "use_probe_key",
    ):
        if not hasattr(storage, attr):
            return f"storage lacks {attr}"
    if linker.load_mode != "prefetch":
        return "load mode"
    if linker.staging is not None or linker.pp_stage_suffixes is not None:
        return "staged or pipelined linker"
    if getattr(storage, "unified_suffixes", None) is not None:
        return "unified keys"
    if getattr(linker.pool_group, "kv_buffer", 0) is not None:
        return "pool group"
    for entry in linker.pools.values():
        if (
            not getattr(entry, "packed", False)
            or entry.placement is not None
            or entry._index_mapper is not None
            # Stock reads single-range objects through another call.
            or len(entry.kv_buffer) < 2
        ):
            return f"pool {entry.name} layout"
    return None


def _present(reply, count: int) -> np.ndarray:
    state = np.asarray(reply, dtype=np.int64)
    if state.shape != (count,):
        raise RuntimeError("Mooncake existence query returned a short reply")
    return state == 1


def restorable_prefixes(n: int, pools) -> list[int]:
    """``MooncakeStore.batch_exists_v2``'s verdict for one key per page.

    ``pools`` holds (hit policy, window pages, presence of the n pages).
    """
    limit = n
    for policy, _, present in pools:
        if policy == PoolHitPolicy.ALL_PAGES:
            missing = np.flatnonzero(~present[:limit])
            if missing.size:
                limit = int(missing[0])
    if not limit:
        return []
    ok = np.ones(limit, dtype=bool)
    ends = np.arange(1, limit + 1)
    for policy, window, present in pools:
        if policy == PoolHitPolicy.TRAILING_PAGES:
            gaps = np.concatenate(([0], np.cumsum(~present[:limit])))
            ok &= gaps[ends] == gaps[np.maximum(ends - window, 0)]
    return ends[ok].tolist()


class Fetcher:
    """Lookup and load bodies of one linker."""

    def __init__(self, linker):
        self.linker = linker
        self.storage = linker.storage
        prefix = self.storage.config_prefix
        prefix = "" if prefix is None else f"{prefix}_"
        self.layouts = {}
        for name, entry in linker.pools.items():
            (probe,), mult = self.storage._get_hybrid_page_component_keys(
                ["\0"], PoolTransfer(name=name, keys=["\0"])
            )
            assert mult == 1 and probe.startswith("\0")
            self.layouts[name] = _Layout(entry, prefix, probe[1:])
        buffer = next(iter(linker.pools.values())).kv_buffer[0]
        self.cuda = buffer.is_cuda
        self.device = buffer.device
        self.stream = None
        self.host_idx = None
        if self.cuda:
            with torch.cuda.device(self.device):
                self.stream = torch.cuda.Stream(device=self.device)
        self.look_pool = ThreadPoolExecutor(
            LOOKUP_SLICES, thread_name_prefix="linker-look"
        )
        self.io_pool = ThreadPoolExecutor(
            LOAD_THREADS,
            thread_name_prefix="linker-fetch",
            initializer=(
                (lambda: torch.cuda.set_device(self.device)) if self.cuda else None
            ),
        )

    def close(self) -> None:
        self.look_pool.shutdown()
        self.io_pool.shutdown()

    # ---- lookup ----

    def _query(self, calls) -> list[np.ndarray]:
        """Run [(fn, keys)] concurrently, slicing long key lists."""
        total = sum(len(keys) for _, keys in calls)
        step = max(LOOKUP_MIN_KEYS, -(-total // LOOKUP_SLICES))
        parts = [
            (i, fn, keys[a : a + step])
            for i, (fn, keys) in enumerate(calls)
            for a in range(0, len(keys), step)
        ]
        if len(parts) <= 1:
            replies = [fn(keys) for _, fn, keys in parts]
        else:
            futures = [self.look_pool.submit(fn, keys) for _, fn, keys in parts[:-1]]
            try:
                last = parts[-1][1](parts[-1][2])
                replies = [f.result() for f in futures] + [last]
            finally:
                wait(futures)
        out = [[] for _ in calls]
        for (i, _, keys), reply in zip(parts, replies):
            out[i].append(_present(reply, len(keys)))
        return [np.concatenate(p) if p else np.zeros(0, bool) for p in out]

    def lookup(self, hashes: list[str], transfers) -> list[int]:
        n = len(hashes)
        for t in transfers:
            if t.hit_policy not in (
                PoolHitPolicy.ALL_PAGES,
                PoolHitPolicy.TRAILING_PAGES,
            ):
                return self._stock_lookup(hashes, transfers)
        lease = self.storage._batch_exist
        probe = self.storage.use_probe_key
        full, tail = [], []
        for t in transfers:
            window = max(1, len(t.keys) if t.keys else 1)
            item = (t, window, self.layouts[t.name].keys(hashes))
            if probe and t.hit_policy == PoolHitPolicy.TRAILING_PAGES:
                tail.append(item)
            else:
                full.append(item)
        calls = [(lease, [k for _, _, ks in full for k in ks])]
        if tail:
            calls.append(
                (
                    self.storage.store.batch_probe_key,
                    [k for _, _, ks in tail for k in ks],
                )
            )
        pools = []
        for items, state in zip((full, tail), self._query(calls)):
            for i, (t, window, _) in enumerate(items):
                pools.append((t.hit_policy, window, state[i * n : (i + 1) * n]))
        found = restorable_prefixes(n, pools)
        if found and tail:
            end = found[-1]
            window = [
                k
                for t, _, ks in tail
                for k in ks[max(0, end - len(t.keys or ())) : end]
            ]
            if window and not _present(lease(window), len(window)).all():
                # Evicted since the probe: look up again, leasing every page.
                return self._stock_lookup(hashes, transfers, probe=False)
        return found

    def _stock_lookup(self, hashes, transfers, probe=True) -> list[int]:
        result = self.storage.batch_exists_v2(hashes, transfers, probe=probe)
        return result.restorable_prefix_pages or []

    # ---- load ----

    def _read_indices(self, tensors: list) -> list[np.ndarray]:
        if not self.cuda or not any(t.is_cuda for t in tensors):
            return [
                t.detach().to("cpu", torch.int64).flatten().numpy() for t in tensors
            ]
        total = sum(t.numel() for t in tensors)
        if self.host_idx is None or self.host_idx.numel() < total:
            self.host_idx = torch.empty(
                max(total, 1 << 18), dtype=torch.int64, pin_memory=True
            )
        host = self.host_idx
        offset = 0
        bounds, keep = [], []
        with torch.cuda.stream(self.stream):
            for t in tensors:
                n = t.numel()
                t = t.detach().flatten().to(torch.int64)
                keep.append(t)
                host[offset : offset + n].copy_(t, non_blocking=True)
                bounds.append((offset, offset + n))
                offset += n
        self.stream.synchronize()
        view = host.numpy()
        return [view[a:b] for a, b in bounds]

    def groups(self, transfers):
        """[(layout, hashes, first row of each page)] for resolved transfers."""
        live = [t for t in transfers if t.keys]
        # Pools that follow the same source share one index tensor.
        unique = {}
        for t in live:
            unique.setdefault((t.host_indices.data_ptr(), t.host_indices.numel()), t)
        host = dict(
            zip(unique, self._read_indices([t.host_indices for t in unique.values()]))
        )
        out, checked = [], {}
        for t in live:
            layout = self.layouts[t.name]
            ident = (t.host_indices.data_ptr(), t.host_indices.numel())
            memo = (ident, len(t.keys), layout.page, layout.span, layout.rows)
            rows = checked.get(memo)
            if rows is None:
                rows = checked[memo] = layout.starts(host[ident], len(t.keys))
            out.append((layout, t.keys, rows))
        return out

    def load(self, transfers) -> bool:
        """Read every object of ``transfers``; True when all bytes landed."""
        if self.cuda:
            torch.cuda.set_device(self.device)
        groups = self.groups(transfers)
        total = sum(len(ks) for _, ks, _ in groups)
        if not total:
            return True
        step = min(LOAD_CHUNK, -(-total // LOAD_THREADS))
        futures = []
        try:
            for chunk in _split(groups, step):
                futures.append(self.io_pool.submit(self._read, chunk))
            return all([f.result() for f in futures])
        finally:
            # The caller may release the destination rows once this returns.
            wait(futures)

    def _read(self, chunk) -> bool:
        keys, ptrs, sizes, want = [], [], [], []
        for layout, hashes, rows in chunk:
            n = len(hashes)
            keys += layout.keys(hashes)
            ptrs += layout.grid(rows).tolist()
            sizes += [layout.sizes] * n
            want += [layout.nbytes] * n
        # Require every byte of every layer, including short reads.
        return list(self.storage._get_batch_zero_copy_impl(keys, ptrs, sizes)) == want


def _split(groups, step: int) -> list[list]:
    chunks, current, room = [], [], step
    for layout, ks, rows in groups:
        at = 0
        while at < len(ks):
            take = min(room, len(ks) - at)
            current.append((layout, ks[at : at + take], rows[at : at + take]))
            at += take
            room -= take
            if not room:
                chunks.append(current)
                current, room = [], step
    if current:
        chunks.append(current)
    return chunks


class FetchAgreement:
    """Cross-rank agreement for prefetches over the shared-memory exchange.

    Each method returns what the stock MIN reduction returns, or None when the
    caller must run that reduction. Whether a call uses the exchange depends
    only on state all ranks share.
    """

    def __init__(self, wrapper):
        self.wrapper = wrapper
        self.exchange = None
        self.resolved = False

    def _exchange(self):
        # Collective on first use; every rank reaches it in the same step.
        if not self.resolved:
            from sglang.srt.managers.scheduler_components.shm_tag_exchange import (
                get_shm_exchange,
            )

            cache = self.wrapper.cache
            groups = [
                g
                for g in (cache.attn_cp_group, cache.attn_tp_group)
                if g is not None and torch.distributed.get_world_size(group=g) > 1
            ]
            if len(groups) <= 1:
                group = (
                    groups[0]
                    if groups
                    else (cache.tp_group if cache.tp_world_size > 1 else None)
                )
                self.exchange = get_shm_exchange(
                    group, "lnkget", multihost=True, width=2
                )
            self.resolved = True
        return self.exchange

    def pair(self, a: bool, b: bool):
        """Both flags ANDed over ranks."""
        exchange = self._exchange()
        if exchange is None:
            return None
        bits = int(a) | int(b) << 1
        for (row,) in exchange.allgather((bits,)):
            bits &= row
        return bits & 1, bits >> 1 & 1

    def progress(self, pending):
        """Per-prefetch (done, landed), each ANDed over ranks."""
        if len(pending) > PROGRESS_LIMIT:
            return None
        exchange = self._exchange()
        if exchange is None:
            return None
        done = landed = 0
        for i, (_, state) in enumerate(pending):
            d, ok = self.wrapper._load_progress(state)
            done |= d << i
            landed |= ok << i
        for d, ok in exchange.allgather((done, landed)):
            done &= d
            landed &= ok
        return [(done >> i & 1, landed >> i & 1) for i in range(len(pending))]

    def prefix(self, restorable, num_pages: int):
        """(agreed, longest) when every rank's longest prefix is the same.

        That prefix is then in every rank's set, so it is the longest of their
        intersection whatever else the sets hold.
        """
        exchange = self._exchange()
        if exchange is None:
            return None
        longest = max((p for p in restorable if 0 < p <= num_pages), default=0)
        for (other,) in exchange.allgather((longest,)):
            if other != longest:
                return None
        return longest, longest


def make_fetcher(linker):
    """The fetcher for this linker, or None to keep the stock read path."""
    reason = _unsupported(linker)
    if reason is not None:
        logger.warning("SGLANG_OPT_LINKER_FETCH keeps the stock read path: %s", reason)
        return None
    fetcher = Fetcher(linker)
    logger.info("Linker fast fetch on")
    return fetcher


def make_agreement(wrapper):
    if getattr(wrapper.cache_linker, "fetcher", None) is None:
        return None
    return FetchAgreement(wrapper)
