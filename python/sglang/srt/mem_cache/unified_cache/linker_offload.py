"""Lower-interference write path for the direct external cache linker.

A write-through offload starts right after a prefill, beside the first decode
steps of the same request. On the stock path those steps pay one or two gloo
reductions each until the write commits, and contend for the GIL with the
writer thread, which builds per-range metadata in Python for every tree node.

``SGLANG_OPT_LINKER_OFFLOAD=1`` replaces both. Keys, stored bytes and the order
of acknowledgements stay the same:

* :class:`OffloadCommitter` settles finished offloads every few steps with one
  exchange that carries the count and the results, over shared memory when
  ``SGLANG_OPT_SCHEDULER_SHM_SYNC`` allows it.
* :class:`OffloadWriter` writes every queued offload with one existence query
  and one put per chunk, reads page indices back once on a private stream and
  builds addresses in numpy.
"""

from __future__ import annotations

import logging
import time
from queue import Empty

import numpy as np
import torch

logger = logging.getLogger(__name__)

# Offloads one commit round may settle; their results travel as a bitmask.
COMMIT_LIMIT = 32
_GLOO_LIMIT = 16
_MERGE_LIMIT = 256
# A late commit only keeps written nodes locked a little longer.
POLL_EVERY = 8
EAGER_BACKLOG = 16


class OffloadCommitter:
    """Settles finished offloads identically on every rank of the cache group.

    Whether a call enters the exchange depends only on state all ranks share.
    """

    def __init__(self, cache):
        self.cache = cache
        self.calls = 0
        self.exchange = None
        self.resolved = False

    def _exchange(self):
        # Collective on first use; every rank commits in the same step.
        if not self.resolved:
            from sglang.srt.managers.scheduler_components.shm_tag_exchange import (
                get_shm_exchange,
            )

            cache = self.cache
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
                    group, "lnkoff", multihost=True, width=2
                )
            self.resolved = True
        return self.exchange

    def commit(self) -> None:
        cache = self.cache
        linker = cache.linker
        self.calls += 1
        if self.calls % POLL_EVERY and len(linker.pending_offloads) <= EAGER_BACKLOG:
            return
        results = linker.cache_linker.offload_results
        limit = min(COMMIT_LIMIT, len(linker.pending_offloads))
        with results.mutex:
            local = [results.queue[i] for i in range(min(limit, len(results.queue)))]
        exchange = self._exchange()
        if exchange is not None:
            mask = 0
            for i, ok in enumerate(local):
                if ok:
                    mask |= 1 << i
            count, agreed = len(local), mask
            for n, bits in exchange.allgather((count, mask)):
                count = min(count, n)
                agreed &= bits
            successes = [bool(agreed >> i & 1) for i in range(count)]
        else:
            row = [0] * (_GLOO_LIMIT + 1)
            row[0] = min(len(local), _GLOO_LIMIT)
            for i in range(row[0]):
                row[i + 1] = int(bool(local[i]))
            packed = torch.tensor(row, dtype=torch.int, device="cpu")
            cache._all_reduce_attn_groups(packed, torch.distributed.ReduceOp.MIN)
            row = packed.tolist()
            count = row[0]
            successes = [bool(v) for v in row[1 : count + 1]]
        if count:
            linker.take_completed_offloads(count)
            linker.commit_completed_offloads(successes)


def make_committer(cache, cache_linker):
    """The committer for this cache, or None to keep the stock commit."""
    if not getattr(cache_linker, "fast_offload", False) or cache.pp_size > 1:
        return None
    return OffloadCommitter(cache)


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
        self.single = len(self.sizes) == 1
        self.page = entry.page_size
        self.span = entry._row_span
        self.rows = entry._row_count
        self.ramp = np.arange(self.page, dtype=np.int64)
        self.prefix, self.suffix = prefix, suffix

    def keys(self, hashes) -> list[str]:
        prefix, suffix = self.prefix, self.suffix
        return [f"{prefix}{h}{suffix}" for h in hashes]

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
        "_put_batch_zero_copy_impl",
        "_batch_exist",
        "_can_use_group_semantics",
    ):
        if not hasattr(storage, attr):
            return f"storage lacks {attr}"
    if storage._can_use_group_semantics():
        return "group semantics"
    if getattr(storage, "unified_suffixes", None) is not None:
        return "unified keys"
    for entry in linker.pools.values():
        if not getattr(entry, "packed", False) or entry.placement is not None:
            return f"pool {entry.name} layout"
    return None


class OffloadWriter:
    """Body of the linker's offload thread."""

    def __init__(self, linker):
        from sglang.srt.mem_cache.hicache_storage import PoolTransfer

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
        # The stock path puts this many pages of each pool per call.
        self.step = linker.offload_chunk_pages * 2 or 1 << 30
        buffer = next(iter(linker.pools.values())).kv_buffer[0]
        self.cuda = buffer.is_cuda
        self.device = buffer.device
        self.stream = None
        self.host_idx = None
        if self.cuda:
            with torch.cuda.device(self.device):
                self.stream = torch.cuda.Stream(device=self.device)
                forward = getattr(linker, "forward_stream", None)
                while forward is not None and (
                    self.stream.cuda_stream == forward.cuda_stream
                ):
                    self.stream = torch.cuda.Stream(device=self.device)

    def run(self) -> None:
        queue = self.linker.offload_queue
        if self.cuda:
            torch.cuda.set_device(self.device)
        stop = False
        while not stop:
            task = queue.get()
            if task is None:
                queue.task_done()
                return
            tasks = [task]
            start = time.perf_counter()
            try:
                # Waiting for the forward in flight also lets the other nodes
                # of the same insert arrive.
                task[2].synchronize()
                stop = self._gather(queue, tasks)
                for t in tasks[1:]:
                    t[2].synchronize()
                start = time.perf_counter()
                results = self._write(tasks)
            except BaseException:
                logger.exception("Mooncake offload failed")
                results = [False] * len(tasks)
            try:
                self._finish(tasks, results, time.perf_counter() - start)
            finally:
                for _ in tasks:
                    queue.task_done()

    def _gather(self, queue, tasks) -> bool:
        """Take the offloads queued behind ``tasks[0]``; True at shutdown."""
        session = tasks[0][3]
        while len(tasks) < _MERGE_LIMIT:
            # This thread is the only consumer, so the head stays put.
            with queue.mutex:
                if not queue.queue:
                    return False
                nxt = queue.queue[0]
            if nxt is not None and nxt[3] != session:
                return False
            try:
                nxt = queue.get_nowait()
            except Empty:
                return False
            if nxt is None:
                queue.task_done()
                return True
            tasks.append(nxt)
        return False

    def _finish(self, tasks, results, spent: float) -> None:
        linker = self.linker
        if linker.trace:
            pages = {}
            for task in tasks:
                for t in task[0]:
                    if t.keys:
                        pages[t.name] = pages.get(t.name, 0) + len(t.keys)
            logger.info(
                "linker_trace offload %s ok=%s ms=%.2f ops=%d",
                " ".join(f"{name}={n}" for name, n in pages.items()),
                all(results),
                spent * 1e3,
                len(tasks),
            )
        for task, ok in zip(tasks, results):
            if ok:
                linker.stats["offload"] += 1
                if linker.stats["offload"] == 1:
                    logger.info("Mooncake direct linker offload: tokens=%d", task[1])
            linker.offload_results.put(ok)

    def _read_indices(self, tensors: list) -> list[np.ndarray]:
        """Host copies of distinct index tensors, with one device sync."""
        if not self.cuda or not any(t.is_cuda for t in tensors):
            return [t.detach().to(torch.int64).flatten().numpy() for t in tensors]
        total = sum(t.numel() for t in tensors)
        if self.host_idx is None or self.host_idx.numel() < total:
            self.host_idx = torch.empty(
                max(total, 1 << 16), dtype=torch.int64, pin_memory=True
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

    def _write(self, tasks) -> list[bool]:
        parts = []  # (task index, layout, keys, index tensor)
        for i, task in enumerate(tasks):
            for t in task[0]:
                if t.keys:
                    layout = self.layouts[t.name]
                    parts.append((i, layout, layout.keys(t.keys), t.host_indices))
        results = [True] * len(tasks)
        if not parts:
            return results
        keys = [k for _, _, ks, _ in parts for k in ks]
        if len(set(keys)) != len(keys):
            if len(tasks) == 1:
                return [self._write_stock(tasks[0])]
            # One put must not repeat a key; write these offloads in order.
            return [self._write([task])[0] for task in tasks]

        exists = list(self.storage._batch_exist(keys))
        if len(exists) != len(keys):
            raise RuntimeError("Mooncake existence query returned a short reply")
        some = 1 in exists

        todo = []
        offset = 0
        for i, layout, ks, src in parts:
            n = len(ks)
            pick = None
            if some:
                state = exists[offset : offset + n]
                offset += n
                if 1 in state:
                    pick = np.flatnonzero(np.asarray(state) != 1)
                    if not pick.size:
                        continue
            todo.append((i, layout, ks, src, pick))
        if not todo:
            return results

        # Pools that follow the same source share one index tensor.
        unique = {}
        for _, _, _, src, _ in todo:
            unique.setdefault((src.data_ptr(), src.numel()), src)
        order = list(unique)
        host = dict(zip(order, self._read_indices([unique[k] for k in order])))

        groups = []  # (task index, layout, keys, rows)
        checked = {}
        for i, layout, ks, src, pick in todo:
            ident = (src.data_ptr(), src.numel())
            memo = (ident, layout.page, layout.span, layout.rows)
            rows = checked.get(memo)
            if rows is None:
                rows = checked[memo] = layout.starts(host[ident], len(ks))
            if pick is not None:
                ks = [ks[j] for j in pick.tolist()]
                rows = rows[pick]
            groups.append((i, layout, ks, rows))

        session = tasks[0][3] if self.storage._supports_session_ids else None
        for chunk in _split(groups, self.step):
            for i in self._put(chunk, session):
                results[i] = False
        return results

    def _write_stock(self, task) -> bool:
        from sglang.srt.mem_cache.hicache_storage import HiCacheStorageExtraInfo

        transfers, _, _, session = task
        extra = (
            HiCacheStorageExtraInfo(extra_info={"session_id": session})
            if session
            else None
        )
        ok = True
        for batch in self.linker._offload_batches([t for t in transfers if t.keys]):
            reply = self.storage.batch_set_v2(batch, extra)
            ok &= all(all(r) for r in reply.values())
        return ok

    def _put(self, chunk, session) -> set:
        """Put one chunk; returns the indices of the tasks that lost a page."""
        keys, ptrs, sizes = [], [], []
        flat = all(layout.single for _, layout, _, _ in chunk)
        for _, layout, ks, rows in chunk:
            keys.extend(ks)
            grid = layout.grid(rows)
            if flat:
                ptrs.extend(grid[:, 0].tolist())
                sizes.extend([layout.nbytes] * len(ks))
            else:
                ptrs.extend(grid.tolist())
                sizes.extend([layout.sizes] * len(ks))
        reply = list(
            self.storage._put_batch_zero_copy_impl(
                keys,
                ptrs,
                sizes,
                None,
                session_ids=[session] * len(keys) if session else None,
            )
        )
        if len(reply) != len(keys):
            return {g[0] for g in chunk}
        failed = set()
        if any(reply):
            at = 0
            for i, _, ks, _ in chunk:
                if any(reply[at : at + len(ks)]):
                    failed.add(i)
                at += len(ks)
        return failed


def _split(groups, step: int) -> list[list]:
    chunks, current, room = [], [], step
    for i, layout, ks, rows in groups:
        at = 0
        while at < len(ks):
            take = min(room, len(ks) - at)
            if take == len(ks):
                current.append((i, layout, ks, rows))
            else:
                current.append((i, layout, ks[at : at + take], rows[at : at + take]))
            at += take
            room -= take
            if not room:
                chunks.append(current)
                current, room = [], step
    if current:
        chunks.append(current)
    return chunks


def make_writer(linker):
    """The writer for this linker, or None to keep the stock loop."""
    reason = _unsupported(linker)
    if reason is not None:
        logger.warning("SGLANG_OPT_LINKER_OFFLOAD keeps the stock writer: %s", reason)
        return None
    return OffloadWriter(linker)
