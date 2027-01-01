"""Extend HiCache host pools with host DRAM of other nodes in the same NVLink domain.

A lender process on each lending host (typically a PD decode host, whose DRAM
is otherwise idle) allocates pinned host memory with cuMemCreate on a host NUMA
node and exports CUDA fabric handles. A borrowing rank maps those chunks into
its GPU's address space. Each K or V plane of a host pool lives either in that
remote memory or in ordinary pinned local memory, and the HiCache transfer
kernels copy through both unchanged. Cache policy, eviction and load-back stay those of
an ordinary L2 pool, and bytes are copied verbatim.

Lender:  python3 fabric_host.py --gb 600 --port 18950
         (or SGLANG_OPT_HICACHE_FABRIC_LEND_GB on the lending server)
Borrower: SGLANG_OPT_HICACHE_FABRIC_LENDERS=host1,host2 and
          SGLANG_OPT_HICACHE_FABRIC_GB=<GB per borrowing rank>

This file imports nothing from sglang at module level, so the lender can run
as a plain script.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import signal
import socket
import socketserver
import subprocess
import sys
import threading
import time

logger = logging.getLogger("sglang.fabric_host")

DEFAULT_PORT = 18950
# Largest single allocation; bounds the cost of one cuMemCreate.
CHUNK_BYTES = 1 << 30
# Host memory a lender leaves free on its node.
LENDER_RESERVE_BYTES = 40 << 30
_MAX_LINE = 64 << 20


# ---------------------------------------------------------------- driver


def _drv():
    from cuda.bindings import driver

    return driver


def _check(result, what):
    if not isinstance(result, tuple):
        result = (result,)
    if result[0] != _drv().CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"{what}: {result[0]}")
    return result[1] if len(result) > 1 else None


def _align_up(n, a):
    return -(-int(n) // a) * a


def _align_down(n, a):
    return int(n) // a * a


def host_numa_of(device: int) -> int:
    d = _drv()
    dev = _check(d.cuDeviceGet(device), "cuDeviceGet")
    numa = _check(
        d.cuDeviceGetAttribute(
            d.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, dev
        ),
        "cuDeviceGetAttribute(HOST_NUMA_ID)",
    )
    if numa < 0:
        raise RuntimeError(f"GPU {device} reports no host NUMA node")
    return int(numa)


def _fabric_type():
    return _drv().CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC


def _host_prop(numa: int, exportable: bool):
    d = _drv()
    prop = d.CUmemAllocationProp()
    prop.type = d.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = d.CUmemLocationType.CU_MEM_LOCATION_TYPE_HOST_NUMA
    prop.location.id = numa
    prop.requestedHandleTypes = (
        _fabric_type()
        if exportable
        else d.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_NONE
    )
    return prop


def host_granularity(numa: int) -> int:
    d = _drv()
    return int(
        _check(
            d.cuMemGetAllocationGranularity(
                _host_prop(numa, True),
                d.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_RECOMMENDED,
            ),
            "cuMemGetAllocationGranularity(HOST_NUMA, FABRIC)",
        )
    )


def _create(nbytes: int, numa: int, exportable: bool):
    return _check(
        _drv().cuMemCreate(nbytes, _host_prop(numa, exportable), 0),
        f"cuMemCreate({nbytes} B on host NUMA {numa})",
    )


def _release(handle):
    err = _drv().cuMemRelease(handle)
    err = err[0] if isinstance(err, tuple) else err
    if err != _drv().CUresult.CUDA_SUCCESS:
        logger.warning("cuMemRelease: %s", err)


# ---------------------------------------------------------------- page cache
# cuMemCreate on a host NUMA node takes only free blocks of 2 MiB or more and
# does not always reclaim page cache to get them. Tens of GB per node are
# usually fragmented below that size, so a lender may grant less than asked.

_cache_dirs: list[str] = []
_reclaim_lock = threading.Lock()
_reclaimed_at = [0.0]
_RETRY_WAIT_S = 2.0


def numa_meminfo(numa: int) -> dict:
    out = {}
    try:
        with open(f"/sys/devices/system/node/node{numa}/meminfo") as f:
            for line in f:
                p = line.split()
                if len(p) >= 5 and p[4] == "kB":
                    out[p[2].rstrip(":")] = int(p[3]) * 1024
    except OSError:
        pass
    return out


def _node_cache(m: dict) -> int:
    return m.get("Active(file)", 0) + m.get("Inactive(file)", 0)


def _node_large_free(numa: int) -> int:
    """Free bytes of ``numa`` held in blocks of at least 2 MiB."""
    page, total = os.sysconf("SC_PAGE_SIZE"), 0
    try:
        with open("/proc/buddyinfo") as f:
            for line in f:
                p = line.replace(",", "").split()
                if len(p) > 4 and p[1] == str(numa):
                    for order, count in enumerate(p[4:]):
                        if page << order >= 2 << 20:
                            total += int(count) * (page << order)
    except (OSError, ValueError):
        pass
    return total


def numa_summary(nodes) -> str:
    rows = []
    for n in nodes:
        m = numa_meminfo(n)
        rows.append(
            f"node{n} free {m.get('MemFree', 0) / 1e9:.0f} GB "
            f"({_node_large_free(n) / 1e9:.0f} in >=2MiB blocks), "
            f"cache {_node_cache(m) / 1e9:.0f} GB"
        )
    return "; ".join(rows)


def set_cache_dirs(dirs):
    for d in dirs:
        if d and os.path.isdir(d) and d not in _cache_dirs:
            _cache_dirs.append(d)


def drop_checkpoint_cache() -> int:
    """Evict clean page cache of the checkpoint files. Returns files visited."""
    count = 0
    for root in _cache_dirs:
        for base, _, files in os.walk(root):
            for name in files:
                if not name.endswith((".safetensors", ".bin", ".pt")):
                    continue
                try:
                    fd = os.open(os.path.join(base, name), os.O_RDONLY)
                except OSError:
                    continue
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    count += 1
                except OSError:
                    pass
                finally:
                    os.close(fd)
    return count


def reclaim(nodes, min_gap=10.0):
    """Evict checkpoint page cache, at most once per ``min_gap`` seconds."""
    with _reclaim_lock:
        if not _cache_dirs or time.time() - _reclaimed_at[0] < min_gap:
            return
        before, t0 = numa_summary(nodes), time.time()
        n = drop_checkpoint_cache()
        _reclaimed_at[0] = time.time()
        logger.info(
            "evicted page cache of %d checkpoint files in %.1f s: %s -> %s",
            n,
            time.time() - t0,
            before,
            numa_summary(nodes),
        )


def create_reclaiming(nbytes: int, numa: int):
    """cuMemCreate, retried once after reclaim when page cache may be in the way."""
    try:
        return _create(nbytes, numa, True)
    except RuntimeError:
        if _node_cache(numa_meminfo(numa)) < (8 << 30):
            raise
    reclaim([numa])
    # Background reclaim sometimes frees more a moment later.
    time.sleep(_RETRY_WAIT_S)
    return _create(nbytes, numa, True)


def split_chunks(nbytes: int, chunk: int = CHUNK_BYTES) -> list[int]:
    """Cut an aligned byte count into chunks of at most ``chunk`` bytes."""
    out = [chunk] * (nbytes // chunk)
    if nbytes % chunk:
        out.append(nbytes % chunk)
    return out


# ---------------------------------------------------------------- wire


def _send(f, obj):
    f.write(json.dumps(obj).encode() + b"\n")
    f.flush()


def _recv(f):
    line = f.readline(_MAX_LINE)
    if not line:
        return None
    return json.loads(line)


def parse_endpoints(spec: str, default_port: int = DEFAULT_PORT):
    out = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        host, sep, port = item.rpartition(":")
        out.append((host, int(port)) if sep else (item, default_port))
    return out


# ---------------------------------------------------------------- lender


def _mem_available() -> int:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("MemAvailable missing from /proc/meminfo")


def pick_numa(reserved, prefer, share, capacity):
    """The preferred NUMA node while the borrower's whole share fits in that
    node's even portion of the capacity, else the emptiest node."""
    if prefer in reserved and reserved[prefer] + share <= capacity / len(reserved):
        return prefer
    return min(reserved, key=reserved.get)


class Lender:
    """Owns exportable host chunks and leases them to connected borrowers."""

    def __init__(self, capacity: int, numa_nodes=None):
        d = _drv()
        _check(d.cuInit(0), "cuInit")
        count = _check(d.cuDeviceGetCount(), "cuDeviceGetCount")
        if not numa_nodes:
            numa_nodes = sorted({host_numa_of(i) for i in range(count)})
        self.numa_nodes = list(numa_nodes)
        # cuMemCreate wants a current context; one small context serves all nodes.
        dev = _check(d.cuDeviceGet(0), "cuDeviceGet")
        self.ctx = _check(d.cuDevicePrimaryCtxRetain(dev), "cuDevicePrimaryCtxRetain")
        self._bind()
        self._init_state(capacity, max(host_granularity(n) for n in self.numa_nodes))

    def _init_state(self, capacity, granularity):
        self.granularity = granularity
        self.capacity = _align_down(capacity, granularity)
        self.used = 0
        self.lock = threading.Lock()
        self.start_lock = threading.Lock()
        self.started = False
        self.numa_used = dict.fromkeys(self.numa_nodes, 0)
        self.placed = {}  # borrower slot -> NUMA node
        self.reserved = dict.fromkeys(self.numa_nodes, 0)
        self.full = set()  # NUMA nodes that refused an allocation

    def _bind(self):
        _check(_drv().cuCtxSetCurrent(self.ctx), "cuCtxSetCurrent")

    def _export(self, handle):
        exported = _check(
            _drv().cuMemExportToShareableHandle(handle, _fabric_type(), 0),
            "cuMemExportToShareableHandle(FABRIC)",
        )
        return bytes(exported.data).hex()

    def _start(self):
        with self.start_lock:
            if self.started:
                return
            self.started = True
            logger.info(
                "host memory: %.0f GB available; %s",
                _mem_available() / 1e9,
                numa_summary(self.numa_nodes),
            )
            reclaim(self.numa_nodes)

    def _new(self, nbytes, nodes):
        """One exported chunk from the first node that has room, or None."""
        if _mem_available() - nbytes < LENDER_RESERVE_BYTES:
            logger.warning("lender host is out of available memory")
            return None
        for numa in nodes:
            if numa in self.full:
                continue
            try:
                handle = create_reclaiming(nbytes, numa)
            except RuntimeError as e:
                if numa not in self.full:
                    self.full.add(numa)
                    logger.warning(
                        "%s after %.0f GB on that node (%s)",
                        e,
                        self.numa_used[numa] / 1e9,
                        numa_summary([numa]),
                    )
                continue
            try:
                exported = self._export(handle)
            except RuntimeError:
                _release(handle)
                raise
            with self.lock:
                self.numa_used[numa] += nbytes
            return (handle, nbytes, exported, numa)
        return None

    def _drop(self, entries):
        for handle, *_ in entries:
            _release(handle)
        with self.lock:
            for _, size, _, numa in entries:
                self.numa_used[numa] -= size

    def alloc(self, nbytes: int, slot: int, prefer=None, share=0, unit=0):
        """Grant up to ``nbytes``, enough for a whole number of ``unit`` bytes."""
        self._bind()
        unit = unit or self.granularity
        if nbytes <= 0 or unit <= 0 or nbytes % self.granularity:
            raise ValueError(f"bad allocation size {nbytes}/{unit}")
        if unit % self.granularity:
            raise ValueError(f"bad allocation unit {unit}")
        self._start()
        with self.lock:
            # Each borrower stays on one NUMA node, preferably the one matching
            # its GPU's socket: crossing sockets halves remote bandwidth.
            if slot not in self.placed:
                share = max(share, nbytes)
                self.placed[slot] = pick_numa(
                    self.reserved, prefer, share, self.capacity
                )
                self.reserved[self.placed[slot]] += share
            numa = self.placed[slot]
            nbytes = _align_down(min(nbytes, self.capacity - self.used), unit)
            self.used += nbytes
            nodes = [numa] + sorted(
                (n for n in self.numa_nodes if n != numa), key=self.numa_used.get
            )
        got, have = [], 0
        try:
            for size in split_chunks(nbytes):
                entry = self._new(size, nodes)
                if entry is None:
                    break
                got.append(entry)
                have += size
        except Exception:
            self._drop(got)
            with self.lock:
                self.used -= nbytes
            raise
        keep = _align_down(have, unit)
        extra = []
        while got and have - got[-1][1] >= keep:
            extra.append(got.pop())
            have -= extra[-1][1]
        self._drop(extra)
        with self.lock:
            self.used -= nbytes - have
            if got:
                self.placed[slot] = got[-1][3]
        return got

    def free(self, entries):
        self._bind()
        self._drop(entries)
        with self.lock:
            self.used -= sum(e[1] for e in entries)
            self.full.clear()
            if not self.used:
                self.placed.clear()
                self.reserved = dict.fromkeys(self.numa_nodes, 0)


def serve(capacity_gb: float, port: int, bind="0.0.0.0"):
    lender = Lender(int(capacity_gb * 1e9))

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            leased = []
            peer = self.client_address[0]
            try:
                while (req := _recv(self.rfile)) is not None:
                    try:
                        op = req.get("op")
                        if op == "info":
                            resp = dict(
                                capacity=lender.capacity,
                                free=lender.capacity - lender.used,
                                granularity=lender.granularity,
                                numa=lender.numa_nodes,
                                host=socket.gethostname(),
                            )
                        elif op == "alloc":
                            t0 = time.time()
                            got = lender.alloc(
                                int(req["bytes"]),
                                int(req["slot"]),
                                req.get("numa"),
                                int(req.get("share", 0)),
                                int(req.get("unit", 0)),
                            )
                            leased.extend(got)
                            logger.info(
                                "lent %.2f of %.2f GB on NUMA %s to %s in %.1f s "
                                "(%.1f of %.1f GB used)",
                                sum(e[1] for e in got) / 1e9,
                                req["bytes"] / 1e9,
                                sorted({e[3] for e in got}),
                                peer,
                                time.time() - t0,
                                lender.used / 1e9,
                                lender.capacity / 1e9,
                            )
                            resp = dict(chunks=[[e[1], e[2]] for e in got])
                        else:
                            raise ValueError(f"unknown op {op!r}")
                    except (RuntimeError, ValueError, KeyError, TypeError) as e:
                        logger.error("request from %s failed: %s", peer, e)
                        resp = dict(error=str(e))
                    _send(self.wfile, resp)
            except (ConnectionError, ValueError):
                pass
            finally:
                if leased:
                    lender.free(leased)
                    logger.info("borrower %s disconnected; memory released", peer)

    class Server(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True

    with Server((bind, port), Handler) as server:
        logger.info(
            "lending up to %.1f GB of host DRAM on %s:%d (NUMA %s, granularity %d)",
            lender.capacity / 1e9,
            bind,
            port,
            lender.numa_nodes,
            lender.granularity,
        )
        server.serve_forever()


def on_launch(cfg=None):
    """Called once by the server launcher: start a lender when
    SGLANG_OPT_HICACHE_FABRIC_LEND_GB is set."""
    # Read directly so the lender also runs beside a build without these flags.
    gb = float(os.environ.get("SGLANG_OPT_HICACHE_FABRIC_LEND_GB") or 0)
    if gb <= 0:
        return None
    port = int(os.environ.get("SGLANG_OPT_HICACHE_FABRIC_PORT") or DEFAULT_PORT)
    cmd = [
        sys.executable,
        "-B",
        os.path.abspath(__file__),
        "--gb",
        str(gb),
        "--port",
        str(port),
        "--parent",
        str(os.getpid()),
    ]
    for name in ("model_path", "speculative_draft_model_path"):
        path = getattr(cfg, name, None)
        if path:
            cmd += ["--cache-dir", str(path)]
    return subprocess.Popen(cmd)


# ---------------------------------------------------------------- borrower


def plan_shares(capacities, rank, world, want, gran):
    """Bytes rank ``rank`` of ``world`` takes from each lender.

    The lenders' capacities form one strip; each rank owns an equal slice of
    it, so neighbouring ranks share a lender and every lender fills evenly.
    """
    total = sum(capacities)
    if want * world > total + world * gran * len(capacities):
        raise ValueError(
            f"{world} ranks x {want / 1e9:.1f} GB exceed the "
            f"{total / 1e9:.1f} GB the lenders offer"
        )
    lo = _align_down(total * rank // world, gran)
    hi = _align_down(total * (rank + 1) // world, gran)
    shares, start, left = [], 0, want
    for cap in capacities:
        overlap = max(0, min(hi, start + cap) - max(lo, start))
        take = min(left, _align_down(overlap, gran))
        shares.append(take)
        left -= take
        start += cap
    if left > gran * len(capacities):
        raise ValueError("rank slice does not cover the requested remote bytes")
    return shares


def remote_planes(n, unit, local_left, remote_left):
    """How many of ``n`` planes of ``unit`` bytes to place remotely, in
    proportion to what each side has left."""
    if remote_left < unit:
        return 0
    local_left = max(local_left, 0)
    k = int(n * remote_left / (remote_left + local_left) + 0.5)
    k = max(k, n - local_left // unit)
    return int(min(k, n, remote_left // unit))


def spread(n, k):
    """Flags for ``n`` slots, ``k`` of them True and evenly spread."""
    return [(i + 1) * k // n > i * k // n for i in range(n)]


class _Conn:
    def __init__(self, host, port, timeout):
        self.addr = f"{host}:{port}"
        deadline = time.time() + timeout
        while True:
            try:
                self.sock = socket.create_connection((host, port), timeout=10)
                break
            except OSError as e:
                if time.time() > deadline:
                    raise RuntimeError(f"fabric lender {self.addr} unreachable: {e}")
                time.sleep(2)
        self.sock.settimeout(1800)
        self.f = self.sock.makefile("rwb")
        self.info = self.call(op="info")

    def call(self, **req):
        _send(self.f, req)
        resp = _recv(self.f)
        if resp is None:
            raise RuntimeError(f"fabric lender {self.addr} closed the connection")
        if "error" in resp:
            raise RuntimeError(f"fabric lender {self.addr}: {resp['error']}")
        return resp

    def close(self):
        try:
            self.f.close()
            self.sock.close()
        except OSError:
            pass


class FabricMapping:
    def __init__(self, chunks, device):
        d = _drv()
        self.size = sum(c[1] for c in chunks)
        self.base = int(
            _check(d.cuMemAddressReserve(self.size, 0, 0, 0), "cuMemAddressReserve")
        )
        self.mapped = []
        desc = d.CUmemAccessDesc()
        desc.location.type = d.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        desc.location.id = device
        desc.flags = d.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        off = 0
        try:
            for handle, size in chunks:
                _check(d.cuMemMap(self.base + off, size, 0, handle, 0), "cuMemMap")
                self.mapped.append((self.base + off, size))
                off += size
            _check(d.cuMemSetAccess(self.base, self.size, [desc], 1), "cuMemSetAccess")
        except RuntimeError:
            self.close()
            raise
        finally:
            # Mappings hold their own reference to the memory.
            for handle, _ in chunks:
                _release(handle)

    def close(self):
        d = _drv()
        for addr, size in self.mapped:
            d.cuMemUnmap(addr, size)
        self.mapped = []
        if self.base:
            d.cuMemAddressFree(self.base, self.size)
            self.base = 0


class Borrower:
    """This process's share of the lenders' memory."""

    def __init__(self, endpoints, want, device, rank, world, timeout=900):
        self.device = device
        self.rank = rank
        self.numa = host_numa_of(device)
        self.conns = [_Conn(h, p, timeout) for h, p in endpoints]
        self.gran = max(
            [host_granularity(self.numa)] + [c.info["granularity"] for c in self.conns]
        )
        self.want = _align_down(want, self.gran)
        caps = [_align_down(c.info["capacity"], self.gran) for c in self.conns]
        self.left = plan_shares(caps, rank, world, self.want, self.gran)
        self.shares = list(self.left)
        self.want = sum(self.left)
        for i, share in enumerate(self.left):
            if not share:
                self.conns[i].close()
        self.local_left = None
        self.local_used = 0
        self.remote_used = 0
        logger.info(
            "HiCache fabric extension: %.1f GB remote for rank %d from %s",
            self.want / 1e9,
            rank,
            ", ".join(
                f"{c.addr}={s / 1e9:.1f}GB" for c, s in zip(self.conns, self.left) if s
            ),
        )

    @property
    def remote_left(self):
        return sum(self.left)

    def _take_remote(self, count, unit):
        """Chunks backing up to ``count`` units. Returns (chunks, units)."""
        d = _drv()
        out, got = [], 0
        for i, conn in enumerate(self.conns):
            k = min(count - got, self.left[i] // unit)
            if k <= 0:
                continue
            resp = conn.call(
                op="alloc",
                bytes=k * unit,
                slot=self.rank,
                numa=self.numa,
                share=self.shares[i],
                unit=unit,
            )
            size_sum = 0
            for size, handle in resp["chunks"]:
                h = _check(
                    d.cuMemImportFromShareableHandle(
                        bytes.fromhex(handle), _fabric_type()
                    ),
                    f"cuMemImportFromShareableHandle from {conn.addr}",
                )
                out.append((h, size))
                size_sum += size
            n = size_sum // unit
            got += n
            # A short grant means this lender is exhausted.
            self.left[i] = self.left[i] - size_sum if n == k else 0
            self.left[i] = max(self.left[i], 0)
        return out, got

    def allocate(self, planes, unit_bytes, local_budget, local_hard):
        """Place ``planes`` units. Returns (mapping or None, remote flags).

        ``local_budget`` steers the split; ``local_hard`` is what this rank
        can really hold locally.
        """
        if self.local_left is None:
            self.local_left = min(local_budget, local_hard)
            self.local_hard = local_hard
        unit = _align_up(unit_bytes, self.gran)
        want = remote_planes(planes, unit, self.local_left, self.remote_left)
        t0 = time.time()
        chunks, k = self._take_remote(want, unit) if want else ([], 0)
        local = (planes - k) * unit_bytes
        if local > self.local_hard:
            for h, _ in chunks:
                _release(h)
            raise RuntimeError(
                f"fabric L2: lenders granted {k * unit / 1e9:.1f} of "
                f"{want * unit / 1e9:.1f} GB and the remaining {local / 1e9:.1f} GB "
                f"exceeds the {max(self.local_hard, 0) / 1e9:.1f} GB left locally. "
                "Lower --hicache-size."
            )
        mapping = FabricMapping(chunks, self.device) if chunks else None
        if mapping is not None:
            mapping.unit = unit
        remote = k * unit
        self.local_left -= local
        self.local_hard -= local
        self.local_used += local
        self.remote_used += remote
        logger.log(
            logging.WARNING if k < want else logging.INFO,
            "HiCache fabric mapping: %d of %d planes remote%s, %.2f GB local + "
            "%.2f GB remote in %.1f s (rank totals %.1f local, %.1f remote)",
            k,
            planes,
            f" ({want} asked)" if k < want else "",
            local / 1e9,
            remote / 1e9,
            time.time() - t0,
            self.local_used / 1e9,
            self.remote_used / 1e9,
        )
        return mapping, spread(planes, k)


_borrower = None


def get_borrower() -> Borrower:
    global _borrower
    if _borrower is None:
        import torch

        from sglang.srt.environ import envs

        gb = envs.SGLANG_OPT_HICACHE_FABRIC_GB.get()
        if gb <= 0:
            raise ValueError(
                "SGLANG_OPT_HICACHE_FABRIC_LENDERS needs SGLANG_OPT_HICACHE_FABRIC_GB > 0"
            )
        rank, world = 0, 1
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            rank, world = (
                torch.distributed.get_rank(),
                torch.distributed.get_world_size(),
            )
        device = torch.cuda.current_device()
        torch.cuda.init()
        torch.empty(1, device=torch.device("cuda", device))
        _borrower = Borrower(
            parse_endpoints(
                envs.SGLANG_OPT_HICACHE_FABRIC_LENDERS.get(),
                envs.SGLANG_OPT_HICACHE_FABRIC_PORT.get(),
            ),
            int(gb * 1e9),
            device,
            rank,
            world,
        )
    return _borrower


def allocate_layers(layers, plane_dims, dtype, alloc_local):
    """Back ``layers`` K/V plane pairs with local and remote host DRAM.

    Returns (k_planes, v_planes, backing) where ``backing`` lists the owning
    objects: at most one local tensor and one FabricMapping.
    """
    import torch

    from sglang.srt.environ import envs
    from sglang.srt.mem_cache.pool_host.base import host_memory_budget_plain_hugetlb

    b = get_borrower()
    plane = math.prod(plane_dims) * dtype.itemsize
    hard = budget = 0
    if b.local_left is None:
        hard = max(0, host_memory_budget_plain_hugetlb()[0])
        local_gb = envs.SGLANG_OPT_HICACHE_FABRIC_LOCAL_GB.get()
        budget = int(local_gb * 1e9) if local_gb >= 0 else hard
    # Planes alternate K, V so that a layer's two planes often sit on
    # different sides and its copy draws on both links.
    mapping, flags = b.allocate(2 * layers, plane, budget, hard)
    n_local = flags.count(False)
    backing, local = [], None
    if n_local:
        local = alloc_local((n_local, *plane_dims), dtype)
        backing.append(local)
    if mapping is not None:
        backing.append(mapping)
        device = torch.device("cuda", b.device)
        _self_test(mapping, device)
    out, li, ri = [], 0, 0
    for is_remote in flags:
        if is_remote:
            st = torch._C._construct_storage_from_data_pointer(
                mapping.base + ri * mapping.unit, device, plane
            )
            ri += 1
            out.append(
                torch.empty(0, dtype=dtype, device=device).set_(
                    st, 0, tuple(plane_dims)
                )
            )
        else:
            out.append(local[li])
            li += 1
    return out[0::2], out[1::2], backing


def _self_test(mapping, device):
    """Write and read back a few bytes of every chunk, so a bad mapping fails at startup."""
    import torch

    for i, (addr, size) in enumerate(mapping.mapped):
        storage = torch._C._construct_storage_from_data_pointer(
            addr + size - 4096, device, 4096
        )
        t = torch.empty(0, dtype=torch.uint8, device=device).set_(storage, 0, (4096,))
        pattern = (torch.arange(4096, device=device) * 7 + i).to(torch.uint8)
        t.copy_(pattern)
        if not torch.equal(t.cpu(), pattern.cpu()):
            raise RuntimeError(f"fabric mapping self-test failed at chunk {i}")


def main():
    ap = argparse.ArgumentParser(description="Lend host DRAM over NVLink fabric.")
    ap.add_argument("--gb", type=float, required=True)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--bind", default="0.0.0.0")
    ap.add_argument("--parent", type=int, default=0)
    ap.add_argument(
        "--cache-dir",
        action="append",
        default=[],
        help="checkpoint directory whose page cache may be evicted",
    )
    a = ap.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="[%(asctime)s fabric-lender] %(message)s"
    )
    set_cache_dirs(a.cache_dir)
    signal.signal(signal.SIGTERM, lambda *_: os._exit(0))
    if a.parent:

        def watch():
            while os.getppid() == a.parent:
                time.sleep(5)
            os._exit(0)

        threading.Thread(target=watch, daemon=True).start()
    serve(a.gb, a.port, a.bind)


if __name__ == "__main__":
    main()
