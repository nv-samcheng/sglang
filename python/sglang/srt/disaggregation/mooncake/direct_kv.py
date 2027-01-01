"""Direct NVLink copy of KV pages from a PD prefill rank to a decode rank.

Mooncake's NVLink transport issues one cudaMemcpy per contiguous run of pages
in every K and V buffer. With a decode radix cache the destination pages break
into runs of a few pages, so one long prompt costs tens of thousands of copies.

Here each decode rank exports the fabric handles of its KV buffers. The prefill
rank maps them and moves all pages of all buffers in one kernel on a few SMs.
The kernel copies the same bytes to the same addresses as the transport, and
the call returns only after the copy has landed.

SGLANG_OPT_MOONCAKE_DIRECT_KV="<ctas>[,audit=N][,port=P][,log=N]" on both roles.
The first transfer to each peer, and every Nth with audit=N, is compared word
for word with what Mooncake writes for the same pages. Anything this path does
not cover goes through Mooncake.

This file imports nothing from sglang.
"""

from __future__ import annotations

import json
import logging
import socket
import socketserver
import threading
import time

import numpy as np
import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

DEFAULT_PORT = 18960
PORT_SPAN = 16
MAX_CTAS = 32
MAX_BUFS = 256
MAX_PAGES = 1 << 16
# Pages moved by one launch, which bounds how long one kernel holds its SMs.
PAGES_PER_LAUNCH = 2048
AUDIT_BYTES = 48 << 20
_MAX_LINE = 64 << 20
_TILE_PAGES, _TILE_WORDS, _WARPS = 8, 1024, 16

_COPY, _INVERT, _COMPARE = 0, 1, 2


def parse(spec):
    """'<ctas>[,audit=N][,port=P][,log=N]' -> dict, or None when off."""
    spec = (spec or "").strip()
    if spec in ("", "0"):
        return None
    head, *rest = spec.split(",")
    cfg = dict(ctas=int(head), audit=0, port=DEFAULT_PORT, log=2000)
    for item in rest:
        key, _, val = item.partition("=")
        if key not in ("audit", "port", "log") or not val.isdigit():
            raise ValueError(f"bad direct KV option {item!r}")
        cfg[key] = int(val)
    if not 1 <= cfg["ctas"] <= MAX_CTAS:
        raise ValueError(f"direct KV takes 1-{MAX_CTAS} CTAs, got {cfg['ctas']}")
    return cfg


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


def _fabric():
    return _drv().CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC


def _bind(device):
    d = _drv()
    err, ctx = d.cuCtxGetCurrent()
    if err == d.CUresult.CUDA_SUCCESS and int(ctx):
        return
    dev = _check(d.cuDeviceGet(device), "cuDeviceGet")
    ctx = _check(d.cuDevicePrimaryCtxRetain(dev), "cuDevicePrimaryCtxRetain")
    _check(d.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")


# ---------------------------------------------------------------- decode side


def export_buffers(bufs, device):
    """Describe the allocations behind (ptr, bytes) pairs. Buffers that cannot
    be exported are left out."""
    d = _drv()
    _bind(device)
    allocs, index, out, seen = [], {}, [], set()
    for ptr, n in bufs:
        ptr, n = int(ptr), int(n)
        if n <= 0 or ptr in seen:
            continue
        seen.add(ptr)
        chunks, cur = [], ptr
        try:
            while cur < ptr + n:
                err, base, size = d.cuMemGetAddressRange(cur)
                if err != d.CUresult.CUDA_SUCCESS:
                    raise RuntimeError(f"cuMemGetAddressRange: {err}")
                base, size = int(base), int(size)
                if size <= 0 or not base <= cur < base + size:
                    raise RuntimeError("unexpected allocation range")
                if base not in index:
                    h = _check(
                        d.cuMemRetainAllocationHandle(base),
                        "cuMemRetainAllocationHandle",
                    )
                    try:
                        e = _check(
                            d.cuMemExportToShareableHandle(h, _fabric(), 0),
                            "cuMemExportToShareableHandle",
                        )
                    finally:
                        d.cuMemRelease(h)
                    index[base] = len(allocs)
                    allocs.append([base, size, bytes(e.data).hex()])
                chunks.append(index[base])
                cur = base + size
        except RuntimeError as exc:
            logger.warning("direct KV: buffer %#x not exported: %s", ptr, exc)
            continue
        out.append([ptr, n, chunks])
    return dict(allocs=allocs, bufs=out)


class Exporter:
    """Serves one decode rank's description on the first free port of a span."""

    def __init__(self, session, bufs, device, port=DEFAULT_PORT, bind="0.0.0.0"):
        desc = export_buffers(bufs, device)
        if not desc["bufs"]:
            raise RuntimeError("no exportable KV buffer")
        desc["session"] = session
        payload = json.dumps(desc).encode() + b"\n"

        class H(socketserver.StreamRequestHandler):
            timeout = 10

            def handle(self):
                self.wfile.write(payload)

        class S(socketserver.ThreadingTCPServer):
            allow_reuse_address = True
            daemon_threads = True

        self.server = None
        for k in range(PORT_SPAN):
            p = port + (device + k) % PORT_SPAN
            try:
                self.server = S((bind, p), H)
                break
            except OSError:
                continue
        if self.server is None:
            raise RuntimeError(f"no free port in {port}-{port + PORT_SPAN - 1}")
        self.port = self.server.server_address[1]
        threading.Thread(
            target=self.server.serve_forever, daemon=True, name="direct-kv-export"
        ).start()
        logger.info(
            "direct KV: exporting %d buffers (%d allocations) on port %d",
            len(desc["bufs"]),
            len(desc["allocs"]),
            self.port,
        )

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def fetch(host, session, port=DEFAULT_PORT, hint=0, timeout=5.0):
    for k in range(PORT_SPAN):
        p = port + (hint + k) % PORT_SPAN
        try:
            with socket.create_connection((host, p), timeout=timeout) as s:
                s.settimeout(timeout)
                desc = json.loads(s.makefile("rb").readline(_MAX_LINE))
        except (OSError, ValueError):
            continue
        if isinstance(desc, dict) and desc.get("session") == session:
            return desc
    raise RuntimeError(f"no direct KV export for {session} on {host}")


# ---------------------------------------------------------------- prefill side


class PeerMap:
    """A peer's KV buffers mapped into this process."""

    def __init__(self, desc, device):
        d = _drv()
        _bind(device)
        acc = d.CUmemAccessDesc()
        acc.location.type = d.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        acc.location.id = device
        acc.flags = d.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        self.spans, self.mapped, self.ptrs = [], [], {}
        allocs = desc["allocs"]
        # Allocations adjacent in the peer's addresses stay adjacent here, so a
        # buffer spanning several keeps one base.
        order = sorted(range(len(allocs)), key=lambda i: allocs[i][0])
        groups = []
        for i in order:
            if (
                groups
                and allocs[groups[-1][-1]][0] + allocs[groups[-1][-1]][1]
                == allocs[i][0]
            ):
                groups[-1].append(i)
            else:
                groups.append([i])
        local = {}
        try:
            for g in groups:
                total = sum(allocs[i][1] for i in g)
                va = int(
                    _check(d.cuMemAddressReserve(total, 0, 0, 0), "cuMemAddressReserve")
                )
                self.spans.append((va, total))
                off = 0
                for i in g:
                    _, size, hx = allocs[i]
                    h = _check(
                        d.cuMemImportFromShareableHandle(bytes.fromhex(hx), _fabric()),
                        "cuMemImportFromShareableHandle",
                    )
                    try:
                        _check(d.cuMemMap(va + off, size, 0, h, 0), "cuMemMap")
                    finally:
                        d.cuMemRelease(h)
                    self.mapped.append((va + off, size))
                    local[i] = va + off
                    off += size
                _check(d.cuMemSetAccess(va, total, [acc], 1), "cuMemSetAccess")
            for ptr, n, chunks in desc["bufs"]:
                first, last = allocs[chunks[0]], allocs[chunks[-1]]
                if not (first[0] <= ptr and ptr + n <= last[0] + last[1]):
                    raise RuntimeError("buffer outside its allocations")
                self.ptrs[ptr] = (local[chunks[0]] + ptr - first[0], n)
        except Exception:
            self.close()
            raise

    def close(self):
        d = _drv()
        for va, size in self.mapped:
            d.cuMemUnmap(va, size)
        for va, size in self.spans:
            d.cuMemAddressFree(va, size)
        self.mapped, self.spans, self.ptrs = [], [], {}


@triton.jit(do_not_specialize=["n_pages", "n_bufs", "start"])
def _pages(
    table,
    src_idx,
    dst_idx,
    bad,
    n_pages,
    n_bufs,
    start,
    MODE: tl.constexpr,
    P: tl.constexpr,
    W: tl.constexpr,
):
    # table: [n_bufs, 3] = src base, dst base, bytes per page.
    # One work item is P pages of one buffer.
    pid = tl.program_id(0)
    step = tl.num_programs(0)
    total = tl.cdiv(n_pages, P) * n_bufs
    rows = tl.arange(0, P)
    cols = tl.arange(0, W)
    for w in range(pid, total, step):
        b = w % n_bufs
        g = w // n_bufs
        sb = tl.load(table + b * 3)
        tb = tl.load(table + b * 3 + 1)
        size = tl.load(table + b * 3 + 2)
        q = g * P + rows
        pm = q < n_pages
        p = start + q
        s = sb + tl.load(src_idx + p, mask=pm, other=0).to(tl.int64) * size
        t = tb + tl.load(dst_idx + p, mask=pm, other=0).to(tl.int64) * size
        sp = tl.multiple_of(s.to(tl.pointer_type(tl.int64)), 16)[:, None]
        tp = tl.multiple_of(t.to(tl.pointer_type(tl.int64)), 16)[:, None]
        words = (size // 8).to(tl.int32)
        for o in range(0, words, W):
            c = (o + cols)[None, :]
            m = pm[:, None] & (c < words)
            v = tl.load(sp + c, mask=m, other=0)
            if MODE == 0:
                tl.store(tp + c, v, mask=m)
            elif MODE == 1:
                tl.store(tp + c, ~v, mask=m)
            else:
                u = tl.load(tp + c, mask=m, other=0)
                n = tl.sum((m & (u != v)).to(tl.int32))
                if n > 0:
                    tl.atomic_add(bad, n)


def _own_stream(device):
    """A stream outside torch's pool, so it never aliases the forward's stream."""
    d = _drv()
    _bind(device)
    r = d.cuCtxGetStreamPriorityRange()
    prio = r[2] if r[0] == d.CUresult.CUDA_SUCCESS else 0
    s = _check(d.cuStreamCreateWithPriority(1, prio), "cuStreamCreateWithPriority")
    return torch.cuda.ExternalStream(int(s), device=torch.device("cuda", device))


class Copier:
    """Runs the page kernel on one private stream. Callers hold ``lock``."""

    def __init__(self, device, ctas=8):
        self.device, self.ctas = device, ctas
        self.dev = torch.device("cuda", device)
        self.lock = threading.Lock()
        with torch.cuda.device(self.dev):
            self.stream = _own_stream(device)
            self.host = torch.zeros((2, MAX_PAGES), dtype=torch.int32, pin_memory=True)
            self.host_np = self.host.numpy()
            self.idx = torch.zeros((2, MAX_PAGES), dtype=torch.int32, device=self.dev)
            self.tab_host = torch.zeros(
                (MAX_BUFS, 3), dtype=torch.int64, pin_memory=True
            )
            self.tab_np = self.tab_host.numpy()
            self.tab = torch.zeros((MAX_BUFS, 3), dtype=torch.int64, device=self.dev)
            self.bad = torch.zeros(1, dtype=torch.int32, device=self.dev)
            self.scratch = torch.zeros(
                AUDIT_BYTES // 8, dtype=torch.int64, device=self.dev
            )
            self.done = torch.cuda.Event(blocking=True)
            torch.cuda.synchronize(self.dev)
        # Compile every mode now, off the serving path.
        a = np.zeros(1, np.int32)
        base = self.scratch.data_ptr()
        t = np.array([[base, base + 8192, 8192]], np.int64)
        for mode in (_COPY, _INVERT, _COMPARE):
            self.run(t, a, a, mode)

    def run(self, table, src, dst, mode=_COPY):
        """table: int64 [n_bufs, 3]. Returns the count of differing words."""
        nb, n = len(table), len(src)
        if n == 0 or nb == 0:
            return 0
        if n > MAX_PAGES or nb > MAX_BUFS:
            raise ValueError("direct KV copy too large")
        with torch.cuda.device(self.dev), torch.cuda.stream(self.stream):
            try:
                self.tab_np[:nb] = table
                self.host_np[0, :n] = src
                self.host_np[1, :n] = dst
                self.tab[:nb].copy_(self.tab_host[:nb], non_blocking=True)
                self.idx[:, :n].copy_(self.host[:, :n], non_blocking=True)
                if mode == _COMPARE:
                    self.bad.zero_()
                for o in range(0, n, PAGES_PER_LAUNCH):
                    k = min(PAGES_PER_LAUNCH, n - o)
                    items = -(-k // _TILE_PAGES) * nb
                    _pages[(min(self.ctas, items),)](
                        self.tab,
                        self.idx[0],
                        self.idx[1],
                        self.bad,
                        k,
                        nb,
                        o,
                        MODE=mode,
                        P=_TILE_PAGES,
                        W=_TILE_WORDS,
                        num_warps=_WARPS,
                    )
                self.done.record(self.stream)
                self.done.synchronize()
            except BaseException:
                # No write may outlive the call, and the pinned staging is reused.
                self.stream.synchronize()
                raise
            return int(self.bad.item()) if mode == _COMPARE else 0


class _Peer:
    def __init__(self, pmap, bases):
        self.pmap, self.bases = pmap, bases
        self.tables = {}
        self.checked = set()


class DirectKV:
    """Prefill side: routes page copies to mapped peers."""

    def __init__(self, cfg, device, local):
        """local: {key: (ptr, bytes)} of this rank's buffers."""
        self.cfg, self.device = cfg, device
        self.local = {k: (int(p), int(n)) for k, (p, n) in local.items()}
        self.copier = Copier(device, cfg["ctas"])
        self.peers = {}  # session -> _Peer, or None when unavailable
        self.hosts = {}
        self.mu = threading.Lock()
        self.n = self.pages = self.runs = self.nbytes = self.fallbacks = 0
        self.secs = 0.0
        self.audits = self.audit_words = self.audit_bad = 0
        self.count = 0
        logger.info(
            "direct KV: on with %d CTAs, audit every %d", cfg["ctas"], cfg["audit"]
        )

    def register(self, session, host, bases, ok=True):
        """Note a (re-)registered peer; ``bases`` maps its keys to addresses."""
        with self.mu:
            self.peers.pop(session, None)
            self.hosts[session] = (host, dict(bases)) if ok else None

    def _peer(self, session):
        with self.mu:
            if session in self.peers:
                return self.peers[session]
            info = self.hosts.get(session)
        peer = None
        if info is not None:
            t = time.perf_counter()
            try:
                desc = fetch(info[0], session, self.cfg["port"], self.device)
                peer = _Peer(PeerMap(desc, self.device), info[1])
                logger.info(
                    "direct KV: mapped %d buffers of %s in %.0f ms",
                    len(peer.pmap.ptrs),
                    session,
                    1e3 * (time.perf_counter() - t),
                )
            except Exception as exc:
                logger.warning("direct KV: %s stays on Mooncake: %s", session, exc)
        with self.mu:
            if self.hosts.get(session) is info:
                self.peers[session] = peer
        return peer

    def _drop(self, session):
        with self.mu:
            self.peers[session] = None
            self.hosts[session] = None

    def _table(self, peer, pairs):
        key = tuple(pairs)
        hit = peer.tables.get(key)
        if hit is not None:
            return hit
        rows, smax, dmax = [], 1 << 62, 1 << 62
        for s, d, size in pairs:
            size = int(size)
            src = self.local.get(s)
            dst = peer.pmap.ptrs.get(peer.bases.get(d))
            if src is None or dst is None or size <= 0:
                return None
            if (size | src[0] | dst[0]) % 16:
                return None
            rows.append((src[0], dst[0], size))
            smax = min(smax, src[1] // size)
            dmax = min(dmax, dst[1] // size)
        if not rows or len(rows) > MAX_BUFS:
            return None
        table = np.array(rows, np.int64)
        hit = peer.tables[key] = (key, table, smax, dmax, int(table[:, 2].sum()))
        return hit

    def _audit(self, table, src, dst, stock, first):
        """Compare this path with Mooncake on a prefix of the pages. Leaves
        Mooncake's bytes there. Returns (pages audited, differing words, rc)."""
        c = self.copier
        per = int(table[:, 2].sum())
        k = min(len(src), AUDIT_BYTES // per)
        if k == 0:
            return 0, 0, 0
        s, d = src[:k], dst[:k]
        part = slice(0, k)
        bad = 0
        if first:
            # Read-only proof that the mapping is the memory Mooncake writes.
            rc = stock(part)
            if rc:
                return k, 0, rc
            bad = c.run(table, s, d, _COMPARE)
            if bad:
                return k, bad, 0
        offs = np.concatenate(([0], np.cumsum(table[:, 2] * k)[:-1]))
        snap = c.scratch.data_ptr() + offs
        seq = np.arange(k, dtype=np.int32)
        pull = np.stack([table[:, 1], snap, table[:, 2]], 1)
        back = np.stack([snap, table[:, 1], table[:, 2]], 1)
        c.run(table, s, d, _INVERT)
        c.run(table, s, d, _COPY)
        c.run(pull, d, seq, _COPY)
        c.run(table, s, d, _INVERT)
        rc = stock(part)
        if rc:
            return k, 0, rc
        bad = c.run(back, seq, d, _COMPARE)
        self.audits += 1
        self.audit_words += k * per // 8
        self.audit_bad += bad
        return k, bad, 0

    def send(self, session, pairs, src, dst, nruns, stock):
        """Copy pages ``src`` -> ``dst`` of every (src key, dst key, page bytes).
        ``stock(slice)`` sends that range of pages through Mooncake.
        Returns 0, a failure code, or None to leave the whole send to Mooncake."""
        n = len(src)
        if n == 0 or n != len(dst) or n > MAX_PAGES:
            return None
        peer = self._peer(session)
        hit = self._table(peer, pairs) if peer is not None else None
        if hit is None:
            self.fallbacks += 1
            return None
        key, table, smax, dmax, per = hit
        if src.min() < 0 or dst.min() < 0 or src.max() >= smax or dst.max() >= dmax:
            self.fallbacks += 1
            return None
        try:
            with self.copier.lock:
                self.count += 1
                first = key not in peer.checked
                every = self.cfg["audit"]
                done = 0
                if first or (every and self.count % every == 0):
                    done, bad, rc = self._audit(table, src, dst, stock, first)
                    if rc:
                        return rc
                    if bad:
                        logger.error(
                            "direct KV: %d words differ from Mooncake on %s; "
                            "falling back",
                            bad,
                            session,
                        )
                        self._drop(session)
                        return stock(slice(done, n)) if done < n else 0
                    if first:
                        peer.checked.add(key)
                        logger.info(
                            "direct KV: %d pages x %d buffers match Mooncake on %s",
                            done,
                            len(table),
                            session,
                        )
                t = time.perf_counter()
                self.copier.run(table, src[done:], dst[done:])
                self.secs += time.perf_counter() - t
                self.n += 1
                self.pages += n
                self.runs += nruns
                self.nbytes += n * per
                if self.cfg["log"] and self.n % self.cfg["log"] == 0:
                    self.report()
        except Exception:
            logger.exception("direct KV: copy to %s failed", session)
            return -1
        return 0

    def report(self):
        logger.info(
            "direct KV: %d sends, %d pages, %.1f pages/run, %.1f GB, %.1f ms/GB, "
            "%d fallbacks, %d audits, %d of %d words differ",
            self.n,
            self.pages,
            self.pages / max(1, self.runs),
            self.nbytes / 1e9,
            1e3 * self.secs / max(1e-9, self.nbytes / 1e9),
            self.fallbacks,
            self.audits,
            self.audit_bad,
            self.audit_words,
        )

    def close(self):
        with self.mu:
            self.peers.clear()
            self.hosts.clear()
