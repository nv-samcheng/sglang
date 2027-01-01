"""cuBLASLt client for a single explicit algorithm, with no heuristic fallback."""

import ctypes as ct

P = ct.c_void_p
I = ct.c_int
U = ct.c_uint32
US = ct.c_uint16
Z = ct.c_size_t
F = ct.c_float
ref = ct.byref
# Public cuBLASLt descriptor values from the CUDA Toolkit headers.
FP32 = 0
BF16 = 14
COMPUTE_32F = 68
COMPUTE_REDUCE = 2
TRANSA = 3
OP_T = 1
K = 40960
WORK = 64 * 1024 * 1024


class Algo(ct.Structure):
    _fields_ = [("data", ct.c_uint64 * 8)]


class Result(ct.Structure):
    _fields_ = [
        ("algo", Algo),
        ("workspace", Z),
        ("state", I),
        ("waves", F),
        ("reserved", I * 4),
    ]


class Reject(Exception):
    pass


def call(fn, *args):
    rc = fn(*args)
    if rc:
        raise Reject(fn.__name__ + " status " + str(rc))


class Library:
    def __init__(self, path):
        self.lib = ct.CDLL(str(path))

        def api(name, *params, returns=I):
            f = getattr(self.lib, "cublasLt" + name)
            f.argtypes = params
            f.restype = returns
            setattr(self, name, f)

        api("GetVersion", returns=Z)
        api("LoggerSetLevel", I)
        api("Create", P)
        api("Destroy", P)
        api("MatrixLayoutCreate", P, I, ct.c_uint64, ct.c_uint64, ct.c_int64)
        api("MatrixLayoutDestroy", P)
        api("MatmulDescCreate", P, I, I)
        api("MatmulDescSetAttribute", P, I, P, Z)
        api("MatmulDescDestroy", P)
        api("MatmulAlgoInit", P, I, I, I, I, I, I, I, P)
        api("MatmulAlgoConfigSetAttribute", P, I, P, Z)
        api("MatmulAlgoConfigGetAttribute", P, I, P, Z, P)
        api("MatmulAlgoCheck", P, P, P, P, P, P, P, P)
        api("Matmul", P, P, P, P, P, P, P, P, P, P, P, P, P, P, Z, P)
        self.h = P()
        assert ct.sizeof(P) == 8 and ct.sizeof(Result) == 96
        call(self.Create, ref(self.h))

    def close(self):
        call(self.Destroy, self.h)


class Plan:
    def __init__(self, lib, m, n, conf):
        self.lib = lib
        self.layouts = []
        self.desc = P()
        self.m, self.n = m, n
        try:
            call(lib.MatmulDescCreate, ref(self.desc), COMPUTE_32F, FP32)
            call(lib.MatmulDescSetAttribute, self.desc, TRANSA, ref(I(OP_T)), 4)
            for rows, cols in [(K, n), (K, m), (n, m)]:
                handle = P()
                call(lib.MatrixLayoutCreate, ref(handle), BF16, rows, cols, rows)
                self.layouts.append(handle)
            a, b, c = self.layouts
            self.algo = algo = Algo()
            call(
                lib.MatmulAlgoInit,
                lib.h,
                COMPUTE_32F,
                FP32,
                BF16,
                BF16,
                BF16,
                BF16,
                66,
                ref(algo),
            )
            values = {
                0: 66,
                1: conf["tile"],
                2: conf["splits"],
                3: COMPUTE_REDUCE if conf["splits"] > 1 else 0,
                4: 0,
                5: conf["custom"],
                6: conf["stages"],
                8: conf["cluster"],
            }
            self.readback = {}
            for attr, num in values.items():
                t = US if attr == 8 else U
                nb = ct.sizeof(t)
                if attr:
                    call(
                        lib.MatmulAlgoConfigSetAttribute,
                        ref(algo),
                        attr,
                        ref(t(num)),
                        nb,
                    )
                got = t()
                count = Z()
                call(
                    lib.MatmulAlgoConfigGetAttribute,
                    ref(algo),
                    attr,
                    ref(got),
                    nb,
                    ref(count),
                )
                if count.value != nb or got.value != num:
                    raise Reject(f"attribute {attr}: {num} != {got.value}")
                self.readback[attr] = got.value
            # The first 96 bytes are cublasLtMatmulHeuristicResult_t.
            self.buf = ct.create_string_buffer(4096)
            r = Result.from_buffer(self.buf)
            call(lib.MatmulAlgoCheck, lib.h, self.desc, a, b, c, c, ref(algo), ref(r))
            if r.state or r.workspace > WORK:
                raise Reject(f"failed check {r.state} workspace {r.workspace}")
            self.workspace = r.workspace
            self.waves = r.waves
            self.alpha = F(1.0)
            self.beta = F(0.0)
        except BaseException:
            self.close()
            raise

    def bind(self, x, w, y, scratch, stream):
        import torch

        n, m = self.n, self.m
        assert x.shape == (m, K) and w.shape == (n, K) and y.shape == (m, n)
        assert x.device == w.device == y.device == scratch.device == stream.device
        assert x.dtype == y.dtype == w.dtype == torch.bfloat16
        assert scratch.dtype == torch.uint8 and scratch.numel() >= WORK
        assert all(
            q.is_contiguous() and q.data_ptr() % 256 == 0 for q in (x, w, y, scratch)
        )
        self.keep = (x, w, y, scratch, stream)
        a, b, c = self.layouts
        self.args = (
            self.lib.h,
            self.desc,
            ref(self.alpha),
            w.data_ptr(),
            a,
            x.data_ptr(),
            b,
            ref(self.beta),
            y.data_ptr(),
            c,
            y.data_ptr(),
            c,
            ref(self.algo),
            scratch.data_ptr(),
            WORK,
            stream.cuda_stream,
        )
        return self

    def run(self):
        call(self.lib.Matmul, *self.args)
        return self.keep[2]

    def close(self):
        for h in self.layouts:
            call(self.lib.MatrixLayoutDestroy, h)
        if self.desc:
            call(self.lib.MatmulDescDestroy, self.desc)
        self.keep = None
        self.layouts = []
        self.desc = P()
