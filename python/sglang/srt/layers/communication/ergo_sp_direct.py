# SPDX-License-Identifier: Apache-2.0
"""Private cuBLAS projection path for Ergo TP8 SP. No global handle mutations."""

import ctypes as c
import logging
import threading
import weakref

import torch

logger = logging.getLogger(__name__)

_P = c.c_void_p
_I = c.c_int
_CUDA_R_16BF = 14
_CUBLAS_COMPUTE_32F = 68
_CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION = 16
_CUBLAS_GEMM_DEFAULT = -1
_PIN = 130801


def _check(status):
    if status:
        raise RuntimeError(f"Ergo direct output cuBLAS status {status}")


def _bind(lib, name, *args):
    # Index access creates an independent ctypes function object.
    f = lib[name]
    f.argtypes = args
    f.restype = _I
    return f


class _Handle:
    """One persistent workspace. Bound exactly once, outside capture."""

    def __init__(self, lib, device):
        self.workspace = torch.empty(64 << 20, dtype=torch.uint8, device=device)
        self.ready = torch.cuda.Event()
        self.ready.record()
        h = self.handle = _P()
        _check(_bind(lib, "cublasCreate_v2", c.POINTER(_P))(c.byref(h)))
        cleanup = weakref.finalize(self, _bind(lib, "cublasDestroy_v2", _P), h)
        # Rely on context teardown at interpreter exit.
        cleanup.atexit = False
        version = _I()
        _check(
            _bind(lib, "cublasGetVersion_v2", _P, c.POINTER(_I))(h, c.byref(version))
        )
        if version.value != _PIN:
            raise RuntimeError(f"Expected cuBLAS {_PIN}, got {version.value}")
        self.stream = None

    def attach(self, lib, stream):
        if self.stream is not None or torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Private handle must bind once outside capture")
        h = self.handle
        _check(_bind(lib, "cublasSetStream_v2", _P, _P)(h, stream.cuda_stream))
        # SetStream resets the workspace, so set the workspace second.
        w = self.workspace
        # The caching allocator can recycle a block on a different stream.
        stream.wait_event(self.ready)
        w.record_stream(stream)
        _check(
            _bind(lib, "cublasSetWorkspace_v2", _P, _P, c.c_size_t)(
                h, w.data_ptr(), w.numel()
            )
        )
        _check(
            _bind(lib, "cublasSetMathMode", _P, _I)(
                h, _CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION
            )
        )
        mode = _I()
        actual = _P()
        _check(_bind(lib, "cublasGetMathMode", _P, c.POINTER(_I))(h, c.byref(mode)))
        _check(_bind(lib, "cublasGetStream_v2", _P, c.POINTER(_P))(h, c.byref(actual)))
        if (
            mode.value != _CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION
            or (actual.value or 0) != stream.cuda_stream
        ):
            raise RuntimeError("Incorrect private cuBLAS math mode or stream")
        self.stream = stream
        logger.info(
            "Ergo SP direct BF16 output cuBLAS=%d mode=%d compute=%d workspace=%d",
            _PIN,
            mode.value,
            _CUBLAS_COMPUTE_32F,
            w.numel(),
        )


class DirectBF16:
    """Two graph-lifetime slots for the eager and capture streams.

    SP peer exchange already serializes calls on the compute stream. A new
    stream seen only in capture or after both slots are assigned falls back
    to the explicit FP32 output path. The private handles and scratch are
    allocated before sizing the KV cache.
    """

    def __init__(self, device):
        if (
            torch.version.cuda != "13.4"
            or device.type != "cuda"
            or torch.cuda.current_device() != device.index
            or torch.cuda.get_device_capability(device) != (10, 3)
            or torch.cuda.is_current_stream_capturing()
        ):
            raise RuntimeError("Expected eager initialization on SM103 with CUDA 13.4")
        self.device = device
        self.lib = c.CDLL("libcublas.so.13")
        self.gemm = _bind(
            self.lib,
            "cublasGemmEx",
            _P,
            _I,
            _I,
            _I,
            _I,
            _I,
            _P,
            _P,
            _I,
            _I,
            _P,
            _I,
            _I,
            _P,
            _P,
            _I,
            _I,
            _I,
            _I,
        )
        self.alpha, self.beta = c.c_float(1), c.c_float(0)
        self.free = [_Handle(self.lib, device) for _ in range(3)]
        self.active = {}
        self.lock = threading.Lock()

    def __call__(self, x, w):
        if (
            x.ndim != 2
            or w.ndim != 2
            or not 512 <= x.shape[0] <= 2304
            or x.shape[1] != 8192
            or w.shape[1] != 8192
            or w.shape[0] not in (10240, 8192)
            or x.device != self.device
            or w.device != self.device
            or x.dtype != torch.bfloat16
            or w.dtype != torch.bfloat16
            or torch.is_grad_enabled()
            or torch.is_autocast_enabled()
            or not x.is_contiguous()
            or not w.is_contiguous()
            or x.is_neg()
            or w.is_neg()
            or x.data_ptr() % 256
            or w.data_ptr() % 256
            or torch.cuda.current_device() != self.device.index
        ):
            return None
        stream = torch.cuda.current_stream()
        key = (threading.get_ident(), stream.cuda_stream)
        handle = self.active.get(key)
        if handle is None:
            if torch.cuda.is_current_stream_capturing():
                return None
            with self.lock:
                if not self.free:
                    return None
                handle = self.free.pop()
                handle.attach(self.lib, stream)
                self.active[key] = handle
        m, k = x.shape
        n = w.shape[0]
        out = x.new_empty(m, n)
        if out.data_ptr() % 256:
            return None
        # Column-major W^T X = Y^T. BF16 operands, no split-K reduction
        # at lower precision, FP32 compute and a single BF16 output round.
        _check(
            self.gemm(
                handle.handle,
                1,
                0,
                n,
                m,
                k,
                c.byref(self.alpha),
                w.data_ptr(),
                _CUDA_R_16BF,
                k,
                x.data_ptr(),
                _CUDA_R_16BF,
                k,
                c.byref(self.beta),
                out.data_ptr(),
                _CUDA_R_16BF,
                n,
                _CUBLAS_COMPUTE_32F,
                _CUBLAS_GEMM_DEFAULT,
            )
        )
        return out
