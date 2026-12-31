import os

import torch
import triton
import triton.language as tl

_H137_TRACE = int(os.environ.get("SGLANG_OPT_SPEC_DECODE_TRACE", "0") or 0) > 0


@triton.jit(
    do_not_specialize=["sizes", "cols", "source_strides", "dest_strides"],
    do_not_specialize_on_alignment=["sizes", "cols", "source_strides", "dest_strides"],
)
def _small_copy_kernel(
    sources,
    destinations,
    sizes,
    cols,
    source_strides,
    dest_strides,
    BIT_WIDTHS: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    if USE_PDL:
        # H88: wait first (every access below is after the predecessor grid), then let the
        # successor launch.
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    field = tl.program_id(0)
    offsets = (tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    for i in tl.static_range(len(BIT_WIDTHS)):
        if field == i:
            src_offset = (
                offsets // cols[i] * source_strides[i][0]
                + offsets % cols[i] * source_strides[i][1]
            )
            dst_offset = (
                offsets // cols[i] * dest_strides[i][0]
                + offsets % cols[i] * dest_strides[i][1]
            )
            src = sources[i]
            dst = destinations[i]
            if BIT_WIDTHS[i] == 8:
                src = src.to(tl.pointer_type(tl.uint8))
                dst = dst.to(tl.pointer_type(tl.uint8))
            elif BIT_WIDTHS[i] == 16:
                src = src.to(tl.pointer_type(tl.uint16))
                dst = dst.to(tl.pointer_type(tl.uint16))
            elif BIT_WIDTHS[i] == 32:
                src = src.to(tl.pointer_type(tl.uint32))
                dst = dst.to(tl.pointer_type(tl.uint32))
            elif BIT_WIDTHS[i] == 64:
                src = src.to(tl.pointer_type(tl.uint64))
                dst = dst.to(tl.pointer_type(tl.uint64))
            values = tl.load(src + src_offset, offsets < sizes[i], other=0)
            tl.store(dst + dst_offset, values, offsets < sizes[i])


@triton.jit
def _h88_dense_row_copy_kernel(
    sources,
    destinations,
    hidden_src,
    hidden_dst,
    SIZES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Exactly one program per small contiguous integer field. Hidden rows
    # consume separate, equally sized programs and contain no padding.
    pid = tl.program_id(0)
    if pid >= len(SIZES):
        hidden_idx = (pid - len(SIZES)) * BLOCK + tl.arange(0, BLOCK)
        x = hidden_src.to(tl.pointer_type(tl.uint16))
        y = hidden_dst.to(tl.pointer_type(tl.uint16))
        tl.store(y + hidden_idx, tl.load(x + hidden_idx))
    else:
        for i in tl.static_range(len(SIZES)):
            if pid == i:
                off = tl.arange(0, 32)
                vals = tl.load(sources[i] + off, off < SIZES[i], other=0)
                tl.store(destinations[i] + off, vals, off < SIZES[i])


def _try_dense_row_copy(dsts, srcs, sizes):
    # Called within try_small_copy after dtype, size, layout and alias checks.
    if not (
        len(dsts) in (10, 11)
        and 0 < min(sizes[:-1]) <= max(sizes[:-1]) <= 32
        and sizes[-1] in (24576, 49152, 73728, 98304)
        and (len(dsts) == 10 or sizes[-1] == 24576)
        and dsts[-1].dtype == torch.bfloat16
        and dsts[-1].ndim == 2
        and dsts[-1].shape[1] == 4096
        and torch.cuda.get_device_capability(dsts[-1].device) == (10, 3)
        and all(d.dtype in (torch.int32, torch.int64) for d in dsts[:-1])
        and all(
            d.dtype == s.dtype and d.is_contiguous() and s.is_contiguous()
            for d, s in zip(dsts, srcs)
        )
    ):
        return False
    block = 1024 if sizes[-1] in (24576, 98304) else 512
    grid = (len(dsts) - 1 + sizes[-1] // block,)
    _h88_dense_row_copy_kernel[grid](
        tuple(srcs[:-1]),
        tuple(dsts[:-1]),
        srcs[-1],
        dsts[-1],
        tuple(sizes[:-1]),
        BLOCK=block,
        num_warps=4,
    )
    return True


def try_small_copy(dsts, srcs, max_numel=8192, pdl_kwargs=None, dense_row=False):
    if len(dsts) < 2 or len(dsts) != len(srcs):
        return False
    supported = (
        torch.bool,
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    )
    device = dsts[0].device
    if device.type != "cuda":
        return False
    sizes, cols, src_strides, dst_strides, bit_widths = [], [], [], [], []
    src_ranges, dst_ranges = [], []
    for dst, src in zip(dsts, srcs):
        if (
            dst.dtype not in supported
            or src.dtype not in supported
            or dst.device != device
            or src.device != device
            or dst.shape != src.shape
            or dst.ndim not in (1, 2)
            or dst.numel() > max_numel
            or dst.requires_grad
            or src.requires_grad
            or src.is_neg()
            or dst.is_neg()
        ):
            return False
        same_dtype = dst.dtype == src.dtype
        if not same_dtype and not (
            dst.dtype in (torch.int32, torch.int64)
            and src.dtype in (torch.int32, torch.int64)
        ):
            return False
        n = dst.numel()
        c = max(dst.shape[-1], 1)
        ds = dst.stride() if dst.ndim == 2 else (0, dst.stride(0))
        ss = src.stride() if src.ndim == 2 else (0, src.stride(0))
        if ds[1] <= 0 or (dst.ndim == 2 and ds[0] < c * ds[1]):
            return False
        sizes.append(n)
        cols.append(c)
        src_strides.append(ss)
        dst_strides.append(ds)
        bit_widths.append(dst.element_size() * 8 if same_dtype else 0)
        for tensor, ranges in ((src, src_ranges), (dst, dst_ranges)):
            first = tensor.data_ptr()
            extent = (
                (sum((d - 1) * s for d, s in zip(tensor.shape, tensor.stride())) + 1)
                * tensor.element_size()
                if n
                else 0
            )
            ranges.append((first, first + extent))
    for i, (first, last) in enumerate(dst_ranges):
        for j, (other_first, other_last) in enumerate(src_ranges):
            if first < other_last and other_first < last:
                if (
                    i != j
                    or dsts[i].data_ptr() != srcs[i].data_ptr()
                    or dsts[i].stride() != srcs[i].stride()
                    or dsts[i].dtype != srcs[i].dtype
                ):
                    return False
        for other_first, other_last in dst_ranges[:i]:
            if first < other_last and other_first < last:
                return False
    if dense_row:
        if pdl_kwargs:
            return False
        return _try_dense_row_copy(dsts, srcs, sizes)
    largest = max(sizes)
    if largest:
        # H88: a larger block when a field exceeds the 8192-element default (fewer idle CTAs).
        block = 256 if largest <= 8192 else 1024
        extra = {}
        if pdl_kwargs:
            extra = dict(pdl_kwargs)
            extra["USE_PDL"] = True
        _small_copy_kernel[(len(dsts), triton.cdiv(largest, block))](
            tuple(srcs),
            tuple(dsts),
            tuple(sizes),
            tuple(cols),
            tuple(src_strides),
            tuple(dst_strides),
            tuple(bit_widths),
            BLOCK=block,
            **extra,
        )
    return True


@triton.jit
def _write_host_ints_kernel(destinations, encoded):
    for i in tl.static_range(len(encoded)):
        for j in tl.static_range(len(encoded[i])):
            tl.store(destinations[i] + j, encoded[i][j] >> 4)


def write_host_ints(dsts, values):
    """Write host integer lists into small 1-D CUDA tensors with one launch.

    The values travel as kernel arguments, so unlike a host-to-device copy the
    write never waits on a copy engine behind other transfers.
    """
    if _H137_TRACE:
        from sglang.srt.speculative import h137_glue

        if h137_glue.trace_active():
            h137_glue.trace_note(f"write_host_ints {[len(v) for v in values]}")
    if len(dsts) != len(values):
        raise ValueError(
            f"write_host_ints got {len(dsts)} tensors and {len(values)} value lists"
        )
    for dst, row in zip(dsts, values):
        if (
            dst.device.type != "cuda"
            or dst.dtype not in (torch.int32, torch.int64)
            or dst.ndim != 1
            or not dst.is_contiguous()
            or dst.numel() != len(row)
        ):
            raise ValueError(
                "write_host_ints needs contiguous 1-D int32/int64 CUDA tensors "
                f"matching the value counts; got {dst.dtype} {tuple(dst.shape)} "
                f"on {dst.device} for {len(row)} values"
            )
    # Triton keys a compiled kernel on every int inside a tuple argument (equal to
    # 1, divisible by 16) even under do_not_specialize. 16 * v + 3 is odd and never
    # 1, so one compiled kernel serves all values of a given shape.
    encoded = tuple(tuple(16 * int(v) + 3 for v in row) for row in values)
    _write_host_ints_kernel[(1,)](tuple(dsts), encoded, num_warps=1)


def h88_pdl_kwargs():
    """H88 (SGLANG_OPT_SPEC_ACCEPT_GLUE_PDL, default off): launch kwargs that make an accept-path glue kernel
    wait on its predecessor at entry and then trigger its dependents (programmatic dependent
    launch). Read per call, so a captured graph follows the switch at capture time."""
    import os

    if os.environ.get("SGLANG_OPT_SPEC_ACCEPT_GLUE_PDL", "").strip().lower() in ("1", "true", "yes", "on"):
        return {"H88_PDL": True, "launch_pdl": True}
    return {}
