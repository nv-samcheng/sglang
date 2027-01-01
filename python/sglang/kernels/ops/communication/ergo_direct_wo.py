# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""Verified-shape TP8 BF16 WO direct owner publication and immediately following AR."""

import torch

from sglang.kernels.jit.utils import is_arch_support_pdl, load_jit

_SLOT = 2 << 20
_TACTICS = {m: (64, 32, 1, 9) if m <= 32 else (64, 64, 1, 6) for m in range(24, 65, 8)}


def require(condition, field):
    if not condition:
        raise RuntimeError(f"Unsupported Ergo direct WO configuration ({field})")


class DirectWO:
    def __init__(self, model, min_rows, rank, trigger, cluster):
        from sglang.srt.distributed.device_communicators.pynccl_allocator import (
            is_symmetric_memory_enabled,
        )
        from sglang.srt.layers.quantization import unquant

        require(min_rows in _TACTICS, "minimum rows")
        require(not is_symmetric_memory_enabled(), "symmetric allocator")
        require(model.compute_dtype == torch.bfloat16, "compute dtype")
        require(not torch.cuda.is_current_stream_capturing(), "JIT during capture")
        self.min_rows = min_rows
        self.device = torch.device("cuda", torch.cuda.current_device())
        require(torch.cuda.get_device_capability() == (10, 3), "SM103")
        require(is_arch_support_pdl() and trigger and cluster == 8, "PDL and cluster")
        self.lease = lease = model.ar_norm_lease
        require(
            lease is not None and lease.world_size == 8 and 0 <= lease.rank == rank < 8,
            "TP8",
        )
        require(lease.has_multicast and lease.request.push_slot_bytes == _SLOT, "MC")
        require(unquant._enable_bf16_splitk_gemm, "CuTeDSL backend")
        for m, tactic in _TACTICS.items():
            key = (m, 8192, 1024)
            require(unquant._BF16_WIDE_SPLITK_TACTICS.get(key) == tactic, "wide tactic")
        self.rank = rank
        require(len(model.layers) == 64, "layer count")
        for layer in model.layers:
            wo = layer.attention.wo
            w = wo.weight
            require(wo.bias is None and w.shape == (8192, 1024), "WO dimensions")
            require(
                w.dtype == torch.bfloat16
                and w.device == self.device
                and not w.requires_grad,
                "weights",
            )
            require(w.is_contiguous() and w.data_ptr() % 32 == 0, "weight alignment")
        require(unquant.get_bf16_gemm_backend().is_cutedsl(), "CuTeDSL")
        require(unquant._BF16_LOW_M_AUTOTUNE_MAX_M == 16, "autotune threshold")
        self.u = unquant
        self.ptrs = None
        self.handles = {}
        self.consume = load_jit(
            "ergo_direct_wo_owner_tp8",
            cuda_files=["distributed/fused_all_reduce/push/ergo_wo_consume.cuh"],
            cuda_wrappers=[("run", "host::distributed::push::wo_consume")],
        )

    def prepare(self, fb, comm, two_shot, m):
        # Use the existing row-owner protocol only on the selected verify buckets.
        if comm is None or not two_shot or not fb.forward_mode.is_target_verify():
            return None
        if m < self.min_rows or m not in _TACTICS:
            return None
        if self.u._flashinfer_autotuner.is_tuning_mode:
            return None
        require(not torch.compiler.is_compiling(), "eager and capture only")
        capturing = torch.cuda.is_current_stream_capturing()
        require(not capturing or m in self.handles, "missing eager warmup")
        require(self.device.index == torch.cuda.current_device(), "current device")
        lease = self.lease
        require(lease.get_communicator() is comm, "communicator changed")
        if self.ptrs is None:
            from cutlass.cute.runtime import make_ptr

            from sglang.kernels.ops.gemm import (
                dense_bf16_gemm_sm100_splitk_epilogue as gen,
            )

            # Only touch finalized planes after _ar_norm_comm acquires them.
            require(
                comm.push.slot_bytes == lease.capacity.push_slot_bytes == _SLOT,
                "physical slot",
            )
            require(
                comm.world_size == 8 and comm.rank == self.rank, "communicator rank"
            )
            slots, epoch = lease.data.push_slots, lease.control.epoch
            require(
                epoch.dtype == torch.int64
                and epoch.shape == (1,)
                and epoch.device == self.device
                and epoch.data_ptr() > 0
                and epoch.data_ptr() % 8 == 0,
                "epoch",
            )
            require(
                len(slots) == 8
                and all(
                    s.is_cuda
                    and s.shape == (16, _SLOT)
                    and s.is_contiguous()
                    and s.dtype == torch.uint8
                    for s in slots
                ),
                "push slots",
            )
            # The packed stores index both phases using the slot size as
            # stride. A larger shared backing plane cannot use this addressing.
            bases = sorted(s.data_ptr() for s in slots)
            require(
                bases[0] > 0
                and all(b - a >= 16 * _SLOT for a, b in zip(bases, bases[1:])),
                "overlapping slots",
            )
            addresses = [s.data_ptr() + self.rank * _SLOT for s in slots]
            require(
                len(set(addresses)) == 8 and all(v and v % 32 == 0 for v in addresses),
                "peer addresses",
            )
            self.gen = gen
            self.peers = torch.tensor(addresses, device=self.device, dtype=torch.int64)

            def ptr(x):
                return make_ptr(
                    gen.cutlass.Uint32,
                    x.data_ptr(),
                    gen.cute.AddressSpace.gmem,
                    assumed_align=8,
                )

            require(self.peers.data_ptr() % 16 == 0, "uint64x2 peer table")
            self.ptrs = [ptr(epoch), ptr(self.peers)]
        return self

    def run(self, comm, wo, act, res, bn, blend, nn):
        m = res.shape[0]
        require(m in _TACTICS and m >= self.min_rows, "selected rows")
        require(act.dtype == torch.bfloat16 and act.device == self.device, "activation")
        require(
            act.shape == (m, 1024) and act.is_contiguous() and act.data_ptr() % 32 == 0,
            "input layout",
        )
        require(
            res.dtype == torch.float32
            and res.shape == (m, 8192)
            and res.device == self.device,
            "residual",
        )
        res = res.contiguous()
        selected = self.u._BF16_WIDE_SPLITK_TACTICS.get((m, 8192, 1024))
        require(
            self.u._enable_bf16_splitk_gemm and selected == _TACTICS[m], "wide tactic"
        )
        y = torch.empty_like(res)
        z = torch.empty((m, 8192), dtype=torch.bfloat16, device=act.device)
        gen = self.gen
        tensors = gen._to_cute_swap(act, wo.weight.T, z, None)
        require(tensors[4] == (2, 1, 1), "WO leading dimensions")
        stream = gen._cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        if m not in self.handles:
            require(
                not torch.cuda.is_current_stream_capturing(), "missing eager warmup"
            )
            tactic = gen.SplitKTactic(*_TACTICS[m])
            gen.validate_tactic(tactic, m, 8192, 1024, max_m=128)
            op = gen.SplitKDenseGemmKernel(tactic=tactic, use_pdl=True, has_bias=False)
            args = gen._make_compile_repr_tensors(torch.bfloat16, False, *tensors[4])
            self.handles[m] = gen.cute_ext.compile(
                gen._bmm_wo_owner, op, *args[:3], *self.ptrs, stream
            )
        fn = self.handles[m]
        fn(*tensors[:3], *self.ptrs, stream)
        self.consume.run(
            comm,
            res,
            bn.weight,
            blend.branch_coefficient,
            blend.residual_coefficient,
            nn.weight,
            y,
            z,
            bn.eps,
        )
        return y, z
