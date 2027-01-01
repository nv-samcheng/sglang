"""Private DS7 TP8 diagnostic. Never enable without per-shape bit checks."""

import hashlib
import json
import logging
from pathlib import Path

import torch

from sglang.srt.distributed.device_communicators.triton_symm_mem_ag import (
    MultimemAllGatherer,
)
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_parallel

from .fc8_lt import WORK, Library, Plan
from .fc8_plans import METHOD, PLANS, SPEC_SHA

_LOG = logging.getLogger(__name__)


def _agree(group, okay, where):
    status = torch.tensor([int(okay)], dtype=torch.int32, device="cpu")
    torch.distributed.all_reduce(status, op=torch.distributed.ReduceOp.MIN, group=group)
    if status.item() != 1:
        raise RuntimeError(f"FC8 control failed at {where}")


def _library():
    (path,) = {
        Path(line.split()[-1])
        for line in Path("/proc/self/maps").read_text().splitlines()
        if "/libcublasLt.so." in line
    }
    header = path.resolve().parent.parent / "include/cublasLt.h"
    if (
        hashlib.sha256(header.read_bytes()).hexdigest()
        != "95268583832b0da6daaa7a7fb2c4d6c560d15e5fe5ea77f3f4ff715125452ab4"
    ):
        raise RuntimeError("FC8 unknown cuBLASLt header")
    lib = Library(path)
    if lib.GetVersion() != 130801:
        raise RuntimeError("FC8 unknown cuBLASLt library")
    return lib


class ExactColumns:
    def __init__(self, rank, model, side, hidden, eligible):
        parallel = get_parallel()
        group = parallel.tp_group.cpu_group
        if torch.distributed.get_world_size(group) != 8:
            raise RuntimeError("FC8 requires all TP workers")
        self.group = group
        self.side = side
        self.rank = rank
        self.device = hidden.device
        _agree(
            group,
            eligible
            and torch.distributed.get_rank(group) == rank == parallel.tp_rank
            and parallel.tp_size == 8
            and not parallel.attn_dp_enabled
            and parallel.attn_cp_size == 1
            and torch.cuda.get_device_capability(self.device) == (10, 3)
            and int(envs.SGLANG_DSPARK_COMMIT_PROJ_GREEN_SMS.get()) == 24
            and not envs.SGLANG_OPT_DSPARK_COMMIT_PROJ_TP_COLUMNS.get()
            and torch.__version__ == "2.15.0+cu134"
            and torch.version.cuda == "13.4"
            and type(model.fc) is torch.nn.Linear
            and model.fc.weight.is_contiguous()
            and model.fc.weight.device == self.device
            and model.fc.weight.data_ptr() % 256 == 0,
            "platform",
        )
        self.weight = model.fc.weight[rank * 1024 : (rank + 1) * 1024]
        self.gatherer = MultimemAllGatherer(max_tokens=512)
        _agree(group, self.gatherer.prebuild_pending, "topology")
        built = self.gatherer.prebuild(hidden_size=1024, dtype=torch.bfloat16)
        _agree(group, built and self.gatherer.covers_rows(512, 1024), "multicast")
        state = self.gatherer._state
        _agree(
            group,
            state.world_size == 8
            and state.hidden_dim == 8192
            and state.rank_in_group == rank,
            "dimensions",
        )
        self.buf = torch.empty((512, 1024), dtype=torch.bfloat16, device=self.device)
        self.scratch = torch.empty(WORK, dtype=torch.uint8, device=self.device)
        error = None
        try:
            self.lib = _library()
            self.plans = {
                rows: Plan(self.lib, rows, 1024, cfg) for rows, cfg in PLANS.items()
            }
        except Exception as exc:
            error = exc
            _LOG.error("FC8 plan initialization error %s", type(exc).__name__)
        _agree(group, error is None, "algorithms")
        _LOG.info(
            "FC8_SETUP %d %s %s %d %d %s",
            rank,
            METHOD,
            SPEC_SHA,
            len(self.plans),
            self.lib.GetVersion(),
            hashlib.sha256(
                json.dumps(
                    [
                        [m, sorted(self.plans[m].readback.items())]
                        for m in sorted(self.plans)
                    ]
                ).encode()
            ).hexdigest(),
        )

    def local(self, hidden):
        rows = hidden.shape[0]
        target = self.buf[:rows]
        plan = self.plans[rows]
        # bind validates exact layout, alignment, dtype and scratch on this stream.
        local = plan.bind(hidden, self.weight, target, self.scratch, self.side).run()
        # The caller records the hidden activation on this stream. Avoid
        # retaining large target activations on every prebuilt plan.
        plan.keep = None
        return local

    def gather(self, local):
        if not (
            local.is_contiguous()
            and local.dtype == torch.bfloat16
            and local.data_ptr() % 256 == 0
            and local.shape[1] == 1024
            and self.gatherer.covers_rows(local.shape[0], 1024)
        ):
            raise RuntimeError("FC8 invalid gather input")
        return self.gatherer(local)

    def project(self, model, hidden):
        assembled = self.gather(self.local(hidden))
        result = model.hidden_norm(assembled)
        if (
            result.untyped_storage().data_ptr()
            == assembled.untyped_storage().data_ptr()
        ):
            raise RuntimeError("FC8 aliased norm")
        return result

    def calibrate(self, model, hidden, bs, iteration, index):
        if (
            hidden.shape != (8 * bs, 40960)
            or torch.cuda.current_stream().cuda_stream != self.side.cuda_stream
        ):
            raise RuntimeError("FC8 calibration shape or stream")
        raw = model.fc(hidden)
        expected = model.project_target_hidden(hidden)
        local = self.local(hidden)
        assembled = self.gather(local)
        before = assembled.clone()
        actual = model.hidden_norm(assembled)
        sl = raw[:, 1024 * self.rank : 1024 * (self.rank + 1)]
        if any(
            t.dtype != torch.bfloat16 or t.shape != (8 * bs, 8192)
            for t in (raw, expected, assembled, actual)
        ):
            raise RuntimeError("FC8 calibration output")
        errors = torch.stack(
            [
                (local.view(torch.int16) != sl.view(torch.int16)).sum(),
                (raw.view(torch.int16) != before.view(torch.int16)).sum(),
                (expected.view(torch.int16) != actual.view(torch.int16)).sum(),
                (~torch.isfinite(raw)).sum(),
                (~torch.isfinite(expected)).sum(),
                (~torch.isfinite(before)).sum(),
                (~torch.isfinite(actual)).sum(),
                (before.view(torch.int16) != assembled.view(torch.int16)).sum(),
            ]
        ).tolist()
        errors.append(
            int(
                actual.untyped_storage().data_ptr()
                == assembled.untyped_storage().data_ptr()
            )
        )
        _LOG.info(
            "FC8_WORDS %d %d %d %d %s",
            self.rank,
            bs,
            iteration,
            index,
            " ".join(map(str, errors)),
        )
        _agree(self.group, not any(errors), "same-input parity")
        return actual
