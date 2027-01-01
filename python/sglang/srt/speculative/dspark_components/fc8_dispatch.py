"""Eager TP8 draft commit projection for the checked DS7 static path."""

import logging

import torch

from sglang.srt.runtime_context import get_parallel

from .fc8_impl import ExactColumns
from .fc8_plans import PLANS


logger = logging.getLogger(__name__)


class CommitColumns:
    """One lifetime per TP worker. Only dispatch shapes exercised by the study."""

    batches = frozenset({24, 28, 30, 32, 34, 36, 38, 40, 44, 48, 56, 64})

    def __init__(self):
        if not __debug__ or not all(8 * b in PLANS for b in self.batches):
            raise RuntimeError("Missing FC8 validation checks or plans")
        self.engine = None
        self.checked = set()

    def select(self, executor, model, hidden, bs, side, tp_columns, stride):
        # Identical on all ranks. Local failures must never silently select a
        # different collective path. The side stream is serialized per worker.
        if bs not in self.batches:
            return False
        eligible = (
            not tp_columns
            and side is executor._commit_proj_green_stream
            and executor.gamma == 7
            and stride == 8
            and executor.verify_epilogue is None
            and executor._tp_top_p is not None
            and executor._tp_top_p.world_size == 8
            and executor._row_graph is None
            and not executor._reuse_row_output
            and hidden.dtype == torch.bfloat16
            and hidden.shape == (bs * stride, 40960)
            and hidden.is_contiguous()
            and hidden.data_ptr() % 256 == 0
            and not torch.cuda.is_current_stream_capturing()
            and model.fc.weight.dtype == torch.bfloat16
            and model.fc.weight.shape == (8192, 40960)
            and model.fc.bias is None
        )
        if self.engine is None:
            rank = get_parallel().tp_rank
            self.engine = ExactColumns(rank, model, side, hidden, eligible)
            self.model = model
            self.weight = model.fc.weight.data_ptr()
        if (
            not eligible
            or self.engine.side is not side
            or self.model is not model
            or self.weight != model.fc.weight.data_ptr()
            or self.engine.device != hidden.device
        ):
            raise RuntimeError("FC8 projection preconditions changed")
        return True

    def project(self, model, hidden, bs):
        if bs not in self.checked:
            # Compare exactly on the first real tensor of every shape. Calibration
            # is part of the running service including any CPU synchronization.
            out = self.engine.calibrate(model, hidden, bs, 0, -1)
            self.checked.add(bs)
            logger.info("FC8 parity passed on rank %d B%d", self.engine.rank, bs)
            return out
        return self.engine.project(model, hidden)
