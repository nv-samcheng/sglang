# SPDX-License-Identifier: Apache-2.0
"""Unit test: the fused Ergo gate under attention-DP MegaMoE takes the explicit
per-rank row bound at any EP width."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.moe import ergo_mega_moe as mm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestErgoDpFusedGate(CustomTestCase):
    def _route(self, dp, ep=16, launch=4):
        stock, fused = Mock(), Mock()
        module = Mock(replica_plan=None, replica_votes=None)
        rows = Mock(shape=(launch, 8192), is_cuda=True, dtype=torch.bfloat16)
        module.compute_router_logits.return_value = Mock(
            shape=(launch, 256), dtype=torch.float32
        )
        router = module.topk_router
        router.enable_waterfill = False
        router.topk_config = SimpleNamespace(
            top_k=8,
            renormalize=True,
            apply_routed_scaling_factor_on_output=True,
            routed_scaling_factor=2.8284271247461903,
            correction_bias=Mock(shape=(256,), dtype=torch.float32),
            use_grouped_topk=False,
            custom_routing_function=None,
            scoring_func="sigmoid",
        )
        router.routing_inputs.return_value = (object(), None)
        buf = Mock(mma_type="fp8xfp4", num_topk=8, hidden=8192)
        buf.group.size.return_value = ep
        moe = SimpleNamespace(expert_distribution_recorder_mode=None)
        imports = {
            "sglang.kernels.ops.moe.dsv4": SimpleNamespace(mega_moe_pre_dispatch=stock),
            "sgl_nvidia_mega.ergo.gate_dispatch": SimpleNamespace(gate_dispatch=fused),
            "sglang.kernels.arch": SimpleNamespace(
                current_arch=lambda: SimpleNamespace(is_sm=lambda a, b: True)
            ),
            "sglang.srt.runtime_context": SimpleNamespace(
                get_exec=lambda: SimpleNamespace(moe=moe)
            ),
            "sglang.srt.state_capturer.routed_experts": SimpleNamespace(
                get_global_experts_capturer=lambda: None
            ),
            "sglang.srt.layers.moe.topk": SimpleNamespace(
                _sigmoid_gate_masks_padded_rows=lambda *args: True,
                can_postprocess_precomputed_topk=lambda cfg: True,
            ),
        }
        bound = object()
        topo = mm._DpTopology(ep, 8, 0, 0, False, None) if dp else None
        with (
            patch.dict(sys.modules, imports),
            patch.object(mm, "_DP", topo),
            mm.envs.SGLANG_OPT_ERGO_MEGA_MOE_FUSED_GATE.override(True),
        ):
            mm._route_into_buffer(
                module, buf, rows, launch_rows=launch, num_token_non_padded=bound
            )
        self.assertEqual(fused.call_count + stock.call_count, 1)
        if fused.call_count:
            self.assertIs(fused.call_args.kwargs["num_token_non_padded"], bound)
        else:
            self.assertIs(router.call_args.kwargs["num_token_non_padded"], bound)
        return bool(fused.call_count)

    def test_dp_takes_the_explicit_bound(self):
        for ep in (8, 16, 32):
            self.assertTrue(self._route(True, ep=ep))

    def test_fallbacks(self):
        self.assertFalse(self._route(True, launch=9))
        self.assertFalse(self._route(False, ep=8))


if __name__ == "__main__":
    unittest.main()
