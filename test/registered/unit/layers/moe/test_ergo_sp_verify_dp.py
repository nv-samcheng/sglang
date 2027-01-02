# SPDX-License-Identifier: Apache-2.0
"""Unit test: the row-sharded Ergo verify under attention DP."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.communication import ergo_sp_verify as spv
from sglang.srt.layers.communication import ergo_sp_verify_dp as dp
from sglang.srt.layers.moe import ergo_mega_moe as mm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

MODE = SimpleNamespace(is_decode=lambda: False, is_target_verify=lambda: True)


def _topo(rank=0, groups=2, width=8):
    g, a = divmod(rank, width)
    return mm._DpTopology(width * groups, width, a, g * width, False, None)


def _fb(counts, bound=5, **kw):
    d = dict(
        forward_mode=MODE,
        global_num_tokens_cpu=counts,
        num_token_non_padded=torch.tensor(bound, dtype=torch.int32),
        attn_tp_sequence_sharded=True,
    )
    d.update(kw)
    return SimpleNamespace(**d)


def _state(**kw):
    d = dict(
        max_tokens=512,
        view_kw=False,
        small_flags=19,
        small_rows=128,
        tuned=False,
        dp_keep=False,
        replicas=False,
    )
    d.update(kw)
    return SimpleNamespace(**d)


class TestErgoSpVerifyDp(CustomTestCase):
    def setUp(self):
        for p in (
            patch.object(mm, "_capturing", lambda: True),
            patch.object(spv, "MIN_TOKENS", 128),
            patch.object(spv, "_state", _state()),
        ):
            p.start()
            self.addCleanup(p.stop)

    def _votes(self, counts, **kw):
        votes = set()
        for rank in range(8 * len(counts)):
            with patch.object(mm, "_DP", _topo(rank, len(counts))):
                cfg = spv.config(_fb(list(counts), **kw), counts[rank // 8])
                votes.add(cfg is not None)
        self.assertEqual(len(votes), 1)
        return votes.pop()

    def test_agreement(self):
        self.assertTrue(self._votes([256, 256]))
        self.assertTrue(self._votes([128] * 4))
        self.assertFalse(self._votes([64, 64]))
        self.assertFalse(self._votes([1024, 1024]))
        self.assertFalse(self._votes([256, 128]))
        self.assertFalse(self._votes([256, 0]))
        self.assertFalse(self._votes([252, 252]))
        self.assertFalse(self._votes([256, 256], is_extend_in_batch=True))
        self.assertFalse(
            self._votes([256, 256], dp_spec_prefill_coordination_applied=True)
        )
        self.assertFalse(self._votes([256, 256], num_token_non_padded=None))
        self.assertFalse(self._votes([256, 256], attn_tp_sequence_sharded=False))
        with patch.object(mm, "_capturing", lambda: False):
            self.assertFalse(self._votes([256, 256]))

    def test_unaligned_buckets(self):
        # 20 requests x 9 verify rows: 23 rows per rank, 19 on the last.
        with patch.object(mm, "dp_any_bucket", lambda: True):
            self.assertTrue(self._votes([180, 180]))
            self.assertFalse(self._votes([180, 171]))
            fb = _fb([180, 180], bound=19)
            with patch.object(mm, "_DP", _topo(rank=15)):
                plan = mm._dp_plan(180, fb)
                self.assertEqual((plan.launch_rows, plan.first, plan.live), (23, 161, 19))
                self.assertIs(dp.live_rows(fb, 180), fb.num_token_non_padded)

    def test_without_dp(self):
        fb = _fb(None, attn_tp_sequence_sharded=False)
        with (
            patch.object(mm, "_DP", None),
            patch.object(mm, "_capturing", lambda: False),
        ):
            self.assertIsNotNone(spv.config(fb, 252))
            self.assertIsNone(dp.live_rows(fb, 252))
            need = {"TP8 / EP8 without attention DP": False}
            self.assertIs(dp.relax(need, 8), need)
            self.assertFalse(dp.keep_moe_flags())

    def test_layout(self):
        need = {
            "TP8 / EP8 without attention DP": False,
            "--disable-attn-tp-gather": False,
            "DeepGEMM MegaMoE": True,
        }
        with patch.object(mm, "_DP", _topo()):
            self.assertTrue(all(dp.relax(need, 8).values()))
            self.assertIn("DeepGEMM MegaMoE", dp.relax(need, 8))
        with patch.object(mm, "_DP", _topo(width=4)):
            self.assertFalse(all(dp.relax(need, 8).values()))

    def test_route_masks_padding(self):
        fb = _fb([256, 256], bound=7)
        route, gate = Mock(), Mock(return_value=False)
        fake = SimpleNamespace(_route_into_buffer=route, _try_fused_gate_dispatch=gate)
        logits = object()
        E = SimpleNamespace(_ROUTER_GEMV=True, linear_bf16_fp32=lambda r, w: logits)
        ff = SimpleNamespace(gate_kernel=None, compute_router_logits=lambda r: logits)
        with patch.object(mm, "_DP", _topo(rank=11)):
            live = dp.live_rows(fb, 256)
            self.assertIs(live, fb.num_token_non_padded)
            cfg = {**spv.config(fb, 256), "gemv": 16, "fgate": 1}
            x = torch.empty(32, 1)
            spv._route(ff, None, x, live, cfg, E, fake)
            self.assertEqual(gate.call_args.args[3:], (logits, 32, live))
            self.assertIs(route.call_args.kwargs["num_token_non_padded"], live)
            self.assertIs(route.call_args.kwargs["router_logits"], logits)
            gate.return_value = True
            spv._route(ff, None, x, live, cfg, E, fake)
            self.assertEqual(route.call_count, 1)
            with self.assertRaises(RuntimeError):
                dp.live_rows(_fb([256, 128]), 128)

    def test_rank_local_gate_fallback_preserves_router(self):
        rows = torch.empty(4, 1)
        live = torch.tensor([3], dtype=torch.int32)
        logits = torch.empty(4, 256)
        compute = Mock(return_value=logits)
        inputs = Mock(return_value=(None, None))
        ff = SimpleNamespace(
            compute_router_logits=compute, topk_router=SimpleNamespace(routing_inputs=inputs)
        )
        cfg = dict(gemv=16, tm=False, fgate=True)
        gate = Mock(return_value=False)
        route = Mock()
        fake = SimpleNamespace(_route_into_buffer=route, _try_fused_gate_dispatch=gate)
        with patch.object(spv, "_dp", None), patch.object(
            spv, "_state", SimpleNamespace(replicas=False)
        ):
            spv._route(ff, None, rows, live, cfg, None, fake)
        compute.assert_called_once_with(rows)
        self.assertIs(gate.call_args.kwargs["bound"], live)
        self.assertIs(route.call_args.kwargs["router_logits"], logits)
        self.assertIs(route.call_args.kwargs["num_token_non_padded"], live)
        self.assertIs(ff.compute_router_logits, compute)
        self.assertIs(ff.topk_router.routing_inputs, inputs)

    def test_moe_flags(self):
        cfg = {"moe": -1}
        self.assertEqual(spv._moe_flags(cfg, 24), 0)
        with patch.object(spv, "_state", _state(dp_keep=True)):
            self.assertIsNone(spv._moe_flags(cfg, 24))
            self.assertEqual(spv._moe_flags({"moe": 0}, 24), 0)
        with patch.object(mm, "_DP", _topo()):
            self.assertTrue(dp.keep_moe_flags())


if __name__ == "__main__":
    unittest.main()
