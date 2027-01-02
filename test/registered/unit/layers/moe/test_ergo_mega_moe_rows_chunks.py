# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""Unit test: Ergo MegaMoE in sequence-parallel extends
(SGLANG_ERGO_MEGA_MOE_SEQ_PARALLEL).

``forward_ergo_mega_moe_rows`` over one or several capacity chunks: a
sequence-parallel extend with more rows per rank than the MegaMoE buffer's
per-rank capacity runs as several launches, each rank-local
(``broadcast_y=False``), and the padding rows get no routes and zero output.
The warm-up builds the rank-local kernels only when the server runs
sequence-parallel extends. The DeepGEMM launch and routing are faked on CPU.
"""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.communication import ergo_seq_parallel
from sglang.srt.layers.moe import ergo_mega_moe
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestErgoMegaMoeRowsChunks(CustomTestCase):
    def _run(self, rows, num_real_rows, capacity, live_rows=None):
        hidden = 8
        x = torch.arange(rows * hidden, dtype=torch.float32).view(rows, hidden) + 1
        module = SimpleNamespace(experts=SimpleNamespace(_mega_moe_weights_built=True))
        buf = SimpleNamespace(num_max_tokens_per_rank=capacity, routed=None)
        routes = []

        def fake_route(module_, buf_, part, *, num_token_non_padded):
            if live_rows is None:
                self.assertIsNone(num_token_non_padded)
            else:
                remaining = max(0, live_rows.item() - len(routes) * capacity)
                self.assertEqual(num_token_non_padded.item(), remaining)
                part = part[:remaining]
            # The buffer rows past len(part) get no routes: a zero output row.
            routes.append(part.shape[0])
            buf_.routed = torch.zeros(capacity, part.shape[1])
            buf_.routed[: part.shape[0]] = part

        def fake_launch(module_, buf_, y, *, broadcast_y=True):
            self.assertFalse(broadcast_y)
            y.copy_(buf_.routed[: y.shape[0]] * 2)

        with (
            patch.object(ergo_mega_moe, "get_ergo_mega_moe_buffer", lambda m: buf),
            patch.object(ergo_mega_moe, "_route_into_buffer", fake_route),
            patch.object(ergo_mega_moe, "_launch", fake_launch),
        ):
            out = ergo_mega_moe.forward_ergo_mega_moe_rows(
                module, x, num_real_rows, live_rows
            )
        expected = x * 2
        expected[num_real_rows:] = 0
        if live_rows is not None:
            expected[live_rows.item() :] = 0
        return out, expected, routes

    def test_replay_bound_is_relative_to_each_chunk(self):
        out, expected, routes = self._run(
            10, 10, 4, torch.tensor([5], dtype=torch.int32)
        )
        self.assertEqual(routes, [4, 1, 0])
        torch.testing.assert_close(out, expected)

    def test_rows_above_capacity_run_every_chunk(self):
        # TP4 chunked prefill 16384 -> 4096 rows per rank > capacity 3840.
        out, expected, routes = self._run(4096, 4090, 3840)
        self.assertEqual(routes, [3840, 250])
        torch.testing.assert_close(out, expected)

    def test_three_chunks_and_padding_only_tail(self):
        out, expected, routes = self._run(10, 6, 4)
        self.assertEqual(routes, [4, 2, 0])
        torch.testing.assert_close(out, expected)

    def test_single_chunk(self):
        # TP8 chunked prefill 16384 -> 2048 rows per rank, capacity 3840.
        out, expected, routes = self._run(2048, 2041, 3840)
        self.assertEqual(routes, [2041])
        torch.testing.assert_close(out, expected)

    def test_unbuilt_weights_raise(self):
        module = SimpleNamespace(experts=SimpleNamespace())
        with self.assertRaises(RuntimeError):
            ergo_mega_moe.forward_ergo_mega_moe_rows(module, torch.zeros(4, 8), 4)


class TestErgoFusedGate(CustomTestCase):
    def _check(
        self,
        expected,
        *,
        enabled=True,
        launch=8,
        live=7,
        ep=8,
        mask=True,
        remap=False,
        record=False,
        capture=False,
        scale=2.8284271247461903,
    ):
        stock, fused = Mock(), Mock()
        rows = Mock(shape=(live, 8192), is_cuda=True, dtype=torch.bfloat16)
        logits = Mock(shape=(live, 256), dtype=torch.float32)
        bias = Mock(shape=(256,), dtype=torch.float32)
        module = Mock(replica_plan=None, replica_votes=None)
        module.compute_router_logits.return_value = logits
        router = module.topk_router
        router.enable_waterfill = False
        router.topk_config = SimpleNamespace(
            top_k=8,
            renormalize=True,
            apply_routed_scaling_factor_on_output=True,
            routed_scaling_factor=scale,
            correction_bias=bias,
            use_grouped_topk=False,
            custom_routing_function=None,
            scoring_func="sigmoid",
        )
        count = object()
        router.routing_inputs.return_value = (count, object() if remap else None)
        buf = Mock(mma_type="fp8xfp4", num_topk=8, hidden=8192)
        buf.group.size.return_value = ep
        moe = SimpleNamespace(
            expert_distribution_recorder_mode="stats" if record else None
        )
        imports = {
            "sglang.kernels.ops.moe.dsv4": SimpleNamespace(mega_moe_pre_dispatch=stock),
            "sgl_nvidia_mega.ergo.gate_dispatch": SimpleNamespace(gate_dispatch=fused),
            "sglang.kernels.arch": SimpleNamespace(
                current_arch=lambda: SimpleNamespace(
                    is_sm=lambda a, b: (a, b) == (10, 3)
                )
            ),
            "sglang.srt.runtime_context": SimpleNamespace(
                get_exec=lambda: SimpleNamespace(moe=moe)
            ),
            "sglang.srt.state_capturer.routed_experts": SimpleNamespace(
                get_global_experts_capturer=lambda: object() if capture else None
            ),
            "sglang.srt.layers.moe.topk": SimpleNamespace(
                _sigmoid_gate_masks_padded_rows=lambda *args: mask,
                can_postprocess_precomputed_topk=lambda cfg: True,
            ),
        }
        with (
            patch.dict(sys.modules, imports),
            ergo_mega_moe.envs.SGLANG_OPT_ERGO_MEGA_MOE_FUSED_GATE.override(enabled),
        ):
            ergo_mega_moe._route_into_buffer(module, buf, rows, launch_rows=launch)
        self.assertEqual(fused.call_count, int(expected))
        self.assertEqual(stock.call_count, int(not expected))
        self.assertEqual(router.call_count, int(not expected))
        if expected:
            self.assertIs(fused.call_args.kwargs["num_token_non_padded"], count)
            self.assertIs(fused.call_args.args[1], logits)
            self.assertIs(fused.call_args.args[2], bias)
            self.assertEqual(fused.call_args.args[-1], launch)

    def test_padding(self):
        self._check(True)
        self._check(True, launch=1, live=0)

    def test_fallbacks(self):
        self._check(False, enabled=False)
        self._check(False, launch=None)
        self._check(False, launch=9)
        self._check(False, ep=4)
        self._check(False, mask=False)
        self._check(False, remap=True)
        self._check(False, record=True)
        self._check(False, capture=True)
        self._check(False, scale=1.0)


class TestErgoMegaMoeWarmUp(CustomTestCase):
    def _warm_up(self, seq_parallel: bool):
        capacity, num_ranks, hidden = 40, 4, 8
        buf = SimpleNamespace(
            group=SimpleNamespace(size=lambda: num_ranks),
            num_experts=16,
            num_max_tokens_per_rank=capacity,
            num_topk=2,
            mma_type="fp8_fp4",
            hidden=hidden,
            gathered_y=torch.zeros(num_ranks * capacity, hidden),
            topk_idx=torch.zeros(capacity, 2, dtype=torch.int32),
            topk_weights=torch.ones(capacity, 2),
        )
        fake_deep_gemm = SimpleNamespace(
            get_block_m_for_mega_moe=lambda num_tokens, **kw: (
                16 if num_tokens <= 16 else 32
            )
        )
        launches = []

        def fake_launch(module_, buf_, y, *, broadcast_y=True):
            launches.append((y.shape[0], broadcast_y))

        with (
            patch.dict(sys.modules, {"deep_gemm": fake_deep_gemm}),
            patch.object(ergo_mega_moe, "_SMALL_M_FLAGS", 0),
            patch.object(ergo_mega_moe, "_launch", fake_launch),
            patch.object(
                ergo_seq_parallel, "seq_parallel_requested", lambda: seq_parallel
            ),
            patch.object(torch.cuda, "synchronize", lambda: None),
        ):
            ergo_mega_moe._warm_up_kernels(SimpleNamespace(), buf)
        self.assertTrue(torch.all(buf.topk_idx == -1))
        return launches

    def test_replicated_server_warms_broadcast_kernels_only(self):
        self.assertEqual(self._warm_up(False), [(4 * 1, True), (4 * 17, True)])

    def test_seq_parallel_server_also_warms_rank_local_kernels(self):
        self.assertEqual(
            self._warm_up(True),
            [(4 * 1, True), (1, False), (4 * 17, True), (17, False)],
        )


class TestErgoMegaMoeImpl(CustomTestCase):
    """SGLANG_ERGO_MEGAMOE_IMPL: only "deepgemm" (the default) is accepted."""

    def test_default_and_deepgemm(self):
        from sglang.srt.environ import envs

        self.assertEqual(envs.SGLANG_ERGO_MEGAMOE_IMPL.get(), "deepgemm")
        with envs.SGLANG_ERGO_MEGAMOE_IMPL.override("deepgemm"):
            ergo_mega_moe.check_ergo_megamoe_impl()

    def test_other_values_raise(self):
        from sglang.srt.environ import envs

        for value in ("jit", "", "DeepGEMM"):
            with envs.SGLANG_ERGO_MEGAMOE_IMPL.override(value):
                with self.assertRaises(ValueError):
                    ergo_mega_moe.check_ergo_megamoe_impl()


if __name__ == "__main__":
    unittest.main()
