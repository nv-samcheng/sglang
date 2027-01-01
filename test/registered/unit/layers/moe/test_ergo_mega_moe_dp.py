# SPDX-License-Identifier: Apache-2.0
"""Unit test: Ergo MegaMoE under attention DP (SGLANG_OPT_ERGO_MEGA_MOE_DP).

Every EP rank is replayed in turn on CPU. A first pass records what each rank
routes; a second pass serves the cross-rank results from that record.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.moe import ergo_mega_moe as mm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

HIDDEN = 4


def _rows(group, n):
    base = torch.arange(n * HIDDEN, dtype=torch.float32).view(n, HIDDEN)
    return base + 1000.0 * (group + 1)


class TestErgoMegaMoeDp(CustomTestCase):
    def _simulate(self, sizes, attn_tp, capacity, gather, live=None, device=False):
        num_ranks = len(sizes) * attn_tp
        live = list(sizes) if live is None else live
        module = SimpleNamespace(experts=SimpleNamespace(_mega_moe_weights_built=True))
        bounds = torch.arange(capacity + 1, dtype=torch.int32)
        record = {r: [] for r in range(num_ranks)}
        launches = {r: [] for r in range(num_ranks)}
        outputs = {}

        for replay in (False, True):
            for rank in range(num_ranks):
                g, a = divmod(rank, attn_tp)
                state = {"i": 0}
                buf = SimpleNamespace(
                    num_max_tokens_per_rank=capacity,
                    gathered_y=torch.full((num_ranks * capacity, HIDDEN), -7.0),
                )

                def fake_route(
                    m, b, rows, *, launch_rows=None, num_token_non_padded=None
                ):
                    self.assertLessEqual(rows.shape[0], launch_rows)
                    n = min(rows.shape[0], int(num_token_non_padded.item()))
                    part = torch.zeros(launch_rows, HIDDEN)
                    part[:n] = rows[:n] * 2
                    if not replay:
                        record[rank].append(part)

                def fake_launch(m, b, y, *, broadcast_y=True):
                    i = state["i"]
                    state["i"] += 1
                    mine = record[rank][i]
                    if replay:
                        launches[rank].append((mine.shape[0], broadcast_y))
                    if broadcast_y:
                        self.assertEqual(y.shape[0], num_ranks * mine.shape[0])
                        if replay:
                            y.copy_(torch.cat([record[r][i] for r in range(num_ranks)]))
                    else:
                        y.copy_(mine)

                def all_gather(x, dim=0):
                    self.assertEqual(dim, 0)
                    i = state["i"] - 1
                    peers = range(g * attn_tp, (g + 1) * attn_tp)
                    if not replay:
                        return torch.cat([x] * attn_tp)
                    return torch.cat([record[r][i][: x.shape[0]] for r in peers])

                topo = mm._DpTopology(
                    num_ranks,
                    attn_tp,
                    a,
                    g * attn_tp,
                    gather,
                    SimpleNamespace(all_gather=all_gather),
                )
                fb = SimpleNamespace(global_num_tokens_cpu=list(sizes))
                if device:
                    chunk = sizes[g] // attn_tp
                    local = min(max(live[g] - chunk * a, 0), chunk)
                    fb.num_token_non_padded = torch.tensor([local], dtype=torch.int32)
                    fb.attn_tp_sequence_sharded = True
                else:
                    fb.global_num_token_non_padded_cpu = live[g]
                with (
                    patch.object(mm, "_DP", topo),
                    patch.object(mm, "_ROW_BOUNDS", bounds),
                    patch.object(mm, "_capturing", lambda: device),
                    patch.object(mm, "get_ergo_mega_moe_buffer", lambda m: buf),
                    patch.object(mm, "_route_into_buffer", fake_route),
                    patch.object(mm, "_launch", fake_launch),
                ):
                    out = mm.forward_ergo_mega_moe(module, _rows(g, sizes[g]), fb)
                outputs[rank] = out.clone()

        for rank in range(num_ranks):
            self.assertEqual(launches[rank], launches[0])
            g = rank // attn_tp
            expected = _rows(g, sizes[g]) * 2
            expected[live[g] :] = 0
            torch.testing.assert_close(outputs[rank], expected)
        # Each live row is routed exactly once.
        routed = sum(int((p[:, 0] != 0).sum()) for r in record.values() for p in r)
        self.assertEqual(routed, sum(live))
        return launches[0]

    def test_layouts(self):
        cases = [
            ([16, 16], 4, 64),
            ([16, 0], 4, 64),
            ([0, 13, 5], 4, 64),
            ([3, 1], 8, 64),
            ([40, 17], 4, 4),  # several chunks
            ([9, 0, 30], 2, 4),
            ([7, 0, 3], 1, 64),
            ([11, 2], 1, 4),
        ]
        for sizes, attn_tp, capacity in cases:
            for gather in (False, True):
                with self.subTest(sizes=sizes, attn_tp=attn_tp, gather=gather):
                    self._simulate(sizes, attn_tp, capacity, gather)

    def test_padding_is_masked(self):
        for gather in (False, True):
            for capacity in (64, 3):
                self._simulate([32, 32], 4, capacity, gather, live=[13, 0], device=True)
                self._simulate([32, 20], 4, capacity, gather, live=[13, 7])

    def test_all_idle(self):
        self.assertEqual(self._simulate([0, 0], 4, 64, False), [])

    def test_output_mode(self):
        self.assertEqual(self._simulate([8, 4], 4, 64, False), [(2, True)])
        self.assertEqual(self._simulate([8, 4], 4, 64, True), [(2, False)])
        self.assertEqual(self._simulate([8, 4], 1, 64, False), [(8, False)])

    def test_unannounced_rows_raise(self):
        topo = mm._DpTopology(8, 4, 0, 0, False, None)
        fb = SimpleNamespace(global_num_tokens_cpu=[4, 8])
        with patch.object(mm, "_DP", topo):
            with self.assertRaises(RuntimeError):
                mm._dp_plan(9, fb)


if __name__ == "__main__":
    unittest.main()
