# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import torch

from tools.profiling.kvpp_trial import copy_blocks, planes, validation_target
from tools.profiling.run_kvpp_trial import check_pair, check_tokens, compare_runs, report
from vllm_ascend.worker.v2.kvpp_stats import count_history_blocks, history_block_ids


class TestKVPPStats(TestCase):
    def test_paired_runs_match_by_ordinal_and_physical_row_order(self):
        reference = [dict(blocks=64, concurrency=1, stats={"trace": [[[3, 1]]]}, outputs=[[[2]], [[4]]])]
        check_pair(reference, reference, "repeat")
        with self.assertRaisesRegex(RuntimeError, "physical table mismatch"):
            check_pair(reference, [dict(reference[0], stats={"trace": [[[1, 3]]]})], "active")
        with self.assertRaisesRegex(RuntimeError, "Token mismatch.*run=1"):
            check_pair(reference, [dict(reference[0], outputs=[[[2]], [[2]]])], "active")

    def test_replay_counts_changed_requests_without_counting_cascades(self):
        first = ([[1, 2], [3, 4]], [([128], [0, 1], [5])], [[0.4, 0.5], [0.01, 0.3]])
        other = ([[1, 2], [6, 7]], [([128], [0, 1], [6])], [[0.4, 0.5], [0.02, 0.3]])
        self.assertEqual(
            compare_runs(first, other),
            dict(requests=1, request=1, step=0, schedule_shape_same=True, block_sets_same=False, gaps=[0.01, 0.02]),
        )
        self.assertEqual(compare_runs(([[1]], [], []), ([[1]], [], [])), {"requests": 0})

    def test_validation_keeps_live_null_and_inactive_rows_intact(self):
        live = torch.arange(24, dtype=torch.int8).view(6, 4)
        live[0].zero_()
        original = live.clone()
        target = validation_target([live], receiver=True)
        ids = torch.tensor([1, 4])
        copy_blocks(target, ids, live[ids].flatten(), gather=False)
        expected = ~original
        expected[ids] = original[ids]
        self.assertTrue(torch.equal(target[0], expected))
        self.assertTrue(torch.equal(live, original))

    def test_first_difference_across_requests(self):
        with self.assertRaisesRegex(RuntimeError, "request_0based=1 output_step_0based=0 differing_positions=2"):
            check_tokens([[1, 2], [3, 4]], [[1, 5], [6, 4]], mode="validate", blocks=64, profile=True)

    def test_noncontiguous_ids_and_component_round_trip(self):
        table = np.array([[3, 1, 2], [3, 2, 0]])
        ids, refs = history_block_ids(np.array([129, 128]), 128, 4, lambda w: table[:, :w])
        self.assertEqual((ids.tolist(), refs), ([1, 3], 3))
        raw = torch.arange(48, dtype=torch.int8)
        ctx = {
            "main": SimpleNamespace(kv_cache=(raw[:16].view(4, 4), raw[16:24].view(4, 2))),
            "index": SimpleNamespace(kv_cache=(raw[24:].view(4, 6)[:, :4], raw[24:].view(4, 6)[:, 4:])),
        }
        specs = {
            "main": SimpleNamespace(page_size_bytes=6, contiguous_cache_components=True),
            "index": SimpleNamespace(page_size_bytes=6, contiguous_cache_components=False),
        }
        views = planes(raw, tuple(ctx), specs, ctx, 4)
        packed = torch.empty(24, dtype=torch.int8)
        copy_blocks(views, torch.from_numpy(ids), packed, gather=True)
        expected = torch.cat([raw[4:8], raw[12:16], raw[18:20], raw[22:24], raw[30:36], raw[42:48]])
        self.assertTrue(torch.equal(packed, expected))
        destination = [torch.full_like(v, -1) for v in views]
        copy_blocks(destination, torch.from_numpy(ids), packed, gather=False)
        for source, restored in zip(views, destination, strict=True):
            self.assertTrue(torch.equal(source[1::2], restored[1::2]))
            self.assertTrue((restored[::2] == -1).all())

    def test_mismatched_rank_payload_stops_trial(self):
        sample = dict(active=1, calls=3, payload=64, selected=True, decode=True, refs=1)
        with self.assertRaisesRegex(RuntimeError, "Ranks disagree on payload"):
            report([[sample], [dict(sample, payload=32)]], "active", (64, 3, 64))

    def test_history_prefixes(self):
        table = np.array([[7, 2, 9, 8], [7, 2, 5, 6], [3, 4, 0, 0]])
        for history, expected in [
            ([350, 257, 0], (4, 6)),
            ([256, 128, 0], (2, 3)),
            ([1, 0, 129], (3, 3)),
        ]:
            with self.subTest(history=history):
                self.assertEqual(count_history_blocks(np.array(history), 128, 10, lambda w: table[:, :w]), expected)

    def test_no_read_without_history(self):
        for history in [[], [0, 0]]:
            self.assertEqual(count_history_blocks(np.array(history), 128, 10, self.fail), (0, 0))

    def test_reject_invalid_samples(self):
        for tokens, capacity, block in [(1, 0, 1), (129, 10, 1), (1, 10, 0), (1, 10, -1), (1, 10, 10)]:
            with self.subTest(tokens=tokens, capacity=capacity, block=block):
                self.assertIsNone(
                    count_history_blocks(np.array([tokens]), 128, capacity, lambda _, b=block: np.array([[b]]))
                )
