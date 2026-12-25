# SPDX-License-Identifier: Apache-2.0
from unittest import TestCase

import numpy as np

from vllm_ascend.worker.v2.kvpp_stats import count_history_blocks


class TestKVPPStats(TestCase):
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
