# SPDX-License-Identifier: Apache-2.0
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from tests.ut.kvpp_utils import ManualExecutor
from vllm_ascend.distributed import kvpp


class TestBroadcastKVPPTransport(TestCase):
    def test_measurement_reads_elapsed_time_after_completion(self):
        group = SimpleNamespace(ranks=[4, 9], device_group=object())
        transport = kvpp.BroadcastKVPPTransport(group, {"layer": 0}, {"layer": torch.zeros(12, dtype=torch.int8)})
        start, done = Mock(), Mock()

        def elapsed(end):
            self.assertIs(end, done)
            done.synchronize.assert_called_once_with()
            return 0.125

        start.elapsed_time.side_effect = elapsed
        with (
            patch.object(torch.npu, "stream", return_value=nullcontext()),
            patch.object(torch.npu, "Event", side_effect=[start, done]),
            patch.object(kvpp.dist, "broadcast"),
        ):
            self.assertEqual(transport.prefetch("layer", object(), Mock(), measure=True), (12, 125.0))

    def test_full_layer_broadcast_completes_before_future(self):
        for owner, source in ((0, 4), (1, 9)):
            with self.subTest(owner=owner, source=source):
                self.check_broadcast(owner, source)

    def check_broadcast(self, owner, source):
        events: list[object] = []
        group = SimpleNamespace(ranks=[4, 9], rank_in_group=1, device_group=object())
        backing = torch.zeros(40, dtype=torch.int8)
        payload = backing[2:38]
        ready = object()
        transfer = Mock()
        transfer.wait_event.side_effect = lambda event: events.append(("wait_ready", event))
        work = Mock()
        work.wait.side_effect = lambda: events.append("work_wait")
        done = Mock()
        done.record.side_effect = lambda stream: events.append(("record_done", stream))
        executor = ManualExecutor()

        def broadcast(tensor, *, src, group, async_op):
            assert tensor is payload
            assert tensor.numel() == 36
            assert src == source
            assert group is device_group
            assert async_op is True
            events.append("broadcast")
            return work

        def synchronize():
            assert not future.done()
            events.append("synchronize")
            payload.fill_(17)

        device_group = group.device_group
        done.synchronize.side_effect = synchronize

        def use_stream(stream):
            assert stream is transfer
            return nullcontext(stream)

        transport = kvpp.BroadcastKVPPTransport(group, {"layer": owner}, {"layer": payload})
        with (
            patch.object(torch.npu, "stream", use_stream),
            patch.object(torch.npu, "Event", return_value=done),
            patch.object(kvpp.dist, "broadcast", broadcast),
        ):
            future = executor.submit(transport.prefetch, "layer", ready, transfer)
            executor.run_next()
        assert future.done()
        assert future.result() is None
        assert events == [("wait_ready", ready), "broadcast", "work_wait", ("record_done", transfer), "synchronize"]
        assert torch.all(payload == 17)
        assert torch.count_nonzero(backing[:2]) == 0
        assert torch.count_nonzero(backing[38:]) == 0
