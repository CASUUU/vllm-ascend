# SPDX-License-Identifier: Apache-2.0
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import torch

from tools.profiling.kvpp_abc import ABLATIONS, stream
from tools.profiling.kvpp_correctness import compare
from tools.profiling.kvpp_d1 import allowed_ids, idle_pairs, run_group, run_modes
from tools.profiling.kvpp_long import digest, worker_stats
from tools.profiling.kvpp_mirror import clock_summary, select_scatter
from tools.profiling.kvpp_service import observe, ordered_outputs, read_metrics
from tools.profiling.kvpp_trial import (
    TrialBlockMirror,
    TrialTransport,
    TrialWorker,
    check_long_offsets,
    copy_blocks,
    planes,
    reference_ids,
    scatter_probe,
    validation_target,
    verify_planes,
)
from tools.profiling.run_kvpp_trial import check_pair, check_tokens, compare_runs, report
from vllm_ascend.worker.v2.kvpp_stats import count_history_blocks, history_block_ids


class TestKVPPStats(TestCase):
    def test_shadow_reference_excludes_new_rows_and_rejects_a_stale_mirror(self):
        history = [128, 129, 0]
        rows = np.array([[5, 11], [3, 9], [1, 2]])
        mirror = rows.copy()
        mirror[0, 1] = 4
        self.assertEqual(reference_ids(history, 128, 12, rows, mirror).tolist(), [3, 5, 9])
        mirror[1, 1] = 4
        with self.assertRaisesRegex(RuntimeError, "mirror"):
            reference_ids(history, 128, 12, rows, mirror)

    def test_shadow_detects_wrong_active_and_inactive_bytes(self):
        active = torch.tensor([False, True, False, True])
        views = [torch.arange(4 * w, dtype=torch.int8).view(4, w) for w in (5, 7)]
        target = validation_target(views, True)
        for dst, src in zip(target, views, strict=True):
            dst[active] = src[active]
        self.assertTrue(verify_planes(target, views, active))
        for row in (0, 1, 2, 3):
            target[1][row, -1] ^= 1
            self.assertFalse(verify_planes(target, views, active))
            target[1][row, -1] ^= 1

    def test_drift_compares_first_token_and_exclusive_prefix_boundaries(self):
        baseline = dict(
            tokens=[[2] * 1024 for _ in range(32)],
            margins=[[0.25] * 1024] * 32,
            layout=[36864],
            schedule="a",
            shape="s",
            ids="i",
        )
        out = [row.copy() for row in baseline["tokens"]]
        out[0][16], out[1][0], out[1][1] = 3, 4, 4
        result = compare(baseline, dict(baseline, tokens=out, schedule="b"))
        self.assertEqual(result["prefix_matches"], [31, 31, 30, 30, 30])
        self.assertEqual([x["step"] for x in result["first"]], [0, 16])
        self.assertTrue(result["shape_same"])
        self.assertFalse(result["schedule_same"])

    def test_scatter_probe_checks_untouched_bytes_and_both_ranks(self):
        views = [torch.zeros((64, w), dtype=torch.int8) for w in (9, 17)]

        def update(view, ids, rows):
            view.index_copy_(0, ids[:, 0], rows)

        def corrupt(view, ids, rows):
            update(view, ids, rows)
            view[0].bitwise_not_()

        scatter_probe(views, {"mirror": None, "native": update})
        scratch = torch.empty(64 * 26, dtype=torch.int8)
        check_long_offsets(scratch, (9, 17), update)
        with self.assertRaisesRegex(RuntimeError, "large-offset"):
            check_long_offsets(scratch, (9, 17), corrupt)
        with self.assertRaisesRegex(RuntimeError, "invalid bytes"):
            scatter_probe(views, {"bad": corrupt})
        self.assertTrue(all(not view.any() for view in views))
        ranks = [dict(mirror=80, native=5, adapter=6), dict(mirror=81, native=10, adapter=6)]
        self.assertEqual(select_scatter(ranks)[0], "adapter")
        ranks[0]["native"] = float("nan")
        with self.assertRaisesRegex(RuntimeError, "Invalid scatter"):
            select_scatter(ranks)

    def test_decode_reuse_requires_contiguous_history_and_unchanged_slot(self):
        t = TrialTransport.__new__(TrialTransport)
        t.capacity, t.block_size, t.widths = 8, 128, {"layer": 2}
        t.buffer, t.samples, t.tracing, t.agree = torch.empty(8), [], False, Mock()
        t.views = {"layer": [t.buffer]}
        tables = SimpleNamespace(
            block_sizes=[128], num_blocks=SimpleNamespace(np=np.zeros((1, 2))), append_block_ids=Mock()
        )
        t.mirror = TrialBlockMirror(tables, 2)
        for slot in (0, 1):
            tables.append_block_ids(slot, ([5, 2],), True)
        runner = SimpleNamespace(kvpp=SimpleNamespace(scheduler=SimpleNamespace()))
        worker = SimpleNamespace(_kvpp_trial=t, model_runner=runner)
        with patch("tools.profiling.kvpp_trial.scatter_ops", return_value={"native": Mock()}):
            TrialWorker.kvpp_trial_mode(worker, "native_reuse", False)
        self.assertIsNotNone(t.scatter_op)
        TrialWorker.kvpp_trial_prepare_clock(worker, True)

        def step(n, req="a", slot=0, prefill=False):
            batch = SimpleNamespace(
                num_reqs=1,
                req_ids=[req],
                idx_mapping_np=np.array([slot]),
                num_computed_tokens_np=np.array([n]),
                is_prefilling_np=np.array([prefill]),
            )
            t.prepare(batch, (torch.tensor([[7, 2]]),))
            return t.ids

        first = step(127)
        with patch.object(t.mirror, "read", side_effect=AssertionError):
            self.assertIs(first, step(128))
        self.assertEqual(t.prepare_clock[-1][2:5], (0, 0, 0))
        self.assertEqual(step(129).tolist(), [2, 5])
        step(130, req="b")
        step(131, req="b", slot=1)
        tables.append_block_ids(1, ([7, 2],), True)
        self.assertEqual(step(132, req="b", slot=1).tolist(), [2, 7])
        step(134, req="b", slot=1)
        step(135, req="b", slot=1, prefill=True)
        step(136, req="b", slot=1)
        self.assertEqual(TrialWorker.kvpp_trial_hits(worker), (1, 8))
        self.assertIsNone(step(0, prefill=True))
        self.assertIsNone(t.previous)
        TrialWorker.kvpp_trial_prepare_clock(worker, False)
        TrialWorker.kvpp_trial_mode(worker, "reuse", True)
        self.assertIsNone(t.scatter_op)
        step(137, slot=1)[0] = 3
        with self.assertRaisesRegex(RuntimeError, "Reused IDs"):
            step(138, slot=1)

    def test_long_reuse_checks_all_rows_and_handles_mixed_prefill(self):
        t = TrialTransport.__new__(TrialTransport)
        t.mode, t.profile, t.tracing, t.trace = "mirror", False, False, None
        t.capacity, t.block_size, t.widths = 36864, 128, {"layer": 1}
        t.buffer, t.samples, t.audit = torch.empty(33024), [], []
        t.reuse, t.long_batch, t.previous = True, True, None
        t.hits = t.decode_steps = 0
        tables = SimpleNamespace(
            block_sizes=[128], num_blocks=SimpleNamespace(np=np.zeros((1, 32))), append_block_ids=Mock()
        )
        t.mirror = TrialBlockMirror(tables, 1032)
        t.mirror.writes, t.schedule, t.timestamps, t.windows = [], [], [], {}
        for i in range(32):
            start = i * 1032 + 1
            tables.append_block_ids(i, (list(range(start, start + 1032)),), True)
        history = np.full(32, 131073)
        batch = SimpleNamespace(
            num_reqs=32,
            req_ids=list(range(32)),
            idx_mapping_np=np.arange(32),
            num_computed_tokens_np=history,
            is_prefilling_np=np.zeros(32, dtype=bool),
            query_start_loc_np=np.arange(33),
        )
        history[0] = 0
        batch.is_prefilling_np[0] = True
        t.record_batch(batch, ())
        self.assertEqual(t.ids.numel(), 31 * 1025)
        batch.is_prefilling_np[0] = False
        history[0], history[-1] = 131073, 131199
        t.record_batch(batch, ())
        first = t.ids
        history += 1
        t.record_batch(batch, ())
        self.assertIs(t.ids, first)
        history += 1
        t.record_batch(batch, ())
        self.assertIsNot(t.ids, first)
        history += 1
        batch.idx_mapping_np[[1, 2]] = [2, 1]
        t.record_batch(batch, ())
        result = TrialWorker.kvpp_long_report(SimpleNamespace(_kvpp_trial=t))
        self.assertEqual(result["active"], [32800, 32800, 32801, 32801])
        self.assertEqual((result["hits"], result["steps"]), (1, 4))

    def test_long_service_stream_preserves_deltas(self):
        async def stream_events():
            for i in range(3):
                yield SimpleNamespace(
                    prompt_token_ids=[7, 2],
                    num_cached_tokens=0,
                    outputs=[SimpleNamespace(token_ids=[i])],
                    finished=i == 2,
                )

        replies = []

        async def consume():
            return [e.outputs[0].token_ids async for e in observe(stream_events, replies)()]

        self.assertEqual(asyncio.run(consume()), [[0], [1], [2]])
        self.assertEqual(replies, [([7, 2], [0, 1, 2], 0)])

    def test_long_service_matches_outputs_by_prompt_and_checks_lengths(self):
        with patch.multiple("tools.profiling.kvpp_service", CONCURRENCY=2, INPUT=2, OUTPUT=1):
            keys = [digest([1, 2]), digest([3, 4])]
            replies = [([3, 4], [5], 0), ([1, 2], [6], None)]
            self.assertEqual(ordered_outputs(keys, replies), [[6], [5]])
            with self.assertRaisesRegex(RuntimeError, "Duplicate"):
                ordered_outputs(keys, [replies[1]] * 2)
            with self.assertRaisesRegex(RuntimeError, "lengths"):
                ordered_outputs(keys, [replies[1], ([3], [5], 0)])

    def test_aisbench_totals_and_percentiles(self):
        summary = {
            "Success Requests": 32,
            "Failed Requests": 0,
            "Total Input Tokens": 4194304,
            "Total Generated Tokens": 32768,
            "Benchmark Duration": "400000 ms",
            "Output Token Throughput": "81.92 token/s",
        }
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            result = directory / "burst.json"
            result.write_text(json.dumps({key: {"total": val} for key, val in summary.items()}))
            (directory / "burst.csv").write_text(
                "Performance Parameters,Stage,Median,P95\nTTFT,total,500 ms,600 ms\n"
                "TPOT,total,12 ms,13 ms\nITL,total,13 ms,14 ms\n"
            )
            stats = read_metrics(directory)
            self.assertEqual((stats["qps"], stats["ttft_ms"], stats["itl_p95_ms"]), (0.08, [500, 600], 14))
            result.write_text(result.read_text().replace("4194304", "4194303"))
            with self.assertRaisesRegex(RuntimeError, "prompt length"):
                read_metrics(directory)

    def test_long_rank_audit_separates_clocks_from_schedules(self):
        peer = dict(schedule="a", active=[32768, 32800], prefill=[1024], hits=1, steps=2, windows={})

        def peers(**other):
            return [dict(peer, intervals_ns=[10000000]), {**peer, "intervals_ns": [11000000], **other}]

        result = worker_stats(peers(), 36864, True, False)
        self.assertEqual(result["c32_tps"], 3200)
        with self.assertRaisesRegex(RuntimeError, "Rank disagreement"):
            worker_stats(peers(schedule="b"), 36864, True, False)
        with self.assertRaisesRegex(RuntimeError, "Incomplete trace"):
            worker_stats(peers(), 36864, True, True)
        peer["active"] = []
        with self.assertRaisesRegex(RuntimeError, "No simultaneous decode"):
            worker_stats(peers(), 36864, True, False)

    def test_long_profiler_only_captures_two_windows(self):
        trial = SimpleNamespace(windows={}, record_batch=Mock())
        runtime = SimpleNamespace()
        worker = SimpleNamespace(
            _kvpp_trial=trial, model_runner=SimpleNamespace(kvpp=runtime), kvpp_trial_profiler=Mock()
        )
        TrialWorker.kvpp_long_windows(worker, "root")
        for n, prefill, steps in [(1, True, 3), (16, True, 11), (31, False, 4), (32, False, 12)]:
            batch = SimpleNamespace(num_reqs=n, is_prefilling_np=np.full(n, prefill))
            for _ in range(steps):
                runtime.batch_probe(batch, ())
        self.assertEqual(trial.record_batch.call_count, 30)
        self.assertEqual(trial.windows, {"prefill": 8, "decode": 8})
        self.assertEqual(
            [c.args[0] for c in worker.kvpp_trial_profiler.call_args_list],
            [str(Path("root/prefill")), None, str(Path("root/decode")), None],
        )

    def test_mirror_first_still_compares_tokens_against_full(self):
        rows = [dict(case=dict(trace=None, outputs=[[token]])) for token in (3, 8)]
        with (
            patch("tools.profiling.kvpp_d1.launch", side_effect=rows),
            self.assertRaisesRegex(RuntimeError, "Token mismatch: mode=mirror"),
        ):
            stop = Mock(wait=Mock(return_value=False), is_set=Mock(return_value=False))
            run_modes(None, "clock", 64, ("mirror", "full"), (0, 1), stop, lambda: [(0, 1)])

    def test_prepare_clock_measures_host_calls_without_device_table(self):
        t = TrialTransport.__new__(TrialTransport)
        t.mode, t.profile, t.tracing, t.trace = "mirror", False, False, None
        t.capacity, t.block_size, t.widths = 8, 128, {"layer": 2}
        t.buffer, t.samples, t.audit = torch.empty(8), [], []
        t.mirror = Mock()
        t.mirror.read.return_value = np.array([[4, 2]])
        worker = SimpleNamespace(_kvpp_trial=t)
        TrialWorker.kvpp_trial_prepare_clock(worker, True)
        for n, prefill in [(0, True), (129, True), (130, False)]:
            batch = SimpleNamespace(
                num_reqs=1, num_computed_tokens_np=np.array([n]), is_prefilling_np=np.array([prefill])
            )
            with patch("tools.profiling.kvpp_trial.perf_counter_ns", side_effect=range(0, 10000, 1000)):
                t.prepare(batch, ())
        rows = TrialWorker.kvpp_trial_prepare_clock(worker, False)
        self.assertEqual(t.ids.tolist(), [2, 4])
        self.assertIsNone(t.prepare_clock)
        clocks = clock_summary([rows])[0]
        self.assertEqual(clocks["cold"]["total"], 1)
        self.assertEqual(clocks["prefill"]["table"], 1)
        self.assertEqual(clocks["decode"], dict(history=1, table=1, build_ids=2, upload_call=1, total=6))

    def test_d1_mirror_follows_request_slots_and_overwrites(self):
        counts = np.zeros((1, 3), dtype=int)

        def write(index, groups, overwrite):
            counts[0, index] = (0 if overwrite else counts[0, index]) + len(groups[0])

        tables = SimpleNamespace(block_sizes=[128], num_blocks=SimpleNamespace(np=counts), append_block_ids=write)
        mirror = TrialBlockMirror(tables, 3)
        tables.append_block_ids(1, ([7, 2],), True)
        tables.append_block_ids(2, ([3],), True)
        tables.append_block_ids(1, ([5],), False)
        batch = SimpleNamespace(num_reqs=2, idx_mapping_np=np.array([2, 1, 0]))
        self.assertEqual(mirror.read(batch, 3).tolist(), [[3, 0, 0], [7, 2, 5]])
        tables.append_block_ids(1, ([6],), True)
        tables.redirect_writes_to_null_block = True
        tables.append_block_ids(2, ([4],), True)
        self.assertEqual(mirror.read(batch, 3).tolist(), [[0, 0, 0], [6, 0, 0]])

    def test_d1_fast_avoids_readback_and_checks_guarded_history(self):
        t = TrialTransport.__new__(TrialTransport)
        t.mode, t.profile, t.tracing, t.trace = "fast", False, False, None
        t.capacity, t.block_size, t.widths = 8, 128, {"layer": 2}
        t.buffer = torch.empty(8)
        t.host_ids, t.device_ids = torch.empty(4, dtype=torch.long), torch.empty(4, dtype=torch.long)
        t.audit, t.samples = [], []
        t.mirror, t.agree = Mock(), Mock()
        t.mirror.read.return_value = np.array([[5, 1]])
        batch = SimpleNamespace(num_reqs=1, num_computed_tokens_np=np.array([129]), is_prefilling_np=np.array([False]))
        t.prepare(batch, ())
        self.assertEqual(t.ids.tolist(), [1, 5])
        self.assertEqual(t.ids.data_ptr(), t.device_ids.data_ptr())
        self.assertEqual(TrialWorker.kvpp_trial_audit(SimpleNamespace(_kvpp_trial=t)), [(129, [1, 5])])
        batch.num_computed_tokens_np[0] = 0
        t.prepare(batch, ())
        self.assertIsNone(t.ids)
        t.agree.assert_not_called()
        batch.num_computed_tokens_np[0] = 129
        t.profile = True
        with self.assertRaisesRegex(RuntimeError, "mirror differs"):
            t.prepare(batch, (torch.tensor([[5, 3]]),))

    def test_d1_only_visible_idle_healthy_pairs(self):
        mapping = "NPU ID  Chip ID  Chip Logic ID  Chip Phy-ID  Chip Name\n7 0 14 14 Ascend910\n7 1 15 15 Ascend910"
        status = """| Chip Phy-ID | Bus-Id | AICore(%) Memory-Usage(MB) HBM-Usage(MB) |
| 7 Ascend910 | OK | 90 |
| 0 14 | 0000:91:00.0 | 0 0 / 0 3072 / 65536 |
| 7 Ascend910 | OK | 90 |
| 1 15 | 0000:92:00.0 | 0 0 / 0 3131 / 65536 |
| NPU Chip | Process id | Process name |
| No running processes found in NPU 7 |"""
        visible = allowed_ids(None, {})
        self.assertEqual(idle_pairs(mapping, status, visible), [(14, 15)])
        mask = allowed_ids("0,1,14,15", {"ASCEND_RT_VISIBLE_DEVICES": "0,1,14"})
        self.assertEqual(idle_pairs(mapping, status, mask), [])
        for old, new in [
            ("OK", "Alarm"),
            ("3131", "5027"),
            ("0 0 /", "8 0 /"),
            ("NPU 7 |", "NPU 7 |\n| 7 1 | 42 | job |"),
        ]:
            with self.subTest(new=new):
                self.assertEqual(idle_pairs(mapping, status.replace(old, new), visible), [])
        for data, info in [(mapping.replace("15 15", "15 11"), status), (mapping, status.split("Process id")[0])]:
            with self.assertRaises(RuntimeError):
                idle_pairs(data, info, visible)

    def test_d1_recheck_does_not_launch_after_pair_becomes_busy(self):
        with patch("tools.profiling.kvpp_d1.launch") as launch:
            result = run_group(None, ("A", 64), (0, 1), Mock(wait=Mock(return_value=False)), lambda: [(2, 3)])
        self.assertIsNone(result)
        launch.assert_not_called()

    def test_incremental_latency_excludes_prefill_from_intervals(self):
        engine = Mock()
        engine.has_unfinished_requests.side_effect = [True, True, True, False]

        def event(token, finished):
            return SimpleNamespace(request_id="q", finished=finished, outputs=[SimpleNamespace(token_ids=[token])])

        engine.step.side_effect = [[], [event(7, False)], [event(8, True)]]
        with patch("tools.profiling.kvpp_abc.perf_counter", side_effect=[0, 0.5, 1, 1.25, 1.5]):
            tokens, result = stream(engine, "q", {}, SimpleNamespace(max_tokens=2))
        self.assertEqual(tokens, [7, 8])
        self.assertEqual((result["ttft_ms"], result["tpot_ms"], result["e2e_ms"]), (1000, 250, 1500))
        self.assertEqual(result["itl_ms"], [250])
        engine.has_unfinished_requests.side_effect = [True]
        coalesced = event(7, True)
        coalesced.outputs[0].token_ids.append(8)
        engine.step.side_effect = [[coalesced]]
        with self.assertRaisesRegex(RuntimeError, "Coalesced"):
            stream(engine, "q", {}, SimpleNamespace(max_tokens=2))

    def test_ablation_steps_preserve_full_payload_until_active(self):
        t = TrialTransport.__new__(TrialTransport)
        t.capacity, t.block_size, t.tracing = 8, 128, False
        t.buffer = torch.empty(16, dtype=torch.int8)
        t.views = {"layer": [torch.arange(32, dtype=torch.int8).view(8, 4)]}
        t.widths = {"layer": 4}
        t.shadow = None
        t.samples = []
        t.original = object()
        t.agree = Mock()
        runner = SimpleNamespace(kvpp=SimpleNamespace(scheduler=SimpleNamespace()))
        worker = SimpleNamespace(model_runner=runner, _kvpp_trial=t)
        batch = SimpleNamespace(num_reqs=1, num_computed_tokens_np=np.array([129]), is_prefilling_np=np.array([False]))
        for i, mode in enumerate(ABLATIONS):
            with self.subTest(mode=mode):
                TrialWorker.kvpp_trial_mode(worker, mode, False)
                t.agree.reset_mock()
                t.ids = None
                if i == 0:
                    self.assertIsNone(runner.kvpp.batch_probe)
                    continue
                runner.kvpp.batch_probe(batch, (torch.tensor([[4, 1]]),))
                self.assertEqual(t.agree.call_count, int(i >= 3))
                self.assertEqual(t.ids.tolist() if t.ids is not None else [], [1, 4] if i >= 4 else [])
                self.assertIs(runner.kvpp.scheduler.transport, t if i >= 5 else t.original)
                self.assertEqual(bool(t.samples and t.samples[-1].selected), i == 6)
                if i == 5:
                    self.assertNotEqual(t.views["layer"][0].data_ptr(), t.shadow["layer"][0].data_ptr())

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
