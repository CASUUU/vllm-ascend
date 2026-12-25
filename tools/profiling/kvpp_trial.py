# SPDX-License-Identifier: Apache-2.0
"""Offline-only TP2 transport installed through the worker extension API."""

from dataclasses import asdict, dataclass
from time import perf_counter_ns
from typing import Any

import torch
import torch.distributed as dist

from vllm_ascend.core.kv_cache_placement import get_kvpp_allocation_plan
from vllm_ascend.distributed.parallel_state import get_kvpp_group
from vllm_ascend.worker.v2.kvpp_stats import BroadcastStats, history_block_ids


@dataclass
class TrialStats(BroadcastStats):
    decode: bool = False
    selected: bool = False
    refs: int = 0
    prepare_us: float = 0
    gather_us: float = 0
    scatter_us: float = 0
    verified: int = 0


def planes(raw, bundle, specs, context, capacity):
    """Split the allocator's layer span into [manager block, bytes] views without copies."""
    cursor = 0
    result = []
    for name in bundle:
        spec = specs[name]
        length = spec.page_size_bytes * capacity
        cache = context[name].kv_cache
        parts = (cache,) if isinstance(cache, torch.Tensor) else tuple(cache)
        if not parts or parts[0].data_ptr() != raw.data_ptr() + cursor:
            raise ValueError("Unexpected KVPP bundle offset")
        if getattr(spec, "contiguous_cache_components", False):
            end = cursor + length
            for part in parts:
                if not part.is_contiguous() or part.shape[0] % capacity or part.data_ptr() != raw.data_ptr() + cursor:
                    raise ValueError("Unsupported component strides")
                result.append(raw[cursor : cursor + part.nbytes].view(capacity, -1))
                cursor += part.nbytes
            if cursor != end:
                raise ValueError("Padded component planes are unsupported")
        else:
            for part in parts:
                slots, rem = divmod(part.shape[0], capacity)
                if rem or slots * part.stride(0) * part.element_size() != spec.page_size_bytes:
                    raise ValueError("Unsupported manager page stride")
            result.append(raw[cursor : cursor + length].view(capacity, -1))
            cursor += length
    if cursor != raw.numel():
        raise ValueError("Incomplete layer span")
    return result


def copy_blocks(views, ids, packed, *, gather):
    """Concatenate the selected rows of each plane or restore them at the same physical IDs."""
    offset = 0
    for view in views:
        size = ids.numel() * view.shape[1]
        rows = packed[offset : offset + size].view(ids.numel(), view.shape[1])
        if gather:
            torch.index_select(view, 0, ids, out=rows)
        else:
            view.index_copy_(0, ids, rows)
        offset += size
    if offset != packed.numel():
        raise ValueError("Packed payload length mismatch")


def validation_target(views, receiver):
    """Keep sentinel bytes out of live scratch, including the null and padding rows."""
    return [view.bitwise_not() if receiver else view.clone() for view in views]


class TrialTransport:
    """One reusable payload buffer, serialized by the existing single prefetch thread."""

    def __init__(self, runner):
        self.original = runner.kvpp.scheduler.transport
        self.group = get_kvpp_group()
        self.rank = dist.get_rank()
        config = runner.kv_cache_config
        if len(config.kv_cache_groups) != 1 or len(self.group.ranks) != 2 or dist.get_world_size() != 2:
            raise ValueError("Expected TP2 and one cache group")
        self.capacity = config.num_blocks
        self.block_size = config.kv_cache_groups[0].block_size
        plan = get_kvpp_allocation_plan(config)
        context = runner.compilation_config.static_forward_context
        self.views = {
            name: planes(raw, plan.layer_bundles[name], plan.logical_cache_spec, context, self.capacity)
            for name, raw in self.original._layer_buffers.items()
        }
        self.widths = {name: sum(view.shape[1] for view in views) for name, views in self.views.items()}
        self.agree(
            (
                self.capacity,
                self.block_size,
                [
                    (name, self.original._owner_global_ranks[name], [v.shape[1] for v in views])
                    for name, views in self.views.items()
                ],
            )
        )
        # At most four history pages per request for the 512-token trial.
        if self.block_size != 128 or runner.vllm_config.model_config.max_model_len != 512:
            raise ValueError("Trial requires 128-token blocks and max_model_len=512")
        max_rows = min(self.capacity, runner.vllm_config.scheduler_config.max_num_seqs * 4)
        self.buffer = next(iter(self.views.values()))[0].new_empty(max_rows * max(self.widths.values()))
        self.samples: list[TrialStats] = []
        self.trace: list[tuple] | None = None

    def agree(self, value):
        peers: list[Any] = [None, None]
        dist.all_gather_object(peers, value, group=self.group.cpu_group)
        if peers[0] != peers[1]:
            raise RuntimeError("KVPP rank disagreement before broadcast")

    def prepare(self, batch, tables):
        start = perf_counter_ns()
        n = batch.num_reqs
        result = history_block_ids(
            batch.num_computed_tokens_np[:n],
            self.block_size,
            self.capacity,
            lambda width: tables[0][:n, :width].cpu().numpy(),
        )
        ids = None if result is None else result[0].tolist()
        # Check exact ordered IDs even for empty history before submitting any HCCL work.
        self.agree((self.mode, ids))
        if result is None or ids is None:
            raise ValueError("Invalid history table")
        if self.trace is not None:
            history = batch.num_computed_tokens_np[:n]
            offsets = batch.query_start_loc_np[: n + 1]
            # Include pending writes, preserving row order and logical block positions.
            lengths = history + offsets[1:] - offsets[:-1]
            counts = (lengths + self.block_size - 1) // self.block_size
            rows = tables[0][:n, : int(counts.max(initial=0))].cpu().numpy()
            self.trace.append(
                (
                    history.tolist(),
                    offsets.tolist(),
                    ids,
                    [row[: int(count)].tolist() for row, count in zip(rows, counts, strict=True)],
                )
            )
        selected = bool(ids) and self.mode != "full" and (self.mode != "auto" or len(ids) / self.capacity < 0.30)
        self.ids = None
        if selected:
            if len(ids) * max(self.widths.values()) > self.buffer.numel():
                raise ValueError("Exceeded trial scratch capacity")
            self.ids = torch.tensor(ids, dtype=torch.long, device=self.buffer.device)
        self.sample = TrialStats(
            len(ids),
            self.capacity,
            refs=result[1],
            selected=selected,
            decode=not bool(batch.is_prefilling_np[:n].any()),
            prepare_us=(perf_counter_ns() - start) / 1000,
        )
        self.samples.append(self.sample)
        return self.sample if self.profile else None

    def prefetch(self, layer_name, cache_ready, transfer_stream, *, measure=False):
        if self.ids is None:
            return self.original.prefetch(layer_name, cache_ready, transfer_stream, measure=measure)
        ids = self.ids
        owner = self.original._owner_global_ranks[layer_name]
        views = self.views[layer_name]
        packed = self.buffer[: ids.numel() * self.widths[layer_name]]
        validate = self.mode == "validate"
        if validate:
            self.original.prefetch(layer_name, cache_ready, transfer_stream)
        with torch.npu.stream(transfer_stream):
            transfer_stream.wait_event(cache_ready)
            # Attention consumes the full reference in validate. Only active/auto
            # scatter into live scratch and exercise selective inference.
            target = validation_target(views, self.rank != owner) if validate else views
            marks = [torch.npu.Event(enable_timing=True) for _ in range(4)] if measure else []
            if measure:
                marks[0].record(transfer_stream)
            if self.rank == owner:
                copy_blocks(views, ids, packed, gather=True)
            if measure:
                marks[1].record(transfer_stream)
            work = dist.broadcast(packed, src=owner, group=self.group.device_group, async_op=True)
            work.wait()
            if measure:
                marks[2].record(transfer_stream)
            if self.rank != owner:
                copy_blocks(target, ids, packed, gather=False)
            done = marks[3] if measure else torch.npu.Event()
            done.record(transfer_stream)
        done.synchronize()
        if validate:
            # Independent CPU indexing also catches a consistent permutation on both devices.
            rows = ids.cpu().numpy()
            valid = True
            for actual, expected in zip(target, views, strict=True):
                baseline = expected.cpu().numpy()
                if self.rank != owner:
                    untouched = ~baseline
                    untouched[rows] = baseline[rows]
                    baseline = untouched
                valid &= bool((actual.cpu().numpy() == baseline).all())
            self.agree(valid)
            if not valid:
                raise RuntimeError("Active rows or untouched bytes differ from reference")
            self.sample.verified += 1
        if measure:
            if self.rank == owner:
                self.sample.gather_us += marks[0].elapsed_time(marks[1]) * 1000
            else:
                self.sample.scatter_us += marks[2].elapsed_time(marks[3]) * 1000
            return packed.numel(), marks[1].elapsed_time(marks[2]) * 1000
        return None


class TrialWorker:
    """Install only in the isolated LLM process created by the experiment driver."""

    def kvpp_trial_mode(self, mode: str, profile: bool):
        runner = self.model_runner
        runtime = runner.kvpp
        if not hasattr(self, "_kvpp_trial"):
            self._kvpp_trial = TrialTransport(runner)
        trial = self._kvpp_trial
        trial.agree((mode, profile))
        trial.mode = mode
        trial.profile = profile
        trial.samples.clear()
        trial.trace = None
        runtime.scheduler.transport = trial.original if mode == "full" else trial
        runtime.batch_probe = None if mode == "full" and not profile else trial.prepare
        return trial.capacity, len(trial.views), sum(trial.widths.values())

    def kvpp_trial_report(self):
        return [asdict(sample) for sample in self._kvpp_trial.samples]

    def kvpp_trial_diagnose(self, case: str):
        """Only called between completed generate calls in the disposable APC-off engine."""
        trial = self._kvpp_trial
        if trial.mode != "full" or self.model_runner.vllm_config.cache_config.enable_prefix_caching:
            raise RuntimeError("Diagnostic requires full mode without prefix caching")
        trial.trace = []
        if case in ("sync", "zero"):
            torch.npu.synchronize()
        if case == "zero":
            for raw in trial.original._layer_buffers.values():
                raw.zero_()
            torch.npu.synchronize()

    def kvpp_trial_trace(self):
        return self._kvpp_trial.trace

    def kvpp_trial_start_trace(self):
        self._kvpp_trial.trace = []
