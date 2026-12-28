# SPDX-License-Identifier: Apache-2.0
"""Experimental TP2 transport installed through the worker extension API."""

from contextlib import nullcontext
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from vllm_ascend.core.kv_cache_placement import get_kvpp_allocation_plan
from vllm_ascend.distributed.parallel_state import get_kvpp_group
from vllm_ascend.worker.v2.kvpp_stats import BroadcastStats, history_block_ids

LOCAL_IDS = ("local", "mirror", "fast")
ACTIVE_TRIALS = ("active", "cold", *LOCAL_IDS)


class TrialBlockMirror:
    """Intercept writes only on this offline engine's one TP-only BlockTables instance."""

    def __init__(self, tables, row_width):
        if len(tables.block_sizes) != 1 or getattr(tables, "blocks_per_kv_block", [1])[0] != 1:
            raise ValueError("4D requires one manager block per kernel block")
        self.tables = tables
        self.write = tables.append_block_ids
        self.revision = 0
        self.writes = None
        self.rows = np.zeros((tables.num_blocks.np.shape[1], row_width), dtype=np.int64)
        tables.append_block_ids = self.append

    def append(self, req_index, new_block_ids, overwrite):
        start = 0 if overwrite else int(self.tables.num_blocks.np[0, req_index])
        blocks = new_block_ids[0]
        end = start + len(blocks)
        if not 0 <= start <= end <= self.rows.shape[1]:
            raise ValueError("4D mirror write outside request capacity")
        self.write(req_index, new_block_ids, overwrite)
        row = self.rows[req_index]
        if overwrite:
            row.fill(0)
        row[start:end] = 0 if getattr(self.tables, "redirect_writes_to_null_block", False) else blocks
        if overwrite or len(blocks):
            self.revision += 1
            if self.writes is not None:
                self.writes.append((int(req_index), start, bool(overwrite), row[start:end].tobytes()))

    def read(self, batch, width):
        indices = batch.idx_mapping_np[: batch.num_reqs]
        return self.rows[indices, :width]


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


def copy_blocks(views, ids, packed, *, gather, scatter=None):
    """Concatenate the selected rows of each plane or restore them at the same physical IDs."""
    offset = 0
    for view in views:
        size = ids.numel() * view.shape[1]
        rows = packed[offset : offset + size].view(ids.numel(), view.shape[1])
        if gather:
            torch.index_select(view, 0, ids, out=rows)
        elif scatter is not None:
            scatter(view, ids.view(-1, 1), rows)
        else:
            view.index_copy_(0, ids, rows)
        offset += size
    if offset != packed.numel():
        raise ValueError("Packed payload length mismatch")


def validation_target(views, receiver):
    """Keep sentinel bytes out of live scratch, including the null and padding rows."""
    return [view.bitwise_not() if receiver else view.clone() for view in views]


def verify_planes(actual, reference, active):
    """Compare every byte on device with bounded temporaries, including inactive sentinel rows."""
    checks = []
    for dst, src in zip(actual, reference, strict=True):
        rows = max(1, (64 << 20) // src.shape[1])
        for offset in range(0, len(src), rows):
            region = slice(offset, offset + rows)
            block = src[region]
            expected = torch.where(active[region, None], block, block.bitwise_not())
            checks.append((dst[region] == expected).all())
    return bool(torch.stack(checks).all().item())


def reference_ids(history, block_size, capacity, device_rows, mirror_rows):
    """Walk the device table one request at a time, independently of the selector and its reuse key."""
    chunks = []
    for i, length in enumerate(history):
        count = (int(length) + block_size - 1) // block_size
        row = device_rows[i, :count]
        if len(row) != count or not np.array_equal(row, mirror_rows[i, :count]):
            raise RuntimeError("Device and mirror history differ")
        chunks.append(row)
    ids = np.sort(np.concatenate(chunks).astype(np.int64))
    if len(ids) and (ids[0] <= 0 or ids[-1] >= capacity or np.any(ids[1:] == ids[:-1])):
        raise RuntimeError("Invalid or shared history with prefix caching disabled")
    return ids


def scatter_ops():
    # Load Ascend dispatchers only inside initialized NPU trial workers.
    import torch_npu

    from vllm_ascend.device.device_op import DeviceOperator

    return {"native": torch_npu.npu_scatter_nd_update_, "adapter": DeviceOperator.scatter_cache}


def scatter_probe(views, operations):
    """Verify real component sizes on independent guarded buffers. Return a four-ID benchmark case."""
    widths = [view.shape[1] for view in views]
    device = views[0].device
    capacity = 64
    rng = torch.Generator().manual_seed(42)

    def random_bytes(size):
        return torch.randint(-128, 128, (size,), dtype=torch.int8, device="cpu", generator=rng)

    raw = random_bytes(capacity * sum(widths) + 512)
    dst = raw.to(device, copy=True)
    parts = dst[256:-256].split([capacity * w for w in widths])
    targets = [v.view(capacity, w) for w, v in zip(widths, parts, strict=True)]
    for indices in ([1], [capacity - 1, 2, 7], list(range(1, 33)), [1, 3, 6, capacity - 1]):
        host_ids = torch.tensor(indices, dtype=torch.long, device="cpu")
        host_src = random_bytes(len(indices) * sum(widths))
        ids, packed = host_ids.to(device), host_src.to(device)
        expected = raw.clone()
        offset = 256
        for w, rows in zip(widths, host_src.split([len(indices) * w for w in widths]), strict=True):
            expected[offset : offset + capacity * w].view(capacity, w)[host_ids] = rows.view(len(indices), w)
            offset += capacity * w
        for name, op in operations.items():
            dst.copy_(raw)
            copy_blocks(targets, ids, packed, gather=False, scatter=op)
            if not torch.equal(dst.cpu(), expected):
                raise RuntimeError(f"{name} scatter changed invalid bytes or missed active rows")
    return targets, ids, packed


def check_long_offsets(buffer, widths, scatter):
    """Probe the last row and 2/4 GiB boundaries using only the existing transfer scratch."""
    rows = buffer.numel() // sum(widths)
    targets = [
        part.view(rows, w)
        for part, w in zip(buffer[: rows * sum(widths)].split([rows * w for w in widths]), widths, strict=True)
    ]
    indices = {1, rows - 1}
    for width in widths:
        for boundary in (2**31, 2**32):
            row = (boundary + width - 1) // width
            if row < rows:
                indices.add(row)
    host_ids = sorted(indices)
    ids = torch.tensor(host_ids, dtype=torch.long, device=buffer.device)
    expected = torch.randint(
        -128,
        128,
        (len(host_ids) * sum(widths),),
        device="cpu",
        dtype=torch.int8,
        generator=torch.Generator().manual_seed(17),
    )
    packed = expected.to(buffer.device, copy=True)
    for target in targets:
        target[0].zero_()
    copy_blocks(targets, ids, packed, gather=False, scatter=scatter)
    for target, part in zip(targets, expected.split([len(host_ids) * w for w in widths]), strict=True):
        if target[0].cpu().any() or not torch.equal(
            torch.stack([target[i].cpu() for i in host_ids]), part.view(len(host_ids), -1)
        ):
            raise RuntimeError("Scatter failed large-offset check")
    packed.zero_()
    copy_blocks(targets, ids, packed, gather=True)
    if not torch.equal(packed.cpu(), expected):
        raise RuntimeError("Gather failed large-offset check")


class TrialTransport:
    """One reusable payload buffer, serialized by the existing single prefetch thread."""

    prepare_clock: list | None = None
    reuse = False
    scatter_op = None
    long_batch = False
    verify_long = False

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
        limit = runner.vllm_config.model_config.max_model_len
        if self.block_size != 128 or limit not in (512, 4224, 132096):
            raise ValueError("Unexpected trial context or block size")
        max_rows = min(self.capacity, runner.vllm_config.scheduler_config.max_num_seqs * (limit // self.block_size))
        self.buffer = next(iter(self.views.values()))[0].new_empty(max_rows * max(self.widths.values()))
        self.mirror = None
        self.host_ids = self.device_ids = None
        self.samples: list[TrialStats] = []
        self.trace: list[tuple] | None = None
        self.tracing = False
        self.shadow = None

    def agree(self, value, context="before broadcast"):
        peers: list[Any] = [None, None]
        dist.all_gather_object(peers, value, group=self.group.cpu_group)
        if peers[0] != peers[1]:
            raise RuntimeError(f"KVPP rank disagreement {context}")

    def prepare_d1(self, runner, mode):
        if mode in ("mirror", "fast") and self.mirror is None:
            width = runner.vllm_config.model_config.max_model_len // self.block_size
            self.mirror = TrialBlockMirror(runner.block_tables, width)
        if mode == "fast" and self.host_ids is None:
            size = self.buffer.numel() // max(self.widths.values())
            self.host_ids = torch.empty(size, dtype=torch.long, pin_memory=True)
            self.device_ids = torch.empty_like(self.host_ids, device=self.buffer.device)

    def upload(self, ids):
        # The last layer's prefetch completes (done.synchronize) before the
        # next forward can rewrite either buffer. Keep this contract in 4D-1.
        n = ids.size
        self.host_ids[:n].numpy()[:] = ids
        self.ids = self.device_ids[:n]
        self.ids.copy_(self.host_ids[:n], non_blocking=True)

    def record_batch(self, batch, tables):
        """Capture the same CPU scheduling metadata in both long-context runs."""
        self.timestamps.append(perf_counter_ns())
        n = batch.num_reqs
        self.schedule.append(
            (
                batch.num_computed_tokens_np[:n].tolist(),
                batch.idx_mapping_np[:n].tolist(),
                batch.query_start_loc_np[: n + 1].tolist(),
                len(self.mirror.writes),
                not bool(batch.is_prefilling_np[:n].any()),
            )
        )
        if self.mode == "mirror":
            self.prepare(batch, tables)
        if self.verify_long:
            self.verify_selection(batch, tables[0])

    def verify_selection(self, batch, table):
        history = batch.num_computed_tokens_np[: batch.num_reqs]
        if not history.any():
            if self.ids is not None:
                raise RuntimeError("Unexpected active IDs without history")
            return
        width = (int(history.max()) + self.block_size - 1) // self.block_size
        rows = table[: batch.num_reqs, :width].cpu().numpy()
        expected = reference_ids(history, self.block_size, self.capacity, rows, self.mirror.read(batch, width))
        valid = self.ids is not None and np.array_equal(self.ids.cpu().numpy(), expected)
        self.agree((valid, sha256(expected.tobytes()).hexdigest()))
        if not valid:
            raise RuntimeError(f"Incorrect uploaded or reused IDs at forward {len(self.schedule)}")
        mask = np.zeros(self.capacity, dtype=bool)
        mask[expected] = True
        self.byte_mask = torch.from_numpy(mask).to(device=self.buffer.device)
        if batch.is_prefilling_np[: batch.num_reqs].any():
            phase = "mixed" if not batch.is_prefilling_np[: batch.num_reqs].all() else "prefill"
        else:
            phase = "decode"
            if np.any(history % self.block_size == 0):
                self.coverage["boundary"] += 1
        self.coverage[phase] += 1

    def reuse_key(self, batch, history):
        """Require all scheduled rows to advance together with the same physical mapping."""
        n = len(history)
        if n == 1:
            if batch.is_prefilling_np[0] or history[0] <= 0:
                return None, None
            count = int(history[0])
            key = (
                batch.req_ids[0],
                int(batch.idx_mapping_np[0]),
                self.mirror.revision,
                (count + self.block_size - 1) // self.block_size,
            )
            return key, (count,)
        if batch.is_prefilling_np[:n].any() or history.min() <= 0:
            return None, None
        counts = (history + self.block_size - 1) // self.block_size
        key = (tuple(batch.req_ids[:n]), batch.idx_mapping_np[:n].tobytes(), self.mirror.revision, counts.tobytes())
        return key, tuple(history.tolist())

    def prepare(self, batch, tables):
        """Only the ID tensor may survive to the next decode step."""
        start = perf_counter_ns()
        n = batch.num_reqs
        history = batch.num_computed_tokens_np[:n]
        if self.mode in ("cold", *LOCAL_IDS):
            if n != 1 and not self.long_batch:
                raise ValueError("4D-1 is restricted to single-request TP2 replay")
            if not self.profile and (not history.any() if self.long_batch else history[0] == 0):
                self.ids = None
                self.previous = None
                if self.prepare_clock is not None:
                    elapsed = perf_counter_ns() - start
                    self.prepare_clock.append(("cold", elapsed, 0, 0, 0, elapsed))
                return None
        # M1 stops immediately after the same bounded read used by the index path.
        if self.mode == "read" and not self.profile:
            width = int((history.max(initial=0) + self.block_size - 1) // self.block_size)
            if width:
                tables[0][:n, :width].cpu().numpy()
            return None
        clock = self.prepare_clock
        key, count = self.reuse_key(batch, history) if self.reuse else (None, None)
        hit = False
        if key is not None:
            hit = self.previous is not None and self.previous[:2] == (key, tuple(c - 1 for c in count))
            self.decode_steps += 1
            self.hits += int(hit)
        if hit and not self.profile:
            # Reuse only indices. Every layer still gathers and transfers fresh KV bytes.
            result = self.previous[2]
        elif clock is not None:
            # Extra C1 mirror replay only. Include filtering and tolist in the
            # ID-building cost, excluding the separately timed table lookup.
            before_ids = perf_counter_ns()
            read_ns = 0

            def timed_read(width):
                nonlocal read_ns
                begin = perf_counter_ns()
                rows = self.mirror.read(batch, width)
                read_ns = perf_counter_ns() - begin
                return rows

            result = history_block_ids(history, self.block_size, self.capacity, timed_read)
        elif self.mode in ("mirror", "fast"):
            result = history_block_ids(history, self.block_size, self.capacity, lambda w: self.mirror.read(batch, w))
            if self.profile:
                counts = (history + self.block_size - 1) // self.block_size
                width = int(counts.max(initial=0))
                valid = np.arange(width) < counts[:, None]
                if width and not np.array_equal(
                    self.mirror.read(batch, width)[valid], tables[0][:n, :width].cpu().numpy()[valid]
                ):
                    raise RuntimeError("4D host mirror differs from gathered device history")
        elif self.tracing:
            width = int((history.max(initial=0) + self.block_size - 1) // self.block_size)
            with torch.profiler.record_function("KVPP::ReadBlockTable"):
                host = tables[0][:n, :width].cpu().numpy() if width else None
            with torch.profiler.record_function("KVPP::Unique"):
                result = history_block_ids(history, self.block_size, self.capacity, lambda _: host)
        else:
            result = history_block_ids(
                history, self.block_size, self.capacity, lambda width: tables[0][:n, :width].cpu().numpy()
            )
        local = self.mode in LOCAL_IDS and not self.profile
        ids = None if result is None else (result[0] if local and (hit or self.mode == "fast") else result[0].tolist())
        # M2 never changes the collective and intentionally omits the host check.
        if self.tracing and not local:
            with torch.profiler.record_function("KVPP::RankCheck"):
                self.agree((self.mode, ids))
        elif not local and (self.mode != "index" or self.profile):
            self.agree((self.mode, ids))
        if result is None or ids is None:
            raise ValueError("Invalid history table")
        if clock is not None and not hit:
            after_ids = perf_counter_ns()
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
        if local:
            # Compare exact ordered IDs across ranks outside the timed requests.
            self.audit.append((int(history[0]), result[0]))
        selected = len(ids) > 0 and (
            self.mode in (*ACTIVE_TRIALS, "validate") or (self.mode == "auto" and len(ids) / self.capacity < 0.30)
        )
        if hit:
            self.ids = self.previous[3]
            if self.profile and not np.array_equal(self.ids.cpu().numpy(), result[0]):
                raise RuntimeError("Reused IDs disagree with fresh history")
            if clock is not None:
                elapsed = perf_counter_ns() - start
                clock.append(("decode", elapsed, 0, 0, 0, elapsed))
        elif selected or (len(ids) and self.mode in ("upload", "copy")):
            if len(ids) * max(self.widths.values()) > self.buffer.numel():
                raise ValueError("Exceeded trial scratch capacity")
            if clock is not None:
                before_upload = perf_counter_ns()
            if self.mode == "fast":
                self.upload(result[0])
            elif self.tracing:
                with torch.profiler.record_function("KVPP::UploadIDs"):
                    self.ids = torch.tensor(ids, dtype=torch.long, device=self.buffer.device)
            else:
                self.ids = torch.tensor(ids, dtype=torch.long, device=self.buffer.device)
            if clock is not None:
                done = perf_counter_ns()
                phase = "prefill" if batch.is_prefilling_np[0] else "decode"
                clock.append(
                    (
                        phase,
                        before_ids - start,
                        read_ns,
                        after_ids - before_ids - read_ns,
                        done - before_upload,
                        done - start,
                    )
                )
        else:
            self.ids = None
        self.previous = (key, count, result, self.ids) if key is not None else None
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
        payload = self.original._layer_buffers[layer_name] if self.mode == "copy" else packed
        if validate or self.verify_long:
            self.original.prefetch(layer_name, cache_ready, transfer_stream)
        with torch.npu.stream(transfer_stream):
            transfer_stream.wait_event(cache_ready)
            # Attention consumes the full reference in validate. Only active/auto
            # scatter into live scratch and exercise selective inference.
            target = validation_target(views, self.rank != owner) if validate else views
            if self.verify_long and self.rank != owner:
                target = validation_target(views, True)
            if self.mode == "copy":
                # M5 broadcasts real full KV and scatters dummy bytes only to private storage.
                target = self.shadow[layer_name]
            marks = [torch.npu.Event(enable_timing=True) for _ in range(4)] if measure else []
            if measure:
                marks[0].record(transfer_stream)
            if self.rank == owner:
                if self.tracing:
                    with torch.profiler.record_function("KVPP::Gather"):
                        copy_blocks(views, ids, packed, gather=True)
                else:
                    copy_blocks(views, ids, packed, gather=True)
            if measure:
                marks[1].record(transfer_stream)
            with torch.profiler.record_function("KVPP::Broadcast") if self.tracing else nullcontext():
                work = dist.broadcast(payload, src=owner, group=self.group.device_group, async_op=True)
                work.wait()
            if measure:
                marks[2].record(transfer_stream)
            if self.rank != owner:
                if self.tracing:
                    with torch.profiler.record_function("KVPP::Scatter"):
                        copy_blocks(target, ids, packed, gather=False, scatter=self.scatter_op)
                else:
                    copy_blocks(target, ids, packed, gather=False, scatter=self.scatter_op)
            done = marks[3] if measure else torch.npu.Event()
            done.record(transfer_stream)
        done.synchronize()
        if self.verify_long:
            with torch.npu.stream(transfer_stream):
                valid = self.rank == owner or verify_planes(target, views, self.byte_mask)
            self.agree(valid, f"checking shadow bytes at forward {len(self.schedule)} layer {layer_name}")
            if not valid:
                raise RuntimeError(f"Shadow KV mismatch at forward {len(self.schedule)} layer {layer_name}")
            self.sample.verified += 1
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
            return payload.numel(), marks[1].elapsed_time(marks[2]) * 1000
        return None


class TrialWorker:
    """Install only in the isolated LLM process created by the experiment driver."""

    def kvpp_trial_mode(self, mode: str, profile: bool, long_batch: bool = False):
        if long_batch and mode not in ("full", "native", "native_reuse", "shadow"):
            raise ValueError("Unexpected long-context trial mode")
        runner = self.model_runner
        runtime = runner.kvpp
        if not hasattr(self, "_kvpp_trial"):
            self._kvpp_trial = TrialTransport(runner)
        trial = self._kvpp_trial
        trial.agree((mode, profile, long_batch))
        trial.verify_long = long_batch and mode == "shadow"
        if trial.verify_long:
            trial.coverage = dict(prefill=0, mixed=0, decode=0, boundary=0)
            mode = "native_reuse"
        trial.long_batch = long_batch
        trial.previous = None
        trial.hits = trial.decode_steps = 0
        trial.reuse = mode == "reuse" or mode.endswith("_reuse")
        backend = mode.removesuffix("_reuse")
        trial.scatter_op = scatter_ops()[backend] if backend in ("native", "adapter") else None
        if long_batch and profile and trial.scatter_op is not None:
            for widths in {tuple(v.shape[1] for v in views) for views in trial.views.values()}:
                check_long_offsets(trial.buffer, widths, trial.scatter_op)
        if trial.reuse or trial.scatter_op is not None:
            mode = "mirror"
        trial.mode = mode
        trial.profile = profile
        trial.audit = []
        if mode in LOCAL_IDS or long_batch:
            trial.prepare_d1(runner, "mirror" if long_batch else mode)
        trial.samples.clear()
        trial.trace = None
        if mode == "copy" and trial.shadow is None:
            scratch = trial.buffer.new_empty(trial.capacity * max(trial.widths.values()))
            trial.shadow = {}
            for name, views in trial.views.items():
                lengths = [v.numel() for v in views]
                parts = scratch[: sum(lengths)].split(lengths)
                trial.shadow[name] = [p.view_as(v) for p, v in zip(parts, views, strict=True)]
            trial.buffer.zero_()
        runtime.scheduler.transport = trial if mode in (*ACTIVE_TRIALS, "auto", "validate", "copy") else trial.original
        runtime.batch_probe = None if mode == "full" and not profile else trial.prepare
        if long_batch and not profile:
            trial.mirror.writes = []
            trial.schedule = []
            trial.timestamps = []
            trial.windows = {}
            runtime.batch_probe = trial.record_batch
        return trial.capacity, len(trial.views), sum(trial.widths.values())

    def kvpp_long_windows(self, directory):
        """Arm two bounded captures on the worker thread that runs each forward."""
        trial = self._kvpp_trial
        runtime = self.model_runner.kvpp
        window = None

        def probe(batch, tables):
            nonlocal window
            n = batch.num_reqs
            prefill = batch.is_prefilling_np[:n].any()
            if window and trial.windows[window] == 8:
                self.kvpp_trial_profiler(None)
                window = None
            if not window:
                if prefill and n >= 16 and "prefill" not in trial.windows:
                    window = "prefill"
                elif not prefill and n == 32 and "decode" not in trial.windows:
                    window = "decode"
                if window:
                    trial.windows[window] = 0
                    self.kvpp_trial_profiler(str(Path(directory) / window), offline=True, mark_probe=False)
            if window:
                if (window == "prefill" and not prefill) or (window == "decode" and (prefill or n != 32)):
                    raise RuntimeError("Incomplete KVPP trace window")
                trial.windows[window] += 1
            with torch.profiler.record_function("KVPP::PrepareActiveBlocks") if window else nullcontext():
                trial.record_batch(batch, tables)

        runtime.batch_probe = probe

    def kvpp_long_report(self):
        """Compact the timed traces on the worker, outside the timed interval."""
        trial = self._kvpp_trial
        if trial.tracing:
            self.kvpp_trial_profiler(None)
        schedule = sha256()
        for write in trial.mirror.writes:
            schedule.update(repr(write).encode())
        ids = sha256()
        decode, prefill, intervals = [], [], []
        audit = iter(trial.audit)
        for i, step in enumerate(trial.schedule):
            schedule.update(repr(step).encode())
            history, _, _, _, is_decode = step
            expected = sum((count + trial.block_size - 1) // trial.block_size for count in history)
            if not expected:
                continue
            if trial.mode == "mirror":
                # APC is off: every history reference must refer to a distinct non-null block.
                _, active = next(audit, (None, None))
                if active is None or len(active) != expected:
                    raise RuntimeError("Unexpected shared or missing history in long trial")
                ids.update(active.tobytes())
            if is_decode and len(history) == 32:
                decode.append(expected)
                # Use only intervals starting at an actual full-batch decode forward.
                if i + 1 < len(trial.timestamps):
                    intervals.append(trial.timestamps[i + 1] - trial.timestamps[i])
            elif not is_decode:
                prefill.append(expected)
        if next(audit, None) is not None:
            raise RuntimeError("Unexpected extra history sample")
        verification = None
        if trial.verify_long:
            layers = len(trial.views)
            if len(trial.samples) != sum(bool(any(step[0])) for step in trial.schedule) or any(
                sample.verified != layers for sample in trial.samples
            ):
                raise RuntimeError("Incomplete per-layer validation")
            verification = dict(**trial.coverage, verified=layers * len(trial.samples))
        return dict(
            verification=verification,
            schedule=schedule.hexdigest(),
            shape=sha256(repr([(x[0], x[2], x[4]) for x in trial.schedule]).encode()).hexdigest(),
            ids=ids.hexdigest(),
            active=decode,
            intervals_ns=intervals,
            windows=trial.windows,
            prefill=prefill,
            hits=trial.hits,
            steps=trial.decode_steps,
        )

    def kvpp_trial_audit(self):
        return [(history, ids.tolist()) for history, ids in self._kvpp_trial.audit]

    def kvpp_trial_hits(self):
        return self._kvpp_trial.hits, self._kvpp_trial.decode_steps

    def kvpp_scatter_probe(self):
        """Rank-local scratch checks and stream timings; no writes to model KV storage."""
        ops = {"mirror": None, **scatter_ops()}
        bundles = {}
        for views in self._kvpp_trial.views.values():
            bundles.setdefault(tuple(view.shape[1] for view in views), views)
        timings = {name: [] for name in ops}
        for views in bundles.values():
            targets, ids, packed = scatter_probe(views, ops)
            for name, op in ops.items():
                for i in range(10):
                    start, done = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
                    start.record(torch.npu.current_stream())
                    for _ in range(10):
                        copy_blocks(targets, ids, packed, gather=False, scatter=op)
                    done.record(torch.npu.current_stream())
                    done.synchronize()
                    if i:
                        timings[name].append(start.elapsed_time(done) * 1000 / 10)
        return {name: float(np.median(values)) for name, values in timings.items()}

    def kvpp_trial_prepare_clock(self, enabled):
        trial = self._kvpp_trial
        if trial.mode != "mirror" or trial.profile or trial.tracing:
            raise RuntimeError("Prepare clock requires an isolated unprofiled mirror replay")
        rows = trial.prepare_clock
        trial.prepare_clock = [] if enabled else None
        return rows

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

    def kvpp_trial_profiler(self, directory, offline=False, mark_probe=True):
        """Capture one isolated request on each worker, including the prefetch thread."""
        import torch_npu

        trial = self._kvpp_trial
        scheduler = self.model_runner.kvpp.scheduler
        torch.npu.synchronize()
        if directory is None:
            self._trial_profiler.stop()
            scheduler.wait_for_layer, trial.original.prefetch, self.model_runner.kvpp.batch_probe = self._trial_hooks
            trial.tracing = False
            return

        def marked(name, fn):
            def call(*args, **kwargs):
                with torch.profiler.record_function("KVPP::" + name):
                    return fn(*args, **kwargs)

            return call

        api = torch_npu.profiler
        if offline:
            destination = Path(directory) / f"rank{trial.rank}"
            destination.mkdir()
            directory = str(destination)
        self._trial_profiler = api.profile(
            activities=[api.ProfilerActivity.CPU, api.ProfilerActivity.NPU],
            on_trace_ready=api.tensorboard_trace_handler(
                directory, worker_name=f"rank{trial.rank}", analyse_flag=not offline
            ),
            experimental_config=api._ExperimentalConfig(profiler_level=api.ProfilerLevel.Level1),
        )
        probe = self.model_runner.kvpp.batch_probe
        self._trial_hooks = scheduler.wait_for_layer, trial.original.prefetch, probe
        scheduler.wait_for_layer = marked("WaitForLayer", scheduler.wait_for_layer)
        trial.original.prefetch = marked("FullPrefetch", trial.original.prefetch)
        if mark_probe and probe is not None:
            self.model_runner.kvpp.batch_probe = marked("PrepareActiveBlocks", probe)
        trial.tracing = True
        self._trial_profiler.start()
