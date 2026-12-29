# SPDX-License-Identifier: Apache-2.0
"""Experiment-only observer. Keep the stock lookup, address builder and Mooncake calls."""

import json
import os
import threading
import time
from functools import wraps
from pathlib import Path

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import (
    AscendStoreConnector as StockConnector,
)


def describe(worker, addresses, sizes):
    """Describe the first NHD slice and the total submitted bytes without reading device memory."""
    offset = (addresses[0] - worker.group_kv_caches_base_addr[0][0]) % worker.group_block_stride[0][0]
    head_bytes = worker.head_dim * worker.elem_size
    return dict(
        offset_bytes=int(offset),
        head_bytes=int(head_bytes),
        slice_bytes=int(sizes[0]),
        segments=len(sizes),
        total_bytes=int(sum(sizes)),
        uniform=all(size == sizes[0] for size in sizes),
    )


def observe(worker, op, emit):
    original = getattr(worker.m_store, op)

    @wraps(original)
    def measured(keys, *args, **kwargs):
        started = time.monotonic_ns()
        try:
            result = original(keys, *args, **kwargs)
        except Exception as exc:
            emit(op, started=started, keys=list(keys), exception=repr(exc))
            raise
        try:
            records = []
            for i, key in enumerate(keys):
                status = result if result is None or isinstance(result, bool) else result[i]
                record = dict(key=key, status=int(status) if status is not None else None)
                if op != "exists":
                    addrs = args[0] if args else kwargs["addrs"]
                    sizes = args[1] if len(args) > 1 else kwargs["sizes"]
                    record.update(describe(worker, addrs[i], sizes[i]))
                records.append(record)
            emit(op, started=started, items=records)
        except Exception as exc:
            emit("trace_error", method=op, exception=repr(exc))
        return result

    return measured


class AscendStoreConnector(StockConnector):
    """Use a per-engine external module path so ordinary launches are unaffected."""

    def __init__(self, vllm_config, role, kv_cache_config=None):
        self.folder = Path(os.environ["MOONCAKE_CONFIG_PATH"]).parent
        super().__init__(vllm_config, role, kv_cache_config)
        worker = self.connector_worker
        self.rank = worker.tp_rank if worker is not None else None
        if worker is not None:
            self.emit(
                "layout",
                local=worker.tp_size,
                peer=worker.peer_tp_size,
                enabled=worker.tp_mismatch,
                local_heads=worker.local_heads_per_rank,
                slice_heads=worker.effective_heads_per_rank,
                sub_keys=worker.num_sub_keys,
            )
            for op in ("put", "get", "exists"):
                setattr(worker.m_store, op, observe(worker, op, self.emit))

    def emit(self, op, **fields):
        phase = (self.folder / "phase").read_text().strip()
        name = f"trace-{os.getpid()}-{threading.get_ident()}.jsonl"
        event = dict(phase=phase, time_ns=time.monotonic_ns(), role=self.kv_role, rank=self.rank, op=op, **fields)
        with (self.folder / name).open("a") as stream:
            stream.write(json.dumps(event) + "\n")

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        match = super().get_num_new_matched_tokens(request, num_computed_tokens)
        self.emit("match", request_id=request.request_id, local=num_computed_tokens, external=match[0])
        return match

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        self.emit("allocate", request_id=request.request_id, external=num_external_tokens)
        return super().update_state_after_alloc(request, blocks, num_external_tokens)
