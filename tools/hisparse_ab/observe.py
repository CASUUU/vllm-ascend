# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Installed only in disposable Decode source trees."""

import json
import time
from pathlib import Path

from vllm.v1.hisparse.coordinator import get_hisparse_coordinator


def observe(cls, trace, source_hash):
    """Trace admission and actual allocator denials on both disposable schedulers."""
    initialize = cls.__init__

    def setup(self, *args, **kwargs):
        """Attach counters after the connector has bound the private Host pool."""
        initialize(self, *args, **kwargs)
        manager = self.kv_cache_manager
        coordinator = get_hisparse_coordinator(manager)
        host = coordinator.host_manager
        pool = host.block_pool
        events = set()
        arrived = {}

        def emit(event, rid="", **fields):
            record = dict(
                t=time.time(),
                event=event,
                rid=rid,
                free=pool.get_num_free_blocks(),
                reserved=coordinator.reserved_import_pages,
                device=manager.block_pool.get_num_free_blocks(),
            )
            with Path(trace).open("a") as stream:
                stream.write(json.dumps({**record, **fields}) + "\n")

        emit(
            "ready",
            scheduler=type(self).__name__,
            source=source_hash,
            block=host.block_size,
            capacity=pool.num_gpu_blocks - 1,
            width=self._decode_step_tokens,
            spec=self.num_spec_tokens,
        )
        original_add = self.add_request
        original_alloc = manager.allocate_slots
        original_estimate = host.get_num_blocks_to_allocate
        original_preempt = self._preempt_or_recompute
        original_return = self._finish_recomputed_request
        guard = getattr(self, "_can_import_hisparse_kv", None)
        denied = set()

        def add(request, *args, **kwargs):
            arrived[request.request_id] = time.monotonic()
            return original_add(request, *args, **kwargs)

        def estimate(*args, **kwargs):
            result = original_estimate(*args, **kwargs)
            if result:
                denied.add(args[0] if args else kwargs["request_id"])
            return result

        def allocate(request, *args, **kwargs):
            rid = request.request_id
            denied.discard(rid)
            result = original_alloc(request, *args, **kwargs)
            if kwargs.get("delay_cache_blocks"):
                if result is not None:
                    start = arrived.pop(rid, None)
                    emit(
                        "import",
                        rid,
                        queue_ms=(time.monotonic() - start) * 1000 if start is not None else None,
                        local=kwargs.get("num_new_computed_tokens"),
                        external=kwargs["num_external_computed_tokens"],
                        held=len(host.req_to_blocks.get(rid, ())),
                    )
                elif ("blocked", rid) not in events:
                    events.add(("blocked", rid))
                    emit("blocked", rid, host=rid in denied)
            elif result is None:
                emit(
                    "write_denied",
                    rid,
                    host=rid in denied,
                    computed=request.num_computed_tokens,
                    status=request.status.name,
                    held=len(host.req_to_blocks.get(rid, ())),
                )
            return result

        def check(request, *args, **kwargs):
            result = guard(request, *args, **kwargs)
            if not result and ("defer", request.request_id) not in events:
                events.add(("defer", request.request_id))
                emit("defer", request.request_id)
            return result

        def preempt(request, *args, **kwargs):
            ok = original_preempt(request, *args, **kwargs)
            emit("preempt", request.request_id, offloaded=ok)
            return ok

        def recompute(request, *args, **kwargs):
            emit("recompute", request.request_id)
            return original_return(request, *args, **kwargs)

        self.add_request = add
        manager.allocate_slots = allocate
        host.get_num_blocks_to_allocate = estimate
        self._preempt_or_recompute = preempt
        self._finish_recomputed_request = recompute
        if guard is not None:
            self._can_import_hisparse_kv = check

    cls.__init__ = setup
