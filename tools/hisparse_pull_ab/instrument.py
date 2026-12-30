# SPDX-License-Identifier: Apache-2.0
"""Install timing probes in a disposable D and proxy checkout only."""

import argparse
from pathlib import Path

WORKER = "vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py"
PROXY = "examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py"

BUCKET = """
        pairs = [
            (spec_idx, remote_metadata.layer_dcp_sizes[ri], id(local), id(remote))
            for spec_idx, layer_map in transfer_entries_by_spec.items()
            for (li, ri), records in layer_map.items()
            if self.kv_cache_config.kv_cache_groups[self.group_indices[li]].host_resident
            and len(tp_metadata.kv_caches_base_addr[ri]) == 1
            and len(remote_metadata.block_shapes[ri][0]) != 1
            for _, local, remote in records if len(local)
        ]
        logger.info(
            "HSPREP %d %d %d %d %d %d %.6f %.6f",
            self.tp_rank, len(request_ids), len(pairs), len(set(pairs)), lengths.size, int(lengths.sum()),
            (transfer_start_time - prep_start) * 1000, transfer_elapsed_ms,
        )"""

RECEIVE = """
        ready = time.perf_counter()
        queued = self._hs_queued.pop(request_id, None)
        if queued is not None:
            logger.info(
                "HSRX %d %s %d %d %.6f", self.tp_rank, request_id, request.num_computed_tokens,
                int(failed), (ready - queued) * 1000,
            )"""

HANDOFF = """
            logger.info(
                "HSPD %d %.6f", instance_info.hs_p_cached,
                (time.perf_counter() - instance_info.hs_p_done) * 1000,
            )"""


def insert(src, anchor, code, *, before=False):
    if src.count(anchor) != 1:
        raise ValueError(f"Expected one occurrence of {anchor!r}")
    return src.replace(anchor, code + "\n" + anchor if before else anchor + code)


def instrument(root):
    worker, proxy = root / WORKER, root / PROXY
    w, p = (path.read_text(encoding="utf-8") for path in (worker, proxy))
    if "HSPREP" in w or "HSPD" in p:
        raise ValueError("Probes already present")
    w = insert(w, "        self.invalid_block_ids_lock = threading.Lock()", "\n        self._hs_queued = {}")
    w = insert(
        w,
        "            self.request_queue.put((remote_engine_id, requests))",
        "            self._hs_queued.update(dict.fromkeys(requests, time.perf_counter()))",
        before=True,
    )
    w = insert(w, "        self.finished_requests.put((request_id, failed))", RECEIVE)
    w = insert(
        w,
        "        for spec_index, transfer_entries_by_layer in transfer_entries_by_spec.items():",
        "        prep_start = time.perf_counter()",
        before=True,
    )
    w = insert(w, "        transfer_elapsed_ms = (time.perf_counter() - transfer_start_time) * 1000", BUCKET)
    p = insert(p, "    decoder_released: bool = False", "\n    hs_p_done: float = 0\n    hs_p_cached: int = -1")
    p = insert(p, "    response_json = response.json()", "\n    hs_p_done = time.perf_counter()")
    p = insert(
        p,
        "        prefiller_cached_tokens=prefiller_cached_tokens,",
        '\n        hs_p_done=hs_p_done,\n        hs_p_cached=((response_json.get("usage") or {}).get('
        '"prompt_tokens_details") or {}).get("cached_tokens", -1),',
    )
    p = insert(p, "            preopened_first = await preopened_gen.__anext__()", HANDOFF)
    compile(w, str(worker), "exec")
    compile(p, str(proxy), "exec")
    worker.write_text(w, encoding="utf-8")
    proxy.write_text(p, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    instrument(parser.parse_args().checkout)
