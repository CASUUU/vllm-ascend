# SPDX-License-Identifier: Apache-2.0
"""Run one isolated offline engine. The parent owns the barriers and timeouts."""

import json
import os
import sys
import time
from pathlib import Path

from vllm import LLM, SamplingParams, TokensPrompt
from vllm.config import KVTransferConfig

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import cache_config


def sample(llm, folder, phase, suffix):
    tokens = [*range(10, 650), suffix]
    params = SamplingParams(temperature=0, seed=17, max_tokens=8, ignore_eos=True, detokenize=False, logprobs=5)
    output = llm.generate([TokensPrompt(prompt_token_ids=tokens)], params, use_tqdm=False)[0]
    candidate = output.outputs[0]
    result = {
        "request_id": output.request_id,
        "num_cached_tokens": output.num_cached_tokens,
        "prompt_token_ids": tokens,
        "token_ids": list(candidate.token_ids),
        "finish_reason": candidate.finish_reason,
        "logprobs": [
            {str(token): float(value.logprob) for token, value in row.items()} for row in candidate.logprobs or []
        ],
    }
    print(phase, result, flush=True)
    tmp = folder / f"{phase}.tmp"
    tmp.write_text(json.dumps(result, indent=2))
    tmp.replace(folder / f"{phase}.json")


def main():
    folder = Path(os.environ["MOONCAKE_CONFIG_PATH"]).parent
    spec = json.loads((folder / "case.json").read_text())
    producer = sys.argv[1] == "producer"
    tp, peer = (spec["p"], spec["d"]) if producer else (spec["d"], spec["p"])
    role = "kv_producer" if producer else "kv_consumer"
    field = "decode_tp_size" if producer else "prefill_tp_size"
    source = Path(cache_config.__file__).resolve()
    print("Loaded layout from", source, flush=True)
    if not source.is_relative_to(Path(__file__).resolve().parents[2] / "vllm_ascend"):
        raise RuntimeError("Wrong checkout: install this branch in editable mode inside the experiment environment")
    info = cache_config.infer_tp_mismatch_info(role, {field: peer}, tp, 12, use_mla=False)
    print("Layout", info, flush=True)
    if not info.enabled:
        raise RuntimeError("Expected the legacy asymmetric GQA path")
    transfer = KVTransferConfig(
        kv_connector="AscendStoreConnector",
        kv_connector_module_path="probe_connector",
        kv_role=role,
        kv_port=spec["port"] + (2 if producer else 3),
        kv_connector_extra_config={
            field: peer,
            "lookup_rpc_port": 1 if producer else 2,
            "backend": "mooncake",
            "enable_lookup": True,
            "load_async": False,
            "use_layerwise": False,
            "save_decode_cache": False,
            "discard_partial_chunks": True,
        },
    )
    llm = LLM(
        model=str(folder.parent / "model"),
        skip_tokenizer_init=True,
        tensor_parallel_size=tp,
        distributed_executor_backend="mp",
        dtype="bfloat16",
        enforce_eager=True,
        async_scheduling=False,
        enable_prefix_caching=True,
        max_model_len=1024,
        max_num_batched_tokens=1024,
        max_num_seqs=2,
        block_size=128,
        gpu_memory_utilization=0.4,
        kv_cache_memory_bytes=256 << 20,
        kv_transfer_config=transfer,
        seed=17,
    )
    (folder / f"{role}.ready").touch()
    phases = ["write"] if producer else ["cold1", "local", "cold2", "reuse1", "reuse2"]
    for phase in phases:
        while (folder / "phase").read_text().strip() != phase:
            time.sleep(0.2)
        if phase in {"cold2", "reuse1", "reuse2"} and not llm.reset_prefix_cache(reset_connector=False):
            raise RuntimeError(f"Local reset failed before {phase}")
        sample(llm, folder, phase, 800 if producer else 801)
    # Remote segments must outlive both replays, including a zero-hit fallback.
    while not (folder / "stop").exists():
        time.sleep(0.3)


if __name__ == "__main__":
    main()
