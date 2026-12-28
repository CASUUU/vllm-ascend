# SPDX-License-Identifier: Apache-2.0
"""Isolated loopback vLLM service for a single AISBench run."""

import asyncio
import csv
import json
import socket
from pathlib import Path
from tempfile import mkdtemp

from tools.profiling.kvpp_long import BLOCK_SIZE, CONCURRENCY, INPUT, OUTPUT, SR, digest, worker_stats
from tools.profiling.run_kvpp_trial import prompts, report, require


def client_config(path, port, model):
    """Use AISBench's standard streaming completions client and its performance calculator."""
    return f"""from ais_bench.benchmark.models import VLLMCustomAPI
from ais_bench.benchmark.datasets import CustomDataset
from ais_bench.benchmark.openicl.icl_prompt_template import PromptTemplate
from ais_bench.benchmark.openicl.icl_retriever import ZeroRetriever
from ais_bench.benchmark.openicl.icl_inferencer import GenInferencer
from ais_bench.benchmark.summarizers import DefaultPerfSummarizer
from ais_bench.benchmark.calculators import DefaultPerfMetricCalculator

models = [dict(attr="service", type=VLLMCustomAPI, abbr="kvpp", model="kvpp", stream=True,
    path={str(model)!r}, host_ip="127.0.0.1", host_port={port}, request_rate=0, retry=1,
    max_out_len={OUTPUT}, batch_size={CONCURRENCY},
    generation_kwargs=dict(temperature=0, ignore_eos=True, add_special_tokens=False))]
datasets = [dict(abbr="burst", type=CustomDataset, path={str(path)!r},
    reader_cfg=dict(input_columns=["question"], output_column="answer"),
    infer_cfg=dict(prompt_template=dict(type=PromptTemplate, template="{{question}}"),
        retriever=dict(type=ZeroRetriever), inferencer=dict(type=GenInferencer)))]
summarizer = dict(attr="performance", type=DefaultPerfSummarizer,
    calculator=dict(type=DefaultPerfMetricCalculator, stats_list=["Average", "Median", "P95", "Max"]))
"""


def read_metrics(directory):
    files = [p for p in directory.rglob("burst.csv") if p.with_suffix(".json").is_file()]
    require(len(files) == 1, "Expected one AISBench result pair")
    summary = json.loads(files[0].with_suffix(".json").read_text())
    with files[0].open(encoding="utf-8-sig", newline="") as f:
        rows = {r["Performance Parameters"]: r for r in csv.DictReader(f) if r["Stage"] == "total"}

    def value(key, unit=""):
        return float(str(summary[key]["total"]).removesuffix(unit))

    def ms(key, stat):
        return float(rows[key][stat].removesuffix("ms"))

    generated = "Total Generated Tokens" if "Total Generated Tokens" in summary else "Total Output Tokens"
    require(value("Success Requests") == CONCURRENCY and value("Failed Requests") == 0, "AISBench request failure")
    require(value("Total Input Tokens") == CONCURRENCY * INPUT, "AISBench prompt length mismatch")
    require(value(generated) == CONCURRENCY * OUTPUT, "AISBench completion length mismatch")
    duration = value("Benchmark Duration", "ms") / 1000
    require(duration > 0 and value("Output Token Throughput", "token/s") > 0, "Invalid AISBench throughput")
    return dict(
        duration_s=duration,
        qps=CONCURRENCY / duration,
        output_tps=value("Output Token Throughput", "token/s"),
        ttft_ms=[ms("TTFT", stat) for stat in ("Median", "P95")],
        tpot_ms=[ms("TPOT", stat) for stat in ("Median", "P95")],
        itl_p95_ms=ms("ITL", "P95"),
    )


def observe(generate, replies):
    """Capture streamed delta IDs before detokenization can obscure differences. Hash only after timing."""

    async def checked(*args, **kwargs):
        tokens = []
        prompt = None
        async for event in generate(*args, **kwargs):
            if prompt is None:
                prompt = event.prompt_token_ids
            for output in event.outputs:
                tokens.extend(output.token_ids)
            if event.finished:
                replies.append((prompt, tokens, event.num_cached_tokens))
            yield event

    return checked


def ordered_outputs(keys, replies):
    require(len(replies) == len(keys) == CONCURRENCY, "Unexpected service request count")
    results = {}
    for prompt, tokens, cached in replies:
        require(cached in (None, 0), "Unexpected prefix hit")
        require(
            prompt is not None and len(prompt) == INPUT and len(tokens) == OUTPUT, "Unexpected service token lengths"
        )
        results[digest(prompt)] = tokens
    require(len(results) == CONCURRENCY and results.keys() == set(keys), "Duplicate or changed service inputs")
    return [results[key] for key in keys]


async def measure(engine, args, port):
    import httpx

    rpc = engine.collective_rpc
    layout = await rpc("kvpp_trial_mode", args=(args.mode, True, True))
    require(len(layout) == 2 and layout[0] == layout[1] and layout[0][0] == args.blocks, "Long layout mismatch")
    warmup = dict(
        model="kvpp",
        prompt=[p["prompt_token_ids"] for p in prompts(CONCURRENCY, 256)],
        temperature=0,
        ignore_eos=True,
        max_tokens=4,
    )
    async with httpx.AsyncClient(trust_env=False, timeout=600) as client:
        response = await client.post(f"http://127.0.0.1:{port}/v1/completions", json=warmup)
        response.raise_for_status()
        require(response.json()["usage"]["completion_tokens"] == CONCURRENCY * 4, "Warmup failed")
    selected = args.mode == SR
    report(await rpc("kvpp_trial_report"), "active" if selected else "full", layout[0])
    await rpc("kvpp_trial_mode", args=(args.mode, False, True))

    directory = Path(mkdtemp(prefix=args.mode + "-", dir=args.out)).resolve()
    root = directory.parent.parent
    keys = json.loads((root / "inputs.json").read_text())
    config = directory / "client.py"
    config.write_text(client_config(root / "requests.jsonl", port, Path(args.model).resolve()))
    capture = args.stage == "long_trace"
    if capture:
        for phase in ("prefill", "decode"):
            (directory / phase).mkdir()
        await rpc("kvpp_long_windows", args=(str(directory),))
    replies = []
    original = engine.generate
    engine.generate = observe(original, replies)
    try:
        process = await asyncio.create_subprocess_exec(
            "ais_bench",
            str(config),
            "--mode",
            "perf",
            "--work-dir",
            str(directory / "results"),
            "--num-warmups",
            "0",
            "--num-prompts",
            str(CONCURRENCY),
            "--debug",
            cwd=directory,
        )
        require(await process.wait() == 0, "AISBench failed")
    finally:
        engine.generate = original
    peers = await rpc("kvpp_long_report")
    tokens = ordered_outputs(keys, replies)
    metrics = worker_stats(peers, args.blocks, selected, capture)
    metrics.update(read_metrics(directory / "results"))
    metrics["directory"] = directory.name
    metrics["output_digest"] = digest(tokens)
    metrics["payload_mib"] = (metrics["active_pct"][1] / 100 if selected else 1) * args.blocks * layout[0][2] / 2**20
    # Arrival order can change the physical schedule. Compare every token by input identity.
    return {"long": dict(outputs=tokens, trace=[layout[0], keys], metrics=metrics)}


async def serve(args):
    """Keep control RPCs in process and bind a different local HTTP port for each isolated pair."""
    import uvicorn
    from vllm.entrypoints.common.cli_args import init_parser_plugin, make_arg_parser, validate_parsed_serve_args
    from vllm.entrypoints.common.startup import cli_env_setup
    from vllm.entrypoints.openai.api_server import build_app, build_async_engine_client, init_app_state
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    cli_env_setup()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        options = make_arg_parser(FlexibleArgumentParser()).parse_args(
            [
                "--model",
                args.model,
                "--served-model-name",
                "kvpp",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--tensor-parallel-size",
                "2",
                "--enable-expert-parallel",
                "--quantization",
                "ascend",
                "--distributed-executor-backend",
                "mp",
                "--enforce-eager",
                "--no-async-scheduling",
                "--max-model-len",
                str(INPUT + OUTPUT),
                "--max-num-seqs",
                str(CONCURRENCY),
                "--max-num-batched-tokens",
                "8192",
                "--block-size",
                str(BLOCK_SIZE),
                "--num-gpu-blocks-override",
                str(args.blocks),
                "--no-enable-prefix-caching",
                "--enable-chunked-prefill",
                "--gpu-memory-utilization",
                "0.8",
                "--seed",
                "42",
                "--generation-config",
                "vllm",
                "--additional-config",
                '{"enable_kvpp": true}',
                "--worker-extension-cls",
                "tools.profiling.kvpp_trial.TrialWorker",
            ]
        )
        validate_parsed_serve_args(options)
        init_parser_plugin(options)
        async with build_async_engine_client(options) as engine:
            tasks = await engine.get_supported_tasks()
            app = build_app(options, tasks, engine.model_config)
            await init_app_state(engine, app.state, options, tasks)
            server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port))
            task = asyncio.create_task(server.serve(sockets=[sock]))
            try:
                while not server.started:
                    if task.done():
                        await task
                        raise RuntimeError("Local vLLM server exited during startup")
                    await asyncio.sleep(0.1)
                return await measure(engine, args, port)
            finally:
                server.should_exit = True
                await task
