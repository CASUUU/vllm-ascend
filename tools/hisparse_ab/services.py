# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Manage the three dedicated services from the Decode container."""

import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager, suppress
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NODE = HERE / "node.py"
PROXY = ROOT / "examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py"


def remote(cfg, args):
    # The caller supplies an existing SSH alias and environment file in the P container.
    cmd = shlex.join(["python", "-u", "-c", NODE.read_text(), *map(str, args)])
    setup = shlex.quote(cfg["prefill_env"])
    ip = shlex.quote(cfg["prefill_ip"])
    code = f"set -e; source {setup}; export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_HOST_IP={ip}; exec {cmd}"
    return [
        "ssh",
        "-T",
        "-oBatchMode=yes",
        "-oConnectTimeout=15",
        "-oServerAliveInterval=10",
        "-oServerAliveCountMax=3",
        "--",
        cfg["prefill_ssh"],
        "bash -c " + shlex.quote(code),
    ]


def check_nodes(cfg, root):
    nodes = []
    for role in ("prefill", "decode"):
        ip = cfg[role + "_ip"]
        model = cfg["prefill_model" if role == "prefill" else "model"]
        args = ["check", model, ip, str(cfg[role + "_port"]), "28000" if role == "prefill" else "28100"]
        cmd = remote(cfg, args) if role == "prefill" else [sys.executable, str(NODE), *args]
        result = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, timeout=180, check=True)
        info = json.loads(next(line for line in reversed(result.stdout.splitlines()) if line.startswith('{"versions"')))
        (root / f"{role}.json").write_text(json.dumps(info, indent=2))
        nodes.append(info)
    if any(nodes[0][k] != nodes[1][k] for k in ("versions", "model")):
        raise RuntimeError("Node versions or model metadata differ")
    if cfg["prefill_ip"] == cfg["decode_ip"] or cfg["pressure_gib"] >= cfg["normal_gib"]:
        raise ValueError("Need two separate endpoints and distinct ordered pool sizes")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", cfg["proxy_port"]))
    return nodes


def serve(cfg, role, pool=None, mtp=False):
    prefill = role == "prefill"
    model = cfg["prefill_model"] if prefill else cfg["model"]
    moon = dict(
        kv_connector="MooncakeConnectorV2",
        kv_role="kv_producer" if prefill else "kv_consumer",
        kv_port=28000 if prefill else 28100,
        kv_connector_extra_config=dict(transfer_backend="memfabric"),
    )
    transfer = moon
    attention = dict(indexer_kv_dtype="int8")
    additional = dict(cfg[role + "_additional"])
    if not prefill:
        source = dict(
            kv_connector="HiSparseConnector", kv_role="kv_consumer", kv_connector_extra_config=dict(host_pool_gib=pool)
        )
        transfer = dict(
            kv_connector="MultiConnector",
            kv_role="kv_consumer",
            kv_connector_extra_config=dict(connectors=[source, moon]),
        )
        attention["hisparse_config"] = dict(eager_host_mirror=True)
        additional.setdefault("scheduler_config", {})["recompute_scheduler_enable"] = True
    args = [
        "vllm",
        "serve",
        model,
        "--served-model-name",
        "glm-ab",
        "--host",
        cfg[role + "_ip"],
        "--port",
        str(cfg[role + "_port"]),
        "--tensor-parallel-size",
        "16",
        "--data-parallel-size",
        "1",
        "--enable-expert-parallel",
        "--block-size",
        "128",
        "--max-model-len",
        "34816",
        "--max-num-seqs",
        "32",
        "--max-num-batched-tokens",
        "4096",
        "--enable-prefix-caching",
        "--kv-cache-dtype",
        "int8",
        "--quantization",
        "ascend",
        "--seed",
        "1234",
        "--attention-config",
        json.dumps(attention),
        "--kv-transfer-config",
        json.dumps(transfer),
        "--additional-config",
        json.dumps(additional),
    ]
    if mtp:
        args.extend(
            [
                "--speculative-config",
                json.dumps(dict(num_speculative_tokens=3, method="deepseek_mtp", enforce_eager=True)),
            ]
        )
    extras = cfg["common_extra"] + cfg[role + "_extra"]
    for item in extras:
        if item.startswith("--") and (
            item.split("=")[0] in args or item.startswith(("--no-enable-prefix", "--speculative", "--api-key"))
        ):
            raise ValueError("Unexpected override " + item)
    return args + extras


def proxy(cfg):
    return [
        sys.executable,
        str(PROXY),
        "--host",
        "127.0.0.1",
        "--port",
        str(cfg["proxy_port"]),
        "--prefiller-hosts",
        cfg["prefill_ip"],
        "--prefiller-ports",
        str(cfg["prefill_port"]),
        "--decoder-hosts",
        cfg["decode_ip"],
        "--decoder-ports",
        str(cfg["decode_port"]),
    ]


def heartbeat(process, stop):
    while not stop.wait(10):
        try:
            process.stdin.write(b".")
            process.stdin.flush()
        except (OSError, ValueError):
            break


@contextmanager
def service(cfg, role, args, log, cwd):
    """Use a private process group. No global device reset or process-name matching."""
    env = dict(os.environ, VLLM_USE_V2_MODEL_RUNNER="1", VLLM_HOST_IP=cfg["decode_ip"], PYTHONUNBUFFERED="1")
    env["PYTHONPATH"] = str(cwd) + os.pathsep + env.get("PYTHONPATH", "")
    cmd = remote(cfg, ["run", *args]) if role == "prefill" else args
    log.with_suffix(".argv.json").write_text(json.dumps(args, indent=2))
    stopped = threading.Event()
    with log.open("ab") as out:
        process = subprocess.Popen(
            cmd, cwd=cwd, env=env, stdin=subprocess.PIPE, stdout=out, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            if role == "prefill":
                threading.Thread(target=heartbeat, args=(process, stopped), daemon=True).start()
            host = "127.0.0.1" if role == "proxy" else cfg[role + "_ip"]
            url = f"http://{host}:{cfg[role + '_port']}"
            limit = time.monotonic() + cfg["startup_s"]
            while True:
                if process.poll() is not None:
                    raise RuntimeError(f"{role} exited {process.returncode}, see {log}")
                if time.monotonic() > limit:
                    raise TimeoutError(f"{role} startup timeout, see {log}")
                try:
                    with urllib.request.urlopen(
                        url + ("/v1/models" if role == "proxy" else "/health"), timeout=5
                    ) as res:
                        if res.status == 200:
                            break
                except (OSError, urllib.error.URLError):
                    pass
                time.sleep(3)
            print(role, "ready", flush=True)
            yield url
        finally:
            stopped.set()
            process.stdin.close()
            if role == "prefill":
                with suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=65)
            try:
                os.killpg(process.pid, signal.SIGTERM)
                with suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=60)
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=10)
