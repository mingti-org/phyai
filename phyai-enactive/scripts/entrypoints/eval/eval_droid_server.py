#!/usr/bin/env python
"""Launch a DROID policy through the canonical HTTP server and DROID client bridge."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_health(process: subprocess.Popen, url: str, *, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        returncode = process.poll()
        if returncode is not None:
            raise RuntimeError(f"Process exited before becoming ready: returncode={returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as response:
                if response.status == 200:
                    return
        except (TimeoutError, urllib.error.URLError):
            pass
        time.sleep(1.0)
    raise TimeoutError(f"Timed out waiting for {url}")


def _terminate(process: subprocess.Popen | None) -> None:
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=15)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default="output/policy-generator-droid")
    parser.add_argument("--embodiment", default="oxe_droid")
    parser.add_argument("--inference-runtime")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--server-start-timeout", type=float, default=1800.0)
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[3]
    model_path = Path(args.model_path).expanduser()
    model_path = (repo / model_path).resolve() if not model_path.is_absolute() else model_path.resolve()
    internal_port = _free_port()
    environment = os.environ.copy()
    pythonpath = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = str(repo) + (os.pathsep + pythonpath if pythonpath else "")
    environment.update(
        {
            "PYTHONUNBUFFERED": "1",
            "ENABLE_DIT_CACHE": "true",
            "ATTENTION_BACKEND": "TE",
            "ENACTIVE_SIM_MODEL_PATH": str(model_path),
            "ENACTIVE_SIM_PORT": str(internal_port),
            "ENACTIVE_POLICY_EMBODIMENT": args.embodiment,
        }
    )
    if args.inference_runtime:
        environment["ENACTIVE_SIM_INFERENCE_RUNTIME"] = str((repo / Path(args.inference_runtime).expanduser()).resolve())
    server_command = [sys.executable, "-m", "enactive.runtime.inference.server"]
    bridge_command = [
        sys.executable,
        "-m",
        "enactive.runtime.client.openpi",
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--server-url",
        f"http://127.0.0.1:{internal_port}/act",
        "--profile",
        "droid",
    ]
    server_process = None
    bridge_process = None
    try:
        server_process = subprocess.Popen(
            server_command,
            cwd=repo,
            env=environment,
            start_new_session=True,
        )
        _wait_for_health(
            server_process,
            f"http://127.0.0.1:{internal_port}/healthz",
            timeout=args.server_start_timeout,
        )
        bridge_process = subprocess.Popen(
            bridge_command,
            cwd=repo,
            env=environment,
            start_new_session=True,
        )
        _wait_for_health(
            bridge_process,
            f"http://127.0.0.1:{args.port}/healthz",
            timeout=60.0,
        )
        print(
            f"Canonical policy server ready: HTTP={internal_port}, DROID bridge={args.host}:{args.port}",
            flush=True,
        )
        while True:
            server_returncode = server_process.poll()
            bridge_returncode = bridge_process.poll()
            if server_returncode is not None:
                raise RuntimeError(f"Canonical policy server exited with {server_returncode}")
            if bridge_returncode is not None:
                return int(bridge_returncode)
            time.sleep(1.0)
    except KeyboardInterrupt:
        return 130
    finally:
        _terminate(bridge_process)
        _terminate(server_process)


if __name__ == "__main__":
    raise SystemExit(main())
