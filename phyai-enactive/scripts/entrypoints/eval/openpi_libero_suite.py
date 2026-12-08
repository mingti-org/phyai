#!/usr/bin/env python3
"""Run the official four-suite LIBERO evaluation against an Enactive policy server."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
from typing import Any
import urllib.error
import urllib.request

from enactive.core.checkpoint.training_lifecycle import validate_training_complete
from enactive.core.checkpoint.openpi_orbax import validate_official_policy_checkpoint
from enactive.core.common.executables import resolve_executable
from enactive.runtime.inference.common import load_inference_runtime


DEFAULT_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
OFFICIAL_REFERENCE = {
    "libero_spatial": 0.988,
    "libero_object": 0.982,
    "libero_goal": 0.980,
    "libero_10": 0.924,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--server-backend", choices=("enactive", "openpi-reference"), default="enactive")
    parser.add_argument("--openpi-root", default="../reference/openpi")
    parser.add_argument("--openpi-python", default=".openpi-official-venv/bin/python")
    parser.add_argument("--libero-python", default=".libero-eval-venv/bin/python")
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--process-output",
        help="Worker-local configs and service logs; defaults to --output.",
    )
    parser.add_argument(
        "--summary-path",
        help="Worker summary path; defaults to <output>/summary.json.",
    )
    parser.add_argument("--suites", nargs="+", choices=DEFAULT_SUITES, default=list(DEFAULT_SUITES))
    parser.add_argument("--num-trials-per-task", type=int, default=50)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--policy-seed", type=int, default=0)
    parser.add_argument("--replan-steps", type=int, default=5)
    parser.add_argument("--port", type=int, default=8011)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--inference-runtime")
    parser.add_argument("--compute-precision", choices=("fp32", "bf16", "fp16"))
    parser.add_argument("--num-inference-steps", type=int, default=10)
    parser.add_argument("--server-start-timeout", type=float, default=1800.0)
    parser.add_argument(
        "--allow-unfinished-checkpoint",
        action="store_true",
        help="Allow a converted or periodic checkpoint instead of requiring a completed training root.",
    )
    return parser.parse_args()


def _resolve(repo: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return (repo / path).resolve() if not path.is_absolute() else path.resolve()


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _tail(path: Path, lines: int = 80) -> str:
    if not path.is_file():
        return ""
    return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])


def _wait_for_server(process: subprocess.Popen, *, port: int, timeout: float, log_path: Path) -> None:
    deadline = time.monotonic() + timeout
    health_url = f"http://127.0.0.1:{port}/healthz"
    while time.monotonic() < deadline:
        returncode = process.poll()
        if returncode is not None:
            raise RuntimeError(f"Policy server exited with code {returncode}:\n{_tail(log_path)}")
        try:
            with urllib.request.urlopen(health_url, timeout=2.0) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(2.0)
    raise TimeoutError(f"Policy server did not become healthy within {timeout:.0f}s: {_tail(log_path)}")


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _libero_gpu_environment(gpu: int) -> dict[str, str]:
    device = str(gpu)
    return {
        "CUDA_VISIBLE_DEVICES": device,
        "MUJOCO_EGL_DEVICE_ID": device,
    }


def _libero_config(output: Path, libero_checkout: Path) -> Path:
    package_root = (libero_checkout / "libero" / "libero").resolve()
    required = ("bddl_files", "init_files", "assets")
    missing = [name for name in required if not (package_root / name).is_dir()]
    if missing:
        raise FileNotFoundError(f"LIBERO checkout is missing benchmark assets: {missing} under {package_root}")
    config_dir = output / "libero_config"
    config_dir.mkdir(parents=True, exist_ok=True)
    datasets_dir = output / "libero_datasets_unused"
    datasets_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark_root": str(package_root),
        "bddl_files": str(package_root / "bddl_files"),
        "init_states": str(package_root / "init_files"),
        "datasets": str(datasets_dir),
        "assets": str(package_root / "assets"),
    }
    config_path = config_dir / "config.yaml"
    config_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return config_dir


def _parse_suite_log(path: Path, *, suite: str) -> tuple[float | None, int | None, list[dict[str, Any]]]:
    text = path.read_text(encoding="utf-8", errors="replace")
    rates = re.findall(r"Total success rate:\s*([0-9]+(?:\.[0-9]+)?)", text)
    episodes = re.findall(r"Total episodes:\s*(\d+)", text)
    task_indices: dict[str, int] = {}
    current_task: str | None = None
    current_trial: int | None = None
    episode_records: list[dict[str, Any]] = []
    for line in text.splitlines():
        task_match = re.search(r"Task:\s*(.+?)\s*$", line)
        if task_match:
            current_task = task_match.group(1).strip()
            task_indices.setdefault(current_task, len(task_indices))
            continue
        trial_match = re.search(r"Starting episode\s+(\d+)", line)
        if trial_match:
            current_trial = int(trial_match.group(1)) - 1
            continue
        success_match = re.search(r"Success:\s*(True|False)", line)
        if success_match:
            if current_task is None or current_trial is None:
                raise ValueError(
                    f"Cannot assign stable episode ID to success line in {path}; "
                    "the official runner log must include Task and Starting episode lines"
                )
            task_index = task_indices[current_task]
            episode_records.append(
                {
                    "episode_id": f"{suite}:task-{task_index:02d}:trial-{current_trial:02d}",
                    "task_index": task_index,
                    "trial_index": current_trial,
                    "task": current_task,
                    "success": success_match.group(1) == "True",
                }
            )
    return (
        float(rates[-1]) if rates else None,
        int(episodes[-1]) if episodes else None,
        episode_records,
    )


def _suite_result_complete(result: dict[str, Any], *, suite: str, num_trials_per_task: int) -> bool:
    expected_episode_ids = {
        f"{suite}:task-{task_index:02d}:trial-{trial_index:02d}"
        for task_index in range(10)
        for trial_index in range(num_trials_per_task)
    }
    return bool(
        result["returncode"] == 0
        and result["success_rate"] is not None
        and result["episodes"] == len(expected_episode_ids)
        and {record["episode_id"] for record in result["episode_records"]} == expected_episode_ids
        and result["video_count"] >= 10
    )


def _terminate(process: subprocess.Popen | None) -> None:
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=30)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def main() -> int:
    args = parse_args()
    repo = Path(__file__).resolve().parents[3]
    checkpoint = _resolve(repo, args.checkpoint)
    openpi_root = _resolve(repo, args.openpi_root)
    openpi_python = resolve_executable(repo, args.openpi_python)
    libero_python = resolve_executable(repo, args.libero_python)
    output = _resolve(repo, args.output)
    process_output = _resolve(repo, args.process_output) if args.process_output else output
    summary_path = _resolve(repo, args.summary_path) if args.summary_path else output / "summary.json"
    inference_runtime = _resolve(repo, args.inference_runtime) if args.inference_runtime else None
    runtime = load_inference_runtime(
        inference_runtime,
        compute_precision=args.compute_precision,
    )
    official_main = openpi_root / "examples" / "libero" / "main.py"
    libero_checkout = openpi_root / "third_party" / "libero"

    if args.server_backend == "enactive" and not args.allow_unfinished_checkpoint:
        completion = validate_training_complete(checkpoint)
        if int(completion["global_step"]) != 30000:
            raise ValueError(f"Full LIBERO evaluation requires global_step=30000, got {completion['global_step']}")
    required_files = [libero_python, official_main]
    if args.server_backend != "enactive":
        required_files.extend((openpi_python, openpi_root / "scripts" / "serve_policy.py"))
        validate_official_policy_checkpoint(checkpoint)
    for required in required_files:
        if not required.is_file():
            raise FileNotFoundError(required)
    output.mkdir(parents=True, exist_ok=True)
    process_output.mkdir(parents=True, exist_ok=True)
    config_dir = _libero_config(process_output, libero_checkout)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s", force=True)
    server_log_path = process_output / "policy_server.log"
    bridge_log_path = process_output / "openpi_client_bridge.log"
    server_environment = os.environ.copy()
    server_environment["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    server_environment["PYTHONUNBUFFERED"] = "1"
    pythonpath = server_environment.get("PYTHONPATH", "")
    bridge_command: list[str] | None = None
    server_port = args.port
    if args.server_backend == "enactive":
        server_port = _free_port()
        server_environment["PYTHONPATH"] = str(repo) + (os.pathsep + pythonpath if pythonpath else "")
        server_environment.update(
            {
                "ENACTIVE_SIM_MODEL_PATH": str(checkpoint),
                "ENACTIVE_SIM_PORT": str(server_port),
                "ENACTIVE_SIM_INFERENCE_RUNTIME": str(inference_runtime) if inference_runtime else "",
                "ENACTIVE_SIM_COMPUTE_PRECISION": runtime.precision.compute_precision,
                "ENACTIVE_SIM_COMPILE_MODE": runtime.compile_mode,
                "ENACTIVE_SIM_NUM_INFERENCE_STEPS": str(args.num_inference_steps),
                "ENACTIVE_SIM_POLICY_SEED": str(args.policy_seed),
            }
        )
        server_command = [
            sys.executable,
            "-m",
            "enactive.runtime.inference.server",
        ]
        bridge_command = [
            sys.executable,
            "-m",
            "enactive.runtime.client.openpi",
            "--port",
            str(args.port),
            "--server-url",
            f"http://127.0.0.1:{server_port}/act",
            "--profile",
            "libero",
        ]
    else:
        server_environment["PYTHONPATH"] = str(openpi_root / "src") + (os.pathsep + pythonpath if pythonpath else "")
        server_environment["JAX_PLATFORMS"] = "cuda"
        server_environment["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        server_command = [
            str(openpi_python),
            str(openpi_root / "scripts" / "serve_policy.py"),
            "--port",
            str(args.port),
            "policy:checkpoint",
            "--policy.config",
            "pi05_libero",
            "--policy.dir",
            str(checkpoint),
        ]

    summary: dict[str, Any] = {
        "schema": "enactive.openpi.libero-eval.v2",
        "server_backend": args.server_backend,
        "checkpoint": str(checkpoint),
        "openpi_root": str(openpi_root),
        "official_runner": str(official_main),
        "suites": {},
        "settings": {
            "suites": list(args.suites),
            "num_trials_per_task": args.num_trials_per_task,
            "environment_seed": args.seed,
            "policy_seed": args.policy_seed,
            "replan_steps": args.replan_steps,
            "inference_runtime": str(inference_runtime) if inference_runtime else None,
            **runtime.as_dict(),
            "num_inference_steps": args.num_inference_steps,
        },
        "complete": False,
    }
    server_process: subprocess.Popen | None = None
    bridge_process: subprocess.Popen | None = None
    try:
        with server_log_path.open("w", encoding="utf-8") as server_log:
            server_process = subprocess.Popen(
                server_command,
                cwd=repo,
                env=server_environment,
                stdout=server_log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                text=True,
            )
            logging.info("Waiting for policy server on port %d", server_port)
            _wait_for_server(
                server_process,
                port=server_port,
                timeout=args.server_start_timeout,
                log_path=server_log_path,
            )
            logging.info("Policy server is ready")

            if bridge_command is not None:
                with bridge_log_path.open("w", encoding="utf-8") as bridge_log:
                    bridge_process = subprocess.Popen(
                        bridge_command,
                        cwd=repo,
                        env=server_environment,
                        stdout=bridge_log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                        text=True,
                    )
                    logging.info("Waiting for OpenPI client bridge on port %d", args.port)
                    _wait_for_server(
                        bridge_process,
                        port=args.port,
                        timeout=60.0,
                        log_path=bridge_log_path,
                    )
                logging.info("OpenPI client bridge is ready")

            client_environment = os.environ.copy()
            client_environment.update(
                {
                    "LIBERO_CONFIG_PATH": str(config_dir),
                    "MUJOCO_GL": client_environment.get("MUJOCO_GL", "egl"),
                    "PYOPENGL_PLATFORM": client_environment.get("PYOPENGL_PLATFORM", "egl"),
                    "PYTHONUNBUFFERED": "1",
                    "PYTHONPATH": str(libero_checkout)
                    + (os.pathsep + client_environment["PYTHONPATH"] if client_environment.get("PYTHONPATH") else ""),
                }
            )
            client_environment.update(_libero_gpu_environment(args.gpu))
            for suite in args.suites:
                suite_dir = output / suite
                videos_dir = suite_dir / "videos"
                videos_dir.mkdir(parents=True, exist_ok=True)
                log_path = suite_dir / "official_runner.log"
                command = [
                    str(libero_python),
                    str(official_main),
                    "--args.host",
                    "127.0.0.1",
                    "--args.port",
                    str(args.port),
                    "--args.task-suite-name",
                    suite,
                    "--args.num-trials-per-task",
                    str(args.num_trials_per_task),
                    "--args.replan-steps",
                    str(args.replan_steps),
                    "--args.seed",
                    str(args.seed),
                    "--args.video-out-path",
                    str(videos_dir),
                ]
                logging.info("Starting official LIBERO suite %s", suite)
                start = time.monotonic()
                with log_path.open("w", encoding="utf-8") as suite_log:
                    completed = subprocess.run(
                        command,
                        cwd=openpi_root,
                        env=client_environment,
                        stdout=suite_log,
                        stderr=subprocess.STDOUT,
                        text=True,
                        check=False,
                    )
                success_rate, episodes, episode_records = _parse_suite_log(log_path, suite=suite)
                reference_rate = OFFICIAL_REFERENCE[suite]
                suite_result = {
                    "returncode": completed.returncode,
                    "success_rate": success_rate,
                    "success_rate_percent": success_rate * 100.0 if success_rate is not None else None,
                    "episodes": episodes,
                    "episode_records": episode_records,
                    "runtime_seconds": time.monotonic() - start,
                    "official_reference_rate": reference_rate,
                    "delta_to_official_percentage_points": (
                        (success_rate - reference_rate) * 100.0 if success_rate is not None else None
                    ),
                    "video_count": len(list(videos_dir.glob("*.mp4"))),
                    "video_retention": "latest_success_and_failure_rollout_per_task",
                    "videos": str(videos_dir),
                    "log": str(log_path),
                }
                summary["suites"][suite] = suite_result
                _atomic_json(summary_path, summary)
                logging.info(
                    "Finished %s: returncode=%d success_rate=%s episodes=%s videos=%d",
                    suite,
                    completed.returncode,
                    success_rate,
                    episodes,
                    suite_result["video_count"],
                )

        valid_rates = [
            result["success_rate"] for result in summary["suites"].values() if result["success_rate"] is not None
        ]
        summary["average_success_rate"] = sum(valid_rates) / len(valid_rates) if valid_rates else None
        summary["average_success_rate_percent"] = (
            summary["average_success_rate"] * 100.0 if summary["average_success_rate"] is not None else None
        )
        summary["complete"] = len(summary["suites"]) == len(args.suites) and all(
            _suite_result_complete(result, suite=suite, num_trials_per_task=args.num_trials_per_task)
            for suite, result in summary["suites"].items()
        )
        _atomic_json(summary_path, summary)
        return 0 if summary["complete"] else 1
    finally:
        _terminate(bridge_process)
        _terminate(server_process)


if __name__ == "__main__":
    raise SystemExit(main())
