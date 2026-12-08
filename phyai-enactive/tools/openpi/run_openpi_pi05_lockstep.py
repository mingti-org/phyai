#!/usr/bin/env python3
"""Orchestrate official JAX and Enactive FSDP lockstep training parity."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import time

from tools.openpi.check_openpi_pi05_lockstep import _read_json_object, _read_metrics
from tools.openpi.lockstep_io import atomic_json, fixture_directory, load_fixture_manifest, sha256_file
from tools.openpi.pi05_ci_golden import sdpa_model_settings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openpi-root")
    parser.add_argument("--openpi-python")
    parser.add_argument("--enactive-python", required=True)
    parser.add_argument("--enactive-checkpoint", required=True)
    parser.add_argument("--runtime-config", required=True)
    parser.add_argument("--base-params")
    parser.add_argument("--assets-dir")
    parser.add_argument("--accelerate-config", required=True)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--exchange-dir")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay-reference", help="Saved lockstep directory with official/ and complete exchange/ inputs.")
    mode.add_argument("--keep-fixtures", action="store_true", help="Keep complete inputs from a sequential live run.")
    parser.add_argument("--num-steps", type=int, default=100)
    parser.add_argument("--global-batch-size", type=int, default=256)
    parser.add_argument("--image-batch-size", type=int, default=64)
    parser.add_argument("--milestones", type=int, nargs="+", default=(1, 10, 100))
    parser.add_argument("--official-gpus", default="0,1,2,3")
    parser.add_argument("--enactive-gpus", default="4,5,6,7")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--execution-mode", choices=("sequential", "concurrent"), default="sequential")
    parser.add_argument(
        "--lerobot-home",
        help="HF_LEROBOT_HOME directory containing physical-intelligence/libero (defaults to $HF_LEROBOT_HOME or datasets/openpi/lerobot-cache).",
    )
    parser.add_argument(
        "--openpi-data-home",
        help="OPENPI_DATA_HOME cache directory containing big_vision/paligemma_tokenizer.model (defaults to $OPENPI_DATA_HOME if set).",
    )
    parser.add_argument(
        "--expected-operators",
        type=json.loads,
        help='Full JSON mapping of {"numerics", "backend"} pairs to assert. Defaults to the OpenPI SDPA profile.',
    )
    args = parser.parse_args()
    if not args.replay_reference:
        for name in ("openpi_root", "openpi_python", "base_params", "assets_dir"):
            if not getattr(args, name):
                parser.error(f"--{name.replace('_', '-')} is required for a live run")
    if args.execution_mode != "sequential" and (args.replay_reference or args.keep_fixtures):
        parser.error("replay and fixture retention both require sequential execution")
    if args.expected_operators is None:
        args.expected_operators = sdpa_model_settings(Path(__file__).resolve().parents[2]).operators
    return args


def _resolve(repo: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return Path(os.path.abspath(repo / path if not path.is_absolute() else path))


def _executable_path(repo: Path, value: str) -> Path:
    """Keep the virtualenv entry path instead of resolving its Python symlink."""
    path = Path(value).expanduser()
    return Path(os.path.abspath(repo / path if not path.is_absolute() else path))


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _normalized_cuda_environment(
    environment: dict[str, str],
    *,
    fallback: Path = Path("/usr/local/cuda"),
) -> dict[str, str]:
    """Return an environment whose CUDA_HOME contains an executable nvcc."""
    result = environment.copy()
    configured = Path(result["CUDA_HOME"]) if result.get("CUDA_HOME") else None
    if configured is None or not os.access(configured / "bin" / "nvcc", os.X_OK):
        if os.access(fallback / "bin" / "nvcc", os.X_OK):
            configured = fallback
            result["CUDA_HOME"] = str(fallback)
    if configured is not None and os.access(configured / "bin" / "nvcc", os.X_OK):
        result["PATH"] = os.pathsep.join((str(configured / "bin"), result.get("PATH", "")))
        result["LD_LIBRARY_PATH"] = os.pathsep.join((str(configured / "lib64"), result.get("LD_LIBRARY_PATH", "")))
    return result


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


def _prepare_replay(reference: Path, args: argparse.Namespace) -> tuple[dict, list[Path]]:
    """Validate the saved reference and bind the complete batches to its official metrics."""
    official_dir = reference / "official"
    complete = _read_json_object(official_dir / "complete.json")
    if complete.get("contract") != "enactive.openpi.pi05.official-lockstep.v1":
        raise ValueError(f"Unsupported official replay contract: {official_dir}")
    if complete.get("num_steps") != args.num_steps or complete.get("batch_size") != args.global_batch_size:
        raise ValueError(f"Replay steps or global batch size differ from the saved official run: {official_dir}")
    if not set(args.milestones).issubset(complete.get("milestones", ())):
        raise ValueError(f"Requested milestones are missing in the saved official run: {official_dir}")
    for step in args.milestones:
        milestone = official_dir / f"step-{step:06d}.npz"
        if not milestone.is_file():
            raise FileNotFoundError(milestone)
    metrics = _read_metrics(official_dir / "metrics.jsonl", expected_steps=args.num_steps)
    fixtures = []
    for step, record in enumerate(metrics, start=1):
        fixture = fixture_directory(reference / "exchange", step)
        # The trainer validates the array bytes against this manifest before consuming each batch.
        manifest = load_fixture_manifest(fixture, update_step=step, verify_hashes=False)
        hashes = {name: value["sha256"] for name, value in manifest["arrays"].items()}
        if manifest["global_batch_size"] != args.global_batch_size or hashes != record.get("fixture_sha256"):
            raise ValueError(f"Replay fixture does not match official input at step {step}: {fixture}")
        fixtures.append(fixture.resolve())
    return complete, fixtures


def _official_launch(args, *, repo, official_dir, exchange_dir, base_environment):
    openpi_root = _resolve(repo, args.openpi_root)
    openpi_python = _executable_path(repo, args.openpi_python)
    train_py = openpi_root / "scripts" / "train.py"
    for required in (openpi_python, train_py):
        if not required.is_file():
            raise FileNotFoundError(required)
    official_command = [
        str(openpi_python),
        str(repo / "tools" / "openpi" / "run_official_jax_pi05_lockstep.py"),
        "--openpi-root",
        str(openpi_root),
        "--train-py",
        str(train_py),
        "--base-params",
        str(_resolve(repo, args.base_params)),
        "--assets-dir",
        str(_resolve(repo, args.assets_dir)),
        "--exchange-dir",
        str(exchange_dir),
        "--output-dir",
        str(official_dir),
        "--num-steps",
        str(args.num_steps),
        "--batch-size",
        str(args.global_batch_size),
        "--num-workers",
        str(args.num_workers),
        "--milestones",
        *map(str, args.milestones),
    ]
    if args.execution_mode == "sequential":
        official_command.append("--deferred-peer")
    lerobot_home = _resolve(repo, args.lerobot_home or base_environment.get("HF_LEROBOT_HOME") or "datasets/openpi/lerobot-cache")
    if not lerobot_home.is_dir():
        raise FileNotFoundError(
            f"LeRobot cache directory not found: {lerobot_home}. "
            "Pass --lerobot-home or set HF_LEROBOT_HOME."
        )
    official_environment = base_environment.copy()
    official_environment.update(
        {
            "CUDA_VISIBLE_DEVICES": args.official_gpus,
            "HF_LEROBOT_HOME": str(lerobot_home),
            "JAX_PLATFORMS": "cuda",
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
            "PYTHONPATH": os.pathsep.join(part for part in (str(repo), str(openpi_root / "src"), base_environment.get("PYTHONPATH", "")) if part),
        }
    )
    if args.openpi_data_home:
        official_environment["OPENPI_DATA_HOME"] = str(_resolve(repo, args.openpi_data_home))
    provenance = {
        "openpi_git_head": _git(openpi_root, "rev-parse", "HEAD") if (openpi_root / ".git").exists() else "non-git-source",
        "openpi_train_py_sha256": sha256_file(train_py),
        "official_gpus": args.official_gpus,
    }
    return official_command, official_environment, provenance


def main() -> int:
    args = parse_args()
    if args.global_batch_size < 1 or args.global_batch_size % 4:
        raise ValueError("global_batch_size must be positive and divisible by the four-device FSDP mesh")
    if args.image_batch_size < 1:
        raise ValueError("image_batch_size must be positive")
    if args.num_steps < 1 or any(not 1 <= step <= args.num_steps for step in args.milestones):
        raise ValueError("Milestones must be within the requested training steps")
    repo = Path(os.path.abspath(__file__)).parents[2]
    enactive_python = _executable_path(repo, args.enactive_python)
    checkpoint = _resolve(repo, args.enactive_checkpoint)
    runtime_config = _resolve(repo, args.runtime_config)
    accelerate_config = _resolve(repo, args.accelerate_config)
    workspace = _resolve(repo, args.workspace)
    official_dir = workspace / "official"
    enactive_dir = workspace / "enactive"
    exchange_dir = _resolve(repo, args.exchange_dir) if args.exchange_dir else workspace / "exchange"
    for required in (enactive_python, checkpoint / "config.json", runtime_config, accelerate_config):
        if not required.is_file():
            raise FileNotFoundError(required)
    for directory in (workspace, exchange_dir):
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError(f"Lockstep directory must be new or empty: {directory}")

    base_environment = os.environ.copy()
    base_environment["PYTHONUNBUFFERED"] = "1"
    reference = _resolve(repo, args.replay_reference) if args.replay_reference else None
    if reference is None:
        official_command, official_environment, provenance = _official_launch(
            args, repo=repo, official_dir=official_dir, exchange_dir=exchange_dir, base_environment=base_environment,
        )
        official_dir.mkdir(parents=True)
    else:
        complete, fixtures = _prepare_replay(reference, args)
        official_dir = reference / "official"
        exchange_dir.mkdir(parents=True, exist_ok=True)
        for step, fixture in enumerate(fixtures, start=1):
            fixture_directory(exchange_dir, step).symlink_to(fixture, target_is_directory=True)
        provenance = {
            "replay_reference": str(reference),
            "official_metrics_sha256": sha256_file(official_dir / "metrics.jsonl"),
            "openpi_git_head": complete["openpi_git_head"],
            "openpi_train_py_sha256": complete["train_py_sha256"],
        }
    enactive_dir.mkdir(parents=True)
    exchange_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(
        workspace / "launch_provenance.json",
        {
            "contract": "enactive.openpi.pi05.lockstep-launch.v1",
            "enactive_git_head": _git(repo, "rev-parse", "HEAD"),
            "enactive_git_status": _git(repo, "status", "--short"),
            "enactive_checkpoint": str(checkpoint),
            "runtime_config": str(runtime_config),
            "runtime_config_sha256": sha256_file(runtime_config),
            "accelerate_config": str(accelerate_config),
            "accelerate_config_sha256": sha256_file(accelerate_config),
            "num_steps": args.num_steps,
            "global_batch_size": args.global_batch_size,
            "image_batch_size": args.image_batch_size,
            "milestones": sorted(set(args.milestones)),
            "execution_mode": "replay" if reference is not None else args.execution_mode,
            "enactive_gpus": args.enactive_gpus,
            "expected_operators": args.expected_operators,
            **provenance,
        },
    )

    milestone_args = [str(value) for value in args.milestones]
    enactive_command = [
        str(enactive_python),
        "-m",
        "accelerate.commands.accelerate_cli",
        "launch",
        "--config_file",
        str(accelerate_config),
        str(repo / "tools" / "openpi" / "run_enactive_pi05_fsdp_trainer_lockstep.py"),
        "--enactive-checkpoint",
        str(checkpoint),
        "--runtime-config",
        str(runtime_config),
        "--exchange-dir",
        str(exchange_dir),
        "--output-dir",
        str(enactive_dir),
        "--num-steps",
        str(args.num_steps),
        "--global-batch-size",
        str(args.global_batch_size),
        "--image-batch-size",
        str(args.image_batch_size),
        "--expected-operators",
        json.dumps(args.expected_operators, sort_keys=True, separators=(",", ":")),
        "--milestones",
        *milestone_args,
    ]
    enactive_environment = _normalized_cuda_environment(base_environment)
    enactive_environment["CUDA_VISIBLE_DEVICES"] = args.enactive_gpus
    enactive_environment["PYTHONPATH"] = str(repo)
    enactive_environment.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    official_process: subprocess.Popen | None = None
    enactive_process: subprocess.Popen | None = None
    try:
        with (
            (workspace / "enactive.log").open("w", encoding="utf-8") as enactive_log,
            (workspace / "official.log").open("w", encoding="utf-8") as official_log,
        ):
            if args.execution_mode == "sequential":
                if reference is None:
                    official_process = subprocess.Popen(
                        official_command,
                        cwd=repo,
                        env=official_environment,
                        stdout=official_log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                        text=True,
                    )
                    official_code = official_process.wait()
                    if official_code != 0:
                        return official_code
                    official_process = None
                else:
                    print(f"Using saved official OpenPI results: {official_dir}", file=official_log)
                enactive_process = subprocess.Popen(
                    enactive_command,
                    cwd=repo,
                    env=enactive_environment,
                    stdout=enactive_log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    text=True,
                )
                enactive_code = enactive_process.wait()
                if enactive_code != 0:
                    return enactive_code
                enactive_process = None
                if reference is None and not args.keep_fixtures:
                    for fixture in exchange_dir.glob("fixture-*"):
                        if fixture.is_dir() and not fixture.is_symlink():
                            shutil.rmtree(fixture)
            else:
                enactive_process = subprocess.Popen(
                    enactive_command,
                    cwd=repo,
                    env=enactive_environment,
                    stdout=enactive_log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    text=True,
                )
                official_process = subprocess.Popen(
                    official_command,
                    cwd=repo,
                    env=official_environment,
                    stdout=official_log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    text=True,
                )
                while True:
                    official_code = official_process.poll()
                    enactive_code = enactive_process.poll()
                    if official_code is not None and official_code != 0:
                        _terminate(enactive_process)
                        return official_code
                    if enactive_code is not None and enactive_code != 0:
                        _terminate(official_process)
                        return enactive_code
                    if official_code == 0 and enactive_code == 0:
                        break
                    time.sleep(1.0)

        compare_command = [
            str(enactive_python),
            str(repo / "tools" / "openpi" / "check_openpi_pi05_lockstep.py"),
            "--official-dir",
            str(official_dir),
            "--enactive-dir",
            str(enactive_dir),
            "--report-json",
            str(workspace / "comparison.json"),
            "--num-steps",
            str(args.num_steps),
            "--milestones",
            *milestone_args,
        ]
        return subprocess.run(compare_command, cwd=repo, check=False).returncode
    finally:
        _terminate(official_process)
        _terminate(enactive_process)


if __name__ == "__main__":
    raise SystemExit(main())
