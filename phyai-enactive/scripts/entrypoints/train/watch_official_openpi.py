#!/usr/bin/env python3
"""Restart an unmodified official OpenPI pi0.5 run from committed checkpoints."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import time
from typing import Any

from enactive.core.checkpoint.openpi_orbax import (
    latest_official_orbax_checkpoint,
    validate_official_orbax_checkpoint,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-root", required=True)
    parser.add_argument("--openpi-root", required=True)
    parser.add_argument("--openpi-python", required=True)
    parser.add_argument("--hf-lerobot-home", required=True)
    parser.add_argument("--training-log", required=True)
    parser.add_argument("--tmux-session", required=True)
    parser.add_argument("--gpu-list", default="0,1,2,3")
    parser.add_argument("--poll-seconds", type=float, default=60.0)
    parser.add_argument("--startup-wait-seconds", type=float, default=300.0)
    parser.add_argument("--max-restarts", type=int, default=3)
    parser.add_argument("--restart-window-seconds", type=float, default=21600.0)
    parser.add_argument("--status")
    return parser.parse_args()


def _resolve(value: str) -> Path:
    return Path(value).expanduser().resolve()


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _training_running(experiment_name: str) -> bool:
    completed = subprocess.run(
        ["pgrep", "-af", "scripts/train.py"],
        check=False,
        capture_output=True,
        text=True,
    )
    return any(
        "scripts/train.py pi05_libero" in line and experiment_name in line
        for line in completed.stdout.splitlines()
    )


def _ensure_tmux_session(name: str, cwd: Path) -> None:
    exists = subprocess.run(
        ["tmux", "has-session", "-t", name],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    ).returncode == 0
    if not exists:
        subprocess.run(["tmux", "new-session", "-d", "-s", name, "-c", str(cwd)], check=True)


def _resume_command(args: argparse.Namespace, root: Path, openpi_root: Path) -> str:
    experiment_name = root.name
    checkpoint_base_dir = root.parents[1]
    command = [
        "env",
        f"CUDA_VISIBLE_DEVICES={args.gpu_list}",
        f"HF_LEROBOT_HOME={_resolve(args.hf_lerobot_home)}",
        "XLA_PYTHON_CLIENT_PREALLOCATE=false",
        "JAX_PLATFORMS=cuda",
        str(_resolve(args.openpi_python)),
        "scripts/train.py",
        "pi05_libero",
        "--exp-name",
        experiment_name,
        "--checkpoint-base-dir",
        str(checkpoint_base_dir),
        "--weight-loader.params-path",
        str(openpi_root / "ckpts" / "openpi" / "pi05_base" / "params"),
        "--data.assets.assets-dir",
        str(openpi_root / "ckpts" / "openpi" / "pi05_libero" / "assets"),
        "--fsdp-devices",
        "4",
        "--num-train-steps",
        "30000",
        "--save-interval",
        "1000",
        "--log-interval",
        "100",
        "--no-wandb-enabled",
        "--resume",
    ]
    training_log = _resolve(args.training_log)
    return f"cd {shlex.quote(str(openpi_root))} && {shlex.join(command)} 2>&1 | tee -a {shlex.quote(str(training_log))}"


def main() -> int:
    args = parse_args()
    root = _resolve(args.checkpoint_root)
    openpi_root = _resolve(args.openpi_root)
    status = _resolve(args.status) if args.status else root.parents[1] / f".{root.name}.watchdog.json"
    final_checkpoint = root / "29999"
    restart_times: list[float] = []
    _ensure_tmux_session(args.tmux_session, openpi_root)

    while True:
        try:
            validate_official_orbax_checkpoint(final_checkpoint)
        except (OSError, ValueError):
            pass
        else:
            _atomic_json(status, {"state": "complete", "final_checkpoint": str(final_checkpoint)})
            return 0

        if _training_running(root.name):
            latest = latest_official_orbax_checkpoint(root)
            _atomic_json(
                status,
                {"state": "running", "latest_checkpoint": str(latest) if latest else None},
            )
            time.sleep(args.poll_seconds)
            continue

        latest = latest_official_orbax_checkpoint(root)
        if latest is None:
            _atomic_json(status, {"state": "failed", "error": "No committed checkpoint is available"})
            return 1
        now = time.monotonic()
        restart_times = [value for value in restart_times if now - value <= args.restart_window_seconds]
        if len(restart_times) >= args.max_restarts:
            _atomic_json(status, {"state": "failed", "error": "Restart limit reached"})
            return 2
        restart_times.append(now)
        _ensure_tmux_session(args.tmux_session, openpi_root)
        command = _resume_command(args, root, openpi_root)
        subprocess.run(["tmux", "send-keys", "-t", args.tmux_session, command, "Enter"], check=True)
        _atomic_json(
            status,
            {
                "state": "restarting",
                "resume_checkpoint": str(latest),
                "attempt": len(restart_times),
            },
        )
        time.sleep(args.startup_wait_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
