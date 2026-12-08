#!/usr/bin/env python3
"""Wait for both 30k policies, then launch the paired full LIBERO evaluation."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from enactive.core.checkpoint.openpi_orbax import validate_official_policy_checkpoint
from enactive.core.checkpoint.training_lifecycle import validate_training_complete
from enactive.core.common.executables import resolve_executable


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-output", required=True)
    parser.add_argument("--training-tmux-session", required=True)
    parser.add_argument("--eval-output", required=True)
    parser.add_argument("--openpi-root", default="../reference/openpi")
    parser.add_argument("--openpi-python", default=".openpi-official-venv/bin/python")
    parser.add_argument("--official-checkpoint", required=True)
    parser.add_argument("--official-training-tmux-session")
    parser.add_argument("--libero-python", default=".libero-eval-venv/bin/python")
    parser.add_argument("--inference-runtime")
    parser.add_argument("--port", type=int, default=8011)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--poll-seconds", type=float, default=60.0)
    parser.add_argument("--training-exit-grace-seconds", type=float, default=600.0)
    return parser.parse_args()


def _resolve(repo: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return (repo / path).resolve() if not path.is_absolute() else path.resolve()


def _write_status(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _tmux_session_exists(name: str) -> bool:
    return subprocess.run(
        ["tmux", "has-session", "-t", name],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    ).returncode == 0


def _paired_eval_command(
    *,
    repo: Path,
    args: argparse.Namespace,
    training_output: Path,
    official_checkpoint: Path,
    eval_output: Path,
    inference_runtime: Path | None,
) -> list[str]:
    return [
        sys.executable,
        str(repo / "scripts" / "entrypoints" / "eval" / "openpi_libero_paired_eval.py"),
        "--enactive-checkpoint",
        str(training_output),
        "--official-checkpoint",
        str(official_checkpoint),
        "--openpi-root",
        str(_resolve(repo, args.openpi_root)),
        "--openpi-python",
        str(resolve_executable(repo, args.openpi_python)),
        "--libero-python",
        str(resolve_executable(repo, args.libero_python)),
        *(["--inference-runtime", str(inference_runtime)] if inference_runtime else []),
        "--output",
        str(eval_output),
        "--port",
        str(args.port),
        "--gpu",
        str(args.gpu),
    ]


def main() -> int:
    args = parse_args()
    repo = Path(__file__).resolve().parents[3]
    training_output = _resolve(repo, args.training_output)
    official_checkpoint = _resolve(repo, args.official_checkpoint)
    eval_output = _resolve(repo, args.eval_output)
    inference_runtime = _resolve(repo, args.inference_runtime) if args.inference_runtime else None
    if inference_runtime is not None and not inference_runtime.is_file():
        raise FileNotFoundError(inference_runtime)
    status_path = eval_output / "queue_status.json"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s", force=True)
    _write_status(
        status_path,
        {
            "state": "waiting_for_training",
            "training_output": str(training_output),
            "training_tmux_session": args.training_tmux_session,
            "official_checkpoint": str(official_checkpoint),
            "official_training_tmux_session": args.official_training_tmux_session,
            "inference_runtime": str(inference_runtime) if inference_runtime else None,
        },
    )

    training_session_missing_since: float | None = None
    official_session_missing_since: float | None = None
    while True:
        enactive_ready = False
        official_ready = False
        try:
            completion = validate_training_complete(training_output)
        except FileNotFoundError:
            if not _tmux_session_exists(args.training_tmux_session):
                if training_session_missing_since is None:
                    training_session_missing_since = time.monotonic()
                missing_seconds = time.monotonic() - training_session_missing_since
                if missing_seconds >= args.training_exit_grace_seconds:
                    message = "Training tmux session ended without a valid training_complete.json marker"
                    _write_status(status_path, {"state": "training_failed", "error": message})
                    logging.error(message)
                    return 1
                _write_status(
                    status_path,
                    {
                        "state": "training_exited_waiting_for_marker",
                        "missing_seconds": missing_seconds,
                        "grace_seconds": args.training_exit_grace_seconds,
                    },
                )
            else:
                training_session_missing_since = None
        except (OSError, ValueError) as exc:
            _write_status(status_path, {"state": "invalid_training_completion", "error": str(exc)})
            logging.exception("Training completion marker is invalid")
            return 1
        else:
            global_step = int(completion["global_step"])
            if global_step != 30000:
                message = f"Expected a completed 30k run, got global_step={global_step}"
                _write_status(status_path, {"state": "wrong_training_step", "error": message})
                logging.error(message)
                return 1
            enactive_ready = True

        try:
            validate_official_policy_checkpoint(official_checkpoint)
        except FileNotFoundError:
            session = args.official_training_tmux_session
            if session and not _tmux_session_exists(session):
                if official_session_missing_since is None:
                    official_session_missing_since = time.monotonic()
                missing_seconds = time.monotonic() - official_session_missing_since
                if missing_seconds >= args.training_exit_grace_seconds:
                    message = "Official training tmux session ended without a committed final checkpoint"
                    _write_status(status_path, {"state": "official_training_failed", "error": message})
                    logging.error(message)
                    return 1
            else:
                official_session_missing_since = None
        except (OSError, ValueError) as exc:
            _write_status(status_path, {"state": "invalid_official_checkpoint", "error": str(exc)})
            logging.exception("Official checkpoint is invalid")
            return 1
        else:
            official_ready = True

        if enactive_ready and official_ready:
            break
        waiting_for = []
        if not enactive_ready:
            waiting_for.append("enactive_training_complete")
        if not official_ready:
            waiting_for.append("official_checkpoint_commit")
        _write_status(
            status_path,
            {
                "state": "waiting",
                "waiting_for": waiting_for,
                "training_output": str(training_output),
                "training_tmux_session": args.training_tmux_session,
                "official_checkpoint": str(official_checkpoint),
                "official_training_tmux_session": args.official_training_tmux_session,
                "inference_runtime": str(inference_runtime) if inference_runtime else None,
            },
        )
        time.sleep(args.poll_seconds)

    command = _paired_eval_command(
        repo=repo,
        args=args,
        training_output=training_output,
        official_checkpoint=official_checkpoint,
        eval_output=eval_output,
        inference_runtime=inference_runtime,
    )
    _write_status(status_path, {"state": "running_eval", "command": command})
    logging.info("Both 30k training outputs are committed; starting full LIBERO evaluation")
    completed = subprocess.run(command, cwd=repo, check=False)
    _write_status(
        status_path,
        {
            "state": "eval_complete" if completed.returncode == 0 else "eval_failed",
            "returncode": completed.returncode,
            "comparison": str(eval_output / "comparison.json"),
        },
    )
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
