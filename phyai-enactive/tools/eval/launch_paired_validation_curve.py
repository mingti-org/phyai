#!/usr/bin/env python3
"""Launch fixed paired Habitat validation for a list of checkpoints."""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import time
from pathlib import Path


def _read_pairs(path: Path) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ValueError(f"Expected LABEL=CHECKPOINT in {path}: {line}")
        label, checkpoint = line.split("=", 1)
        pairs.append((label.strip(), checkpoint.strip()))
    return pairs


def _parse_pairs(values: list[str]) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for value in values:
        if "=" not in value:
            raise ValueError(f"Expected LABEL=CHECKPOINT: {value}")
        label, checkpoint = value.split("=", 1)
        pairs.append((label.strip(), checkpoint.strip()))
    return pairs


def _run(command: list[str], *, cwd: Path, dry_run: bool) -> None:
    print(shlex.join(command), flush=True)
    if not dry_run:
        subprocess.run(command, cwd=cwd, check=True)


def _session_alive(session: str, *, cwd: Path) -> bool:
    return (
        subprocess.run(
            ["tmux", "has-session", "-t", session],
            cwd=cwd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        ).returncode
        == 0
    )


def _wait_for_session_end(session: str, *, cwd: Path, interval_sec: int) -> None:
    while _session_alive(session, cwd=cwd):
        print(f"waiting for tmux session to finish: {session}", flush=True)
        time.sleep(max(10, interval_sec))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--pairs", type=Path, default=None, help="LABEL=CHECKPOINT lines.")
    parser.add_argument("--pair", action="append", default=[], help="Inline LABEL=CHECKPOINT entry.")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--ckpt-tag-prefix", default="")
    parser.add_argument("--source-shard-ids", type=Path, required=True)
    parser.add_argument(
        "--habitat-python",
        default=os.environ.get("HABITAT_PYTHON", "python"),
    )
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--base-port", type=int, default=12001)
    parser.add_argument("--port-stride", type=int, default=100)
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--watch-interval-sec", type=int, default=60)
    parser.add_argument("--watch-timeout-sec", type=int, default=86400)
    parser.add_argument(
        "--wait-for-tmux-session-ended",
        default=None,
        help="Delay validation until this tmux session no longer exists.",
    )
    parser.add_argument(
        "--inline-watch",
        action="store_true",
        help="Run the watcher inline after each launch, making checkpoint validation serial.",
    )
    parser.add_argument(
        "--skip-complete",
        action="store_true",
        help="Skip a checkpoint if closed_loop/metrics_summary.json already exists.",
    )
    parser.add_argument(
        "--check-contract",
        action="store_true",
        help="Run the train/infer contract check before launching each checkpoint.",
    )
    parser.add_argument("--save-snapshots", action="store_true")
    parser.add_argument("--replace-sessions", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    repo = args.repo_root
    pairs = []
    if args.pairs is not None:
        pairs.extend(_read_pairs(args.pairs))
    pairs.extend(_parse_pairs(args.pair))
    if not pairs:
        raise ValueError("Provide --pairs or at least one --pair LABEL=CHECKPOINT")
    if args.wait_for_tmux_session_ended:
        _wait_for_session_end(
            args.wait_for_tmux_session_ended,
            cwd=repo,
            interval_sec=args.watch_interval_sec,
        )
    for index, (label, checkpoint) in enumerate(pairs):
        ckpt_tag = f"{args.ckpt_tag_prefix}{label}"
        session_prefix = f"{args.run_name}_{label}_{args.num_shards}shard"
        port = args.base_port + index * args.port_stride
        final_out = (
            Path("outputs/eval/canary")
            / args.run_name
            / ckpt_tag
            / "closed_loop"
        )
        final_abs = repo / final_out
        if args.skip_complete and (final_abs / "metrics_summary.json").exists():
            print(f"skip complete validation: {final_out}", flush=True)
            continue
        if args.check_contract:
            _run(
                [
                    ".venv/bin/python",
                    "tools/training_eval_diagnostics/check_train_infer_contract.py",
                    checkpoint,
                ],
                cwd=repo,
                dry_run=args.dry_run,
            )
        launch_cmd = [
            ".venv/bin/python",
            "tools/eval/launch_closed_loop_val_unseen_8shard.py",
            "--run-name",
            args.run_name,
            "--ckpt-step",
            label,
            "--checkpoint",
            checkpoint,
            "--ckpt-tag",
            ckpt_tag,
            "--session-prefix",
            session_prefix,
            "--source-shard-ids",
            str(args.source_shard_ids),
            "--episodes",
            str(args.episodes),
            "--num-shards",
            str(args.num_shards),
            "--base-port",
            str(port),
            "--gpus",
            args.gpus,
            "--habitat-python",
            args.habitat_python,
        ]
        if args.save_snapshots:
            launch_cmd.append("--save-snapshots")
        if args.replace_sessions:
            launch_cmd.append("--replace-sessions")
        _run(launch_cmd, cwd=repo, dry_run=args.dry_run)

        final_abs.mkdir(parents=True, exist_ok=True)
        watch_args = [
            ".venv/bin/python",
            "tools/eval/watch_closed_loop_8shard.py",
            "--run-name",
            args.run_name,
            "--ckpt-step",
            label,
            "--checkpoint",
            checkpoint,
            "--ckpt-tag",
            ckpt_tag,
            "--session-prefix",
            session_prefix,
            "--expected",
            str(args.episodes),
            "--num-shards",
            str(args.num_shards),
            "--interval-sec",
            str(args.watch_interval_sec),
            "--timeout-sec",
            str(args.watch_timeout_sec),
        ]
        if args.inline_watch:
            _run(watch_args, cwd=repo, dry_run=args.dry_run)
        else:
            watch_cmd = (
                f"cd {shlex.quote(str(repo))} && "
                + shlex.join(watch_args)
                + f" > {shlex.quote(str(final_out / 'watcher_tmux.log'))} 2>&1"
            )
            tmux_cmd = ["tmux", "new-session", "-d", "-s", f"{session_prefix}_watch", watch_cmd]
            if args.replace_sessions and not args.dry_run:
                subprocess.run(
                    ["tmux", "kill-session", "-t", f"{session_prefix}_watch"],
                    cwd=repo,
                    check=False,
                )
            _run(tmux_cmd, cwd=repo, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
