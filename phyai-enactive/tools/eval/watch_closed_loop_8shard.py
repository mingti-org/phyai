#!/usr/bin/env python3
"""Wait for closed-loop eval shards, then consolidate and bucket failures."""

from __future__ import annotations

import argparse
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat()


def _count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("rb") as f:
        return sum(1 for _ in f)


def _session_alive(session: str) -> bool:
    return subprocess.run(
        ["tmux", "has-session", "-t", session],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    ).returncode == 0


def _append(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(text)


def _raw_out_name(num_shards: int) -> str:
    return f"closed_loop_val_unseen_full_{num_shards}shard"


def _session_prefix(ckpt_step: str, num_shards: int) -> str:
    if num_shards == 8:
        return f"hab_valunseen_{ckpt_step}"
    return f"hab_valunseen_{ckpt_step}_{num_shards}shard"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--ckpt-step", required=True)
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Optional explicit checkpoint path; defaults to output/<run-name>/checkpoint-<ckpt-step>.",
    )
    parser.add_argument("--ckpt-tag", default=None, help="Output tag under run-name; defaults to ckpt<ckpt-step>.")
    parser.add_argument("--session-prefix", default=None, help="tmux session prefix; defaults from ckpt-step/shards.")
    parser.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--expected", type=int, default=1839)
    parser.add_argument("--num-shards", type=int, default=8)
    parser.add_argument("--interval-sec", type=int, default=300)
    parser.add_argument("--timeout-sec", type=int, default=86400)
    args = parser.parse_args()
    if args.num_shards <= 0:
        raise ValueError("--num-shards must be positive")

    repo = Path(args.repo_root)
    ckpt_tag = args.ckpt_tag or f"ckpt{args.ckpt_step}"
    raw_out = repo / "outputs/eval/canary" / args.run_name / ckpt_tag / _raw_out_name(args.num_shards)
    final_out = repo / "outputs/eval/canary" / args.run_name / ckpt_tag / "closed_loop"
    checkpoint = args.checkpoint or f"output/{args.run_name}/checkpoint-{args.ckpt_step}"
    session_prefix = args.session_prefix or _session_prefix(args.ckpt_step, args.num_shards)
    log = final_out / "watcher.log"

    start = time.time()
    _append(log, f"watcher_start {_now()} expected={args.expected} shards={args.num_shards}\n")
    while True:
        counts = []
        alive = 0
        for shard in range(args.num_shards):
            counts.append(_count_lines(raw_out / f"shard_{shard}" / "result.json"))
            alive += int(_session_alive(f"{session_prefix}_s{shard}"))
        total = sum(counts)
        _append(log, f"{_now()} alive={alive} total={total} counts={counts}\n")
        if total >= args.expected and alive == 0:
            break
        if alive == 0 and total < args.expected:
            raise SystemExit(f"All shards stopped early: total={total}, counts={counts}")
        if time.time() - start > args.timeout_sec:
            raise SystemExit(f"Timed out: total={total}, alive={alive}, counts={counts}")
        time.sleep(max(10, args.interval_sec))

    subprocess.run(
        [
            ".venv/bin/python",
            "tools/eval/consolidate_closed_loop_8shard.py",
            "--raw-out",
            str(raw_out.relative_to(repo)),
            "--final-out",
            str(final_out.relative_to(repo)),
            "--checkpoint",
            checkpoint,
            "--expected",
            str(args.expected),
            "--num-shards",
            str(args.num_shards),
        ],
        cwd=repo,
        check=True,
        stdout=(final_out / "consolidate.log").open("w", encoding="utf-8"),
        stderr=subprocess.STDOUT,
    )
    subprocess.run(
        [
            ".venv/bin/python",
            "tools/eval/summarize_closed_loop_failure_buckets.py",
            str((final_out / "result.json").relative_to(repo)),
            "--out-dir",
            str(final_out.relative_to(repo)),
        ],
        cwd=repo,
        check=True,
        stdout=(final_out / "failure_buckets_run.log").open("w", encoding="utf-8"),
        stderr=subprocess.STDOUT,
    )
    _append(log, f"watcher_done {_now()}\n")


if __name__ == "__main__":
    main()
