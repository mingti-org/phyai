#!/usr/bin/env python3
"""Launch R2R val_unseen closed-loop eval in fixed tmux shards."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import socket
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from enactive.core.checkpoint.loading import resolve_prompt_path


HISTORICAL_HABITAT_EVAL_ENV = {
    "HABITAT_QUERY_SERVER_DURING_ORACLE": "0",
    "ENACTIVE_DAGGER_COLLECT": "0",
    "ENACTIVE_REDUCE_ACTION_HORIZON_STATS": "1",
    "ENACTIVE_SIM_CONTEXT_MIX": "none=1.0",
    "ENACTIVE_SIM_DISABLE_PAST_ACTIONS": "0",
    "ENACTIVE_SIM_HIGH_POLICY": "off",
    "ENACTIVE_SIM_HIGH_POLICY_SCHEDULER": "env_steps",
    "ENACTIVE_SIM_VISUAL_MEMORY_HISTORY_OVERRIDE": json.dumps({
        "sampling": {"mode": "arc_eqfar", "k": 2.5, "recent_m": 3.0,
                     "include_start": True, "include_current": True},
    }),
    "ENACTIVE_SIM_LOW_POLICY_MODE": "model",
    "ENACTIVE_SIM_PROGRESS_FORCE_MAX_ENDPOINT_DIST_M": "0.15",
    "ENACTIVE_SIM_PROGRESS_FORCE_SMALL_MOVEMENT_STEPS": "1",
    "ENACTIVE_SIM_PROGRESS_FORCE_STAGNATION_STEPS": "1",
    "ENACTIVE_SIM_PROGRESS_FORCE_STOP": "1",
    "ENACTIVE_SIM_PROGRESS_STOP_GATE": "1",
    "ENACTIVE_SIM_STOP_CONFIRM_STEPS": "2",
    "ENACTIVE_SIM_STOP_FALLBACK_ACTION": "1",
    "ENACTIVE_SIM_STOP_MAX_ENDPOINT_DIST_M": "0.25",
    "ENACTIVE_SIM_STOP_MIN_STEP": "12",
    "ENACTIVE_SIM_STOP_MODE": "raw",
    "ENACTIVE_SIM_VISUAL_HISTORY_ABLATION": "none",
}


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat()


def _parse_shard_ids(path: Path, *, expected_shards: int) -> dict[int, str]:
    if not path.exists():
        raise FileNotFoundError(path)
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    shards: dict[int, str] = {}
    i = 0
    while i < len(lines):
        header = lines[i]
        if not (header.startswith("[shard_") and header.endswith("]")):
            i += 1
            continue
        shard = int(header.removeprefix("[shard_").removesuffix("]"))
        if i + 1 >= len(lines):
            raise ValueError(f"Missing ids after {header} in {path}")
        shards[shard] = lines[i + 1]
        i += 2
    if len(shards) != expected_shards:
        raise ValueError(f"Expected {expected_shards} shards in {path}, got {sorted(shards)}")
    return shards


def _generate_round_robin(episodes: int = 1839, shards: int = 8) -> dict[int, str]:
    out: dict[int, list[str]] = {idx: [] for idx in range(shards)}
    for episode_id in range(1, episodes + 1):
        out[(episode_id - 1) % shards].append(str(episode_id))
    return {idx: ",".join(ids) for idx, ids in out.items()}


def _write_shard_ids(path: Path, shards: dict[int, str]) -> None:
    lines: list[str] = []
    for shard in sorted(shards):
        lines.append(f"[shard_{shard}]")
        lines.append(shards[shard])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _shell_join(parts: list[str]) -> str:
    return " ".join(shlex.quote(part) for part in parts)


def _raw_out_name(num_shards: int) -> str:
    return f"closed_loop_val_unseen_full_{num_shards}shard"


def _session_prefix(ckpt_step: str, num_shards: int) -> str:
    if num_shards == 8:
        return f"hab_valunseen_{ckpt_step}"
    return f"hab_valunseen_{ckpt_step}_{num_shards}shard"


def _parse_gpus(text: str) -> list[int]:
    gpus = [int(part.strip()) for part in text.split(",") if part.strip()]
    if not gpus:
        raise ValueError("--gpus must contain at least one GPU id")
    return gpus


def _resolve_prompt(checkpoint: Path, repo: Path, override: str | None) -> tuple[str, str]:
    if override:
        candidate = Path(override)
        resolved = candidate if candidate.is_absolute() else repo / candidate
        if not resolved.exists():
            raise FileNotFoundError(f"Prompt does not exist: {resolved}")
        return override, "cli:--prompt"

    checkpoint_abs = checkpoint if checkpoint.is_absolute() else repo / checkpoint
    previous_cwd = Path.cwd()
    try:
        os.chdir(repo)
        prompt, source = resolve_prompt_path(checkpoint_abs)
    finally:
        os.chdir(previous_cwd)

    candidate = Path(prompt)
    resolved = candidate if candidate.is_absolute() else repo / candidate
    if not resolved.exists():
        raise FileNotFoundError(f"Resolved prompt does not exist: {resolved} (source={source})")
    if candidate.is_absolute():
        return str(candidate), source
    return str(resolved.relative_to(repo)), source


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--ckpt-step", required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional explicit checkpoint path; defaults to output/<run-name>/checkpoint-<ckpt-step>.",
    )
    parser.add_argument("--ckpt-tag", default=None, help="Output tag under run-name; defaults to ckpt<ckpt-step>.")
    parser.add_argument("--session-prefix", default=None, help="tmux session prefix; defaults from ckpt-step/shards.")
    parser.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--source-shard-ids", type=Path, default=None)
    parser.add_argument(
        "--prompt",
        default=None,
        help="Optional prompt override; defaults to the checkpoint-local prompt contract.",
    )
    parser.add_argument("--habitat-python", default=os.environ.get("HABITAT_PYTHON", "python"))
    parser.add_argument("--base-port", type=int, default=9991)
    parser.add_argument("--episodes", type=int, default=1839)
    parser.add_argument("--num-shards", type=int, default=8)
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--save-snapshots", action="store_true")
    parser.add_argument("--replace-sessions", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.num_shards <= 0:
        raise ValueError("--num-shards must be positive")

    repo = Path(args.repo_root)
    gpus = _parse_gpus(args.gpus)
    checkpoint = args.checkpoint or Path("output") / args.run_name / f"checkpoint-{args.ckpt_step}"
    prompt, prompt_source = _resolve_prompt(checkpoint, repo, args.prompt)
    ckpt_tag = args.ckpt_tag or f"ckpt{args.ckpt_step}"
    final_out = Path("outputs/eval/canary") / args.run_name / ckpt_tag / "closed_loop"
    raw_out = Path("outputs/eval/canary") / args.run_name / ckpt_tag / _raw_out_name(args.num_shards)
    session_prefix = args.session_prefix or _session_prefix(args.ckpt_step, args.num_shards)

    shards = (
        _parse_shard_ids(args.source_shard_ids, expected_shards=args.num_shards)
        if args.source_shard_ids
        else _generate_round_robin(args.episodes, args.num_shards)
    )
    if args.dry_run:
        print(f"checkpoint={checkpoint}")
        print(f"prompt={prompt}")
        print(f"prompt_source={prompt_source}")
        print(f"final_out={final_out}")
        print(f"raw_out={raw_out}")
        print(f"sessions={[f'{session_prefix}_s{i}' for i in range(args.num_shards)]}")
        for key, value in HISTORICAL_HABITAT_EVAL_ENV.items():
            print(f"env.{key}={value}")
        return

    final_abs = repo / final_out
    raw_abs = repo / raw_out
    final_abs.mkdir(parents=True, exist_ok=True)
    raw_abs.mkdir(parents=True, exist_ok=True)
    (final_abs / "checkpoint_path.txt").write_text(f"{checkpoint}\n", encoding="utf-8")
    (raw_abs / "checkpoint_path.txt").write_text(f"{checkpoint}\n", encoding="utf-8")

    launch_info = "\n".join(
        [
            f"started_at={_now()}",
            f"host={socket.gethostname()}",
            f"checkpoint={checkpoint}",
            f"prompt={prompt}",
            f"prompt_source={prompt_source}",
            f"split=val_unseen episodes={args.episodes} shards={args.num_shards} native_success_distance=1.0",
            f"save_snapshots={int(args.save_snapshots)}",
            "execution=first-8 waypoint discrete",
            "init_look_down_steps=2",
            *[
                f"env.{key}={value}"
                for key, value in HISTORICAL_HABITAT_EVAL_ENV.items()
            ],
            "",
        ]
    )
    (raw_abs / "launch_info.txt").write_text(launch_info, encoding="utf-8")
    (final_abs / "launch_info.txt").write_text(launch_info + f"source_layout={raw_out}\n", encoding="utf-8")
    _write_shard_ids(final_abs / "shard_ids.txt", shards)
    _write_shard_ids(raw_abs / "shard_ids.txt", shards)

    session_lines: list[str] = []
    for shard in range(args.num_shards):
        ids = shards[shard]
        target = len([part for part in ids.split(",") if part.strip()])
        gpu = gpus[shard % len(gpus)]
        port = args.base_port + shard
        out = raw_out / f"shard_{shard}"
        out_abs = repo / out
        out_abs.mkdir(parents=True, exist_ok=True)
        (out_abs / "ids.txt").write_text(ids + "\n", encoding="utf-8")
        session = f"{session_prefix}_s{shard}"
        (out_abs / "launch_info.txt").write_text(
            f"target={target} port={port} gpu={gpu} session={session}\nids_file={out}/ids.txt\n",
            encoding="utf-8",
        )
        if args.replace_sessions:
            subprocess.run(["tmux", "kill-session", "-t", session], cwd=repo, check=False)
        cmd = (
            "cd "
            + shlex.quote(str(repo))
            + " && "
            + " ".join(
                [
                    f"ENACTIVE_SIM_SAVE_SNAPSHOTS={int(args.save_snapshots)}",
                    "HABITAT_EVAL_SPLIT=val_unseen",
                    "INIT_LOOK_DOWN_STEPS=2",
                    "SUCCESS_DISTANCE=1.0",
                    "MAX_STEPS=500",
                    *[
                        f"{key}={shlex.quote(value)}"
                        for key, value in HISTORICAL_HABITAT_EVAL_ENV.items()
                    ],
                ]
            )
            + " "
            + _shell_join(
                [
                    ".venv/bin/python",
                    "-m",
                    "cli",
                    "eval",
                    "habitat",
                    str(checkpoint),
                    "--prompt",
                    prompt,
                    "--out",
                    str(out),
                    "--port",
                    str(port),
                    "--gpu",
                    str(gpu),
                    "--target",
                    str(target),
                    "--ids",
                    ids,
                    "--habitat-python",
                    args.habitat_python,
                    *(["--save-snapshots"] if args.save_snapshots else []),
                ]
            )
            + f" > {shlex.quote(str(out / 'run.log'))} 2>&1"
        )
        subprocess.run(["tmux", "new-session", "-d", "-s", session, cmd], cwd=repo, check=True)
        session_lines.append(f"shard_{shard}: session={session} gpu={gpu} port={port} target={target}")

    status = "launched " + _now() + "\n" + "\n".join(session_lines) + "\n"
    for path in [final_abs / "status.txt", raw_abs / "status.txt"]:
        with path.open("a", encoding="utf-8") as f:
            f.write(status)
    (final_abs / "shards_launch_info.txt").write_text(status, encoding="utf-8")
    (raw_abs / "shards_launch_info.txt").write_text(status, encoding="utf-8")
    print(status, end="")


if __name__ == "__main__":
    main()
