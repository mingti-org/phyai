#!/usr/bin/env python3
"""Declarative custom SpaceSim episode builder and manifest exporter (tools-only, zero core edits).

Reads a YAML/JSON scenario suite describing desired floating objects, spawn positions/regions,
custom prompts, linear/angular initial velocities, and graspability verification level
(``scripted`` or ``preflight``). Invokes SpaceSim's ``server/tools/policy/create_custom_episode.py``
on the SpaceSim host (or locally) to build & physically verify each episode, then writes a
6-column TSV manifest directly consumable by ``evals/run_spacesim_parallel.py``.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import yaml

CUSTOM_ID_RE = re.compile(r"^episode-custom-[A-Za-z0-9_-]+$")
VALID_ARMS = {"left", "right"}
VALID_VERIFY = {"preflight", "scripted"}


def load_suite(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    text = path.read_text(encoding="utf-8")
    raw = (
        yaml.safe_load(text)
        if path.suffix.lower() in {".yaml", ".yml"}
        else json.loads(text)
    )
    if isinstance(raw, list):
        return {}, list(raw)
    if isinstance(raw, dict) and isinstance(raw.get("episodes"), list):
        defaults = dict(raw.get("defaults") or {})
        return defaults, list(raw["episodes"])
    raise ValueError(f"Expected list or {{defaults, episodes}} mapping in {path}")


def normalize_episode_spec(
    raw: dict[str, Any], defaults: dict[str, Any]
) -> dict[str, Any]:
    merged = {**defaults, **raw}
    episode_id = str(merged.get("episode_id") or "").strip()
    if not CUSTOM_ID_RE.fullmatch(episode_id):
        raise ValueError(
            f"episode_id must match '^episode-custom-[A-Za-z0-9_-]+$' (protects recorded datasets), got {episode_id!r}"
        )

    arm_sequence = [
        str(a).strip().lower() for a in (merged.get("arm_sequence") or ["left"])
    ]
    if (
        not 1 <= len(arm_sequence) <= 2
        or len(set(arm_sequence)) != len(arm_sequence)
        or any(a not in VALID_ARMS for a in arm_sequence)
    ):
        raise ValueError(f"{episode_id}: invalid arm_sequence {arm_sequence!r}")

    verify = str(merged.get("verify") or "scripted").strip().lower()
    if verify not in VALID_VERIFY:
        raise ValueError(
            f"{episode_id}: verify must be one of {sorted(VALID_VERIFY)}, got {verify!r}"
        )

    is_dual = len(arm_sequence) == 2
    max_steps = (
        int(merged["max_steps"])
        if merged.get("max_steps") is not None
        else (6000 if is_dual else 4000)
    )
    budget_s = (
        int(merged["budget_s"])
        if merged.get("budget_s") is not None
        else (900 if is_dual else 720)
    )
    mode = str(merged.get("mode") or ("-".join(arm_sequence))).strip()

    # Build clean SpaceSim generator payload (strip runner-only keys).
    spacesim_spec: dict[str, Any] = {
        "episode_id": episode_id,
        "arm_sequence": arm_sequence,
        "verify": verify,
        "seed": int(merged.get("seed", 42)),
        "max_attempts": int(merged.get("max_attempts", 12)),
        "randomize_orbit_phase": bool(merged.get("randomize_orbit_phase", False)),
        "reviewed_objects": bool(merged.get("reviewed_objects", False)),
    }
    for key in (
        "left_task",
        "right_task",
        "left_spawn",
        "right_spawn",
        "left_position_m",
        "right_position_m",
        "position_jitter_m",
        "color_choices",
        "orientation_rpy_offset_deg",
        "velocities",
        "left_velocity",
        "right_velocity",
        "drift_horizon_s",
        "strict_drift",
        "verify_with_velocity",
        "verify_max_sim_seconds",
        "orbit",
        "instruction",
    ):
        if key in merged and merged[key] is not None:
            spacesim_spec[key] = merged[key]

    return {
        "episode_id": episode_id,
        "mode": mode,
        "max_steps": max_steps,
        "budget_s": budget_s,
        "instruction": str(merged.get("instruction") or "").strip(),
        "spacesim_spec": spacesim_spec,
    }


def write_manifest(
    entries: list[dict[str, Any]],
    out_path: Path,
    *,
    generated: dict[str, dict[str, Any]] | None = None,
) -> Path:
    lines: list[str] = []
    for idx, item in enumerate(entries, start=1):
        ep_id = item["episode_id"]
        instruction = item["instruction"]
        if not instruction and generated and ep_id in generated:
            instruction = str(generated[ep_id].get("instruction") or "").strip()
        cols = [
            f"{idx:02d}",
            item["mode"],
            str(item["max_steps"]),
            str(item["budget_s"]),
            ep_id,
        ]
        if instruction:
            cols.append(instruction)
        lines.append("\t".join(cols))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def build_remote_command(
    *,
    ssh_host: str,
    spacesim_root: str,
    spacesim_python: str,
    episodes_root: str,
    batch_id: str,
    overwrite: bool,
    list_tasks: bool = False,
) -> list[str]:
    script = f"{spacesim_root}/tools/ops/create_custom_episode.py"
    remote_parts = [
        f"cd {spacesim_root} && XDG_CACHE_HOME=${{XDG_CACHE_HOME:-$HOME/.cache/spacesim}} OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src",
        spacesim_python,
        script,
    ]
    if list_tasks:
        remote_parts.append("--list-tasks")
    else:
        remote_parts.extend(
            [
                "--spec",
                "/dev/stdin",
                "--episodes-root",
                episodes_root,
                "--batch-id",
                batch_id,
            ]
        )
        if overwrite:
            remote_parts.append("--overwrite")
    remote_cmd = " ".join(remote_parts)
    if ssh_host in ("", "local"):
        return ["bash", "-lc", remote_cmd]
    return ["ssh", "-o", "BatchMode=yes", ssh_host, remote_cmd]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite", type=Path, help="YAML or JSON custom episode suite file"
    )
    parser.add_argument(
        "--out-manifest", type=Path, help="Output 6-column TSV manifest path"
    )
    parser.add_argument(
        "--out-report",
        type=Path,
        help="Optional JSON report path from SpaceSim generator",
    )
    parser.add_argument(
        "--ssh",
        default=os.environ.get("SPACESIM_SSH", "local"),
        help="SSH host for SpaceSim ('local' for local execution)",
    )
    parser.add_argument(
        "--spacesim-root", default=os.environ.get("SPACESIM_ROOT", "/path/to/SpaceSim")
    )
    parser.add_argument(
        "--spacesim-python", default=os.environ.get("SPACESIM_PYTHON", "python3")
    )
    parser.add_argument(
        "--episodes-root",
        default=os.environ.get("SPACESIM_EPISODES_ROOT", "/path/to/spacesim-episodes"),
    )
    parser.add_argument("--batch-id", default="custom-scenarios")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing episode-custom-* definitions",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Only validate suite locally and export manifest",
    )
    parser.add_argument(
        "--list-tasks",
        action="store_true",
        help="List available SpaceSim FLOATING_TASKS object keys",
    )
    args = parser.parse_args(argv)

    if args.list_tasks:
        cmd = build_remote_command(
            ssh_host=args.ssh,
            spacesim_root=args.spacesim_root,
            spacesim_python=args.spacesim_python,
            episodes_root=args.episodes_root,
            batch_id=args.batch_id,
            overwrite=False,
            list_tasks=True,
        )
        return subprocess.run(cmd, check=False).returncode

    if not args.suite:
        parser.error("--suite is required unless --list-tasks is set")

    defaults, raw_episodes = load_suite(args.suite)
    entries = [normalize_episode_spec(ep, defaults) for ep in raw_episodes]
    seen: set[str] = set()
    for e in entries:
        if e["episode_id"] in seen:
            raise ValueError(f"Duplicate episode_id in suite: {e['episode_id']}")
        seen.add(e["episode_id"])

    generated_by_id: dict[str, dict[str, Any]] = {}
    if not args.validate_only:
        payload = json.dumps(
            {"episodes": [e["spacesim_spec"] for e in entries]}, ensure_ascii=False
        )
        cmd = build_remote_command(
            ssh_host=args.ssh,
            spacesim_root=args.spacesim_root,
            spacesim_python=args.spacesim_python,
            episodes_root=args.episodes_root,
            batch_id=args.batch_id,
            overwrite=args.overwrite,
        )
        proc = subprocess.run(
            cmd, input=payload, text=True, capture_output=True, check=False
        )
        if proc.returncode != 0:
            sys.stderr.write(proc.stdout)
            sys.stderr.write(proc.stderr)
            return proc.returncode
        # SpaceSim may print JSON progress lines before the final summary JSON object.
        out_text = proc.stdout.strip()
        start = out_text.rfind('\n{\n  "ok":')
        if start == -1:
            start = out_text.find('{"ok":')
        report_json = json.loads(out_text[start:].strip() if start != -1 else out_text)
        if args.out_report:
            args.out_report.parent.mkdir(parents=True, exist_ok=True)
            args.out_report.write_text(
                json.dumps(report_json, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        for row in report_json.get("episodes", []):
            generated_by_id[row["episode_id"]] = row
            inst = row["instances"][0] if row.get("instances") else {}
            sc = row.get("scripted") or {}
            sc_txt = (
                f"scripted={sc.get('result')}({sc.get('simulated_seconds')}s)"
                if sc
                else f"verify={row.get('verify_mode')}"
            )
            print(
                f"OK  {row['episode_id']} | seed={row['seed']} | {sc_txt} | "
                f"pos={inst.get('position_body_m')} vel={inst.get('linear_velocity_body_m_s')} "
                f"omega={inst.get('angular_velocity_body_rad_s')}"
            )
            for w in row.get("drift_warnings") or []:
                print(f"    WARN: {w}")

    if args.out_manifest:
        write_manifest(entries, args.out_manifest, generated=generated_by_id)
        print(f"Wrote manifest ({len(entries)} episodes): {args.out_manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
