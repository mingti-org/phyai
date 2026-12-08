#!/usr/bin/env python3
"""Prepare a full sharded trajectory config for datasets/upload.

The tool scans upload LeRobot v2.1 datasets, fills missing meta/modality.json
files, and emits a YAML that uses every compatible 7D pose dataset.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import yaml


DEFAULT_INSTRUCTION = "Explore the environment autonomously without a specified target."
DEFAULT_INSTRUCTION_DATASET_NAMES = {
    "aria-navigation-rot90-session",
    "recon",
    "sacson",
    "sekai-walking-hq",
    "tartan_drive",
}
FIXED_STEP_DATASET_HINTS = (
    "/VLN-CE-",
    "/goat-bench/",
    "/habitat-web/",
    "/ovon-habitat-lerobot-dataset",
)
GENERIC_GOAL_INSTRUCTIONS = {
    "navigate goal",
    "navigate to goal",
    "navigate to the goal",
    "go goal",
    "go to goal",
    "go to the goal",
    "move to goal",
    "move to the goal",
    "reach goal",
    "reach the goal",
}


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _iter_dataset_roots(upload_root: Path) -> list[Path]:
    return sorted(path.parent.parent for path in upload_root.glob("**/meta/info.json"))


def _is_compatible(info: dict[str, Any]) -> bool:
    features = info.get("features") or {}
    state = features.get("observation.state") or {}
    action = features.get("action") or {}
    video_front = features.get("video.front") or {}
    return (
        state.get("dtype") == "float32"
        and list(state.get("shape") or []) == [7]
        and action.get("dtype") == "float32"
        and list(action.get("shape") or []) == [7]
        and video_front.get("dtype") == "video"
    )


def _task_strings(dataset_root: Path) -> list[str]:
    tasks_path = dataset_root / "meta" / "tasks.jsonl"
    if not tasks_path.exists():
        return []
    result = []
    with tasks_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            result.append(str(row.get("task") or ""))
    return result


def _normalize_instruction(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def _uses_default_instruction(dataset_root: Path, tasks: list[str]) -> tuple[bool, str]:
    nonempty = [task.strip() for task in tasks if task.strip()]
    if not nonempty:
        return True, "empty"
    if dataset_root.name in DEFAULT_INSTRUCTION_DATASET_NAMES:
        return True, f"dataset:{dataset_root.name}"
    normalized = {_normalize_instruction(task) for task in nonempty}
    if normalized and normalized <= GENERIC_GOAL_INSTRUCTIONS:
        return True, "generic_goal"
    return False, ""


def _total_frames(dataset_root: Path, info: dict[str, Any]) -> int:
    episodes_path = dataset_root / "meta" / "episodes.jsonl"
    total = 0
    if episodes_path.exists():
        with episodes_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("length") is not None:
                    total += int(row["length"])
        if total > 0:
            return total
    return int(info.get("total_frames") or 0)


def _is_fixed_step_dataset(dataset_root: Path) -> bool:
    path_text = "/" + dataset_root.as_posix()
    return any(hint in path_text for hint in FIXED_STEP_DATASET_HINTS)


def _adapter_name(*, fixed_step: bool) -> str:
    return "habitat_discrete_pose" if fixed_step else "continuous_pose"


def _modality_payload(info: dict[str, Any]) -> dict[str, Any]:
    features = info.get("features") or {}
    videos = {}
    for key in sorted(features):
        feat = features[key] or {}
        if feat.get("dtype") != "video" or not key.startswith("video."):
            continue
        name = key.split(".", 1)[1]
        videos[name] = {"original_key": key}
    if "front" not in videos and "video.front" in features:
        videos["front"] = {"original_key": "video.front"}

    return {
        "state": {
            "drone": {
                "start": 0,
                "end": 7,
            }
        },
        "action": {
            "state": {
                "start": 0,
                "end": 7,
                "absolute": True,
            }
        },
        "video": videos,
        "annotation": {
            "human.action.task_description": {},
        },
        "extra": [
            "extra.cot",
            "extra.cot2",
            "extra.cot_summary",
        ],
    }


def _write_modality(dataset_root: Path, info: dict[str, Any], overwrite: bool) -> bool:
    path = dataset_root / "meta" / "modality.json"
    if path.exists() and not overwrite:
        return False
    path.write_text(
        json.dumps(_modality_payload(info), indent=4, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upload-root", type=Path, default=Path("datasets/upload"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("scripts/configs/data/enactive__upload_all_pose_canonical__h16.yaml"),
    )
    parser.add_argument("--action-horizon", type=int, default=16)
    parser.add_argument("--key-action-horizon", type=int, default=8)
    parser.add_argument("--target-path-length-m", type=float, default=1.5)
    parser.add_argument("--overwrite-modality", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    upload_root = args.upload_root
    entries = []
    written_modality = 0
    skipped = []
    default_instruction_reasons: dict[str, int] = {}
    total_frames = 0

    for dataset_root in _iter_dataset_roots(upload_root):
        info = _load_json(dataset_root / "meta" / "info.json")
        if not _is_compatible(info):
            skipped.append(str(dataset_root))
            continue
        if _write_modality(dataset_root, info, overwrite=bool(args.overwrite_modality)):
            written_modality += 1
        tasks = _task_strings(dataset_root)
        use_default_instruction, default_reason = _uses_default_instruction(dataset_root, tasks)
        if use_default_instruction:
            default_instruction_reasons[default_reason] = (
                default_instruction_reasons.get(default_reason, 0) + 1
            )
        frame_count = _total_frames(dataset_root, info)
        total_frames += frame_count
        entries.append(
            {
                "adapter": _adapter_name(
                    fixed_step=_is_fixed_step_dataset(dataset_root),
                ),
                "path": "./" + dataset_root.as_posix(),
            }
        )
        if _is_fixed_step_dataset(dataset_root):
            entries[-1]["key_action_horizon"] = int(args.key_action_horizon)
        if use_default_instruction:
            entries[-1]["default_instruction"] = DEFAULT_INSTRUCTION

    config = {
        "action_horizon": int(args.action_horizon),
        # Trajectory alignment: <0 off, 0 auto, >0 align 16-horizon to that length.
        "traj_align_length_m": float(args.target_path_length_m),
        "group_by_length": True,
        "length_group_bucket_count": 32,
        "datasets": entries,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=False),
        encoding="utf-8",
    )

    print(f"compatible_datasets={len(entries)}")
    print(f"total_frames={total_frames}")
    print(f"default_instruction_datasets={sum(default_instruction_reasons.values())}")
    for reason, count in sorted(default_instruction_reasons.items()):
        print(f"default_instruction_reason[{reason}]={count}")
    print(f"modality_written={written_modality}")
    print(f"skipped_datasets={len(skipped)}")
    print(f"output={args.output}")
    if skipped:
        print("skipped:")
        for item in skipped:
            print(f"  {item}")


if __name__ == "__main__":
    main()
