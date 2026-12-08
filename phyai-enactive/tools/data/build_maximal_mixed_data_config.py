#!/usr/bin/env python3
"""Build the maximal mixed h16 training data config."""

from __future__ import annotations

import argparse
import json
import os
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
CURRENT_VLN_CE_ROOT_HINTS = (
    "/125cm_0deg/",
    "/125cm_30deg/",
    "/125cm_45deg/",
    "/60cm_15deg/",
    "/60cm_30deg/",
)
TRACKING_TEST_ROOT_HINT = "/datasets/upload/tracking/test/"


def _default_understander_multiview() -> dict[str, Any]:
    return {
        "view_keys": {
            "front": "video.front",
            "left": "video.left",
            "right": "video.right",
            "rear": "video.rear",
        },
        "view_order": ["front", "left", "right", "rear"],
        "missing_view_strategy": "omit",
    }


def _load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _is_compatible_lerobot_pose(info: dict[str, Any]) -> bool:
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


def _has_extra_key(dataset_root: Path, key: str) -> bool:
    modality_path = dataset_root / "meta" / "modality.json"
    if not modality_path.exists():
        return False
    try:
        modality = _load_json(modality_path)
    except json.JSONDecodeError:
        return False
    extra = modality.get("extra") if isinstance(modality, dict) else None
    return isinstance(extra, list) and key in extra


def _is_fixed_step_dataset(dataset_root: Path) -> bool:
    path_text = "/" + dataset_root.as_posix()
    return any(hint in path_text for hint in FIXED_STEP_DATASET_HINTS)


def _is_current_vln_ce_source(dataset_root: Path) -> bool:
    path_text = "/" + dataset_root.as_posix()
    return any(hint in path_text for hint in CURRENT_VLN_CE_ROOT_HINTS)


def _sharded_trajectory_entry(
    dataset_root: Path,
    *,
    adapter: str,
    top_cot_source_key: str,
    default_instruction: bool = False,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "adapter": adapter,
        "path": "./" + dataset_root.as_posix(),
    }
    if adapter in {"habitat_discrete_pose", "point_goal_pose"}:
        entry["key_action_horizon"] = 8
    if default_instruction:
        entry["default_instruction"] = DEFAULT_INSTRUCTION
    if top_cot_source_key and not _has_extra_key(dataset_root, top_cot_source_key):
        entry["cot_source_key"] = "extra.cot"
    return entry


def _iter_lerobot_roots(root: Path) -> list[Path]:
    roots: set[Path] = set()
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        if Path(dirpath).name == "meta" and "info.json" in filenames:
            roots.add(Path(dirpath).parent)
            dirnames.clear()
    return sorted(roots)


def _upload_entries(upload_root: Path, top_cot_source_key: str) -> tuple[list[dict[str, Any]], list[str]]:
    entries = []
    skipped = []
    for dataset_root in _iter_lerobot_roots(upload_root):
        if TRACKING_TEST_ROOT_HINT in "/" + dataset_root.as_posix():
            continue
        info_path = dataset_root / "meta" / "info.json"
        info = _load_json(info_path)
        if not _is_compatible_lerobot_pose(info):
            skipped.append(str(dataset_root))
            continue
        fixed_step = _is_fixed_step_dataset(dataset_root)
        adapter = "habitat_discrete_pose" if fixed_step else "continuous_pose"
        entries.append(
            _sharded_trajectory_entry(
                dataset_root,
                adapter=adapter,
                top_cot_source_key=top_cot_source_key,
                default_instruction=dataset_root.name in DEFAULT_INSTRUCTION_DATASET_NAMES,
            )
        )
    return entries, skipped


def _dataengine_entries(dataengine_roots: list[Path], top_cot_source_key: str) -> list[dict[str, Any]]:
    entries = []
    for root in dataengine_roots:
        dataset_roots = [root] if (root / "meta" / "info.json").is_file() else _iter_lerobot_roots(root)
        for dataset_root in dataset_roots:
            entries.append(
                _sharded_trajectory_entry(
                    dataset_root,
                    adapter="point_goal_pose",
                    top_cot_source_key=top_cot_source_key,
                )
            )
    return entries


def _astar_m7n_entries(astar_root: Path, top_cot_source_key: str) -> list[dict[str, Any]]:
    return [
        _sharded_trajectory_entry(
            astar_root / "vln",
            adapter="point_goal_pose",
            top_cot_source_key=top_cot_source_key,
        ),
        _sharded_trajectory_entry(
            astar_root / "objectnav",
            adapter="continuous_pose",
            top_cot_source_key=top_cot_source_key,
        ),
        _sharded_trajectory_entry(
            astar_root / "vln",
            adapter="continuous_pose",
            top_cot_source_key=top_cot_source_key,
        ),
    ]


def _realworld_entries(realworld_root: Path, top_cot_source_key: str) -> list[dict[str, Any]]:
    return [
        _sharded_trajectory_entry(
            realworld_root,
            adapter="continuous_pose",
            top_cot_source_key=top_cot_source_key,
        )
    ]


def _n1_entries(exp_all_root: Path) -> list[dict[str, Any]]:
    entries = []
    for dataset_root in sorted(path for path in exp_all_root.iterdir() if path.is_dir()):
        entries.append(
            {
                "adapter": "enactive_n1",
                "path": "./" + dataset_root.as_posix(),
            }
        )
    return entries


def _group_summary(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, dict[str, Any]] = {}
    for entry in entries:
        adapter = str(entry["adapter"])
        path = str(entry["path"])
        if adapter == "vqa_jsonl":
            group = "VQA"
        elif adapter == "enactive_n1":
            group = "InternData-N1/exp_all"
        elif "/datasets/DataEngine/astarM7_n/" in path:
            group = "Astar M7n"
        elif "/datasets/DataEngine/" in path:
            group = "DataEngine PointNav"
        elif "/datasets/realworld_upload_datasets/" in path:
            group = "realworld_upload"
        elif "/datasets/upload/tracking/train" in path:
            group = "tracking/train"
        elif "/datasets/upload/" in path:
            if any(hint in path for hint in CURRENT_VLN_CE_ROOT_HINTS) or "/ovon-habitat-lerobot-dataset" in path:
                group = "current_upload_vln_ovon"
            elif adapter == "continuous_pose":
                group = "upload_continuous"
            else:
                group = "upload_habitat_extra"
        else:
            group = adapter
        stats = groups.setdefault(group, {"group": group, "datasets": 0})
        stats["datasets"] += 1
    return sorted(groups.values(), key=lambda item: item["group"])


def _format_summary_lines(summary: list[dict[str, Any]]) -> list[str]:
    lines = [
        "# Maximal mixed h16 config generated by tools/data/build_maximal_mixed_data_config.py.",
        "# It carries the base Data config's action horizon and trajectory alignment,",
        "# then adds the requested roots. Select visual history in the Model config.",
        "# Every enabled source is traversed exhaustively once per global epoch.",
        "#",
        "# | group | datasets |",
        "# |-------|---------:|",
    ]
    for item in summary:
        lines.append(f"# | {item['group']} | {int(item['datasets'])} |")
    lines.extend(
        [
            f"# | total | {sum(int(item['datasets']) for item in summary)} |",
            "#",
        ]
    )
    return lines


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-config",
        type=Path,
        default=Path("scripts/configs/data/enactive__upload_all_vln_ce+ovon_cot2__h16.yaml"),
    )
    parser.add_argument("--upload-root", type=Path, default=Path("datasets/upload"))
    parser.add_argument("--n1-root", type=Path, default=Path("datasets/InternData-N1/exp_all"))
    parser.add_argument(
        "--dataengine-root",
        type=Path,
        action="append",
        default=[
            Path("datasets/DataEngine/sample6.09"),
            Path("datasets/DataEngine/filtered6.14_fps30_480x640"),
            Path("datasets/DataEngine/filtered6.14_fps10_480x640"),
            Path("datasets/DataEngine/converted5.29/unreal_saved_4cam"),
        ],
    )
    parser.add_argument(
        "--astar-m7n-root",
        type=Path,
        default=Path("datasets/DataEngine/astarM7_n"),
    )
    parser.add_argument(
        "--realworld-root",
        type=Path,
        default=Path("datasets/realworld_upload_datasets/go2-realworld"),
    )
    parser.add_argument("--vqa-root", type=Path, default=Path("datasets/VQA/processed"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("scripts/configs/data/mixed__maximal_upload_n1_dataengine_realworld_vqa_cot2__h16.yaml"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base = _load_yaml(args.base_config)
    top_cot_source_key = str(base.get("cot_source_key", "extra.cot"))

    upload_entries, skipped_upload = _upload_entries(args.upload_root, top_cot_source_key)
    dataengine_entries = _dataengine_entries(args.dataengine_root, top_cot_source_key)
    astar_entries = _astar_m7n_entries(args.astar_m7n_root, top_cot_source_key)
    n1_entries = _n1_entries(args.n1_root)
    realworld_entries = _realworld_entries(args.realworld_root, top_cot_source_key)

    sharded_entries = [*upload_entries, *dataengine_entries, *astar_entries, *realworld_entries]
    entries = [*sharded_entries, *n1_entries]
    entries.sort(key=lambda item: (str(item["adapter"]), str(item["path"])))
    entries.append(
        {
            "adapter": "vqa_jsonl",
            "path": "./" + args.vqa_root.as_posix(),
            "include": ["**/*.json", "**/*.jsonl"],
        }
    )

    sharded_options: dict[str, Any] = {}
    if sharded_entries:
        if any("cot_source_key" not in entry for entry in sharded_entries):
            sharded_options["cot_source_key"] = top_cot_source_key
        group_by_length = bool(base.get("group_by_length", True))
        sharded_options["group_by_length"] = group_by_length
        if group_by_length:
            sharded_options["length_group_bucket_count"] = int(base.get("length_group_bucket_count", 32))
        sharded_options["batch_mixing"] = base.get("batch_mixing", True)

    cfg: dict[str, Any] = {
        "action_horizon": int(base.get("action_horizon", 16)),
        "understander_image_resolution": 480,
        "understander_multiview": base.get("understander_multiview") or _default_understander_multiview(),
        "traj_align_length_m": float(base.get("traj_align_length_m", 1.5)),
        **sharded_options,
        "vqa": {
            "image_roots": ["./datasets/VQA"],
            "index_cache_dir": "./output/cache/vqa_dataset",
            "max_images": 10,
            # Several broad VQA manifests reference optional image corpora that
            # are not always present on local training machines. Keep LM-only
            # samples usable by falling back to black image placeholders.
            "allow_missing_images": True,
        },
        "datasets": entries,
    }

    summary = _group_summary(entries)
    text = "\n".join(_format_summary_lines(summary)) + "\n" + yaml.safe_dump(
        cfg,
        sort_keys=False,
        allow_unicode=False,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")

    print(f"output={args.output}")
    print(f"datasets={len(entries)}")
    print(f"skipped_upload={len(skipped_upload)}")
    for item in summary:
        print(f"group[{item['group']}].datasets={item['datasets']}")
    if skipped_upload:
        print("skipped_upload_paths:")
        for path in skipped_upload:
            print(f"  {path}")


if __name__ == "__main__":
    main()
