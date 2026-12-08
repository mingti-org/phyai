#!/usr/bin/env python3
"""Curate a compact elite sharded trajectory subset from large navigation corpora.

The tool is intentionally offline and materializes standard LeRobot/Enactive
dataset roots. Large parquet/video/image payloads are symlinked; selected
metadata is rewritten so the output can be used by the existing
``sharded trajectory`` execution without changing the trainer.

Default policy:
- exclude DataEngine, VQA, and non-sharded trajectory sources;
- require enactive-compatible 7D pose/action schema;
- score episodes by trajectory richness, instruction diversity, view diversity,
  and optional old-run loss priors;
- select roughly 200h at 10 FPS by quota;
- write report files in dry-run; only ``--apply`` creates datasets/configs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE_CONFIG = Path(
    "scripts/configs/data/mixed__maximal_upload_n1_dataengine_realworld_vqa_cot2__h16.yaml"
)
DEFAULT_OUTPUT_ROOT = Path("datasets/curated/elite200h_enactive")
DEFAULT_OUTPUT_CONFIG = Path("scripts/configs/data/mixed__curated_elite200h_enactive__h16.yaml")
DEFAULT_REPORT_DIR = Path("outputs/data_generation/data_curation/elite200h_enactive")
DEFAULT_OLD_DIAGNOSTICS_DIR = Path(
    "output/enactive_ovon_h16_mix_b10_discrete_task_adaptive_sys2_from69000_20260617/training_diagnostics"
)

CURRENT_VLN_CE_ROOT_HINTS = (
    "/125cm_0deg/",
    "/125cm_30deg/",
    "/125cm_45deg/",
    "/60cm_15deg/",
    "/60cm_30deg/",
)
DEFAULT_GROUP_HOURS = {
    "current_upload_vln_ovon": 75.0,
    "upload_habitat_extra": 100.0,
    "upload_continuous": 24.0,
    "realworld_upload": 1.0,
}
CURRENT_SOURCE_RATIOS = {
    "VLN-CE-r2r": 0.12,
    "VLN-CE-rxr": 0.28,
    "VLN-CE-scalevln": 0.34,
    "ovon-habitat-lerobot-dataset": 0.26,
}
DEFAULT_INSTRUCTION_DATASET_NAMES = {
    "aria-navigation-rot90-session",
    "recon",
    "sacson",
    "sekai-walking-hq",
    "tartan_drive",
}
DEFAULT_INSTRUCTION = "Explore the environment autonomously without a specified target."
STATIC_META_COPY = (
    "modality.json",
    "relative_pose.json",
    "post_transform_action_stats.json",
    "post_transform_action_stats.json.lock",
)
META_JSONL_FILTER_BY_EPISODE = (
    "episodes.jsonl",
    "episodes_stats.jsonl",
    "episodes_extras.jsonl",
)
SPATIAL_KEYWORDS = {
    "left",
    "right",
    "straight",
    "forward",
    "back",
    "behind",
    "around",
    "turn",
    "stairs",
    "stair",
    "hall",
    "hallway",
    "door",
    "doorway",
    "room",
    "kitchen",
    "bathroom",
    "bedroom",
    "living",
    "office",
    "table",
    "desk",
    "cabinet",
    "chair",
    "sofa",
    "bed",
    "piano",
    "sink",
    "fridge",
    "shelf",
    "shelves",
    "object",
    "goal",
    "stop",
}
STOPWORDS = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "to",
    "of",
    "in",
    "on",
    "at",
    "by",
    "for",
    "with",
    "then",
    "you",
    "your",
    "into",
    "past",
    "toward",
    "towards",
    "navigate",
    "move",
    "walk",
    "go",
    "take",
    "continue",
}


@dataclass
class DatasetEntry:
    index: int
    source_path: str
    adapter: str
    dataset_type: str
    group: str
    source_family: str
    rel_output_path: str
    cot_source_key: str | None
    default_instruction: str | None
    key_action_horizon: int | None
    fps: float
    total_frames: int
    total_episodes: int
    view_keys: list[str]
    original_entry: dict[str, Any] = field(default_factory=dict)


@dataclass
class DatasetSkip:
    path: str
    kind: str
    reason: str
    entry: dict[str, Any] = field(default_factory=dict)


@dataclass
class EpisodeCandidate:
    dataset_index: int
    dataset_path: str
    dataset_type: str
    group: str
    source_family: str
    rel_output_path: str
    episode_index: int
    length: int
    fps: float
    task_indices: list[int]
    instruction: str
    instruction_signature: str
    visual_bucket: str
    view_count: int
    view_keys: list[str]
    path_len_m: float
    net_disp_m: float
    total_turn_deg: float
    turn_gt5_frac: float
    turn_gt15_frac: float
    left_turn_frac: float
    right_turn_frac: float
    static_frac: float
    max_step_m: float
    vertical_span_m: float
    word_count: int
    spatial_keyword_count: int
    subtask_count: int
    motion_bucket: str
    quality_keep: bool
    quality_reasons: list[str]
    source_loss_prior: float = 0.0
    episode_loss_prior: float = 0.0
    score: float = 0.0

    @property
    def budget_frames(self) -> int:
        return int(self.length)


@dataclass
class LossPriors:
    source_mean: dict[str, float] = field(default_factory=dict)
    source_p90: dict[str, float] = field(default_factory=dict)
    episode_max: dict[str, float] = field(default_factory=dict)


def _repo_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _display_path(path: Path) -> str:
    p = Path(path)
    if not p.is_absolute():
        return str(p)
    try:
        return str(p.relative_to(PROJECT_ROOT))
    except Exception:
        pass
    try:
        return str(p.resolve().relative_to(PROJECT_ROOT.resolve()))
    except Exception:
        return str(p)


def _config_path(path: Path) -> str:
    display = _display_path(path)
    return display if Path(display).is_absolute() else "./" + display


def _normalize_config_path(value: str) -> Path:
    text = str(value)
    if text.startswith("./"):
        text = text[2:]
    return _repo_path(text)


def _path_key(path: str | Path) -> str:
    text = str(path)
    if text.startswith("./"):
        text = text[2:]
    try:
        p = Path(text)
        if p.is_absolute():
            text = str(p.resolve().relative_to(PROJECT_ROOT.resolve()))
    except Exception:
        pass
    return text.strip("/")


def _stable_float(*parts: Any) -> float:
    h = hashlib.sha1("||".join(str(p) for p in parts).encode("utf-8")).hexdigest()
    return int(h[:12], 16) / float(16**12)


def _safe_rel_component(text: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_.+-]+", "_", text.strip())
    return text.strip("_") or "dataset"


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _read_jsonl_lenient(path: Path) -> tuple[list[dict[str, Any]], int]:
    if not path.exists():
        return [], 0
    rows: list[dict[str, Any]] = []
    skipped = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                skipped += 1
    return rows, skipped


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _copy_or_link(src: Path, dst: Path, *, symlink: bool = True) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    if symlink:
        dst.symlink_to(src.resolve())
    else:
        shutil.copy2(src, dst)


def _maybe_number(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)) and math.isfinite(float(value)):
        return int(value)
    if hasattr(value, "tolist"):
        return _maybe_number(value.tolist())
    if isinstance(value, (list, tuple)):
        if not value:
            return None
        return _maybe_number(value[0])
    try:
        return int(value)
    except Exception:
        return None


def _quat_to_yaw_deg(quat_xyzw: np.ndarray) -> np.ndarray:
    x, y, z, w = quat_xyzw[:, 0], quat_xyzw[:, 1], quat_xyzw[:, 2], quat_xyzw[:, 3]
    return np.degrees(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _wrap_deg(values: np.ndarray) -> np.ndarray:
    return (values + 180.0) % 360.0 - 180.0


def _clean_instruction(value: Any) -> tuple[str, int]:
    if isinstance(value, list):
        value = value[0] if value else ""
    if value is None:
        return "", 0
    text = str(value).strip()
    if text and text[0] in "{[":
        try:
            payload = json.loads(text)
        except Exception:
            payload = None
        if isinstance(payload, dict):
            task = payload.get("task")
            subtasks = payload.get("sub_tasks")
            subtask_count = len(subtasks) if isinstance(subtasks, list) else 0
            if isinstance(task, str) and task.strip():
                return task.strip(), subtask_count
        elif isinstance(payload, list):
            return " ".join(str(item) for item in payload), 0
    return text, 0


def _instruction_signature(text: str) -> str:
    words = re.findall(r"[a-z0-9]+", text.lower())
    kept = [w for w in words if w not in STOPWORDS]
    if not kept:
        kept = words
    prefix = "_".join(kept[:8]) if kept else "empty"
    digest = hashlib.sha1(" ".join(kept).encode("utf-8")).hexdigest()[:8]
    return f"{prefix[:48]}_{digest}"


def _instruction_stats(text: str, subtask_count: int) -> tuple[int, int, int]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    spatial = sum(1 for w in words if w in SPATIAL_KEYWORDS)
    return len(words), spatial, int(subtask_count)


def _task_text_from_episode(row: dict[str, Any]) -> tuple[str, int]:
    tasks = row.get("tasks")
    if isinstance(tasks, list) and tasks:
        return _clean_instruction(tasks[0])
    return "", 0


def _visual_bucket_from_stats(stats_row: dict[str, Any] | None, view_keys: list[str]) -> str:
    if not stats_row:
        return "visual_unknown"
    stats = stats_row.get("stats") if isinstance(stats_row, dict) else None
    if not isinstance(stats, dict):
        return "visual_unknown"
    key = next((v for v in view_keys if v in stats), None)
    if key is None:
        key = next((k for k in stats if str(k).startswith("video.")), None)
    if key is None:
        return "visual_unknown"
    payload = stats.get(key) or {}
    mean = payload.get("mean") or []
    std = payload.get("std") or []
    bins: list[str] = []
    for value in list(mean)[:3] + list(std)[:3]:
        try:
            bins.append(str(int(max(0.0, min(1.0, float(value))) * 10.0)))
        except Exception:
            bins.append("x")
    return "v_" + "_".join(bins)


def _group_for_entry(path: Path, execution: str, dataset_type: str) -> str:
    path_text = "/" + _path_key(path) + "/"
    if execution == "map":
        return "InternData-N1/exp_all"
    if "/datasets/DataEngine/" in path_text:
        return "DataEngine"
    if "/datasets/realworld_upload_datasets/" in path_text or "realworld" in path.name.lower():
        return "realworld_upload"
    if "/datasets/upload/" in path_text:
        if any(hint in path_text for hint in CURRENT_VLN_CE_ROOT_HINTS) or "ovon-habitat-lerobot-dataset" in path.name:
            return "current_upload_vln_ovon"
        if dataset_type == "CONTINUOUS_POSE_ONLY":
            return "upload_continuous"
        return "upload_habitat_extra"
    return "other_enactive"


def _source_family_for_entry(path: Path, group: str) -> str:
    text = _path_key(path)
    name = path.name
    if group == "current_upload_vln_ovon":
        if "VLN-CE-r2r" in text:
            return "VLN-CE-r2r"
        if "VLN-CE-rxr" in text:
            return "VLN-CE-rxr"
        if "VLN-CE-scalevln" in text:
            return "VLN-CE-scalevln"
        if "ovon-habitat-lerobot-dataset" in text:
            return "ovon-habitat-lerobot-dataset"
    if group == "upload_habitat_extra":
        parts = Path(text).parts
        if "goat-bench" in parts:
            return "goat-bench"
        if "habitat-web" in parts:
            return "habitat-web"
        if "ovon" in name.lower():
            return "ovon-extra"
        return Path(text).parent.name if Path(text).parent.name else name
    if group == "upload_continuous":
        return name
    if group == "realworld_upload":
        return "realworld"
    return name


def _rel_output_path_for_entry(path: Path, group: str) -> str:
    key = _path_key(path)
    parts = list(Path(key).parts)
    if "datasets" in parts:
        parts = parts[parts.index("datasets") + 1 :]
    return "/".join([group] + [_safe_rel_component(p) for p in parts])


def _is_compatible_sharded_trajectory(root: Path, info: dict[str, Any]) -> tuple[bool, str]:
    features = info.get("features") or {}
    state = features.get("observation.state") or {}
    action = features.get("action") or {}
    video_front = features.get("video.front") or {}
    if list(state.get("shape") or []) != [7]:
        return False, "observation.state is not 7D pose"
    if list(action.get("shape") or []) != [7]:
        return False, "action is not 7D pose"
    if video_front.get("dtype") != "video":
        return False, "missing video.front"
    for required in ("info.json", "episodes.jsonl"):
        if not (root / "meta" / required).exists():
            return False, f"missing meta/{required}"
    return True, ""


def _view_keys_from_info(info: dict[str, Any]) -> list[str]:
    features = info.get("features") or {}
    return sorted(k for k, spec in features.items() if str(k).startswith("video.") and isinstance(spec, dict) and spec.get("dtype") == "video")


def _total_frames_from_episodes(root: Path) -> int:
    total = 0
    for row in _read_jsonl(root / "meta" / "episodes.jsonl"):
        try:
            total += int(row.get("length") or 0)
        except Exception:
            pass
    return total


def load_dataset_entries(source_config: Path) -> tuple[list[DatasetEntry], list[DatasetSkip], dict[str, Any]]:
    from enactive.data.adapters import get_dataset_adapter

    cfg = yaml.safe_load(source_config.read_text(encoding="utf-8")) or {}
    entries: list[DatasetEntry] = []
    skipped: list[DatasetSkip] = []
    for idx, raw in enumerate(cfg.get("datasets") or []):
        try:
            adapter = get_dataset_adapter(raw.get("adapter"))
        except ValueError as exc:
            skipped.append(DatasetSkip("", "", str(exc), dict(raw)))
            continue
        kind = adapter.kind
        execution = str(adapter.execution or "")
        raw_path = raw.get("path")
        if not raw_path:
            skipped.append(DatasetSkip("", kind, "missing path", dict(raw)))
            continue
        root = _normalize_config_path(str(raw_path))
        dataset_type = str(adapter.implementation_key or adapter.name)
        group = _group_for_entry(root, execution, dataset_type)
        if group == "DataEngine":
            skipped.append(DatasetSkip(_display_path(root), kind, "DataEngine excluded by policy", dict(raw)))
            continue
        if kind != "trajectory" or execution != "sharded":
            skipped.append(DatasetSkip(_display_path(root), kind, "not a sharded trajectory entry", dict(raw)))
            continue
        if dataset_type == "POINT_NAV_POSE_ONLY":
            skipped.append(DatasetSkip(_display_path(root), kind, "POINT_NAV/DataEngine-style source excluded", dict(raw)))
            continue
        if not root.exists():
            skipped.append(DatasetSkip(_display_path(root), kind, "path does not exist", dict(raw)))
            continue
        info_path = root / "meta" / "info.json"
        if not info_path.exists():
            skipped.append(DatasetSkip(_display_path(root), kind, "missing meta/info.json", dict(raw)))
            continue
        try:
            info = _load_json(info_path)
        except Exception as exc:
            skipped.append(DatasetSkip(_display_path(root), kind, f"bad info.json: {exc}", dict(raw)))
            continue
        ok, reason = _is_compatible_sharded_trajectory(root, info)
        if not ok:
            skipped.append(DatasetSkip(_display_path(root), kind, reason, dict(raw)))
            continue
        view_keys = _view_keys_from_info(info)
        group = _group_for_entry(root, execution, dataset_type)
        source_family = _source_family_for_entry(root, group)
        entries.append(
            DatasetEntry(
                index=len(entries),
                source_path=str(root),
                adapter=adapter.name,
                dataset_type=dataset_type,
                group=group,
                source_family=source_family,
                rel_output_path=_rel_output_path_for_entry(root, group),
                cot_source_key=raw.get("cot_source_key") or cfg.get("cot_source_key"),
                default_instruction=raw.get("default_instruction")
                or (DEFAULT_INSTRUCTION if root.name in DEFAULT_INSTRUCTION_DATASET_NAMES else None),
                key_action_horizon=_maybe_number(raw.get("key_action_horizon")),
                fps=float(info.get("fps") or 10.0),
                total_frames=int(info.get("total_frames") or _total_frames_from_episodes(root)),
                total_episodes=int(info.get("total_episodes") or len(_read_jsonl(root / "meta" / "episodes.jsonl"))),
                view_keys=view_keys,
                original_entry=dict(raw),
            )
        )
    return entries, skipped, cfg


def load_loss_priors(diagnostics_dir: Path | None) -> LossPriors:
    priors = LossPriors()
    if diagnostics_dir is None or not diagnostics_dir.exists():
        return priors

    source_values: dict[str, list[float]] = defaultdict(list)
    metrics_path = diagnostics_dir / "metrics_rank0.jsonl"
    if metrics_path.exists():
        with metrics_path.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                metrics = rec.get("metrics") or rec.get("diagnostic_metrics") or {}
                if not isinstance(metrics, dict):
                    continue
                for key, value in metrics.items():
                    if key.startswith("diag/fm/loss_source/") and isinstance(value, (int, float)):
                        source = key.removeprefix("diag/fm/loss_source/")
                        if math.isfinite(float(value)):
                            source_values[source].append(float(value))

    for source, values in source_values.items():
        if not values:
            continue
        arr = np.asarray(values, dtype=np.float64)
        priors.source_mean[source] = float(np.mean(arr))
        priors.source_p90[source] = float(np.quantile(arr, 0.90))

    spikes_root = diagnostics_dir / "spikes"
    if spikes_root.exists():
        for spike_dir in sorted(spikes_root.glob("step_*")):
            meta_path = spike_dir / "sample_meta.json"
            batch_path = spike_dir / "batch_summary.json"
            if not meta_path.exists() or not batch_path.exists():
                continue
            try:
                sample_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                batch = json.loads(batch_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            losses = batch.get("fm_loss_per_sample") or []
            for i, item in enumerate(sample_meta if isinstance(sample_meta, list) else []):
                if not isinstance(item, dict):
                    continue
                value = float(losses[i]) if i < len(losses) and isinstance(losses[i], (int, float)) else 0.0
                if not math.isfinite(value) or value <= 0:
                    continue
                path = item.get("dataset_path")
                episode = item.get("episode_index")
                source = item.get("source")
                if path is not None and episode is not None:
                    key = f"{_path_key(path)}::{int(episode)}"
                    priors.episode_max[key] = max(priors.episode_max.get(key, 0.0), value)
                if source is not None and episode is not None:
                    key = f"{source}::{int(episode)}"
                    priors.episode_max[key] = max(priors.episode_max.get(key, 0.0), value)
    return priors


def _parquet_path(root: Path, info: dict[str, Any], episode_index: int) -> Path:
    chunks_size = int(info.get("chunks_size") or 1000)
    chunk_idx = int(episode_index) // chunks_size
    tpl = str(info.get("data_path") or "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet")
    return root / tpl.format(episode_chunk=chunk_idx, episode_index=int(episode_index))


def _motion_bucket(turn_gt5_frac: float, turn_gt15_frac: float, total_turn_deg: float) -> str:
    if turn_gt15_frac >= 0.20 or total_turn_deg >= 180.0:
        return "strong_turn"
    if turn_gt5_frac >= 0.35 or total_turn_deg >= 60.0:
        return "turn"
    return "straight"


def _quality_reasons(
    *,
    length: int,
    path_len_m: float,
    static_frac: float,
    max_step_m: float,
    finite: bool,
    min_frames: int,
    min_path_len_m: float,
    max_static_frac: float,
    max_step_m_allowed: float,
) -> list[str]:
    reasons: list[str] = []
    if not finite:
        reasons.append("non_finite_state")
    if length < min_frames:
        reasons.append(f"too_short({length}<{min_frames})")
    if path_len_m < min_path_len_m:
        reasons.append(f"low_motion({path_len_m:.2f}<{min_path_len_m})")
    if static_frac > max_static_frac:
        reasons.append(f"mostly_static({static_frac:.2f}>{max_static_frac})")
    if max_step_m > max_step_m_allowed:
        reasons.append(f"step_jump({max_step_m:.2f}>{max_step_m_allowed})")
    return reasons


def _episode_metrics_from_state(state: np.ndarray) -> dict[str, float]:
    length = int(state.shape[0])
    if length <= 1:
        return {
            "path_len_m": 0.0,
            "net_disp_m": 0.0,
            "total_turn_deg": 0.0,
            "turn_gt5_frac": 0.0,
            "turn_gt15_frac": 0.0,
            "left_turn_frac": 0.0,
            "right_turn_frac": 0.0,
            "static_frac": 1.0,
            "max_step_m": 0.0,
            "vertical_span_m": 0.0,
            "finite": bool(np.isfinite(state).all()),
        }
    xyz = np.asarray(state[:, :3], dtype=np.float64)
    dxy = np.diff(xyz[:, :2], axis=0)
    step_xy = np.linalg.norm(dxy, axis=1)
    quat = np.asarray(state[:, 3:7], dtype=np.float64)
    yaw = _quat_to_yaw_deg(quat)
    dyaw = _wrap_deg(np.diff(yaw))
    abs_dyaw = np.abs(dyaw)
    moving = step_xy > 0.01
    return {
        "path_len_m": float(step_xy.sum()),
        "net_disp_m": float(np.linalg.norm(xyz[-1, :2] - xyz[0, :2])),
        "total_turn_deg": float(abs_dyaw.sum()),
        "turn_gt5_frac": float(np.mean(abs_dyaw > 5.0)) if len(abs_dyaw) else 0.0,
        "turn_gt15_frac": float(np.mean(abs_dyaw > 15.0)) if len(abs_dyaw) else 0.0,
        "left_turn_frac": float(np.mean(dyaw > 5.0)) if len(dyaw) else 0.0,
        "right_turn_frac": float(np.mean(dyaw < -5.0)) if len(dyaw) else 0.0,
        "static_frac": float(np.mean(~moving)) if len(moving) else 1.0,
        "max_step_m": float(step_xy.max()) if len(step_xy) else 0.0,
        "vertical_span_m": float(np.max(xyz[:, 2]) - np.min(xyz[:, 2])),
        "finite": bool(np.isfinite(state).all()),
    }


def _scan_one_dataset(
    entry_payload: dict[str, Any],
    *,
    min_frames: int,
    min_path_len_m: float,
    max_static_frac: float,
    max_step_m: float,
    max_episodes: int,
) -> tuple[int, list[EpisodeCandidate], dict[str, Any], str | None]:
    entry = DatasetEntry(**entry_payload)
    root = Path(entry.source_path)
    try:
        info = _load_json(root / "meta" / "info.json")
        episodes = _read_jsonl(root / "meta" / "episodes.jsonl")
    except Exception as exc:
        return entry.index, [], {"dataset": entry.source_path, "error": str(exc)}, str(exc)

    stats_raw, stats_bad_lines = _read_jsonl_lenient(root / "meta" / "episodes_stats.jsonl")
    stats_rows = {int(row["episode_index"]): row for row in stats_raw if row.get("episode_index") is not None}

    if max_episodes > 0:
        episodes = episodes[:max_episodes]

    candidates: list[EpisodeCandidate] = []
    failures = Counter()
    if stats_bad_lines:
        failures["bad_episode_stats_jsonl_lines"] = stats_bad_lines
    scanned_frames = 0
    for ep_row in episodes:
        episode_index = _maybe_number(ep_row.get("episode_index"))
        if episode_index is None:
            failures["missing_episode_index"] += 1
            continue
        pq = _parquet_path(root, info, int(episode_index))
        if not pq.exists():
            failures["missing_parquet"] += 1
            continue
        columns = ["observation.state"]
        features = info.get("features") or {}
        if "task_index" in features:
            columns.append("task_index")
        try:
            df = pd.read_parquet(pq, columns=columns)
            state = np.stack(df["observation.state"].values).astype(np.float64, copy=False)
        except Exception:
            failures["read_error"] += 1
            continue

        task_indices: list[int] = []
        if "task_index" in df.columns:
            values = {_maybe_number(v) for v in df["task_index"].values}
            task_indices = sorted(v for v in values if v is not None)
        text, subtask_count = _task_text_from_episode(ep_row)
        if entry.default_instruction:
            text = entry.default_instruction
        word_count, spatial_count, subtask_count = _instruction_stats(text, subtask_count)
        metrics = _episode_metrics_from_state(state)
        length = int(ep_row.get("length") or len(state))
        scanned_frames += length
        reasons = _quality_reasons(
            length=length,
            path_len_m=float(metrics["path_len_m"]),
            static_frac=float(metrics["static_frac"]),
            max_step_m=float(metrics["max_step_m"]),
            finite=bool(metrics["finite"]),
            min_frames=min_frames,
            min_path_len_m=min_path_len_m,
            max_static_frac=max_static_frac,
            max_step_m_allowed=max_step_m,
        )
        candidates.append(
            EpisodeCandidate(
                dataset_index=entry.index,
                dataset_path=_display_path(root),
                dataset_type=entry.dataset_type,
                group=entry.group,
                source_family=entry.source_family,
                rel_output_path=entry.rel_output_path,
                episode_index=int(episode_index),
                length=length,
                fps=entry.fps,
                task_indices=task_indices,
                instruction=text,
                instruction_signature=_instruction_signature(text),
                visual_bucket=_visual_bucket_from_stats(stats_rows.get(int(episode_index)), entry.view_keys),
                view_count=len(entry.view_keys),
                view_keys=list(entry.view_keys),
                path_len_m=float(metrics["path_len_m"]),
                net_disp_m=float(metrics["net_disp_m"]),
                total_turn_deg=float(metrics["total_turn_deg"]),
                turn_gt5_frac=float(metrics["turn_gt5_frac"]),
                turn_gt15_frac=float(metrics["turn_gt15_frac"]),
                left_turn_frac=float(metrics["left_turn_frac"]),
                right_turn_frac=float(metrics["right_turn_frac"]),
                static_frac=float(metrics["static_frac"]),
                max_step_m=float(metrics["max_step_m"]),
                vertical_span_m=float(metrics["vertical_span_m"]),
                word_count=word_count,
                spatial_keyword_count=spatial_count,
                subtask_count=subtask_count,
                motion_bucket=_motion_bucket(
                    float(metrics["turn_gt5_frac"]),
                    float(metrics["turn_gt15_frac"]),
                    float(metrics["total_turn_deg"]),
                ),
                quality_keep=not reasons,
                quality_reasons=reasons,
            )
        )

    report = {
        "dataset": _display_path(root),
        "group": entry.group,
        "source_family": entry.source_family,
        "dataset_type": entry.dataset_type,
        "fps": entry.fps,
        "view_keys": entry.view_keys,
        "episodes_scanned": len(episodes),
        "frames_scanned": scanned_frames,
        "quality_kept_episodes": sum(1 for c in candidates if c.quality_keep),
        "quality_kept_frames": sum(c.length for c in candidates if c.quality_keep),
        "failures": dict(failures),
    }
    return entry.index, candidates, report, None


def scan_datasets(
    entries: list[DatasetEntry],
    *,
    workers: int,
    min_frames: int,
    min_path_len_m: float,
    max_static_frac: float,
    max_step_m: float,
    max_episodes_per_dataset: int,
) -> tuple[list[EpisodeCandidate], list[dict[str, Any]], list[DatasetSkip]]:
    all_candidates: list[EpisodeCandidate] = []
    reports: list[dict[str, Any]] = []
    skips: list[DatasetSkip] = []
    kwargs = {
        "min_frames": min_frames,
        "min_path_len_m": min_path_len_m,
        "max_static_frac": max_static_frac,
        "max_step_m": max_step_m,
        "max_episodes": max_episodes_per_dataset,
    }
    payloads = [asdict(entry) for entry in entries]
    if workers <= 1:
        for payload in payloads:
            idx, candidates, report, error = _scan_one_dataset(payload, **kwargs)
            reports.append(report)
            all_candidates.extend(candidates)
            if error:
                skips.append(DatasetSkip(entries[idx].source_path, "sharded trajectory", f"scan failed: {error}", entries[idx].original_entry))
        return all_candidates, reports, skips

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_scan_one_dataset, payload, **kwargs): payload for payload in payloads}
        for fut in as_completed(futures):
            idx, candidates, report, error = fut.result()
            reports.append(report)
            all_candidates.extend(candidates)
            if error:
                entry = entries[idx]
                skips.append(DatasetSkip(entry.source_path, "sharded trajectory", f"scan failed: {error}", entry.original_entry))
    reports.sort(key=lambda row: str(row.get("dataset")))
    all_candidates.sort(key=lambda c: (c.dataset_path, c.episode_index))
    return all_candidates, reports, skips


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _score_candidate(candidate: EpisodeCandidate, priors: LossPriors, max_source_mean: float) -> EpisodeCandidate:
    source_prior = priors.source_mean.get(candidate.source_family, 0.0)
    if source_prior <= 0:
        # Old run sources used path basename for several datasets.
        source_prior = priors.source_mean.get(Path(candidate.dataset_path).name, 0.0)
    source_loss_prior = _clip01(source_prior / max(max_source_mean, 1e-8))

    ep_keys = [
        f"{_path_key(candidate.dataset_path)}::{candidate.episode_index}",
        f"{candidate.source_family}::{candidate.episode_index}",
        f"{Path(candidate.dataset_path).name}::{candidate.episode_index}",
    ]
    ep_loss = max((priors.episode_max.get(k, 0.0) for k in ep_keys), default=0.0)
    episode_loss_prior = _clip01(math.log1p(ep_loss / 0.02) / math.log1p(10.0))

    turn_score = 0.45 * _clip01(candidate.turn_gt5_frac / 0.55) + 0.35 * _clip01(candidate.turn_gt15_frac / 0.18)
    path_score = 0.12 * _clip01(candidate.path_len_m / 18.0) + 0.08 * _clip01(candidate.net_disp_m / 8.0)
    vertical_score = 0.05 * _clip01(candidate.vertical_span_m / 2.0)
    trajectory_score = _clip01(turn_score + path_score + vertical_score)

    word_score = _clip01(candidate.word_count / 45.0)
    keyword_score = _clip01(candidate.spatial_keyword_count / 8.0)
    subtask_score = _clip01(candidate.subtask_count / 3.0)
    instruction_score = _clip01(0.45 * word_score + 0.35 * keyword_score + 0.20 * subtask_score)

    if candidate.view_count >= 4:
        view_score = 1.0
    elif candidate.view_count >= 2:
        view_score = 0.7
    else:
        view_score = 0.45

    difficulty_score = _clip01(0.65 * source_loss_prior + 0.35 * episode_loss_prior)
    # A tiny deterministic jitter breaks ties without affecting policy.
    jitter = 0.01 * _stable_float(candidate.dataset_path, candidate.episode_index)
    score = (
        0.34 * trajectory_score
        + 0.25 * instruction_score
        + 0.20 * view_score
        + 0.16 * difficulty_score
        + 0.05 * (1.0 - _clip01(candidate.static_frac / 0.30))
        + jitter
    )
    candidate.source_loss_prior = source_loss_prior
    candidate.episode_loss_prior = episode_loss_prior
    candidate.score = float(score)
    return candidate


def score_candidates(candidates: list[EpisodeCandidate], priors: LossPriors) -> list[EpisodeCandidate]:
    max_source_mean = max(priors.source_mean.values(), default=0.0)
    for candidate in candidates:
        _score_candidate(candidate, priors, max_source_mean)
    return candidates


def _parse_group_hours(text: str | None, target_hours: float) -> dict[str, float]:
    if not text:
        scale = float(target_hours) / max(sum(DEFAULT_GROUP_HOURS.values()), 1e-9)
        return {k: v * scale for k, v in DEFAULT_GROUP_HOURS.items()}
    out: dict[str, float] = {}
    for chunk in text.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "=" not in chunk:
            raise ValueError(f"bad --group-hours item {chunk!r}; expected group=hours")
        key, value = chunk.split("=", 1)
        out[key.strip()] = float(value)
    return out


def _allocate_group_targets(
    candidates: list[EpisodeCandidate],
    group_hours: dict[str, float],
    *,
    target_frames: int,
    fps_for_budget: float,
) -> dict[str, int]:
    available = Counter()
    for c in candidates:
        if c.quality_keep:
            available[c.group] += c.budget_frames

    targets: dict[str, int] = {}
    for group, hours in group_hours.items():
        desired = int(round(float(hours) * float(fps_for_budget) * 3600.0))
        targets[group] = min(desired, int(available.get(group, 0)))

    for group in available:
        targets.setdefault(group, 0)

    leftover = max(0, int(target_frames) - sum(targets.values()))
    while leftover > 0:
        spare = {g: int(available[g]) - int(targets.get(g, 0)) for g in available if int(available[g]) > int(targets.get(g, 0))}
        if not spare:
            break
        total_spare = sum(spare.values())
        progressed = False
        for group, room in sorted(spare.items(), key=lambda kv: kv[1], reverse=True):
            add = min(room, max(1, int(round(leftover * room / max(total_spare, 1)))))
            if add <= 0:
                continue
            targets[group] = int(targets.get(group, 0)) + add
            leftover -= add
            progressed = True
            if leftover <= 0:
                break
        if not progressed:
            break
    return targets


def _source_targets_for_group(candidates: list[EpisodeCandidate], group_target: int) -> dict[str, int]:
    available = Counter()
    for c in candidates:
        available[c.source_family] += c.budget_frames
    if not available:
        return {}
    if candidates and candidates[0].group == "current_upload_vln_ovon":
        targets = {
            source: min(int(round(group_target * ratio)), int(available.get(source, 0)))
            for source, ratio in CURRENT_SOURCE_RATIOS.items()
        }
        for source in available:
            targets.setdefault(source, 0)
    else:
        weights = {source: math.sqrt(max(frames, 1)) for source, frames in available.items()}
        total = sum(weights.values())
        targets = {
            source: min(int(round(group_target * weight / total)), int(available[source]))
            for source, weight in weights.items()
        }
    leftover = max(0, group_target - sum(targets.values()))
    while leftover > 0:
        spare = {s: available[s] - targets.get(s, 0) for s in available if available[s] > targets.get(s, 0)}
        if not spare:
            break
        for source, room in sorted(spare.items(), key=lambda kv: kv[1], reverse=True):
            add = min(room, max(1, leftover // max(len(spare), 1)))
            targets[source] = targets.get(source, 0) + add
            leftover -= add
            if leftover <= 0:
                break
    return targets


def _select_group(candidates: list[EpisodeCandidate], target_frames: int) -> list[EpisodeCandidate]:
    if target_frames <= 0:
        return []
    sorted_candidates = sorted(
        candidates,
        key=lambda c: (c.score, c.length, _stable_float(c.dataset_path, c.episode_index)),
        reverse=True,
    )
    source_targets = _source_targets_for_group(sorted_candidates, target_frames)
    selected: list[EpisodeCandidate] = []
    selected_frames = 0
    source_frames = Counter()
    instruction_frames = Counter()
    visual_frames = Counter()
    motion_frames = Counter()

    instr_cap = max(int(target_frames * 0.04), int(0.5 * 3600 * 10))
    visual_cap = max(int(target_frames * 0.10), int(1.0 * 3600 * 10))
    straight_cap = int(target_frames * 0.38)

    def can_take(c: EpisodeCandidate, *, strict_source: bool) -> bool:
        if strict_source and source_frames[c.source_family] + c.length > int(source_targets.get(c.source_family, 0) * 1.10 + 1):
            return False
        if c.motion_bucket == "straight" and motion_frames["straight"] + c.length > straight_cap:
            return False
        if instruction_frames[c.instruction_signature] + c.length > instr_cap:
            return False
        if visual_frames[c.visual_bucket] + c.length > visual_cap:
            return False
        return True

    for strict in (True, False):
        for c in sorted_candidates:
            if selected_frames >= target_frames:
                break
            if getattr(c, "_selected", False):
                continue
            if not can_take(c, strict_source=strict):
                continue
            selected.append(c)
            setattr(c, "_selected", True)
            selected_frames += c.length
            source_frames[c.source_family] += c.length
            instruction_frames[c.instruction_signature] += c.length
            visual_frames[c.visual_bucket] += c.length
            motion_frames[c.motion_bucket] += c.length
        if selected_frames >= target_frames:
            break

    # Last fill pass only keeps the straight cap.
    for c in sorted_candidates:
        if selected_frames >= target_frames:
            break
        if getattr(c, "_selected", False):
            continue
        if c.motion_bucket == "straight" and motion_frames["straight"] + c.length > straight_cap:
            continue
        selected.append(c)
        setattr(c, "_selected", True)
        selected_frames += c.length
        motion_frames[c.motion_bucket] += c.length

    for c in selected:
        if hasattr(c, "_selected"):
            delattr(c, "_selected")
    return selected


def select_candidates(
    candidates: list[EpisodeCandidate],
    *,
    group_hours: dict[str, float],
    target_hours: float,
    fps_for_budget: float,
) -> tuple[list[EpisodeCandidate], dict[str, int]]:
    quality = [c for c in candidates if c.quality_keep]
    target_frames = int(round(float(target_hours) * float(fps_for_budget) * 3600.0))
    group_targets = _allocate_group_targets(
        quality,
        group_hours,
        target_frames=target_frames,
        fps_for_budget=fps_for_budget,
    )
    selected: list[EpisodeCandidate] = []
    for group, target in sorted(group_targets.items()):
        group_candidates = [c for c in quality if c.group == group]
        selected.extend(_select_group(group_candidates, target))
    selected.sort(key=lambda c: (c.group, c.dataset_path, c.episode_index))
    return selected, group_targets


def _selected_by_dataset(selected: list[EpisodeCandidate]) -> dict[str, list[EpisodeCandidate]]:
    out: dict[str, list[EpisodeCandidate]] = defaultdict(list)
    for c in selected:
        out[c.dataset_path].append(c)
    return dict(out)


def _load_tasks_for_selected(root: Path, selected_eps: list[EpisodeCandidate]) -> list[dict[str, Any]]:
    selected_task_indices = {idx for c in selected_eps for idx in c.task_indices}
    tasks = _read_jsonl(root / "meta" / "tasks.jsonl")
    if not selected_task_indices:
        # Some episode metadata carries direct task text; keep tasks as-is to
        # avoid breaking unusual exports.
        return tasks
    return [row for row in tasks if _maybe_number(row.get("task_index")) in selected_task_indices]


def _rewrite_info(src_info: dict[str, Any], selected_eps: list[EpisodeCandidate]) -> dict[str, Any]:
    info = dict(src_info)
    total_frames = sum(c.length for c in selected_eps)
    task_indices = {idx for c in selected_eps for idx in c.task_indices}
    video_multiplier = len([k for k in (info.get("features") or {}) if str(k).startswith("video.")])
    info["total_episodes"] = len(selected_eps)
    info["total_frames"] = int(total_frames)
    if task_indices:
        info["total_tasks"] = len(task_indices)
    info["total_videos"] = int(len(selected_eps) * max(video_multiplier, 1))
    info["splits"] = {"train": f"0:{len(selected_eps)}"}
    chunks_size = int(info.get("chunks_size") or 1000)
    chunks = {int(c.episode_index) // chunks_size for c in selected_eps}
    info["total_chunks"] = len(chunks)
    info["_curated_by"] = "tools/data/curate_elite_trajectory_dataset.py"
    info["_curated_note"] = "Selected episode subset; enactive_norm_stats should be recomputed for this subset."
    return info


def materialize_selected(
    selected: list[EpisodeCandidate],
    entries_by_path: dict[str, DatasetEntry],
    *,
    output_root: Path,
    force: bool,
) -> list[dict[str, Any]]:
    reports: list[dict[str, Any]] = []
    by_dataset = _selected_by_dataset(selected)
    for dataset_path, selected_eps in sorted(by_dataset.items()):
        entry = entries_by_path[dataset_path]
        src_root = Path(entry.source_path)
        dst_root = output_root / entry.rel_output_path
        if dst_root.exists():
            if not force:
                raise FileExistsError(f"{dst_root} exists; pass --force to replace it")
            shutil.rmtree(dst_root)
        dst_meta = dst_root / "meta"
        dst_meta.mkdir(parents=True, exist_ok=True)

        selected_ids = {int(c.episode_index) for c in selected_eps}
        info = _load_json(src_root / "meta" / "info.json")
        chunks_size = int(info.get("chunks_size") or 1000)

        link_count = 0
        for ep in sorted(selected_ids):
            chunk_idx = ep // chunks_size
            for pq in src_root.glob(f"data/chunk-{chunk_idx:03d}/episode_{ep:06d}.parquet"):
                _copy_or_link(pq, dst_root / pq.relative_to(src_root), symlink=True)
                link_count += 1
            for video in src_root.glob(f"videos/chunk-{chunk_idx:03d}/*/episode_{ep:06d}.mp4"):
                _copy_or_link(video, dst_root / video.relative_to(src_root), symlink=True)
                link_count += 1
            for image in src_root.glob(f"images/chunk-{chunk_idx:03d}/*/episode_{ep:06d}*"):
                _copy_or_link(image, dst_root / image.relative_to(src_root), symlink=True)
                link_count += 1

        for name in META_JSONL_FILTER_BY_EPISODE:
            src_meta = src_root / "meta" / name
            meta_rows = _read_jsonl(src_meta) if name == "episodes.jsonl" else _read_jsonl_lenient(src_meta)[0]
            rows = [
                row
                for row in meta_rows
                if _maybe_number(row.get("episode_index", row.get("original_episode_index"))) in selected_ids
            ]
            _write_jsonl(dst_meta / name, rows)

        _write_jsonl(dst_meta / "tasks.jsonl", _load_tasks_for_selected(src_root, selected_eps))
        for name in STATIC_META_COPY:
            src = src_root / "meta" / name
            if src.exists():
                _copy_or_link(src, dst_meta / name, symlink=True)

        # Do not copy stale enactive_norm_stats/traj_stats for a subset.
        curated_info = _rewrite_info(info, selected_eps)
        (dst_meta / "info.json").write_text(json.dumps(curated_info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        reports.append(
            {
                "source": _display_path(src_root),
                "destination": _display_path(dst_root),
                "group": entry.group,
                "source_family": entry.source_family,
                "dataset_type": entry.dataset_type,
                "episodes": len(selected_eps),
                "frames": sum(c.length for c in selected_eps),
                "links": link_count,
            }
        )
    return reports


def build_output_config(
    base_cfg: dict[str, Any],
    selected: list[EpisodeCandidate],
    entries_by_path: dict[str, DatasetEntry],
    *,
    output_root: Path,
) -> dict[str, Any]:
    by_dataset = _selected_by_dataset(selected)
    datasets: list[dict[str, Any]] = []
    for dataset_path, eps in sorted(by_dataset.items()):
        entry = entries_by_path[dataset_path]
        dst = output_root / entry.rel_output_path
        item: dict[str, Any] = {
            "adapter": entry.adapter,
            "path": _config_path(dst),
        }
        if entry.key_action_horizon is not None:
            item["key_action_horizon"] = int(entry.key_action_horizon)
        if entry.cot_source_key:
            item["cot_source_key"] = entry.cot_source_key
        if entry.default_instruction:
            item["default_instruction"] = entry.default_instruction
        datasets.append(item)

    cfg: dict[str, Any] = {
        "action_horizon": int(base_cfg.get("action_horizon", 16)),
        "cot_source_key": base_cfg.get("cot_source_key", "extra.cot2"),
        "understander_image_resolution": base_cfg.get("understander_image_resolution", 480),
        "understander_multiview": base_cfg.get("understander_multiview"),
        "traj_align_length_m": float(base_cfg.get("traj_align_length_m", 1.5)),
        "group_by_length": bool(base_cfg.get("group_by_length", True)),
        "length_group_bucket_count": int(base_cfg.get("length_group_bucket_count", 32)),
        "batch_mixing": base_cfg.get("batch_mixing", True),
        "datasets": datasets,
    }
    return {k: v for k, v in cfg.items() if v is not None}


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def summarize_selection(selected: list[EpisodeCandidate], all_candidates: list[EpisodeCandidate]) -> dict[str, Any]:
    def frames_to_hours(frames: int) -> float:
        return float(frames) / 10.0 / 3600.0

    group_rows = []
    for group in sorted({c.group for c in all_candidates} | {c.group for c in selected}):
        q = [c for c in all_candidates if c.group == group and c.quality_keep]
        s = [c for c in selected if c.group == group]
        group_rows.append(
            {
                "group": group,
                "available_episodes": len(q),
                "available_frames": sum(c.length for c in q),
                "selected_episodes": len(s),
                "selected_frames": sum(c.length for c in s),
                "selected_hours_at10fps": frames_to_hours(sum(c.length for c in s)),
                "mean_score": float(np.mean([c.score for c in s])) if s else 0.0,
            }
        )

    source_rows = []
    for key in sorted({(c.group, c.source_family) for c in all_candidates} | {(c.group, c.source_family) for c in selected}):
        group, source = key
        q = [c for c in all_candidates if c.group == group and c.source_family == source and c.quality_keep]
        s = [c for c in selected if c.group == group and c.source_family == source]
        source_rows.append(
            {
                "group": group,
                "source_family": source,
                "available_episodes": len(q),
                "available_frames": sum(c.length for c in q),
                "selected_episodes": len(s),
                "selected_frames": sum(c.length for c in s),
                "selected_hours_at10fps": frames_to_hours(sum(c.length for c in s)),
            }
        )

    motion_rows = []
    for bucket in sorted({c.motion_bucket for c in all_candidates} | {c.motion_bucket for c in selected}):
        s = [c for c in selected if c.motion_bucket == bucket]
        motion_rows.append(
            {
                "motion_bucket": bucket,
                "selected_episodes": len(s),
                "selected_frames": sum(c.length for c in s),
                "selected_hours_at10fps": frames_to_hours(sum(c.length for c in s)),
            }
        )
    return {"group_rows": group_rows, "source_rows": source_rows, "motion_rows": motion_rows}


def write_reports(
    report_dir: Path,
    *,
    entries: list[DatasetEntry],
    initial_skips: list[DatasetSkip],
    scan_skips: list[DatasetSkip],
    dataset_reports: list[dict[str, Any]],
    candidates: list[EpisodeCandidate],
    selected: list[EpisodeCandidate],
    group_targets: dict[str, int],
    materialize_reports: list[dict[str, Any]] | None,
    output_config_path: Path | None,
) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    selected_payloads = [asdict(c) for c in selected]
    candidate_payloads = [asdict(c) for c in candidates]
    skipped_payloads = [asdict(s) for s in [*initial_skips, *scan_skips]]
    for path, rows in [
        (report_dir / "selected_manifest.jsonl", selected_payloads),
        (report_dir / "candidate_metrics.jsonl", candidate_payloads),
        (report_dir / "skipped_datasets.jsonl", skipped_payloads),
        (report_dir / "dataset_scan_report.jsonl", dataset_reports),
    ]:
        _write_jsonl(path, rows)

    summary = summarize_selection(selected, candidates)
    _write_csv(
        report_dir / "group_summary.csv",
        summary["group_rows"],
        ["group", "available_episodes", "available_frames", "selected_episodes", "selected_frames", "selected_hours_at10fps", "mean_score"],
    )
    _write_csv(
        report_dir / "source_family_summary.csv",
        summary["source_rows"],
        ["group", "source_family", "available_episodes", "available_frames", "selected_episodes", "selected_frames", "selected_hours_at10fps"],
    )
    _write_csv(
        report_dir / "motion_summary.csv",
        summary["motion_rows"],
        ["motion_bucket", "selected_episodes", "selected_frames", "selected_hours_at10fps"],
    )
    report = {
        "entries_considered": len(entries),
        "datasets_skipped": len(initial_skips) + len(scan_skips),
        "candidate_episodes": len(candidates),
        "quality_episodes": sum(1 for c in candidates if c.quality_keep),
        "selected_episodes": len(selected),
        "selected_frames": sum(c.length for c in selected),
        "selected_hours_at10fps": sum(c.length for c in selected) / 10.0 / 3600.0,
        "group_targets_frames": group_targets,
        "report_dir": _display_path(report_dir),
        "output_config": _display_path(output_config_path) if output_config_path else None,
        "materialized_datasets": materialize_reports or [],
        "notes": [
            "DataEngine, VQA, map execution, and non-7D-pose enactive-incompatible entries are excluded.",
            "Output datasets are episode-subset LeRobot/sharded trajectory roots.",
            "Recompute trajectory norm stats for the curated subset before long training, or let the data builder compute horizon-keyed stats.",
        ],
    }
    (report_dir / "curation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-config", type=Path, default=DEFAULT_SOURCE_CONFIG)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--output-config", type=Path, default=DEFAULT_OUTPUT_CONFIG)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--diagnostics-dir", type=Path, default=DEFAULT_OLD_DIAGNOSTICS_DIR)
    parser.add_argument("--target-hours", type=float, default=200.0)
    parser.add_argument("--fps-for-budget", type=float, default=10.0)
    parser.add_argument(
        "--group-hours",
        type=str,
        default=None,
        help="Comma-separated group=hours override, e.g. current_upload_vln_ovon=75,upload_habitat_extra=100",
    )
    parser.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) // 2)))
    parser.add_argument("--max-episodes-per-dataset", type=int, default=0, help="Smoke-test cap; 0 scans all episodes.")
    parser.add_argument("--min-frames", type=int, default=32)
    parser.add_argument("--min-path-len-m", type=float, default=1.5)
    parser.add_argument("--max-static-frac", type=float, default=0.60)
    parser.add_argument("--max-step-m", type=float, default=3.0)
    parser.add_argument("--apply", action="store_true", help="Materialize selected sharded trajectory roots and write output config.")
    parser.add_argument("--force", action="store_true", help="Replace existing output dataset roots/config when used with --apply.")
    parser.add_argument("--no-report", action="store_true", help="Do not write report files.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source_config = _repo_path(args.source_config)
    output_root = _repo_path(args.output_root)
    output_config = _repo_path(args.output_config)
    report_dir = _repo_path(args.report_dir)
    diagnostics_dir = _repo_path(args.diagnostics_dir) if args.diagnostics_dir else None

    print(f"{'APPLY' if args.apply else 'DRY-RUN'} curate elite sharded trajectory subset")
    print(f"source_config={_display_path(source_config)}")
    print(f"target_hours={args.target_hours:g} fps_for_budget={args.fps_for_budget:g}")

    entries, initial_skips, base_cfg = load_dataset_entries(source_config)
    print(f"enactive-compatible entries={len(entries)} skipped={len(initial_skips)}")
    if not entries:
        raise SystemExit("No compatible sharded trajectory entries found.")

    priors = load_loss_priors(diagnostics_dir)
    print(
        f"loss_priors sources={len(priors.source_mean)} hard_episodes={len(priors.episode_max)} "
        f"diagnostics={_display_path(diagnostics_dir) if diagnostics_dir else 'none'}"
    )
    candidates, dataset_reports, scan_skips = scan_datasets(
        entries,
        workers=max(1, int(args.workers)),
        min_frames=int(args.min_frames),
        min_path_len_m=float(args.min_path_len_m),
        max_static_frac=float(args.max_static_frac),
        max_step_m=float(args.max_step_m),
        max_episodes_per_dataset=int(args.max_episodes_per_dataset),
    )
    score_candidates(candidates, priors)

    group_hours = _parse_group_hours(args.group_hours, args.target_hours)
    selected, group_targets = select_candidates(
        candidates,
        group_hours=group_hours,
        target_hours=float(args.target_hours),
        fps_for_budget=float(args.fps_for_budget),
    )

    selected_frames = sum(c.length for c in selected)
    print(
        f"candidates={len(candidates)} quality={sum(1 for c in candidates if c.quality_keep)} "
        f"selected={len(selected)} frames={selected_frames:,} hours@10fps={selected_frames / 10 / 3600:.2f}"
    )
    print("selected frames by group:")
    for group, frames in sorted(Counter({g: sum(c.length for c in selected if c.group == g) for g in {c.group for c in selected}}).items()):
        print(f"  {group:24s} {frames:>10,} frames  {frames / 10 / 3600:7.2f} h")

    materialize_reports: list[dict[str, Any]] | None = None
    output_config_path: Path | None = None
    if args.apply:
        entries_by_path = {_display_path(Path(entry.source_path)): entry for entry in entries}
        materialize_reports = materialize_selected(
            selected,
            entries_by_path,
            output_root=output_root,
            force=bool(args.force),
        )
        cfg = build_output_config(base_cfg, selected, entries_by_path, output_root=output_root)
        if output_config.exists() and not args.force:
            raise FileExistsError(f"{output_config} exists; pass --force to replace it")
        output_config.parent.mkdir(parents=True, exist_ok=True)
        header = [
            "# Curated elite sharded trajectory h16 config generated by tools/data/curate_elite_trajectory_dataset.py.",
            "# DataEngine, VQA and non-sharded trajectory sources are excluded.",
            "# Recompute horizon-keyed norm stats for these materialized subset roots before long training.",
            "",
        ]
        output_config.write_text("\n".join(header) + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
        output_config_path = output_config
        print(f"materialized {len(materialize_reports)} dataset roots -> {_display_path(output_root)}")
        print(f"wrote config -> {_display_path(output_config)}")

    if not args.no_report:
        write_reports(
            report_dir,
            entries=entries,
            initial_skips=initial_skips,
            scan_skips=scan_skips,
            dataset_reports=dataset_reports,
            candidates=candidates,
            selected=selected,
            group_targets=group_targets,
            materialize_reports=materialize_reports,
            output_config_path=output_config_path,
        )
        print(f"report -> {_display_path(report_dir)}")

    if not args.apply:
        print("dry-run only; pass --apply to materialize symlink sharded trajectory roots and write the YAML config.")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(PROJECT_ROOT))
    raise SystemExit(main())
