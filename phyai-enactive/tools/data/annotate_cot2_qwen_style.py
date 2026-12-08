#!/usr/bin/env python3
"""Generate paper-style Qwen-RobotNav reasoning labels for ``extra.cot2``.

This script does not use the old ``extra.cot``.  By default it writes a JSONL
sidecar that can be inspected before materializing into the dataset.  Pass
``--apply`` to write the generated labels into ``extra.cot2`` in-place.

The official path follows the paper setup: select navigation decision samples
(start, final, and dominant action-category transition points), send historical
front-view frames, current available views, instruction, GT action label, and
trajectory statistics to a VLM, then save both a structured reasoning chain and
four QA supervision items. Non-selected rows are left untouched.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import yaml
from PIL import Image
from tqdm import tqdm


DST_COLUMN = "extra.cot2"
TASK_COL = "task_index"
FRAME_COL = "frame_index"
STATE_COL = "observation.state"
PREFERRED_VIDEO_KEYS = ("video.front", "video.right", "video.rear", "video.back", "video.left")
VIEW_LABELS = {
    "video.front": "Front",
    "front": "Front",
    "video.right": "Right",
    "right": "Right",
    "video.rear": "Back",
    "rear": "Back",
    "video.back": "Back",
    "back": "Back",
    "video.left": "Left",
    "left": "Left",
}
ACTION_LABELS_12 = (
    "slight turn left",
    "medium turn left",
    "large turn left",
    "slight turn right",
    "medium turn right",
    "large turn right",
    "forward and slight turn left",
    "forward and medium turn left",
    "forward and large turn left",
    "forward and slight turn right",
    "forward and medium turn right",
    "forward and large turn right",
    "straight forward",
    "stop",
)
DEFAULT_MIN_TRANSITION_GAP = 4
_VIDEO_READER_CACHE: dict[str, Any] = {}


@dataclass(frozen=True)
class DatasetEntry:
    root: Path
    dataset_type: str


@dataclass(frozen=True)
class Job:
    root: Path
    parquet: Path
    dataset_type: str
    task_map: dict[int, str]
    video_keys: tuple[str, ...]
    apply: bool
    overwrite: bool
    max_rows_per_file: int | None
    row_indices: tuple[int, ...] | None
    trajectory_horizon: int
    min_transition_gap: int
    api_base_url: str
    api_provider: str
    api_key_env: str
    api_model: str
    api_timeout: float
    api_max_retries: int
    api_history_frames: int
    api_image_max_side: int
    api_history_video_key: str
    strict_quality: bool
    skip_api_errors: bool
    resume_row_indices: frozenset[int]


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _resolve_path(path: str | Path, *, base_dir: Path) -> Path:
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = base_dir / p
    return p.resolve()


def _load_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return data


def _dataset_entries_from_config(config_path: Path) -> list[DatasetEntry]:
    from enactive.data.adapters import get_dataset_adapter

    raw = _load_yaml(config_path)
    datasets = raw.get("datasets")
    if not isinstance(datasets, list):
        raise ValueError(f"{config_path} must contain a datasets list")
    entries: list[DatasetEntry] = []
    for item in datasets:
        if not isinstance(item, dict) or not item.get("path"):
            continue
        adapter = get_dataset_adapter(item.get("adapter"))
        entries.append(
            DatasetEntry(
                root=_resolve_path(item["path"], base_dir=_repo_root()),
                dataset_type=str(adapter.implementation_key or adapter.name),
            )
        )
    return entries


def _dataset_entries(args: argparse.Namespace) -> list[DatasetEntry]:
    entries: list[DatasetEntry] = []
    if args.config is not None:
        entries.extend(_dataset_entries_from_config(_resolve_path(args.config, base_dir=_repo_root())))
    for root in args.dataset_root or []:
        entries.append(DatasetEntry(root=_resolve_path(root, base_dir=_repo_root()), dataset_type=""))
    seen: set[Path] = set()
    unique: list[DatasetEntry] = []
    for entry in entries:
        if entry.root in seen:
            continue
        seen.add(entry.root)
        unique.append(entry)
    if not unique:
        raise ValueError("Provide --config or at least one --dataset-root")
    return unique


def _parquet_files(root: Path) -> list[Path]:
    data_root = root / "data"
    if not data_root.exists():
        raise FileNotFoundError(f"missing data directory: {data_root}")
    return sorted(data_root.glob("chunk-*/*.parquet"))


def _load_info(root: Path) -> dict[str, Any]:
    path = root / "meta" / "info.json"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def _available_video_keys(root: Path) -> tuple[str, ...]:
    info = _load_info(root)
    features = info.get("features")
    if not isinstance(features, dict):
        return ("video.front",)
    available = {str(key) for key in features if str(key).startswith("video.")}
    if not available:
        return ("video.front",)
    ordered: list[str] = []
    for key in PREFERRED_VIDEO_KEYS:
        if key in available and key not in ordered:
            ordered.append(key)
    for key in sorted(available):
        if key not in ordered:
            ordered.append(key)
    return tuple(ordered)


def _parse_video_keys(raw: str, root: Path) -> tuple[str, ...]:
    raw = str(raw or "auto").strip()
    if not raw or raw.lower() == "auto":
        return _available_video_keys(root)
    keys = []
    for item in raw.split(","):
        key = item.strip()
        if not key:
            continue
        if not key.startswith("video."):
            key = "video." + key
        keys.append(key)
    return tuple(dict.fromkeys(keys)) or _available_video_keys(root)


def _parse_row_indices(raw: str | None) -> tuple[int, ...] | None:
    if raw is None or not str(raw).strip():
        return None
    out: list[int] = []
    for item in str(raw).split(","):
        item = item.strip()
        if not item:
            continue
        out.append(int(item))
    return tuple(dict.fromkeys(out))


def _view_label(video_key: str) -> str:
    return VIEW_LABELS.get(video_key, VIEW_LABELS.get(video_key.split(".", 1)[-1], video_key))


def _video_path_for_parquet(root: Path, parquet: Path, video_key: str) -> Path | None:
    info = _load_info(root)
    tpl = info.get("video_path")
    chunks_size = int(info.get("chunks_size", 1000))
    match = re.search(r"episode_(\d+)\.parquet$", parquet.name)
    if not tpl or not match:
        return None
    episode_index = int(match.group(1))
    video_key = str(video_key).strip() or "video.front"
    short_key = video_key.split(".", 1)[1] if video_key.startswith("video.") else video_key
    candidates = [video_key, short_key]
    for key in candidates:
        path = root / str(tpl).format(
            episode_chunk=episode_index // chunks_size,
            episode_index=episode_index,
            video_key=key,
        )
        if path.exists():
            return path
    return None


def _load_task_map(root: Path) -> dict[int, str]:
    path = root / "meta" / "tasks.jsonl"
    tasks: dict[int, str] = {}
    if not path.exists():
        return tasks
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            tasks[int(row["task_index"])] = str(row.get("task", ""))
    return tasks


def _task_text(raw: Any) -> str:
    text = str(raw or "").strip()
    if text.startswith("{"):
        try:
            payload = json.loads(text)
        except Exception:
            payload = None
        if isinstance(payload, dict) and isinstance(payload.get("task"), str):
            text = payload["task"]
    return " ".join(str(text).split())


def _parse_subtasks(raw: Any) -> list[dict[str, Any]]:
    text = str(raw or "").strip()
    if not text.startswith("{"):
        return []
    try:
        payload = json.loads(text)
    except Exception:
        return []
    if not isinstance(payload, dict):
        return []
    out: list[dict[str, Any]] = []
    for item in payload.get("sub_tasks") or []:
        if not isinstance(item, dict):
            continue
        task = _task_text(item.get("task", ""))
        rng = item.get("range")
        if not task or not isinstance(rng, list) or len(rng) < 2:
            continue
        try:
            start, end = int(rng[0]), int(rng[1])
        except Exception:
            continue
        if end < start:
            start, end = end, start
        out.append({"start": start, "end": end, "task": task})
    return out


def _as_state_array(df: pd.DataFrame) -> np.ndarray | None:
    if STATE_COL not in df.columns:
        return None
    try:
        return np.stack([np.asarray(v, dtype=np.float64)[:7] for v in df[STATE_COL].values])
    except Exception:
        return None


def _xy_yaw(states: np.ndarray | None, row_idx: int) -> tuple[float, float, float] | None:
    if states is None or row_idx < 0 or row_idx >= len(states):
        return None
    s = states[row_idx]
    if len(s) < 7:
        return None
    x, y = float(s[0]), float(s[1])
    qx, qy, qz, qw = map(float, s[3:7])
    yaw = math.degrees(math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz)))
    return x, y, yaw


def _future_row(row_idx: int, episode_len: int, horizon: int) -> int:
    return min(max(0, row_idx + max(1, horizon)), max(0, episode_len - 1))


def _delta_pose(states: np.ndarray | None, row_idx: int, horizon: int = 8) -> tuple[float, float, float, float]:
    cur = _xy_yaw(states, row_idx)
    fut = _xy_yaw(states, min(row_idx + horizon, len(states) - 1)) if states is not None else None
    if cur is None or fut is None:
        return 0.0, 0.0, 0.0, 0.0
    dx = fut[0] - cur[0]
    dy = fut[1] - cur[1]
    dist = math.hypot(dx, dy)
    dyaw = ((fut[2] - cur[2] + 180.0) % 360.0) - 180.0
    return dx, dy, dist, dyaw


def _trajectory_stats(states: np.ndarray | None, row_idx: int, episode_len: int, horizon: int) -> dict[str, Any]:
    future_idx = _future_row(row_idx, episode_len, horizon)
    dx, dy, endpoint_dist, dyaw = _delta_pose(states, row_idx, horizon)
    path_length = 0.0
    max_step = 0.0
    if states is not None and row_idx < len(states):
        end = min(future_idx, len(states) - 1)
        prev = _xy_yaw(states, row_idx)
        for idx in range(row_idx + 1, end + 1):
            cur = _xy_yaw(states, idx)
            if prev is None or cur is None:
                prev = cur
                continue
            step = math.hypot(cur[0] - prev[0], cur[1] - prev[1])
            path_length += step
            max_step = max(max_step, step)
            prev = cur
    remaining_ratio = (episode_len - 1 - row_idx) / max(1, episode_len - 1)
    progress_ratio = row_idx / max(1, episode_len - 1)
    return {
        "horizon": int(horizon),
        "future_row_index": int(future_idx),
        "endpoint_dx_m": round(dx, 4),
        "endpoint_dy_m": round(dy, 4),
        "endpoint_dist_m": round(endpoint_dist, 4),
        "path_length_m": round(path_length, 4),
        "max_step_m": round(max_step, 4),
        "yaw_change_deg": round(dyaw, 3),
        "progress_ratio": round(progress_ratio, 4),
        "remaining_ratio": round(remaining_ratio, 4),
        "near_episode_end": bool(row_idx >= max(0, episode_len - 2)),
    }


def _action_label_from_stats(stats: dict[str, Any]) -> tuple[str, bool]:
    dist = float(stats.get("endpoint_dist_m", 0.0))
    path_length = float(stats.get("path_length_m", 0.0))
    dyaw = float(stats.get("yaw_change_deg", 0.0))
    if bool(stats.get("near_episode_end")):
        return "stop", True
    if max(dist, path_length) < 0.05 and abs(dyaw) < 8.0:
        return "stop", True
    side = "left" if dyaw > 0 else "right"
    mag = abs(dyaw)
    if dist >= 0.10:
        if mag < 10.0:
            return "straight forward", False
        if mag < 30.0:
            return f"forward and slight turn {side}", False
        if mag < 75.0:
            return f"forward and medium turn {side}", False
        return f"forward and large turn {side}", False
    if mag < 20.0:
        return f"slight turn {side}", False
    if mag < 45.0:
        return f"medium turn {side}", False
    return f"large turn {side}", False


def _dominant_action_category(stats: dict[str, Any], action_label: str) -> str:
    if action_label == "stop" or bool(stats.get("near_episode_end")):
        return "stop"
    dist = float(stats.get("endpoint_dist_m", 0.0))
    path_length = float(stats.get("path_length_m", 0.0))
    if max(dist, path_length) >= 0.10:
        return "forward"
    return "turn"


def _action_label(states: np.ndarray | None, row_idx: int, episode_len: int, horizon: int = 8) -> tuple[str, bool]:
    stats = _trajectory_stats(states, row_idx, episode_len, horizon)
    return _action_label_from_stats(stats)


def _selected_subtask(subtasks: list[dict[str, Any]], step: int) -> tuple[int, dict[str, Any] | None]:
    if not subtasks:
        return -1, None
    selected = 0
    for idx, item in enumerate(subtasks):
        if int(item["start"]) > step:
            break
        selected = idx
    return selected, subtasks[selected]


def _progress_text(task: str, subtasks: list[dict[str, Any]], step: int, episode_len: int, stop: bool) -> str:
    if subtasks:
        idx, cur = _selected_subtask(subtasks, step)
        completed = [item["task"] for item in subtasks[: max(idx, 0)] if int(item["end"]) < step]
        if cur is None:
            remaining = task or "continue following the instruction"
        else:
            remaining_items = [item["task"] for item in subtasks[max(idx, 0):]]
            remaining = " Then ".join(remaining_items) if remaining_items else cur["task"]
        parts = []
        if completed:
            parts.append("Completed: " + " Then ".join(completed) + ".")
        parts.append("Current/remaining: " + remaining + ".")
        if stop:
            parts.append("The teacher future indicates this is a stop-ready point.")
        return " ".join(parts)
    ratio = step / max(1, episode_len - 1)
    phase = "early" if ratio < 0.25 else "middle" if ratio < 0.75 else "late"
    if stop:
        return "Completed or nearly completed the instruction; the teacher future indicates stop."
    return f"{phase} in the instruction. Continue following: {task or 'the current navigation goal'}."


def _history_indices(step: int, count: int = 4, *, include_current: bool = True) -> list[int]:
    if step <= 0:
        return [0] if include_current else []
    max_step = step if include_current else step - 1
    if count <= 1:
        return [max_step]
    return sorted(set(int(round(v)) for v in np.linspace(0, max_step, min(count, max_step + 1))))


def _paper_selected_rows(states: np.ndarray | None, episode_len: int, horizon: int, min_gap: int) -> list[int]:
    """Paper-style selected samples: start, final, and dominant-category transitions."""
    if episode_len <= 0:
        return []
    categories: list[str] = []
    for idx in range(episode_len):
        stats = _trajectory_stats(states, idx, episode_len, horizon)
        action = _action_label_from_stats(stats)[0]
        categories.append(_dominant_action_category(stats, action))
    selected = {0, episode_len - 1}
    last_transition = -10**9
    gap = max(1, int(min_gap))
    for idx in range(1, episode_len):
        if categories[idx] != categories[idx - 1] and idx - last_transition >= gap:
            selected.add(idx)
            last_transition = idx
    return sorted(idx for idx in selected if 0 <= idx < episode_len)


def _encode_image_data_url(frame: np.ndarray, *, max_side: int) -> str:
    image = Image.fromarray(np.asarray(frame).astype("uint8"))
    image = image.convert("RGB")
    if max_side > 0:
        w, h = image.size
        scale = min(1.0, float(max_side) / float(max(w, h)))
        if scale < 1.0:
            image = image.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))))
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=85)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _video_reader(path: Path) -> Any:
    cache_key = str(path)
    reader = _VIDEO_READER_CACHE.get(cache_key)
    if reader is not None:
        return reader
    import decord

    reader = decord.VideoReader(str(path), num_threads=1)
    _VIDEO_READER_CACHE[cache_key] = reader
    return reader


def _read_video_frames(path: Path, indices: list[int], *, max_side: int) -> list[tuple[int, str]]:
    if not indices:
        return []
    reader = _video_reader(path)
    last = max(0, len(reader) - 1)
    clipped = sorted(set(min(max(0, int(idx)), last) for idx in indices))
    frames = reader.get_batch(clipped)
    if hasattr(frames, "asnumpy"):
        frames = frames.asnumpy()
    return [
        (idx, _encode_image_data_url(frame, max_side=max_side))
        for idx, frame in zip(clipped, np.asarray(frames))
    ]


def _load_api_observation_content(job: Job, row_idx: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    history_key = job.api_history_video_key
    if not history_key.startswith("video."):
        history_key = "video." + history_key
    history_path = _video_path_for_parquet(job.root, job.parquet, history_key)
    content: list[dict[str, Any]] = []
    meta: dict[str, Any] = {
        "history_video_key": history_key,
        "history_frame_indices": [],
        "current_video_keys": [],
        "current_frame_index": int(row_idx),
        "missing_video_keys": [],
        "view_mode": "single_view",
    }

    history_indices = _history_indices(row_idx, job.api_history_frames, include_current=False)
    if history_path is not None and history_indices:
        content.append(
            {
                "type": "text",
                "text": (
                    f"Historical {_view_label(history_key)} observations, oldest to newest. "
                    "Use these only for route history and progress; current observations are listed next."
                ),
            }
        )
        for idx, image_url in _read_video_frames(history_path, history_indices, max_side=job.api_image_max_side):
            meta["history_frame_indices"].append(idx)
            content.extend(
                [
                    {"type": "text", "text": f"History frame {idx}, camera {_view_label(history_key)}."},
                    {"type": "image_url", "image_url": {"url": image_url, "detail": "low"}},
                ]
            )
    elif history_indices:
        meta["missing_video_keys"].append(history_key)

    current_keys: list[str] = []
    current_items: list[tuple[str, Path]] = []
    for key in job.video_keys:
        path = _video_path_for_parquet(job.root, job.parquet, key)
        if path is None:
            meta["missing_video_keys"].append(key)
            continue
        current_keys.append(key)
        current_items.append((key, path))
    meta["current_video_keys"] = current_keys
    if len(current_keys) >= 4:
        meta["view_mode"] = "four_view"
    elif len(current_keys) > 1:
        meta["view_mode"] = "multi_view"

    if current_items:
        content.append(
            {
                "type": "text",
                "text": (
                    f"Current observations at step {row_idx}. "
                    "Describe each listed view separately; do not invent missing views."
                ),
            }
        )
    for key, path in current_items:
        frames = _read_video_frames(path, [row_idx], max_side=job.api_image_max_side)
        if not frames:
            continue
        _, image_url = frames[0]
        content.extend(
            [
                {"type": "text", "text": f"Current frame {row_idx}, camera {_view_label(key)}."},
                {"type": "image_url", "image_url": {"url": image_url, "detail": "low"}},
            ]
        )
    return content, meta


def _trajectory_stats_text(stats: dict[str, Any]) -> str:
    return (
        f"horizon={stats.get('horizon')}, "
        f"endpoint=({float(stats.get('endpoint_dx_m', 0.0)):.2f}, {float(stats.get('endpoint_dy_m', 0.0)):.2f}) m, "
        f"endpoint_dist={float(stats.get('endpoint_dist_m', 0.0)):.2f} m, "
        f"path_length={float(stats.get('path_length_m', 0.0)):.2f} m, "
        f"yaw_change={float(stats.get('yaw_change_deg', 0.0)):.1f} deg, "
        f"progress={float(stats.get('progress_ratio', 0.0)):.2f}, "
        f"remaining={float(stats.get('remaining_ratio', 0.0)):.2f}"
    )


def _api_prompt(
    *,
    instruction: str,
    rule_payload: dict[str, Any],
    observation_meta: dict[str, Any],
    step: int,
    episode_len: int,
) -> str:
    view_mode = str(observation_meta.get("view_mode") or "single_view")
    current_keys = [str(v) for v in observation_meta.get("current_video_keys") or []]
    current_views = ", ".join(_view_label(key) for key in current_keys) or "none"
    history_frames = observation_meta.get("history_frame_indices") or []
    trajectory_stats = rule_payload.get("trajectory_stats") or {}
    return (
        "Generate a Qwen-RobotNav style structured navigation reasoning target for training.\n"
        "Use only the provided images, the instruction, the teacher action label, and trajectory statistics. "
        "Do not claim future-only visual evidence as currently visible. "
        "When a view is absent, do not describe it. Keep each field concise and grounded.\n\n"
        f"Instruction: {instruction}\n"
        f"Current step: {step}/{max(episode_len - 1, 0)}\n"
        f"Observation mode: {view_mode}\n"
        f"History frames: {history_frames}\n"
        f"Current views: {current_views}\n"
        f"Trajectory statistics: {_trajectory_stats_text(trajectory_stats)}\n"
        f"Teacher action label: {rule_payload.get('action_label')}\n"
        f"Teacher stop label: {'yes' if rule_payload.get('stop') else 'no'}\n\n"
        "Allowed action labels are exactly:\n"
        + ", ".join(ACTION_LABELS_12)
        + "\n\n"
        "Return strict JSON with exactly these keys:\n"
        "{\n"
        '  "history": "...",\n'
        '  "scene_analysis": "...",\n'
        '  "instruction_progress": "...",\n'
        '  "action_reasoning": "...",\n'
        '  "action_label": "...",\n'
        '  "stop": true/false,\n'
        '  "confidence": 0.0\n'
        "}\n"
    )


def _qa_supervision(payload: dict[str, Any], *, instruction: str, view_mode: str) -> list[dict[str, str]]:
    return [
        {
            "kind": "history",
            "question": (
                "Based on the historical front-view observations, summarize the route history and "
                "where the agent is in the journey."
            ),
            "answer": str(payload.get("history", "")).strip(),
        },
        {
            "kind": "scene_analysis",
            "question": (
                f"Analyze the current visual observation ({view_mode}). Describe only visible evidence "
                "that is relevant to navigation."
            ),
            "answer": str(payload.get("scene_analysis", "")).strip(),
        },
        {
            "kind": "instruction_progress",
            "question": f"Given the instruction, what has been completed and what remains? Instruction: {instruction}",
            "answer": str(payload.get("instruction_progress", "")).strip(),
        },
        {
            "kind": "action_reasoning",
            "question": "Given the history, current scene, instruction progress, and teacher action class, what should the next action be?",
            "answer": str(payload.get("action_reasoning", "")).strip()
            + f"\nAction Label: {str(payload.get('action_label', '')).strip()}"
            + f"\nStop: {'yes' if bool(payload.get('stop', False)) else 'no'}",
        },
    ]


def _structured_text_from_payload(payload: dict[str, Any]) -> str:
    return "\n".join(
        [
            f"History: {str(payload.get('history', '')).strip()}",
            f"Scene Analysis: {str(payload.get('scene_analysis', '')).strip()}",
            f"Instruction Progress: {str(payload.get('instruction_progress', '')).strip()}",
            f"Action Reasoning: {str(payload.get('action_reasoning', '')).strip()}",
            f"Action Label: {str(payload.get('action_label', '')).strip()}",
            f"Stop: {'yes' if bool(payload.get('stop', False)) else 'no'}",
        ]
    )


def _extract_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
    except Exception:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise
        data = json.loads(match.group(0))
    if not isinstance(data, dict):
        raise ValueError("API response JSON is not an object")
    return data


def _anthropic_content_from_openai(content: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in content:
        if item.get("type") != "image_url":
            out.append(item)
            continue
        url = ((item.get("image_url") or {}).get("url") or "").strip()
        match = re.match(r"data:([^;]+);base64,(.*)$", url, re.DOTALL)
        if not match:
            continue
        out.append(
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": match.group(1),
                    "data": match.group(2),
                },
            }
        )
    return out


def _extract_anthropic_text(data: dict[str, Any]) -> str:
    parts: list[str] = []
    for block in data.get("content") or []:
        if isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text") or ""))
    return "\n".join(part for part in parts if part.strip())


def _call_api(job: Job, *, prompt: str, images: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    api_key = os.environ.get(job.api_key_env)
    if not api_key:
        raise RuntimeError(f"missing API key env var: {job.api_key_env}")
    provider = job.api_provider.strip().lower()
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    content.extend(images)
    if provider == "anthropic":
        url = job.api_base_url.rstrip("/") + "/messages"
        payload = {
            "model": job.api_model,
            "messages": [{"role": "user", "content": _anthropic_content_from_openai(content)}],
            "temperature": 0.1,
            "max_tokens": 1024,
        }
        headers = {
            "Authorization": f"Bearer {api_key}",
            "X-Api-Key": api_key,
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "anthropic-beta": (
                "claude-code-20250219,oauth-2025-04-20,"
                "interleaved-thinking-2025-05-14,fine-grained-tool-streaming-2025-05-14"
            ),
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "claude-cli/2.1.178",
            "X-Claude-Code-Session-Id": "enactive-cot2-annotation",
        }
    elif provider == "openai":
        url = job.api_base_url.rstrip("/") + "/chat/completions"
        payload = {
            "model": job.api_model,
            "messages": [
                {
                    "role": "user",
                    "content": content,
                }
            ],
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
        }
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    else:
        raise ValueError(f"unsupported api provider: {job.api_provider}")
    last_error: Exception | None = None
    for attempt in range(max(1, job.api_max_retries)):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=job.api_timeout)
            if resp.status_code == 429 or 500 <= resp.status_code < 600:
                retry_after = resp.headers.get("retry-after")
                try:
                    delay = float(retry_after) if retry_after else 0.0
                except Exception:
                    delay = 0.0
                if delay <= 0:
                    base_delay = 8.0 if resp.status_code == 429 else 2.0
                    delay = min(300.0, base_delay * (2**attempt))
                if attempt + 1 < max(1, job.api_max_retries):
                    time.sleep(delay)
                    continue
            resp.raise_for_status()
            data = resp.json()
            if provider == "anthropic":
                text = _extract_anthropic_text(data)
            else:
                text = data["choices"][0]["message"]["content"]
            usage = data.get("usage")
            return _extract_json_object(text), usage if isinstance(usage, dict) else {}
        except Exception as exc:
            last_error = exc
            if attempt + 1 < max(1, job.api_max_retries):
                time.sleep(min(8.0, 1.5 ** attempt))
    assert last_error is not None
    raise last_error


def _normalize_action_label(raw: Any, fallback: str) -> str:
    text = " ".join(str(raw or "").strip().lower().replace("_", " ").replace("-", " ").split())
    aliases = {
        "forward": "straight forward",
        "move forward": "straight forward",
        "straight": "straight forward",
        "turn left": "medium turn left",
        "left": "medium turn left",
        "turn right": "medium turn right",
        "right": "medium turn right",
    }
    text = aliases.get(text, text)
    if text in ACTION_LABELS_12:
        return text
    for label in ACTION_LABELS_12:
        if label in text:
            return label
    return fallback


def _validate_payload(
    payload: dict[str, Any],
    *,
    rule_payload: dict[str, Any],
    observation_meta: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    normalized = dict(payload)
    expected_action = str(rule_payload.get("action_label") or "")
    expected_stop = bool(rule_payload.get("stop"))
    normalized["action_label"] = _normalize_action_label(normalized.get("action_label"), expected_action)
    if "stop" not in normalized:
        normalized["stop"] = expected_stop
    if isinstance(normalized.get("stop"), str):
        normalized["stop"] = str(normalized["stop"]).strip().lower() in {"true", "yes", "1", "stop"}
    returned_action = str(normalized.get("action_label") or "")
    returned_stop = bool(normalized.get("stop"))

    issues: list[str] = []
    warnings: list[str] = []
    for key in ("history", "scene_analysis", "instruction_progress", "action_reasoning"):
        if not str(normalized.get(key, "")).strip():
            if key == "history" and not (observation_meta.get("history_frame_indices") or []):
                normalized[key] = "No prior frames."
            else:
                issues.append(f"empty_{key}")
    if returned_action != expected_action:
        warnings.append(f"corrected_action_label:{returned_action}->{expected_action}")
        normalized["action_label"] = expected_action
    if returned_stop != expected_stop:
        warnings.append(f"corrected_stop:{returned_stop}->{expected_stop}")
        normalized["stop"] = expected_stop

    scene = str(normalized.get("scene_analysis", "")).lower()
    current_keys = [str(v) for v in observation_meta.get("current_video_keys") or []]
    present_views = {_view_label(key).lower() for key in current_keys}
    absent_view_words = {
        "front": "Front",
        "right": "Right",
        "back": "Back",
        "rear": "Back",
        "left": "Left",
    }
    for word, label in absent_view_words.items():
        if label.lower() in present_views:
            continue
        view_patterns = (
            rf"\b{word}\s*(?:view|camera|observation)\b",
            rf"\b{word}\s*(?:shows|contains|has|sees)\b",
            rf"\b{word}\s*:",
        )
        if any(re.search(pattern, scene) for pattern in view_patterns):
            warnings.append(f"mentions_missing_{label.lower()}_view")

    try:
        confidence = float(normalized.get("confidence", 0.0))
    except Exception:
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))
    normalized["confidence"] = confidence
    normalized["trajectory_stats"] = rule_payload.get("trajectory_stats") or {}
    normalized["observation_meta"] = observation_meta

    quality = {
        "ok": not issues,
        "issues": sorted(set(issues)),
        "expected_action_label": expected_action,
        "expected_stop": expected_stop,
        "returned_action_label": returned_action,
        "returned_stop": returned_stop,
        "final_action_label": normalized.get("action_label"),
        "final_stop": bool(normalized.get("stop")),
        "confidence": confidence,
        "warnings": sorted(set(warnings)),
    }
    normalized["quality"] = quality
    return normalized, quality


def _structured_cot(
    *,
    task: str,
    subtasks: list[dict[str, Any]],
    row_idx: int,
    frame_index: int,
    episode_len: int,
    states: np.ndarray | None,
    horizon: int,
) -> dict[str, Any]:
    stats = _trajectory_stats(states, row_idx, episode_len, horizon)
    action, stop = _action_label_from_stats(stats)
    history = (
        f"Observed navigation history at front-view rows {_history_indices(row_idx, 8)}; "
        f"current row is {row_idx}/{max(episode_len - 1, 0)} and frame_index is {frame_index}."
    )
    scene = (
        "Use the current observation views and visual history to localize visible landmarks. "
        "No future visual evidence is assumed; absent views must not be described."
    )
    progress = _progress_text(task, subtasks, frame_index, episode_len, stop)
    reason = (
        f"Teacher future motion class is {action}; trajectory statistics are "
        f"{_trajectory_stats_text(stats)}. "
        f"Stop: {'yes' if stop else 'no'}."
    )
    return {
        "history": history,
        "scene_analysis": scene,
        "instruction_progress": progress,
        "action_reasoning": reason,
        "action_label": action,
        "stop": stop,
        "confidence": 1.0,
        "trajectory_stats": stats,
        "quality": {"ok": True, "issues": [], "source": "rule"},
    }


def _update_metadata(root: Path, *, apply: bool) -> dict[str, Any]:
    info_path = root / "meta" / "info.json"
    modality_path = root / "meta" / "modality.json"
    info_changed = False
    modality_changed = False

    if info_path.exists():
        info = json.loads(info_path.read_text(encoding="utf-8"))
        features = info.setdefault("features", {})
        if DST_COLUMN not in features:
            features[DST_COLUMN] = {"dtype": "string", "shape": [1], "names": None}
            info_changed = True
        if apply and info_changed:
            info_path.write_text(json.dumps(info, indent=4, ensure_ascii=False) + "\n", encoding="utf-8")

    modality = {}
    if modality_path.exists():
        modality = json.loads(modality_path.read_text(encoding="utf-8"))
    extra = modality.get("extra")
    if not isinstance(extra, list):
        extra = []
    if DST_COLUMN not in extra:
        extra.append(DST_COLUMN)
        modality["extra"] = extra
        modality_changed = True
    if apply and modality_changed:
        modality_path.write_text(json.dumps(modality, indent=4, ensure_ascii=False) + "\n", encoding="utf-8")

    return {"dataset": str(root), "info_changed": info_changed, "modality_changed": modality_changed}


def _load_resume_rows(path: Path, entries: list[DatasetEntry]) -> dict[tuple[str, str], frozenset[int]]:
    if not path.exists():
        return {}
    dataset_keys: dict[str, str] = {}
    for entry in entries:
        root = entry.root.resolve()
        canonical = str(root)
        dataset_keys[canonical] = canonical
        dataset_keys[entry.root.name] = canonical
        dataset_keys[str(entry.root)] = canonical
        dataset_keys[str(root)] = canonical

    rows: dict[tuple[str, str], set[int]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except Exception:
                continue
            if not isinstance(record, dict):
                continue
            dataset = record.get("dataset") or record.get("dataset_root") or record.get("dataset_name")
            canonical = dataset_keys.get(str(dataset))
            if canonical is None:
                continue
            file_value = record.get("relative_file") or record.get("file")
            row_index = record.get("row_index")
            if file_value is None or row_index is None:
                continue
            rel_file = str(Path(str(file_value)))
            if rel_file.startswith("data/"):
                rel_file = str(Path(rel_file).relative_to("data"))
            rows.setdefault((canonical, rel_file), set()).add(int(row_index))
    return {key: frozenset(value) for key, value in rows.items()}


def _process_one(job: Job) -> dict[str, Any]:
    df = pd.read_parquet(job.parquet)
    episode_len = len(df)
    states = _as_state_array(df)
    if DST_COLUMN not in df.columns:
        df[DST_COLUMN] = ""
    if job.row_indices is not None:
        candidate_rows = [idx for idx in job.row_indices if 0 <= idx < episode_len]
    else:
        candidate_rows = _paper_selected_rows(states, episode_len, job.trajectory_horizon, job.min_transition_gap)
        if job.max_rows_per_file is not None:
            candidate_rows = candidate_rows[: max(0, int(job.max_rows_per_file))]
    if job.resume_row_indices:
        candidate_rows = [idx for idx in candidate_rows if idx not in job.resume_row_indices]

    out_rows: list[dict[str, Any]] = []
    qa_rows: list[dict[str, Any]] = []
    nonempty = 0
    written = 0
    skipped = 0
    api_errors = 0
    quality_failed = 0
    for row_idx in candidate_rows:
        existing = str(df[DST_COLUMN].iloc[row_idx] or "").strip()
        if existing and not job.overwrite:
            nonempty += 1
            continue
        task_index = int(df[TASK_COL].iloc[row_idx]) if TASK_COL in df.columns else -1
        raw_task = job.task_map.get(task_index, "")
        subtasks = _parse_subtasks(raw_task)
        frame = int(df[FRAME_COL].iloc[row_idx]) if FRAME_COL in df.columns else row_idx
        instruction = _task_text(raw_task)
        rule_structured = _structured_cot(
            task=_task_text(raw_task),
            subtasks=subtasks,
            row_idx=row_idx,
            frame_index=frame,
            episode_len=episode_len,
            states=states,
            horizon=job.trajectory_horizon,
        )
        observation_meta: dict[str, Any] = {
            "history_video_key": job.api_history_video_key,
            "history_frame_indices": _history_indices(row_idx, job.api_history_frames, include_current=False),
            "current_video_keys": list(job.video_keys),
            "current_frame_index": int(row_idx),
            "missing_video_keys": [],
            "view_mode": "four_view" if len(job.video_keys) >= 4 else "multi_view" if len(job.video_keys) > 1 else "single_view",
        }
        structured = rule_structured
        api_error = ""
        api_usage: dict[str, Any] = {}
        api_image_count = 0
        quality: dict[str, Any] = dict(rule_structured.get("quality") or {})
        annotation_source = "api"
        try:
            observation_content, observation_meta = _load_api_observation_content(job, row_idx)
            api_image_count = sum(1 for item in observation_content if item.get("type") == "image_url")
            rule_structured["observation_meta"] = observation_meta
            api_payload, api_usage = _call_api(
                job,
                prompt=_api_prompt(
                    instruction=instruction,
                    rule_payload=rule_structured,
                    observation_meta=observation_meta,
                    step=frame,
                    episode_len=episode_len,
                ),
                images=observation_content,
            )
            structured, quality = _validate_payload(
                api_payload,
                rule_payload=rule_structured,
                observation_meta=observation_meta,
            )
            if not bool(quality.get("ok")):
                quality_failed += 1
                if job.strict_quality:
                    raise RuntimeError(f"API quality check failed: {quality.get('issues')}")
                skipped += 1
                continue
            text = _structured_text_from_payload(structured)
        except Exception as exc:
            api_error = str(exc)
            api_errors += 1
            if job.strict_quality and not job.skip_api_errors:
                raise
            skipped += 1
            continue
        df.at[row_idx, DST_COLUMN] = text
        written += 1
        if text.strip():
            nonempty += 1
        qa_supervision = _qa_supervision(
            structured,
            instruction=instruction,
            view_mode=str((structured.get("observation_meta") or observation_meta).get("view_mode", "single_view")),
        )
        base_record = {
            "dataset": str(job.root),
            "dataset_name": job.root.name,
            "dataset_type": job.dataset_type,
            "file": str(job.parquet.relative_to(job.root / "data")),
            "relative_file": str(Path("data") / job.parquet.relative_to(job.root / "data")),
            "episode_index": int(df["episode_index"].iloc[row_idx]) if "episode_index" in df.columns else None,
            "frame_index": frame,
            "row_index": row_idx,
            "task_index": task_index,
            "instruction": instruction,
            "annotation_mode": "paper_api",
            "annotation_source": annotation_source,
            "api_error": api_error,
            "api_usage": api_usage,
            "api_image_count": api_image_count,
            "quality": structured.get("quality") or quality,
            "observation_meta": structured.get("observation_meta") or observation_meta,
            "trajectory_stats": structured.get("trajectory_stats") or rule_structured.get("trajectory_stats"),
        }
        out_rows.append(
            {
                **base_record,
                "structured_cot": structured,
                "qa_supervision": qa_supervision,
                DST_COLUMN: text,
            }
        )
        for qa_index, qa in enumerate(qa_supervision):
            qa_rows.append(
                {
                    **base_record,
                    "qa_index": qa_index,
                    "qa_kind": qa["kind"],
                    "question": qa["question"],
                    "answer": qa["answer"],
                }
            )

    if job.apply and written > 0:
        df.to_parquet(job.parquet, index=False)

    return {
        "file": str(job.parquet),
        "rows": episode_len,
        "processed_rows": len(candidate_rows),
        "written_rows": written if job.apply else 0,
        "generated_rows": written,
        "skipped_rows": skipped,
        "nonempty": nonempty,
        "api_errors": api_errors,
        "quality_failed": quality_failed,
        "fallback_rows": 0,
        "records": out_rows,
        "qa_records": qa_rows,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--dataset-root", type=Path, action="append", default=None)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--qa-output-jsonl", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-files-per-dataset", type=int, default=None)
    parser.add_argument("--max-rows-per-file", type=int, default=None, help="Limit selected paper samples per episode.")
    parser.add_argument("--row-indices", default=None, help="Comma-separated row indices to process in each selected episode.")
    parser.add_argument("--trajectory-horizon", type=int, default=8)
    parser.add_argument("--min-transition-gap", type=int, default=DEFAULT_MIN_TRANSITION_GAP)
    parser.add_argument("--api-base-url", default=os.environ.get("COT2_API_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--api-provider", choices=("openai", "anthropic"), default=os.environ.get("COT2_API_PROVIDER", "openai"))
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--api-model", default=os.environ.get("COT2_API_MODEL", "gpt-4o-mini"))
    parser.add_argument("--api-timeout", type=float, default=60.0)
    parser.add_argument("--api-max-retries", type=int, default=3)
    parser.add_argument("--api-history-frames", type=int, default=8)
    parser.add_argument("--api-image-max-side", type=int, default=384)
    parser.add_argument("--api-video-key", "--api-video-keys", dest="api_video_keys", default="auto")
    parser.add_argument("--api-history-video-key", default="video.front")
    parser.add_argument("--no-strict-quality", action="store_true", help="Skip failed API/quality rows instead of raising.")
    parser.add_argument("--skip-api-errors", action="store_true", help="Skip API/network failures instead of aborting.")
    parser.add_argument("--no-progress", action="store_true", help="Disable tqdm progress output.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Append to an existing sidecar and skip already recorded rows.")
    parser.add_argument("--apply", action="store_true", help="Write generated labels into extra.cot2.")
    parser.add_argument("--report", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    entries = _dataset_entries(args)
    output_path = _resolve_path(args.output_jsonl, base_dir=_repo_root())
    output_path.parent.mkdir(parents=True, exist_ok=True)
    resume_rows = _load_resume_rows(output_path, entries) if args.resume else {}
    jobs: list[Job] = []
    metadata = []
    for entry in entries:
        files = _parquet_files(entry.root)
        if args.max_files_per_dataset is not None:
            files = files[: max(0, int(args.max_files_per_dataset))]
        task_map = _load_task_map(entry.root)
        video_keys = _parse_video_keys(str(args.api_video_keys), entry.root)
        metadata.append(_update_metadata(entry.root, apply=bool(args.apply)))
        for parquet in files:
            jobs.append(
                Job(
                    root=entry.root,
                    parquet=parquet,
                    dataset_type=entry.dataset_type,
                    task_map=task_map,
                    video_keys=video_keys,
                    apply=bool(args.apply),
                    overwrite=bool(args.overwrite),
                    max_rows_per_file=args.max_rows_per_file,
                    row_indices=_parse_row_indices(args.row_indices),
                    trajectory_horizon=max(1, int(args.trajectory_horizon)),
                    min_transition_gap=max(1, int(args.min_transition_gap)),
                    api_base_url=str(args.api_base_url),
                    api_provider=str(args.api_provider),
                    api_key_env=str(args.api_key_env),
                    api_model=str(args.api_model),
                    api_timeout=float(args.api_timeout),
                    api_max_retries=int(args.api_max_retries),
                    api_history_frames=int(args.api_history_frames),
                    api_image_max_side=int(args.api_image_max_side),
                    api_history_video_key=str(args.api_history_video_key),
                    strict_quality=not bool(args.no_strict_quality),
                    skip_api_errors=bool(args.skip_api_errors),
                    resume_row_indices=resume_rows.get(
                        (str(entry.root.resolve()), str(parquet.relative_to(entry.root / "data"))),
                        frozenset(),
                    ),
                )
            )

    aggregate = {
        "datasets": len(entries),
        "files": 0,
        "rows": 0,
        "processed_rows": 0,
        "generated_rows": 0,
        "written_rows": 0,
        "skipped_rows": 0,
        "nonempty": 0,
        "qa_rows": 0,
        "api_errors": 0,
        "quality_failed": 0,
        "fallback_rows": 0,
        "api_images": 0,
        "api_prompt_tokens": 0,
        "api_completion_tokens": 0,
        "api_total_tokens": 0,
    }
    qa_output_path = _resolve_path(args.qa_output_jsonl, base_dir=_repo_root()) if args.qa_output_jsonl else None
    qa_out = None
    if qa_output_path is not None:
        qa_output_path.parent.mkdir(parents=True, exist_ok=True)
        qa_out = qa_output_path.open("a" if args.resume else "w", encoding="utf-8")

    max_workers = max(1, int(args.workers))
    with output_path.open("a" if args.resume else "w", encoding="utf-8") as out:
        if max_workers == 1:
            iterator = (_process_one(job) for job in jobs)
            pool = None
        else:
            pool = ProcessPoolExecutor(max_workers=max_workers)
            pending = set()
            job_iter = iter(jobs)
            max_pending = max_workers * 4

            def submit_more() -> None:
                while len(pending) < max_pending:
                    try:
                        job = next(job_iter)
                    except StopIteration:
                        break
                    pending.add(pool.submit(_process_one, job))

            def bounded_results():
                submit_more()
                while pending:
                    for future in as_completed(pending):
                        pending.remove(future)
                        try:
                            yield future.result()
                        except Exception as exc:
                            if not args.skip_api_errors:
                                raise
                            yield {
                                "file": "",
                                "rows": 0,
                                "processed_rows": 0,
                                "written_rows": 0,
                                "generated_rows": 0,
                                "skipped_rows": 1,
                                "nonempty": 0,
                                "api_errors": 1,
                                "quality_failed": 0,
                                "fallback_rows": 0,
                                "records": [],
                                "qa_records": [],
                                "worker_error": str(exc),
                            }
                        submit_more()
                        break

            iterator = bounded_results()
        progress = None
        try:
            if not args.no_progress:
                progress = tqdm(
                    total=len(jobs),
                    desc="cot2 annotate",
                    unit="file",
                    dynamic_ncols=True,
                    mininterval=1.0,
                )
            for result in iterator:
                aggregate["files"] += 1
                aggregate["rows"] += int(result["rows"])
                aggregate["processed_rows"] += int(result["processed_rows"])
                aggregate["generated_rows"] += int(result["generated_rows"])
                aggregate["written_rows"] += int(result["written_rows"])
                aggregate["skipped_rows"] += int(result["skipped_rows"])
                aggregate["nonempty"] += int(result["nonempty"])
                aggregate["qa_rows"] += len(result["qa_records"])
                aggregate["api_errors"] += int(result["api_errors"])
                aggregate["quality_failed"] += int(result["quality_failed"])
                aggregate["fallback_rows"] += int(result["fallback_rows"])
                for record in result["records"]:
                    usage = record.get("api_usage") or {}
                    aggregate["api_images"] += int(record.get("api_image_count") or 0)
                    aggregate["api_prompt_tokens"] += int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
                    aggregate["api_completion_tokens"] += int(
                        usage.get("completion_tokens") or usage.get("output_tokens") or 0
                    )
                    aggregate["api_total_tokens"] += int(usage.get("total_tokens") or 0)
                for record in result["records"]:
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                out.flush()
                if qa_out is not None:
                    for record in result["qa_records"]:
                        qa_out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    qa_out.flush()
                if progress is not None:
                    progress.update(1)
                    progress.set_postfix(
                        {
                            "gen": aggregate["generated_rows"],
                            "skip": aggregate["skipped_rows"],
                            "api_err": aggregate["api_errors"],
                            "q_fail": aggregate["quality_failed"],
                        }
                    )
        finally:
            if progress is not None:
                progress.close()
            if pool is not None:
                pool.shutdown()
            if qa_out is not None:
                qa_out.close()

    report = {
        "apply": bool(args.apply),
        "overwrite": bool(args.overwrite),
        "resume": bool(args.resume),
        "mode": "paper_api",
        "trajectory_horizon": max(1, int(args.trajectory_horizon)),
        "min_transition_gap": max(1, int(args.min_transition_gap)),
        "api_video_keys": str(args.api_video_keys),
        "api_history_video_key": str(args.api_history_video_key),
        "strict_quality": not bool(args.no_strict_quality),
        "output_jsonl": str(output_path),
        "qa_output_jsonl": str(qa_output_path) if qa_output_path is not None else None,
        **aggregate,
        "metadata": metadata,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.report:
        report_path = _resolve_path(args.report, base_dir=_repo_root())
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
