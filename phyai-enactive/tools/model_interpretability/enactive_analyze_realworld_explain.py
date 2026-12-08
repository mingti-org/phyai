#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import html
import json
import math
from concurrent.futures import ThreadPoolExecutor
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ACTION_NAMES = {
    0: "stop",
    1: "forward",
    2: "turn_left",
    3: "turn_right",
}

ACTION_LATERAL_DIRECTIONS = ("left", "right", "center", "unavailable")
ATTENTION_LATERAL_DIRECTIONS = ("left", "right", "tie", "unavailable")

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


@dataclass
class StepRecord:
    episode_dir: Path
    sample_dir: Path
    step_id: int
    act_call_index: int
    instruction: str
    metadata: dict[str, Any]
    tokens: dict[str, Any]
    token_importance: dict[str, Any]


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _safe_name(text: str, fallback: str = "episode") -> str:
    text = str(text or "").strip()
    if not text:
        text = fallback
    text = re.sub(r"[^\w\u4e00-\u9fff.-]+", "_", text, flags=re.UNICODE)
    return text[:120] or fallback


def _episode_id_from_metadata(meta: dict[str, Any], episode_dir: Path) -> str:
    return str(meta.get("episode_id") or episode_dir.name)


def _instruction(meta: dict[str, Any]) -> str:
    prompt = meta.get("prompt") or {}
    return str(prompt.get("original_instruction") or prompt.get("instruction") or meta.get("instruction") or "")


def _step_id(meta: dict[str, Any], sample_dir: Path) -> int:
    if meta.get("step_id") is not None:
        return int(meta["step_id"])
    m = re.search(r"sample_(\d+)", sample_dir.name)
    return int(m.group(1)) if m else 0


def _act_call_index(meta: dict[str, Any], step_id: int) -> int:
    if meta.get("act_call_index") is not None:
        return int(meta["act_call_index"])
    return step_id


def _decision(meta: dict[str, Any]) -> dict[str, Any]:
    return meta.get("decision") or {}


def _response_extra(meta: dict[str, Any]) -> dict[str, Any]:
    dec = _decision(meta)
    extra = dec.get("response_extra")
    return extra if isinstance(extra, dict) else {}


def _trajectory(meta: dict[str, Any]) -> list[list[float]]:
    extra = _response_extra(meta)
    traj = extra.get("trajectory")
    if isinstance(traj, list):
        return traj
    dec = _decision(meta)
    traj = dec.get("trajectory")
    return traj if isinstance(traj, list) else []


def _endpoint_metrics(traj: list[list[float]]) -> dict[str, float]:
    if not traj:
        return {
            "endpoint_x": float("nan"),
            "endpoint_y": float("nan"),
            "endpoint_dist": float("nan"),
            "endpoint_yaw_deg": float("nan"),
            "path_len": 0.0,
            "mean_y": float("nan"),
            "max_abs_y": float("nan"),
        }
    pts = np.array([[float(p[0]), float(p[1])] for p in traj if len(p) >= 2], dtype=np.float32)
    yaws = [float(p[3]) for p in traj if len(p) >= 4]
    if len(pts) == 0:
        return {
            "endpoint_x": float("nan"),
            "endpoint_y": float("nan"),
            "endpoint_dist": float("nan"),
            "endpoint_yaw_deg": float("nan"),
            "path_len": 0.0,
            "mean_y": float("nan"),
            "max_abs_y": float("nan"),
        }
    diffs = np.diff(pts, axis=0)
    path_len = float(np.linalg.norm(diffs, axis=1).sum()) if len(pts) > 1 else 0.0
    end = pts[-1]
    return {
        "endpoint_x": float(end[0]),
        "endpoint_y": float(end[1]),
        "endpoint_dist": float(np.linalg.norm(end)),
        "endpoint_yaw_deg": float(yaws[-1]) if yaws else float("nan"),
        "path_len": path_len,
        "mean_y": float(np.mean(pts[:, 1])),
        "max_abs_y": float(np.max(np.abs(pts[:, 1]))),
    }


def _lateral_direction(value: float) -> str:
    if not math.isfinite(value):
        return "unavailable"
    if value > 0:
        return "left"
    if value < 0:
        return "right"
    return "center"


def _attention_winner(left_value: float, right_value: float) -> str:
    if not math.isfinite(left_value) or not math.isfinite(right_value):
        return "unavailable"
    if left_value > right_value:
        return "left"
    if left_value < right_value:
        return "right"
    return "tie"


def _direction_match(action_direction: str, attention_direction: str) -> bool | None:
    if action_direction not in {"left", "right"} or attention_direction not in {"left", "right"}:
        return None
    return action_direction == attention_direction


def _empty_relation_crosstab() -> dict[str, dict[str, int]]:
    return {
        attention_direction: {action_direction: 0 for action_direction in ACTION_LATERAL_DIRECTIONS}
        for attention_direction in ATTENTION_LATERAL_DIRECTIONS
    }


def _finalize_relation(crosstab: dict[str, dict[str, int]]) -> dict[str, Any]:
    same = crosstab["left"]["left"] + crosstab["right"]["right"]
    opposite = crosstab["left"]["right"] + crosstab["right"]["left"]
    total = sum(sum(action_counts.values()) for action_counts in crosstab.values())
    comparable = same + opposite
    return {
        "crosstab": crosstab,
        "same_direction_steps": same,
        "opposite_direction_steps": opposite,
        "other_steps": total - comparable,
        "same_direction_percent": 100.0 * same / comparable if comparable else None,
        "opposite_direction_percent": 100.0 * opposite / comparable if comparable else None,
    }


def _summarize_left_right_action_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    max_crosstab = _empty_relation_crosstab()
    mean_crosstab = _empty_relation_crosstab()
    for row in rows:
        action_direction = row["action_output"]["lateral_direction"]
        attention = row["left_right_attention"]
        max_crosstab[attention["max_winner"]][action_direction] += 1
        mean_crosstab[attention["mean_winner"]][action_direction] += 1
    return {
        "total_steps": len(rows),
        "max_relation": _finalize_relation(max_crosstab),
        "mean_relation": _finalize_relation(mean_crosstab),
    }


def _merge_left_right_action_summaries(episode_summaries: list[dict[str, Any]]) -> dict[str, Any]:
    max_crosstab = _empty_relation_crosstab()
    mean_crosstab = _empty_relation_crosstab()
    total_steps = 0
    for summary in episode_summaries:
        relation_summary = summary["left_right_action_summary"]
        total_steps += int(relation_summary["total_steps"])
        for attention_direction in ATTENTION_LATERAL_DIRECTIONS:
            for action_direction in ACTION_LATERAL_DIRECTIONS:
                max_crosstab[attention_direction][action_direction] += int(
                    relation_summary["max_relation"]["crosstab"][attention_direction][action_direction]
                )
                mean_crosstab[attention_direction][action_direction] += int(
                    relation_summary["mean_relation"]["crosstab"][attention_direction][action_direction]
                )
    return {
        "total_episodes": len(episode_summaries),
        "total_steps": total_steps,
        "max_relation": _finalize_relation(max_crosstab),
        "mean_relation": _finalize_relation(mean_crosstab),
    }


def _load_pt(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu")
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


def _discrete_info(sample_dir: Path) -> tuple[int | None, list[float]]:
    pred_path = sample_dir / "discrete_action_pred.pt"
    logits_path = sample_dir / "discrete_action_logits.pt"
    pred: int | None = None
    logits: list[float] = []
    if pred_path.exists():
        obj = _load_pt(pred_path)
        if torch.is_tensor(obj) and obj.numel() > 0:
            pred = int(obj.flatten()[0].item())
    if logits_path.exists():
        obj = _load_pt(logits_path)
        if torch.is_tensor(obj) and obj.numel() > 0:
            logits = [float(x) for x in obj.flatten().float().tolist()]
    return pred, logits


def _episode_video_path(episode_dir: Path) -> Path | None:
    videos = sorted(episode_dir.glob("episode_video_*.mp4"))
    return videos[-1] if videos else None


def _episode_traj_path(episode_dir: Path) -> Path | None:
    paths = sorted(episode_dir.glob("episode_traj_*.png"))
    return paths[-1] if paths else None


def _episode_snapshot_dir(root: Path, episode_id: str, instruction: str) -> Path | None:
    candidates = []
    for d in root.glob(f"{episode_id}*"):
        if not d.is_dir():
            continue
        if (d / "frames").exists() or (d / "enactive_inputs").exists() or (d / "episode_traj_*.png").exists():
            candidates.append(d)
    if not candidates:
        return None
    with_instruction = [d for d in candidates if instruction and instruction in d.name]
    if with_instruction:
        return sorted(with_instruction, key=lambda p: p.stat().st_mtime)[-1]
    rich = [d for d in candidates if (d / "enactive_inputs").exists() or (d / "frames").exists()]
    return sorted(rich or candidates, key=lambda p: p.stat().st_mtime)[-1]


def _collect_steps(root: Path) -> dict[str, list[StepRecord]]:
    by_episode: dict[str, list[StepRecord]] = defaultdict(list)
    for meta_path in sorted(root.glob("**/enactive_explain/sample_*/metadata.json")):
        sample_dir = meta_path.parent
        episode_dir = sample_dir.parent.parent
        try:
            meta = _load_json(meta_path)
            tokens = _load_json(sample_dir / "tokens.json") if (sample_dir / "tokens.json").exists() else {}
            token_importance = (
                _load_json(sample_dir / "token_importance.json")
                if (sample_dir / "token_importance.json").exists()
                else {}
            )
        except Exception as exc:
            print(f"[warn] skip broken sample {sample_dir}: {exc}")
            continue
        step = _step_id(meta, sample_dir)
        rec = StepRecord(
            episode_dir=episode_dir,
            sample_dir=sample_dir,
            step_id=step,
            act_call_index=_act_call_index(meta, step),
            instruction=_instruction(meta),
            metadata=meta,
            tokens=tokens,
            token_importance=token_importance,
        )
        by_episode[_episode_id_from_metadata(meta, episode_dir)].append(rec)
    for rows in by_episode.values():
        rows.sort(key=lambda r: (r.step_id, r.act_call_index, str(r.sample_dir)))
    return dict(by_episode)


def _latest_episode_ids(root: Path, n: int) -> list[str]:
    dirs = sorted(root.glob("**/enactive_explain"), key=lambda p: p.stat().st_mtime)
    ids: list[str] = []
    seen: set[str] = set()
    for d in dirs:
        meta_paths = sorted(d.glob("sample_*/metadata.json"))
        if not meta_paths:
            continue
        try:
            meta = _load_json(meta_paths[0])
            episode_id = _episode_id_from_metadata(meta, d.parent)
        except Exception:
            episode_id = d.parent.name
        if episode_id not in seen:
            ids.append(episode_id)
            seen.add(episode_id)
    return ids[-n:] if n > 0 else ids


def _select_episodes(
    all_steps: dict[str, list[StepRecord]], root: Path, args: argparse.Namespace
) -> dict[str, list[StepRecord]]:
    if args.episodes:
        wanted = set(args.episodes)
        out = {}
        for eid, rows in all_steps.items():
            inst = rows[0].instruction if rows else ""
            if eid in wanted or any(w in eid or w in inst for w in wanted):
                out[eid] = rows
        return out
    if args.latest > 0:
        ids = set(_latest_episode_ids(root, args.latest))
        return {eid: rows for eid, rows in all_steps.items() if eid in ids}
    return all_steps


def _segment_values(rec: StepRecord, values: np.ndarray) -> dict[str, float]:
    toks = rec.tokens.get("tokens") or []
    sums: dict[str, float] = defaultdict(float)
    total = 0.0
    for t in toks:
        idx = int(t.get("index", -1))
        if idx < 0 or idx >= len(values):
            continue
        seg = str(t.get("segment") or "unknown")
        v = float(values[idx])
        sums[seg] += v
        total += v
    if total > 0:
        return {k: 100.0 * v / total for k, v in sorted(sums.items())}
    return dict(sums)


def _token_text(t: dict[str, Any]) -> str:
    text = str(t.get("text") or t.get("token") or "")
    text = text.replace("\n", "\\n")
    return text


def _instruction_attention_words(rec: StepRecord) -> list[dict[str, Any]]:
    words = (rec.token_importance.get("text") or {}).get("attention_average") or []
    rows = []
    for word in words:
        if not isinstance(word, dict):
            continue
        text = str(word.get("word", "")).replace("\n", " ").strip()
        if text.startswith("Instruction:"):
            text = text.removeprefix("Instruction:").strip()
        if not text:
            continue
        rows.append(
            {
                "index": int(word.get("index", -1)),
                "text": text,
                "segment": "instruction",
                "value": float(word.get("value", 0.0)),
                "value_mean": float(word.get("value_mean", 0.0)),
                "fraction": float(word.get("fraction", 0.0)),
            }
        )
    rows.sort(key=lambda row: row["index"])
    return rows


def _image_indices(rec: StepRecord) -> list[int]:
    toks = rec.tokens.get("tokens") or []
    return [int(t["index"]) for t in toks if t.get("segment") == "image"]


def _tensor_list(value: Any) -> list:
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    return value if isinstance(value, list) else []


def _grid_rows_from_replay(sample_dir: Path, key: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    image_rows: list[dict[str, Any]] = []
    video_rows: list[dict[str, Any]] = []
    grids_path = sample_dir / "visual_token_grids.json"
    if grids_path.is_file():
        grids = _load_json(grids_path)
        for row in grids.get(key) or []:
            if isinstance(row, (list, tuple)) and len(row) >= 3:
                image_rows.append(
                    {
                        "source": f"visual_token_grids.{key}",
                        "thw": [int(row[0]), int(row[1]), int(row[2])],
                    }
                )
        for row in grids.get("visual_memory_video_grid_thw") or []:
            if isinstance(row, (list, tuple)) and len(row) >= 3:
                video_rows.append(
                    {
                        "source": "visual_token_grids.visual_memory_video_grid_thw",
                        "thw": [int(row[0]), int(row[1]), int(row[2])],
                    }
                )
        if image_rows:
            return image_rows, video_rows
    replay_path = sample_dir / "replay_inputs.pt"
    if not replay_path.exists():
        return image_rows, video_rows
    try:
        replay = _load_pt(replay_path)
    except Exception:
        return image_rows, video_rows
    for container_name in ("raw_model_inputs", "vlm_inputs"):
        container = replay.get(container_name) if isinstance(replay, dict) else None
        if not isinstance(container, dict):
            continue
        grid = container.get(key)
        for row in _tensor_list(grid):
            if isinstance(row, (list, tuple)) and len(row) >= 3:
                image_rows.append(
                    {
                        "source": f"{container_name}.{key}",
                        "thw": [int(row[0]), int(row[1]), int(row[2])],
                    }
                )
        if image_rows:
            break
    vm_inputs = replay.get("visual_memory_inputs") if isinstance(replay, dict) else None
    if isinstance(vm_inputs, dict):
        for row in _tensor_list(vm_inputs.get("video_grid_thw")):
            if isinstance(row, (list, tuple)) and len(row) >= 3:
                video_rows.append(
                    {
                        "source": "visual_memory_inputs.video_grid_thw",
                        "thw": [int(row[0]), int(row[1]), int(row[2])],
                    }
                )
    return image_rows, video_rows


def _grid_token_count(thw: list[int], spatial_merge_size: int) -> int | None:
    if len(thw) < 3:
        return None
    t, h, w = (int(thw[0]), int(thw[1]), int(thw[2]))
    merge = int(spatial_merge_size)
    if merge <= 0 or h % merge != 0 or w % merge != 0:
        return None
    return t * (h // merge) * (w // merge)


def _infer_spatial_merge(rows: list[dict[str, Any]], token_count: int) -> int:
    for merge in (2, 1, 4, 3, 5, 6, 8):
        counts = [_grid_token_count(row["thw"], merge) for row in rows]
        if counts and all(c is not None for c in counts) and sum(int(c) for c in counts) == token_count:
            return merge
    return 2


def _fallback_token_grid_shape(token_count: int, image_size: tuple[int, int] | None) -> tuple[int, int]:
    if token_count <= 0:
        return (1, 1)
    if image_size is None:
        side = int(round(math.sqrt(token_count)))
        rows = max(1, side)
    else:
        width, height = image_size
        aspect_h_over_w = float(height) / float(width) if width > 0 else 1.0
        rows = max(1, int(round(math.sqrt(token_count * aspect_h_over_w))))
    cols = max(1, int(math.ceil(token_count / rows)))
    if rows * cols != token_count:
        rows, cols = 1, token_count
    return rows, cols


def _image_token_maps(
    rec: StepRecord,
    values: np.ndarray,
    *,
    image_size: tuple[int, int] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    image_indices = sorted(_image_indices(rec))
    if not image_indices:
        return [], []
    image_rows, video_rows = _grid_rows_from_replay(rec.sample_dir, "image_grid_thw")
    maps: list[dict[str, Any]] = []
    if image_rows:
        merge = _infer_spatial_merge(image_rows, len(image_indices))
        offset = 0
        for image_idx, row in enumerate(image_rows):
            thw = row["thw"]
            count = _grid_token_count(thw, merge)
            if count is None or count <= 0 or offset + count > len(image_indices):
                maps = []
                break
            idxs = image_indices[offset : offset + count]
            offset += count
            vals = np.array(
                [float(values[i]) if 0 <= i < len(values) else 0.0 for i in idxs],
                dtype=np.float32,
            )
            t, h, w = int(thw[0]), int(thw[1]), int(thw[2])
            gh, gw = h // merge, w // merge
            maps.append(
                {
                    "image_index": image_idx,
                    "token_start": int(idxs[0]),
                    "token_end": int(idxs[-1]) + 1,
                    "token_count": int(count),
                    "grid_thw": list(thw),
                    "spatial_merge_size": int(merge),
                    "grid_shape": [int(t), int(gh), int(gw)],
                    "source": row["source"],
                    "grid": vals.reshape(t, gh, gw),
                }
            )
        if maps and offset == len(image_indices):
            return maps, video_rows

    # Fallback for older dumps without replay grid metadata. This still maps the
    # visual placeholder to the current image only; it does not spread the token
    # mass across historical frames.
    rows, cols = _fallback_token_grid_shape(len(image_indices), image_size)
    vals = np.array(
        [float(values[i]) if 0 <= i < len(values) else 0.0 for i in image_indices],
        dtype=np.float32,
    )
    return [
        {
            "image_index": 0,
            "token_start": int(image_indices[0]),
            "token_end": int(image_indices[-1]) + 1,
            "token_count": int(len(image_indices)),
            "grid_thw": None,
            "spatial_merge_size": None,
            "grid_shape": [1, int(rows), int(cols)],
            "source": "fallback_aspect_grid",
            "grid": vals.reshape(1, rows, cols),
        }
    ], video_rows


def _shared_heatmap_range(arrays: list[np.ndarray]) -> tuple[float, float]:
    values = np.concatenate([np.asarray(arr, dtype=np.float32).reshape(-1) for arr in arrays])
    finite = np.isfinite(values)
    if not finite.any():
        return 0.0, 0.0
    lo = float(np.nanpercentile(values[finite], 5))
    hi = float(np.nanpercentile(values[finite], 95))
    if hi <= lo:
        hi = float(np.nanmax(values[finite]))
        lo = float(np.nanmin(values[finite]))
    return lo, hi


def _normalize_heatmap(arr: np.ndarray, *, value_range: tuple[float, float]) -> np.ndarray:
    arr = arr.astype(np.float32)
    lo, hi = value_range
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)


def _overlay_heatmap(
    img: Image.Image,
    heat: np.ndarray,
    *,
    value_range: tuple[float, float],
    alpha: float = 0.48,
) -> Image.Image:
    base = np.array(img.convert("RGB"))
    h, w = base.shape[:2]
    heat_u8 = (_normalize_heatmap(heat, value_range=value_range) * 255).astype(np.uint8)
    heat_big = cv2.resize(heat_u8, (w, h), interpolation=cv2.INTER_CUBIC)
    color = cv2.applyColorMap(heat_big, cv2.COLORMAP_JET)
    color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
    over = (base * (1.0 - alpha) + color * alpha).clip(0, 255).astype(np.uint8)
    return Image.fromarray(over)


def _font(size: int = 16) -> ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ):
        p = Path(path)
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


def _draw_text_box(img: Image.Image, lines: list[str], *, xy: tuple[int, int] = (8, 8)) -> None:
    draw = ImageDraw.Draw(img)
    font = _font(15)
    x, y = xy
    safe_lines = [str(s) for s in lines if s is not None]
    widths = []
    heights = []
    for line in safe_lines:
        box = draw.textbbox((0, 0), line, font=font)
        widths.append(box[2] - box[0])
        heights.append(box[3] - box[1])
    if not widths:
        return
    pad = 6
    line_h = max(18, max(heights) + 3)
    draw.rectangle(
        [x, y, x + max(widths) + pad * 2, y + line_h * len(safe_lines) + pad * 2],
        fill=(0, 0, 0, 190),
    )
    yy = y + pad
    for line in safe_lines:
        draw.text((x + pad, yy), line, fill=(255, 255, 255), font=font)
        yy += line_h


def _concat_grid(images: list[Image.Image], cols: int = 5, bg=(18, 18, 18)) -> Image.Image:
    if not images:
        return Image.new("RGB", (640, 360), bg)
    w, h = images[0].size
    rows = int(math.ceil(len(images) / cols))
    canvas = Image.new("RGB", (cols * w, rows * h), bg)
    for i, img in enumerate(images):
        canvas.paste(img.convert("RGB"), ((i % cols) * w, (i // cols) * h))
    return canvas


def _make_step_heatmaps(rec: StepRecord, out_dir: Path) -> dict[str, Any]:
    attn_path = rec.sample_dir / "attention_average_per_token.npy"
    view_paths = [rec.sample_dir / "current_views" / f"{name}.jpg" for name in ("front", "left", "right", "rear")]
    missing = [path for path in [attn_path, *view_paths] if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing per-step attention input for step {rec.step_id}: {missing}")
    current_size = Image.open(view_paths[0]).size
    values = np.load(attn_path)
    maps, _ = _image_token_maps(rec, values, image_size=current_size)
    if len(maps) != len(view_paths):
        raise ValueError(f"Expected four current-view token maps at step {rec.step_id}, found {len(maps)}")
    heat_views = []
    for image_map in maps:
        grid = np.asarray(image_map["grid"], dtype=np.float32)
        heat_views.append(grid[-1] if grid.ndim == 3 else grid)
    view_attention = {
        view_path.stem: {
            "max": float(np.nanmax(heat_view)),
            "mean": float(np.nanmean(heat_view)),
        }
        for view_path, heat_view in zip(view_paths, heat_views, strict=True)
    }
    shared_range = _shared_heatmap_range(heat_views)
    lo, hi = shared_range
    overlays = []
    for view_path, heat_view in zip(view_paths, heat_views, strict=True):
        view = Image.open(view_path).convert("RGB")
        overlay = _overlay_heatmap(view, heat_view, value_range=shared_range)
        _draw_text_box(
            overlay,
            [
                view_path.stem,
                f"grid={heat_view.shape[0]}x{heat_view.shape[1]} "
                f"mass={float(np.nansum(heat_view)):.3g} mean={float(np.nanmean(heat_view)):.3g}",
                f"shared p5/p95={lo:.3g}/{hi:.3g}",
            ],
            xy=(4, 4),
        )
        overlays.append(overlay.resize((480, 270)))
    views_path = out_dir / f"step_{rec.step_id:05d}_attention_current_views_heatmap.jpg"
    views_path.parent.mkdir(parents=True, exist_ok=True)
    _concat_grid(overlays, cols=4).save(views_path, quality=92)
    return {
        "scope": "current_view_image_tokens",
        "note": (
            "All four current-view maps use one per-step pooled p5/p95 color scale. "
            "Historical video_vit memory frames are not represented by these prompt-image maps."
        ),
        "normalization": {
            "scope": "per_step_all_current_views",
            "low_percentile": 5,
            "high_percentile": 95,
            "low": lo,
            "high": hi,
        },
        "view_attention": view_attention,
        "attention_views_heatmap": str(views_path),
    }


def _summarize_language_focus(rows: list[StepRecord]) -> dict[str, Any]:
    token_scores: dict[str, list[float]] = defaultdict(list)
    for rec in rows:
        for item in _instruction_attention_words(rec):
            token_scores[item["text"]].append(float(item["value"]))
    means = [
        {"token": key, "attention_mean": float(np.mean(values)), "count": len(values)}
        for key, values in token_scores.items()
        if values
    ]
    means.sort(key=lambda row: row["attention_mean"], reverse=True)
    return {"top_instruction_words_by_attention": means[:12]}


def _failure_notes(rows: list[StepRecord]) -> list[str]:
    notes = []
    if not rows:
        return notes
    instr = rows[0].instruction
    metrics = [_endpoint_metrics(_trajectory(r.metadata)) for r in rows]
    y = np.array([m["endpoint_y"] for m in metrics], dtype=np.float32)
    yaw = np.array([m["endpoint_yaw_deg"] for m in metrics], dtype=np.float32)
    stops = [bool(_response_extra(r.metadata).get("stop")) for r in rows]
    preds = [pred for row in rows for pred in [_discrete_info(row.sample_dir)[0]] if isinstance(pred, int)]
    if "左" in instr or "left" in instr.lower():
        wrong = np.mean(y < -0.05) if len(y) else 0.0
        weak = np.mean(np.abs(y) < 0.08) if len(y) else 0.0
        if wrong > 0.25:
            notes.append(f"left instruction but {wrong * 100:.0f}% predicted endpoints are rightward (negative y).")
        if weak > 0.45:
            notes.append(f"left instruction often becomes near-straight: {weak * 100:.0f}% endpoints have |y|<0.08m.")
    if "右" in instr or "right" in instr.lower():
        wrong = np.mean(y > 0.05) if len(y) else 0.0
        weak = np.mean(np.abs(y) < 0.08) if len(y) else 0.0
        if wrong > 0.25:
            notes.append(f"right instruction but {wrong * 100:.0f}% predicted endpoints are leftward (positive y).")
        if weak > 0.45:
            notes.append(f"right instruction often becomes near-straight: {weak * 100:.0f}% endpoints have |y|<0.08m.")
    if "掉头" in instr or "turn around" in instr.lower():
        if len(yaw) and np.nanmedian(np.abs(yaw)) < 80:
            notes.append(
                f"turn-around requested but median predicted endpoint yaw is only {np.nanmedian(np.abs(yaw)):.1f} deg."
            )
    if "stop" in instr.lower() or "停止" in instr:
        if not any(stops):
            notes.append("stop is in the instruction, but server never emitted stop=true in captured explain steps.")
        if preds and preds.count(0) == 0:
            notes.append("discrete STOP class was never top-1; STOP is not being selected by the bridge/classifier.")
    return notes


def _write_episode_outputs(episode_id: str, rows: list[StepRecord], out_root: Path) -> dict[str, Any]:
    if not rows:
        return {}
    instr = rows[0].instruction
    ep_out = out_root / f"{episode_id}_{_safe_name(instr, 'no_instruction')}"
    ep_out.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    manifest_steps = []
    for rec in rows:
        step_out = ep_out / "steps" / f"step_{rec.step_id:05d}"
        step_out.mkdir(parents=True, exist_ok=True)
        heat_info = _make_step_heatmaps(rec, step_out)
        pred, logits = _discrete_info(rec.sample_dir)
        extra = _response_extra(rec.metadata)
        dec = _decision(rec.metadata)
        traj = _trajectory(rec.metadata)
        metrics = _endpoint_metrics(traj)
        action_output = {
            "endpoint_x_m": metrics["endpoint_x"],
            "endpoint_y_m": metrics["endpoint_y"],
            "endpoint_yaw_deg": metrics["endpoint_yaw_deg"],
            "lateral_direction": _lateral_direction(metrics["endpoint_y"]),
        }
        view_attention = heat_info["view_attention"]
        max_winner = _attention_winner(view_attention["left"]["max"], view_attention["right"]["max"])
        mean_winner = _attention_winner(view_attention["left"]["mean"], view_attention["right"]["mean"])
        left_right_attention = {
            "left_max": view_attention["left"]["max"],
            "right_max": view_attention["right"]["max"],
            "max_winner": max_winner,
            "left_mean": view_attention["left"]["mean"],
            "right_mean": view_attention["right"]["mean"],
            "mean_winner": mean_winner,
            "max_matches_action": _direction_match(action_output["lateral_direction"], max_winner),
            "mean_matches_action": _direction_match(action_output["lateral_direction"], mean_winner),
        }
        attention_path = rec.sample_dir / "attention_average_per_token.npy"
        attn = np.load(attention_path) if attention_path.exists() else np.array([])
        row = {
            "episode_id": episode_id,
            "instruction": instr,
            "step_id": rec.step_id,
            "act_call_index": rec.act_call_index,
            "discrete_pred": pred,
            "discrete_pred_name": ACTION_NAMES.get(pred, str(pred)),
            "discrete_logits": logits,
            "stop": bool(extra.get("stop", False)),
            "stop_reason": dec.get("stop_reason", ""),
            "stop_threshold_m": extra.get("stop_endpoint_threshold_m", dec.get("stop_endpoint_threshold_m", "")),
            **metrics,
            "action_output": action_output,
            "left_right_attention": left_right_attention,
            "segment_attention_pct": _segment_values(rec, attn) if len(attn) else {},
            "instruction_attention": _instruction_attention_words(rec) if len(attn) else [],
            "heat_info": heat_info,
            "sample_dir": str(rec.sample_dir),
            "replay_validation": rec.metadata.get("replay_validation") or {},
        }
        summary_rows.append(row)
        images = {
            "views_heatmap": heat_info.get("attention_views_heatmap"),
        }
        manifest_steps.append(
            {
                "step_id": rec.step_id,
                "act_call_index": rec.act_call_index,
                "segment_attention_pct": row["segment_attention_pct"],
                "instruction_attention": row["instruction_attention"],
                "action_output": row["action_output"],
                "left_right_attention": row["left_right_attention"],
                "replay_validation": row["replay_validation"],
                "images": {name: str(Path(path).relative_to(ep_out)) for name, path in images.items() if path},
            }
        )
    with (ep_out / "attention_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "schema": "enactive_episode_attention",
                "schema_version": 4,
                "episode_id": episode_id,
                "instruction": instr,
                "steps": manifest_steps,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    with (ep_out / "steps_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary_rows, f, ensure_ascii=False, indent=2)
    csv_path = ep_out / "steps_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "episode_id",
            "instruction",
            "step_id",
            "discrete_pred_name",
            "stop",
            "stop_reason",
            "stop_threshold_m",
            "endpoint_x",
            "endpoint_y",
            "endpoint_dist",
            "endpoint_yaw_deg",
            "path_len",
            "action_lateral_direction",
            "left_attention_max",
            "right_attention_max",
            "max_attention_winner",
            "left_attention_mean",
            "right_attention_mean",
            "mean_attention_winner",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(
                {
                    **{k: row.get(k, "") for k in fieldnames},
                    "action_lateral_direction": row["action_output"]["lateral_direction"],
                    "left_attention_max": row["left_right_attention"]["left_max"],
                    "right_attention_max": row["left_right_attention"]["right_max"],
                    "max_attention_winner": row["left_right_attention"]["max_winner"],
                    "left_attention_mean": row["left_right_attention"]["left_mean"],
                    "right_attention_mean": row["left_right_attention"]["right_mean"],
                    "mean_attention_winner": row["left_right_attention"]["mean_winner"],
                }
            )
    metrics = [_endpoint_metrics(_trajectory(r.metadata)) for r in rows]
    pred_names = [ACTION_NAMES.get(_discrete_info(r.sample_dir)[0], str(_discrete_info(r.sample_dir)[0])) for r in rows]
    episode_summary = {
        "episode_id": episode_id,
        "instruction": instr,
        "steps": len(rows),
        "snapshot_dir": str(rows[0].episode_dir),
        "analysis_dir": str(ep_out),
        "median_endpoint_x": float(np.nanmedian([m["endpoint_x"] for m in metrics])),
        "median_endpoint_y": float(np.nanmedian([m["endpoint_y"] for m in metrics])),
        "median_endpoint_dist": float(np.nanmedian([m["endpoint_dist"] for m in metrics])),
        "median_endpoint_yaw_deg": float(np.nanmedian([m["endpoint_yaw_deg"] for m in metrics])),
        "discrete_counts": {name: pred_names.count(name) for name in sorted(set(pred_names))},
        "stop_count": int(sum(bool(_response_extra(r.metadata).get("stop", False)) for r in rows)),
        "language_focus": _summarize_language_focus(rows),
        "failure_notes": _failure_notes(rows),
        "left_right_action_summary": _summarize_left_right_action_rows(summary_rows),
        "exact_replay_steps": int(
            sum(bool((row.get("replay_validation") or {}).get("exact_replay")) for row in summary_rows)
        ),
    }
    with (ep_out / "episode_report.json").open("w", encoding="utf-8") as f:
        json.dump(episode_summary, f, ensure_ascii=False, indent=2)
    _write_episode_markdown(ep_out / "README.md", episode_summary, summary_rows)
    return episode_summary


def _pct(d: dict[str, float], key: str) -> str:
    if not isinstance(d, dict) or key not in d:
        return ""
    return f"{float(d[key]):.1f}%"


def _write_episode_markdown(path: Path, summary: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    lines = [
        f"# {summary['episode_id']} - {summary['instruction']}",
        "",
        f"- steps: {summary['steps']}",
        f"- median endpoint: x={summary['median_endpoint_x']:.2f}m, y={summary['median_endpoint_y']:.2f}m, dist={summary['median_endpoint_dist']:.2f}m, yaw={summary['median_endpoint_yaw_deg']:.1f}deg",
        f"- discrete counts: `{summary['discrete_counts']}`",
        f"- stop count: {summary['stop_count']}",
        f"- exact replay steps: {summary.get('exact_replay_steps', 0)}/{summary['steps']}",
        "",
        "## Failure Notes",
        "",
    ]
    notes = summary.get("failure_notes") or []
    if notes:
        lines.extend([f"- {n}" for n in notes])
    else:
        lines.append("- No simple rule-based failure note; inspect panels and heatmaps.")
    lines.extend(["", "## Language Focus", ""])
    lang = (summary.get("language_focus") or {}).get("top_instruction_words_by_attention") or []
    if lang:
        lines.extend(
            [
                f"- `{item['token']}` mean_attention={item['attention_mean']:.6f} count={item['count']}"
                for item in lang[:10]
            ]
        )
    else:
        lines.append("- No instruction attention summary found.")
    lines.extend(["", "## Step Table", ""])
    lines.append("| step | pred | stop | endpoint(x,y,yaw) | seg attn text/image/hist |")
    lines.append("|---:|---|---|---|---|")
    for r in rows:
        lines.append(
            "| {step} | {pred} | {stop} | {x:.2f},{y:.2f},{yaw:.1f} | {at}/{ai}/{ah} |".format(
                step=r["step_id"],
                pred=r["discrete_pred_name"],
                stop=r["stop"],
                x=r["endpoint_x"],
                y=r["endpoint_y"],
                yaw=r["endpoint_yaw_deg"],
                at=_pct(r.get("segment_attention_pct", {}), "text"),
                ai=_pct(r.get("segment_attention_pct", {}), "image"),
                ah=_pct(r.get("segment_attention_pct", {}), "hist_action"),
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_index(out_root: Path, summaries: list[dict[str, Any]]) -> None:
    with (out_root / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "schema": "enactive_attention_analysis",
                "schema_version": 1,
                "episodes": summaries,
                "left_right_action_summary": _merge_left_right_action_summaries(summaries),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    csv_path = out_root / "summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "episode_id",
            "instruction",
            "steps",
            "median_endpoint_x",
            "median_endpoint_y",
            "median_endpoint_dist",
            "median_endpoint_yaw_deg",
            "stop_count",
            "analysis_dir",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for s in summaries:
            writer.writerow({k: s.get(k, "") for k in fieldnames})
    lines = [
        "# Enactive Episode Attention Analysis",
        "",
        f"generated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "## Episodes",
        "",
        "| episode | instruction | steps | median endpoint | stop | notes |",
        "|---|---|---:|---|---:|---|",
    ]
    for s in summaries:
        notes = "; ".join(s.get("failure_notes") or [])[:240]
        rel = Path(s["analysis_dir"]).name
        lines.append(
            f"| [{s['episode_id']}]({html.escape(rel)}/README.md) | {html.escape(s['instruction'])} | {s['steps']} | "
            f"x={s['median_endpoint_x']:.2f}, y={s['median_endpoint_y']:.2f}, yaw={s['median_endpoint_yaw_deg']:.1f} | "
            f"{s['stop_count']} | {html.escape(notes)} |"
        )
    lines.extend(
        [
            "",
            "## Reading Notes",
            "",
            "- `attention_manifest.json`: stable per-step browser contract.",
            "- `steps/step_*/step_*_attention_current_views_heatmap.jpg`: generator attention projected onto the four current views with one shared per-step pooled p5/p95 color scale.",
            "- `steps_summary.json`: per-step token, segment, trajectory, STOP and replay-validation metrics.",
            "- Attention is routing/association evidence for an exact replayed forward pass, not causal proof.",
        ]
    )
    (out_root / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Enactive explain attention artifacts.")
    parser.add_argument("--root", type=Path, default=Path("output/live_go2_server"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--latest", type=int, default=0, help="Analyze only latest N episode IDs with explain dumps. 0 means all."
    )
    parser.add_argument("--episodes", nargs="*", default=None, help="Episode IDs or substrings to include.")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of episodes to render concurrently.",
    )
    args = parser.parse_args()
    if args.workers <= 0:
        raise ValueError("workers must be positive")

    root = args.root.resolve()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = (args.output_dir or Path("outputs/realworld/analysis") / f"realworld_go2_{ts}").resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    all_steps = _collect_steps(root)
    selected = _select_episodes(all_steps, root, args)
    print(f"[info] root={root}")
    print(f"[info] selected episodes={len(selected)} output={out_root}")
    items = sorted(
        selected.items(),
        key=lambda item: item[1][0].sample_dir.stat().st_mtime if item[1] else 0,
    )

    def render_episode(item: tuple[str, list[StepRecord]]) -> dict[str, Any]:
        eid, rows = item
        print(f"[episode] {eid}: steps={len(rows)} instr={rows[0].instruction if rows else ''}")
        return _write_episode_outputs(eid, rows, out_root)

    if args.workers == 1:
        summaries = [render_episode(item) for item in items]
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            summaries = list(executor.map(render_episode, items))
    summaries = [s for s in summaries if s]
    _write_index(out_root, summaries)
    print(f"[done] {out_root}")


if __name__ == "__main__":
    main()
