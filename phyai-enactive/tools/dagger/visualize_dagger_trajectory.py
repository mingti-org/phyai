#!/usr/bin/env python3
"""Render animated top-down trajectories from Enactive DAgger JSONL data."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import textwrap
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from enactive.runtime.simulator.habitat import (
    habitat_local_xyz_to_model_xy,
    quat_inverse_rotate_xyzw,
)


def resolve_jsonl(path: Path) -> Path:
    if path.is_file():
        return path
    shard_candidates = sorted(path.glob("shard*/enactive_server_snapshots/dagger_samples/records/all_samples.jsonl"))
    if not shard_candidates:
        shard_candidates = sorted(path.glob("shard*/enactive_server_snapshots/dagger_samples/all_samples.jsonl"))
    if shard_candidates:
        return shard_candidates[0]
    candidates = [
        path / "merged" / "mixed_samples.jsonl",
        path / "records" / "all_samples.jsonl",
        path / "all_samples.jsonl",
        path / "enactive_server_snapshots" / "dagger_samples" / "records" / "all_samples.jsonl",
        path / "enactive_server_snapshots" / "dagger_samples" / "all_samples.jsonl",
        path / "dagger_samples" / "records" / "all_samples.jsonl",
        path / "dagger_samples" / "all_samples.jsonl",
        path / "merged" / "corrections_only.jsonl",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Could not find DAgger JSONL under {path}")


def load_records(path: Path) -> list[dict[str, Any]]:
    jsonl = resolve_jsonl(path)
    records: list[dict[str, Any]] = []
    with jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("schema") == "enactive_dagger_v1" and rec.get("state_xyzyaw"):
                records.append(rec)
    if not records:
        raise ValueError(f"No usable DAgger records with state_xyzyaw found in {jsonl}")
    return records


def load_all_records(path: Path) -> list[dict[str, Any]]:
    if path.is_file():
        return load_records(path)

    shard_jsonls = sorted(path.glob("shard*/enactive_server_snapshots/dagger_samples/records/all_samples.jsonl"))
    if not shard_jsonls:
        shard_jsonls = sorted(path.glob("shard*/enactive_server_snapshots/dagger_samples/all_samples.jsonl"))
    if not shard_jsonls:
        return load_records(path)

    records: list[dict[str, Any]] = []
    for jsonl in shard_jsonls:
        records.extend(load_records(jsonl))
    if not records:
        raise ValueError(f"No usable DAgger records found under {path}")
    return records


def group_episodes(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        grouped[str(rec.get("episode_id", "unknown"))].append(rec)
    for episode_records in grouped.values():
        episode_records.sort(key=lambda r: int(r.get("step_id", 0)))
    return dict(grouped)


def choose_episode(grouped: dict[str, list[dict[str, Any]]], episode_id: str | None) -> tuple[str, list[dict[str, Any]]]:
    if episode_id:
        if episode_id not in grouped:
            available = ", ".join(sorted(grouped)[:20])
            raise KeyError(f"episode_id={episode_id!r} not found. Available examples: {available}")
        return episode_id, grouped[episode_id]
    return max(grouped.items(), key=lambda kv: len(kv[1]))


def xy_yaw(records: list[dict[str, Any]], *, use_global: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    key = "global_state_xyzyaw" if use_global else "state_xyzyaw"
    states = np.asarray([r.get(key) or r["state_xyzyaw"] for r in records], dtype=np.float32)
    steps = np.asarray([int(r.get("step_id", i)) for i, r in enumerate(records)], dtype=np.int32)
    xy = states[:, :2]
    yaw_deg = states[:, 3]
    return steps, xy, yaw_deg


def load_gt_reference_path(
    episode_id: str,
    *,
    dataset_path: Path | None,
    scene_id: str | None = None,
) -> np.ndarray | None:
    if dataset_path is None:
        default = Path("benchmarks/Habitat-Navigation-Benchmark/data/subtasks/r2r_subtasks.json.gz")
        dataset_path = default if default.is_file() else None
    if dataset_path is None:
        return None

    opener = gzip.open if dataset_path.suffix == ".gz" else open
    with opener(dataset_path, "rt", encoding="utf-8") as f:
        data = json.load(f)
    episodes = data.get("episodes", data if isinstance(data, list) else [])
    for ep in episodes:
        if str(ep.get("episode_id")) != str(episode_id):
            continue
        if scene_id:
            rec_scene = Path(scene_id).name
            ep_scene = Path(str(ep.get("scene_id", ""))).name
            if rec_scene and ep_scene and rec_scene != ep_scene:
                continue
        ref = ep.get("reference_path") or []
        if not ref:
            return None
        local_xyz = quat_inverse_rotate_xyzw(
            np.asarray(ref, dtype=np.float64),
            np.asarray(ep["start_rotation"], dtype=np.float64),
            np.asarray(ep["start_position"], dtype=np.float64),
        )
        return habitat_local_xyz_to_model_xy(local_xyz)
    return None


def embedded_reference_path(records: list[dict[str, Any]]) -> np.ndarray | None:
    """Read the canonical model-frame GT path recorded during collection."""

    for record in records:
        reference_path = record.get("reference_path_gps")
        if not reference_path:
            continue
        points = np.asarray(reference_path, dtype=np.float32)
        if points.ndim == 2 and points.shape[0] >= 2 and points.shape[1] >= 2 and np.all(np.isfinite(points[:, :2])):
            return points[:, :2]
    return None


def action_endpoint(record: dict[str, Any], key: str) -> np.ndarray | None:
    chunk = record.get(key)
    if not chunk:
        return None
    arr = np.asarray(chunk, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 2 or arr.shape[0] == 0:
        return None
    return arr[-1, :2]


def action_endpoint_4d(record: dict[str, Any], key: str) -> np.ndarray | None:
    chunk = record.get(key)
    if not chunk:
        return None
    arr = np.asarray(chunk, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 4 or arr.shape[0] == 0:
        return None
    return arr[-1, :4]


def rotate_agent_xy_to_map(delta_xy: np.ndarray, yaw_deg: float) -> np.ndarray:
    """Rotate an agent-frame relative xy action into the plotted map frame."""

    theta = math.radians(float(yaw_deg))
    c = math.cos(theta)
    s = math.sin(theta)
    x = float(delta_xy[0])
    y = float(delta_xy[1])
    return np.asarray([c * x - s * y, s * x + c * y], dtype=np.float32)


def compute_canvas_transform(
    xy: np.ndarray,
    *,
    width: int,
    height: int,
    margin_px: int,
    metric_margin: float = 0.8,
) -> tuple[float, np.ndarray]:
    min_xy = xy.min(axis=0)
    max_xy = xy.max(axis=0)
    center = (min_xy + max_xy) / 2.0
    span = float(max(max_xy[0] - min_xy[0], max_xy[1] - min_xy[1], 1.0))
    half = span / 2.0 + metric_margin
    drawable = min(width, height) - 2 * margin_px
    scale = drawable / max(2.0 * half, 1e-6)
    return scale, center


def project_points(points: np.ndarray, *, scale: float, center: np.ndarray, width: int, height: int) -> np.ndarray:
    projected = np.empty_like(points, dtype=np.float32)
    projected[:, 0] = width / 2.0 + (points[:, 0] - center[0]) * scale
    projected[:, 1] = height / 2.0 - (points[:, 1] - center[1]) * scale
    return projected


def draw_polyline(draw: ImageDraw.ImageDraw, points: np.ndarray, fill: str, width: int) -> None:
    if len(points) < 2:
        return
    draw.line([tuple(map(float, p)) for p in points], fill=fill, width=width, joint="curve")


def draw_arrow(
    draw: ImageDraw.ImageDraw,
    start: np.ndarray,
    delta: np.ndarray,
    *,
    scale: float,
    fill: str,
    width: int = 3,
    min_len_px: float = 16.0,
) -> None:
    dx = float(delta[0]) * scale
    dy = -float(delta[1]) * scale
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return
    if length < min_len_px:
        mul = min_len_px / length
        dx *= mul
        dy *= mul
        length = min_len_px
    end = np.asarray([float(start[0]) + dx, float(start[1]) + dy], dtype=np.float32)
    draw.line([tuple(start), tuple(end)], fill=fill, width=width)
    ux, uy = dx / length, dy / length
    left = np.asarray([end[0] - ux * 9 - uy * 5, end[1] - uy * 9 + ux * 5])
    right = np.asarray([end[0] - ux * 9 + uy * 5, end[1] - uy * 9 - ux * 5])
    draw.polygon([tuple(end), tuple(left), tuple(right)], fill=fill)


def draw_turn_marker(
    draw: ImageDraw.ImageDraw,
    center: np.ndarray,
    dyaw_deg: float,
    *,
    fill: str,
    radius: float = 24.0,
    width: int = 3,
) -> None:
    if abs(float(dyaw_deg)) < 1e-3:
        return
    x = float(center[0])
    y = float(center[1])
    box = [x - radius, y - radius, x + radius, y + radius]
    if dyaw_deg > 0:
        start, end = -45, 235
        head_angle = math.radians(235)
    else:
        start, end = 45, -235
        head_angle = math.radians(-235)
    draw.arc(box, start=start, end=end, fill=fill, width=width)
    hx = x + radius * math.cos(head_angle)
    hy = y + radius * math.sin(head_angle)
    tangent = head_angle + (math.pi / 2.0 if dyaw_deg > 0 else -math.pi / 2.0)
    ux, uy = math.cos(tangent), math.sin(tangent)
    left = np.asarray([hx - ux * 9 - uy * 5, hy - uy * 9 + ux * 5])
    right = np.asarray([hx - ux * 9 + uy * 5, hy - uy * 9 - ux * 5])
    draw.polygon([(hx, hy), tuple(left), tuple(right)], fill=fill)


def is_correction(record: dict[str, Any]) -> bool:
    return float(record.get("correction_weight", 0.0) or 0.0) > 0.0


def render_episode(
    records: list[dict[str, Any]],
    output: Path,
    *,
    episode_id: str,
    use_global: bool = False,
    fps: int = 4,
    dpi: int = 120,
    trail: int = 80,
    show_teacher: bool = True,
    show_student: bool = True,
    gt_xy: np.ndarray | None = None,
) -> None:
    steps, xy, yaw_deg = xy_yaw(records, use_global=use_global)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix.lower() != ".gif":
        raise ValueError("Pure-PIL renderer writes GIF only. Use an output path ending in .gif")

    width = max(720, int(6.0 * dpi))
    height = max(720, int(6.0 * dpi))
    margin_px = 90
    limit_xy = xy if gt_xy is None else np.concatenate([xy, gt_xy], axis=0)
    scale, center = compute_canvas_transform(limit_xy, width=width, height=height, margin_px=margin_px)
    xy_px = project_points(xy, scale=scale, center=center, width=width, height=height)
    gt_px = (
        project_points(gt_xy, scale=scale, center=center, width=width, height=height)
        if gt_xy is not None and len(gt_xy) > 0
        else None
    )
    font = ImageFont.load_default()
    instruction = textwrap.wrap(str(records[0].get("instruction", "")), width=92)[:2]

    frames: list[Image.Image] = []
    for frame in range(len(records)):
        img = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(img)

        for gx in range(margin_px, width - margin_px + 1, 80):
            draw.line([(gx, margin_px), (gx, height - margin_px)], fill="#eeeeee", width=1)
        for gy in range(margin_px, height - margin_px + 1, 80):
            draw.line([(margin_px, gy), (width - margin_px, gy)], fill="#eeeeee", width=1)

        if gt_px is not None:
            draw_polyline(draw, gt_px, "#16a34a", 4)
            draw.ellipse([gt_px[0, 0] - 6, gt_px[0, 1] - 6, gt_px[0, 0] + 6, gt_px[0, 1] + 6], fill="#22c55e")
            draw.rectangle([gt_px[-1, 0] - 6, gt_px[-1, 1] - 6, gt_px[-1, 0] + 6, gt_px[-1, 1] + 6], fill="#16a34a")
        draw_polyline(draw, xy_px, "#c9c9c9", 2)
        start = max(0, frame - trail + 1)
        draw_polyline(draw, xy_px[start : frame + 1], "#2563eb", 5)
        for point in xy_px[: frame + 1 : max(1, len(xy_px) // 120)]:
            draw.ellipse([point[0] - 2, point[1] - 2, point[0] + 2, point[1] + 2], fill="#60a5fa")
        for idx in range(frame + 1):
            if not is_correction(records[idx]):
                continue
            point = xy_px[idx]
            draw.ellipse([point[0] - 5, point[1] - 5, point[0] + 5, point[1] + 5], outline="#a855f7", width=3)

        pos = xy_px[frame]
        rec = records[frame]
        if show_student:
            student = action_endpoint_4d(rec, "student_action_chunk")
            if student is not None:
                draw_arrow(draw, pos, rotate_agent_xy_to_map(student[:2], yaw_deg[frame]), scale=scale, fill="#2563eb", width=3)
                draw_turn_marker(draw, pos + np.asarray([30.0, 0.0]), float(student[3]), fill="#2563eb", radius=17.0, width=2)
        if show_teacher:
            teacher = action_endpoint_4d(rec, "teacher_action_chunk")
            if teacher is not None:
                draw_arrow(draw, pos, rotate_agent_xy_to_map(teacher[:2], yaw_deg[frame]), scale=scale, fill="#dc2626", width=3)
                draw_turn_marker(draw, pos + np.asarray([-30.0, 0.0]), float(teacher[3]), fill="#dc2626", radius=17.0, width=2)

        yaw_rad = math.radians(float(yaw_deg[frame]))
        heading_delta = np.asarray([math.cos(yaw_rad) * 0.45, math.sin(yaw_rad) * 0.45], dtype=np.float32)
        draw_arrow(draw, pos, heading_delta, scale=scale, fill="#dc2626", width=4)
        draw.ellipse([pos[0] - 7, pos[1] - 7, pos[0] + 7, pos[1] + 7], fill="#dc2626")

        draw.text((18, 14), f"DAgger trajectory: {episode_id}", fill="#111827", font=font)
        y = 32
        for line in instruction:
            draw.text((18, y), line, fill="#374151", font=font)
            y += 14

        failure = rec.get("failure_type") or "student_agree"
        dist = rec.get("metrics_before", {}).get("distance_to_goal")
        collision = rec.get("metrics_before", {}).get("collisions", {}).get("is_collision")
        info_lines = [
            f"frame {frame + 1}/{len(records)}  step={steps[frame]}  yaw={yaw_deg[frame]:.1f} deg",
            f"failure={failure}  collision={collision}",
        ]
        if dist is not None:
            info_lines.append(f"distance_to_goal={float(dist):.2f} m")
        info_lines.extend(["green=GT  blue=model/student rollout and action"])
        info_lines.extend(["red=heading and DAgger teacher/correction action"])
        y0 = height - 72
        for line in info_lines:
            draw.text((18, y0), line, fill="#111827", font=font)
            y0 += 14
        frames.append(img)

    duration_ms = int(1000 / max(fps, 1))
    frames[0].save(
        output,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )


def render_static_overview(
    records: list[dict[str, Any]],
    output: Path,
    *,
    episode_id: str,
    use_global: bool = False,
    dpi: int = 120,
    gt_xy: np.ndarray | None = None,
) -> None:
    steps, xy, _ = xy_yaw(records, use_global=use_global)
    output.parent.mkdir(parents=True, exist_ok=True)
    width = max(900, int(7.5 * dpi))
    height = max(760, int(6.3 * dpi))
    margin_px = 90
    limit_xy = xy if gt_xy is None else np.concatenate([xy, gt_xy], axis=0)
    scale, center = compute_canvas_transform(limit_xy, width=width, height=height, margin_px=margin_px)
    xy_px = project_points(xy, scale=scale, center=center, width=width, height=height)
    gt_px = (
        project_points(gt_xy, scale=scale, center=center, width=width, height=height)
        if gt_xy is not None and len(gt_xy) > 0
        else None
    )

    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    for gx in range(margin_px, width - margin_px + 1, 80):
        draw.line([(gx, margin_px), (gx, height - margin_px)], fill="#eeeeee", width=1)
    for gy in range(margin_px, height - margin_px + 1, 80):
        draw.line([(margin_px, gy), (width - margin_px, gy)], fill="#eeeeee", width=1)

    if gt_px is not None:
        draw_polyline(draw, gt_px, "#16a34a", 5)
        draw.ellipse([gt_px[0, 0] - 7, gt_px[0, 1] - 7, gt_px[0, 0] + 7, gt_px[0, 1] + 7], fill="#22c55e")
        draw.rectangle([gt_px[-1, 0] - 7, gt_px[-1, 1] - 7, gt_px[-1, 0] + 7, gt_px[-1, 1] + 7], fill="#16a34a")
        draw.text((gt_px[-1, 0] + 8, gt_px[-1, 1] - 8), "GT end", fill="#166534", font=font)

    draw_polyline(draw, xy_px, "#2563eb", 4)
    for idx, point in enumerate(xy_px):
        if not is_correction(records[idx]):
            continue
        fill = "#a855f7"
        if records[idx].get("failure_type") == "near_goal_no_stop":
            fill = "#ef4444"
        draw.ellipse([point[0] - 6, point[1] - 6, point[0] + 6, point[1] + 6], fill=fill)
    draw.ellipse([xy_px[0, 0] - 7, xy_px[0, 1] - 7, xy_px[0, 0] + 7, xy_px[0, 1] + 7], fill="#22c55e")
    draw.rectangle([xy_px[-1, 0] - 7, xy_px[-1, 1] - 7, xy_px[-1, 0] + 7, xy_px[-1, 1] + 7], fill="#dc2626")
    draw.text((xy_px[-1, 0] + 8, xy_px[-1, 1] - 8), "agent end", fill="#dc2626", font=font)

    stride = max(1, len(xy_px) // 12)
    for i in range(0, len(xy_px), stride):
        p = xy_px[i]
        draw.ellipse([p[0] - 3, p[1] - 3, p[0] + 3, p[1] + 3], fill="#1d4ed8")
        draw.text((p[0] + 4, p[1] + 4), str(int(steps[i])), fill="#1d4ed8", font=font)

    draw.text((18, 14), f"DAgger trajectory overview: {episode_id}", fill="#111827", font=font)
    draw.text((18, 32), "green=GT reference, blue=model/student rollout, red=DAgger correction state/action, red square=agent end", fill="#374151", font=font)
    if gt_xy is not None:
        final_dist = float(np.linalg.norm(xy[-1] - gt_xy[-1]))
        closest = float(np.linalg.norm(xy - gt_xy[-1], axis=1).min())
        draw.text((18, 50), f"agent frames={len(xy)}  final_to_GT={final_dist:.2f}m  closest_to_GT_end={closest:.2f}m", fill="#374151", font=font)
    img.save(output)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="DAgger JSONL file or collection directory.")
    parser.add_argument("-o", "--output", type=Path, default=Path("outputs/dagger/trajectory.gif"))
    parser.add_argument("--episode-id", help="Episode id to render. Defaults to the episode with most records.")
    parser.add_argument("--list-episodes", action="store_true", help="List episode ids and record counts, then exit.")
    parser.add_argument("--global-state", action="store_true", help="Use global_state_xyzyaw instead of state_xyzyaw.")
    parser.add_argument(
        "--gt-dataset",
        type=Path,
        help="Habitat JSON/JSON.GZ fallback when DAgger records do not embed reference_path_gps.",
    )
    parser.add_argument("--no-gt", action="store_true", help="Do not overlay GT reference_path.")
    parser.add_argument("--fps", type=int, default=4)
    parser.add_argument("--dpi", type=int, default=120, help="Controls GIF canvas size.")
    parser.add_argument("--trail", type=int, default=80, help="Number of recent points highlighted in blue.")
    parser.add_argument("--no-teacher", action="store_true", help="Do not draw teacher action endpoint arrows.")
    parser.add_argument("--no-student", action="store_true", help="Do not draw student action endpoint arrows.")
    parser.add_argument("--static", action="store_true", help="Write a static PNG overview instead of an animated GIF.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = load_all_records(args.input)
    grouped = group_episodes(records)
    if args.list_episodes:
        for episode_id, episode_records in sorted(grouped.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            print(f"{episode_id}\t{len(episode_records)}")
        return

    episode_id, episode_records = choose_episode(grouped, args.episode_id)
    gt_xy = None
    if not args.no_gt:
        gt_xy = embedded_reference_path(episode_records)
        if gt_xy is None:
            gt_xy = load_gt_reference_path(
                episode_id,
                dataset_path=args.gt_dataset,
                scene_id=str(episode_records[0].get("scene_id", "") or ""),
            )
    if args.static:
        render_static_overview(
            episode_records,
            args.output,
            episode_id=episode_id,
            use_global=args.global_state,
            dpi=args.dpi,
            gt_xy=gt_xy,
        )
    else:
        render_episode(
            episode_records,
            args.output,
            episode_id=episode_id,
            use_global=args.global_state,
            fps=args.fps,
            dpi=args.dpi,
            trail=args.trail,
            show_teacher=not args.no_teacher,
            show_student=not args.no_student,
            gt_xy=gt_xy,
        )
    gt_note = "with_gt" if gt_xy is not None else "no_gt"
    print(f"Wrote {args.output} from episode_id={episode_id} records={len(episode_records)} {gt_note}")


if __name__ == "__main__":
    main()
