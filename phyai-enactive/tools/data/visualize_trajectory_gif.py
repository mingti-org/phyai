#!/usr/bin/env python3
"""Render an sharded trajectory / LeRobot upload episode as an animated trajectory GIF.

The tool is intentionally lightweight: it reads one episode parquet, decodes the
matching ``video.front`` mp4 when available, and writes a side-by-side animation:
first-person RGB on the left, top-down xy trajectory on the right.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _load_info(root: Path) -> dict[str, Any]:
    return json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))


def _episode_video_path(root: Path, info: dict[str, Any], episode_index: int) -> Path:
    chunk = episode_index // int(info.get("chunks_size", 1000))
    template = str(info["video_path"])
    return root / template.format(
        episode_chunk=chunk,
        episode_index=episode_index,
        video_key="video.front",
    )


def _episode_parquet_path(root: Path, info: dict[str, Any], episode_index: int) -> Path:
    chunk = episode_index // int(info.get("chunks_size", 1000))
    template = str(info["data_path"])
    return root / template.format(episode_chunk=chunk, episode_index=episode_index)


def _state_yaw_rad(state: np.ndarray) -> float:
    qz = float(state[5])
    qw = float(state[6])
    return math.atan2(2.0 * qz * qw, 1.0 - 2.0 * qz * qz)


def _safe_text(text: str, max_len: int = 72) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= max_len else text[: max_len - 3] + "..."


def _task_text(root: Path, episode_index: int) -> str:
    path = root / "meta" / "tasks.jsonl"
    if not path.exists():
        return ""
    for item in _read_jsonl(path):
        if int(item.get("task_index", -1)) != episode_index:
            continue
        raw = item.get("task", "")
        try:
            parsed = json.loads(raw)
            return str(parsed.get("task", raw))
        except Exception:
            return str(raw)
    return ""


def _episode_indices(root: Path) -> list[int]:
    episodes = _read_jsonl(root / "meta" / "episodes.jsonl")
    return sorted(int(ep["episode_index"]) for ep in episodes)


def _load_video_frames(path: Path, wanted: list[int], size: tuple[int, int]) -> dict[int, Image.Image]:
    frames: dict[int, Image.Image] = {}
    if not path.exists():
        return frames
    wanted_set = set(int(i) for i in wanted)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return frames
    idx = 0
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if idx in wanted_set:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(rgb).resize(size, Image.Resampling.BILINEAR)
                frames[idx] = img
                if len(frames) == len(wanted_set):
                    break
            idx += 1
    finally:
        cap.release()
    return frames


def _font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates: list[str] = []
    if bold:
        candidates.extend(
            [
                "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
                "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc",
            ]
        )
    candidates.extend(
        [
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
            "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
            "/usr/share/fonts/truetype/arphic/uming.ttc",
            "/usr/share/fonts/truetype/arphic/ukai.ttc",
        ]
    )
    if bold:
        candidates.append("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
    candidates.extend(
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _wrap_text_px(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    max_width: int,
    *,
    max_lines: int = 2,
) -> list[str]:
    text = " ".join(str(text).split())
    if not text:
        return []

    lines: list[str] = []
    current = ""
    for ch in text:
        candidate = current + ch
        if not current or draw.textlength(candidate, font=font) <= max_width:
            current = candidate
            continue

        lines.append(current)
        if len(lines) >= max_lines:
            last = lines[-1]
            while last and draw.textlength(last + "...", font=font) > max_width:
                last = last[:-1]
            lines[-1] = last + "..." if last else "..."
            return lines
        current = ch

    if current and len(lines) < max_lines:
        lines.append(current)
    return lines


def _project_xy(
    xy: np.ndarray,
    *,
    width: int,
    height: int,
    pad: int = 28,
) -> tuple[np.ndarray, float]:
    lo = xy.min(axis=0)
    hi = xy.max(axis=0)
    center = (lo + hi) / 2.0
    span = np.maximum(hi - lo, 1e-3)
    scale = min((width - 2 * pad) / max(span[0], 1e-3), (height - 2 * pad) / max(span[1], 1e-3))
    pts = np.empty_like(xy, dtype=np.float64)
    pts[:, 0] = width / 2.0 + (xy[:, 0] - center[0]) * scale
    pts[:, 1] = height / 2.0 - (xy[:, 1] - center[1]) * scale
    return pts, float(scale)


def _draw_topdown(
    states: np.ndarray,
    current: int,
    *,
    size: tuple[int, int],
    instruction: str,
    episode_index: int,
) -> Image.Image:
    width, height = size
    img = Image.new("RGB", size, (250, 250, 248))
    draw = ImageDraw.Draw(img)
    title_font = _font(16, bold=True)
    small_font = _font(12)

    xy = states[:, :2].astype(np.float64)
    pts, scale = _project_xy(xy, width=width, height=height - 44, pad=28)
    pts[:, 1] += 34

    draw.rectangle((0, 0, width - 1, height - 1), outline=(190, 190, 185), width=1)
    draw.text((12, 8), f"episode {episode_index:06d}  frame {current}/{len(states)-1}", fill=(20, 25, 35), font=title_font)
    instruction_lines = _wrap_text_px(draw, instruction, small_font, width - 24, max_lines=2)
    text_y = height - 6 - 16 * max(1, len(instruction_lines))
    for line in instruction_lines:
        draw.text((12, text_y), line, fill=(70, 70, 70), font=small_font)
        text_y += 16

    if len(pts) > 1:
        full = [tuple(p) for p in pts]
        done = [tuple(p) for p in pts[: current + 1]]
        draw.line(full, fill=(210, 185, 185), width=2)
        if len(done) > 1:
            draw.line(done, fill=(220, 45, 45), width=4)

    start = tuple(pts[0])
    end = tuple(pts[-1])
    cur = tuple(pts[current])
    draw.ellipse((start[0] - 5, start[1] - 5, start[0] + 5, start[1] + 5), fill=(20, 150, 70))
    draw.ellipse((end[0] - 5, end[1] - 5, end[0] + 5, end[1] + 5), fill=(30, 30, 30))
    draw.ellipse((cur[0] - 7, cur[1] - 7, cur[0] + 7, cur[1] + 7), fill=(40, 95, 210), outline=(255, 255, 255), width=2)

    yaw = _state_yaw_rad(states[current])
    heading_px = 0.28 * scale
    hx = cur[0] + math.cos(yaw) * heading_px
    hy = cur[1] - math.sin(yaw) * heading_px
    draw.line((cur[0], cur[1], hx, hy), fill=(25, 25, 25), width=3)
    draw.text((width - 88, 10), f"x={states[current,0]:.2f}", fill=(55, 55, 55), font=small_font)
    draw.text((width - 88, 26), f"y={states[current,1]:.2f}", fill=(55, 55, 55), font=small_font)
    return img


def _make_frame(
    video_img: Image.Image | None,
    topdown: Image.Image,
    *,
    canvas_size: tuple[int, int],
) -> Image.Image:
    canvas = Image.new("RGB", canvas_size, (238, 238, 235))
    if video_img is not None:
        canvas.paste(video_img, (0, 0))
    else:
        left = Image.new("RGB", (canvas_size[0] - topdown.width, canvas_size[1]), (35, 38, 42))
        d = ImageDraw.Draw(left)
        d.text((18, 18), "video.front unavailable", fill=(235, 235, 235), font=_font(16, bold=True))
        canvas.paste(left, (0, 0))
    canvas.paste(topdown, (canvas_size[0] - topdown.width, 0))
    return canvas


def list_episodes(root: Path) -> None:
    episodes_by_index = {idx: ep for idx, ep in ((int(ep["episode_index"]), ep) for ep in _read_jsonl(root / "meta" / "episodes.jsonl"))}
    for idx in sorted(episodes_by_index):
        ep = episodes_by_index[idx]
        task = _task_text(root, idx)
        print(f"{idx:06d} length={ep.get('length')} task={_safe_text(task, 100)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path, help="LeRobot/sharded trajectory root directory.")
    parser.add_argument("--episode-index", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("outputs/data/sharded trajectory_trajectory.gif"))
    parser.add_argument("--all-episodes", action="store_true", help="Render every episode listed in meta/episodes.jsonl.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory used with --all-episodes.")
    parser.add_argument(
        "--output-template",
        default="episode_{episode_index:06d}_trajectory.gif",
        help="Filename template used with --all-episodes; supports {episode_index}.",
    )
    parser.add_argument("--list-episodes", action="store_true")
    parser.add_argument("--stride", type=int, default=5, help="Use every Nth frame in the GIF.")
    parser.add_argument("--max-gif-frames", type=int, default=120)
    parser.add_argument("--fps", type=float, default=8.0)
    parser.add_argument("--video-width", type=int, default=360)
    parser.add_argument("--video-height", type=int, default=270)
    parser.add_argument("--map-width", type=int, default=420)
    parser.add_argument("--map-height", type=int, default=270)
    return parser.parse_args()


def render_episode(root: Path, info: dict[str, Any], args: argparse.Namespace, episode_index: int, output: Path) -> None:
    parquet = _episode_parquet_path(root, info, episode_index)
    video = _episode_video_path(root, info, episode_index)
    df = pd.read_parquet(parquet)
    states = np.stack([np.asarray(v, dtype=np.float64).reshape(7) for v in df["observation.state"].to_list()])
    if len(states) < 1:
        raise ValueError(f"empty episode: {parquet}")

    stride = max(1, int(args.stride))
    indices = list(range(0, len(states), stride))
    if indices[-1] != len(states) - 1:
        indices.append(len(states) - 1)
    if len(indices) > args.max_gif_frames:
        keep = np.linspace(0, len(indices) - 1, int(args.max_gif_frames)).round().astype(int)
        indices = [indices[int(i)] for i in keep]

    video_size = (int(args.video_width), int(args.video_height))
    map_size = (int(args.map_width), int(args.map_height))
    video_frames = _load_video_frames(video, indices, video_size)
    instruction = _task_text(root, episode_index)
    canvases = []
    for idx in indices:
        top = _draw_topdown(states, idx, size=map_size, instruction=instruction, episode_index=episode_index)
        canvases.append(_make_frame(video_frames.get(idx), top, canvas_size=(video_size[0] + map_size[0], max(video_size[1], map_size[1]))))

    output.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = int(round(1000.0 / max(0.1, float(args.fps))))
    canvases[0].save(
        output,
        save_all=True,
        append_images=canvases[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    print(f"[gif] {output} frames={len(canvases)} source_frames={len(states)} stride={stride}")


def main() -> int:
    args = parse_args()
    root = args.dataset_root.resolve()
    if args.list_episodes:
        list_episodes(root)
        return 0

    info = _load_info(root)
    if args.all_episodes:
        output_dir = args.output_dir if args.output_dir is not None else args.output.parent
        for episode_index in _episode_indices(root):
            name = args.output_template.format(episode_index=episode_index)
            render_episode(root, info, args, episode_index, output_dir / name)
        return 0

    render_episode(root, info, args, int(args.episode_index), args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
