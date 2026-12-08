"""Compose Habitat video birdview crops with Enactive closed-loop snapshots.

This is an offline helper for completed canary runs. Server-side inference
snapshots are created before Habitat executes the returned action sequence, so
they cannot directly include the post-action Habitat map. This script reads the
completed `vis/<scene>/<episode>.mp4`, crops the right-side birdview panel at
the snapshot step and after the returned action chunk, then writes a compact
`infer_*_birdview.png` beside the original snapshot.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageChops, ImageDraw, PngImagePlugin


@dataclass(frozen=True)
class SnapshotMeta:
    txt_path: Path
    png_path: Path
    episode_id: str
    step_id: int
    actions: list[int]


def _load_episode_scene_index(result_json: Path) -> dict[str, str]:
    index: dict[str, str] = {}
    if not result_json.exists():
        return index
    for line in result_json.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        episode_id = str(row.get("episode_id", "")).strip()
        scene_id = str(row.get("scene_id", "")).strip()
        if episode_id and scene_id:
            index[episode_id] = scene_id
    return index


def _episode_id_from_folder(folder: Path) -> str:
    name = folder.name
    if "_" in name:
        return name.split("_", 1)[0]
    return name


def _parse_actions(value: str) -> list[int]:
    try:
        parsed = ast.literal_eval(value.strip())
    except Exception:
        return []
    if not isinstance(parsed, (list, tuple)):
        return []
    actions: list[int] = []
    for item in parsed:
        try:
            actions.append(int(item))
        except Exception:
            continue
    return actions


def _parse_snapshot_meta(txt_path: Path) -> SnapshotMeta | None:
    png_path = txt_path.with_suffix(".png")
    if not png_path.exists():
        return None
    step_id = None
    actions: list[int] = []
    for raw_line in txt_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if line.startswith("actions:"):
            actions = _parse_actions(line.split(":", 1)[1])
        elif line.startswith("step_id:"):
            try:
                step_id = int(float(line.split(":", 1)[1].strip()))
            except Exception:
                pass
    if step_id is None:
        match = re.search(r"step(?:_|=)(\d+)", txt_path.read_text(encoding="utf-8", errors="ignore"))
        step_id = int(match.group(1)) if match else 0
    return SnapshotMeta(
        txt_path=txt_path,
        png_path=png_path,
        episode_id=_episode_id_from_folder(txt_path.parent),
        step_id=int(step_id),
        actions=actions,
    )


def _read_birdview_panels(video_path: Path, frame_indices: set[int], crop: str) -> dict[int, Image.Image]:
    """Read many birdview panels from one Habitat video in a single pass."""
    if not frame_indices:
        return {}
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            return {}
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        original_to_clipped: dict[int, int] = {}
        for raw_index in frame_indices:
            original = max(0, int(raw_index))
            clipped = min(original, frame_count - 1) if frame_count > 0 else original
            original_to_clipped[original] = max(0, clipped)
        wanted = sorted(set(original_to_clipped.values()))
        panels_by_clipped: dict[int, Image.Image] = {}
        current = 0
        for target in wanted:
            if target < current:
                cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                current = target
            while current <= target:
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    break
                if current == target:
                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    frame = Image.fromarray(frame_rgb)
                    panels_by_clipped[target] = _trim_birdview_panel(_crop_birdview(frame, crop))
                current += 1
        return {
            original: panels_by_clipped[clipped]
            for original, clipped in original_to_clipped.items()
            if clipped in panels_by_clipped
        }
    finally:
        cap.release()


def _crop_birdview(frame: Image.Image, crop: str) -> Image.Image:
    w, h = frame.size
    if crop == "right-third":
        box = (int(w * 2 / 3), 0, w, h)
    elif crop == "right-40":
        box = (int(w * 0.60), 0, w, h)
    else:
        box = (w // 2, 0, w, h)
    return frame.crop(box)


def _trim_white(image: Image.Image, margin: int = 12) -> Image.Image:
    rgb = image.convert("RGB")
    bg = Image.new("RGB", rgb.size, (255, 255, 255))
    diff = ImageChops.difference(rgb, bg)
    bbox = diff.getbbox()
    if bbox is None:
        return rgb
    left = max(0, bbox[0] - margin)
    top = max(0, bbox[1] - margin)
    right = min(rgb.size[0], bbox[2] + margin)
    bottom = min(rgb.size[1], bbox[3] + margin)
    return rgb.crop((left, top, right, bottom))


def _trim_birdview_panel(image: Image.Image, margin: int = 18) -> Image.Image:
    rgb = image.convert("RGB")
    arr = np.asarray(rgb).astype(np.int16)
    # Keep colored/gray map content and drop the large white padding that
    # Habitat's composed videos often leave around the birdview panel.
    non_white = np.any(arr < 245, axis=2)
    rows = np.where(non_white.any(axis=1))[0]
    cols = np.where(non_white.any(axis=0))[0]
    if rows.size == 0 or cols.size == 0:
        return rgb
    left = max(0, int(cols[0]) - margin)
    top = max(0, int(rows[0]) - margin)
    right = min(rgb.size[0], int(cols[-1]) + margin + 1)
    bottom = min(rgb.size[1], int(rows[-1]) + margin + 1)
    return rgb.crop((left, top, right, bottom))


def _compose_with_birdviews(
    snapshot: Image.Image,
    before: Image.Image,
    after: Image.Image,
    *,
    title_before: str,
    title_after: str,
    trim: bool,
) -> Image.Image:
    if trim:
        snapshot = _trim_white(snapshot)
    snapshot = snapshot.convert("RGB")
    before = before.convert("RGB")
    after = after.convert("RGB")

    target_w = max(snapshot.size[0], 1200)
    if snapshot.size[0] != target_w:
        new_h = int(round(snapshot.size[1] * target_w / snapshot.size[0]))
        snapshot = snapshot.resize((target_w, new_h), Image.Resampling.LANCZOS)

    pad = 18
    label_h = 28
    panel_w = (target_w - pad * 3) // 2
    panel_h = int(round(panel_w * before.size[1] / max(1, before.size[0])))
    max_panel_h = 360
    if panel_h > max_panel_h:
        panel_h = max_panel_h
        panel_w = int(round(panel_h * before.size[0] / max(1, before.size[1])))
    before = before.resize((panel_w, panel_h), Image.Resampling.LANCZOS)
    after = after.resize((panel_w, panel_h), Image.Resampling.LANCZOS)

    canvas_h = snapshot.size[1] + pad + label_h + panel_h + pad
    canvas = Image.new("RGB", (target_w, canvas_h), "white")
    canvas.paste(snapshot, ((target_w - snapshot.size[0]) // 2, 0))

    draw = ImageDraw.Draw(canvas)
    y0 = snapshot.size[1] + pad
    x_before = pad
    x_after = target_w - pad - panel_w
    draw.text((x_before, y0), title_before, fill=(0, 0, 0))
    draw.text((x_after, y0), title_after, fill=(0, 0, 0))
    canvas.paste(before, (x_before, y0 + label_h))
    canvas.paste(after, (x_after, y0 + label_h))
    return canvas


def _iter_snapshots(closed_loop_dir: Path, episodes: set[str] | None) -> list[SnapshotMeta]:
    root = closed_loop_dir / "enactive_server_snapshots"
    metas: list[SnapshotMeta] = []
    if not root.exists():
        return metas
    for txt_path in sorted(root.glob("*/infer_*.txt")):
        meta = _parse_snapshot_meta(txt_path)
        if meta is None:
            continue
        if episodes and meta.episode_id not in episodes:
            continue
        metas.append(meta)
    return metas


def _snapshot_stem_matches(path: Path, allowed: set[str] | None) -> bool:
    if not allowed:
        return True
    stem = path.stem
    name = path.name
    return stem in allowed or name in allowed


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "给闭环 canary 的 infer_*.png 追加 Habitat 视频右侧鸟视图："
            "左图为执行前，右图为执行返回动作序列后。"
        )
    )
    parser.add_argument("closed_loop_dir", type=Path, help="closed_loop 输出目录，里面应有 result.json、vis/、enactive_server_snapshots/。")
    parser.add_argument("--episodes", nargs="*", help="只处理这些 episode_id，例如 --episodes 1 9。")
    parser.add_argument(
        "--snapshots",
        nargs="*",
        help="只处理这些 infer PNG/TXT stem，例如 infer_20260616_144344_128579。",
    )
    parser.add_argument("--max-snapshots", type=int, default=0, help="最多处理多少张；0 表示不限制。")
    parser.add_argument("--name-tag", default="_birdview", help="输出文件名附加标记；默认生成 infer_xxx_birdview.png。")
    parser.add_argument("--overwrite", action="store_true", help="覆盖原 infer_*.png；默认不覆盖。")
    parser.add_argument("--no-trim", action="store_true", help="不裁掉原 snapshot 周围空白。")
    parser.add_argument(
        "--crop",
        choices=["right-half", "right-40", "right-third"],
        default="right-40",
        help="从视频帧中裁剪哪一块作为鸟视图。",
    )
    args = parser.parse_args()

    closed_loop_dir = args.closed_loop_dir
    scene_index = _load_episode_scene_index(closed_loop_dir / "result.json")
    episodes = {str(x) for x in args.episodes} if args.episodes else None
    snapshot_stems = {str(x).removesuffix(".png").removesuffix(".txt") for x in args.snapshots} if args.snapshots else None
    snapshots = [
        meta
        for meta in _iter_snapshots(closed_loop_dir, episodes)
        if _snapshot_stem_matches(meta.png_path, snapshot_stems)
    ]
    if args.max_snapshots and args.max_snapshots > 0:
        snapshots = snapshots[: args.max_snapshots]

    entries: list[tuple[SnapshotMeta, Path, int, int]] = []
    skipped = 0
    for meta in snapshots:
        scene_id = scene_index.get(meta.episode_id)
        if not scene_id:
            skipped += 1
            continue
        video_path = closed_loop_dir / "vis" / scene_id / f"{meta.episode_id}.mp4"
        if not video_path.exists():
            skipped += 1
            continue

        # Habitat videos in this evaluator are written after each env.step().
        # A server snapshot at step S is produced before executing the returned
        # action chunk, so the closest available "before" video frame is S-1.
        before_index = max(0, meta.step_id - 1)
        after_index = max(0, meta.step_id + max(1, len(meta.actions)) - 1)
        entries.append((meta, video_path, before_index, after_index))

    entries_by_video: dict[Path, list[tuple[SnapshotMeta, int, int]]] = {}
    for meta, video_path, before_index, after_index in entries:
        entries_by_video.setdefault(video_path, []).append((meta, before_index, after_index))

    written = 0
    for video_path, video_entries in entries_by_video.items():
        needed_frames: set[int] = set()
        for _, before_index, after_index in video_entries:
            needed_frames.add(before_index)
            needed_frames.add(after_index)
        birdviews = _read_birdview_panels(video_path, needed_frames, args.crop)
        if not birdviews:
            skipped += len(video_entries)
            continue

        for meta, before_index, after_index in video_entries:
            before = birdviews.get(before_index)
            after = birdviews.get(after_index)
            if before is None or after is None:
                skipped += 1
                continue
            snapshot = Image.open(meta.png_path)
            # Idempotency for in-place overwrite: a PNG text marker records that the
            # birdview was already composed, so re-running does not stack it twice.
            # (Previously a persisted `*_raw_no_birdview.png` backup served this role;
            # we no longer write that backup.)
            if args.overwrite and snapshot.info.get("enactive_birdview") == "1":
                skipped += 1
                continue
            out = _compose_with_birdviews(
                snapshot,
                before,
                after,
                title_before=f"Birdview before move | ep {meta.episode_id} step {meta.step_id}",
                title_after=f"Birdview after returned {len(meta.actions)} actions",
                trim=not args.no_trim,
            )
            if args.overwrite:
                pnginfo = PngImagePlugin.PngInfo()
                pnginfo.add_text("enactive_birdview", "1")
                out.save(meta.png_path, pnginfo=pnginfo)
            else:
                out_path = meta.png_path.with_name(f"{meta.png_path.stem}{args.name_tag}{meta.png_path.suffix}")
                out.save(out_path)
            written += 1

    print(json.dumps({"written": written, "skipped": skipped}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
