#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from safetensors.torch import load_file
from transformers import AutoProcessor
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionConfig, Qwen3VLVisionModel


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from enactive.core.checkpoint.policy_loader import validate_loadable_policy_checkpoint

INTERNAL_DIR_NAMES = {"data", "meta", "videos", "images"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}


@dataclass
class ImageSample:
    sample_id: str
    split: str
    path: Path
    source_path: str
    dataset: str
    episode: str
    frame_index: int
    width: int
    height: int


def _safe_name(text: str) -> str:
    text = str(text or "").strip()
    text = re.sub(r"[^\w.-]+", "_", text, flags=re.UNICODE)
    return text[:180] or "sample"


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _resize_if_requested(image: Image.Image, resize_wh: tuple[int, int] | None) -> Image.Image:
    if resize_wh is None:
        return image
    if image.size == resize_wh:
        return image
    return image.resize(resize_wh, Image.Resampling.BICUBIC)


def _parse_train_dataset(video_path: Path) -> tuple[str, str]:
    parts = list(video_path.parts)
    dataset = "train"
    if "upload" in parts and "videos" in parts:
        start = parts.index("upload") + 1
        end = parts.index("videos")
        dataset = "/".join(parts[start:end])
    episode = video_path.stem
    return dataset, episode


def _is_internal_dataset_path(path: Path, root: Path) -> bool:
    rel = path.relative_to(root)
    return any(part in INTERNAL_DIR_NAMES or part.startswith("chunk-") for part in rel.parts)


def _has_realworld_media(path: Path) -> bool:
    if not path.is_dir():
        return False
    for subdir, exts in (("videos", VIDEO_EXTS), ("images", IMAGE_EXTS)):
        media_root = path / subdir
        if media_root.exists():
            for file_path in media_root.rglob("*"):
                if file_path.is_file() and file_path.suffix.lower() in exts:
                    return True
    for file_path in path.iterdir():
        if file_path.is_file() and file_path.suffix.lower() in (IMAGE_EXTS | VIDEO_EXTS):
            return True
    return False


def discover_realworld_dataset_dirs(root: Path) -> list[Path]:
    root = root.resolve()
    if not root.exists():
        raise FileNotFoundError(root)
    candidates = [
        path
        for path in [root, *sorted(root.rglob("*"))]
        if path.is_dir() and not _is_internal_dataset_path(path, root) and _has_realworld_media(path)
    ]
    leaves = [path for path in candidates if not any(other != path and other.is_relative_to(path) for other in candidates)]
    return sorted(leaves, key=lambda p: str(p))


def _realworld_dataset_rel(root: Path, dataset_dir: Path) -> str:
    rel = dataset_dir.relative_to(root)
    return str(rel) if str(rel) != "." else dataset_dir.name


def _list_realworld_media(dataset_dir: Path) -> tuple[list[Path], list[Path]]:
    videos: list[Path] = []
    images: list[Path] = []
    if (dataset_dir / "videos").exists():
        videos.extend(
            p for p in sorted((dataset_dir / "videos").rglob("*")) if p.is_file() and p.suffix.lower() in VIDEO_EXTS
        )
    if (dataset_dir / "images").exists():
        images.extend(
            p for p in sorted((dataset_dir / "images").rglob("*")) if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
    videos.extend(p for p in sorted(dataset_dir.iterdir()) if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
    images.extend(p for p in sorted(dataset_dir.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    return videos, images


def _video_frame_count(video_path: Path) -> int:
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            return 0
        return int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        cap.release()


def _save_video_frame(
    video_path: Path,
    out_path: Path,
    frame_index: int,
    resize_wh: tuple[int, int] | None,
) -> bool:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return False
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            return False
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = _resize_if_requested(Image.fromarray(frame_rgb), resize_wh)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(out_path, quality=92)
        return True
    finally:
        cap.release()


def _copy_realworld_image(src: Path, out_path: Path, resize_wh: tuple[int, int] | None) -> bool:
    try:
        with Image.open(src).convert("RGB") as image:
            image = _resize_if_requested(image, resize_wh)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            image.save(out_path, quality=92)
        return True
    except Exception:
        return False


def extract_train_frames(
    *,
    video_root: Path,
    out_dir: Path,
    frames_per_video: int,
    max_videos: int,
    force: bool,
    resize_wh: tuple[int, int] | None,
) -> list[ImageSample]:
    out_dir = _ensure_dir(out_dir)
    videos = sorted(video_root.rglob("*.mp4"))
    if max_videos > 0:
        videos = videos[:max_videos]
    samples: list[ImageSample] = []
    for video_path in videos:
        dataset, episode = _parse_train_dataset(video_path)
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"[warn] cannot open video: {video_path}")
            continue
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if frame_count <= 0:
            frame_count = 1
        n = max(1, int(frames_per_video))
        indices = np.linspace(0, max(0, frame_count - 1), n, dtype=np.int64)
        for frame_index in indices:
            sample_id = f"train__{_safe_name(dataset)}__{episode}__f{int(frame_index):06d}"
            out_path = out_dir / f"{sample_id}.jpg"
            if force or not out_path.exists():
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    continue
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                image = _resize_if_requested(Image.fromarray(frame_rgb), resize_wh)
                image.save(out_path, quality=92)
            try:
                with Image.open(out_path) as im:
                    width, height = im.size
            except Exception:
                continue
            samples.append(
                ImageSample(
                    sample_id=sample_id,
                    split="train",
                    path=out_path,
                    source_path=str(video_path),
                    dataset=dataset,
                    episode=episode,
                    frame_index=int(frame_index),
                    width=width,
                    height=height,
                )
            )
        cap.release()
    return samples


def collect_realworld_upload_frames(
    *,
    root: Path,
    out_dir: Path,
    frames_per_video: int,
    max_frames: int,
    force: bool,
    resize_wh: tuple[int, int] | None,
) -> list[ImageSample]:
    out_dir = _ensure_dir(out_dir)
    samples: list[ImageSample] = []
    dataset_dirs = discover_realworld_dataset_dirs(root)
    for dataset_dir in dataset_dirs:
        dataset_rel = _realworld_dataset_rel(root.resolve(), dataset_dir)
        videos, images = _list_realworld_media(dataset_dir)
        for video_path in videos:
            frame_count = max(1, _video_frame_count(video_path))
            indices = np.linspace(0, max(0, frame_count - 1), max(1, int(frames_per_video)), dtype=np.int64)
            camera = video_path.parent.name if video_path.parent != dataset_dir else "video"
            episode = video_path.stem
            for frame_index in indices:
                if max_frames > 0 and len(samples) >= max_frames:
                    return samples
                sample_id = (
                    f"realworld__{_safe_name(dataset_rel)}__{_safe_name(camera)}__"
                    f"{_safe_name(episode)}__f{int(frame_index):06d}"
                )
                dst = out_dir / _safe_name(dataset_rel) / f"{sample_id}.jpg"
                if force or not dst.exists():
                    if not _save_video_frame(video_path, dst, int(frame_index), resize_wh):
                        continue
                try:
                    with Image.open(dst) as im:
                        width, height = im.size
                except Exception:
                    continue
                samples.append(
                    ImageSample(
                        sample_id=sample_id,
                        split="realworld",
                        path=dst,
                        source_path=str(video_path),
                        dataset=dataset_rel,
                        episode=f"{camera}/{episode}",
                        frame_index=int(frame_index),
                        width=width,
                        height=height,
                    )
                )
        for src in images:
            if max_frames > 0 and len(samples) >= max_frames:
                return samples
            rel_src = src.relative_to(dataset_dir)
            sample_id = f"realworld__{_safe_name(dataset_rel)}__{_safe_name(str(rel_src.with_suffix('')))}"
            dst = out_dir / _safe_name(dataset_rel) / f"{sample_id}.jpg"
            if force or not dst.exists():
                if not _copy_realworld_image(src, dst, resize_wh):
                    continue
            try:
                with Image.open(dst) as im:
                    width, height = im.size
            except Exception:
                continue
            samples.append(
                ImageSample(
                    sample_id=sample_id,
                    split="realworld",
                    path=dst,
                    source_path=str(src),
                    dataset=dataset_rel,
                    episode=str(rel_src.parent),
                    frame_index=-1,
                    width=width,
                    height=height,
                )
            )
    return samples


def load_qwen3_vl_vision(checkpoint: Path, *, device: str, dtype: torch.dtype) -> Qwen3VLVisionModel:
    validate_loadable_policy_checkpoint(checkpoint)
    with (checkpoint / "config.json").open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    vision_cfg = cfg["vlm_config"]["vl_config"]["vision_config"]
    model = Qwen3VLVisionModel(Qwen3VLVisionConfig(**vision_cfg))

    with (checkpoint / "model.safetensors.index.json").open("r", encoding="utf-8") as f:
        weight_map = json.load(f)["weight_map"]
    shard_names = sorted({v for k, v in weight_map.items() if k.startswith("understander.model.visual.")})
    state: dict[str, torch.Tensor] = {}
    for shard_name in shard_names:
        shard = load_file(str(checkpoint / shard_name), device="cpu")
        for key, value in shard.items():
            if not key.startswith("understander.model.visual."):
                continue
            if ".temporal_" in key:
                continue
            state[key[len("understander.model.visual.") :]] = value
    missing, unexpected = model.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"Qwen3-VL vision load mismatch: missing={missing[:8]}, unexpected={unexpected[:8]}")
    model.eval().to(device=device, dtype=dtype)
    return model


def encode_samples(
    *,
    samples: list[ImageSample],
    checkpoint: Path,
    device: str,
    batch_size: int,
    dtype: torch.dtype,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    processor = AutoProcessor.from_pretrained(str(checkpoint), fix_mistral_regex=True)
    model = load_qwen3_vl_vision(checkpoint, device=device, dtype=dtype)
    merge = int(getattr(model, "spatial_merge_size", 2))

    vectors: list[np.ndarray] = []
    rows: list[dict[str, Any]] = []
    for start in range(0, len(samples), batch_size):
        batch = samples[start : start + batch_size]
        images = [Image.open(s.path).convert("RGB") for s in batch]
        inputs = processor.image_processor(images=images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device=device, dtype=dtype)
        grid = inputs["image_grid_thw"].to(device=device)
        with torch.no_grad():
            output = model(pixel_values, grid_thw=grid)
            feats = output[0] if isinstance(output, (tuple, list)) else output
        feats = feats.float().cpu()
        grid_cpu = grid.cpu().numpy().astype(int)
        sizes = (grid.cpu().prod(dim=1) // (merge**2)).tolist()
        offset = 0
        for sample, thw, size in zip(batch, grid_cpu, sizes, strict=True):
            cur = feats[offset : offset + int(size)]
            offset += int(size)
            vec = cur.mean(dim=0)
            vec = torch.nn.functional.normalize(vec, dim=0).numpy().astype(np.float32)
            vectors.append(vec)
            rows.append(
                {
                    "sample_id": sample.sample_id,
                    "split": sample.split,
                    "path": str(sample.path),
                    "source_path": sample.source_path,
                    "dataset": sample.dataset,
                    "episode": sample.episode,
                    "frame_index": sample.frame_index,
                    "width": sample.width,
                    "height": sample.height,
                    "aspect": sample.width / max(1, sample.height),
                    "grid_t": int(thw[0]),
                    "grid_h": int(thw[1]),
                    "grid_w": int(thw[2]),
                    "token_count": int(size),
                }
            )
        for image in images:
            image.close()
        print(f"[encode] {min(start + batch_size, len(samples))}/{len(samples)}")
    return np.stack(vectors, axis=0), rows


def cosine_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return 1.0 - np.matmul(a, b.T)


def nearest_rows(
    *,
    query_vecs: np.ndarray,
    ref_vecs: np.ndarray,
    query_rows: list[dict[str, Any]],
    ref_rows: list[dict[str, Any]],
    k: int,
) -> list[dict[str, Any]]:
    dist = cosine_distance(query_vecs, ref_vecs)
    nn = np.argsort(dist, axis=1)[:, :k]
    rows: list[dict[str, Any]] = []
    for qi, indices in enumerate(nn):
        for rank, ri in enumerate(indices, start=1):
            q = query_rows[qi]
            r = ref_rows[int(ri)]
            rows.append(
                {
                    "query_id": q["sample_id"],
                    "query_path": q["path"],
                    "query_dataset": q["dataset"],
                    "query_episode": q["episode"],
                    "query_width": q["width"],
                    "query_height": q["height"],
                    "query_grid": f"{q['grid_t']}x{q['grid_h']}x{q['grid_w']}",
                    "rank": rank,
                    "distance": float(dist[qi, int(ri)]),
                    "ref_id": r["sample_id"],
                    "ref_path": r["path"],
                    "ref_source_path": r["source_path"],
                    "ref_dataset": r["dataset"],
                    "ref_episode": r["episode"],
                    "ref_frame_index": r["frame_index"],
                    "ref_width": r["width"],
                    "ref_height": r["height"],
                    "ref_grid": f"{r['grid_t']}x{r['grid_h']}x{r['grid_w']}",
                }
            )
    return rows


def self_nearest_rows(
    *,
    vecs: np.ndarray,
    rows_in: list[dict[str, Any]],
    exclude_same_source: bool = False,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    dist = cosine_distance(vecs, vecs)
    np.fill_diagonal(dist, np.inf)
    if exclude_same_source:
        sources = [str(r["source_path"]) for r in rows_in]
        for i, source in enumerate(sources):
            for j, other in enumerate(sources):
                if source == other:
                    dist[i, j] = np.inf
    nn_idx = np.argmin(dist, axis=1)
    nn_dist = dist[np.arange(dist.shape[0]), nn_idx]
    rows: list[dict[str, Any]] = []
    for i, j in enumerate(nn_idx):
        q = rows_in[i]
        r = rows_in[int(j)]
        rows.append(
            {
                "query_id": q["sample_id"],
                "query_path": q["path"],
                "query_dataset": q["dataset"],
                "query_episode": q["episode"],
                "query_width": q["width"],
                "query_height": q["height"],
                "query_grid": f"{q['grid_t']}x{q['grid_h']}x{q['grid_w']}",
                "distance": float(nn_dist[i]),
                "ref_id": r["sample_id"],
                "ref_path": r["path"],
                "ref_source_path": r["source_path"],
                "ref_dataset": r["dataset"],
                "ref_episode": r["episode"],
                "ref_frame_index": r["frame_index"],
                "ref_width": r["width"],
                "ref_height": r["height"],
                "ref_grid": f"{r['grid_t']}x{r['grid_h']}x{r['grid_w']}",
            }
        )
    return nn_dist, rows


def leave_one_out_nn(vecs: np.ndarray) -> np.ndarray:
    dist = cosine_distance(vecs, vecs)
    np.fill_diagonal(dist, np.inf)
    return np.min(dist, axis=1)


def summarize(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    return {
        "n": float(values.size),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "p05": float(np.quantile(values, 0.05)),
        "p25": float(np.quantile(values, 0.25)),
        "median": float(np.quantile(values, 0.50)),
        "p75": float(np.quantile(values, 0.75)),
        "p90": float(np.quantile(values, 0.90)),
        "p95": float(np.quantile(values, 0.95)),
        "max": float(np.max(values)),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def image_tile(path: Path, size: tuple[int, int]) -> Image.Image:
    canvas = Image.new("RGB", size, (245, 245, 245))
    with Image.open(path).convert("RGB") as im:
        im.thumbnail(size, Image.Resampling.LANCZOS)
        x = (size[0] - im.width) // 2
        y = (size[1] - im.height) // 2
        canvas.paste(im, (x, y))
    return canvas


def draw_contact_sheet(
    *,
    out_path: Path,
    samples: list[dict[str, Any]],
    title: str,
    max_items: int = 40,
    cols: int = 5,
) -> None:
    rows = samples[:max_items]
    if not rows:
        return
    font = ImageFont.load_default()
    tile_w, tile_h = 220, 150
    label_h = 46
    sheet_w = cols * tile_w
    sheet_h = 36 + math.ceil(len(rows) / cols) * (tile_h + label_h)
    sheet = Image.new("RGB", (sheet_w, sheet_h), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 8), title, fill=(0, 0, 0), font=font)
    for idx, row in enumerate(rows):
        x = (idx % cols) * tile_w
        y = 36 + (idx // cols) * (tile_h + label_h)
        sheet.paste(image_tile(Path(row["path"]), (tile_w, tile_h)), (x, y))
        label = f"{row.get('dataset','')}\n{row.get('grid_t','')}x{row.get('grid_h','')}x{row.get('grid_w','')} {row.get('width','')}x{row.get('height','')}"
        draw.multiline_text((x + 4, y + tile_h + 2), label[:120], fill=(0, 0, 0), font=font, spacing=1)
    sheet.save(out_path, quality=92)


def draw_pair_sheet(
    *,
    out_path: Path,
    nn_rows: list[dict[str, Any]],
    title: str,
    max_pairs: int = 24,
    cols: int = 3,
) -> None:
    rows = nn_rows[:max_pairs]
    if not rows:
        return
    font = ImageFont.load_default()
    tile_w, tile_h = 210, 150
    pair_w, pair_h = tile_w * 2, tile_h + 62
    sheet_w = cols * pair_w
    sheet_h = 40 + math.ceil(len(rows) / cols) * pair_h
    sheet = Image.new("RGB", (sheet_w, sheet_h), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 10), title, fill=(0, 0, 0), font=font)
    for idx, row in enumerate(rows):
        x = (idx % cols) * pair_w
        y = 40 + (idx // cols) * pair_h
        sheet.paste(image_tile(Path(row["query_path"]), (tile_w, tile_h)), (x, y + 24))
        sheet.paste(image_tile(Path(row["ref_path"]), (tile_w, tile_h)), (x + tile_w, y + 24))
        draw.text((x + 4, y + 2), f"realworld -> train  d={row['distance']:.4f}", fill=(0, 0, 0), font=font)
        label = f"L realworld {row['query_grid']} | R {row['ref_dataset']} {row['ref_grid']}"
        draw.text((x + 4, y + tile_h + 28), label[:105], fill=(0, 0, 0), font=font)
    sheet.save(out_path, quality=92)


def draw_pca(out_path: Path, train_vecs: np.ndarray, query_vecs: np.ndarray) -> None:
    all_vecs = np.concatenate([train_vecs, query_vecs], axis=0)
    centered = all_vecs - all_vecs.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    xy = centered @ vt[:2].T
    train_xy = xy[: len(train_vecs)]
    query_xy = xy[len(train_vecs) :]
    plt.figure(figsize=(8, 6), dpi=160)
    plt.scatter(train_xy[:, 0], train_xy[:, 1], s=14, alpha=0.55, label="train", c="#4C78A8")
    plt.scatter(query_xy[:, 0], query_xy[:, 1], s=20, alpha=0.8, label="realworld upload", c="#F58518")
    plt.legend()
    plt.title("Qwen3-VL visual embedding PCA")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def draw_distance_plots(
    *,
    out_dir: Path,
    train_nn: np.ndarray,
    train_cross_video_nn: np.ndarray,
    query_to_train: np.ndarray,
    query_nn: np.ndarray,
) -> None:
    train_p95 = float(np.quantile(train_nn, 0.95))
    max_x = float(np.quantile(np.concatenate([train_cross_video_nn, query_to_train, query_nn]), 0.995))
    max_x = max(max_x, float(np.max(query_to_train)))
    bins = np.linspace(0.0, max_x * 1.05, 45)

    plt.figure(figsize=(10, 5.8), dpi=160)
    plt.hist(train_nn, bins=bins, alpha=0.45, density=True, label="train -> nearest train", color="#4C78A8")
    plt.hist(
        train_cross_video_nn,
        bins=bins,
        alpha=0.35,
        density=True,
        label="train -> nearest train, different video",
        color="#72B7B2",
    )
    plt.hist(query_nn, bins=bins, alpha=0.35, density=True, label="realworld -> nearest realworld", color="#54A24B")
    plt.hist(query_to_train, bins=bins, alpha=0.55, density=True, label="realworld -> nearest train", color="#F58518")
    plt.axvline(train_p95, color="#D62728", linestyle="--", linewidth=2, label=f"train p95={train_p95:.3f}")
    plt.xlabel("Cosine distance in checkpoint Qwen3-VL visual embedding")
    plt.ylabel("Density")
    plt.title("Distance Distributions: realworld upload vs train visual neighborhood")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "distance_distribution_hist.png")
    plt.close()

    plt.figure(figsize=(10, 5.8), dpi=160)
    for values, label, color in [
        (train_nn, "train -> nearest train", "#4C78A8"),
        (train_cross_video_nn, "train -> nearest train, different video", "#72B7B2"),
        (query_nn, "realworld -> nearest realworld", "#54A24B"),
        (query_to_train, "realworld -> nearest train", "#F58518"),
    ]:
        values = np.sort(np.asarray(values))
        y = np.arange(1, len(values) + 1) / max(1, len(values))
        plt.plot(values, y, label=label, color=color, linewidth=2)
    plt.axvline(train_p95, color="#D62728", linestyle="--", linewidth=2, label=f"train p95={train_p95:.3f}")
    plt.xlabel("Cosine distance")
    plt.ylabel("Fraction <= distance")
    plt.title("ECDF: if curves do not overlap, the domains are separated")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "distance_distribution_ecdf.png")
    plt.close()


def _query_step(row: dict[str, Any]) -> int:
    for key in ("query_episode", "query_id"):
        m = re.search(r"(?:sample|episode)_(\d+)|__f(\d+)", str(row.get(key, "")))
        if m:
            return int(next(group for group in m.groups() if group is not None))
    return 0


def _episode_sort_key(name: str) -> tuple[int, str]:
    m = re.search(r"(?:live|episode|realworld)_(\d+)", name)
    return (int(m.group(1)) if m else 10**9, name)


def draw_episode_plots(*, out_dir: Path, query_top1_rows: list[dict[str, Any]], train_p95: float) -> None:
    by_episode: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in query_top1_rows:
        by_episode[str(row["query_dataset"])].append(row)

    summary = []
    for episode, rows in by_episode.items():
        values = np.asarray([float(r["distance"]) for r in rows], dtype=np.float64)
        summary.append((episode, float(np.median(values)), float(np.max(values)), len(rows)))
    summary.sort(key=lambda x: x[1], reverse=True)

    fig_h = max(5.0, 0.32 * len(summary) + 1.5)
    plt.figure(figsize=(10, fig_h), dpi=160)
    labels = [s[0][:45] for s in summary]
    medians = [s[1] for s in summary]
    colors = ["#D62728" if v > train_p95 else "#4C78A8" for v in medians]
    y = np.arange(len(summary))
    plt.barh(y, medians, color=colors, alpha=0.82)
    plt.axvline(train_p95, color="black", linestyle="--", linewidth=1.5, label=f"train p95={train_p95:.3f}")
    plt.yticks(y, labels, fontsize=8)
    plt.gca().invert_yaxis()
    plt.xlabel("Median realworld -> nearest train distance")
    plt.title("Per-dataset Domain Gap: red bars are outside the train visual neighborhood")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "realworld_dataset_domain_gap_bar.png")
    plt.close()

    episodes = sorted(by_episode.keys(), key=_episode_sort_key)
    max_step = max((_query_step(r) for rows in by_episode.values() for r in rows), default=0)
    mat = np.full((len(episodes), max_step + 1), np.nan, dtype=np.float64)
    for i, episode in enumerate(episodes):
        for row in by_episode[episode]:
            mat[i, _query_step(row)] = float(row["distance"])
    plt.figure(figsize=(12, max(4.5, 0.34 * len(episodes))), dpi=160)
    cmap = plt.cm.YlOrRd.copy()
    cmap.set_bad(color="#F2F2F2")
    im = plt.imshow(mat, aspect="auto", interpolation="nearest", cmap=cmap, vmin=train_p95, vmax=np.nanmax(mat))
    plt.colorbar(im, label="realworld -> nearest train distance")
    plt.xlabel("Frame/sample index")
    plt.ylabel("realworld dataset")
    plt.yticks(np.arange(len(episodes)), [e[:38] for e in episodes], fontsize=8)
    plt.title("Realworld Domain-Gap Heatmap: darker red means farther from the train set")
    plt.tight_layout()
    plt.savefig(out_dir / "realworld_dataset_domain_gap_heatmap.png")
    plt.close()


def compute_image_metrics(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    metrics: list[dict[str, Any]] = []
    for row in rows:
        path = Path(row["path"])
        try:
            rgb = np.asarray(Image.open(path).convert("RGB"))
        except Exception:
            continue
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        edges = cv2.Canny(gray, 80, 160)
        metrics.append(
            {
                "sample_id": row["sample_id"],
                "split": row["split"],
                "dataset": row["dataset"],
                "path": row["path"],
                "brightness_mean": float(gray.mean() / 255.0),
                "contrast_std": float(gray.std() / 255.0),
                "saturation_mean": float(hsv[..., 1].mean() / 255.0),
                "sharpness_log_laplacian": float(np.log1p(lap.var())),
                "edge_density": float((edges > 0).mean()),
            }
        )
    return metrics


def draw_appearance_plots(*, out_dir: Path, metrics: list[dict[str, Any]]) -> None:
    keys = [
        ("brightness_mean", "brightness"),
        ("contrast_std", "contrast"),
        ("saturation_mean", "saturation"),
        ("sharpness_log_laplacian", "log sharpness"),
        ("edge_density", "edge density"),
    ]
    train = [m for m in metrics if m["split"] == "train"]
    query = [m for m in metrics if m["split"] == "realworld"]
    plt.figure(figsize=(12, 7.5), dpi=160)
    for idx, (key, label) in enumerate(keys, start=1):
        ax = plt.subplot(2, 3, idx)
        train_values = np.asarray([float(m[key]) for m in train])
        query_values = np.asarray([float(m[key]) for m in query])
        lo = float(min(train_values.min(), query_values.min()))
        hi = float(max(train_values.max(), query_values.max()))
        bins = np.linspace(lo, hi, 32)
        ax.hist(train_values, bins=bins, alpha=0.55, density=True, label="train", color="#4C78A8")
        ax.hist(query_values, bins=bins, alpha=0.55, density=True, label="realworld", color="#F58518")
        ax.set_title(label)
        ax.set_ylabel("density")
    plt.subplot(2, 3, 6).axis("off")
    handles, labels = plt.gca().get_legend_handles_labels()
    if handles:
        plt.figlegend(handles, labels, loc="lower right")
    plt.suptitle("Simple Image Appearance Metrics")
    plt.tight_layout()
    plt.savefig(out_dir / "appearance_metric_distributions.png")
    plt.close()


def _select_even(rows: list[dict[str, Any]], max_items: int) -> list[dict[str, Any]]:
    if len(rows) <= max_items:
        return rows
    indices = np.linspace(0, len(rows) - 1, max_items, dtype=np.int64)
    return [rows[int(i)] for i in indices]


def draw_pair_comparison_sheet(
    *,
    out_path: Path,
    train_pairs: list[dict[str, Any]],
    query_pairs: list[dict[str, Any]],
    train_p95: float,
    max_pairs_per_section: int = 12,
    cols: int = 3,
) -> None:
    train_rows = _select_even(sorted(train_pairs, key=lambda r: float(r["distance"])), max_pairs_per_section)
    query_rows = _select_even(sorted(query_pairs, key=lambda r: float(r["distance"])), max_pairs_per_section)
    font = ImageFont.load_default()
    tile_w, tile_h = 210, 150
    pair_w, pair_h = tile_w * 2, tile_h + 72
    section_title_h = 42
    section_h = section_title_h + math.ceil(max(len(train_rows), len(query_rows)) / cols) * pair_h
    sheet_w = cols * pair_w
    sheet_h = section_h * 2 + 10
    sheet = Image.new("RGB", (sheet_w, sheet_h), "white")
    draw = ImageDraw.Draw(sheet)

    def draw_section(rows: list[dict[str, Any]], y0: int, title: str, mode: str) -> None:
        draw.rectangle([0, y0, sheet_w, y0 + section_title_h - 1], fill=(238, 238, 238))
        draw.text((8, y0 + 10), title, fill=(0, 0, 0), font=font)
        for idx, row in enumerate(rows):
            x = (idx % cols) * pair_w
            y = y0 + section_title_h + (idx // cols) * pair_h
            sheet.paste(image_tile(Path(row["query_path"]), (tile_w, tile_h)), (x, y + 28))
            sheet.paste(image_tile(Path(row["ref_path"]), (tile_w, tile_h)), (x + tile_w, y + 28))
            dist = float(row["distance"])
            color = (196, 38, 38) if mode == "query" and dist > train_p95 else (32, 110, 52)
            draw.text((x + 4, y + 4), f"d={dist:.3f}", fill=color, font=font)
            draw.text((x + 4, y + tile_h + 32), "left=query, right=nearest train" if mode == "query" else "left=train, right=nearest train", fill=(0, 0, 0), font=font)
            draw.text((x + 4, y + tile_h + 46), str(row.get("ref_dataset", ""))[:80], fill=(0, 0, 0), font=font)

    draw_section(train_rows, 0, "In-domain reference: train frame -> nearest train frame, distances are small", "train")
    draw_section(query_rows, section_h + 10, "Out-of-domain evidence: realworld frame -> nearest train frame", "query")
    sheet.save(out_path, quality=92)


def draw_realworld_distance_strip(
    *,
    out_path: Path,
    query_top1_rows: list[dict[str, Any]],
    train_p95: float,
    max_items: int = 42,
    cols: int = 7,
) -> None:
    rows = _select_even(sorted(query_top1_rows, key=lambda r: float(r["distance"])), max_items)
    font = ImageFont.load_default()
    tile_w, tile_h = 170, 96
    label_h = 42
    title_h = 38
    sheet_w = cols * tile_w
    sheet_h = title_h + math.ceil(len(rows) / cols) * (tile_h + label_h)
    sheet = Image.new("RGB", (sheet_w, sheet_h), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 10), "Realworld frames sorted by nearest-train distance; red label means outside train p95", fill=(0, 0, 0), font=font)
    for idx, row in enumerate(rows):
        x = (idx % cols) * tile_w
        y = title_h + (idx // cols) * (tile_h + label_h)
        sheet.paste(image_tile(Path(row["query_path"]), (tile_w, tile_h)), (x, y))
        dist = float(row["distance"])
        fill = (196, 38, 38) if dist > train_p95 else (32, 110, 52)
        draw.rectangle([x, y + tile_h, x + tile_w, y + tile_h + 17], fill=fill)
        draw.text((x + 4, y + tile_h + 2), f"d={dist:.3f}", fill=(255, 255, 255), font=font)
        draw.text((x + 4, y + tile_h + 20), str(row["query_dataset"])[:28], fill=(0, 0, 0), font=font)
    sheet.save(out_path, quality=92)


def write_readme(
    *,
    out_dir: Path,
    checkpoint: Path,
    train_rows: list[dict[str, Any]],
    query_rows: list[dict[str, Any]],
    stats: dict[str, dict[str, float]],
    query_nn_rows: list[dict[str, Any]],
    train_nn: np.ndarray,
    query_to_train: np.ndarray,
) -> None:
    train_p95 = float(np.quantile(train_nn, 0.95))
    frac_above_train_p95 = float(np.mean(query_to_train > train_p95))
    ratio = stats["realworld_to_train_nn"]["median"] / max(1e-8, stats["train_leave_one_out_nn"]["median"])
    nearest_counts = Counter(row["ref_dataset"] for row in query_nn_rows if int(row["rank"]) == 1)
    train_grid_counts = Counter(f"{r['grid_t']}x{r['grid_h']}x{r['grid_w']}" for r in train_rows)
    query_grid_counts = Counter(f"{r['grid_t']}x{r['grid_h']}x{r['grid_w']}" for r in query_rows)

    def table_row(name: str, row: dict[str, float]) -> str:
        return (
            f"| {name} | {int(row['n'])} | {row['mean']:.4f} | {row['median']:.4f} | "
            f"{row['p90']:.4f} | {row['p95']:.4f} | {row['max']:.4f} |"
        )

    lines = [
        "# Train vs Realworld Upload Visual Domain Gap",
        "",
        f"- checkpoint: `{checkpoint}`",
        "- encoder: checkpoint Qwen3-VL visual tower, merged visual tokens mean-pooled per image, L2-normalized",
        "- distance: cosine distance, smaller means visually closer in encoder space",
        f"- train frames: {len(train_rows)}",
        f"- realworld upload frames: {len(query_rows)}",
        "",
        "## Distance Summary",
        "",
        "| comparison | n | mean | median | p90 | p95 | max |",
        "|---|---:|---:|---:|---:|---:|---:|",
        table_row("train leave-one-out nearest train", stats["train_leave_one_out_nn"]),
        table_row("realworld nearest train", stats["realworld_to_train_nn"]),
        table_row("realworld leave-one-out nearest realworld", stats["realworld_leave_one_out_nn"]),
        "",
        f"- median realworld->train NN / median train->train NN: **{ratio:.2f}x**",
        f"- fraction of realworld frames farther than train p95 nearest-neighbor distance ({train_p95:.4f}): **{frac_above_train_p95:.1%}**",
        "",
        "## Image/Grid Distribution",
        "",
        f"- train raw size examples: {Counter((r['width'], r['height']) for r in train_rows).most_common(5)}",
        f"- realworld raw size examples: {Counter((r['width'], r['height']) for r in query_rows).most_common(5)}",
        f"- train Qwen grids: {dict(train_grid_counts.most_common(10))}",
        f"- realworld Qwen grids: {dict(query_grid_counts.most_common(10))}",
        "",
        "## Nearest Train Dataset For Realworld Upload",
        "",
    ]
    for dataset, count in nearest_counts.most_common():
        lines.append(f"- `{dataset}`: {count}")
    lines.extend(
        [
            "",
            "## Artifacts",
            "",
            "- `nearest_neighbors_realworld_to_train.csv`: top-k train neighbors per realworld frame",
            "- `sample_metadata.csv`: image sizes, Qwen grids, and source paths",
        "- `train_sample_contact.jpg`, `realworld_sample_contact.jpg`: sampled images",
        "- `realworld_nearest_train_pairs.jpg`: closest train neighbor for representative realworld frames",
        "- `realworld_farthest_train_pairs.jpg`: realworld frames farthest from train set",
        "- `distance_distribution_hist.png`, `distance_distribution_ecdf.png`: distribution separation plots",
        "- `realworld_dataset_domain_gap_bar.png`, `realworld_dataset_domain_gap_heatmap.png`: which realworld datasets are visually far from train",
        "- `domain_gap_pair_comparison.jpg`: train-neighbor pairs versus realworld-nearest-train pairs",
        "- `realworld_distance_strip.jpg`: realworld frames sorted by visual domain distance",
        "- `appearance_metric_distributions.png`: simple brightness/saturation/contrast/sharpness/edge metric distributions",
        "- `embedding_pca.png`: 2D PCA view of train vs realworld embeddings",
        "",
    ]
    )
    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("output/enactive_ovon_h16_mix_b10_discrete_task_adaptive_sys2_from69000_20260617/checkpoint-210000"))
    parser.add_argument("--train-video-root", type=Path, required=True)
    parser.add_argument("--realworld-root", type=Path, default=Path("datasets/realworld_upload_datasets"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/realworld/analysis/train_realworld_upload_visual_domain_20260702"))
    parser.add_argument("--frames-per-train-video", type=int, default=4)
    parser.add_argument("--frames-per-realworld-video", type=int, default=4)
    parser.add_argument("--max-train-videos", type=int, default=0)
    parser.add_argument("--max-realworld-frames", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--force-extract", action="store_true")
    parser.add_argument("--resize-width", type=int, default=0)
    parser.add_argument("--resize-height", type=int, default=0)
    args = parser.parse_args()

    out_dir = _ensure_dir(args.out_dir)
    cache_dir = _ensure_dir(out_dir / "image_cache")
    resize_wh = None
    if args.resize_width > 0 and args.resize_height > 0:
        resize_wh = (int(args.resize_width), int(args.resize_height))
    train_samples = extract_train_frames(
        video_root=args.train_video_root,
        out_dir=cache_dir / "train_frames",
        frames_per_video=args.frames_per_train_video,
        max_videos=args.max_train_videos,
        force=args.force_extract,
        resize_wh=resize_wh,
    )
    query_samples = collect_realworld_upload_frames(
        root=args.realworld_root,
        out_dir=cache_dir / "realworld_frames",
        frames_per_video=args.frames_per_realworld_video,
        max_frames=args.max_realworld_frames,
        force=args.force_extract,
        resize_wh=resize_wh,
    )
    if not train_samples:
        raise RuntimeError("No train frames collected.")
    if not query_samples:
        raise RuntimeError(f"No realworld upload frames collected from {args.realworld_root}.")
    print(f"[data] train_frames={len(train_samples)} realworld_frames={len(query_samples)}")

    dtype = torch.bfloat16 if "cuda" in str(args.device) else torch.float32
    all_samples = train_samples + query_samples
    all_vecs, all_rows = encode_samples(
        samples=all_samples,
        checkpoint=args.checkpoint.resolve(),
        device=args.device,
        batch_size=max(1, int(args.batch_size)),
        dtype=dtype,
    )
    train_rows = all_rows[: len(train_samples)]
    query_rows = all_rows[len(train_samples) :]
    train_vecs = all_vecs[: len(train_samples)]
    query_vecs = all_vecs[len(train_samples) :]

    train_nn = leave_one_out_nn(train_vecs)
    train_cross_video_nn, train_cross_video_rows = self_nearest_rows(
        vecs=train_vecs,
        rows_in=train_rows,
        exclude_same_source=True,
    )
    query_nn = leave_one_out_nn(query_vecs)
    query_to_train_dist = np.min(cosine_distance(query_vecs, train_vecs), axis=1)
    stats = {
        "train_leave_one_out_nn": summarize(train_nn),
        "train_cross_video_nearest_train": summarize(train_cross_video_nn),
        "realworld_to_train_nn": summarize(query_to_train_dist),
        "realworld_leave_one_out_nn": summarize(query_nn),
    }
    (out_dir / "distance_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    sample_rows = train_rows + query_rows
    write_csv(out_dir / "sample_metadata.csv", sample_rows)
    metrics = compute_image_metrics(sample_rows)
    write_csv(out_dir / "appearance_metrics.csv", metrics)
    nn_rows = nearest_rows(
        query_vecs=query_vecs,
        ref_vecs=train_vecs,
        query_rows=query_rows,
        ref_rows=train_rows,
        k=max(1, int(args.top_k)),
    )
    write_csv(out_dir / "nearest_neighbors_realworld_to_train.csv", nn_rows)
    write_csv(out_dir / "nearest_neighbors_train_cross_video.csv", train_cross_video_rows)

    nearest_top1 = [row for row in nn_rows if int(row["rank"]) == 1]
    nearest_sorted = sorted(nearest_top1, key=lambda r: float(r["distance"]))
    farthest_sorted = sorted(nearest_top1, key=lambda r: float(r["distance"]), reverse=True)
    draw_contact_sheet(out_path=out_dir / "train_sample_contact.jpg", samples=train_rows, title="Train samples")
    draw_contact_sheet(out_path=out_dir / "realworld_sample_contact.jpg", samples=query_rows, title="Realworld upload samples")
    draw_pair_sheet(out_path=out_dir / "realworld_nearest_train_pairs.jpg", nn_rows=nearest_sorted, title="Closest realworld -> train nearest neighbors")
    draw_pair_sheet(out_path=out_dir / "realworld_farthest_train_pairs.jpg", nn_rows=farthest_sorted, title="Farthest realworld -> nearest train neighbors")
    draw_pca(out_dir / "embedding_pca.png", train_vecs, query_vecs)
    draw_distance_plots(
        out_dir=out_dir,
        train_nn=train_nn,
        train_cross_video_nn=train_cross_video_nn,
        query_to_train=query_to_train_dist,
        query_nn=query_nn,
    )
    draw_episode_plots(
        out_dir=out_dir,
        query_top1_rows=nearest_top1,
        train_p95=float(np.quantile(train_nn, 0.95)),
    )
    draw_appearance_plots(out_dir=out_dir, metrics=metrics)
    draw_pair_comparison_sheet(
        out_path=out_dir / "domain_gap_pair_comparison.jpg",
        train_pairs=train_cross_video_rows,
        query_pairs=nearest_top1,
        train_p95=float(np.quantile(train_nn, 0.95)),
    )
    draw_realworld_distance_strip(
        out_path=out_dir / "realworld_distance_strip.jpg",
        query_top1_rows=nearest_top1,
        train_p95=float(np.quantile(train_nn, 0.95)),
    )
    write_readme(
        out_dir=out_dir,
        checkpoint=args.checkpoint.resolve(),
        train_rows=train_rows,
        query_rows=query_rows,
        stats=stats,
        query_nn_rows=nn_rows,
        train_nn=train_nn,
        query_to_train=query_to_train_dist,
    )
    print(f"[done] wrote {out_dir}")


if __name__ == "__main__":
    main()
