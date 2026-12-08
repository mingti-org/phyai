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
from matplotlib import font_manager
import numpy as np
import torch
from PIL import Image, ImageFont
from safetensors import safe_open
from transformers import AutoProcessor
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionConfig, Qwen3VLVisionModel


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from enactive.core.checkpoint.policy_loader import validate_loadable_policy_checkpoint

INTERNAL_DIR_NAMES = {"data", "meta", "videos", "images"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}
CJK_FONT_PATH: Path | None = None
CJK_FONT_NAME: str | None = None


def setup_chinese_font() -> str | None:
    global CJK_FONT_NAME, CJK_FONT_PATH
    if CJK_FONT_NAME is not None:
        return CJK_FONT_NAME

    candidate_paths = [
        PROJECT_ROOT / "benchmarks/UE-Navigation-Benchmark/Content/Fonts/NotoSansCJKsc-Regular.otf",
        PROJECT_ROOT / "outputs/model_analysis/fonts/NotoSansCJKsc-Regular.otf",
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf"),
        Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
        Path("/usr/share/fonts/truetype/arphic/uming.ttc"),
    ]
    for path in candidate_paths:
        if path.exists():
            font_manager.fontManager.addfont(str(path))
            CJK_FONT_PATH = path
            CJK_FONT_NAME = font_manager.FontProperties(fname=str(path)).get_name()
            break

    if CJK_FONT_NAME is None:
        name_tokens = (
            "noto sans cjk",
            "source han sans",
            "wenquanyi",
            "simhei",
            "microsoft yahei",
            "pingfang",
            "heiti",
            "songti",
        )
        for font in font_manager.fontManager.ttflist:
            searchable = f"{font.name} {font.fname}".lower()
            if any(token in searchable for token in name_tokens):
                CJK_FONT_PATH = Path(font.fname)
                CJK_FONT_NAME = font.name
                break

    plt.rcParams["axes.unicode_minus"] = False
    fallback_fonts = [
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "WenQuanYi Zen Hei",
        "SimHei",
        "Microsoft YaHei",
        "DejaVu Sans",
    ]
    if CJK_FONT_NAME:
        plt.rcParams["font.sans-serif"] = [CJK_FONT_NAME, *fallback_fonts]
    else:
        plt.rcParams["font.sans-serif"] = fallback_fonts
    return CJK_FONT_NAME


def get_pil_font(size: int = 12) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    setup_chinese_font()
    if CJK_FONT_PATH and CJK_FONT_PATH.exists():
        return ImageFont.truetype(str(CJK_FONT_PATH), size=size)
    return ImageFont.load_default()


@dataclass(frozen=True)
class DatasetItem:
    dataset_dir: Path
    rel_path: str
    root_name: str
    dataset_type: str
    label: str


@dataclass(frozen=True)
class ImageSample:
    sample_id: str
    dataset_rel: str
    dataset_type: str
    label: str
    path: Path
    source_path: str
    source_kind: str
    frame_index: int
    width: int
    height: int


def safe_name(text: str, *, max_len: int = 180) -> str:
    text = str(text).strip()
    text = re.sub(r"[^\w.-]+", "_", text, flags=re.UNICODE)
    return text[:max_len] or "item"


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def parse_resize(text: str | None) -> tuple[int, int] | None:
    if not text:
        return None
    m = re.fullmatch(r"(\d+)x(\d+)", text.strip().lower())
    if not m:
        raise ValueError(f"resize must look like 480x270, got {text!r}")
    return int(m.group(1)), int(m.group(2))


def resize_if_requested(image: Image.Image, resize_wh: tuple[int, int] | None) -> Image.Image:
    if resize_wh is None or image.size == resize_wh:
        return image
    return image.resize(resize_wh, Image.Resampling.BICUBIC)


def even_indices(n: int, k: int) -> list[int]:
    if n <= 0 or k <= 0:
        return []
    k = min(n, k)
    return sorted({int(i) for i in np.linspace(0, n - 1, k, dtype=np.int64)})


def has_dataset_markers(path: Path) -> bool:
    if not path.is_dir():
        return False
    names = {child.name for child in path.iterdir() if child.is_dir()}
    return bool(names & INTERNAL_DIR_NAMES)


def has_media(path: Path) -> bool:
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


def is_internal_dataset_path(path: Path, root: Path) -> bool:
    rel = path.relative_to(root)
    return any(part in INTERNAL_DIR_NAMES or part.startswith("chunk-") for part in rel.parts)


def infer_dataset_type(root: Path, dataset_dir: Path) -> str:
    rel_parts = dataset_dir.relative_to(root).parts
    if root.name == "upload":
        if len(rel_parts) >= 2 and rel_parts[-1].startswith("VLN-CE-"):
            return rel_parts[-1].replace("VLN-CE-", "VLN-CE/")
        first = rel_parts[0] if rel_parts else dataset_dir.name
        lower = "/".join(rel_parts).lower()
        if "ovon" in lower:
            return "OVON"
        if first == "goat-bench":
            return "GOAT-Bench"
        if first == "habitat-web":
            return "Habitat-Web"
        if first in {"aria-navigation-rot90-session", "recon", "sacson", "sekai-walking-hq", "tartan_drive"}:
            return f"upload/{first}"
        return f"upload/{first}"
    if root.name == "DataEngine":
        first = rel_parts[0] if rel_parts else dataset_dir.name
        return f"DataEngine/{first}"
    return root.name


def make_plot_label(root: Path, dataset_dir: Path) -> str:
    return dataset_dir.name


def discover_dataset_items(roots: list[Path]) -> list[DatasetItem]:
    candidates: list[tuple[Path, Path]] = []
    for root in roots:
        root = root.resolve()
        if not root.exists():
            raise FileNotFoundError(root)
        for path in [root, *sorted(root.rglob("*"))]:
            if not path.is_dir() or is_internal_dataset_path(path, root):
                continue
            if has_dataset_markers(path) and has_media(path):
                candidates.append((root, path))

    leaves: list[tuple[Path, Path]] = []
    for root, path in candidates:
        if any(other != path and other.is_relative_to(path) for _, other in candidates):
            continue
        leaves.append((root, path))

    items: list[DatasetItem] = []
    for root, path in sorted(leaves, key=lambda x: str(x[1])):
        rel_path = str(path.relative_to(PROJECT_ROOT)) if path.is_relative_to(PROJECT_ROOT) else str(path)
        items.append(
            DatasetItem(
                dataset_dir=path,
                rel_path=rel_path,
                root_name=root.name,
                dataset_type=infer_dataset_type(root, path),
                label=make_plot_label(root, path),
            )
        )
    return items


def list_media(dataset_dir: Path) -> tuple[list[Path], list[Path]]:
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


def save_frame_from_video(video_path: Path, out_path: Path, frame_index: int, resize_wh: tuple[int, int] | None) -> bool:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return False
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            return False
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = resize_if_requested(Image.fromarray(frame_rgb), resize_wh)
        ensure_dir(out_path.parent)
        image.save(out_path, quality=92)
        return True
    finally:
        cap.release()


def copy_image_sample(src: Path, out_path: Path, resize_wh: tuple[int, int] | None) -> bool:
    try:
        with Image.open(src).convert("RGB") as image:
            image = resize_if_requested(image, resize_wh)
            ensure_dir(out_path.parent)
            image.save(out_path, quality=92)
        return True
    except Exception:
        return False


def extract_dataset_samples(
    *,
    items: list[DatasetItem],
    out_dir: Path,
    samples_per_dataset: int,
    videos_per_dataset: int,
    resize_wh: tuple[int, int] | None,
    force: bool,
) -> tuple[list[ImageSample], list[dict[str, Any]]]:
    samples: list[ImageSample] = []
    manifest: list[dict[str, Any]] = []
    for idx, item in enumerate(items, start=1):
        videos, images = list_media(item.dataset_dir)
        selected: list[tuple[Path, str, int]] = []

        selected_videos = [videos[i] for i in even_indices(len(videos), videos_per_dataset)]
        per_video = max(1, math.ceil(samples_per_dataset / max(1, len(selected_videos))))
        for video_path in selected_videos:
            cap = cv2.VideoCapture(str(video_path))
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if cap.isOpened() else 0
            cap.release()
            frame_indices = even_indices(max(1, frame_count), per_video)
            for frame_index in frame_indices:
                selected.append((video_path, "video", frame_index))
                if len(selected) >= samples_per_dataset:
                    break
            if len(selected) >= samples_per_dataset:
                break

        if len(selected) < samples_per_dataset:
            remaining = samples_per_dataset - len(selected)
            for image_path in [images[i] for i in even_indices(len(images), remaining)]:
                selected.append((image_path, "image", -1))

        kept = 0
        for sample_idx, (source_path, source_kind, frame_index) in enumerate(selected):
            sample_id = f"{safe_name(item.rel_path)}__{sample_idx:03d}"
            sample_path = out_dir / safe_name(item.rel_path) / f"{sample_id}.jpg"
            if force or not sample_path.exists():
                ok = (
                    save_frame_from_video(source_path, sample_path, frame_index, resize_wh)
                    if source_kind == "video"
                    else copy_image_sample(source_path, sample_path, resize_wh)
                )
                if not ok:
                    continue
            try:
                with Image.open(sample_path) as image:
                    width, height = image.size
            except Exception:
                continue
            kept += 1
            samples.append(
                ImageSample(
                    sample_id=sample_id,
                    dataset_rel=item.rel_path,
                    dataset_type=item.dataset_type,
                    label=item.label,
                    path=sample_path,
                    source_path=str(source_path),
                    source_kind=source_kind,
                    frame_index=int(frame_index),
                    width=int(width),
                    height=int(height),
                )
            )

        manifest.append(
            {
                "dataset_rel": item.rel_path,
                "root": item.root_name,
                "type": item.dataset_type,
                "label": item.label,
                "videos": len(videos),
                "images": len(images),
                "sampled_frames": kept,
            }
        )
        print(f"[sample] {idx}/{len(items)} {item.rel_path} -> {kept} frames")
    return samples, manifest


def collect_extra_image_dataset_samples(
    *,
    image_dir: Path,
    dataset_rel: str,
    dataset_type: str,
    out_dir: Path,
    resize_wh: tuple[int, int] | None,
    force: bool,
) -> tuple[list[ImageSample], dict[str, Any]]:
    image_paths = [p for p in sorted(image_dir.rglob("*")) if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    samples: list[ImageSample] = []
    for sample_idx, src in enumerate(image_paths):
        sample_id = f"{safe_name(dataset_rel)}__{sample_idx:03d}"
        sample_path = out_dir / safe_name(dataset_rel) / f"{sample_id}.jpg"
        if force or not sample_path.exists():
            if not copy_image_sample(src, sample_path, resize_wh):
                continue
        try:
            with Image.open(sample_path) as image:
                width, height = image.size
        except Exception:
            continue
        samples.append(
            ImageSample(
                sample_id=sample_id,
                dataset_rel=dataset_rel,
                dataset_type=dataset_type,
                label=Path(dataset_rel).name,
                path=sample_path,
                source_path=str(src),
                source_kind="image",
                frame_index=-1,
                width=int(width),
                height=int(height),
            )
        )
    manifest = {
        "dataset_rel": dataset_rel,
        "root": Path(dataset_rel).parts[0] if Path(dataset_rel).parts else "extra",
        "type": dataset_type,
        "label": Path(dataset_rel).name,
        "videos": 0,
        "images": len(image_paths),
        "sampled_frames": len(samples),
    }
    return samples, manifest


def vision_config_from_model_dir(model_dir: Path) -> dict[str, Any]:
    with (model_dir / "config.json").open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    if "vlm_config" in cfg:
        return cfg["vlm_config"]["vl_config"]["vision_config"]
    if "vision_config" in cfg:
        return cfg["vision_config"]
    raise KeyError(f"cannot find Qwen3-VL vision_config in {model_dir / 'config.json'}")


def iter_safetensor_files(model_dir: Path) -> list[Path]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        with index_path.open("r", encoding="utf-8") as f:
            weight_map = json.load(f)["weight_map"]
        return [model_dir / name for name in sorted(set(weight_map.values()))]
    files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no safetensors found in {model_dir}")
    return files


def load_visual_state(model_dir: Path, prefix: str) -> dict[str, torch.Tensor]:
    state: dict[str, torch.Tensor] = {}
    for shard_path in iter_safetensor_files(model_dir):
        with safe_open(str(shard_path), framework="pt", device="cpu") as shard:
            for key in shard.keys():
                if not key.startswith(prefix) or ".temporal_" in key:
                    continue
                state[key[len(prefix) :]] = shard.get_tensor(key)
    return state


def load_qwen3_vl_vision(model_dir: Path, *, device: str, dtype: torch.dtype) -> Qwen3VLVisionModel:
    validate_loadable_policy_checkpoint(model_dir)
    vision_cfg = vision_config_from_model_dir(model_dir)
    model = Qwen3VLVisionModel(Qwen3VLVisionConfig(**vision_cfg))

    prefixes = ("understander.model.visual.", "model.visual.", "visual.")
    state_by_prefix = [(prefix, load_visual_state(model_dir, prefix)) for prefix in prefixes]
    prefix, state = max(state_by_prefix, key=lambda item: len(item[1]))
    if not state:
        raise RuntimeError(f"no Qwen3-VL visual weights found in {model_dir}")
    missing, unexpected = model.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise RuntimeError(
            f"Qwen3-VL vision load mismatch for {model_dir} using {prefix}: "
            f"missing={missing[:8]}, unexpected={unexpected[:8]}"
        )
    print(f"[load] {model_dir} visual prefix={prefix} tensors={len(state)}")
    model.eval().to(device=device, dtype=dtype)
    return model


def encode_samples(
    *,
    samples: list[ImageSample],
    model_dir: Path,
    device: str,
    batch_size: int,
    dtype: torch.dtype,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    processor = AutoProcessor.from_pretrained(str(model_dir), fix_mistral_regex=True)
    model = load_qwen3_vl_vision(model_dir, device=device, dtype=dtype)
    merge = int(getattr(model, "spatial_merge_size", 2))

    vectors: list[np.ndarray] = []
    rows: list[dict[str, Any]] = []
    for start in range(0, len(samples), batch_size):
        batch = samples[start : start + batch_size]
        images = [Image.open(sample.path).convert("RGB") for sample in batch]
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
                    "dataset_rel": sample.dataset_rel,
                    "type": sample.dataset_type,
                    "label": sample.label,
                    "sample_path": str(sample.path),
                    "source_path": sample.source_path,
                    "source_kind": sample.source_kind,
                    "frame_index": sample.frame_index,
                    "width": sample.width,
                    "height": sample.height,
                    "grid_t": int(thw[0]),
                    "grid_h": int(thw[1]),
                    "grid_w": int(thw[2]),
                    "token_count": int(size),
                }
            )
        for image in images:
            image.close()
        print(f"[encode] {model_dir.name} {min(start + batch_size, len(samples))}/{len(samples)}")

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.stack(vectors, axis=0), rows


def aggregate_by_dataset(vecs: np.ndarray, rows: list[dict[str, Any]]) -> tuple[np.ndarray, list[dict[str, Any]]]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for idx, row in enumerate(rows):
        grouped[str(row["dataset_rel"])].append(idx)

    out_vecs: list[np.ndarray] = []
    out_rows: list[dict[str, Any]] = []
    for dataset_rel in sorted(grouped):
        indices = grouped[dataset_rel]
        mat = vecs[indices]
        vec = mat.mean(axis=0)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        first = rows[indices[0]]
        grids = Counter(f"{rows[i]['grid_t']}x{rows[i]['grid_h']}x{rows[i]['grid_w']}" for i in indices)
        out_vecs.append(vec.astype(np.float32))
        out_rows.append(
            {
                "dataset_rel": dataset_rel,
                "type": first["type"],
                "label": first["label"],
                "n_samples": len(indices),
                "dominant_grid": grids.most_common(1)[0][0],
            }
        )
    return np.stack(out_vecs, axis=0), out_rows


def pca_2d(vecs: np.ndarray) -> tuple[np.ndarray, tuple[float, float]]:
    centered = vecs - vecs.mean(axis=0, keepdims=True)
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    xy = centered @ vt[:2].T
    var = s**2
    denom = float(var.sum()) if var.size else 1.0
    explained = (float(var[0] / denom), float(var[1] / denom)) if var.size >= 2 else (1.0, 0.0)
    return xy.astype(np.float32), explained


def type_colors(types: list[str]) -> dict[str, str]:
    palette = list(plt.get_cmap("tab20").colors) + list(plt.get_cmap("tab20b").colors) + list(plt.get_cmap("tab20c").colors)
    unique = sorted(set(types))
    return {typ: matplotlib.colors.to_hex(palette[i % len(palette)]) for i, typ in enumerate(unique)}


def draw_pca_plot(
    *,
    out_path: Path,
    rows: list[dict[str, Any]],
    xy: np.ndarray,
    title: str,
    explained: tuple[float, float],
    label_points: bool,
) -> None:
    setup_chinese_font()
    types = [str(row["type"]) for row in rows]
    colors = type_colors(types)
    fig_w = 13 if label_points else 10
    fig_h = 9 if label_points else 7.2
    plt.figure(figsize=(fig_w, fig_h), dpi=180)
    ax = plt.gca()
    for typ in sorted(set(types)):
        idx = [i for i, row_type in enumerate(types) if row_type == typ]
        ax.scatter(
            xy[idx, 0],
            xy[idx, 1],
            s=28 if label_points else 24,
            alpha=0.82,
            label=f"{typ}（{len(idx)}）",
            color=colors[typ],
            edgecolors="white",
            linewidths=0.35,
        )
    if label_points:
        for (x, y), row in zip(xy, rows, strict=True):
            ax.text(float(x), float(y), str(row["label"]), fontsize=4.2, alpha=0.74)
    ax.set_title(title)
    ax.set_xlabel(f"PC1（解释方差 {explained[0] * 100:.1f}%）")
    ax.set_ylabel(f"PC2（解释方差 {explained[1] * 100:.1f}%）")
    ax.grid(True, linewidth=0.35, alpha=0.25)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=7, frameon=False)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_coords(path: Path, rows: list[dict[str, Any]], xy: np.ndarray) -> None:
    out_rows = []
    for idx, row in enumerate(rows):
        out = dict(row)
        out["pc1"] = float(xy[idx, 0])
        out["pc2"] = float(xy[idx, 1])
        out_rows.append(out)
    write_csv(path, out_rows)


def model_tag(model_dir: Path) -> str:
    m = re.search(r"checkpoint-(\d+)", model_dir.name)
    if m:
        return f"ckpt{m.group(1)}"
    if model_dir.name == "Qwen3-VL-2B-Instruct":
        return "qwen3_2b_vl"
    return safe_name(model_dir.name)


def dtype_from_name(name: str) -> torch.dtype:
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    if name == "fp32":
        return torch.float32
    raise ValueError(name)


def write_readme(
    *,
    out_dir: Path,
    roots: list[Path],
    base_model: Path,
    checkpoint: Path,
    manifest: list[dict[str, Any]],
    samples: list[ImageSample],
    resize: tuple[int, int] | None,
    frames_per_dataset: int,
    coords_files: list[str],
) -> None:
    type_counts = Counter(row["type"] for row in manifest)
    skipped = [row for row in manifest if int(row["sampled_frames"]) <= 0]
    root_names = {Path(root).name for root in roots}
    extra_rows = [row for row in manifest if str(row["root"]) not in root_names]
    lines = [
        "# Upload/DataEngine Dataset Visual PCA",
        "",
        f"- roots: {', '.join(f'`{root}`' for root in roots)}",
        f"- datasets discovered: {len(manifest)}",
        f"- datasets with samples: {len(manifest) - len(skipped)}",
        f"- sampled frames/images: {len(samples)}",
        f"- samples per dataset target: {frames_per_dataset}",
        f"- resize: `{resize[0]}x{resize[1]}`" if resize else "- resize: original",
        f"- base model: `{base_model}`",
        f"- trained checkpoint: `{checkpoint}`",
        "- encoder: Qwen3-VL visual tower only; merged visual tokens mean-pooled per sampled image; dataset point is the normalized mean of sampled image embeddings",
    ]
    if extra_rows:
        extra_text = ", ".join(f"`{row['dataset_rel']}` ({row['sampled_frames']} frames)" for row in extra_rows)
        lines.append(f"- extra image datasets: {extra_text}")
    lines.extend(
        [
            "",
            "## Artifacts",
            "",
            "- `pca_qwen3_2b_vl.png` / `pca_qwen3_2b_vl_labeled.png`",
            f"- `pca_{model_tag(checkpoint)}.png` / `pca_{model_tag(checkpoint)}_labeled.png`",
            "- `dataset_manifest.csv`: final dataset directories and sampled frame counts",
            "- `sample_manifest.csv`: sampled frame/image paths",
        ]
    )
    for coords in coords_files:
        lines.append(f"- `{coords}`")
    lines.extend(["", "## Type Counts", ""])
    for typ, count in type_counts.most_common():
        lines.append(f"- `{typ}`: {count}")
    if skipped:
        lines.extend(["", "## Skipped", ""])
        for row in skipped[:50]:
            lines.append(f"- `{row['dataset_rel']}`")
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Dataset-level PCA over Qwen3-VL visual embeddings.")
    parser.add_argument(
        "--roots",
        nargs="+",
        default=["datasets/upload", "datasets/DataEngine", "datasets/realworld_upload_datasets"],
    )
    parser.add_argument("--base-model", default="output/Qwen3-VL-2B-Instruct")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--samples-per-dataset", type=int, default=6)
    parser.add_argument("--videos-per-dataset", type=int, default=3)
    parser.add_argument("--resize", default="480x270")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--force-sample", action="store_true")
    parser.add_argument(
        "--extra-image-dataset",
        action="append",
        default=[],
        metavar="DIR:REL_PATH:TYPE",
        help="Add an image directory as one extra final dataset; all images are sampled. Example: datasets/realworld_upload_datasets/custom:custom:RealWorld",
    )
    args = parser.parse_args()

    roots = [Path(root) for root in args.roots]
    base_model = Path(args.base_model)
    checkpoint = Path(args.checkpoint)
    out_dir = ensure_dir(Path(args.output_dir))
    resize_wh = parse_resize(args.resize)
    dtype = dtype_from_name(args.dtype)
    setup_chinese_font()

    items = discover_dataset_items(roots)
    if not items:
        raise RuntimeError("no final dataset directories discovered")
    print(f"[discover] datasets={len(items)} type_counts={dict(Counter(item.dataset_type for item in items).most_common())}")

    sample_dir = ensure_dir(out_dir / "sampled_frames")
    samples, manifest = extract_dataset_samples(
        items=items,
        out_dir=sample_dir,
        samples_per_dataset=args.samples_per_dataset,
        videos_per_dataset=args.videos_per_dataset,
        resize_wh=resize_wh,
        force=args.force_sample,
    )
    for spec in args.extra_image_dataset:
        parts = spec.split(":", 2)
        if len(parts) != 3:
            raise ValueError(f"--extra-image-dataset must be DIR:REL_PATH:TYPE, got {spec!r}")
        image_dir, dataset_rel, dataset_type = parts
        extra_samples, extra_manifest = collect_extra_image_dataset_samples(
            image_dir=Path(image_dir),
            dataset_rel=dataset_rel,
            dataset_type=dataset_type,
            out_dir=sample_dir,
            resize_wh=resize_wh,
            force=args.force_sample,
        )
        samples.extend(extra_samples)
        manifest.append(extra_manifest)
        print(f"[sample] extra {dataset_rel} -> {len(extra_samples)} frames")
    if not samples:
        raise RuntimeError("no samples extracted")

    write_csv(out_dir / "dataset_manifest.csv", manifest)
    write_csv(
        out_dir / "sample_manifest.csv",
        [
            {
                "sample_id": sample.sample_id,
                "dataset_rel": sample.dataset_rel,
                "type": sample.dataset_type,
                "label": sample.label,
                "sample_path": str(sample.path),
                "source_path": sample.source_path,
                "source_kind": sample.source_kind,
                "frame_index": sample.frame_index,
                "width": sample.width,
                "height": sample.height,
            }
            for sample in samples
        ],
    )

    coords_files: list[str] = []
    for model_dir, title_prefix in [
        (base_model, "原始 Qwen3-VL-2B"),
        (checkpoint, f"训练后 {model_tag(checkpoint)}"),
    ]:
        tag = model_tag(model_dir)
        sample_vecs, sample_rows = encode_samples(
            samples=samples,
            model_dir=model_dir,
            device=args.device,
            batch_size=args.batch_size,
            dtype=dtype,
        )
        dataset_vecs, dataset_rows = aggregate_by_dataset(sample_vecs, sample_rows)
        xy, explained = pca_2d(dataset_vecs)
        np.save(out_dir / f"dataset_embeddings_{tag}.npy", dataset_vecs)
        coords_name = f"pca_coords_{tag}.csv"
        write_coords(out_dir / coords_name, dataset_rows, xy)
        coords_files.append(coords_name)
        draw_pca_plot(
            out_path=out_dir / f"pca_{tag}.png",
            rows=dataset_rows,
            xy=xy,
            title=f"{title_prefix}：最终数据集目录视觉特征 PCA",
            explained=explained,
            label_points=False,
        )
        draw_pca_plot(
            out_path=out_dir / f"pca_{tag}_labeled.png",
            rows=dataset_rows,
            xy=xy,
            title=f"{title_prefix}：最终数据集目录视觉特征 PCA",
            explained=explained,
            label_points=True,
        )

    write_readme(
        out_dir=out_dir,
        roots=roots,
        base_model=base_model,
        checkpoint=checkpoint,
        manifest=manifest,
        samples=samples,
        resize=resize_wh,
        frames_per_dataset=args.samples_per_dataset,
        coords_files=coords_files,
    )
    print(f"[done] {out_dir}")


if __name__ == "__main__":
    main()
