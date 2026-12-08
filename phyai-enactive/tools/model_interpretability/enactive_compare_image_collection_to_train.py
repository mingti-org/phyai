#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from enactive_visual_domain_gap import (  # noqa: E402
    ImageSample,
    cosine_distance,
    encode_samples,
    summarize,
    write_csv,
)


def _safe_name(text: str, fallback: str = "sample") -> str:
    text = str(text or "").strip()
    if not text:
        text = fallback
    text = re.sub(r"[^\w\u4e00-\u9fff.-]+", "_", text, flags=re.UNICODE)
    return text[:160] or fallback


def _image_paths(root: Path, pattern: str, max_images: int) -> list[Path]:
    paths = sorted(p for p in root.glob(pattern) if p.is_file())
    paths = [p for p in paths if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}]
    if max_images > 0:
        paths = paths[:max_images]
    return paths


def _resize_copy(src: Path, dst: Path, resize_wh: tuple[int, int] | None) -> tuple[int, int]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src).convert("RGB") as im:
        if resize_wh is not None and im.size != resize_wh:
            im = im.resize(resize_wh, Image.Resampling.BICUBIC)
        im.save(dst, quality=92)
        return im.size


def collect_image_dir(
    *,
    root: Path,
    pattern: str,
    split: str,
    out_dir: Path,
    max_images: int,
    resize_wh: tuple[int, int] | None,
) -> list[ImageSample]:
    samples: list[ImageSample] = []
    for idx, src in enumerate(_image_paths(root, pattern, max_images)):
        try:
            rel = src.relative_to(root)
        except ValueError:
            rel = Path(src.name)
        dataset = str(rel.parent) if str(rel.parent) != "." else root.name
        sample_id = f"{_safe_name(split)}__{_safe_name(dataset)}__{idx:06d}__{_safe_name(src.stem)}"
        dst = out_dir / f"{sample_id}.jpg"
        width, height = _resize_copy(src, dst, resize_wh)
        samples.append(
            ImageSample(
                sample_id=sample_id,
                split=split,
                path=dst,
                source_path=str(src),
                dataset=dataset,
                episode=src.stem,
                frame_index=idx,
                width=width,
                height=height,
            )
        )
    return samples


def leave_one_out_nn(vecs: np.ndarray) -> np.ndarray:
    dist = cosine_distance(vecs, vecs)
    np.fill_diagonal(dist, np.inf)
    return np.min(dist, axis=1)


def _draw_hist(out_path: Path, train_nn: np.ndarray, scene_nn: np.ndarray, train_p95: float, scene_name: str) -> None:
    bins = np.linspace(0, max(float(np.max(scene_nn)), float(np.quantile(train_nn, 0.99))) * 1.08, 44)
    plt.figure(figsize=(10, 5.5), dpi=160)
    plt.hist(train_nn, bins=bins, density=True, alpha=0.58, color="#4C78A8", label="train -> nearest train")
    plt.hist(scene_nn, bins=bins, density=True, alpha=0.62, color="#F58518", label=f"{scene_name} -> nearest train")
    plt.axvline(train_p95, color="#D62728", linestyle="--", linewidth=2, label=f"train p95={train_p95:.3f}")
    plt.xlabel("Cosine distance in checkpoint Qwen3-VL visual embedding")
    plt.ylabel("Density")
    plt.title(f"{scene_name} visual-domain distance against train reference")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def _tile(path: Path, size: tuple[int, int]) -> Image.Image:
    canvas = Image.new("RGB", size, (245, 245, 245))
    try:
        with Image.open(path).convert("RGB") as im:
            im.thumbnail(size, Image.Resampling.LANCZOS)
            canvas.paste(im, ((size[0] - im.width) // 2, (size[1] - im.height) // 2))
    except Exception:
        pass
    return canvas


def _draw_pairs(out_path: Path, rows: list[dict[str, Any]], train_p95: float, scene_name: str, max_pairs: int = 30) -> None:
    rows = sorted(rows, key=lambda r: float(r["distance"]), reverse=True)[:max_pairs]
    if not rows:
        return
    cols = 3
    tile_w, tile_h = 220, 140
    pair_w, pair_h = tile_w * 2, tile_h + 70
    title_h = 44
    font = ImageFont.load_default()
    sheet = Image.new("RGB", (cols * pair_w, title_h + math.ceil(len(rows) / cols) * pair_h), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 14), f"{scene_name}: farthest images and their nearest train references", fill=(0, 0, 0), font=font)
    for idx, row in enumerate(rows):
        x = (idx % cols) * pair_w
        y = title_h + (idx // cols) * pair_h
        sheet.paste(_tile(Path(row["query_path"]), (tile_w, tile_h)), (x, y + 24))
        sheet.paste(_tile(Path(row["ref_path"]), (tile_w, tile_h)), (x + tile_w, y + 24))
        d = float(row["distance"])
        fill = (196, 38, 38) if d > train_p95 else (32, 110, 52)
        draw.text((x + 4, y + 4), f"d={d:.3f}  left={scene_name}, right=train", fill=fill, font=font)
        draw.text((x + 4, y + tile_h + 28), str(row.get("ref_dataset", ""))[:95], fill=(0, 0, 0), font=font)
    sheet.save(out_path, quality=92)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare an arbitrary image collection against Enactive training-reference images in checkpoint vision space."
    )
    parser.add_argument("--image-root", type=Path, required=True, help="Directory containing scene/test images.")
    parser.add_argument("--pattern", default="**/*.jpg", help="Glob under --image-root. Supports jpg/png/bmp/webp.")
    parser.add_argument("--scene-name", default="scene")
    parser.add_argument("--train-reference-dir", type=Path, required=True, help="Directory of sampled train reference images.")
    parser.add_argument("--train-pattern", default="**/*.jpg")
    parser.add_argument("--checkpoint", type=Path, default=Path("output/enactive_ovon_h16_mix_b10_discrete_task_adaptive_sys2_from69000_20260617/checkpoint-210000"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-scene-images", type=int, default=0)
    parser.add_argument("--max-train-images", type=int, default=0)
    parser.add_argument("--resize-width", type=int, default=480)
    parser.add_argument("--resize-height", type=int, default=270)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    resize_wh = None
    if args.resize_width > 0 and args.resize_height > 0:
        resize_wh = (int(args.resize_width), int(args.resize_height))
    out_dir = args.out_dir
    cache = out_dir / "image_cache"
    train_samples = collect_image_dir(
        root=args.train_reference_dir,
        pattern=args.train_pattern,
        split="train",
        out_dir=cache / "train",
        max_images=args.max_train_images,
        resize_wh=resize_wh,
    )
    scene_samples = collect_image_dir(
        root=args.image_root,
        pattern=args.pattern,
        split=args.scene_name,
        out_dir=cache / "scene",
        max_images=args.max_scene_images,
        resize_wh=resize_wh,
    )
    if not train_samples:
        raise RuntimeError(f"No train reference images found in {args.train_reference_dir}")
    if not scene_samples:
        raise RuntimeError(f"No scene images found in {args.image_root} pattern={args.pattern!r}")

    vectors, rows = encode_samples(
        samples=train_samples + scene_samples,
        checkpoint=args.checkpoint.resolve(),
        device=args.device,
        batch_size=max(1, int(args.batch_size)),
        dtype=__import__("torch").bfloat16 if "cuda" in args.device else __import__("torch").float32,
    )
    train_vecs = vectors[: len(train_samples)]
    scene_vecs = vectors[len(train_samples) :]
    train_rows = rows[: len(train_samples)]
    scene_rows = rows[len(train_samples) :]

    train_nn = leave_one_out_nn(train_vecs)
    train_p95 = float(np.quantile(train_nn, 0.95))
    dist = cosine_distance(scene_vecs, train_vecs)
    nearest = np.argmin(dist, axis=1)
    scene_nn = dist[np.arange(dist.shape[0]), nearest]
    nn_rows: list[dict[str, Any]] = []
    for i, j in enumerate(nearest):
        q = scene_rows[i]
        r = train_rows[int(j)]
        nn_rows.append(
            {
                "query_id": q["sample_id"],
                "query_path": q["path"],
                "query_source_path": q["source_path"],
                "query_dataset": q["dataset"],
                "distance": float(scene_nn[i]),
                "over_train_p95": bool(float(scene_nn[i]) > train_p95),
                "distance_over_train_p95_ratio": float(scene_nn[i] / train_p95) if train_p95 > 0 else float("nan"),
                "ref_id": r["sample_id"],
                "ref_path": r["path"],
                "ref_source_path": r["source_path"],
                "ref_dataset": r["dataset"],
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "scene_nearest_train.csv", nn_rows)
    write_csv(out_dir / "sample_metadata.csv", train_rows + scene_rows)
    summary = {
        "scene_name": args.scene_name,
        "checkpoint": str(args.checkpoint.resolve()),
        "train_reference_images": len(train_samples),
        "scene_images": len(scene_samples),
        "resize_wh": resize_wh,
        "train_nearest_train": summarize(train_nn),
        "scene_nearest_train": summarize(scene_nn),
        "train_p95_domain_boundary": train_p95,
        "fraction_scene_over_train_p95": float(np.mean(scene_nn > train_p95)),
        "median_ratio_scene_to_train": float(np.median(scene_nn) / max(1e-8, np.median(train_nn))),
    }
    (out_dir / "scene_domain_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    _draw_hist(out_dir / "scene_distance_distribution.png", train_nn, scene_nn, train_p95, args.scene_name)
    _draw_pairs(out_dir / "scene_farthest_nearest_train_pairs.jpg", nn_rows, train_p95, args.scene_name)

    risk = "低"
    if summary["fraction_scene_over_train_p95"] > 0.5 or summary["scene_nearest_train"]["median"] > 0.15:
        risk = "高"
    elif summary["fraction_scene_over_train_p95"] > 0.2 or summary["scene_nearest_train"]["median"] > train_p95:
        risk = "中"
    lines = [
        f"# {args.scene_name} 视觉域差距预检",
        "",
        f"- checkpoint: `{args.checkpoint.resolve()}`",
        f"- 训练参考图: {len(train_samples)}",
        f"- 待评估图片: {len(scene_samples)}",
        f"- resize: `{resize_wh}`",
        f"- train p95 边界: `{train_p95:.4f}`",
        f"- 场景到训练最近邻 median: `{summary['scene_nearest_train']['median']:.4f}`",
        f"- 超出 train p95 的比例: `{summary['fraction_scene_over_train_p95']:.1%}`",
        f"- 风险等级: **{risk}**",
        "",
        "## 如何解读",
        "",
        "- 如果待评估图片到训练集最近邻的距离大多小于 train p95，视觉分布比较接近训练集。",
        "- 如果 median 明显大于 0.15，或者超过 train p95 的比例超过 50%，这个场景对当前 checkpoint 是高风险视觉域外场景。",
        "- 这个分数不能保证任务成功，但可以提前提示视觉 grounding 风险。",
        "",
        "## 输出",
        "",
        "- `scene_distance_distribution.png`: 距离分布图。",
        "- `scene_farthest_nearest_train_pairs.jpg`: 最域外图片及其最近训练图。",
        "- `scene_nearest_train.csv`: 每张图片的最近训练图和距离。",
        "- `scene_domain_summary.json`: 机器可读摘要。",
    ]
    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[done] wrote {out_dir} risk={risk}")


if __name__ == "__main__":
    main()
