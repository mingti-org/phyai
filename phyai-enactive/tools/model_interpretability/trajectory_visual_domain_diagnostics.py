#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

from trajectory_visual_pca import (  # noqa: E402
    ImageSample,
    dtype_from_name,
    encode_samples,
    get_pil_font,
    model_tag,
    setup_chinese_font,
)


def norm_rel_path(path: str | Path) -> str:
    p = Path(str(path).strip())
    if p.is_absolute():
        try:
            p = p.resolve().relative_to(PROJECT_ROOT)
        except ValueError:
            pass
    text = p.as_posix()
    while text.startswith("./"):
        text = text[2:]
    return text


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def load_train_reference_paths(data_config: Path) -> set[str]:
    with data_config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    refs: set[str] = set()
    for item in cfg.get("datasets", []) or []:
        path = item.get("path")
        if path:
            refs.add(norm_rel_path(path))
    if not refs:
        raise RuntimeError(f"no dataset paths found in {data_config}")
    return refs


def split_description(*, reference_mode: str, query_paths: set[str], data_config: Path | None) -> str:
    if reference_mode == "all_except_query":
        return f"Query={sorted(query_paths)}；参考集=除 Query 以外的全部采样数据集"
    return f"Query=不在 `{data_config}` 中的采样数据集；参考集=`{data_config}`"


def samples_from_manifest(manifest_path: Path) -> list[ImageSample]:
    rows = read_csv(manifest_path)
    samples: list[ImageSample] = []
    for row in rows:
        dataset_rel = str(row["dataset_rel"])
        samples.append(
            ImageSample(
                sample_id=str(row["sample_id"]),
                dataset_rel=dataset_rel,
                dataset_type=str(row["type"]),
                label=Path(dataset_rel).name,
                path=Path(row["sample_path"]),
                source_path=str(row["source_path"]),
                source_kind=str(row["source_kind"]),
                frame_index=int(row["frame_index"]),
                width=int(row["width"]),
                height=int(row["height"]),
            )
        )
    return samples


def load_or_encode(
    *,
    analysis_dir: Path,
    samples: list[ImageSample],
    model_dir: Path,
    device: str,
    batch_size: int,
    dtype: torch.dtype,
    force: bool,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    tag = model_tag(model_dir)
    vec_path = analysis_dir / f"sample_embeddings_{tag}.npy"
    row_path = analysis_dir / f"sample_embedding_rows_{tag}.csv"
    if not force and vec_path.exists() and row_path.exists():
        vecs = np.load(vec_path)
        rows = read_csv(row_path)
        print(f"[cache] {tag} sample embeddings {vecs.shape}")
        return vecs.astype(np.float32), rows
    vecs, rows = encode_samples(
        samples=samples,
        model_dir=model_dir,
        device=device,
        batch_size=batch_size,
        dtype=dtype,
    )
    np.save(vec_path, vecs)
    write_csv(row_path, rows)
    return vecs, rows


def cosine_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return 1.0 - np.matmul(a.astype(np.float32), b.astype(np.float32).T)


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


def self_nearest_rows(
    *,
    vecs: np.ndarray,
    rows: list[dict[str, Any]],
    exclude_same_source: bool,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    dist = cosine_distance(vecs, vecs)
    np.fill_diagonal(dist, np.inf)
    if exclude_same_source:
        sources = [str(row["source_path"]) for row in rows]
        for i, source in enumerate(sources):
            for j, other in enumerate(sources):
                if source == other:
                    dist[i, j] = np.inf
    nn_idx = np.argmin(dist, axis=1)
    nn_dist = dist[np.arange(dist.shape[0]), nn_idx]
    out: list[dict[str, Any]] = []
    for i, j in enumerate(nn_idx):
        q = rows[i]
        r = rows[int(j)]
        out.append(
            {
                "query_id": q["sample_id"],
                "query_dataset": q["dataset_rel"],
                "query_type": q["type"],
                "query_path": q["sample_path"],
                "query_source_path": q["source_path"],
                "rank": 1,
                "distance": float(nn_dist[i]),
                "ref_id": r["sample_id"],
                "ref_dataset": r["dataset_rel"],
                "ref_type": r["type"],
                "ref_path": r["sample_path"],
                "ref_source_path": r["source_path"],
            }
        )
    return nn_dist.astype(np.float32), out


def nearest_rows(
    *,
    query_vecs: np.ndarray,
    train_vecs: np.ndarray,
    query_rows: list[dict[str, Any]],
    train_rows: list[dict[str, Any]],
    top_k: int,
    train_p95: float,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    dist = cosine_distance(query_vecs, train_vecs)
    nn = np.argsort(dist, axis=1)[:, :top_k]
    top1 = dist[np.arange(dist.shape[0]), nn[:, 0]]
    out: list[dict[str, Any]] = []
    for qi, indices in enumerate(nn):
        q = query_rows[qi]
        for rank, ri in enumerate(indices, start=1):
            r = train_rows[int(ri)]
            d = float(dist[qi, int(ri)])
            out.append(
                {
                    "query_id": q["sample_id"],
                    "query_dataset": q["dataset_rel"],
                    "query_type": q["type"],
                    "query_label": Path(str(q["dataset_rel"])).name,
                    "query_path": q["sample_path"],
                    "query_source_path": q["source_path"],
                    "rank": rank,
                    "distance": d,
                    "above_train_p95": int(d > train_p95),
                    "ref_id": r["sample_id"],
                    "ref_dataset": r["dataset_rel"],
                    "ref_type": r["type"],
                    "ref_label": Path(str(r["dataset_rel"])).name,
                    "ref_path": r["sample_path"],
                    "ref_source_path": r["source_path"],
                }
            )
    return top1.astype(np.float32), out


def risk_label(frac_above: float) -> str:
    if frac_above <= 0.20:
        return "low"
    if frac_above <= 0.50:
        return "medium"
    return "high"


def dataset_summary_rows(
    *,
    rows: list[dict[str, Any]],
    top1_dist: np.ndarray,
    train_ref_paths: set[str],
    train_p95: float,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for idx, row in enumerate(rows):
        grouped[str(row["dataset_rel"])].append(idx)
    out: list[dict[str, Any]] = []
    for dataset_rel in sorted(grouped):
        idxs = grouped[dataset_rel]
        vals = top1_dist[idxs]
        frac = float(np.mean(vals > train_p95))
        first = rows[idxs[0]]
        split = "train_ref" if dataset_rel in train_ref_paths else "query"
        out.append(
            {
                "dataset_rel": dataset_rel,
                "split": split,
                "type": first["type"],
                "label": Path(dataset_rel).name,
                "n_samples": len(idxs),
                "median_nn_train": float(np.median(vals)),
                "p90_nn_train": float(np.quantile(vals, 0.90)),
                "p95_nn_train": float(np.quantile(vals, 0.95)),
                "max_nn_train": float(np.max(vals)),
                "frac_above_train_p95": frac,
                "risk": risk_label(frac),
            }
        )
    return out


def type_summary_rows(dataset_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in dataset_rows:
        grouped[str(row["type"])].append(row)
    out: list[dict[str, Any]] = []
    for typ, rows in sorted(grouped.items()):
        query_rows = [r for r in rows if r["split"] == "query"]
        if not query_rows:
            continue
        medians = np.asarray([float(r["median_nn_train"]) for r in query_rows], dtype=np.float64)
        fracs = np.asarray([float(r["frac_above_train_p95"]) for r in query_rows], dtype=np.float64)
        out.append(
            {
                "type": typ,
                "n_datasets": len(query_rows),
                "median_dataset_median_nn_train": float(np.median(medians)),
                "mean_frac_above_train_p95": float(np.mean(fracs)),
                "median_frac_above_train_p95": float(np.median(fracs)),
                "high_risk_datasets": sum(r["risk"] == "high" for r in query_rows),
                "medium_risk_datasets": sum(r["risk"] == "medium" for r in query_rows),
                "low_risk_datasets": sum(r["risk"] == "low" for r in query_rows),
            }
        )
    return sorted(out, key=lambda r: (float(r["mean_frac_above_train_p95"]), float(r["median_dataset_median_nn_train"])), reverse=True)


def image_tile(path: Path, size: tuple[int, int]) -> Image.Image:
    canvas = Image.new("RGB", size, (245, 245, 245))
    with Image.open(path).convert("RGB") as im:
        im.thumbnail(size, Image.Resampling.LANCZOS)
        canvas.paste(im, ((size[0] - im.width) // 2, (size[1] - im.height) // 2))
    return canvas


def select_even(rows: list[dict[str, Any]], max_items: int) -> list[dict[str, Any]]:
    if len(rows) <= max_items:
        return rows
    indices = np.linspace(0, len(rows) - 1, max_items, dtype=np.int64)
    return [rows[int(i)] for i in indices]


def draw_pair_sheet(
    *,
    out_path: Path,
    rows: list[dict[str, Any]],
    title: str,
    train_p95: float,
    max_pairs: int = 24,
    cols: int = 3,
) -> None:
    rows = rows[:max_pairs]
    if not rows:
        return
    font = get_pil_font(13)
    tile_w, tile_h = 210, 150
    pair_w, pair_h = tile_w * 2, tile_h + 72
    sheet_w = cols * pair_w
    sheet_h = 42 + math.ceil(len(rows) / cols) * pair_h
    sheet = Image.new("RGB", (sheet_w, sheet_h), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 12), title, fill=(0, 0, 0), font=font)
    for idx, row in enumerate(rows):
        x = (idx % cols) * pair_w
        y = 42 + (idx // cols) * pair_h
        sheet.paste(image_tile(Path(row["query_path"]), (tile_w, tile_h)), (x, y + 28))
        sheet.paste(image_tile(Path(row["ref_path"]), (tile_w, tile_h)), (x + tile_w, y + 28))
        d = float(row["distance"])
        color = (196, 38, 38) if d > train_p95 else (32, 110, 52)
        draw.text((x + 4, y + 4), f"距离={d:.3f}  参考集p95={train_p95:.3f}", fill=color, font=font)
        label = f"左 Query：{row['query_label']} | 右 参考：{row['ref_label']}"
        draw.text((x + 4, y + tile_h + 32), label[:96], fill=(0, 0, 0), font=font)
        draw.text((x + 4, y + tile_h + 47), str(row["query_type"])[:96], fill=(0, 0, 0), font=font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=92)


def draw_pair_comparison_sheet(
    *,
    out_path: Path,
    train_pairs: list[dict[str, Any]],
    query_pairs: list[dict[str, Any]],
    train_p95: float,
    max_pairs_per_section: int = 12,
    cols: int = 3,
) -> None:
    train_rows = select_even(sorted(train_pairs, key=lambda r: float(r["distance"])), max_pairs_per_section)
    query_rows = select_even(sorted(query_pairs, key=lambda r: float(r["distance"])), max_pairs_per_section)
    font = get_pil_font(12)
    tile_w, tile_h = 210, 150
    pair_w, pair_h = tile_w * 2, tile_h + 72
    section_title_h = 42
    section_h = section_title_h + math.ceil(max(len(train_rows), len(query_rows)) / cols) * pair_h
    sheet = Image.new("RGB", (cols * pair_w, section_h * 2 + 10), "white")
    draw = ImageDraw.Draw(sheet)

    def draw_section(rows: list[dict[str, Any]], y0: int, title: str) -> None:
        draw.rectangle([0, y0, sheet.width, y0 + section_title_h - 1], fill=(238, 238, 238))
        draw.text((8, y0 + 12), title, fill=(0, 0, 0), font=font)
        for idx, row in enumerate(rows):
            x = (idx % cols) * pair_w
            y = y0 + section_title_h + (idx // cols) * pair_h
            sheet.paste(image_tile(Path(row["query_path"]), (tile_w, tile_h)), (x, y + 28))
            sheet.paste(image_tile(Path(row["ref_path"]), (tile_w, tile_h)), (x + tile_w, y + 28))
            d = float(row["distance"])
            color = (196, 38, 38) if d > train_p95 else (32, 110, 52)
            draw.text((x + 4, y + 4), f"d={d:.3f}", fill=color, font=font)
            draw.text((x + 4, y + tile_h + 32), f"左：{row['query_dataset']}", fill=(0, 0, 0), font=font)
            draw.text((x + 4, y + tile_h + 47), f"右：{row['ref_dataset']}", fill=(0, 0, 0), font=font)

    draw_section(train_rows, 0, "参考集内部：样本 -> 最近参考样本")
    draw_section(query_rows, section_h + 10, "Query：样本 -> 最近参考样本")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=92)


def draw_distance_plots(
    *,
    out_dir: Path,
    train_nn: np.ndarray,
    train_cross_source_nn: np.ndarray,
    query_to_train: np.ndarray,
    query_self_nn: np.ndarray,
) -> None:
    setup_chinese_font()
    train_p95 = float(np.quantile(train_nn, 0.95))
    values = np.concatenate([train_cross_source_nn, query_to_train, query_self_nn])
    max_x = max(float(np.quantile(values, 0.995)), float(query_to_train.max()))
    bins = np.linspace(0.0, max_x * 1.05, 45)

    plt.figure(figsize=(10, 5.8), dpi=160)
    plt.hist(train_nn, bins=bins, alpha=0.45, density=True, label="参考集 -> 最近参考集", color="#4C78A8")
    plt.hist(
        train_cross_source_nn,
        bins=bins,
        alpha=0.35,
        density=True,
        label="参考集 -> 最近参考集（不同源）",
        color="#72B7B2",
    )
    plt.hist(query_self_nn, bins=bins, alpha=0.35, density=True, label="Query -> 最近 Query", color="#54A24B")
    plt.hist(query_to_train, bins=bins, alpha=0.55, density=True, label="Query -> 最近参考集", color="#F58518")
    plt.axvline(train_p95, color="#D62728", linestyle="--", linewidth=2, label=f"参考集 p95={train_p95:.3f}")
    plt.xlabel("Qwen3-VL 视觉 embedding 余弦距离")
    plt.ylabel("密度")
    plt.title("高维最近邻距离是主要域差异证据")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "distance_distribution_hist.png")
    plt.close()

    plt.figure(figsize=(10, 5.8), dpi=160)
    for vals, label, color in [
        (train_nn, "参考集 -> 最近参考集", "#4C78A8"),
        (train_cross_source_nn, "参考集 -> 最近参考集（不同源）", "#72B7B2"),
        (query_self_nn, "Query -> 最近 Query", "#54A24B"),
        (query_to_train, "Query -> 最近参考集", "#F58518"),
    ]:
        vals = np.sort(np.asarray(vals))
        y = np.arange(1, len(vals) + 1) / max(1, len(vals))
        plt.plot(vals, y, label=label, color=color, linewidth=2)
    plt.axvline(train_p95, color="#D62728", linestyle="--", linewidth=2, label=f"参考集 p95={train_p95:.3f}")
    plt.xlabel("余弦距离")
    plt.ylabel("累计比例（<= 距离）")
    plt.title("ECDF：Query 曲线右移表示视觉域偏移")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "distance_distribution_ecdf.png")
    plt.close()


def draw_dataset_plots(*, out_dir: Path, dataset_rows: list[dict[str, Any]], train_p95: float) -> None:
    setup_chinese_font()
    query_rows = [row for row in dataset_rows if row["split"] == "query"]
    query_rows = sorted(query_rows, key=lambda r: (float(r["frac_above_train_p95"]), float(r["median_nn_train"])), reverse=True)

    top = query_rows[:80]
    fig_h = max(7.0, 0.22 * len(top) + 1.5)
    plt.figure(figsize=(12, fig_h), dpi=160)
    y = np.arange(len(top))
    colors = [
        "#D62728" if row["risk"] == "high" else "#F58518" if row["risk"] == "medium" else "#4C78A8"
        for row in top
    ]
    plt.barh(y, [float(row["frac_above_train_p95"]) for row in top], color=colors, alpha=0.86)
    plt.axvline(0.2, color="black", linestyle=":", linewidth=1.0, label="低/中风险=20%")
    plt.axvline(0.5, color="black", linestyle="--", linewidth=1.0, label="中/高风险=50%")
    labels = [f"{row['label']}  ({row['type']})"[:72] for row in top]
    plt.yticks(y, labels, fontsize=6)
    plt.gca().invert_yaxis()
    plt.xlabel("超过参考集 p95 最近邻距离的帧比例")
    plt.title("数据集域风险：按域外帧比例排序（Top 80）")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "dataset_domain_risk_top80.png")
    plt.close()

    by_type = type_summary_rows(dataset_rows)
    plt.figure(figsize=(11, max(5.5, 0.36 * len(by_type) + 1.5)), dpi=160)
    y = np.arange(len(by_type))
    plt.barh(y, [float(row["mean_frac_above_train_p95"]) for row in by_type], color="#F58518", alpha=0.82)
    labels = [f"{row['type']} (n={row['n_datasets']})" for row in by_type]
    plt.yticks(y, labels, fontsize=8)
    plt.gca().invert_yaxis()
    plt.axvline(0.2, color="black", linestyle=":", linewidth=1.0)
    plt.axvline(0.5, color="black", linestyle="--", linewidth=1.0)
    plt.xlabel("超过参考集 p95 的平均帧比例")
    plt.title("数据类型级域风险")
    plt.tight_layout()
    plt.savefig(out_dir / "type_domain_risk_bar.png")
    plt.close()

    mat = np.asarray([[float(row.get(f"sample_{i}", np.nan)) for i in range(6)] for row in query_rows], dtype=np.float64)
    if np.isfinite(mat).any():
        plt.figure(figsize=(9, max(8.0, 0.13 * len(query_rows) + 1.8)), dpi=160)
        cmap = plt.cm.YlOrRd.copy()
        cmap.set_bad(color="#F2F2F2")
        vmax = float(np.nanquantile(mat, 0.98))
        im = plt.imshow(mat, aspect="auto", interpolation="nearest", cmap=cmap, vmin=train_p95, vmax=vmax)
        plt.colorbar(im, label="Query -> 最近参考集距离")
        plt.xlabel("数据集内样本序号")
        plt.ylabel("数据集")
        plt.yticks(
            np.arange(len(query_rows)),
            [f"{row['label']}"[:32] for row in query_rows],
            fontsize=3.2,
        )
        plt.title("数据集域差异热力图：颜色越深表示越远离参考集")
        plt.tight_layout()
        plt.savefig(out_dir / "dataset_domain_gap_heatmap.png")
        plt.close()


def draw_query_distance_strip(
    *,
    out_path: Path,
    rows: list[dict[str, Any]],
    train_p95: float,
    max_items: int = 56,
    cols: int = 7,
) -> None:
    rows = select_even(sorted(rows, key=lambda r: float(r["distance"])), max_items)
    font = get_pil_font(12)
    tile_w, tile_h = 170, 96
    label_h = 46
    title_h = 38
    sheet = Image.new("RGB", (cols * tile_w, title_h + math.ceil(len(rows) / cols) * (tile_h + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 10), "Query 帧按到参考集最近邻距离排序；红色表示超过参考集 p95", fill=(0, 0, 0), font=font)
    for idx, row in enumerate(rows):
        x = (idx % cols) * tile_w
        y = title_h + (idx // cols) * (tile_h + label_h)
        sheet.paste(image_tile(Path(row["query_path"]), (tile_w, tile_h)), (x, y))
        d = float(row["distance"])
        fill = (196, 38, 38) if d > train_p95 else (32, 110, 52)
        draw.rectangle([x, y + tile_h, x + tile_w, y + tile_h + 17], fill=fill)
        draw.text((x + 4, y + tile_h + 2), f"d={d:.3f}", fill=(255, 255, 255), font=font)
        draw.text((x + 4, y + tile_h + 20), str(row["query_label"])[:28], fill=(0, 0, 0), font=font)
        draw.text((x + 4, y + tile_h + 34), str(row["query_type"])[:28], fill=(0, 0, 0), font=font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=92)


def compute_image_metrics(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    metrics: list[dict[str, Any]] = []
    for row in rows:
        path = Path(row["sample_path"])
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
                "dataset_rel": row["dataset_rel"],
                "type": row["type"],
                "sample_path": row["sample_path"],
                "brightness_mean": float(gray.mean() / 255.0),
                "contrast_std": float(gray.std() / 255.0),
                "saturation_mean": float(hsv[..., 1].mean() / 255.0),
                "sharpness_log_laplacian": float(np.log1p(lap.var())),
                "edge_density": float((edges > 0).mean()),
            }
        )
    return metrics


def draw_appearance_plots(*, out_dir: Path, metrics: list[dict[str, Any]]) -> None:
    setup_chinese_font()
    keys = [
        ("brightness_mean", "亮度"),
        ("contrast_std", "对比度"),
        ("saturation_mean", "饱和度"),
        ("sharpness_log_laplacian", "清晰度（log Laplacian）"),
        ("edge_density", "边缘密度"),
    ]
    train = [m for m in metrics if m["split"] == "train_ref"]
    query = [m for m in metrics if m["split"] == "query"]
    plt.figure(figsize=(12, 7.5), dpi=160)
    for idx, (key, label) in enumerate(keys, start=1):
        ax = plt.subplot(2, 3, idx)
        train_values = np.asarray([float(m[key]) for m in train])
        query_values = np.asarray([float(m[key]) for m in query])
        lo = float(min(train_values.min(), query_values.min()))
        hi = float(max(train_values.max(), query_values.max()))
        bins = np.linspace(lo, hi, 32)
        ax.hist(train_values, bins=bins, alpha=0.55, density=True, label="参考集", color="#4C78A8")
        ax.hist(query_values, bins=bins, alpha=0.55, density=True, label="Query", color="#F58518")
        ax.set_title(label)
        ax.set_ylabel("密度")
    handles, labels = plt.gca().get_legend_handles_labels()
    if handles:
        plt.figlegend(handles, labels, loc="lower right")
    plt.suptitle("简单图像外观统计")
    plt.tight_layout()
    plt.savefig(out_dir / "appearance_metric_distributions.png")
    plt.close()


def add_sample_columns(dataset_rows: list[dict[str, Any]], rows: list[dict[str, Any]], top1_dist: np.ndarray) -> list[dict[str, Any]]:
    by_dataset: dict[str, list[float]] = defaultdict(list)
    for row, dist in zip(rows, top1_dist, strict=True):
        by_dataset[str(row["dataset_rel"])].append(float(dist))
    out = []
    for row in dataset_rows:
        new = dict(row)
        values = by_dataset[str(row["dataset_rel"])]
        for idx in range(6):
            new[f"sample_{idx}"] = values[idx] if idx < len(values) else ""
        out.append(new)
    return out


def write_readme(
    *,
    out_dir: Path,
    model_dir: Path,
    data_config: Path | None,
    split_note: str,
    stats: dict[str, Any],
    query_dataset_rows: list[dict[str, Any]],
) -> None:
    high = sum(row["risk"] == "high" for row in query_dataset_rows)
    med = sum(row["risk"] == "medium" for row in query_dataset_rows)
    low = sum(row["risk"] == "low" for row in query_dataset_rows)
    lines = [
        "# 数据集视觉域诊断",
        "",
        f"- 模型：`{model_dir}`",
        f"- 划分：{split_note}",
        f"- 参考集配置：`{data_config}`" if data_config else "- 参考集配置：未使用",
        f"- 参考集帧数：{int(stats['counts']['train_ref_frames'])}",
        f"- Query 帧数：{int(stats['counts']['query_frames'])}",
        f"- 参考集 p95 阈值：`{stats['thresholds']['train_leave_one_out_p95']:.4f}`",
        f"- Query 超过参考集 p95 的帧比例：`{stats['query_above_train_p95_fraction']:.1%}`",
        f"- Query 数据集风险：高={high}，中={med}，低={low}",
        "",
        "## 判定规则",
        "",
        "- PCA 是可视化证据，不是判定标准。",
        "- 主要依据：比较 Query -> 最近参考集的高维余弦距离和参考集内部最近邻距离的 p95。",
        "- 低风险：<=20% 帧超过参考集 p95；中风险：20%-50%；高风险：>50%。",
        "- 最近邻拼图仍需要人工检查，因为距离接近可能只匹配纹理/颜色，不一定匹配导航语义。",
        "",
        "## 产物",
        "",
        "- `distance_distribution_hist.png`, `distance_distribution_ecdf.png`：帧级高维距离分布。",
        "- `dataset_domain_risk_top80.png`：域外帧比例最高的数据集。",
        "- `type_domain_risk_bar.png`：按数据类型聚合的风险。",
        "- `dataset_domain_gap_heatmap.png`：每个数据集的采样帧距离。",
        "- `query_nearest_train_pairs.jpg`, `query_farthest_train_pairs.jpg`：最近/最远参考邻居人工检查图。",
        "- `domain_gap_pair_comparison.jpg`：参考集内部配对 vs Query 到参考集配对。",
        "- `query_distance_strip.jpg`：按最近邻距离排序的 Query 代表帧。",
        "- `appearance_metric_distributions.png`：亮度、饱和度、对比度、清晰度、边缘密度分布。",
        "- `nearest_neighbors_query_to_train.csv`, `dataset_domain_summary.csv`, `type_domain_summary.csv`, `distance_stats.json`：数值结果。",
        "",
    ]
    out_dir.joinpath("README.md").write_text("\n".join(lines), encoding="utf-8")


def run_one_model(
    *,
    analysis_dir: Path,
    samples: list[ImageSample],
    train_ref_paths: set[str],
    query_paths: set[str],
    reference_mode: str,
    output_suffix: str,
    model_dir: Path,
    data_config: Path | None,
    device: str,
    batch_size: int,
    dtype: torch.dtype,
    top_k: int,
    force_encode: bool,
) -> None:
    setup_chinese_font()
    tag = model_tag(model_dir)
    suffix = f"_{output_suffix}" if output_suffix else ""
    out_dir = analysis_dir / f"domain_diagnostics_{tag}{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)
    vecs, rows = load_or_encode(
        analysis_dir=analysis_dir,
        samples=samples,
        model_dir=model_dir,
        device=device,
        batch_size=batch_size,
        dtype=dtype,
        force=force_encode,
    )
    for row in rows:
        dataset_rel = norm_rel_path(row["dataset_rel"])
        row["dataset_rel"] = dataset_rel
        row["label"] = Path(dataset_rel).name
        if reference_mode == "all_except_query":
            row["split"] = "query" if dataset_rel in query_paths else "train_ref"
        else:
            row["split"] = "train_ref" if dataset_rel in train_ref_paths else "query"

    train_idx = [i for i, row in enumerate(rows) if row["split"] == "train_ref"]
    query_idx = [i for i, row in enumerate(rows) if row["split"] == "query"]
    if not train_idx or not query_idx:
        raise RuntimeError(f"need both train_ref and query samples, got train={len(train_idx)} query={len(query_idx)}")
    train_vecs = vecs[train_idx]
    query_vecs = vecs[query_idx]
    train_rows = [rows[i] for i in train_idx]
    query_rows = [rows[i] for i in query_idx]

    train_nn, train_nn_rows = self_nearest_rows(vecs=train_vecs, rows=train_rows, exclude_same_source=False)
    train_cross_source_nn, train_cross_source_rows = self_nearest_rows(
        vecs=train_vecs,
        rows=train_rows,
        exclude_same_source=True,
    )
    query_self_nn, _ = self_nearest_rows(vecs=query_vecs, rows=query_rows, exclude_same_source=False)
    train_p95 = float(np.quantile(train_nn, 0.95))
    query_to_train, nn_rows = nearest_rows(
        query_vecs=query_vecs,
        train_vecs=train_vecs,
        query_rows=query_rows,
        train_rows=train_rows,
        top_k=top_k,
        train_p95=train_p95,
    )

    all_top1 = np.empty(len(rows), dtype=np.float32)
    all_top1[train_idx] = train_nn
    all_top1[query_idx] = query_to_train
    dataset_rows = dataset_summary_rows(rows=rows, top1_dist=all_top1, train_ref_paths=train_ref_paths, train_p95=train_p95)
    dataset_rows = add_sample_columns(dataset_rows, rows, all_top1)
    type_rows = type_summary_rows(dataset_rows)

    stats: dict[str, Any] = {
        "model": str(model_dir),
        "counts": {
            "train_ref_datasets": len({row["dataset_rel"] for row in train_rows}),
            "query_datasets": len({row["dataset_rel"] for row in query_rows}),
            "train_ref_frames": len(train_rows),
            "query_frames": len(query_rows),
        },
        "thresholds": {
            "train_leave_one_out_p95": train_p95,
            "train_cross_source_p95": float(np.quantile(train_cross_source_nn, 0.95)),
        },
        "train_leave_one_out_nn": summarize(train_nn),
        "train_cross_source_nn": summarize(train_cross_source_nn),
        "query_to_train_nn": summarize(query_to_train),
        "query_leave_one_out_nn": summarize(query_self_nn),
        "query_above_train_p95_fraction": float(np.mean(query_to_train > train_p95)),
    }
    (out_dir / "distance_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    write_csv(out_dir / "nearest_neighbors_query_to_train.csv", nn_rows)
    write_csv(out_dir / "nearest_neighbors_train_cross_source.csv", train_cross_source_rows)
    write_csv(out_dir / "dataset_domain_summary.csv", dataset_rows)
    write_csv(out_dir / "type_domain_summary.csv", type_rows)

    metrics = compute_image_metrics(rows)
    write_csv(out_dir / "appearance_metrics.csv", metrics)

    nearest_top1 = [row for row in nn_rows if int(row["rank"]) == 1]
    draw_distance_plots(
        out_dir=out_dir,
        train_nn=train_nn,
        train_cross_source_nn=train_cross_source_nn,
        query_to_train=query_to_train,
        query_self_nn=query_self_nn,
    )
    draw_dataset_plots(out_dir=out_dir, dataset_rows=dataset_rows, train_p95=train_p95)
    draw_pair_sheet(
        out_path=out_dir / "query_nearest_train_pairs.jpg",
        rows=sorted(nearest_top1, key=lambda r: float(r["distance"])),
        title="Query 到参考集最近邻（距离最小）",
        train_p95=train_p95,
    )
    draw_pair_sheet(
        out_path=out_dir / "query_farthest_train_pairs.jpg",
        rows=sorted(nearest_top1, key=lambda r: float(r["distance"]), reverse=True),
        title="Query 到参考集最近邻（距离最大）",
        train_p95=train_p95,
    )
    draw_pair_comparison_sheet(
        out_path=out_dir / "domain_gap_pair_comparison.jpg",
        train_pairs=train_nn_rows,
        query_pairs=nearest_top1,
        train_p95=train_p95,
    )
    draw_query_distance_strip(out_path=out_dir / "query_distance_strip.jpg", rows=nearest_top1, train_p95=train_p95)
    draw_appearance_plots(out_dir=out_dir, metrics=metrics)
    write_readme(
        out_dir=out_dir,
        model_dir=model_dir,
        data_config=data_config,
        split_note=split_description(reference_mode=reference_mode, query_paths=query_paths, data_config=data_config),
        stats=stats,
        query_dataset_rows=[row for row in dataset_rows if row["split"] == "query"],
    )
    print(f"[done] {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="High-dimensional visual-domain diagnostics for dataset PCA samples.")
    parser.add_argument("--analysis-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--base-model", type=Path, default=Path("output/Qwen3-VL-2B-Instruct"))
    parser.add_argument(
        "--data-config",
        type=Path,
        default=None,
        help="External dataset YAML; required with --reference-mode config_train.",
    )
    parser.add_argument("--models", choices=["checkpoint", "base", "both"], default="both")
    parser.add_argument(
        "--reference-mode",
        choices=["config_train", "all_except_query"],
        default="config_train",
        help="config_train: train/reference comes from --data-config; all_except_query: query is --query-dataset and train/reference is every other sampled dataset.",
    )
    parser.add_argument(
        "--query-dataset",
        action="append",
        default=[],
        help="Dataset rel path to use as query when --reference-mode all_except_query. Can be repeated.",
    )
    parser.add_argument("--output-suffix", default="", help="Suffix appended to domain_diagnostics_<model> output directory.")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--force-encode", action="store_true")
    args = parser.parse_args()

    analysis_dir = args.analysis_dir
    sample_manifest = analysis_dir / "sample_manifest.csv"
    if not sample_manifest.exists():
        raise FileNotFoundError(sample_manifest)
    samples = samples_from_manifest(sample_manifest)
    sample_dataset_paths = {norm_rel_path(sample.dataset_rel) for sample in samples}
    query_paths = {norm_rel_path(path) for path in args.query_dataset}
    data_config = args.data_config
    if args.reference_mode == "all_except_query":
        if not query_paths:
            raise ValueError("--reference-mode all_except_query requires --query-dataset")
        missing = sorted(query_paths - sample_dataset_paths)
        if missing:
            raise ValueError(f"query dataset(s) not present in sample_manifest: {missing}")
        train_ref_paths = sample_dataset_paths - query_paths
        data_config_for_readme: Path | None = None
    else:
        if data_config is None:
            raise ValueError(
                "--data-config is required with --reference-mode config_train; checkpoints do not contain dataset configuration"
            )
        train_ref_paths = load_train_reference_paths(data_config)
        data_config_for_readme = data_config
    dtype = dtype_from_name(args.dtype)
    model_dirs: list[Path] = []
    if args.models in {"base", "both"}:
        model_dirs.append(args.base_model)
    if args.models in {"checkpoint", "both"}:
        model_dirs.append(args.checkpoint)
    for model_dir in model_dirs:
        run_one_model(
            analysis_dir=analysis_dir,
            samples=samples,
            train_ref_paths=train_ref_paths,
            query_paths=query_paths,
            reference_mode=args.reference_mode,
            output_suffix=args.output_suffix,
            model_dir=model_dir,
            data_config=data_config_for_readme,
            device=args.device,
            batch_size=max(1, int(args.batch_size)),
            dtype=dtype,
            top_k=max(1, int(args.top_k)),
            force_encode=args.force_encode,
        )


if __name__ == "__main__":
    main()
