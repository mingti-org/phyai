#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


ACTION_NAMES = {0: "stop", 1: "forward", 2: "turn_left", 3: "turn_right"}


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _read_domain_nearest(domain_dir: Path) -> list[dict[str, str]]:
    return _read_csv(domain_dir / "nearest_neighbors_realworld_to_train.csv")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                keys.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _safe_float(value: Any, default: float = float("nan")) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return default


def _episode_number(text: str) -> int | None:
    m = re.search(r"go2_live_(\d+)", str(text))
    return int(m.group(1)) if m else None


def _episode_key(text: str) -> str:
    n = _episode_number(text)
    return f"go2_live_{n}" if n is not None else str(text)


def _step_from_text(text: str) -> int:
    m = re.search(r"sample_(\d+)", str(text))
    return int(m.group(1)) if m else 0


def _torch_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _tensor_scalar_int(path: Path) -> int | None:
    if not path.exists():
        return None
    value = _torch_load(path)
    if torch.is_tensor(value):
        return int(value.detach().cpu().reshape(-1)[0].item())
    try:
        return int(value)
    except Exception:
        return None


def _segment_stats(values: np.ndarray, tokens: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    by_segment: dict[str, list[float]] = defaultdict(list)
    for item in tokens:
        idx = _safe_int(item.get("index"), -1)
        if idx < 0 or idx >= len(values):
            continue
        by_segment[str(item.get("segment", "unknown"))].append(float(values[idx]))
    total = sum(sum(v) for v in by_segment.values())
    out: dict[str, dict[str, float]] = {}
    for seg, vals in by_segment.items():
        arr = np.asarray(vals, dtype=np.float64)
        out[seg] = {
            "sum": float(arr.sum()),
            "mean": float(arr.mean()) if arr.size else float("nan"),
            "max": float(arr.max()) if arr.size else float("nan"),
            "pct": float(arr.sum() / total * 100.0) if total > 0 else float("nan"),
            "count": float(arr.size),
        }
    return out


def _sample_dir(explain_root: Path, query_dataset: str, query_episode: str) -> Path:
    direct = explain_root / query_dataset / "enactive_explain" / query_episode
    if direct.exists():
        return direct
    n = _episode_number(query_dataset)
    if n is not None:
        matches = sorted(explain_root.glob(f"go2_live_{n}*/enactive_explain/{query_episode}"))
        if matches:
            return matches[0]
    return direct


def _load_explain_features(sample_dir: Path) -> dict[str, Any]:
    row: dict[str, Any] = {
        "sample_dir": str(sample_dir),
        "explain_exists": sample_dir.exists(),
    }
    if not sample_dir.exists():
        return row

    meta = _load_json(sample_dir / "metadata.json") if (sample_dir / "metadata.json").exists() else {}
    tokens_payload = _load_json(sample_dir / "tokens.json") if (sample_dir / "tokens.json").exists() else {}
    tokens = tokens_payload.get("tokens") if isinstance(tokens_payload, dict) else []
    if not isinstance(tokens, list):
        tokens = []

    row["instruction"] = (
        meta.get("prompt", {}).get("original_instruction")
        or meta.get("prompt", {}).get("instruction")
        or ""
    )
    row["stop_reason"] = meta.get("decision", {}).get("stop_reason", "")
    row["pred_endpoint_dist_m"] = _safe_float(meta.get("decision", {}).get("pred_endpoint_dist_m"))
    row["physical_move_m"] = _safe_float(meta.get("decision", {}).get("physical_move_m"))
    stop_gate = meta.get("decision", {}).get("stop_gate", {}) or {}
    row["stop_predicted"] = bool(stop_gate.get("stop_predicted", False))
    row["stop_allowed"] = bool(stop_gate.get("stop_allowed", False))
    row["progress_force_stop"] = bool(stop_gate.get("progress_force_stop", False))
    row["discrete_action"] = ACTION_NAMES.get(_tensor_scalar_int(sample_dir / "discrete_action_pred.pt") or -1, "unknown")

    for key, fname in [
        ("grad", "gradient_saliency_per_token.npy"),
        ("attn", "attention_average_per_token.npy"),
    ]:
        path = sample_dir / fname
        if not path.exists():
            continue
        stats = _segment_stats(np.load(path), tokens)
        for seg in ("image", "text", "hist_action", "cot"):
            seg_stats = stats.get(seg, {})
            row[f"{key}_{seg}_pct"] = seg_stats.get("pct", float("nan"))
            row[f"{key}_{seg}_mean"] = seg_stats.get("mean", float("nan"))
            row[f"{key}_{seg}_max"] = seg_stats.get("max", float("nan"))

    npz_path = sample_dir / "understander_activation_stats.npz"
    if npz_path.exists():
        npz = np.load(npz_path)
        if "token_l2" in npz:
            token_l2 = np.asarray(npz["token_l2"]).reshape(-1)
            stats = _segment_stats(token_l2, tokens)
            for seg in ("image", "text", "hist_action", "cot"):
                seg_stats = stats.get(seg, {})
                row[f"activation_l2_{seg}_mean"] = seg_stats.get("mean", float("nan"))
                row[f"activation_l2_{seg}_max"] = seg_stats.get("max", float("nan"))

    token_imp_path = sample_dir / "token_importance.json"
    if token_imp_path.exists():
        imp = _load_json(token_imp_path)
        seg = imp.get("segment_summary", {}) if isinstance(imp, dict) else {}
        grad_seg = seg.get("gradient_saliency", {}) or {}
        attn_seg = seg.get("attention_average", {}) or {}
        for source, values in [("token_json_grad", grad_seg), ("token_json_attn", attn_seg)]:
            for key in ("image", "text", "hist_action", "generator_self"):
                if key in values:
                    row[f"{source}_{key}_pct"] = _safe_float(values.get(key))

    return row


def _ablation_episode_from_path(path: Path) -> str:
    for part in path.parts:
        if part.startswith("go2_live_"):
            return _episode_key(part)
    return ""


def _collect_ablation(ablation_dirs: list[Path]) -> dict[tuple[str, int], dict[str, Any]]:
    out: dict[tuple[str, int], dict[str, Any]] = defaultdict(dict)
    for root in ablation_dirs:
        if not root.exists():
            continue
        for csv_path in root.rglob("visual_memory_frame_ablation_all.csv"):
            episode = _ablation_episode_from_path(csv_path.parent)
            for row in _read_csv(csv_path):
                step = _safe_int(row.get("step_id"), 0)
                key = (episode, step)
                delta = _safe_float(row.get("delta_endpoint_xy_l2"))
                frame_idx = _safe_int(row.get("frame_idx"), -1)
                cur = out[key]
                if frame_idx == 4:
                    cur["abl_frame4_delta_xy"] = max(_safe_float(cur.get("abl_frame4_delta_xy"), -1.0), delta)
                    cur["abl_frame4_discrete_flipped"] = str(row.get("discrete_flipped", "")).lower() == "true"
                    cur["abl_frame4_baseline_action"] = row.get("baseline_action", "")
                    cur["abl_frame4_ablated_action"] = row.get("pred_action", "")
                if delta > _safe_float(cur.get("abl_max_frame_delta_xy"), -1.0):
                    cur["abl_max_frame_delta_xy"] = delta
                    cur["abl_max_frame_idx"] = frame_idx
                    cur["abl_max_frame_discrete_flipped"] = str(row.get("discrete_flipped", "")).lower() == "true"
        for csv_path in root.rglob("visual_memory_patch_ablation_all.csv"):
            episode = _ablation_episode_from_path(csv_path.parent)
            for row in _read_csv(csv_path):
                if _safe_int(row.get("frame_idx"), -1) != 4:
                    continue
                key = (episode, _safe_int(row.get("step_id"), 0))
                delta = _safe_float(row.get("delta_endpoint_xy_l2"))
                cur = out[key]
                if delta > _safe_float(cur.get("abl_max_current_patch_delta_xy"), -1.0):
                    cur["abl_max_current_patch_delta_xy"] = delta
                    cur["abl_max_current_patch_row"] = _safe_int(row.get("patch_row"), -1)
                    cur["abl_max_current_patch_col"] = _safe_int(row.get("patch_col"), -1)
                    cur["abl_max_current_patch_discrete_flipped"] = str(row.get("discrete_flipped", "")).lower() == "true"
        for csv_path in root.rglob("visual_memory_token_ablation_all.csv"):
            episode = _ablation_episode_from_path(csv_path.parent)
            for row in _read_csv(csv_path):
                if _safe_int(row.get("frame_idx"), -1) != 4:
                    continue
                key = (episode, _safe_int(row.get("step_id"), 0))
                delta = _safe_float(row.get("delta_endpoint_xy_l2"))
                cur = out[key]
                if delta > _safe_float(cur.get("abl_max_current_token_delta_xy"), -1.0):
                    cur["abl_max_current_token_delta_xy"] = delta
                    cur["abl_max_current_token_row"] = _safe_int(row.get("token_row"), -1)
                    cur["abl_max_current_token_col"] = _safe_int(row.get("token_col"), -1)
                    cur["abl_max_current_token_discrete_flipped"] = str(row.get("discrete_flipped", "")).lower() == "true"
    return dict(out)


def _rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(values), dtype=np.float64)
    return ranks


def _corr(x: list[float], y: list[float]) -> dict[str, float]:
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_arr = x_arr[mask]
    y_arr = y_arr[mask]
    if x_arr.size < 3 or np.std(x_arr) == 0 or np.std(y_arr) == 0:
        return {"n": float(x_arr.size), "pearson": float("nan"), "spearman": float("nan")}
    pearson = float(np.corrcoef(x_arr, y_arr)[0, 1])
    spearman = float(np.corrcoef(_rankdata(x_arr), _rankdata(y_arr))[0, 1])
    return {"n": float(x_arr.size), "pearson": pearson, "spearman": spearman}


def _plot_scatter(
    path: Path,
    rows: list[dict[str, Any]],
    *,
    x_key: str,
    y_key: str,
    title: str,
    ylabel: str,
    train_p95: float,
    color_key: str | None = None,
) -> None:
    xs = np.asarray([_safe_float(r.get(x_key)) for r in rows], dtype=np.float64)
    ys = np.asarray([_safe_float(r.get(y_key)) for r in rows], dtype=np.float64)
    mask = np.isfinite(xs) & np.isfinite(ys)
    xs = xs[mask]
    ys = ys[mask]
    if xs.size == 0:
        return
    colors = "#F58518"
    if color_key:
        values = np.asarray([bool(r.get(color_key, False)) for r, m in zip(rows, mask) if m])
        colors = np.where(values, "#D62728", "#4C78A8")
    plt.figure(figsize=(8.5, 5.5), dpi=160)
    plt.scatter(xs, ys, c=colors, s=34, alpha=0.8, edgecolors="white", linewidths=0.5)
    plt.axvline(train_p95, color="black", linestyle="--", linewidth=1.4, label=f"train p95={train_p95:.3f}")
    plt.xlabel("realworld -> nearest train cosine distance")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def _image_tile(path: Path, size: tuple[int, int]) -> Image.Image:
    canvas = Image.new("RGB", size, (245, 245, 245))
    try:
        with Image.open(path).convert("RGB") as im:
            im.thumbnail(size, Image.Resampling.LANCZOS)
            x = (size[0] - im.width) // 2
            y = (size[1] - im.height) // 2
            canvas.paste(im, (x, y))
    except Exception:
        pass
    return canvas


def _draw_risk_sheet(path: Path, rows: list[dict[str, Any]], train_p95: float, max_items: int = 36) -> None:
    rows = sorted(rows, key=lambda r: _safe_float(r.get("domain_distance")), reverse=True)[:max_items]
    if not rows:
        return
    cols = 6
    tile_w, tile_h = 190, 108
    label_h = 64
    title_h = 42
    font = ImageFont.load_default()
    sheet = Image.new("RGB", (cols * tile_w, title_h + math.ceil(len(rows) / cols) * (tile_h + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 12), "Highest domain-distance realworld frames with decision/gradient/ablation hints", fill=(0, 0, 0), font=font)
    for idx, row in enumerate(rows):
        x = (idx % cols) * tile_w
        y = title_h + (idx // cols) * (tile_h + label_h)
        sheet.paste(_image_tile(Path(str(row.get("query_path", ""))), (tile_w, tile_h)), (x, y))
        dist = _safe_float(row.get("domain_distance"))
        fill = (196, 38, 38) if dist > train_p95 else (32, 110, 52)
        draw.rectangle([x, y + tile_h, x + tile_w, y + tile_h + 18], fill=fill)
        grad = _safe_float(row.get("grad_image_pct"))
        abl = _safe_float(row.get("abl_frame4_delta_xy"))
        text = f"d={dist:.3f} action={row.get('discrete_action','')}"
        draw.text((x + 4, y + tile_h + 2), text[:34], fill=(255, 255, 255), font=font)
        line2 = f"img_grad={grad:.1f}% abl4={abl:.2f}m"
        draw.text((x + 4, y + tile_h + 22), line2, fill=(0, 0, 0), font=font)
        draw.text((x + 4, y + tile_h + 40), str(row.get("query_dataset", ""))[:32], fill=(0, 0, 0), font=font)
    sheet.save(path, quality=92)


def _draw_episode_impact(path: Path, rows: list[dict[str, Any]], train_p95: float) -> None:
    by_ep: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_ep[str(row.get("query_dataset", ""))].append(row)
    summary = []
    for ep, vals in by_ep.items():
        domain = np.asarray([_safe_float(v.get("domain_distance")) for v in vals], dtype=np.float64)
        abl = np.asarray([_safe_float(v.get("abl_frame4_delta_xy")) for v in vals], dtype=np.float64)
        flips = [bool(v.get("abl_frame4_discrete_flipped", False)) for v in vals]
        summary.append(
            {
                "episode": ep,
                "domain_median": float(np.nanmedian(domain)),
                "ablation_median": float(np.nanmedian(abl)) if np.isfinite(abl).any() else float("nan"),
                "flip_rate": float(np.mean(flips)) if flips else float("nan"),
                "n": len(vals),
            }
        )
    summary.sort(key=lambda r: r["domain_median"], reverse=True)
    if not summary:
        return
    labels = [s["episode"].replace("go2_live_", "live_")[:42] for s in summary]
    y = np.arange(len(summary))
    domain = [s["domain_median"] for s in summary]
    abl = [s["ablation_median"] for s in summary]
    fig, ax1 = plt.subplots(figsize=(11, max(5.0, 0.36 * len(summary))), dpi=160)
    ax1.barh(y, domain, color="#D62728", alpha=0.76, label="domain distance median")
    ax1.axvline(train_p95, color="black", linestyle="--", linewidth=1.2, label=f"train p95={train_p95:.3f}")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8)
    ax1.invert_yaxis()
    ax1.set_xlabel("Domain distance")
    ax2 = ax1.twiny()
    ax2.plot(abl, y, "o-", color="#4C78A8", linewidth=1.4, markersize=4, label="current-frame ablation delta")
    ax2.set_xlabel("Current-frame ablation endpoint delta (m)")
    ax1.set_title("Per-episode domain gap and visual-decision sensitivity")
    lines, labs = ax1.get_legend_handles_labels()
    lines2, labs2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labs + labs2, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _write_summary(path: Path, rows: list[dict[str, Any]], train_p95: float) -> None:
    metrics = {}
    for y_key in [
        "grad_image_pct",
        "attn_image_pct",
        "pred_endpoint_dist_m",
        "abl_frame4_delta_xy",
        "abl_max_current_patch_delta_xy",
        "abl_max_current_token_delta_xy",
    ]:
        metrics[y_key] = _corr(
            [_safe_float(r.get("domain_distance")) for r in rows],
            [_safe_float(r.get(y_key)) for r in rows],
        )
    over = [r for r in rows if _safe_float(r.get("domain_distance")) > train_p95]
    ablated = [r for r in rows if math.isfinite(_safe_float(r.get("abl_frame4_delta_xy")))]
    payload = {
        "train_p95_domain_boundary": train_p95,
        "rows": len(rows),
        "rows_over_train_p95": len(over),
        "rows_with_ablation": len(ablated),
        "fraction_over_train_p95": len(over) / max(1, len(rows)),
        "correlations_vs_domain_distance": metrics,
        "notes": [
            "Correlation is diagnostic only. It is not a causal proof.",
            "Ablation deltas are causal-within-model: they measure how much the saved model output changes when visual memory is masked.",
            "High domain distance plus high visual ablation delta means the model relies on a visually out-of-training-distribution input.",
        ],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain-dir", type=Path, required=True)
    parser.add_argument("--explain-root", type=Path, default=Path("output/live_go2_server"))
    parser.add_argument("--ablation-dir", type=Path, action="append", default=[])
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    domain_dir = args.domain_dir
    out_dir = args.out_dir or (domain_dir / "decision_impact")
    out_dir.mkdir(parents=True, exist_ok=True)
    ablation_dirs = args.ablation_dir or [
        Path("outputs/realworld/analysis/realworld_go2_visual_memory_ablation_key_20260702"),
        Path("outputs/realworld/analysis/realworld_go2_visual_memory_ablation_token_key_20260702"),
    ]

    stats = _load_json(domain_dir / "distance_stats.json")
    train_p95 = _safe_float(stats.get("train_leave_one_out_nn", {}).get("p95"), 0.095)
    nearest = [r for r in _read_domain_nearest(domain_dir) if str(r.get("rank")) == "1"]
    appearance = {r["sample_id"]: r for r in _read_csv(domain_dir / "appearance_metrics.csv") if "sample_id" in r}
    ablation = _collect_ablation(ablation_dirs)

    rows: list[dict[str, Any]] = []
    for nn in nearest:
        query_id = nn.get("query_id", "")
        query_dataset = nn.get("query_dataset", "")
        query_episode = nn.get("query_episode", "")
        step_id = _step_from_text(query_episode or query_id)
        ep_key = _episode_key(query_dataset)
        sample_dir = _sample_dir(args.explain_root, query_dataset, query_episode)
        row: dict[str, Any] = {
            "query_id": query_id,
            "query_path": nn.get("query_path", ""),
            "query_dataset": query_dataset,
            "query_episode": query_episode,
            "episode_key": ep_key,
            "step_id": step_id,
            "domain_distance": _safe_float(nn.get("distance")),
            "domain_over_train_p95": _safe_float(nn.get("distance")) > train_p95,
            "domain_distance_over_train_p95_ratio": _safe_float(nn.get("distance")) / train_p95 if train_p95 > 0 else float("nan"),
            "nearest_train_dataset": nn.get("ref_dataset", ""),
            "nearest_train_path": nn.get("ref_path", ""),
        }
        for key in ("brightness_mean", "contrast_std", "saturation_mean", "sharpness_log_laplacian", "edge_density"):
            row[key] = _safe_float(appearance.get(query_id, {}).get(key))
        row.update(_load_explain_features(sample_dir))
        row.update(ablation.get((ep_key, step_id), {}))
        rows.append(row)

    _write_csv(out_dir / "domain_decision_impact.csv", rows)
    _write_summary(out_dir / "decision_impact_summary.json", rows, train_p95)

    _plot_scatter(
        out_dir / "domain_vs_gradient_image_pct.png",
        rows,
        x_key="domain_distance",
        y_key="grad_image_pct",
        title="Domain distance vs image-token gradient share",
        ylabel="Image-token gradient share (%)",
        train_p95=train_p95,
    )
    _plot_scatter(
        out_dir / "domain_vs_attention_image_pct.png",
        rows,
        x_key="domain_distance",
        y_key="attn_image_pct",
        title="Domain distance vs image-token attention share",
        ylabel="Image-token attention share (%)",
        train_p95=train_p95,
    )
    _plot_scatter(
        out_dir / "domain_vs_current_frame_ablation_delta.png",
        rows,
        x_key="domain_distance",
        y_key="abl_frame4_delta_xy",
        title="Domain distance vs current-frame causal ablation effect",
        ylabel="Endpoint change when current visual frame is ablated (m)",
        train_p95=train_p95,
        color_key="abl_frame4_discrete_flipped",
    )
    _plot_scatter(
        out_dir / "domain_vs_pred_endpoint_dist.png",
        rows,
        x_key="domain_distance",
        y_key="pred_endpoint_dist_m",
        title="Domain distance vs predicted endpoint distance",
        ylabel="Predicted endpoint distance (m)",
        train_p95=train_p95,
    )
    _draw_episode_impact(out_dir / "episode_domain_vs_visual_sensitivity.png", rows, train_p95)
    _draw_risk_sheet(out_dir / "highest_domain_decision_examples.jpg", rows, train_p95)

    readme = [
        "# Domain Gap vs Decision Impact",
        "",
        "This folder joins visual-domain distance with realworld explain captures.",
        "",
        "- `domain_decision_impact.csv`: per realworld/query frame table.",
        "- `decision_impact_summary.json`: counts and correlations.",
        "- `domain_vs_gradient_image_pct.png`: whether more out-of-domain frames receive more or less image-token gradient.",
        "- `domain_vs_attention_image_pct.png`: same for generator attention.",
        "- `domain_vs_current_frame_ablation_delta.png`: causal sensitivity from visual-memory ablation. Red points changed discrete action under ablation.",
        "- `episode_domain_vs_visual_sensitivity.png`: per-episode domain gap plus current-frame ablation magnitude.",
        "- `highest_domain_decision_examples.jpg`: high-domain-distance visual examples with action/gradient/ablation labels.",
        "",
        "Interpretation: domain distance alone says the image is visually unfamiliar to the checkpoint. "
        "Gradient/attention says whether the saved action was locally sensitive to image/text/history tokens. "
        "Ablation says whether changing visual memory causally changes the output trajectory.",
    ]
    (out_dir / "README.md").write_text("\n".join(readme), encoding="utf-8")
    print(f"[done] wrote {out_dir} rows={len(rows)}")


if __name__ == "__main__":
    main()
