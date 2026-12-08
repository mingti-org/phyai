#!/usr/bin/env python3
"""Plot sharded trajectory action-normalization diagnostics for a data config."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import enactive.data.trajectory.sharded  # noqa: F401 - register dataset types
from enactive.data.common.canonical import canonical_action_config_from_traj_align
from enactive.data.trajectory.sharded import build_dataset
from enactive.data.trajectory.sharded.stats import RunningStats, load_norm_stats


def _stats_path(dataset_path: str, horizon: int) -> Path:
    meta = Path(dataset_path) / "meta"
    horizon_path = meta / f"enactive_norm_stats_h{int(horizon)}.json"
    if horizon_path.exists():
        return horizon_path
    return meta / "enactive_norm_stats.json"


def _running_stats_from_file(path: Path) -> RunningStats:
    stats = load_norm_stats(path)
    state = stats["DRONE"]["action"]["_running_state"]
    return RunningStats.from_state_dict(state)


def _action_stats(stats: dict[str, Any]) -> dict[str, np.ndarray]:
    action = stats["DRONE"]["action"]
    return {k: np.asarray(action[k], dtype=np.float32) for k in ("q01", "q99", "min", "max")}


def _normalized_worst(action_stats: dict[str, np.ndarray], *, reduce_horizon: bool) -> np.ndarray:
    q01 = action_stats["q01"]
    q99 = action_stats["q99"]
    mn = action_stats["min"]
    mx = action_stats["max"]
    if reduce_horizon and q01.ndim >= 2:
        q01_use = q01.min(axis=0)
        q99_use = q99.max(axis=0)
    else:
        q01_use = q01
        q99_use = q99
    hi = (mx - q01_use) / (q99_use - q01_use + 1e-6) * 2.0 - 1.0
    lo = (mn - q01_use) / (q99_use - q01_use + 1e-6) * 2.0 - 1.0
    return np.maximum(np.abs(hi), np.abs(lo))


def _percentiles(values: np.ndarray) -> dict[str, float]:
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    return {
        "p50": float(np.percentile(flat, 50)),
        "p90": float(np.percentile(flat, 90)),
        "p99": float(np.percentile(flat, 99)),
        "max": float(np.max(flat)),
    }


def _display_path(path: str) -> str:
    p = path
    for dataset_root in ("./datasets/upload/", "datasets/upload/", "./datasets/", "datasets/"):
        if p.startswith(dataset_root):
            return p[len(dataset_root) :]
    return p


def _dataset_group(path: str) -> str:
    p = _display_path(path)
    if "ovon" in p.lower():
        return "OVON"
    if "VLN-CE-r2r" in p:
        return "VLN-CE r2r"
    if "VLN-CE-rxr" in p:
        return "VLN-CE rxr"
    if "VLN-CE-scalevln" in p:
        return "VLN-CE scalevln"
    return "other"


def _short_label(path: str) -> str:
    return _display_path(path).replace("VLN-CE-", "").replace("ovon-habitat-lerobot-dataset", "OVON")


def _prepare_config(raw_cfg: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    cfg = yaml.safe_load(yaml.safe_dump(raw_cfg))
    horizon = int(cfg.get("action_horizon", 16))
    for entry in cfg.get("datasets", []):
        entry["norm_stats_path"] = str(_stats_path(entry["path"], horizon))
    cfg["max_steps"] = min(int(cfg.get("max_steps", 1024)), 4096)
    return cfg


def _sample_normalized_actions(raw_cfg: dict[str, Any], *, num_samples: int, output_dir: Path) -> np.ndarray:
    horizon = int(raw_cfg.get("action_horizon", 16))
    meta: dict[str, Any] = {
        "trajectory_representation": str(raw_cfg.get("trajectory_representation", "step_delta")),
        "action_horizon": horizon,
    }
    canon = canonical_action_config_from_traj_align(raw_cfg.get("traj_align_length_m"))
    if isinstance(canon, dict):
        meta["canonical_action"] = dict(canon)
    meta["generator_memory_size"] = 8
    meta["understander_memory_size"] = 10

    ds = build_dataset(
        _prepare_config(raw_cfg, output_dir),
        rank=0,
        world_size=1,
        transform_metadata=meta,
    )
    actions = []
    for i, sample in zip(range(num_samples), ds):
        action = sample["action_input"]["action"][0, :, :4].numpy()
        actions.append(action)
        if i + 1 >= num_samples:
            break
    if not actions:
        raise RuntimeError("No samples collected from dataconfig.")
    return np.stack(actions, axis=0)


def _write_summary(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/data/action_stats_diagnostic"))
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--columns", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    horizon = int(raw_cfg.get("action_horizon", 16))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    dataset_rows = []
    running = []
    for entry in raw_cfg.get("datasets", []):
        stats_file = _stats_path(entry["path"], horizon)
        stats = load_norm_stats(stats_file)
        action_stats = _action_stats(stats)
        old_worst = _normalized_worst(action_stats, reduce_horizon=False)
        new_worst = _normalized_worst(action_stats, reduce_horizon=True)
        count = int(stats["DRONE"]["action"]["count"])
        dataset_rows.append(
            {
                "path": entry["path"],
                "label": _short_label(entry["path"]),
                "group": _dataset_group(entry["path"]),
                "config_weight": float(entry.get("weight", 1.0)),
                "steps": count,
                "old_worst_abs_max": float(np.max(old_worst)),
                "new_worst_abs_max": float(np.max(new_worst)),
                "old_worst_per_dim": np.max(old_worst.reshape(-1, old_worst.shape[-1]), axis=0).tolist(),
                "new_worst_per_dim": np.max(new_worst.reshape(-1, new_worst.shape[-1]), axis=0).tolist(),
            }
        )
        running.append(_running_stats_from_file(stats_file))

    merged_rs = RunningStats.merge(*running)
    merged_action = {"DRONE": {"action": merged_rs.get_statistics()}}
    merged_stats = _action_stats(merged_action)
    merged_old_worst = _normalized_worst(merged_stats, reduce_horizon=False)
    merged_new_worst = _normalized_worst(merged_stats, reduce_horizon=True)
    sampled_actions = _sample_normalized_actions(raw_cfg, num_samples=args.samples, output_dir=args.output_dir)
    abs_sampled = np.abs(sampled_actions)

    groups: dict[str, dict[str, float]] = {}
    for row in dataset_rows:
        g = groups.setdefault(row["group"], {"datasets": 0, "steps": 0, "weight": 0.0})
        g["datasets"] += 1
        g["steps"] += row["steps"]
        g["weight"] += row["config_weight"]

    labels = [r["label"] for r in dataset_rows]
    x = np.arange(len(dataset_rows))
    old = np.asarray([r["old_worst_abs_max"] for r in dataset_rows], dtype=np.float64)
    new = np.asarray([r["new_worst_abs_max"] for r in dataset_rows], dtype=np.float64)
    steps = np.asarray([r["steps"] for r in dataset_rows], dtype=np.float64)
    weights = np.asarray([r["config_weight"] for r in dataset_rows], dtype=np.float64)
    per_dim_new = np.asarray([r["new_worst_per_dim"] for r in dataset_rows], dtype=np.float64)

    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.05, 1.0, 1.05])
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[1, 0])
    ax3 = fig.add_subplot(gs[1, 1])
    ax4 = fig.add_subplot(gs[2, 0])
    ax5 = fig.add_subplot(gs[2, 1])

    ax0.bar(x - 0.18, old, width=0.36, label="old per-step stats", color="#b33939")
    ax0.bar(x + 0.18, new, width=0.36, label="new horizon-reduced stats", color="#227093")
    ax0.set_yscale("log")
    ax0.set_title("Worst possible |normalized action| from each dataset stats")
    ax0.set_ylabel("log scale")
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels, rotation=65, ha="right", fontsize=7)
    ax0.legend(fontsize=8)
    ax0.grid(True, axis="y", alpha=0.25)

    merged_dim_labels = ["dx", "dy", "dz", "dyaw"]
    old_dim = np.max(merged_old_worst.reshape(-1, merged_old_worst.shape[-1]), axis=0)
    new_dim = np.max(merged_new_worst.reshape(-1, merged_new_worst.shape[-1]), axis=0)
    dx = np.arange(4)
    ax1.bar(dx - 0.18, old_dim, width=0.36, label="old merged", color="#b33939")
    ax1.bar(dx + 0.18, new_dim, width=0.36, label="new merged", color="#227093")
    ax1.set_yscale("log")
    ax1.set_xticks(dx)
    ax1.set_xticklabels(merged_dim_labels)
    ax1.set_title("Merged multi-dataset stats: worst |normalized action|")
    ax1.legend(fontsize=8)
    ax1.grid(True, axis="y", alpha=0.25)

    sample_dim = abs_sampled.reshape(-1, abs_sampled.shape[-1])
    parts = [sample_dim[:, i] for i in range(4)]
    ax2.violinplot(parts, showmeans=True, showextrema=True, widths=0.8)
    ax2.set_xticks(np.arange(1, 5))
    ax2.set_xticklabels(merged_dim_labels)
    ax2.axhline(1.0, color="#2c3e50", lw=1.0, ls="--", label="tokenizer nominal range")
    ax2.set_title(f"Actual sampled normalized actions after fix (n={len(sampled_actions)})")
    ax2.set_ylabel("|value|")
    ax2.legend(fontsize=8)
    ax2.grid(True, axis="y", alpha=0.25)

    q = [50, 90, 99, 100]
    q_vals = np.percentile(abs_sampled.reshape(-1), q)
    ax3.bar([str(v) for v in q], q_vals, color="#218c74")
    ax3.set_title("Actual sampled |normalized action| percentiles")
    ax3.set_xlabel("percentile")
    ax3.set_ylabel("|value|")
    ax3.grid(True, axis="y", alpha=0.25)

    ax4.bar(x, steps / max(float(np.sum(steps)), 1.0), color="#706fd3", label="step ratio")
    ax4.plot(x, weights / max(float(np.sum(weights)), 1.0), "o-", color="#ff793f", label="config weight ratio")
    ax4.set_xticks(x)
    ax4.set_xticklabels(labels, rotation=65, ha="right", fontsize=7)
    ax4.set_title("Dataset size ratio vs config sampling weight ratio")
    ax4.legend(fontsize=8)
    ax4.grid(True, axis="y", alpha=0.25)

    bottom = np.zeros(len(dataset_rows))
    colors = ["#34ace0", "#ffb142", "#33d9b2", "#ff5252"]
    for i, name in enumerate(merged_dim_labels):
        ax5.bar(x, per_dim_new[:, i], bottom=bottom, label=name, color=colors[i])
        bottom += per_dim_new[:, i]
    ax5.set_xticks(x)
    ax5.set_xticklabels(labels, rotation=65, ha="right", fontsize=7)
    ax5.set_title("New per-dataset worst |normalized action| by dim (stacked)")
    ax5.legend(fontsize=8, ncol=4)
    ax5.grid(True, axis="y", alpha=0.25)

    fig.suptitle(
        f"enactive action stats diagnostic | {args.config.name} | H{horizon} | "
        f"datasets={len(dataset_rows)} | samples={len(sampled_actions)}",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))

    stem = args.config.stem
    png = args.output_dir / f"{stem}__action_stats_diagnostic.png"
    fig.savefig(png, dpi=160)
    summary = {
        "config": str(args.config),
        "horizon": horizon,
        "datasets": dataset_rows,
        "groups": groups,
        "merged_old_worst_per_dim": old_dim.tolist(),
        "merged_new_worst_per_dim": new_dim.tolist(),
        "sampled_abs_percentiles": _percentiles(abs_sampled),
        "sampled_per_dim_abs_max": np.max(sample_dim, axis=0).tolist(),
        "plot": str(png),
    }
    json_path = args.output_dir / f"{stem}__action_stats_diagnostic.json"
    _write_summary(json_path, summary)
    print(f"Saved plot: {png}")
    print(f"Saved summary: {json_path}")
    print(json.dumps({
        "merged_old_worst_per_dim": summary["merged_old_worst_per_dim"],
        "merged_new_worst_per_dim": summary["merged_new_worst_per_dim"],
        "sampled_abs_percentiles": summary["sampled_abs_percentiles"],
        "sampled_per_dim_abs_max": summary["sampled_per_dim_abs_max"],
    }, indent=2))


if __name__ == "__main__":
    main()
