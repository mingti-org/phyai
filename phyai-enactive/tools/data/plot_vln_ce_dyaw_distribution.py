#!/usr/bin/env python3

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from enactive.data.trajectory.map.dataset import LeRobotSingleDataset
from enactive.data.trajectory.map.embodiment_tags import EmbodimentTag
from enactive.data.trajectory.map.transform.base import ComposedModalityTransform
from enactive.data.trajectory.map.data_configs.enactive_ce_data_config import StateActionToTensor, EnactiveCEDataConfig
from tools.data.analyze_gt_yaw_resampling import _build_action_only_dataset

REPO_ROOT = Path(__file__).resolve().parents[2]


def _build_raw_action_dataset(dataset_path: str) -> tuple[LeRobotSingleDataset, EnactiveCEDataConfig]:
    cfg = EnactiveCEDataConfig()
    total_memory_size = 8 + 4
    cfg.set_metadata(
        {
            "memory_size": total_memory_size,
            "understander_memory_size": 4,
            "generator_memory_size": 8,
            "memory_step": 4,
            "understander_goal_step": 60,
            "image_size": 224,
            "inject_rel_pose_generator": False,
            "trajectory_representation": "step_delta",
        }
    )

    action_cfg = {"action": cfg.modality_configs["action"]}
    transforms = ComposedModalityTransform(
        transforms=[StateActionToTensor(apply_to=action_cfg["action"].modality_keys)]
    )
    ds = LeRobotSingleDataset(
        dataset_path=dataset_path,
        modality_configs=action_cfg,
        embodiment_tag=EmbodimentTag.DRONE,
        video_backend="decord",
        transforms=transforms,
    )
    return ds, cfg


def _to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _summary_stats(values: np.ndarray) -> dict:
    abs_vals = np.abs(values)
    nz = values[np.abs(values) > 1e-8]
    out = {
        "count": int(values.size),
        "nonzero_count": int(nz.size),
        "nonzero_ratio": float(nz.size / values.size) if values.size else 0.0,
        "mean": float(np.mean(values)) if values.size else 0.0,
        "median": float(np.median(values)) if values.size else 0.0,
        "abs_mean": float(np.mean(abs_vals)) if values.size else 0.0,
        "abs_median": float(np.median(abs_vals)) if values.size else 0.0,
        "abs_q90": float(np.quantile(abs_vals, 0.90)) if values.size else 0.0,
        "abs_q95": float(np.quantile(abs_vals, 0.95)) if values.size else 0.0,
        "abs_q99": float(np.quantile(abs_vals, 0.99)) if values.size else 0.0,
        "abs_max": float(np.max(abs_vals)) if values.size else 0.0,
        "min": float(np.min(values)) if values.size else 0.0,
        "max": float(np.max(values)) if values.size else 0.0,
    }
    rounded = np.round(values, 3)
    c = Counter(rounded.tolist())
    out["top_values_rounded_1e-3"] = [
        {"value": float(v), "count": int(cnt)} for v, cnt in c.most_common(20)
    ]
    return out


def _plot_distribution(raw_dyaw: np.ndarray, pchip_dyaw: np.ndarray, output_png: Path):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    ax = axes[0, 0]
    ax.hist(raw_dyaw, bins=121, range=(-30, 30), color="#2f6fcb", alpha=0.9)
    ax.set_title("Raw Key Action dYaw (deg)")
    ax.set_xlabel("dYaw")
    ax.set_ylabel("Count")
    ax.grid(alpha=0.25)

    ax = axes[0, 1]
    ax.hist(pchip_dyaw, bins=121, range=(-30, 30), color="#db5a42", alpha=0.9)
    ax.set_title("Post-Transform dYaw (PCHIP, deg)")
    ax.set_xlabel("dYaw")
    ax.set_ylabel("Count")
    ax.grid(alpha=0.25)

    ax = axes[1, 0]
    abs_raw = np.abs(raw_dyaw)
    abs_pchip = np.abs(pchip_dyaw)
    bins = np.linspace(0, 12, 121)
    ax.hist(abs_raw, bins=bins, alpha=0.6, label="raw |dYaw|", color="#2f6fcb")
    ax.hist(abs_pchip, bins=bins, alpha=0.6, label="pchip |dYaw|", color="#db5a42")
    ax.set_yscale("log")
    ax.set_title("|dYaw| Distribution (log scale)")
    ax.set_xlabel("|dYaw|")
    ax.set_ylabel("Count (log)")
    ax.legend()
    ax.grid(alpha=0.25)

    ax = axes[1, 1]
    raw_top = Counter(np.round(raw_dyaw, 3).tolist()).most_common(8)
    pchip_top = Counter(np.round(pchip_dyaw, 3).tolist()).most_common(8)
    labels = [str(v) for v, _ in raw_top]
    for v, _ in pchip_top:
        if str(v) not in labels:
            labels.append(str(v))
    labels = labels[:10]

    raw_map = {str(v): c for v, c in raw_top}
    pchip_map = {str(v): c for v, c in pchip_top}
    xs = np.arange(len(labels))
    width = 0.38
    ax.bar(xs - width / 2, [raw_map.get(k, 0) for k in labels], width, label="raw", color="#2f6fcb")
    ax.bar(xs + width / 2, [pchip_map.get(k, 0) for k in labels], width, label="pchip", color="#db5a42")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_title("Top Rounded dYaw Values (1e-3)")
    ax.set_xlabel("Rounded dYaw")
    ax.set_ylabel("Count")
    ax.legend()
    ax.grid(alpha=0.25)

    fig.suptitle("VLN-CE dYaw Distribution (Raw vs Current PCHIP Target)")
    fig.tight_layout()
    fig.savefig(output_png, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot VLN-CE dYaw distribution for current PCHIP pipeline.")
    parser.add_argument("--dataset-path", default=str(REPO_ROOT / "datasets/InternData-N1/exp/VLN-CE-r2r"))
    parser.add_argument("--num-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="")
    args = parser.parse_args()

    if args.output_dir:
        out_dir = Path(args.output_dir)
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = REPO_ROOT / "outputs/data/analysis" / f"vln_ce_dyaw_distribution_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_ds, cfg = _build_raw_action_dataset(args.dataset_path)
    pchip_ds = _build_action_only_dataset(args.dataset_path, use_linear=False)

    total = len(raw_ds)
    num = min(args.num_samples, total)
    rng = np.random.default_rng(args.seed)
    indices = rng.choice(total, size=num, replace=False)

    raw_dyaw = []
    pchip_dyaw = []
    key_h = int(cfg.key_action_horizon)

    for idx in indices:
        sample_raw = raw_ds[int(idx)]
        action_delta_raw = _to_numpy(sample_raw["action.delta_pose"])[:, :4]
        # 原始动作序列结构：hist(前 key_h) + future key actions + goal(最后一行)
        future_key = action_delta_raw[key_h:-1, :]
        raw_dyaw.extend(future_key[:, 3].tolist())

        sample_pchip = pchip_ds[int(idx)]
        action_delta_pchip = _to_numpy(sample_pchip["action.delta_pose"])[:-1, :4]
        pchip_dyaw.extend(action_delta_pchip[:, 3].tolist())

    raw_arr = np.asarray(raw_dyaw, dtype=np.float64)
    pchip_arr = np.asarray(pchip_dyaw, dtype=np.float64)

    output_png = out_dir / "dyaw_distribution.png"
    _plot_distribution(raw_arr, pchip_arr, output_png)

    stats = {
        "dataset_path": args.dataset_path,
        "num_samples": int(num),
        "seed": int(args.seed),
        "raw_key_dyaw": _summary_stats(raw_arr),
        "pchip_target_dyaw": _summary_stats(pchip_arr),
    }

    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    md = [
        "# VLN-CE dYaw Distribution",
        "",
        f"- Dataset: {args.dataset_path}",
        f"- Sampled trajectories: {num}",
        f"- Seed: {args.seed}",
        "",
        "## Key Numbers",
        "",
        f"- Raw key dYaw abs q95/q99/max: {stats['raw_key_dyaw']['abs_q95']:.4f} / {stats['raw_key_dyaw']['abs_q99']:.4f} / {stats['raw_key_dyaw']['abs_max']:.4f}",
        f"- PCHIP target dYaw abs q95/q99/max: {stats['pchip_target_dyaw']['abs_q95']:.4f} / {stats['pchip_target_dyaw']['abs_q99']:.4f} / {stats['pchip_target_dyaw']['abs_max']:.4f}",
        f"- Raw nonzero ratio: {stats['raw_key_dyaw']['nonzero_ratio']:.4f}",
        f"- PCHIP nonzero ratio: {stats['pchip_target_dyaw']['nonzero_ratio']:.4f}",
        "",
        "## Output",
        "",
        f"- Plot: {output_png}",
        f"- JSON: {out_dir / 'stats.json'}",
    ]
    (out_dir / "README.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(f"Saved plot: {output_png}")
    print(f"Saved stats: {out_dir / 'stats.json'}")
    print(f"Saved note:  {out_dir / 'README.md'}")


if __name__ == "__main__":
    main()
