#!/usr/bin/env python3
"""Visualize raw and canonical trajectories from multiple datasets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from enactive.core.common.trajectory_ops import (  # noqa: E402
    keypoints_to_relative_actions,
    sample_forward_keypoints,
)


def _dataset_paths(config_path: Path) -> list[Path]:
    raw_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    paths = []
    for entry in raw_cfg.get("datasets", []) or []:
        path = Path(entry["path"])
        if not path.is_absolute():
            path = (PROJECT_ROOT / path).resolve()
        paths.append(path)
    return paths


def _parquet_files(config_path: Path, max_files: int | None = None) -> list[Path]:
    files: list[Path] = []
    for root in _dataset_paths(config_path):
        files.extend(sorted((root / "data").glob("chunk-*/episode_*.parquet")))
    if max_files is not None and max_files > 0:
        return files[:max_files]
    return files


def _pick_longest_sample(config_path: Path, max_files: int, min_steps: int, target_path_length_m: float) -> tuple[Path, int, np.ndarray, int]:
    files = _parquet_files(config_path, max_files=max_files)
    best = None
    best_len = -1.0
    best_pose = None
    for file_path in files:
        df = pd.read_parquet(file_path, columns=["observation.state"])
        poses = np.asarray(df["observation.state"].to_list(), dtype=np.float64)
        if poses.shape[0] < min_steps:
            continue
        diffs = np.diff(poses[:, :2], axis=0)
        path_len = float(np.linalg.norm(diffs, axis=1).sum())
        if path_len > best_len:
            best = file_path
            best_len = path_len
            best_pose = poses
    if best is None or best_pose is None:
        raise RuntimeError(f"No sample with at least {min_steps} steps found for {config_path}")

    diffs = np.diff(best_pose[:, :2], axis=0)
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(diffs, axis=1))])
    valid = [idx for idx in range(max(1, len(best_pose) - 1)) if float(arc[-1] - arc[idx]) >= float(target_path_length_m)]
    if not valid:
        raise RuntimeError(f"No valid base index with target path length {target_path_length_m} for {config_path}")
    return best, len(best_pose), best_pose, valid[0]


def _plot_one(ax, poses: np.ndarray, keypoints: np.ndarray, title: str) -> None:
    ax.plot(poses[:, 0], poses[:, 1], color="#1f77b4", lw=1.5, label="raw world path")
    ax.scatter(poses[0, 0], poses[0, 1], color="#1f77b4", s=30, marker="o")
    ax.plot(keypoints[:, 0], keypoints[:, 1], color="#d62728", lw=2.0, alpha=0.9, label="canonical keypoints")
    ax.scatter(keypoints[:, 0], keypoints[:, 1], color="#d62728", s=24)
    ax.scatter(keypoints[-1, 0], keypoints[-1, 1], color="#2ca02c", s=40, marker="x")
    ax.set_title(title)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.25)
    ax.legend(loc="best")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seg-ce-config", type=Path, default=Path("scripts/configs/data/gr00t__seg_ce_r2r_rxr__h16.yaml"))
    parser.add_argument("--minti-config", type=Path, default=Path("scripts/configs/data/gr00t__minti_scenes__h16.yaml"))
    parser.add_argument("--output-json", type=Path, default=Path("outputs/data/analysis/canonical_trajectory_examples.json"))
    parser.add_argument("--output-png", type=Path, default=Path("outputs/data/analysis/canonical_trajectory_examples.png"))
    parser.add_argument("--max-files", type=int, default=80)
    parser.add_argument("--min-steps", type=int, default=12)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--target-path-length-m", type=float, required=True)
    args = parser.parse_args()
    if args.horizon <= 0:
        parser.error("--horizon must be positive")
    if not np.isfinite(args.target_path_length_m) or args.target_path_length_m <= 0:
        parser.error("--target-path-length-m must be positive and finite")

    shared_target = float(args.target_path_length_m)
    records = []

    for label, cfg in (("seg_ce", args.seg_ce_config), ("minti", args.minti_config)):
        file_path, num_steps, poses, base_index = _pick_longest_sample(cfg, max_files=args.max_files, min_steps=args.min_steps, target_path_length_m=shared_target)
        keypoints = sample_forward_keypoints(
            poses, base_index=base_index, horizon=args.horizon,
            target_path_length_m=shared_target,
        )
        actions = keypoints_to_relative_actions(keypoints)
        records.append(
            {
                "label": label,
                "config": str(cfg),
                "file": str(file_path),
                "num_steps": num_steps,
                "path_length_m": float(np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1).sum()),
                "canonical_actions": actions.tolist(),
                "keypoints": keypoints.tolist(),
                "raw_poses": poses[:, :4].tolist(),
            }
        )

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, rec in zip(axes, records):
        poses = np.asarray(rec["raw_poses"], dtype=np.float64)
        keypoints = np.asarray(rec["keypoints"], dtype=np.float64)
        _plot_one(ax, poses, keypoints, f"{rec['label']} | len={rec['num_steps']} | path={rec['path_length_m']:.2f}m")

    fig.tight_layout()
    args.output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output_png, dpi=180)
    plt.close(fig)

    payload = {"canonical_action": {"horizon": args.horizon, "target_path_length_m": args.target_path_length_m, "decel_zone_m": 0.0}, "shared_target_path_length_m": shared_target, "records": records, "png": str(args.output_png)}
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved JSON: {args.output_json}")
    print(f"Saved PNG:  {args.output_png}")


if __name__ == "__main__":
    main()
