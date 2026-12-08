#!/usr/bin/env python3
"""Analyze canonical step-size distributions for multiple trajectory datasets."""

from __future__ import annotations

import argparse
import json
import random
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
    if not paths:
        raise RuntimeError(f"No datasets found in config: {config_path}")
    return paths


def _parquet_files(config_path: Path, max_files: int | None = None) -> list[Path]:
    files: list[Path] = []
    for root in _dataset_paths(config_path):
        files.extend(sorted((root / "data").glob("chunk-*/episode_*.parquet")))
    if max_files is not None and max_files > 0:
        return files[:max_files]
    return files


def _stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "p10": float(np.percentile(arr, 10)),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(arr.max()),
    }


def _analyze_actions(actions: list[np.ndarray]) -> dict:
    dxs: list[float] = []
    dys: list[float] = []
    dzs: list[float] = []
    dyaws: list[float] = []
    step_xy: list[float] = []
    step_3d: list[float] = []
    path_xy: list[float] = []
    total_abs_yaw: list[float] = []
    zero_step_fraction: list[float] = []

    for arr in actions:
        dx = arr[:, 0]
        dy = arr[:, 1]
        dz = arr[:, 2]
        dyaw = arr[:, 3]
        xy = np.linalg.norm(arr[:, :2], axis=1)
        xyz = np.linalg.norm(arr[:, :3], axis=1)
        dxs.extend(map(float, dx))
        dys.extend(map(float, dy))
        dzs.extend(map(float, dz))
        dyaws.extend(map(float, dyaw))
        step_xy.extend(map(float, xy))
        step_3d.extend(map(float, xyz))
        path_xy.append(float(xy.sum()))
        total_abs_yaw.append(float(np.abs(dyaw).sum()))
        zero_step_fraction.append(float((xy < 1e-6).mean()))

    return {
        "num_sequences": len(actions),
        "dx_m": _stats(dxs),
        "dy_m": _stats(dys),
        "dz_m": _stats(dzs),
        "dyaw_deg": _stats(dyaws),
        "step_xy_m": _stats(step_xy),
        "step_3d_m": _stats(step_3d),
        "path_xy_m": _stats(path_xy),
        "total_abs_yaw_deg": _stats(total_abs_yaw),
        "zero_step_fraction": _stats(zero_step_fraction),
    }


def _plot(actions_a: list[np.ndarray], actions_b: list[np.ndarray], output_png: Path, label_a: str, label_b: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    metrics = [
        ("dx", lambda a: a[:, 0], "m"),
        ("dy", lambda a: a[:, 1], "m"),
        ("dz", lambda a: a[:, 2], "m"),
        ("dyaw", lambda a: a[:, 3], "deg"),
    ]
    for ax, (name, fn, unit) in zip(axes.flat, metrics):
        vals_a = np.concatenate([fn(arr) for arr in actions_a]).astype(np.float64)
        vals_b = np.concatenate([fn(arr) for arr in actions_b]).astype(np.float64)
        ax.hist(vals_a, bins=80, alpha=0.55, density=True, label=label_a)
        ax.hist(vals_b, bins=80, alpha=0.55, density=True, label=label_b)
        ax.set_title(name)
        ax.set_xlabel(unit)
        ax.set_ylabel("density")
        ax.legend()
        ax.grid(alpha=0.25)
    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=170)
    plt.close(fig)


def _plot_totals(actions_a: list[np.ndarray], actions_b: list[np.ndarray], output_png: Path, label_a: str, label_b: str) -> None:
    metrics = [
        ("step_xy", lambda a: np.linalg.norm(a[:, :2], axis=1), "m"),
        ("step_3d", lambda a: np.linalg.norm(a[:, :3], axis=1), "m"),
        ("path_xy", lambda a: np.linalg.norm(a[:, :2], axis=1).sum(), "m"),
        ("total_abs_yaw", lambda a: np.abs(a[:, 3]).sum(), "deg"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for ax, (name, fn, unit) in zip(axes.flat, metrics):
        vals_a = np.asarray([fn(arr) for arr in actions_a], dtype=np.float64)
        vals_b = np.asarray([fn(arr) for arr in actions_b], dtype=np.float64)
        ax.hist(vals_a, bins=80, alpha=0.55, density=True, label=label_a)
        ax.hist(vals_b, bins=80, alpha=0.55, density=True, label=label_b)
        ax.set_title(name)
        ax.set_xlabel(unit)
        ax.set_ylabel("density")
        ax.legend()
        ax.grid(alpha=0.25)
    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=170)
    plt.close(fig)


def _collect(config_path: Path, *, horizon: int, target_path_length_m: float, num_samples: int, seed: int, max_files: int | None) -> tuple[list[np.ndarray], dict]:
    files = _parquet_files(config_path, max_files=max_files)
    rng = random.Random(seed)
    rng.shuffle(files)

    actions: list[np.ndarray] = []
    for file_path in files:
        df = pd.read_parquet(file_path, columns=["observation.state"])
        if len(df) < 2:
            continue
        poses = np.asarray(df["observation.state"].to_list(), dtype=np.float64)
        if poses.shape[0] < 2:
            continue
        future_arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1))])
        candidates = [idx for idx in range(max(1, len(df) - 1)) if float(future_arc[-1] - future_arc[idx]) >= float(target_path_length_m)]
        rng.shuffle(candidates)
        for base_index in candidates:
            keypoints = sample_forward_keypoints(
                poses, base_index=base_index, horizon=horizon,
                target_path_length_m=target_path_length_m,
            )
            actions.append(keypoints_to_relative_actions(keypoints))
            if num_samples > 0 and len(actions) >= num_samples:
                break
        if num_samples > 0 and len(actions) >= num_samples:
            break
    if not actions:
        raise RuntimeError(f"No canonical actions collected for {config_path}")
    return actions, {"config": str(config_path), "num_samples": len(actions), "files_seen": len(files)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seg-ce-config", type=Path, default=Path("scripts/configs/data/gr00t__seg_ce_r2r_rxr__h16.yaml"))
    parser.add_argument("--minti-config", type=Path, default=Path("scripts/configs/data/gr00t__minti_scenes__h16.yaml"))
    parser.add_argument("--output-json", type=Path, default=Path("outputs/data/analysis/canonical_action_step_distribution.json"))
    parser.add_argument("--output-png-components", type=Path, default=Path("outputs/data/analysis/canonical_action_step_distribution_components.png"))
    parser.add_argument("--output-png-totals", type=Path, default=Path("outputs/data/analysis/canonical_action_step_distribution_totals.png"))
    parser.add_argument("--num-samples", type=int, default=5000)
    parser.add_argument("--max-files", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--target-path-length-m", type=float, required=True)
    args = parser.parse_args()
    if args.horizon <= 0:
        parser.error("--horizon must be positive")
    if not np.isfinite(args.target_path_length_m) or args.target_path_length_m <= 0:
        parser.error("--target-path-length-m must be positive and finite")

    shared_target = float(args.target_path_length_m)
    seg_actions, seg_meta = _collect(args.seg_ce_config, horizon=args.horizon, target_path_length_m=args.target_path_length_m, num_samples=args.num_samples, seed=args.seed, max_files=args.max_files)
    minti_actions, minti_meta = _collect(args.minti_config, horizon=args.horizon, target_path_length_m=args.target_path_length_m, num_samples=args.num_samples, seed=args.seed + 17, max_files=args.max_files)

    seg = _analyze_actions(seg_actions)
    minti = _analyze_actions(minti_actions)
    comp = {
        "minti_over_seg_dx_p50": float(minti["dx_m"]["p50"] / seg["dx_m"]["p50"]) if abs(seg["dx_m"]["p50"]) > 1e-12 else float("nan"),
        "minti_over_seg_dy_p50": float(minti["dy_m"]["p50"] / seg["dy_m"]["p50"]) if abs(seg["dy_m"]["p50"]) > 1e-12 else float("nan"),
        "minti_over_seg_dz_p50": float(minti["dz_m"]["p50"] / seg["dz_m"]["p50"]) if abs(seg["dz_m"]["p50"]) > 1e-12 else float("nan"),
        "minti_over_seg_dyaw_p50": float(minti["dyaw_deg"]["p50"] / seg["dyaw_deg"]["p50"]) if abs(seg["dyaw_deg"]["p50"]) > 1e-12 else float("nan"),
        "minti_over_seg_step_xy_p50": float(minti["step_xy_m"]["p50"] / seg["step_xy_m"]["p50"]) if abs(seg["step_xy_m"]["p50"]) > 1e-12 else float("nan"),
        "minti_over_seg_step_3d_p50": float(minti["step_3d_m"]["p50"] / seg["step_3d_m"]["p50"]) if abs(seg["step_3d_m"]["p50"]) > 1e-12 else float("nan"),
        "minti_over_seg_path_xy_p50": float(minti["path_xy_m"]["p50"] / seg["path_xy_m"]["p50"]) if abs(seg["path_xy_m"]["p50"]) > 1e-12 else float("nan"),
        "minti_over_seg_total_abs_yaw_p50": float(minti["total_abs_yaw_deg"]["p50"] / seg["total_abs_yaw_deg"]["p50"]) if abs(seg["total_abs_yaw_deg"]["p50"]) > 1e-12 else float("nan"),
    }

    _plot(seg_actions, minti_actions, args.output_png_components, "seg_ce canonical", "minti canonical")
    _plot_totals(seg_actions, minti_actions, args.output_png_totals, "seg_ce canonical", "minti canonical")
    payload = {
        "canonical_action": {"horizon": args.horizon, "target_path_length_m": args.target_path_length_m, "decel_zone_m": 0.0},
        "shared_target_path_length_m": shared_target,
        "metadata": {"seg_ce": seg_meta, "minti": minti_meta},
        "seg_ce": seg,
        "minti": minti,
        "comparison": comp,
        "outputs": {
            "components_png": str(args.output_png_components),
            "totals_png": str(args.output_png_totals),
        },
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n## Canonical Step Distribution")
    print("| source | n | dx p50 | dy p50 | dz p50 | dyaw p50 | step_xy p50 | step_3d p50 | path_xy p50 | total|yaw| p50 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, row in (("seg_ce", seg), ("minti", minti)):
        print(
            f"| {label} | {row['num_sequences']} | {row['dx_m']['p50']:.4f} | {row['dy_m']['p50']:.4f} | "
            f"{row['dz_m']['p50']:.4f} | {row['dyaw_deg']['p50']:.4f} | {row['step_xy_m']['p50']:.4f} | "
            f"{row['step_3d_m']['p50']:.4f} | {row['path_xy_m']['p50']:.4f} | {row['total_abs_yaw_deg']['p50']:.4f} |"
        )
    print("\n## minti / seg_ce ratios")
    for key, value in comp.items():
        print(f"- {key}: {value:.4f}")
    print(f"\nSaved JSON: {args.output_json}")
    print(f"Saved PNG components: {args.output_png_components}")
    print(f"Saved PNG totals:     {args.output_png_totals}")


if __name__ == "__main__":
    main()
