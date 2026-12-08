#!/usr/bin/env python3
"""Plot canonical action alignment across trajectory data sources."""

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
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from enactive.core.common.trajectory_ops import (  # noqa: E402
    keypoints_to_relative_actions,
    relative_deltas_to_absolute,
    sample_forward_keypoints,
)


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


def _safe_ratio(a: float, b: float) -> float:
    return float(a / b) if abs(b) > 1e-12 else float("nan")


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


def _flatten_metric(actions: list[np.ndarray], metric: str) -> list[float]:
    values: list[float] = []
    for arr in actions:
        if metric == "step_xy":
            values.extend(map(float, np.linalg.norm(arr[:, :2], axis=1)))
        elif metric == "abs_dyaw":
            values.extend(map(float, np.abs(arr[:, 3])))
        elif metric == "path_xy":
            values.append(float(np.linalg.norm(arr[:, :2], axis=1).sum()))
        elif metric == "endpoint_xy":
            values.append(float(np.linalg.norm(relative_deltas_to_absolute(arr)[-1, :2])))
        elif metric == "total_abs_yaw":
            values.append(float(np.abs(arr[:, 3]).sum()))
        else:
            raise ValueError(metric)
    return values


def _analyze(actions: list[np.ndarray]) -> dict:
    step_xy = []
    abs_dyaw = []
    path_xy = []
    endpoint_xy = []
    total_abs_yaw = []
    zero_step_fraction = []
    for arr in actions:
        xy = np.linalg.norm(arr[:, :2], axis=1)
        step_xy.extend(map(float, xy))
        abs_dyaw.extend(map(float, np.abs(arr[:, 3])))
        path_xy.append(float(xy.sum()))
        endpoint_xy.append(float(np.linalg.norm(relative_deltas_to_absolute(arr)[-1, :2])))
        total_abs_yaw.append(float(np.abs(arr[:, 3]).sum()))
        zero_step_fraction.append(float((xy < 1e-6).mean()))
    return {
        "num_sequences": len(actions),
        "step_xy_m": _stats(step_xy),
        "abs_dyaw_deg": _stats(abs_dyaw),
        "path_xy_m": _stats(path_xy),
        "endpoint_xy_m": _stats(endpoint_xy),
        "total_abs_yaw_deg": _stats(total_abs_yaw),
        "zero_step_fraction": _stats(zero_step_fraction),
    }


def _collect(label: str, config_path: Path, *, horizon: int, target_path_length_m: float, num_samples: int, seed: int, max_files: int | None) -> tuple[list[np.ndarray], dict]:
    files = _parquet_files(config_path, max_files=max_files)
    rng = random.Random(seed)
    rng.shuffle(files)

    actions: list[np.ndarray] = []
    for file_path in files:
        import pandas as pd

        df = pd.read_parquet(file_path, columns=["observation.state"])
        if len(df) < 2:
            continue
        poses = np.asarray(df["observation.state"].to_list(), dtype=np.float64)
        candidates = list(range(max(1, len(df) - 1)))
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
        raise RuntimeError(f"No canonical actions collected for {label}")
    return actions, {"label": label, "config": str(config_path), "num_samples": len(actions), "files_seen": len(files)}


def _plot(seg_actions: list[np.ndarray], minti_actions: list[np.ndarray], output_png: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    plots = [
        ("step_xy", "per-step xy", "meters"),
        ("abs_dyaw", "per-step |dyaw|", "degrees"),
        ("path_xy", "chunk path length", "meters"),
        ("endpoint_xy", "chunk endpoint distance", "meters"),
        ("total_abs_yaw", "chunk total |dyaw|", "degrees"),
    ]
    for ax, (metric, title, xlabel) in zip(axes.flat, plots):
        ax.hist(_flatten_metric(seg_actions, metric), bins=80, alpha=0.55, density=True, label="seg_ce canonical")
        ax.hist(_flatten_metric(minti_actions, metric), bins=80, alpha=0.55, density=True, label="minti canonical")
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("density")
        ax.legend()
        ax.grid(alpha=0.25)
    axes.flat[-1].axis("off")
    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=160)
    plt.close(fig)


def _comparison(seg: dict, minti: dict) -> dict:
    def g(d: dict, *keys: str) -> float:
        cur = d
        for key in keys:
            cur = cur[key]
        return float(cur)

    return {
        "minti_over_seg_step_xy_p50": _safe_ratio(g(minti, "step_xy_m", "p50"), g(seg, "step_xy_m", "p50")),
        "minti_over_seg_path_xy_p50": _safe_ratio(g(minti, "path_xy_m", "p50"), g(seg, "path_xy_m", "p50")),
        "minti_over_seg_endpoint_xy_p50": _safe_ratio(g(minti, "endpoint_xy_m", "p50"), g(seg, "endpoint_xy_m", "p50")),
        "minti_over_seg_abs_dyaw_p50": _safe_ratio(g(minti, "abs_dyaw_deg", "p50"), g(seg, "abs_dyaw_deg", "p50")),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seg-ce-config", type=Path, default=Path("scripts/configs/data/gr00t__seg_ce_r2r_rxr__h16.yaml"))
    parser.add_argument("--minti-config", type=Path, default=Path("scripts/configs/data/gr00t__minti_scenes__h16.yaml"))
    parser.add_argument("--output-json", type=Path, default=Path("outputs/data/analysis/canonical_action_alignment.json"))
    parser.add_argument("--output-png", type=Path, default=Path("outputs/data/analysis/canonical_action_alignment.png"))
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

    seg_actions, seg_meta = _collect("seg_ce", args.seg_ce_config, horizon=args.horizon, target_path_length_m=args.target_path_length_m, num_samples=args.num_samples, seed=args.seed, max_files=args.max_files)
    minti_actions, minti_meta = _collect("minti", args.minti_config, horizon=args.horizon, target_path_length_m=args.target_path_length_m, num_samples=args.num_samples, seed=args.seed + 17, max_files=args.max_files)

    seg_result = _analyze(seg_actions)
    minti_result = _analyze(minti_actions)
    comp = _comparison(seg_result, minti_result)

    _plot(seg_actions, minti_actions, args.output_png)
    payload = {
        "canonical_action": {"horizon": args.horizon, "target_path_length_m": args.target_path_length_m, "decel_zone_m": 0.0},
        "metadata": {
            "seg_ce": seg_meta,
            "minti": minti_meta,
            "note": "Actions are rebuilt from observation.state world trajectories and sampled by uniform arc length.",
        },
        "seg_ce": seg_result,
        "minti": minti_result,
        "comparison": comp,
        "outputs": {"png": str(args.output_png)},
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n## Canonical Arc-Length Action Alignment")
    print("| source | n | step_xy p50(m) | path p50(m) | endpoint p50(m) | |dyaw| p50(deg) |")
    print("|---|---:|---:|---:|---:|---:|")
    for label, row in (("seg_ce", seg_result), ("minti", minti_result)):
        print(
            f"| {label} | {row['num_sequences']} | {row['step_xy_m']['p50']:.4f} | "
            f"{row['path_xy_m']['p50']:.4f} | {row['endpoint_xy_m']['p50']:.4f} | {row['abs_dyaw_deg']['p50']:.4f} |"
        )
    print("\n## minti / seg_ce ratios")
    for key, value in comp.items():
        print(f"- {key}: {value:.4f}")
    print(f"\nSaved JSON: {args.output_json}")
    print(f"Saved PNG:  {args.output_png}")


if __name__ == "__main__":
    main()
