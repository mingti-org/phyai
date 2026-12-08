#!/usr/bin/env python3
"""Plot raw first-step discrete labels against canonical h16 trajectory targets.

The proof this script gives is intentionally visual:

1. The raw first pose transition, used by the auxiliary 0/1/2/3 discrete head.
2. The same sample's continuous h16 target after the stats transforms used by
   training, before NormalizeTransform.

It only supports sharded trajectory pose configs because those are the configs whose
raw pose-to-action contract is being checked here.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DATA_DIR = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(TOOLS_DATA_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DATA_DIR))
os.chdir(REPO_ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyze_training_window16_distribution import (  # noqa: E402
    _slug,
    as_dataset_config,
    build_metadata,
    integrate_actions,
    resolve_dataset_path,
    sample_flat_steps,
    set_transform_metadata,
)
from enactive.data.vla import (  # noqa: E402
    derive_data_kind,
    resolve_action_horizon_from_config,
    resolve_trajectory_representation_from_config,
)
from enactive.data.trajectory.sharded import data_types as _enactive_data_types  # noqa: F401,E402
from enactive.data.trajectory.sharded.episode_loader import LeRobotEpisodeLoader  # noqa: E402
from enactive.data.trajectory.sharded.factory import (  # noqa: E402
    _per_dataset_transform_metadata,
    _resolve_dataset_type_config,
)
from enactive.data.common.discrete_action import (  # noqa: E402
    infer_discrete_action_from_pose_pair,
)
from enactive.data.trajectory.sharded.transforms.pose import (  # noqa: E402
    CanonicalSpatialTrajectoryTransform,
)


LABEL_NAMES = {
    0: "0 STOP",
    1: "1 FORWARD",
    2: "2 -yaw turn",
    3: "3 +yaw turn",
    -100: "ignore",
}

LABEL_COLORS = {
    0: "#7f7f7f",
    1: "#1f77b4",
    2: "#d62728",
    3: "#2ca02c",
    -100: "#000000",
}


def _norm_yaw_deg(x: np.ndarray | float) -> np.ndarray | float:
    return (np.asarray(x) + 180.0) % 360.0 - 180.0


def qpose(x: float, y: float, z: float, yaw_deg: float) -> np.ndarray:
    quat = Rotation.from_euler("Z", yaw_deg, degrees=True).as_quat()
    return np.asarray([x, y, z, *quat], dtype=np.float64)


def local_xyz_yaw_from_quat_poses(poses: np.ndarray) -> np.ndarray:
    poses = np.asarray(poses, dtype=np.float64)
    if poses.ndim != 2 or poses.shape[1] < 7:
        raise ValueError(f"expected (T, >=7) xyz+quat poses, got {poses.shape}")
    ref_pos = poses[0, :3]
    ref_rot_inv = Rotation.from_quat(poses[0, 3:7]).inv()
    local_xyz = ref_rot_inv.apply(poses[:, :3] - ref_pos)
    yaw = Rotation.from_quat(poses[:, 3:7]).as_euler("ZYX", degrees=True)[:, 0]
    yaw_unwrapped = np.rad2deg(np.unwrap(np.deg2rad(yaw)))
    rel_yaw = yaw_unwrapped - yaw_unwrapped[0]
    return np.column_stack([local_xyz, rel_yaw]).astype(np.float32)


def draw_heading(ax, x: float, y: float, yaw_deg: float, *, color: str, scale: float, alpha: float = 1.0):
    theta = np.deg2rad(float(yaw_deg))
    ax.arrow(
        float(x),
        float(y),
        float(scale * np.cos(theta)),
        float(scale * np.sin(theta)),
        width=max(scale * 0.025, 0.002),
        head_width=max(scale * 0.14, 0.02),
        head_length=max(scale * 0.18, 0.025),
        length_includes_head=True,
        color=color,
        alpha=alpha,
        zorder=5,
    )


def set_equal_xy(ax, points: list[np.ndarray], *, min_span: float = 0.35) -> None:
    xy = []
    for p in points:
        arr = np.asarray(p)
        if arr.size:
            xy.append(arr[..., :2].reshape(-1, 2))
    if not xy:
        return
    cat = np.concatenate(xy, axis=0)
    xmin, ymin = np.nanmin(cat, axis=0)
    xmax, ymax = np.nanmax(cat, axis=0)
    cx = float((xmin + xmax) * 0.5)
    cy = float((ymin + ymax) * 0.5)
    span = max(float(xmax - xmin), float(ymax - ymin), float(min_span))
    pad = span * 0.18
    ax.set_xlim(cx - span * 0.5 - pad, cx + span * 0.5 + pad)
    ax.set_ylim(cy - span * 0.5 - pad, cy + span * 0.5 + pad)
    ax.set_aspect("equal", adjustable="box")


def plot_example_row(
    axes,
    record: dict[str, Any],
    *,
    row_title: str,
    show_legend: bool = False,
) -> None:
    raw = np.asarray(record["raw_local"], dtype=np.float32)
    action = np.asarray(record["canonical_action"], dtype=np.float32)
    traj = integrate_actions(action[None, :, :])[0]
    label = int(record["discrete_label"])
    color = LABEL_COLORS.get(label, "#000000")
    heading_scale = max(0.08, min(0.18, 0.12 * max(float(np.ptp(raw[:, 0])) if raw.size else 1.0, 1.0)))

    ax = axes[0]
    ax.plot(raw[:, 0], raw[:, 1], "-o", color="#9ecae1", markersize=3, label="raw future pose window")
    ax.scatter([0.0], [0.0], color="#2ca02c", marker="o", s=38, zorder=6, label="current")
    if raw.shape[0] >= 2:
        ax.plot(raw[:2, 0], raw[:2, 1], color=color, linewidth=3.0, label="raw first transition")
        ax.scatter(raw[1, 0], raw[1, 1], color=color, marker="x", s=45, zorder=7, label="next raw pose")
        draw_heading(ax, raw[0, 0], raw[0, 1], raw[0, 3], color="#2ca02c", scale=heading_scale)
        draw_heading(ax, raw[1, 0], raw[1, 1], raw[1, 3], color=color, scale=heading_scale)
    ax.set_title(f"raw first step -> {LABEL_NAMES.get(label, label)}", fontsize=10)
    ax.set_xlabel("local x (m)")
    ax.set_ylabel("local y (m)")
    ax.grid(alpha=0.25)
    set_equal_xy(ax, [raw, traj], min_span=0.35)
    ax.text(
        0.02,
        0.98,
        f"raw dxy={record['raw_move_m']:.3f}m\nraw dyaw={record['raw_dyaw_deg']:.1f}deg",
        transform=ax.transAxes,
        va="top",
        fontsize=8,
        bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none"},
    )
    if show_legend:
        ax.legend(fontsize=7, loc="lower right")

    ax = axes[1]
    ax.plot(traj[:, 0], traj[:, 1], "-o", color="#08519c", markersize=3, label="canonical h16 integrated")
    ax.scatter([0.0], [0.0], color="#2ca02c", marker="o", s=38, zorder=6)
    ax.scatter(traj[-1, 0], traj[-1, 1], color="#08519c", marker="*", s=65, zorder=7, label="h16 endpoint")
    ax.plot(traj[:2, 0], traj[:2, 1], color="#d94801", linewidth=3.0, label="canonical first delta")
    for idx in (0, 1, min(4, len(traj) - 1), len(traj) - 1):
        draw_heading(ax, traj[idx, 0], traj[idx, 1], traj[idx, 3], color="#08519c", scale=heading_scale, alpha=0.7)
    ax.set_title("continuous h16 target after training stats transforms", fontsize=10)
    ax.set_xlabel("integrated x (m)")
    ax.set_ylabel("integrated y (m)")
    ax.grid(alpha=0.25)
    set_equal_xy(ax, [raw, traj], min_span=0.35)
    path_len = float(np.linalg.norm(action[:, :2], axis=1).sum())
    ax.text(
        0.02,
        0.98,
        f"h16 path={path_len:.3f}m\nfirst dyaw={action[0,3]:.1f}deg\nsum dyaw={traj[-1,3]:.1f}deg",
        transform=ax.transAxes,
        va="top",
        fontsize=8,
        bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none"},
    )
    if show_legend:
        ax.legend(fontsize=7, loc="lower right")

    ax = axes[2]
    x = np.arange(action.shape[0])
    ax.plot(x, action[:, 0], label="dx", color="#1f77b4")
    ax.plot(x, action[:, 1], label="dy", color="#ff7f0e")
    ax.plot(x, action[:, 3] / 90.0, label="dyaw/90", color="#d62728")
    ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.35)
    ax.set_title(row_title, fontsize=10)
    ax.set_xlabel("horizon step")
    ax.grid(alpha=0.25)
    if show_legend:
        ax.legend(fontsize=7, loc="lower right")


def synthetic_records(action_horizon: int, target_path_length_m: float) -> list[dict[str, Any]]:
    transform = CanonicalSpatialTrajectoryTransform(
        action_key="action",
        past_action_key=None,
        action_horizon=action_horizon,
        target_path_length_m=target_path_length_m,
    )

    cases = [
        ("straight forward", [qpose(0, 0, 0, 0), qpose(0.25, 0, 0, 0)], [[0, 0, 0, 0], [target_path_length_m, 0, 0, 0]]),
        (
            "+yaw then forward",
            [qpose(0, 0, 0, 0), qpose(0, 0, 0, 90)],
            [[0, 0, 0, 0], [0, 0, 0, 90], [target_path_length_m, 0, 0, 90]],
        ),
        (
            "-yaw then forward",
            [qpose(0, 0, 0, 0), qpose(0, 0, 0, -90)],
            [[0, 0, 0, 0], [0, 0, 0, -90], [target_path_length_m, 0, 0, -90]],
        ),
        ("stop / no future xy", [qpose(0, 0, 0, 0), qpose(0, 0, 0, 0)], [[0, 0, 0, 0], [0, 0, 0, 0]]),
    ]
    out = []
    for name, raw_pair, action_poses in cases:
        raw_pair_arr = np.stack(raw_pair)
        label = infer_discrete_action_from_pose_pair(raw_pair_arr[0], raw_pair_arr[1])
        action = transform({"action": np.asarray(action_poses, dtype=np.float32)})["action"]
        raw_local = local_xyz_yaw_from_quat_poses(raw_pair_arr)
        out.append(
            {
                "kind": "synthetic",
                "title": name,
                "raw_local": raw_local,
                "canonical_action": action[:, :4],
                "discrete_label": int(label),
                "raw_move_m": float(np.linalg.norm(raw_pair_arr[1, :3] - raw_pair_arr[0, :3])),
                "raw_dyaw_deg": float(_norm_yaw_deg(raw_local[1, 3] - raw_local[0, 3])),
                "source": "synthetic",
                "episode_index": -1,
                "step_index": -1,
            }
        )
    return out


def collect_actual_records(
    raw_cfg: dict[str, Any],
    config_path: Path,
    *,
    samples_per_dataset: int,
    max_examples_per_label: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[str]]:
    action_horizon = resolve_action_horizon_from_config(raw_cfg)
    traj_repr = resolve_trajectory_representation_from_config(raw_cfg)
    metadata = build_metadata(raw_cfg, action_horizon, traj_repr)
    entries = list(raw_cfg.get("datasets") or [])
    rng = np.random.default_rng(seed)
    records_by_label: dict[int, list[dict[str, Any]]] = defaultdict(list)
    errors: list[str] = []

    for ds_idx, entry in enumerate(entries):
        if all(len(records_by_label[label]) >= max_examples_per_label for label in (0, 1, 2, 3)):
            break
        abs_path = resolve_dataset_path(str(entry["path"]), config_path=config_path)
        if not abs_path.exists():
            errors.append(f"missing dataset path: {abs_path}")
            continue
        ds_cfg = as_dataset_config(entry, str(abs_path))
        try:
            loader = LeRobotEpisodeLoader(abs_path)
            lengths = np.asarray(loader.episode_lengths, dtype=np.int64)
            type_cfg = _resolve_dataset_type_config(ds_cfg, metadata)
            item_metadata = _per_dataset_transform_metadata(ds_cfg, metadata)
            transforms = copy.deepcopy(type_cfg.stats_transforms)
            set_transform_metadata(transforms, item_metadata)
            extractor = copy.deepcopy(type_cfg.stats_extractor)
        except Exception as exc:
            errors.append(f"{entry.get('path')}: setup failed: {type(exc).__name__}: {exc}")
            continue

        pairs = sample_flat_steps(
            lengths,
            count=int(samples_per_dataset),
            rng=np.random.default_rng(seed + ds_idx * 1009),
            exhaustive=False,
            stride=1,
        )
        # Make STOP visible when the training iterator includes padded tails.
        tail_eps = rng.choice(np.arange(len(lengths)), size=min(32, len(lengths)), replace=False)
        pairs.extend((int(ep), int(lengths[ep] - 1)) for ep in tail_eps if int(lengths[ep]) > 0)

        by_ep: dict[int, list[int]] = defaultdict(list)
        for ep_idx, step_idx in pairs:
            by_ep[int(ep_idx)].append(int(step_idx))

        for ep_idx, steps in by_ep.items():
            if all(len(records_by_label[label]) >= max_examples_per_label for label in (0, 1, 2, 3)):
                break
            try:
                ep_data = loader.load_episode(ep_idx)
            except Exception as exc:
                errors.append(f"{entry.get('path')} ep={ep_idx}: load failed: {type(exc).__name__}: {exc}")
                continue
            try:
                for step_idx in steps:
                    if all(len(records_by_label[label]) >= max_examples_per_label for label in (0, 1, 2, 3)):
                        break
                    try:
                        next_idx = min(int(step_idx) + 1, int(ep_data.length) - 1)
                        raw_pair = np.asarray(ep_data.frames("observation.state", [int(step_idx), next_idx]), dtype=np.float64)
                        label = int(infer_discrete_action_from_pose_pair(raw_pair[0], raw_pair[1]))
                        if label not in (0, 1, 2, 3):
                            continue
                        if len(records_by_label[label]) >= max_examples_per_label:
                            continue

                        sample = extractor(ep_data, int(step_idx))
                        raw_window = np.asarray(sample["action"], dtype=np.float64)
                        for transform in transforms:
                            sample = transform(sample)
                        canonical_action = np.asarray(sample["action"], dtype=np.float32)
                        if canonical_action.ndim != 2 or canonical_action.shape[0] != int(action_horizon) or canonical_action.shape[1] < 4:
                            continue
                        raw_local = local_xyz_yaw_from_quat_poses(raw_window)
                        raw_dyaw = float(_norm_yaw_deg(local_xyz_yaw_from_quat_poses(raw_pair)[1, 3]))
                        records_by_label[label].append(
                            {
                                "kind": "actual",
                                "title": LABEL_NAMES[label],
                                "source": str(entry.get("path", abs_path)),
                                "dataset_index": int(ds_idx),
                                "episode_index": int(ep_data.episode_index),
                                "step_index": int(step_idx),
                                "raw_local": raw_local,
                                "canonical_action": canonical_action[:, :4],
                                "discrete_label": int(label),
                                "raw_move_m": float(np.linalg.norm(raw_pair[1, :3] - raw_pair[0, :3])),
                                "raw_dyaw_deg": raw_dyaw,
                            }
                        )
                    except Exception as exc:
                        if len(errors) < 20:
                            errors.append(
                                f"{entry.get('path')} ep={ep_idx} step={step_idx}: sample failed: {type(exc).__name__}: {exc}"
                            )
            finally:
                ep_data.close()

    ordered: list[dict[str, Any]] = []
    for label in (1, 3, 2, 0):
        ordered.extend(records_by_label.get(label, []))
    return ordered, errors


def plot_records(records: list[dict[str, Any]], out_png: Path, *, title: str, max_rows: int) -> None:
    rows = records[:max_rows]
    if not rows:
        return
    fig_h = max(4.0, 3.0 * len(rows))
    fig, axes = plt.subplots(len(rows), 3, figsize=(15.5, fig_h), squeeze=False)
    for i, record in enumerate(rows):
        if record.get("kind") == "actual":
            row_title = (
                f"{Path(str(record['source'])).name} | ep{record['episode_index']} step{record['step_index']} | "
                f"{LABEL_NAMES.get(int(record['discrete_label']))}"
            )
        else:
            row_title = f"{record['title']} | {LABEL_NAMES.get(int(record['discrete_label']))}"
        plot_example_row(axes[i], record, row_title=row_title, show_legend=(i == 0))
    fig.suptitle(title, y=0.995)
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def write_summary(path: Path, records: list[dict[str, Any]], errors: list[str], config_path: Path) -> None:
    payload = {
        "config": str(config_path),
        "records": [
            {
                "kind": r.get("kind"),
                "source": r.get("source"),
                "dataset_index": r.get("dataset_index"),
                "episode_index": r.get("episode_index"),
                "step_index": r.get("step_index"),
                "discrete_label": int(r.get("discrete_label", -100)),
                "discrete_label_name": LABEL_NAMES.get(int(r.get("discrete_label", -100))),
                "raw_move_m": float(r.get("raw_move_m", 0.0)),
                "raw_dyaw_deg": float(r.get("raw_dyaw_deg", 0.0)),
                "canonical_first_delta": np.asarray(r.get("canonical_action"))[0, :4].astype(float).tolist(),
                "canonical_path_len_m": float(np.linalg.norm(np.asarray(r.get("canonical_action"))[:, :2], axis=1).sum()),
            }
            for r in records
        ],
        "errors": errors[:20],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_readme(path: Path) -> None:
    text = """# First Discrete Action vs Canonical H16 Trajectory

Generated by `tools/data/plot_first_action_vs_canonical_trajectory.py`.

- `synthetic_boundary_cases.png`: controlled cases proving the mapping. The
  left panel is the raw first pose transition used by the discrete auxiliary
  head. The middle panel is the h16 continuous target produced by the same
  canonical trajectory transform used before training normalization.
- `actual_training_examples.png`: real windows sampled from the current training
  data config. Each row is one sample. The left panel proves the 0/1/2/3 label
  comes from raw `observation.state[t] -> observation.state[t+1]`; the middle
  panel shows the continuous h16 target for that same sample.
- `summary.json`: sample ids, raw first-step movement/yaw, and canonical first
  delta/path length.

Important limitation: if a window is pure rotation with zero future XY arc, the
canonical h16 trajectory is zero because the canonical target is spatial
arc-length based. The discrete head still receives the first-step turn label.
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="scripts/configs/data/enactive__upload_all_vln_ce+ovon__h16.yaml")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--samples-per-dataset", type=int, default=512)
    parser.add_argument("--max-examples-per-label", type=int, default=2)
    parser.add_argument("--max-rows", type=int, default=8)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    raw_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    from enactive.data.adapters import get_dataset_adapter

    if derive_data_kind(raw_cfg.get("datasets") or []) != "trajectory" or not all(
        get_dataset_adapter(entry.get("adapter")).execution == "sharded"
        for entry in raw_cfg.get("datasets", [])
    ):
        raise ValueError("This proof script requires sharded trajectory entries")
    action_horizon = resolve_action_horizon_from_config(raw_cfg)
    traj_repr = resolve_trajectory_representation_from_config(raw_cfg)
    if traj_repr != "relative":
        raise ValueError(f"canonical proof expects relative trajectory representation, got {traj_repr}")
    target_m = float(raw_cfg.get("traj_align_length_m") or 1.5)
    if target_m <= 0:
        raise ValueError("This proof expects positive traj_align_length_m so canonical h16 is active.")

    default_out = (
        REPO_ROOT
        / "outputs"
        / "data"
        / "analysis"
        / "first_action_vs_canonical"
        / _slug(config_path.stem)
    )
    out_dir = Path(args.output_dir).resolve() if args.output_dir else default_out
    out_dir.mkdir(parents=True, exist_ok=True)

    synthetic = synthetic_records(action_horizon, target_m)
    actual, errors = collect_actual_records(
        raw_cfg,
        config_path,
        samples_per_dataset=int(args.samples_per_dataset),
        max_examples_per_label=int(args.max_examples_per_label),
        seed=int(args.seed),
    )

    plot_records(
        synthetic,
        out_dir / "synthetic_boundary_cases.png",
        title="Synthetic proof: raw first-step discrete label vs canonical h16 target",
        max_rows=len(synthetic),
    )
    plot_records(
        actual,
        out_dir / "actual_training_examples.png",
        title="Actual training samples: raw first-step discrete label vs canonical h16 target",
        max_rows=int(args.max_rows),
    )
    write_summary(out_dir / "summary.json", synthetic + actual, errors, config_path)
    write_readme(out_dir / "README.md")

    counts = defaultdict(int)
    for r in actual:
        counts[int(r["discrete_label"])] += 1
    print(f"[done] output_dir={out_dir}")
    print("[done] synthetic_boundary_cases.png")
    print("[done] actual_training_examples.png")
    print("[done] actual label counts:", {LABEL_NAMES.get(k, k): int(v) for k, v in sorted(counts.items())})
    if errors:
        print(f"[warn] {len(errors)} collection warnings; see summary.json")


if __name__ == "__main__":
    main()
