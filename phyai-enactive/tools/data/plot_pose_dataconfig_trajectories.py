#!/usr/bin/env python3
"""Plot GT trajectories (history + future) for pose datasets in a data config.

For each dataset the tool:
    1. Reads ``traj_align_length_m`` from the top-level config and desugars it
       via :func:`enactive.data.common.canonical.canonical_action_config_from_traj_align`
       — exactly the conversion training does.
    2. Calls :func:`enactive.data.trajectory.sharded.factory._resolve_dataset_type_config`
       to pick the right HABITAT/CONTINUOUS pose-only pipeline (with canonical
       arc-length resampling when alignment is on).
    3. Iterates the dataset's stats extractor + geometry transforms (no video /
       no normalize) to recover canonical ``action`` (future) and
       ``past_action`` (history) in raw meters.
    4. Reconstructs absolute xy paths via :func:`relative_action_to_trajectory`
       and renders one panel per dataset into one overview PNG.

Usage::

    uv run python tools/data/plot_pose_dataconfig_trajectories.py \
        --config scripts/configs/data/enactive__upload_all_pose_canonical_plus_unreal_4cam__h16.yaml \
        --output-dir outputs/data/pose_dataconfig_plots \
        --probe 12 \
        --columns 16
"""

from __future__ import annotations

import argparse
import os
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

from enactive.data.common.canonical import canonical_action_config_from_traj_align
from enactive.data.vla import derive_data_kind
from enactive.data.trajectory.sharded.dataset import ShardedEpisodeDataset
from enactive.data.trajectory.sharded.episode_loader import LeRobotEpisodeLoader
from enactive.data.trajectory.sharded.factory import (
    DatasetConfig,
    MixtureConfig,
    _resolve_dataset_type_config,
    load_config,
)
from enactive.data.trajectory.sharded.step_extractor import FieldExtractor
from enactive.core.geometry.action import relative_action_to_trajectory


POSE_FIELDS = {"state", "action", "past_action"}
GEOM_TRANSFORMS = {
    "RelativePoseTransform",
    "PoseConversionTransform",
    "CanonicalSpatialTrajectoryTransform",
    "TrajectoryInterpolateTransform",
    "TrajectoryRepresentationTransform",
}


def _category(path: str) -> str:
    p = _display_path(path)
    if "DataEngine" in p:
        return "DataEngine"
    if "goat-bench" in p:
        return "goat-bench"
    if "habitat-web" in p:
        return "habitat-web"
    if "VLN-CE" in p:
        return "VLN-CE"
    return "others"


def _label(path: str) -> str:
    p = _display_path(path).rstrip("/")
    return p.replace("lerobot_dataset_", "").replace("/VLN-CE-", "/").replace("-rot90-session", "")


def _display_path(path: str) -> str:
    p = path
    for dataset_root in ("./datasets/upload/", "datasets/upload/", "./datasets/", "datasets/"):
        if p.startswith(dataset_root):
            return p[len(dataset_root):]
    return p


def _safe_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in value).strip("_") or "plot"


def _arc(action: np.ndarray) -> float:
    a = np.asarray(action, np.float64)
    if a.ndim != 2 or a.shape[1] < 2:
        return 0.0
    return float(np.sum(np.hypot(a[:, 0], a[:, 1])))


def _build_pose_ds(ds_cfg: DatasetConfig, meta: dict) -> ShardedEpisodeDataset:
    """Use the resolved type config's own stats extractor + geometry transforms."""
    type_cfg = _resolve_dataset_type_config(ds_cfg, meta)
    fields = [f for f in type_cfg.train_extractor.fields if f.name in POSE_FIELDS]
    geom = [t for t in type_cfg.train_transforms if type(t).__name__ in GEOM_TRANSFORMS]
    return ShardedEpisodeDataset(
        loader=LeRobotEpisodeLoader(ds_cfg.path),
        step_extractor=FieldExtractor(fields),
        embodiment_id=type_cfg.embodiment_id,
        transforms=geom,
        shard_size=256,
        shuffle=True,
        seed=1,
        transform_metadata=meta,
    )


def _draw(ax, fa: np.ndarray, pa: np.ndarray, label: str, category: str) -> None:
    far, par = _arc(fa), _arc(pa)
    base = np.zeros(4)
    fut = relative_action_to_trajectory(base, np.asarray(fa, np.float64), degree=True)
    fut_xy = np.vstack([base, fut])
    hist = relative_action_to_trajectory(base, (-np.asarray(pa, np.float64)[::-1]).copy(), degree=True)[::-1]
    hist_xy = np.vstack([hist, base])
    ax.plot(hist_xy[:, 0], hist_xy[:, 1], "-", color="hotpink", lw=1.3, marker="D", ms=2, alpha=0.7)
    ax.plot(fut_xy[:, 0], fut_xy[:, 1], "r--", lw=1.5, marker="s", ms=2.5)
    ax.plot(0, 0, "go", ms=5, zorder=6)
    ax.plot(fut[-1, 0], fut[-1, 1], "k*", ms=7)
    ax.set_title(f"{category}: {label}\nf={far:.2f} h={par:.2f}", fontsize=5.5)
    ax.axis("equal")
    ax.grid(True, alpha=0.25)
    ax.tick_params(labelsize=5)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="enactive training data config (yaml).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/data/pose_dataconfig_plots"),
        help="Directory to write <config>__h<horizon>__overview.png into.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional explicit output PNG path. Overrides --output-dir.",
    )
    parser.add_argument(
        "--probe",
        type=int,
        default=12,
        help="Number of samples to draw per dataset; the median-arc one is plotted.",
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        default=None,
        help="Restrict to these categories (e.g. goat-bench habitat-web VLN-CE others).",
    )
    parser.add_argument(
        "--columns",
        type=int,
        default=16,
        help="Number of subplot columns in the single overview image.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    raw_cfg: dict[str, Any] = yaml.safe_load(args.config.read_text()) or {}
    cfg: MixtureConfig = load_config(args.config)
    action_horizon = int(raw_cfg.get("action_horizon", 16))
    trajectory_representation = str(raw_cfg.get("trajectory_representation", "step_delta"))
    global_align = cfg.traj_align_length_m
    global_canon = canonical_action_config_from_traj_align(global_align)
    config_name = _safe_name(args.config.stem)
    from enactive.data.adapters import get_dataset_adapter

    if derive_data_kind(raw_cfg.get("datasets") or []) != "trajectory" or not all(
        get_dataset_adapter(entry.get("adapter")).execution == "sharded"
        for entry in raw_cfg.get("datasets", [])
    ):
        raise ValueError("Only sharded trajectory data configs are supported")

    category_filter = set(args.categories or [])
    items: list[tuple[str, DatasetConfig]] = []
    for d in cfg.datasets:
        cat = _category(d.path)
        if category_filter and cat not in category_filter:
            continue
        items.append((cat, d))
    if args.categories:
        items.sort(key=lambda item: (item[0], _label(item[1].path)))
    if not items:
        raise ValueError("No datasets matched the requested categories.")

    n = len(items)
    ncol = max(1, min(int(args.columns), n))
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(1.75 * ncol, 1.9 * nrow), squeeze=False)
    flat = axes.reshape(-1)

    ok = 0
    ok_by_cat: dict[str, int] = {}
    total_by_cat: dict[str, int] = {}
    for cat, _ in items:
        total_by_cat[cat] = total_by_cat.get(cat, 0) + 1

    for ax, (cat, d) in zip(flat, items):
        try:
            ds_cfg = DatasetConfig(
                path=d.path,
                adapter=d.adapter,
                dataset_type=d.dataset_type,
                norm_stats_path=d.norm_stats_path,
                key_action_horizon=d.key_action_horizon,
                traj_align_length_m=d.traj_align_length_m,
                default_instruction=d.default_instruction,
            )
            meta: dict = {
                "trajectory_representation": trajectory_representation,
                "action_horizon": action_horizon,
            }
            if isinstance(global_canon, dict):
                meta["canonical_action"] = dict(global_canon)
            ds = _build_pose_ds(ds_cfg, meta)
            samples: list[tuple[float, np.ndarray, np.ndarray]] = []
            for i, step in enumerate(ds):
                samples.append(
                    (
                        _arc(step["action"]),
                        np.asarray(step["action"], np.float64),
                        np.asarray(step["past_action"], np.float64),
                    )
                )
                if i + 1 >= args.probe:
                    break
            samples.sort(key=lambda t: t[0])
            m = samples[len(samples) // 2]
            _draw(ax, m[1], m[2], _label(d.path), cat)
            ok += 1
            ok_by_cat[cat] = ok_by_cat.get(cat, 0) + 1
        except Exception as exc:  # pragma: no cover - per-dataset robustness
            ax.text(
                0.5,
                0.5,
                f"{cat}: {_label(d.path)}\nERR {type(exc).__name__}",
                ha="center",
                va="center",
                fontsize=5,
                transform=ax.transAxes,
            )
            ax.set_axis_off()
    for ax in flat[n:]:
        ax.set_axis_off()

    cat_summary = ", ".join(f"{cat} {ok_by_cat.get(cat, 0)}/{total}" for cat, total in sorted(total_by_cat.items()))
    fig.suptitle(
        f"H{action_horizon} GT history(pink)+future(red) overview | "
        f"config={args.config.name} | traj_align_length_m={global_align} | {cat_summary}",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    out = args.output or args.output_dir / f"{config_name}__h{action_horizon}__overview.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[overview] {ok}/{n} ok -> {out}", flush=True)


if __name__ == "__main__":
    main()
