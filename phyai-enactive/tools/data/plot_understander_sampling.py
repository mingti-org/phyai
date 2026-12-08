#!/usr/bin/env python3
"""Visualize understander frame sampling schedules on a trajectory.

This is a lightweight debugging tool for comparing the historical
frame-index Ebbinghaus schedule with geometry-aware arc-length Ebbinghaus.
It does not instantiate the full training pipeline; pass a CSV/JSON/NPY file
containing at least ``x,y`` and optionally ``z,yaw`` columns.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from enactive.core.common.understander_sampling import sample_understander_indices


def _load_states(path: Path) -> np.ndarray:
    if path.suffix == ".npy":
        arr = np.load(path)
    elif path.suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        arr = np.asarray(payload, dtype=np.float64)
    else:
        arr = np.loadtxt(path, delimiter=",", dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(f"Expected [T, >=2] states, got {arr.shape} from {path}")
    out = np.zeros((arr.shape[0], 4), dtype=np.float64)
    out[:, : min(4, arr.shape[1])] = arr[:, : min(4, arr.shape[1])]
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--states", required=True, help="CSV/JSON/NPY path with columns x,y[,z,yaw].")
    parser.add_argument("--output", default="outputs/data/analysis/understander_sampling.png")
    parser.add_argument("--num-frames", type=int, default=10)
    parser.add_argument("--current-index", type=int, default=-1)
    parser.add_argument("--k", type=float, default=3.0)
    args = parser.parse_args()

    states = _load_states(Path(args.states))
    current = args.current_index if args.current_index >= 0 else states.shape[0] - 1
    current = max(0, min(int(current), states.shape[0] - 1))
    frame_idx = sample_understander_indices(
        current_index=current,
        max_length=states.shape[0],
        states=states,
        config={"mode": "frame_ebbinghaus", "k": args.k},
        num_frames=args.num_frames,
    )
    arc_idx = sample_understander_indices(
        current_index=current,
        max_length=states.shape[0],
        states=states,
        config={"mode": "arc_ebbinghaus", "k": args.k},
        num_frames=args.num_frames,
    )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    xy = states[: current + 1, :2]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)
    for ax, title, idx, color in (
        (axes[0], "frame_ebbinghaus", frame_idx, "tab:blue"),
        (axes[1], "arc_ebbinghaus", arc_idx, "tab:orange"),
    ):
        ax.plot(xy[:, 0], xy[:, 1], color="0.75", linewidth=1.5, label="history path")
        ax.scatter(xy[idx, 0], xy[idx, 1], c=color, s=60, label="understander samples")
        for rank, i in enumerate(idx):
            ax.text(xy[i, 0], xy[i, 1], str(rank), fontsize=8)
        ax.scatter(xy[current, 0], xy[current, 1], c="red", marker="x", s=90, label="current")
        ax.set_title(title)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", fontsize=8)
    fig.savefig(out, dpi=160)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
