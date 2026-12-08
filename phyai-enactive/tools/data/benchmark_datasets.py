"""Benchmark: sharded execution vs map execution throughput comparison.

Usage:
    python tools/data/benchmark_datasets.py --data-path <dataset-root> [--steps N]
"""

from __future__ import annotations

import argparse
import time

import numpy as np

# ---------------------------------------------------------------------------
# map execution setup
# ---------------------------------------------------------------------------

def build_map_dataset(data_path: str, with_video: bool):
    from enactive.data.trajectory.map.dataset import (
        LeRobotSingleDataset,
        ModalityConfig,
    )
    from enactive.data.trajectory.map.embodiment_tags import EmbodimentTag

    configs: dict[str, ModalityConfig] = {
        "state": ModalityConfig(
            delta_indices=[0],
            modality_keys=["state.drone"],
        ),
        "action": ModalityConfig(
            delta_indices=list(range(9)),
            modality_keys=["action.state"],
        ),
        "language": ModalityConfig(
            delta_indices=[0],
            modality_keys=["annotation.human.action.task_description"],
        ),
    }

    if with_video:
        configs["video"] = ModalityConfig(
            delta_indices=[-7, -6, -5, -4, -3, -2, -1, 0],
            modality_keys=["video.front"],
        )

    ds = LeRobotSingleDataset(
        dataset_path=data_path,
        modality_configs=configs,
        embodiment_tag=EmbodimentTag.DRONE,
        video_backend="decord",
        transforms=None,
    )
    return ds


# ---------------------------------------------------------------------------
# sharded execution setup
# ---------------------------------------------------------------------------

def build_sharded_dataset(data_path: str, n_steps: int):
    """通过 factory 构建 MixtureDataset（与训练完全一致的 VLN_CE pipeline）。"""
    import enactive.data.trajectory.sharded.data_types  # noqa: F401  (trigger registration)
    from enactive.data.vla import normalize_dataset_config
    from enactive.data.trajectory.sharded import build_dataset

    config, _ = normalize_dataset_config(
        {
            "action_horizon": 16,
            "datasets": [{"adapter": "vln_ce_pose", "path": data_path}],
        },
        "auto",
    )
    return build_dataset(config)


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------

def benchmark_map_style(ds, n_steps: int, label: str) -> dict:
    """Benchmark MapStyle dataset (gr00t) with sequential access."""
    total = len(ds)
    indices = np.random.default_rng(42).permutation(total)[:n_steps]
    indices.sort()

    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"  {n_steps} steps, MapStyle sequential access")
    print(f"{'='*60}")

    t0 = time.time()
    for i, idx in enumerate(indices):
        sample = ds[int(idx)]
        if i == 0:
            print(f"  First sample keys: {list(sample.keys())}")
            for k, v in sample.items():
                if isinstance(v, np.ndarray):
                    print(f"    {k}: {v.shape} {v.dtype}")
                elif isinstance(v, list):
                    print(f"    {k}: list[{len(v)}]")
                elif isinstance(v, dict):
                    for sk, sv in v.items():
                        if isinstance(sv, np.ndarray):
                            print(f"    {sk}: {sv.shape} {sv.dtype}")
        if (i + 1) % 1000 == 0:
            elapsed = time.time() - t0
            print(f"  [{i+1}/{n_steps}] {(i+1)/elapsed:.0f} steps/s")

    elapsed = time.time() - t0
    rate = n_steps / elapsed
    print(f"\n  Result: {n_steps} steps in {elapsed:.2f}s → {rate:.0f} steps/s")
    return {"steps": n_steps, "elapsed": elapsed, "rate": rate}


def benchmark_iterable(ds, n_steps: int, label: str) -> dict:
    """Benchmark IterableDataset (enactive) with shard-based iteration."""
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"  {n_steps} steps, IterableDataset shard-based")
    print(f"{'='*60}")

    t0 = time.time()
    count = 0
    for sample in ds:
        if count == 0:
            print(f"  First sample keys: {list(sample.keys())}")
            for k, v in sample.items():
                if isinstance(v, np.ndarray):
                    print(f"    {k}: {v.shape} {v.dtype}")
                elif isinstance(v, list):
                    print(f"    {k}: list[{len(v)}]")
        count += 1
        if count % 1000 == 0:
            elapsed = time.time() - t0
            print(f"  [{count}/{n_steps}] {count/elapsed:.0f} steps/s")
        if count >= n_steps:
            break

    elapsed = time.time() - t0
    rate = count / elapsed
    print(f"\n  Result: {count} steps in {elapsed:.2f}s → {rate:.0f} steps/s")
    return {"steps": count, "elapsed": elapsed, "rate": rate}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", required=True, help="LeRobot VLN-CE dataset root")
    parser.add_argument("--steps", type=int, default=5000)
    args = parser.parse_args()

    n = args.steps

    print(f"\n*** Benchmark: {n} steps, full VLN_CE pipeline ***")
    print(f"    Data: {args.data_path}\n")

    # -- sharded execution (MixtureDataset, 完整 VLN_CE pipeline) --
    print("Building sharded execution (MixtureDataset via build_dataset)...")
    sharded_ds = build_sharded_dataset(data_path=args.data_path, n_steps=n)
    enactive_result = benchmark_iterable(
        sharded_ds, n, "enactive MixtureDataset (full VLN_CE pipeline)")

    # -- map execution (无 transform, 等价字段) --
    print("\nBuilding map execution...")
    map_ds = build_map_dataset(data_path=args.data_path, with_video=True)
    gr00t_result = benchmark_map_style(
        map_ds, n, "gr00t LeRobotSingleDataset (raw, with video)")

    # -- Summary --
    print(f"\n{'='*60}")
    print(f"  SUMMARY ({n} steps)")
    print(f"{'='*60}")
    print(f"  enactive MixtureDataset (full pipeline): {enactive_result['rate']:>6.0f} steps/s")
    print(f"  gr00t LeRobotSingleDataset (raw):     {gr00t_result['rate']:>6.0f} steps/s")
    speedup = enactive_result['rate'] / gr00t_result['rate']
    print(f"  Speedup:                              {speedup:>6.1f}x")
    print("\n  Note: enactive 包含完整 transform pipeline (视频解码+resize+jitter+")
    print("  crop+pose变换+插值+delta+归一化+collator), gr00t 仅含原始数据读取。")


if __name__ == "__main__":
    main()
