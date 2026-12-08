"""
分析训练数据集中 GT 轨迹长度分布（从 parquet 读 state，计算 8 步路径长度）。
运行: cd <repo> && uv run python tools/data/analyze_trajectory_length_distribution.py
"""

import os
import yaml
import glob
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_CONFIG_FILE = PROJECT_ROOT / "scripts" / "data_configs" / "gr00t__ce_r2r_rxr_scalevln__h32.yaml"

KEY_ACTION_HORIZON = 8
MEMORY_SIZE = 8


def load_dataset_configs(config_path):
    with open(config_path, "r") as f:
        raw = yaml.safe_load(f)
    return raw.get("datasets", [])


def analyze_dataset_from_parquet(dataset_path):
    """直接读 parquet，计算每个训练样本的轨迹长度。"""
    import pandas as pd

    data_dir = os.path.join(dataset_path, "data")
    if not os.path.exists(data_dir):
        print(f"  Data dir not found: {data_dir}", flush=True)
        return np.array([]), np.array([])

    parquet_files = sorted(glob.glob(os.path.join(data_dir, "chunk-*", "*.parquet")))
    print(f"  Found {len(parquet_files)} episodes", flush=True)

    all_path_lengths = []
    all_endpoint_distances = []

    for fi, pf in enumerate(parquet_files):
        if fi % 5000 == 0 and fi > 0:
            print(f"  Progress: {fi}/{len(parquet_files)} ({fi / len(parquet_files) * 100:.1f}%)", flush=True)

        try:
            df = pd.read_parquet(pf, columns=["observation.state"])
        except Exception:
            continue

        states = np.stack(df["observation.state"].values)  # (N, 4): x, y, z, yaw
        N = len(states)

        min_base = MEMORY_SIZE - 1
        max_base = N - KEY_ACTION_HORIZON

        if max_base < min_base:
            continue

        # 向量化：批量计算所有样本的轨迹长度
        for base_idx in range(min_base, max_base + 1):
            sample_xyz = states[base_idx: base_idx + KEY_ACTION_HORIZON + 1, :3]  # (9, 3)
            diffs = np.diff(sample_xyz, axis=0)  # (8, 3)
            step_lens = np.linalg.norm(diffs, axis=1)
            path_len = step_lens.sum()
            ep_dist = np.linalg.norm(sample_xyz[-1] - sample_xyz[0])
            all_path_lengths.append(path_len)
            all_endpoint_distances.append(ep_dist)

    return np.array(all_path_lengths), np.array(all_endpoint_distances)


def print_distribution_stats(lengths, name="Path Length"):
    if len(lengths) == 0:
        print(f"  {name}: No data", flush=True)
        return

    print(f"\n--- {name} Distribution ---", flush=True)
    print(f"  Count:   {len(lengths)}", flush=True)
    print(f"  Mean:    {np.mean(lengths):.4f} m", flush=True)
    print(f"  Median:  {np.median(lengths):.4f} m", flush=True)
    print(f"  Std:     {np.std(lengths):.4f} m", flush=True)
    print(f"  Min:     {np.min(lengths):.4f} m", flush=True)
    print(f"  Max:     {np.max(lengths):.4f} m", flush=True)

    percentiles = [5, 10, 25, 50, 75, 90, 95]
    pct_values = np.percentile(lengths, percentiles)
    print("  Percentiles:", flush=True)
    for p, v in zip(percentiles, pct_values):
        print(f"    P{p:2d}: {v:.4f} m", flush=True)

    bins = [0, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, float("inf")]
    bin_labels = ["<0.25m", "0.25-0.5m", "0.5-1.0m", "1.0-2.0m", "2.0-3.0m", "3.0-5.0m", ">5.0m"]

    print("\n  Length Bins:", flush=True)
    total = len(lengths)
    cumulative = 0
    for i in range(len(bin_labels)):
        count = np.sum((lengths >= bins[i]) & (lengths < bins[i + 1]))
        pct = count / total * 100
        cumulative += count
        cum_pct = cumulative / total * 100
        bar = "#" * int(pct / 2)
        print(f"    {bin_labels[i]:>12s}: {count:6d} ({pct:5.1f}%) cum={cum_pct:5.1f}%  {bar}", flush=True)


def save_histogram(all_lengths, per_dataset_lengths, output_path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available, skipping.", flush=True)
        return

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    ax = axes[0, 0]
    ax.hist(all_lengths, bins=100, edgecolor="black", alpha=0.7, color="steelblue")
    ax.set_title(f"Overall GT Trajectory Path Length (N={len(all_lengths)})")
    ax.set_xlabel("Path Length (m)")
    ax.set_ylabel("Count")
    ax.axvline(x=0.5, color="red", linestyle="--", label="0.5m")
    ax.axvline(x=np.median(all_lengths), color="orange", linestyle="--", label=f"Median={np.median(all_lengths):.2f}m")
    ax.legend()

    ax = axes[0, 1]
    short_mask = all_lengths < 2.0
    if short_mask.sum() > 0:
        ax.hist(all_lengths[short_mask], bins=80, edgecolor="black", alpha=0.7, color="coral")
    ax.set_title(f"Short-Range Detail (<2m, N={short_mask.sum()})")
    ax.set_xlabel("Path Length (m)")
    ax.set_ylabel("Count")
    for th in [0.25, 0.5, 1.0]:
        ax.axvline(x=th, color="red", linestyle="--", alpha=0.6, label=f"{th}m")
    ax.legend()

    ax = axes[1, 0]
    for name, lengths in per_dataset_lengths.items():
        ax.hist(lengths, bins=80, alpha=0.5, label=f"{name} (N={len(lengths)})")
    ax.set_title("Per-Dataset Path Length Distribution")
    ax.set_xlabel("Path Length (m)")
    ax.set_ylabel("Count")
    ax.legend(fontsize=7)

    ax = axes[1, 1]
    sorted_lengths = np.sort(all_lengths)
    cdf = np.arange(1, len(sorted_lengths) + 1) / len(sorted_lengths)
    ax.plot(sorted_lengths, cdf, color="steelblue", linewidth=2)
    ax.set_title("CDF")
    ax.set_xlabel("Path Length (m)")
    ax.set_ylabel("Cumulative Proportion")
    ax.axhline(y=0.5, color="gray", linestyle=":", alpha=0.5)
    for th, c in [(0.5, "red"), (1.0, "orange")]:
        ax.axvline(x=th, color=c, linestyle="--", alpha=0.5, label=f"{th}m")
    ax.set_xlim(0, min(np.percentile(all_lengths, 99), 10))
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"\nHistogram saved to: {output_path}", flush=True)
    plt.close()


def main():
    print("=" * 60, flush=True)
    print("GT Trajectory Length Distribution Analysis", flush=True)
    print(f"Config: {DATASET_CONFIG_FILE}", flush=True)
    print(f"KEY_ACTION_HORIZON={KEY_ACTION_HORIZON}, MEMORY_SIZE={MEMORY_SIZE}", flush=True)
    print("=" * 60, flush=True)

    dataset_list = load_dataset_configs(DATASET_CONFIG_FILE)
    print(f"Found {len(dataset_list)} datasets", flush=True)

    combined_path = []
    combined_ep = []
    per_dataset = {}

    for item in dataset_list:
        d_path = item["path"]
        if not os.path.isabs(d_path):
            d_path = os.path.join(PROJECT_ROOT, d_path)

        if not os.path.exists(d_path):
            print(f"\nWARNING: not found: {d_path}", flush=True)
            continue

        name = os.path.basename(d_path)
        print(f"\n{'=' * 60}", flush=True)
        print(f"Dataset: {name}", flush=True)
        print(f"{'=' * 60}", flush=True)

        path_lengths, ep_distances = analyze_dataset_from_parquet(d_path)
        per_dataset[name] = path_lengths

        print_distribution_stats(path_lengths, name=f"{name} Path Length")
        print_distribution_stats(ep_distances, name=f"{name} Endpoint Distance")

        combined_path.append(path_lengths)
        combined_ep.append(ep_distances)

    if combined_path:
        all_path = np.concatenate(combined_path)
        all_ep = np.concatenate(combined_ep)

        print(f"\n{'=' * 60}", flush=True)
        print("OVERALL SUMMARY", flush=True)
        print(f"{'=' * 60}", flush=True)

        print_distribution_stats(all_path, name="Overall Path Length")
        print_distribution_stats(all_ep, name="Overall Endpoint Distance")

        total = len(all_path)
        s025 = (all_path < 0.25).sum()
        s050 = (all_path < 0.50).sum()
        s100 = (all_path < 1.00).sum()

        print("\n--- Short-Range Analysis ---", flush=True)
        print(f"  < 0.25m: {s025:7d} / {total} ({s025 / total * 100:.2f}%)", flush=True)
        print(f"  < 0.50m: {s050:7d} / {total} ({s050 / total * 100:.2f}%)", flush=True)
        print(f"  < 1.00m: {s100:7d} / {total} ({s100 / total * 100:.2f}%)", flush=True)

        if s050 / total < 0.1:
            print(f"\n  WARNING: 短程样本 (<0.5m) 占比仅 {s050 / total * 100:.1f}%!", flush=True)
            print("  建议: WeightedRandomSampler 过采样 / rel_loss_small_action_boost", flush=True)
        elif s050 / total < 0.2:
            print(f"\n  短程样本 (<0.5m) 占比 {s050 / total * 100:.1f}%，偏低。", flush=True)
        else:
            print(f"\n  短程样本 (<0.5m) 占比 {s050 / total * 100:.1f}%，分布均衡。", flush=True)

        out = PROJECT_ROOT / "outputs" / "data" / "analysis" / "analyze_trajectory_length_distribution"
        out.mkdir(parents=True, exist_ok=True)
        save_histogram(all_path, per_dataset, out / "trajectory_length_distribution.png")

        np.savez(
            out / "trajectory_length_data.npz",
            all_path_lengths=all_path,
            all_endpoint_distances=all_ep,
            **{f"path_lengths_{k}": v for k, v in per_dataset.items()},
        )
        print(f"Data saved to: {out / 'trajectory_length_data.npz'}", flush=True)


if __name__ == "__main__":
    main()
