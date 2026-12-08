#!/usr/bin/env python3

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from enactive.data.trajectory.map.dataset import LeRobotSingleDataset
from enactive.data.trajectory.map.embodiment_tags import EmbodimentTag
from enactive.data.trajectory.map.transform.base import ComposedModalityTransform
from enactive.data.trajectory.map.data_configs.enactive_ce_data_config import ActionInterpolateTransform, EnactiveCEDataConfig

REPO_ROOT = Path(__file__).resolve().parents[2]


class LinearYawActionInterpolateTransform(ActionInterpolateTransform):
    @staticmethod
    def _smooth_resample_trajectory(global_path: torch.Tensor, target_num_points: int) -> torch.Tensor:
        pts = global_path.detach().cpu().numpy().astype(np.float64)
        n_points = pts.shape[0]

        if n_points <= 1:
            return global_path[:1].expand(target_num_points, -1).clone()

        steps = np.diff(pts[:, :3], axis=0)
        steps_sq = (steps ** 2).sum(axis=1)
        move_mask = steps_sq > 1e-6
        filtered_xyz = np.concatenate([pts[:1, :3], pts[1:, :3][move_mask]], axis=0)

        if len(filtered_xyz) < 2:
            t_orig = np.linspace(0, 1, n_points)
            t_target = np.linspace(0, 1, target_num_points)
            yaw_out = np.interp(t_target, t_orig, pts[:, 3])
            xyz_out = np.tile(pts[0, :3], (target_num_points, 1))
            resampled = np.column_stack([xyz_out, yaw_out])
            return torch.from_numpy(resampled).to(dtype=global_path.dtype, device=global_path.device)

        diff_f = np.diff(filtered_xyz, axis=0)
        seg_lens = np.sqrt((diff_f ** 2).sum(axis=1))
        cum_dist = np.concatenate([[0.0], np.cumsum(seg_lens)])
        total_dist = cum_dist[-1]

        if total_dist < 1e-8:
            t_orig = np.linspace(0, 1, n_points)
            t_target = np.linspace(0, 1, target_num_points)
            yaw_out = np.interp(t_target, t_orig, pts[:, 3])
            xyz_out = np.tile(pts[0, :3], (target_num_points, 1))
            resampled = np.column_stack([xyz_out, yaw_out])
            return torch.from_numpy(resampled).to(dtype=global_path.dtype, device=global_path.device)

        if len(filtered_xyz) > 3:
            from scipy.interpolate import CubicSpline

            cs = [CubicSpline(cum_dist, filtered_xyz[:, d]) for d in range(3)]
            dense_dists = np.linspace(0, total_dist, max(50, len(filtered_xyz) * 2))
            smooth_xyz = np.column_stack([c(dense_dists) for c in cs])
            smooth_diff = np.diff(smooth_xyz, axis=0)
            smooth_seg = np.sqrt((smooth_diff ** 2).sum(axis=1))
            smooth_cum = np.concatenate([[0.0], np.cumsum(smooth_seg)])
        else:
            smooth_xyz = filtered_xyz
            smooth_cum = cum_dist

        smooth_total = smooth_cum[-1]
        target_dists = np.linspace(0, smooth_total, target_num_points)
        xyz_resampled = np.zeros((target_num_points, 3))

        for idx, target_dist in enumerate(target_dists):
            if target_dist >= smooth_cum[-1]:
                xyz_resampled[idx] = smooth_xyz[-1]
                continue
            seg_idx = np.searchsorted(smooth_cum, target_dist, side="right") - 1
            seg_start = smooth_cum[seg_idx]
            seg_end = smooth_cum[seg_idx + 1]
            t = (target_dist - seg_start) / (seg_end - seg_start)
            xyz_resampled[idx] = smooth_xyz[seg_idx] + t * (smooth_xyz[seg_idx + 1] - smooth_xyz[seg_idx])

        t_orig = np.linspace(0, 1, n_points)
        t_target = np.linspace(0, 1, target_num_points)
        yaw_resampled = np.interp(t_target, t_orig, pts[:, 3])

        resampled = np.column_stack([xyz_resampled, yaw_resampled])
        return torch.from_numpy(resampled).to(dtype=global_path.dtype, device=global_path.device)


def _build_action_only_dataset(dataset_path: str, use_linear: bool) -> LeRobotSingleDataset:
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
    transform_cls = LinearYawActionInterpolateTransform if use_linear else ActionInterpolateTransform
    transforms = ComposedModalityTransform(
        transforms=[
            transform_cls(
                apply_to=action_cfg["action"].modality_keys,
                action_horizon=cfg.action_horizon,
                hist_action_horizon=cfg.key_action_horizon,
                use_absolute_trajectory=False,
            )
        ]
    )
    return LeRobotSingleDataset(
        dataset_path=dataset_path,
        modality_configs=action_cfg,
        embodiment_tag=EmbodimentTag.DRONE,
        video_backend="decord",
        transforms=transforms,
    )


def _format_top(counter_values, topk=16):
    return ", ".join(f"{value}:{count}" for value, count in counter_values[:topk])


def main():
    parser = argparse.ArgumentParser(description="Compare GT delta_yaw distribution under linear vs PCHIP yaw interpolation.")
    parser.add_argument("--dataset-path", default=str(REPO_ROOT / "datasets/InternData-N1/exp/VLN-CE-r2r"))
    parser.add_argument(
        "--sample-dir",
        default=str(REPO_ROOT / "outputs/eval/pchip_compare_20260423_190733/VLN-CE-r2r_checkpoint-14000_full_cot_hist_act_rel_e2e_4step_pi_fast"),
        help="Directory containing sample_*.png files used to derive the fixed sample indices.",
    )
    args = parser.parse_args()

    sample_dir = Path(args.sample_dir)
    indices = sorted(int(path.stem.split("_")[1]) for path in sample_dir.glob("sample_*.png"))
    if not indices:
        raise FileNotFoundError(f"No sample_*.png files found in {sample_dir}")

    torch.manual_seed(0)
    linear_ds = _build_action_only_dataset(args.dataset_path, use_linear=True)
    pchip_ds = _build_action_only_dataset(args.dataset_path, use_linear=False)

    linear_abs = []
    pchip_abs = []
    linear_nonzero = []
    pchip_nonzero = []
    linear_max = []
    pchip_max = []
    per_sample = []

    for index in indices:
        linear = np.asarray(linear_ds[index]["action.delta_pose"][:-1, :4])
        pchip = np.asarray(pchip_ds[index]["action.delta_pose"][:-1, :4])

        linear_yaw = linear[:, 3]
        pchip_yaw = pchip[:, 3]

        linear_abs.extend(np.abs(linear_yaw).tolist())
        pchip_abs.extend(np.abs(pchip_yaw).tolist())
        linear_nonzero.extend(np.abs(linear_yaw[np.abs(linear_yaw) > 1e-6]).tolist())
        pchip_nonzero.extend(np.abs(pchip_yaw[np.abs(pchip_yaw) > 1e-6]).tolist())

        linear_peak = float(np.max(np.abs(linear_yaw)))
        pchip_peak = float(np.max(np.abs(pchip_yaw)))
        linear_max.append(linear_peak)
        pchip_max.append(pchip_peak)
        per_sample.append((index, linear_peak, pchip_peak))

    def _summary(values, peaks):
        arr = np.array(values)
        peak_arr = np.array(peaks)
        return {
            "mean_abs": float(arr.mean()),
            "median_abs": float(np.median(arr)),
            "q90_abs": float(np.quantile(arr, 0.90)),
            "q95_abs": float(np.quantile(arr, 0.95)),
            "q99_abs": float(np.quantile(arr, 0.99)),
            "max_abs": float(arr.max()),
            "peak_mean": float(peak_arr.mean()),
            "peak_median": float(np.median(peak_arr)),
            "peak_max": float(peak_arr.max()),
        }

    linear_summary = _summary(linear_abs, linear_max)
    pchip_summary = _summary(pchip_abs, pchip_max)
    linear_counter = Counter(np.round(linear_nonzero, 3))
    pchip_counter = Counter(np.round(pchip_nonzero, 3))

    larger_peaks = [row for row in per_sample if row[2] > row[1] + 1e-6]
    smaller_peaks = [row for row in per_sample if row[2] < row[1] - 1e-6]

    print(f"Sample dir: {sample_dir}")
    print(f"Dataset:    {args.dataset_path}")
    print(f"Samples:    {len(indices)}")
    print()
    print("| Metric | Linear yaw interp | PCHIP yaw interp |")
    print("|---|---:|---:|")
    print(f"| Mean |delta_yaw| | {linear_summary['mean_abs']:.4f}° | {pchip_summary['mean_abs']:.4f}° |")
    print(f"| Median |delta_yaw| | {linear_summary['median_abs']:.4f}° | {pchip_summary['median_abs']:.4f}° |")
    print(f"| q90 / q95 / q99 |delta_yaw| | {linear_summary['q90_abs']:.4f} / {linear_summary['q95_abs']:.4f} / {linear_summary['q99_abs']:.4f}° | {pchip_summary['q90_abs']:.4f} / {pchip_summary['q95_abs']:.4f} / {pchip_summary['q99_abs']:.4f}° |")
    print(f"| Max |delta_yaw| | {linear_summary['max_abs']:.4f}° | {pchip_summary['max_abs']:.4f}° |")
    print(f"| Per-sample peak |delta_yaw| (mean / median / max) | {linear_summary['peak_mean']:.4f} / {linear_summary['peak_median']:.4f} / {linear_summary['peak_max']:.4f}° | {pchip_summary['peak_mean']:.4f} / {pchip_summary['peak_median']:.4f} / {pchip_summary['peak_max']:.4f}° |")
    print()
    print("## Bin Counts")
    print()
    print("| Bin | Linear | PCHIP |")
    print("|---|---:|---:|")
    for lo, hi in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 8), (8, 999)]:
        linear_count = int(((np.array(linear_abs) >= lo) & (np.array(linear_abs) < hi)).sum())
        pchip_count = int(((np.array(pchip_abs) >= lo) & (np.array(pchip_abs) < hi)).sum())
        print(f"| [{lo}, {hi}) | {linear_count} | {pchip_count} |")
    print()
    print("## Rounded Non-Zero |delta_yaw| Modes")
    print()
    print(f"- Linear: {_format_top(linear_counter.most_common(16))}")
    print(f"- PCHIP:  {_format_top(pchip_counter.most_common(16))}")
    print()
    print(f"- PCHIP larger per-sample peak count: {len(larger_peaks)}/{len(indices)}")
    print(f"- PCHIP smaller per-sample peak count: {len(smaller_peaks)}/{len(indices)}")
    if larger_peaks:
        top_larger = sorted(larger_peaks, key=lambda row: row[2] - row[1], reverse=True)[:10]
        print("- Top peak increases:")
        for sample_id, linear_peak, pchip_peak in top_larger:
            print(f"  - {sample_id}: {linear_peak:.4f}° -> {pchip_peak:.4f}° (Δ={pchip_peak - linear_peak:.4f}°)")


if __name__ == "__main__":
    main()
