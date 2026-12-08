#!/usr/bin/env python3
"""Compare PI-FAST BPE assets on the same action distribution.

This is an offline diagnostic tool. It does not load a model and does not
modify checkpoints. It samples normalized action sequences from a data config
or .npy/.npz file, tokenizes each sequence with one or more PI-FAST BPE asset
directories, and reports compression/usage statistics.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from tools.action_tokenizer.train_pi_fast_action_bpe import (  # noqa: E402
    _iter_actions_from_array,
    _iter_actions_from_data_config,
)
from enactive.modeling.components.fast_tokenizer.pi_fast_tokenizer import PIFastTokenizer  # noqa: E402
from enactive.core.common.trajectory_ops import smooth_resample_xyz_yaw  # noqa: E402


def _stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(arr.max()),
    }


def _entropy(counter: Counter[int]) -> tuple[float, float]:
    total = sum(counter.values())
    if total <= 0:
        return 0.0, 0.0
    probs = np.asarray([v / total for v in counter.values()], dtype=np.float64)
    entropy = float(-(probs * np.log2(probs)).sum())
    max_entropy = math.log2(max(len(counter), 1))
    norm = entropy / max_entropy if max_entropy > 0 else 0.0
    return entropy, norm


def _yaw_range(actions: np.ndarray) -> float:
    if actions.shape[1] < 4:
        return 0.0
    yaw = actions[:, 3]
    return float(np.max(yaw) - np.min(yaw))


def _dy_range(actions: np.ndarray) -> float:
    if actions.shape[1] < 2:
        return 0.0
    y = actions[:, 1]
    return float(np.max(y) - np.min(y))


def _dy_final_abs(actions: np.ndarray) -> float:
    if actions.shape[1] < 2:
        return 0.0
    return float(abs(actions[-1, 1]))


def _sum_abs_dyaw(actions: np.ndarray) -> float:
    if actions.shape[1] < 4 or actions.shape[0] < 2:
        return 0.0
    return float(np.abs(np.diff(actions[:, 3])).sum())


def _tokenizer_label(spec: str, idx: int) -> tuple[str, str | None]:
    if "=" in spec:
        label, path = spec.split("=", 1)
        return label.strip() or f"tok{idx}", path.strip() or None
    return f"tok{idx}", spec.strip() or None


def _collect_actions(args: argparse.Namespace) -> tuple[list[np.ndarray], dict]:
    if args.fast_ce_parquet:
        return _collect_ce_parquet_actions(args)

    if args.data_config is not None:
        action_iter, metadata = _iter_actions_from_data_config(args)
        action_dim = int(metadata["action_dim"])
    else:
        if args.action_dim is None:
            raise ValueError("--action-dim is required with --actions-npy")
        action_dim = int(args.action_dim)
        action_iter = _iter_actions_from_array(
            args.actions_npy,
            action_dim=action_dim,
            num_samples=args.num_samples,
            seed=args.seed,
        )
        metadata = {
            "source": "actions_npy",
            "actions_npy": str(args.actions_npy),
            "action_dim": action_dim,
        }

    actions: list[np.ndarray] = []
    for arr in action_iter:
        arr = np.asarray(arr, dtype=np.float32)[:, :action_dim]
        actions.append(arr)
        if args.num_samples > 0 and len(actions) >= args.num_samples:
            break
    if not actions:
        raise RuntimeError("No action samples collected.")
    metadata.update({"num_eval_sequences": len(actions), "action_dim": action_dim})
    return actions, metadata


def _normalize_q99(actions: np.ndarray, stats: dict) -> np.ndarray:
    q01 = np.asarray(stats["q01"], dtype=np.float32)
    q99 = np.asarray(stats["q99"], dtype=np.float32)
    scale = q99 - q01 + 1e-8
    out = (actions - q01[None, :]) / scale[None, :] * 2.0 - 1.0
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def _relative_to_absolute_np(actions_delta: np.ndarray) -> np.ndarray:
    out = np.zeros((actions_delta.shape[0] + 1, 4), dtype=np.float64)
    cx = cy = cz = cyaw = 0.0
    for i, (dx, dy, dz, dyaw) in enumerate(actions_delta.astype(np.float64)):
        theta = math.radians(cyaw)
        cx += dx * math.cos(theta) - dy * math.sin(theta)
        cy += dx * math.sin(theta) + dy * math.cos(theta)
        cz += dz
        cyaw += dyaw
        out[i + 1] = [cx, cy, cz, cyaw]
    return out


def _absolute_to_relative_np(path: np.ndarray) -> np.ndarray:
    rel = []
    for i in range(path.shape[0] - 1):
        p0 = path[i]
        p1 = path[i + 1]
        dgx = p1[0] - p0[0]
        dgy = p1[1] - p0[1]
        dz = p1[2] - p0[2]
        dyaw = p1[3] - p0[3]
        if abs(float(dyaw)) < 0.1:
            dyaw = 0.0
            p1[3] = p0[3]
        theta = math.radians(float(p0[3]))
        ldx = dgx * math.cos(theta) + dgy * math.sin(theta)
        ldy = -dgx * math.sin(theta) + dgy * math.cos(theta)
        rel.append([ldx, ldy, dz, dyaw])
    return np.asarray(rel, dtype=np.float32)


def _resample_relative_window(raw_delta: np.ndarray, action_horizon: int) -> np.ndarray:
    """Approximate CE ActionInterpolateTransform for relative delta_pose."""
    path = _relative_to_absolute_np(raw_delta[:, :4])
    new_path = smooth_resample_xyz_yaw(path, target_num_points=action_horizon + 1)
    return _absolute_to_relative_np(new_path)


def _load_ce_delta_stats(dataset_paths: list[Path]) -> dict:
    q01s = []
    q99s = []
    for root in dataset_paths:
        p = root / "meta/post_transform_action_stats.json"
        payload = json.loads(p.read_text(encoding="utf-8"))
        stats = payload["action"]["delta_pose"]
        q01s.append(np.asarray(stats["q01"], dtype=np.float32))
        q99s.append(np.asarray(stats["q99"], dtype=np.float32))
    return {
        "q01": np.min(np.stack(q01s, axis=0), axis=0).tolist(),
        "q99": np.max(np.stack(q99s, axis=0), axis=0).tolist(),
    }


def _collect_ce_parquet_actions(args: argparse.Namespace) -> tuple[list[np.ndarray], dict]:
    if args.data_config is None:
        raise ValueError("--fast-ce-parquet requires --data-config")
    import yaml

    raw = yaml.safe_load(args.data_config.read_text(encoding="utf-8")) or {}
    action_horizon = int(args.action_horizon or raw.get("action_horizon", 16))
    key_action_horizon = int(raw.get("key_action_horizon", 8))
    dataset_paths = [Path(entry["path"]) for entry in raw.get("datasets", [])]
    if not dataset_paths:
        raise ValueError(f"No datasets in {args.data_config}")
    stats = _load_ce_delta_stats(dataset_paths)

    files: list[Path] = []
    for root in dataset_paths:
        files.extend(sorted((root / "data").glob("chunk-*/episode_*.parquet")))
    rng = random.Random(args.seed)
    if args.shuffle:
        rng.shuffle(files)

    actions: list[np.ndarray] = []
    for file_path in files:
        table = pq.read_table(file_path, columns=["action"])
        raw_actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)[:, :4]
        max_base = raw_actions.shape[0] - key_action_horizon - 1
        if max_base < key_action_horizon:
            continue
        base_indices = list(range(key_action_horizon, max_base + 1))
        if args.shuffle:
            rng.shuffle(base_indices)
        for base in base_indices:
            window = raw_actions[base : base + key_action_horizon + 1, :4]
            resampled = _resample_relative_window(window, action_horizon)
            normed = _normalize_q99(resampled, stats)
            actions.append(normed)
            if args.num_samples > 0 and len(actions) >= args.num_samples:
                break
        if args.num_samples > 0 and len(actions) >= args.num_samples:
            break
    if not actions:
        raise RuntimeError("No CE parquet action windows collected.")
    return actions, {
        "source": "fast_ce_parquet",
        "data_config": str(args.data_config),
        "dataset_paths": [str(p) for p in dataset_paths],
        "num_eval_sequences": len(actions),
        "action_dim": 4,
        "action_horizon": action_horizon,
        "key_action_horizon": key_action_horizon,
        "normalization": "post_transform_action_stats action.delta_pose q01/q99 min/max across datasets",
    }


def _evaluate_one(
    label: str,
    bpe_dir: str | None,
    actions: list[np.ndarray],
    *,
    action_dim: int,
    horizon: int,
    scale: float,
    min_token: int,
    vocab_size: int,
    yaw_heavy_threshold: float,
    dy_heavy_threshold: float,
    rare_top_fraction: float,
) -> dict:
    tokenizer = PIFastTokenizer(
        bpe_dir=bpe_dir,
        scale=scale,
        min_token=min_token,
        vocab_size=vocab_size,
        action_dim=action_dim,
        K_hist=horizon,
        H_fut=horizon,
    )

    lengths: list[int] = []
    yaw_heavy_lengths: list[int] = []
    dy_heavy_lengths: list[int] = []
    yaw_ranges: list[float] = []
    dy_ranges: list[float] = []
    dy_final_abs_values: list[float] = []
    sum_abs_dyaw_values: list[float] = []
    token_counter: Counter[int] = Counter()
    per_position_unique: list[Counter[int]] = []
    yaw_bin_lengths: dict[str, list[int]] = {
        "[0,0.5)": [],
        "[0.5,1.0)": [],
        "[1.0,1.5)": [],
        "[1.5,2.01]": [],
    }
    dy_bin_lengths: dict[str, list[int]] = {
        "[0,0.5)": [],
        "[0.5,1.0)": [],
        "[1.0,1.5)": [],
        "[1.5,2.01]": [],
    }

    def _bin_label(value: float) -> str:
        if value < 0.5:
            return "[0,0.5)"
        if value < 1.0:
            return "[0.5,1.0)"
        if value < 1.5:
            return "[1.0,1.5)"
        return "[1.5,2.01]"

    for arr in actions:
        codes = tokenizer.encode_future(torch.as_tensor(arr, dtype=torch.float32))
        lengths.append(len(codes))
        token_counter.update(codes)
        while len(per_position_unique) < len(codes):
            per_position_unique.append(Counter())
        for pos, code in enumerate(codes):
            per_position_unique[pos][code] += 1

        yaw_r = _yaw_range(arr)
        dy_r = _dy_range(arr)
        dy_final = _dy_final_abs(arr)
        sum_dyaw = _sum_abs_dyaw(arr)
        yaw_ranges.append(yaw_r)
        dy_ranges.append(dy_r)
        dy_final_abs_values.append(dy_final)
        sum_abs_dyaw_values.append(sum_dyaw)
        yaw_bin_lengths[_bin_label(yaw_r)].append(len(codes))
        dy_bin_lengths[_bin_label(dy_r)].append(len(codes))
        if yaw_r >= yaw_heavy_threshold or sum_dyaw >= yaw_heavy_threshold:
            yaw_heavy_lengths.append(len(codes))
        if dy_r >= dy_heavy_threshold or dy_final >= dy_heavy_threshold:
            dy_heavy_lengths.append(len(codes))

    total_tokens = sum(token_counter.values())
    entropy, norm_entropy = _entropy(token_counter)
    vocab_used = len(token_counter)
    sorted_counts = sorted(token_counter.values(), reverse=True)
    top_k = max(1, int(math.ceil(vocab_size * rare_top_fraction)))
    top_mass = sum(sorted_counts[:top_k]) / max(total_tokens, 1)
    rare_once = sum(1 for v in token_counter.values() if v == 1)
    rare_le_5 = sum(1 for v in token_counter.values() if v <= 5)
    rare_token_occ = sum(v for v in token_counter.values() if v <= 5)

    length_arr = np.asarray(lengths, dtype=np.float64)
    yaw_arr = np.asarray(yaw_ranges, dtype=np.float64)
    dy_arr = np.asarray(dy_ranges, dtype=np.float64)
    sum_dyaw_arr = np.asarray(sum_abs_dyaw_values, dtype=np.float64)

    corr_len_yaw = float(np.corrcoef(length_arr, yaw_arr)[0, 1]) if len(actions) > 1 else float("nan")
    corr_len_dy = float(np.corrcoef(length_arr, dy_arr)[0, 1]) if len(actions) > 1 else float("nan")
    corr_len_sum_dyaw = float(np.corrcoef(length_arr, sum_dyaw_arr)[0, 1]) if len(actions) > 1 else float("nan")

    return {
        "label": label,
        "bpe_dir": bpe_dir or "default_pi_assets",
        "num_sequences": len(actions),
        "token_length": _stats(lengths),
        "yaw_heavy_token_length": _stats(yaw_heavy_lengths),
        "dy_heavy_token_length": _stats(dy_heavy_lengths),
        "yaw_heavy_count": len(yaw_heavy_lengths),
        "dy_heavy_count": len(dy_heavy_lengths),
        "vocab_used": vocab_used,
        "total_tokens": int(total_tokens),
        "token_entropy_bits": entropy,
        "token_entropy_normalized": norm_entropy,
        "top_fraction": rare_top_fraction,
        "top_fraction_mass": float(top_mass),
        "rare_token_types_once": int(rare_once),
        "rare_token_types_le_5": int(rare_le_5),
        "rare_token_occurrence_fraction_le_5": float(rare_token_occ / max(total_tokens, 1)),
        "length_yaw_range_corr": corr_len_yaw,
        "length_dy_range_corr": corr_len_dy,
        "length_sum_abs_dyaw_corr": corr_len_sum_dyaw,
        "action_geometry": {
            "yaw_range": _stats(yaw_ranges),
            "dy_range": _stats(dy_ranges),
            "dy_final_abs": _stats(dy_final_abs_values),
            "sum_abs_dyaw": _stats(sum_abs_dyaw_values),
        },
        "geometry_token_length_bins": {
            "yaw_range": {label: _stats(vals) for label, vals in yaw_bin_lengths.items()},
            "dy_range": {label: _stats(vals) for label, vals in dy_bin_lengths.items()},
        },
        "position_vocab_used": [
            {"position": i, "vocab_used": len(c), "top_id": c.most_common(1)[0][0], "top_count": c.most_common(1)[0][1]}
            for i, c in enumerate(per_position_unique[:128])
        ],
    }


def _print_summary(results: list[dict]) -> None:
    print("\n## Tokenizer Comparison")
    print("| tokenizer | len mean | len p50 | len p95 | yaw-heavy mean | dy-heavy mean | vocab used | entropy norm | top5% mass | rare<=5 occ | len-yaw r | len-dy r |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in results:
        tl = r["token_length"]
        yh = r["yaw_heavy_token_length"]
        dh = r["dy_heavy_token_length"]
        print(
            f"| {r['label']} | {tl.get('mean', float('nan')):.2f} | {tl.get('p50', float('nan')):.1f} | "
            f"{tl.get('p95', float('nan')):.1f} | {yh.get('mean', float('nan')):.2f} | "
            f"{dh.get('mean', float('nan')):.2f} | {r['vocab_used']} | "
            f"{r['token_entropy_normalized']:.3f} | {r['top_fraction_mass']:.3f} | "
            f"{r['rare_token_occurrence_fraction_le_5']:.4f} | {r['length_yaw_range_corr']:.3f} | "
            f"{r['length_dy_range_corr']:.3f} |"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data-config", type=Path)
    source.add_argument("--actions-npy", type=Path)
    parser.add_argument(
        "--tokenizer",
        action="append",
        required=True,
        help="Tokenizer spec. Use label=/path/to/bpe_assets, or label= for Enactive's default VLN h16 assets.",
    )
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--dataset-backend", default="auto")
    parser.add_argument("--num-samples", type=int, default=50000)
    parser.add_argument("--action-dim", type=int, default=None)
    parser.add_argument("--action-horizon", type=int, default=None)
    parser.add_argument("--scale", type=float, default=10.0)
    parser.add_argument("--min-token", type=int, default=-354)
    parser.add_argument("--vocab-size", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shuffle", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--memory-size", type=int, default=4)
    parser.add_argument("--understander-memory-size", type=int, default=10)
    parser.add_argument("--memory-step", type=int, default=4)
    parser.add_argument("--goal-step", type=int, default=60)
    parser.add_argument("--include-history", action="store_true")
    parser.add_argument(
        "--fast-ce-parquet",
        action="store_true",
        help="Fast path for gr00t seg_ce: read parquet action columns directly, resample h16, q99-normalize.",
    )
    parser.add_argument("--yaw-heavy-threshold", type=float, default=0.20)
    parser.add_argument("--dy-heavy-threshold", type=float, default=0.10)
    parser.add_argument("--rare-top-fraction", type=float, default=0.05)
    args = parser.parse_args()

    actions, metadata = _collect_actions(args)
    action_dim = int(metadata["action_dim"])
    horizon = int(args.action_horizon or metadata.get("action_horizon") or actions[0].shape[0])
    metadata["action_horizon"] = horizon

    results = []
    for idx, spec in enumerate(args.tokenizer):
        label, path = _tokenizer_label(spec, idx)
        results.append(
            _evaluate_one(
                label,
                path,
                actions,
                action_dim=action_dim,
                horizon=horizon,
                scale=float(args.scale),
                min_token=int(args.min_token),
                vocab_size=int(args.vocab_size),
                yaw_heavy_threshold=float(args.yaw_heavy_threshold),
                dy_heavy_threshold=float(args.dy_heavy_threshold),
                rare_top_fraction=float(args.rare_top_fraction),
            )
        )

    report = {
        "metadata": metadata,
        "thresholds": {
            "yaw_heavy_threshold": float(args.yaw_heavy_threshold),
            "dy_heavy_threshold": float(args.dy_heavy_threshold),
            "rare_top_fraction": float(args.rare_top_fraction),
        },
        "results": results,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _print_summary(results)
    print(f"\n[saved] {args.output_json}")


if __name__ == "__main__":
    main()
