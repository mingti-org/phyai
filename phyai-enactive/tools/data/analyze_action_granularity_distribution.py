#!/usr/bin/env python3
"""Compare action granularity and PI-FAST/BPE fit across VLA data configs.

This diagnostic is meant for questions like:

* Does a new dataset use the same per-step action scale as the dataset that a
  BPE action tokenizer was trained on?
* Does an existing PI-FAST/BPE tokenizer reconstruct the new action
  distribution with similar error?

It samples model-space normalized h16 actions, so the reported values describe
the distribution that the action tokenizer/model actually sees.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from tools.action_tokenizer.train_pi_fast_action_bpe import (  # noqa: E402
    _load_ce_delta_stats,
    _iter_actions_from_data_config,
    _iter_actions_from_fast_ce_parquet,
    _normalize_q99,
)
from enactive.modeling.components.fast_tokenizer.pi_fast_tokenizer import PIFastTokenizer  # noqa: E402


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


def _entropy(counter: Counter[int]) -> tuple[float, float]:
    total = sum(counter.values())
    if total <= 0:
        return 0.0, 0.0
    probs = np.asarray([v / total for v in counter.values()], dtype=np.float64)
    entropy = float(-(probs * np.log2(probs)).sum())
    max_entropy = math.log2(max(len(counter), 1))
    return entropy, entropy / max_entropy if max_entropy > 0 else 0.0


def _integrate_xy_yaw(actions: np.ndarray) -> tuple[float, float, float]:
    """Return path_xy, endpoint_xy, total_abs_yaw in normalized action space."""
    x = y = yaw = 0.0
    path = 0.0
    total_abs_yaw = 0.0
    for row in actions[:, :4].astype(np.float64):
        dx, dy, _dz, dyaw = row
        theta = math.radians(yaw)
        gx = dx * math.cos(theta) - dy * math.sin(theta)
        gy = dx * math.sin(theta) + dy * math.cos(theta)
        x += gx
        y += gy
        yaw += dyaw
        path += math.hypot(gx, gy)
        total_abs_yaw += abs(float(dyaw))
    return float(path), float(math.hypot(x, y)), float(total_abs_yaw)


def _collect(args: argparse.Namespace, source: str) -> tuple[list[np.ndarray], dict]:
    if source == "seg_ce":
        action_iter, meta = _iter_actions_from_fast_ce_parquet(args)
    elif source == "minti":
        if getattr(args, "fast_dense_parquet", True):
            action_iter, meta = _iter_minti_dense_parquet(args)
        else:
            action_iter, meta = _iter_actions_from_data_config(args)
    else:
        raise ValueError(f"Unknown source: {source}")

    actions: list[np.ndarray] = []
    for arr in action_iter:
        arr = np.asarray(arr, dtype=np.float32)[:, : int(meta["action_dim"])]
        if arr.ndim == 2 and arr.shape[0] > 0:
            actions.append(arr)
        if args.num_samples > 0 and len(actions) >= args.num_samples:
            break
    if not actions:
        raise RuntimeError(f"No actions collected for {source}")
    return actions, meta


def _iter_minti_dense_parquet(args: argparse.Namespace) -> tuple[object, dict]:
    raw_cfg = yaml.safe_load(args.data_config.read_text(encoding="utf-8")) or {}
    action_horizon = int(args.action_horizon or raw_cfg.get("action_horizon", 16))
    dataset_paths = [Path(entry["path"]) for entry in raw_cfg.get("datasets", [])]
    if not dataset_paths:
        raise RuntimeError(f"No datasets found in data config: {args.data_config}")
    stats = _load_ce_delta_stats(dataset_paths)

    files: list[Path] = []
    for root in dataset_paths:
        files.extend(sorted((root / "data").glob("chunk-*/episode_*.parquet")))

    def iterator():
        import random

        rng = random.Random(args.seed)
        file_items = list(files)
        if args.shuffle:
            rng.shuffle(file_items)
        yielded = 0
        for file_path in file_items:
            table = pq.read_table(file_path, columns=["action"])
            raw_actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)[:, :4]
            max_base = raw_actions.shape[0] - action_horizon
            if max_base < 0:
                continue
            base_indices = list(range(max_base + 1))
            if args.shuffle:
                rng.shuffle(base_indices)
            for base in base_indices:
                window = raw_actions[base : base + action_horizon, :4]
                yield _normalize_q99(window, stats)
                yielded += 1
                if args.num_samples > 0 and yielded >= args.num_samples:
                    return

    return iterator(), {
        "source": "minti_dense_parquet",
        "data_config": str(args.data_config),
        "dataset_paths": [str(p) for p in dataset_paths],
        "trajectory_representation": "step_delta",
        "action_horizon": action_horizon,
        "valid_action_dim": 4,
        "action_dim": 4,
        "normalization": "post_transform_action_stats action.delta_pose q01/q99 min/max across datasets",
    }


def _analyze_actions(
    label: str,
    actions: list[np.ndarray],
    tokenizer: PIFastTokenizer,
    *,
    report_roundtrip_samples: int,
) -> dict:
    step_xy: list[float] = []
    abs_dx: list[float] = []
    abs_dy: list[float] = []
    abs_dz: list[float] = []
    abs_dyaw: list[float] = []
    path_xy: list[float] = []
    endpoint_xy: list[float] = []
    total_abs_yaw: list[float] = []
    saturation_frac: list[float] = []
    zero_step_frac: list[float] = []
    token_lengths: list[int] = []
    token_counter: Counter[int] = Counter()
    rt_mae: list[float] = []
    rt_max_abs: list[float] = []
    rt_path_ratio: list[float] = []
    rt_endpoint_ratio: list[float] = []

    for i, arr in enumerate(actions):
        arr = np.asarray(arr, dtype=np.float32)
        xy = np.linalg.norm(arr[:, :2], axis=1)
        step_xy.extend(map(float, xy))
        abs_dx.extend(map(float, np.abs(arr[:, 0])))
        if arr.shape[1] > 1:
            abs_dy.extend(map(float, np.abs(arr[:, 1])))
        if arr.shape[1] > 2:
            abs_dz.extend(map(float, np.abs(arr[:, 2])))
        if arr.shape[1] > 3:
            abs_dyaw.extend(map(float, np.abs(arr[:, 3])))
        p_len, end_len, yaw_abs = _integrate_xy_yaw(arr)
        path_xy.append(p_len)
        endpoint_xy.append(end_len)
        total_abs_yaw.append(yaw_abs)
        saturation_frac.append(float((np.abs(arr[:, :4]) >= 0.999).mean()))
        zero_step_frac.append(float((xy < 1e-6).mean()))

        codes = tokenizer.encode_future(torch.as_tensor(arr, dtype=torch.float32))
        token_lengths.append(len(codes))
        token_counter.update(codes)

        if i < report_roundtrip_samples:
            dec = tokenizer.decode(codes, T=arr.shape[0]).numpy()[:, : arr.shape[1]]
            diff = dec - arr
            rt_mae.append(float(np.abs(diff).mean()))
            rt_max_abs.append(float(np.abs(diff).max()))
            dec_path, dec_end, _ = _integrate_xy_yaw(dec)
            rt_path_ratio.append(_safe_ratio(dec_path, p_len))
            rt_endpoint_ratio.append(_safe_ratio(dec_end, end_len))

    entropy, norm_entropy = _entropy(token_counter)
    top_counts = token_counter.most_common(20)
    total_tokens = sum(token_counter.values())
    top20_mass = sum(v for _, v in top_counts) / max(total_tokens, 1)

    return {
        "label": label,
        "num_sequences": len(actions),
        "num_action_steps": int(sum(a.shape[0] for a in actions)),
        "action_dim": int(actions[0].shape[1]),
        "step_xy_norm": _stats(step_xy),
        "abs_dx_norm": _stats(abs_dx),
        "abs_dy_norm": _stats(abs_dy),
        "abs_dz_norm": _stats(abs_dz),
        "abs_dyaw_norm": _stats(abs_dyaw),
        "path_xy_norm": _stats(path_xy),
        "endpoint_xy_norm": _stats(endpoint_xy),
        "total_abs_yaw_norm": _stats(total_abs_yaw),
        "saturation_fraction": _stats(saturation_frac),
        "zero_step_fraction": _stats(zero_step_frac),
        "bpe": {
            "token_length": _stats(token_lengths),
            "vocab_used": len(token_counter),
            "total_tokens": int(total_tokens),
            "entropy_bits": entropy,
            "entropy_normalized": norm_entropy,
            "top20_mass": float(top20_mass),
            "roundtrip_mae_norm": _stats(rt_mae),
            "roundtrip_max_abs_norm": _stats(rt_max_abs),
            "roundtrip_path_ratio": _stats(rt_path_ratio),
            "roundtrip_endpoint_ratio": _stats(rt_endpoint_ratio),
            "top20_tokens": [{"id": int(k), "count": int(v)} for k, v in top_counts],
        },
    }


def _comparison(seg: dict, minti: dict) -> dict:
    def g(d: dict, *keys: str) -> float:
        cur = d
        for key in keys:
            cur = cur[key]
        return float(cur)

    return {
        "minti_over_seg_step_xy_p50": _safe_ratio(g(minti, "step_xy_norm", "p50"), g(seg, "step_xy_norm", "p50")),
        "minti_over_seg_path_xy_p50": _safe_ratio(g(minti, "path_xy_norm", "p50"), g(seg, "path_xy_norm", "p50")),
        "minti_over_seg_endpoint_xy_p50": _safe_ratio(g(minti, "endpoint_xy_norm", "p50"), g(seg, "endpoint_xy_norm", "p50")),
        "minti_over_seg_abs_dyaw_p50": _safe_ratio(g(minti, "abs_dyaw_norm", "p50"), g(seg, "abs_dyaw_norm", "p50")),
        "minti_over_seg_token_len_p50": _safe_ratio(g(minti, "bpe", "token_length", "p50"), g(seg, "bpe", "token_length", "p50")),
        "minti_over_seg_bpe_mae_mean": _safe_ratio(g(minti, "bpe", "roundtrip_mae_norm", "mean"), g(seg, "bpe", "roundtrip_mae_norm", "mean")),
    }


def _print_summary(seg: dict, minti: dict, comp: dict) -> None:
    print("\n## Action Granularity / BPE Fit")
    print("| source | n | step_xy p50 | path_xy p50 | endpoint_xy p50 | |dyaw| p50 | BPE len p50 | BPE MAE mean | BPE path ratio p50 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in (seg, minti):
        print(
            f"| {r['label']} | {r['num_sequences']} | "
            f"{r['step_xy_norm']['p50']:.4f} | {r['path_xy_norm']['p50']:.4f} | "
            f"{r['endpoint_xy_norm']['p50']:.4f} | {r['abs_dyaw_norm']['p50']:.4f} | "
            f"{r['bpe']['token_length']['p50']:.1f} | {r['bpe']['roundtrip_mae_norm']['mean']:.4f} | "
            f"{r['bpe']['roundtrip_path_ratio']['p50']:.3f} |"
        )
    print("\n## minti / seg_ce ratios")
    for k, v in comp.items():
        print(f"- {k}: {v:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seg-ce-config", type=Path, default=Path("scripts/configs/data/gr00t__seg_ce_r2r_rxr__h16.yaml"))
    parser.add_argument("--minti-config", type=Path, default=Path("scripts/configs/data/gr00t__minti_scenes__h16.yaml"))
    parser.add_argument("--bpe-dir", type=Path, default=Path("enactive/modeling/components/fast_tokenizer/bpe_assets_vln_h16_v1"))
    parser.add_argument("--output-json", type=Path, default=Path("outputs/data/analysis/action_granularity_distribution.json"))
    parser.add_argument("--num-samples", type=int, default=5000)
    parser.add_argument("--roundtrip-samples", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shuffle", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--action-horizon", type=int, default=16)
    parser.add_argument("--action-dim", type=int, default=4)
    parser.add_argument("--dataset-backend", default="trajectory")
    parser.add_argument("--fast-dense-parquet", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--memory-size", type=int, default=4)
    parser.add_argument("--understander-memory-size", type=int, default=10)
    parser.add_argument("--memory-step", type=int, default=4)
    parser.add_argument("--goal-step", type=int, default=60)
    args = parser.parse_args()

    tokenizer = PIFastTokenizer(
        bpe_dir=str(args.bpe_dir),
        action_dim=args.action_dim,
        K_hist=args.action_horizon,
        H_fut=args.action_horizon,
    )

    seg_args = argparse.Namespace(**vars(args))
    seg_args.data_config = args.seg_ce_config
    seg_actions, seg_meta = _collect(seg_args, "seg_ce")

    minti_args = argparse.Namespace(**vars(args))
    minti_args.data_config = args.minti_config
    minti_args.include_history = False
    minti_actions, minti_meta = _collect(minti_args, "minti")

    seg_result = _analyze_actions("seg_ce_run29_source", seg_actions, tokenizer, report_roundtrip_samples=args.roundtrip_samples)
    minti_result = _analyze_actions("minti_dense", minti_actions, tokenizer, report_roundtrip_samples=args.roundtrip_samples)
    comp = _comparison(seg_result, minti_result)

    payload = {
        "metadata": {
            "seg_ce": seg_meta,
            "minti": minti_meta,
            "bpe_dir": str(args.bpe_dir),
            "note": "All action values are normalized model-space h16 actions.",
        },
        "seg_ce": seg_result,
        "minti": minti_result,
        "comparison": comp,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _print_summary(seg_result, minti_result, comp)
    print(f"\nSaved JSON: {args.output_json}")


if __name__ == "__main__":
    main()
