#!/usr/bin/env python3
"""Linear probes for whether frozen VGGT geometry tokens contain navigation signal.

This script answers a deliberately narrow question:

    Can VGGT-Omega history tokens predict the GT future h16 trajectory targets
    better than trivial frame-gap metadata?

It does not train layerwise action-flow. It freezes the loaded checkpoint, extracts geometry
tokens from the same eval dataloader/collator path used by eval_trained_data,
then fits small ridge probes on cached features.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from enactive_analyze_eval_attention import load_eval_dataloader, load_model, resolve_metadata_path  # noqa: E402
from enactive.core.geometry.action import relative_action_to_trajectory  # noqa: E402
from enactive.runtime.inference.navigation.normalization import MetadataNormalizer  # noqa: E402


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs/model_analysis/vggt_geometry_probe"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dataset_config", default="scripts/configs/data/gr00t__seg_ce_r2r_rxr_plus_minti_all__h16.yaml")
    p.add_argument("--dataset_backend", default="auto")
    p.add_argument("--eval_dataset_path", default="")
    p.add_argument("--eval_data_config", default="")
    p.add_argument("--metadata", default="")
    p.add_argument("--prompt_path", default=None)
    p.add_argument("--context_mix", default=os.environ.get("EVAL_CONTEXT_MIX", "none=1.0"))
    p.add_argument("--num_samples", type=int, default=256)
    p.add_argument("--sample_ids", default=None, help="Comma-separated dataset indices. Overrides random sampling.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch_size", type=int, default=1, help="Keep 1 unless VGGT memory allows larger batches.")
    p.add_argument("--ridge_alpha", type=float, default=10.0)
    p.add_argument("--test_ratio", type=float, default=0.2)
    p.add_argument("--turn_threshold_deg", type=float, default=8.0)
    p.add_argument("--max_feature_dim", type=int, default=4096, help="Random projection cap for very wide features; 0 disables.")
    p.add_argument("--feature_sets", default="gaps,raw,projected", help="Comma list: gaps,raw,projected")
    p.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    p.add_argument("--extract_only", action="store_true", help="Only extract feature shards; skip probe fitting.")
    p.add_argument("--merge_shards", action="store_true", help="Merge extracted shards and fit probes; skips model loading.")
    p.add_argument("--shard_id", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--shard_dir", default="", help="Defaults to output_dir/shards.")
    return p.parse_args()


def _move_tensor(value: Any, *, device: str, dtype: torch.dtype | None = None) -> Any:
    if not isinstance(value, torch.Tensor):
        return value
    if dtype is not None and value.is_floating_point():
        return value.to(device=device, dtype=dtype)
    return value.to(device=device)


def _move_action_input(action_input: dict[str, Any], *, device: str, dtype: torch.dtype) -> dict[str, Any]:
    return {k: _move_tensor(v, device=device, dtype=dtype) for k, v in action_input.items()}


def _normalize_action_shape(action: torch.Tensor) -> torch.Tensor:
    # Common shapes: [B,H,D], [B,1,H,D], or [1,H,D] for hand-built batches.
    while action.ndim >= 4 and action.shape[1] == 1:
        action = action.squeeze(1)
    if action.ndim == 2:
        action = action.unsqueeze(0)
    if action.ndim != 3:
        raise ValueError(f"Expected action shape [B,H,D], got {tuple(action.shape)}")
    return action


def _labels_from_actions(action_phys: torch.Tensor, turn_threshold_deg: float) -> dict[str, np.ndarray]:
    action_np = action_phys.detach().float().cpu().numpy()[..., :4]
    endpoints = []
    path_xy = []
    endpoint_xy_dist = []
    turn_sign_rows = []
    turn_sign_mask = []
    for sample in action_np:
        traj = relative_action_to_trajectory(np.zeros(4, dtype=np.float64), sample, degree=True)
        endpoint = traj[-1].astype(np.float32)
        endpoints.append(endpoint)
        step_xy = np.linalg.norm(sample[:, :2], axis=1)
        path_xy.append(float(step_xy.sum()))
        endpoint_xy_dist.append(float(np.linalg.norm(endpoint[:2])))
        yaw = float(endpoint[3])
        if abs(yaw) >= float(turn_threshold_deg):
            turn_sign_rows.append(1.0 if yaw > 0 else -1.0)
            turn_sign_mask.append(True)
        else:
            turn_sign_rows.append(0.0)
            turn_sign_mask.append(False)
    return {
        "endpoint_xy": np.asarray(endpoints, dtype=np.float32)[:, :2],
        "endpoint_yaw_deg": np.asarray(endpoints, dtype=np.float32)[:, 3:4],
        "path_xy": np.asarray(path_xy, dtype=np.float32)[:, None],
        "endpoint_xy_dist": np.asarray(endpoint_xy_dist, dtype=np.float32)[:, None],
        "turn_sign": np.asarray(turn_sign_rows, dtype=np.float32)[:, None],
        "turn_sign_mask": np.asarray(turn_sign_mask, dtype=bool),
    }


def _stats_vec(x: torch.Tensor) -> torch.Tensor:
    x = x.float()
    if x.numel() == 0:
        return torch.zeros(0, dtype=torch.float32, device=x.device)
    return torch.cat([x.mean(dim=0), x.std(dim=0, unbiased=False)], dim=0)


def _pool_raw_geometry_features(output, frame_gaps: torch.Tensor | None) -> torch.Tensor:
    """Pool raw VGGT tokens into a fixed vector.

    Feature blocks:
    - all-token mean/std
    - per token_type mean/std for register/camera/patch_pool
    - first-frame and last-frame mean/std
    - frame-gap summary
    """
    tokens = output.tokens.float()
    if tokens.ndim != 3 or tokens.shape[0] != 1:
        raise ValueError(f"Expected raw geometry tokens [1,N,D], got {tuple(tokens.shape)}")
    t = tokens[0]
    chunks = [_stats_vec(t)]

    token_type = output.token_type[0].to(device=t.device) if output.token_type is not None else None
    for type_id in (0, 1, 2):
        if token_type is not None and bool((token_type == type_id).any().item()):
            chunks.append(_stats_vec(t[token_type == type_id]))
        else:
            chunks.append(torch.zeros(t.shape[-1] * 2, dtype=t.dtype, device=t.device))

    frame_index = None
    if output.metadata and output.metadata.get("frame_index") is not None:
        frame_index = output.metadata["frame_index"][0].to(device=t.device)
    if frame_index is not None and frame_index.numel() == t.shape[0]:
        for frame_id in (int(frame_index.min().item()), int(frame_index.max().item())):
            chunks.append(_stats_vec(t[frame_index == frame_id]))
    else:
        chunks.append(torch.zeros(t.shape[-1] * 2, dtype=t.dtype, device=t.device))
        chunks.append(torch.zeros(t.shape[-1] * 2, dtype=t.dtype, device=t.device))

    chunks.append(_frame_gap_features(frame_gaps, device=t.device))
    return torch.cat(chunks, dim=0)


def _pool_projected_geometry_features(projected: dict[str, torch.Tensor], frame_gaps: torch.Tensor | None) -> torch.Tensor:
    embeds = projected.get("geometry_inputs_embeds")
    if embeds is None:
        raise ValueError("Projected geometry output has no geometry_inputs_embeds")
    x = embeds[0].float()
    return torch.cat([_stats_vec(x), x.flatten(), _frame_gap_features(frame_gaps, device=x.device)], dim=0)


def _frame_gap_features(frame_gaps: torch.Tensor | None, *, device: torch.device) -> torch.Tensor:
    if frame_gaps is None:
        return torch.zeros(8, dtype=torch.float32, device=device)
    g = frame_gaps.float().reshape(-1).to(device=device)
    if g.numel() == 0:
        return torch.zeros(8, dtype=torch.float32, device=device)
    diffs = g[1:] - g[:-1] if g.numel() > 1 else torch.zeros(1, dtype=g.dtype, device=device)
    return torch.stack(
        [
            g.mean(),
            g.std(unbiased=False),
            g.min(),
            g.max(),
            g[-1],
            g[0],
            diffs.mean(),
            diffs.std(unbiased=False),
        ]
    )


def _random_project_features(x: np.ndarray, max_dim: int, seed: int) -> tuple[np.ndarray, np.ndarray | None]:
    if max_dim <= 0 or x.shape[1] <= max_dim:
        return x, None
    rng = np.random.default_rng(seed)
    proj = rng.normal(0.0, 1.0 / math.sqrt(max_dim), size=(x.shape[1], max_dim)).astype(np.float32)
    return x.astype(np.float32) @ proj, proj


def _standardize_train_test(x_train: np.ndarray, x_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = x_train.mean(axis=0, keepdims=True)
    std = x_train.std(axis=0, keepdims=True)
    std[std < 1e-6] = 1.0
    return (x_train - mean) / std, (x_test - mean) / std


def _fit_ridge(x: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    """Closed-form ridge with dual fallback for wide features."""
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    n, d = x.shape
    alpha = float(alpha)
    if d <= n:
        a = x.T @ x + alpha * np.eye(d, dtype=np.float64)
        return np.linalg.solve(a, x.T @ y)
    # dual: W = X^T (XX^T + alpha I)^-1 Y
    a = x @ x.T + alpha * np.eye(n, dtype=np.float64)
    return x.T @ np.linalg.solve(a, y)


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_pred - y_true
    mse = float(np.mean(err**2))
    mae = float(np.mean(np.abs(err)))
    rmse = math.sqrt(mse)
    var = float(np.var(y_true))
    r2 = 1.0 - mse / var if var > 1e-12 else 0.0
    return {"mae": mae, "rmse": rmse, "r2": r2}


def _turn_metrics(y_true: np.ndarray, score: np.ndarray) -> dict[str, float]:
    true = y_true.reshape(-1)
    pred = np.where(score.reshape(-1) >= 0.0, 1.0, -1.0)
    acc = float(np.mean(pred == true)) if true.size else 0.0
    pos = true > 0
    neg = true < 0
    pos_acc = float(np.mean(pred[pos] == true[pos])) if pos.any() else float("nan")
    neg_acc = float(np.mean(pred[neg] == true[neg])) if neg.any() else float("nan")
    vals = [v for v in (pos_acc, neg_acc) if not math.isnan(v)]
    bal = float(np.mean(vals)) if vals else 0.0
    return {"acc": acc, "balanced_acc": bal, "n": int(true.size), "pos": int(pos.sum()), "neg": int(neg.sum())}


def _split_indices(n: int, test_ratio: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    test_n = max(1, int(round(n * float(test_ratio))))
    test_n = min(test_n, n - 1) if n > 1 else 1
    return order[test_n:], order[:test_n]


def _select_indices(args: argparse.Namespace, dataset_len: int) -> list[int]:
    if args.sample_ids:
        indices = [int(x) for x in args.sample_ids.split(",") if x.strip()]
    else:
        rng = np.random.default_rng(args.seed)
        indices = rng.choice(dataset_len, size=min(args.num_samples, dataset_len), replace=False).tolist()
    if args.num_shards < 1:
        raise ValueError("--num_shards must be >= 1")
    if not (0 <= args.shard_id < args.num_shards):
        raise ValueError(f"--shard_id must be in [0, {args.num_shards}), got {args.shard_id}")
    return indices[args.shard_id :: args.num_shards]


def _shard_dir(args: argparse.Namespace, output_dir: Path) -> Path:
    return Path(args.shard_dir) if args.shard_dir else output_dir / "shards"


def _save_feature_shard(
    *,
    args: argparse.Namespace,
    output_dir: Path,
    x_by_set: dict[str, np.ndarray],
    labels: dict[str, np.ndarray],
    indices: list[int],
    records: list[dict[str, Any]],
) -> None:
    shard_dir = _shard_dir(args, output_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)
    npz_path = shard_dir / f"probe_shard_{args.shard_id:03d}_of_{args.num_shards:03d}.npz"
    arrays: dict[str, np.ndarray] = {
        "dataset_indices": np.asarray(indices, dtype=np.int64),
    }
    for name, value in x_by_set.items():
        arrays[f"x__{name}"] = value
    for name, value in labels.items():
        arrays[f"label__{name}"] = value
    np.savez_compressed(npz_path, **arrays)
    records_path = npz_path.with_suffix(".records.json")
    with records_path.open("w", encoding="utf-8") as f:
        json.dump(_jsonable(records), f, indent=2, ensure_ascii=False)
    print(f"[save-shard] {npz_path}")
    print(f"[save-shard] {records_path}")


def _load_feature_shards(shard_dir: Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], list[int]]:
    paths = sorted(shard_dir.glob("probe_shard_*_of_*.npz"))
    if not paths:
        raise FileNotFoundError(f"No probe_shard_*.npz found under {shard_dir}")
    x_chunks: dict[str, list[np.ndarray]] = {}
    label_chunks: dict[str, list[np.ndarray]] = {}
    all_indices: list[int] = []
    for path in paths:
        data = np.load(path)
        all_indices.extend([int(x) for x in data["dataset_indices"].tolist()])
        for key in data.files:
            if key.startswith("x__"):
                x_chunks.setdefault(key[3:], []).append(data[key])
            elif key.startswith("label__"):
                label_chunks.setdefault(key[7:], []).append(data[key])
    x_by_set = {name: np.concatenate(chunks, axis=0) for name, chunks in x_chunks.items()}
    labels = {name: np.concatenate(chunks, axis=0) for name, chunks in label_chunks.items()}
    return x_by_set, labels, all_indices


def _run_probe_for_feature_set(
    name: str,
    x: np.ndarray,
    labels: dict[str, np.ndarray],
    *,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    alpha: float,
    max_feature_dim: int,
    seed: int,
) -> dict[str, Any]:
    x, _ = _random_project_features(x, max_feature_dim, seed)
    x_train, x_test = _standardize_train_test(x[train_idx], x[test_idx])
    out: dict[str, Any] = {
        "feature_set": name,
        "feature_dim": int(x.shape[1]),
        "train_n": int(len(train_idx)),
        "test_n": int(len(test_idx)),
        "targets": {},
    }
    for target in ("endpoint_xy", "endpoint_yaw_deg", "path_xy", "endpoint_xy_dist"):
        y = labels[target]
        w = _fit_ridge(x_train, y[train_idx], alpha)
        pred = x_test @ w
        metrics = _regression_metrics(y[test_idx], pred)
        out["targets"][target] = metrics

    mask = labels["turn_sign_mask"]
    tr = train_idx[mask[train_idx]]
    te = test_idx[mask[test_idx]]
    if len(tr) >= 4 and len(te) >= 1:
        x_tr, x_te = _standardize_train_test(x[tr], x[te])
        y = labels["turn_sign"]
        w = _fit_ridge(x_tr, y[tr], alpha)
        score = x_te @ w
        out["targets"]["turn_sign"] = _turn_metrics(y[te], score)
    else:
        out["targets"]["turn_sign"] = {"acc": 0.0, "balanced_acc": 0.0, "n": int(len(te)), "pos": 0, "neg": 0}
    return out


def _fit_and_save_probes(
    *,
    args: argparse.Namespace,
    output_dir: Path,
    x_by_set: dict[str, np.ndarray],
    labels: dict[str, np.ndarray],
    records: list[dict[str, Any]] | None = None,
) -> None:
    n = len(next(iter(x_by_set.values())))
    if n < 8:
        raise RuntimeError(f"Need at least 8 samples for a meaningful probe, got {n}")
    train_idx, test_idx = _split_indices(n, args.test_ratio, args.seed)

    results = []
    for name, x in x_by_set.items():
        result = _run_probe_for_feature_set(
            name,
            x.astype(np.float32),
            labels,
            train_idx=train_idx,
            test_idx=test_idx,
            alpha=args.ridge_alpha,
            max_feature_dim=args.max_feature_dim,
            seed=args.seed + 17,
        )
        results.append(result)
        ep_xy = result["targets"]["endpoint_xy"]
        turn = result["targets"]["turn_sign"]
        print(
            f"[probe] {name:9s} dim={result['feature_dim']:5d} "
            f"endpoint_xy_r2={ep_xy['r2']:+.3f} endpoint_xy_mae={ep_xy['mae']:.4f} "
            f"turn_bal_acc={turn.get('balanced_acc', 0.0):.3f} n_turn={turn.get('n', 0)}"
        )

    summary = {
        "checkpoint": str(args.checkpoint),
        "dataset_config": str(args.dataset_config),
        "eval_dataset_path": str(args.eval_dataset_path or ""),
        "eval_data_config": str(args.eval_data_config or ""),
        "num_samples": int(n),
        "train_n": int(len(train_idx)),
        "test_n": int(len(test_idx)),
        "ridge_alpha": float(args.ridge_alpha),
        "max_feature_dim": int(args.max_feature_dim),
        "turn_threshold_deg": float(args.turn_threshold_deg),
        "results": results,
        "records": records or [],
    }

    json_path = output_dir / "vggt_geometry_probe_results.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(_jsonable(summary), f, indent=2, ensure_ascii=False)

    csv_path = output_dir / "vggt_geometry_probe_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "feature_set",
                "feature_dim",
                "target",
                "mae",
                "rmse",
                "r2",
                "acc",
                "balanced_acc",
                "n",
                "pos",
                "neg",
            ],
        )
        writer.writeheader()
        for result in results:
            for target, metrics in result["targets"].items():
                row = {"feature_set": result["feature_set"], "feature_dim": result["feature_dim"], "target": target}
                row.update(metrics)
                writer.writerow(row)

    _plot_probe_summary(results, output_dir)
    print(f"[save] {json_path}")
    print(f"[save] {csv_path}")
    print(f"[save] {output_dir / 'probe_r2_summary.png'}")
    print(f"[save] {output_dir / 'probe_turn_sign_summary.png'}")


def _plot_probe_summary(results: list[dict[str, Any]], output_dir: Path) -> None:
    if not results:
        return
    feature_sets = [r["feature_set"] for r in results]
    targets = ["endpoint_xy", "endpoint_yaw_deg", "path_xy", "endpoint_xy_dist"]
    fig, axes = plt.subplots(1, len(targets), figsize=(5 * len(targets), 4), squeeze=False)
    for ax, target in zip(axes[0], targets):
        vals = [r["targets"][target]["r2"] for r in results]
        ax.bar(feature_sets, vals, color="#4c78a8")
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_title(f"{target} R2")
        ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(output_dir / "probe_r2_summary.png", dpi=160)
    plt.close(fig)

    vals = [r["targets"]["turn_sign"].get("balanced_acc", 0.0) for r in results]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(feature_sets, vals, color="#f58518")
    ax.axhline(0.5, color="black", linewidth=0.8, linestyle="--")
    ax.set_ylim(0.0, 1.0)
    ax.set_title("turn_sign balanced accuracy")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(output_dir / "probe_turn_sign_summary.png", dpi=160)
    plt.close(fig)


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.merge_shards:
        shard_dir = _shard_dir(args, output_dir)
        x_by_set, labels, indices = _load_feature_shards(shard_dir)
        print(f"[merge] shards={shard_dir}, samples={len(indices)}, feature_sets={sorted(x_by_set)}")
        _fit_and_save_probes(args=args, output_dir=output_dir, x_by_set=x_by_set, labels=labels, records=[])
        return

    model, dtype = load_model(args.checkpoint, args.device)
    geometry_cfg = getattr(model.config, "geometry_memory", None)
    if not (isinstance(geometry_cfg, dict) and geometry_cfg.get("enabled", False)):
        raise RuntimeError("Checkpoint has no geometry_memory.enabled=true")
    model.eval()

    metadata_path = resolve_metadata_path(args.checkpoint, args.metadata)
    normalizer = MetadataNormalizer(metadata_path, device="cpu", dtype=torch.float32)
    vla_dataset, collator, _processor = load_eval_dataloader(model, args.checkpoint, args)

    indices = _select_indices(args, len(vla_dataset))

    loader = DataLoader(
        Subset(vla_dataset, indices),
        batch_size=int(args.batch_size),
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
    )

    wanted = {x.strip() for x in args.feature_sets.split(",") if x.strip()}
    features: dict[str, list[np.ndarray]] = {name: [] for name in ("gaps", "raw", "projected") if name in wanted}
    label_chunks: dict[str, list[np.ndarray]] = {
        "endpoint_xy": [],
        "endpoint_yaw_deg": [],
        "path_xy": [],
        "endpoint_xy_dist": [],
        "turn_sign": [],
        "turn_sign_mask": [],
    }
    records: list[dict[str, Any]] = []

    print(f"[info] checkpoint={args.checkpoint}")
    print(f"[info] samples={len(indices)}, output_dir={output_dir}")
    print(f"[info] feature_sets={sorted(wanted)}")

    sample_offset = 0
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            geom_pixels = batch.get("geometry_memory_pixel_values")
            if geom_pixels is None:
                raise RuntimeError("Batch has no geometry_memory_pixel_values; check geometry collator config")
            geom_pixels = _move_tensor(geom_pixels, device=args.device)
            frame_gaps = batch.get("geometry_memory_frame_gaps")
            frame_gaps_dev = _move_tensor(frame_gaps, device=args.device, dtype=torch.float32) if frame_gaps is not None else None

            geometry_memory = getattr(model.understander, "geometry_memory", None)
            geometry_projector = getattr(model.understander, "geometry_projector", None)
            if geometry_memory is None or geometry_projector is None:
                raise RuntimeError("Loaded model does not expose geometry memory on the understander stream")

            output = geometry_memory(
                geom_pixels,
                pose_delta=_move_tensor(batch.get("geometry_memory_pose_delta"), device=args.device, dtype=torch.float32),
                frame_gaps=frame_gaps_dev,
                arc_gap_m=_move_tensor(batch.get("geometry_memory_arc_gap_m"), device=args.device, dtype=torch.float32),
                intrinsics=_move_tensor(batch.get("geometry_memory_intrinsics"), device=args.device, dtype=torch.float32),
            )

            if "projected" in features:
                embedding_weight = model.understander.get_input_embeddings().weight
                projected = geometry_projector(
                    output,
                    target_dtype=embedding_weight.dtype,
                    target_device=embedding_weight.device,
                    target_dim=embedding_weight.shape[-1],
                )

            batch_size = int(geom_pixels.shape[0])
            for b in range(batch_size):
                fg_b = frame_gaps_dev[b : b + 1] if frame_gaps_dev is not None else None
                # GeometryMemoryOutput is batch-major; slice a single sample
                single_output = type(output)(
                    tokens=output.tokens[b : b + 1] if output.tokens is not None else None,
                    token_mask=output.token_mask[b : b + 1] if output.token_mask is not None else None,
                    token_type=output.token_type[b : b + 1] if output.token_type is not None else None,
                    token_pos=output.token_pos[b : b + 1] if output.token_pos is not None else None,
                    diagnostics=output.diagnostics,
                    metadata={
                        k: v[b : b + 1] for k, v in (output.metadata or {}).items() if isinstance(v, torch.Tensor)
                    },
                )
                if "gaps" in features:
                    features["gaps"].append(_frame_gap_features(fg_b, device=geom_pixels.device).detach().cpu().numpy())
                if "raw" in features:
                    features["raw"].append(_pool_raw_geometry_features(single_output, fg_b).detach().cpu().numpy())
                if "projected" in features:
                    single_projected = {
                        k: v[b : b + 1] if isinstance(v, torch.Tensor) and v.shape[0] == batch_size else v
                        for k, v in projected.items()
                    }
                    features["projected"].append(
                        _pool_projected_geometry_features(single_projected, fg_b).detach().cpu().numpy()
                    )
                records.append({
                    "dataset_index": int(indices[sample_offset + b]),
                    "vggt_tokens": int(single_output.tokens.shape[1]) if single_output.tokens is not None else 0,
                    "frame_gaps": fg_b.detach().cpu().reshape(-1).tolist() if fg_b is not None else [],
                })

            action_input = _move_action_input(batch.get("action_input", {}), device="cpu", dtype=torch.float32)
            action_norm = _normalize_action_shape(action_input["action"])[..., :4]
            action_phys = normalizer.denormalize_action_pred(action_norm)
            label_batch = _labels_from_actions(action_phys, args.turn_threshold_deg)
            for key, value in label_batch.items():
                label_chunks[key].append(value)

            sample_offset += batch_size
            if (batch_idx + 1) % 10 == 0:
                print(f"[extract] {sample_offset}/{len(indices)} samples")

    x_by_set = {name: np.stack(vals, axis=0).astype(np.float32) for name, vals in features.items()}
    labels = {key: np.concatenate(vals, axis=0) for key, vals in label_chunks.items()}
    if args.extract_only:
        _save_feature_shard(
            args=args,
            output_dir=output_dir,
            x_by_set=x_by_set,
            labels=labels,
            indices=indices,
            records=records,
        )
        return

    _fit_and_save_probes(args=args, output_dir=output_dir, x_by_set=x_by_set, labels=labels, records=records)


if __name__ == "__main__":
    main()
