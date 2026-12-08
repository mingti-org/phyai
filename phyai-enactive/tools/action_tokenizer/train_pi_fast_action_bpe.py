#!/usr/bin/env python3
"""Train a VLN/task-specific PI-FAST action BPE tokenizer.

This tool trains only the ByteLevel BPE merge table used by
``PIFastTokenizer``. It keeps the runtime preprocessing contract identical:

    normalized actions [-1, 1] -> DCT-II -> round(coeff * scale)
    -> chr(int - min_token) -> ByteLevel BPE

Use this as an ablation tool. Changing the BPE assets changes the semantics of
``<nav_bpe_i>`` action tokens, so train/eval it as a separate run instead of
silently resuming checkpoints that were trained with the shipped PI assets.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Iterable

import numpy as np
import pyarrow.parquet as pq
import torch
from scipy.fft import dct
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from tokenizers.pre_tokenizers import ByteLevel

from enactive.data.vla import (
    build_vla_data,
    normalize_dataset_config,
    read_dataset_config,
    resolve_action_horizon_from_config,
    resolve_trajectory_representation_from_config,
    resolve_valid_action_dim_from_config,
)
from enactive.data.trajectory.map.builder import _apply_map_trajectory_runtime_options
from enactive.modeling.components.fast_tokenizer.pi_fast_tokenizer import PIFastTokenizer
from enactive.core.common.trajectory_ops import smooth_resample_xyz_yaw


def _as_numpy(value) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _extract_action_input(sample):
    if not isinstance(sample, Mapping):
        raise TypeError(f"Expected dataset sample to be a dict, got {type(sample).__name__}")
    if "action_input" not in sample:
        raise KeyError(f"Dataset sample does not contain 'action_input'. Keys: {sorted(sample.keys())}")
    return sample["action_input"]


def _extract_action_sequence(action_input, key: str, action_dim: int) -> np.ndarray | None:
    if key not in action_input:
        return None
    arr = _as_numpy(action_input[key])
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"action_input[{key!r}] must be [T,D] or [1,T,D], got shape={arr.shape}")
    return arr[:, :action_dim].astype(np.float32, copy=False)


def action_to_pi_fast_string(
    actions_norm: np.ndarray,
    *,
    action_dim: int,
    scale: float,
    min_token: int,
) -> str:
    """Convert normalized actions to the exact char stream consumed by BPE."""
    arr = np.asarray(actions_norm, dtype=np.float32)[:, :action_dim]
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    arr = np.clip(arr, -1.0, 1.0)
    dct_coeff = dct(arr, axis=0, norm="ortho")
    dct_coeff = np.around(dct_coeff * scale)
    ints = dct_coeff.flatten().astype(np.int64) - int(min_token)
    ints = np.maximum(ints, 0)
    ints = np.where((ints >= 0xD800) & (ints <= 0xDFFF), ints + 0x800, ints)
    return "".join(map(chr, ints.tolist()))


def _load_actions_array(path: Path) -> np.ndarray:
    if path.suffix == ".npy":
        arr = np.load(path)
    elif path.suffix == ".npz":
        payload = np.load(path)
        if "actions" in payload:
            arr = payload["actions"]
        else:
            keys = list(payload.keys())
            if len(keys) != 1:
                raise KeyError(f"{path} must contain key 'actions' or exactly one array; keys={keys}")
            arr = payload[keys[0]]
    else:
        raise ValueError(f"Unsupported action array format: {path}. Use .npy or .npz.")
    if arr.ndim == 2:
        arr = arr[None, ...]
    if arr.ndim != 3:
        raise ValueError(f"Expected actions array [N,T,D] or [T,D], got shape={arr.shape}")
    return arr.astype(np.float32, copy=False)


def _safe_len(dataset) -> int | None:
    try:
        return len(dataset)
    except TypeError:
        return None


def _iter_actions_from_array(path: Path, *, action_dim: int, num_samples: int, seed: int) -> Iterable[np.ndarray]:
    arr = _load_actions_array(path)
    indices = list(range(arr.shape[0]))
    rng = random.Random(seed)
    rng.shuffle(indices)
    if num_samples > 0:
        indices = indices[:num_samples]
    for idx in indices:
        yield arr[idx, :, :action_dim]


def _normalize_q99(actions: np.ndarray, stats: dict) -> np.ndarray:
    q01 = np.asarray(stats["q01"], dtype=np.float32)
    q99 = np.asarray(stats["q99"], dtype=np.float32)
    scale = q99 - q01 + 1e-8
    return np.clip((actions - q01[None, :]) / scale[None, :] * 2.0 - 1.0, -1.0, 1.0).astype(np.float32)


def _relative_to_absolute_np(actions_delta: np.ndarray) -> np.ndarray:
    path = np.zeros((actions_delta.shape[0] + 1, 4), dtype=np.float64)
    cx = cy = cz = cyaw = 0.0
    for i, (dx, dy, dz, dyaw) in enumerate(actions_delta.astype(np.float64)):
        theta = math.radians(cyaw)
        cx += dx * math.cos(theta) - dy * math.sin(theta)
        cy += dx * math.sin(theta) + dy * math.cos(theta)
        cz += dz
        cyaw += dyaw
        path[i + 1] = [cx, cy, cz, cyaw]
    return path


def _absolute_to_relative_np(path: np.ndarray) -> np.ndarray:
    out = []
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
        out.append([
            dgx * math.cos(theta) + dgy * math.sin(theta),
            -dgx * math.sin(theta) + dgy * math.cos(theta),
            dz,
            dyaw,
        ])
    return np.asarray(out, dtype=np.float32)


def _resample_relative_window(raw_delta: np.ndarray, action_horizon: int) -> np.ndarray:
    path = _relative_to_absolute_np(raw_delta[:, :4])
    new_path = smooth_resample_xyz_yaw(path, target_num_points=action_horizon + 1)
    return _absolute_to_relative_np(new_path)


def _load_ce_delta_stats(dataset_paths: list[Path]) -> dict:
    q01s = []
    q99s = []
    for root in dataset_paths:
        payload = json.loads((root / "meta/post_transform_action_stats.json").read_text(encoding="utf-8"))
        stats = payload["action"]["delta_pose"]
        q01s.append(np.asarray(stats["q01"], dtype=np.float32))
        q99s.append(np.asarray(stats["q99"], dtype=np.float32))
    return {
        "q01": np.min(np.stack(q01s, axis=0), axis=0).tolist(),
        "q99": np.max(np.stack(q99s, axis=0), axis=0).tolist(),
    }


def _iter_actions_from_fast_ce_parquet(args: argparse.Namespace) -> tuple[Iterable[np.ndarray], dict]:
    raw_cfg = read_dataset_config(args.data_config)
    action_horizon = args.action_horizon or resolve_action_horizon_from_config(raw_cfg)
    action_dim = int(args.action_dim or 4)
    if action_dim != 4:
        raise ValueError("--fast-ce-parquet currently supports --action-dim 4 only")
    top_key_action_horizon = raw_cfg.get("key_action_horizon")
    dataset_paths = []
    key_action_horizons = []
    for entry in raw_cfg.get("datasets", []):
        dataset_paths.append(Path(entry["path"]))
        key_action_horizons.append(int(entry.get("key_action_horizon", top_key_action_horizon or 8)))
    if not dataset_paths:
        raise RuntimeError(f"No datasets found in data config: {args.data_config}")
    stats = _load_ce_delta_stats(dataset_paths)
    files: list[tuple[Path, int]] = []
    for root, key_h in zip(dataset_paths, key_action_horizons, strict=True):
        files.extend((p, key_h) for p in sorted((root / "data").glob("chunk-*/episode_*.parquet")))

    def iterator() -> Iterable[np.ndarray]:
        rng = random.Random(args.seed)
        file_items = list(files)
        if args.shuffle:
            rng.shuffle(file_items)
        yielded = 0
        for file_path, key_h in file_items:
            table = pq.read_table(file_path, columns=["action"])
            raw_actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)[:, :4]
            max_base = raw_actions.shape[0] - key_h - 1
            if max_base < key_h:
                continue
            base_indices = list(range(key_h, max_base + 1))
            if args.shuffle:
                rng.shuffle(base_indices)
            for base in base_indices:
                window = raw_actions[base : base + key_h + 1, :4]
                resampled = _resample_relative_window(window, int(action_horizon))
                yield _normalize_q99(resampled, stats)
                yielded += 1
                if args.num_samples > 0 and yielded >= args.num_samples:
                    return

    metadata = {
        "source": "fast_ce_parquet",
        "data_config": str(args.data_config),
        "dataset_paths": [str(p) for p in dataset_paths],
        "trajectory_representation": "step_delta",
        "action_horizon": int(action_horizon),
        "valid_action_dim": 4,
        "action_dim": 4,
        "normalization": "post_transform_action_stats action.delta_pose q01/q99 min/max across datasets",
    }
    return iterator(), metadata


def _make_data_args(args: argparse.Namespace, action_horizon: int, valid_action_dim: int) -> SimpleNamespace:
    return SimpleNamespace(
        memory_size=args.memory_size,
        understander_memory_size=args.understander_memory_size,
        memory_step=args.memory_step,
        goal_step=args.goal_step,
        action_horizon=action_horizon,
        key_action_horizon=None,
        valid_action_dim=valid_action_dim,
        group_by_vla_length=False,
    )


def _make_training_args(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        seed=args.seed,
        eval_strategy="no",
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        world_size=1,
        process_index=0,
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
    )


def _iter_actions_from_data_config(args: argparse.Namespace) -> tuple[Iterable[np.ndarray], dict]:
    raw_cfg = read_dataset_config(args.data_config)
    action_horizon = args.action_horizon or resolve_action_horizon_from_config(raw_cfg)
    traj_repr = resolve_trajectory_representation_from_config(raw_cfg)
    valid_action_dim = resolve_valid_action_dim_from_config(raw_cfg)
    action_dim = args.action_dim or valid_action_dim
    if action_dim > valid_action_dim:
        raise ValueError(f"--action-dim={action_dim} exceeds data valid_action_dim={valid_action_dim}")

    dataset_cfg, data_kind = normalize_dataset_config(raw_cfg, args.dataset_backend)
    transform_metadata = {
        "memory_size": args.memory_size + args.understander_memory_size,
        "understander_memory_size": args.understander_memory_size,
        "generator_memory_size": args.memory_size,
        "memory_step": args.memory_step,
        "understander_goal_step": args.goal_step,
        "image_size": 224,
        "inject_rel_pose_generator": False,
        "trajectory_representation": traj_repr,
        "action_horizon": int(action_horizon),
    }

    if data_kind == "trajectory" and all(
        entry.get("execution") == "map" for entry in dataset_cfg["datasets"]
    ):
        from enactive.data.adapters import get_adapter_implementation
        from enactive.data.trajectory.map.dataset import (
            EmbodimentTag,
            LeRobotMixtureDataset,
            LeRobotSingleDataset,
        )

        components = []
        for entry in dataset_cfg["datasets"]:
            d_path = entry.get("path")
            adapter_name = entry.get("adapter")
            if not Path(d_path).exists():
                raise FileNotFoundError(f"Dataset path not found: {d_path}")

            config_cls = get_adapter_implementation(adapter_name, builder="canonical_map")
            config_obj = config_cls()
            if hasattr(config_obj, "action_horizon"):
                config_obj.action_horizon = int(action_horizon)
            item_metadata = dict(transform_metadata)
            if entry.get("key_action_horizon") is not None:
                item_metadata["key_action_horizon"] = int(entry["key_action_horizon"])
                if hasattr(config_obj, "key_action_horizon"):
                    config_obj.key_action_horizon = int(entry["key_action_horizon"])
            config_obj.set_metadata(item_metadata)
            ds = LeRobotSingleDataset(
                dataset_path=d_path,
                modality_configs=config_obj.modality_configs,
                embodiment_tag=getattr(config_obj, "embodiment_tag", EmbodimentTag.DRONE),
                video_backend="decord",
                transforms=config_obj.transforms,
            )
            # config_obj.set_metadata(item_metadata) above sets transform-runtime
            # knobs such as trajectory_representation/action_horizon. Do not pass
            # this plain dict into transforms.set_metadata(); that method expects
            # dataset metadata with modalities/statistics.
            _apply_map_trajectory_runtime_options(ds, transform_metadata=None, eval_mode=False)
            components.append(ds)
        if not components:
            raise RuntimeError("No datasets found in data config.")
        if len(components) == 1:
            dataset = components[0]
        else:
            dataset = LeRobotMixtureDataset(datasets=components, mode="train", seed=args.seed)
    else:
        build = build_vla_data(
            config_path=args.data_config,
            config_data=raw_cfg,
            requested_backend=args.dataset_backend,
            data_args=_make_data_args(args, action_horizon, valid_action_dim),
            training_args=_make_training_args(args),
            traj_repr=traj_repr,
            resolved_inject_rel_pose_generator=False,
            world_size=1,
            rank=0,
            is_main_process=True,
            transform_metadata=transform_metadata,
            eval_mode=False,
            inspect_sample=False,
        )
        dataset = build.train_dataset

    def iterator() -> Iterable[np.ndarray]:
        dataset_len = _safe_len(dataset)
        if dataset_len is None:
            yielded = 0
            for sample in dataset:
                action_input = _extract_action_input(sample)
                future = _extract_action_sequence(action_input, "action", action_dim)
                if future is not None:
                    yield future
                    yielded += 1
                if args.include_history:
                    hist = _extract_action_sequence(action_input, "past_actions", action_dim)
                    if hist is not None:
                        yield hist
                if args.num_samples > 0 and yielded >= args.num_samples:
                    break
            return

        indices = list(range(dataset_len))
        rng = random.Random(args.seed)
        if args.shuffle:
            rng.shuffle(indices)
        if args.num_samples > 0:
            indices = indices[: args.num_samples]
        for idx in indices:
            sample = dataset[idx]
            action_input = _extract_action_input(sample)
            future = _extract_action_sequence(action_input, "action", action_dim)
            if future is not None:
                yield future
            if args.include_history:
                hist = _extract_action_sequence(action_input, "past_actions", action_dim)
                if hist is not None:
                    yield hist

    metadata = {
        "source": "data_config",
        "data_config": str(args.data_config),
        "data_kind": data_kind,
        "trajectory_representation": traj_repr,
        "action_horizon": int(action_horizon),
        "valid_action_dim": int(valid_action_dim),
        "action_dim": int(action_dim),
        "dataset_size": _safe_len(dataset),
    }
    return iterator(), metadata


def _percentiles(values: list[float]) -> dict[str, float]:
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


def _write_asset_configs(output_dir: Path, args: argparse.Namespace, metadata: dict) -> None:
    tokenizer_config = {
        "added_tokens_decoder": {},
        "clean_up_tokenization_spaces": True,
        "model_max_length": int(1e30),
        "processor_class": "UniversalActionProcessor",
        "tokenizer_class": "PreTrainedTokenizerFast",
    }
    special_tokens_map = {}
    processor_config = {
        "action_dim": metadata.get("action_dim"),
        "min_token": int(args.min_token),
        "processor_class": "UniversalActionProcessor",
        "scale": float(args.scale),
        "time_horizon": metadata.get("action_horizon"),
        "vocab_size": int(args.vocab_size),
        "enactive_metadata": metadata,
    }
    (output_dir / "tokenizer_config.json").write_text(
        json.dumps(tokenizer_config, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "special_tokens_map.json").write_text(
        json.dumps(special_tokens_map, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "processor_config.json").write_text(
        json.dumps(processor_config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def train_bpe(corpus: list[str], args: argparse.Namespace, output_dir: Path) -> None:
    tokenizer = Tokenizer(models.BPE(unk_token=None, fuse_unk=False))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tokenizer.decoder = decoders.ByteLevel(add_prefix_space=True, use_regex=True)
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        special_tokens=[],
        initial_alphabet=ByteLevel.alphabet(),
        show_progress=True,
    )
    tokenizer.train_from_iterator(corpus, trainer=trainer, length=len(corpus))
    tokenizer.save(str(output_dir / "tokenizer.json"))


def evaluate_tokenizer(output_dir: Path, actions: list[np.ndarray], args: argparse.Namespace, action_dim: int) -> dict:
    tokenizer = PIFastTokenizer(
        bpe_dir=str(output_dir),
        scale=args.scale,
        min_token=args.min_token,
        vocab_size=args.vocab_size,
        action_dim=action_dim,
        K_hist=args.action_horizon or 0,
        H_fut=args.action_horizon or 0,
    )
    lengths: list[int] = []
    mae: list[float] = []
    max_abs: list[float] = []
    yaw_abs: list[float] = []
    for arr in actions[: args.report_samples]:
        t = torch.as_tensor(arr[:, :action_dim], dtype=torch.float32)
        codes = tokenizer.encode_future(t)
        decoded = tokenizer.decode(codes, T=t.shape[0])[:, :action_dim]
        diff = decoded - t
        lengths.append(len(codes))
        mae.append(float(diff.abs().mean().item()))
        max_abs.append(float(diff.abs().max().item()))
        if action_dim >= 4:
            yaw_abs.append(float(diff[:, 3].abs().mean().item()))
    return {
        "token_length": _percentiles(lengths),
        "roundtrip_mae_norm": _percentiles(mae),
        "roundtrip_max_abs_norm": _percentiles(max_abs),
        "roundtrip_yaw_mae_norm": _percentiles(yaw_abs),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data-config", type=Path, help="VLA dataset YAML to sample normalized actions from.")
    source.add_argument("--actions-npy", type=Path, help=".npy/.npz normalized actions with shape [N,T,D] or [T,D].")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for tokenizer assets.")
    parser.add_argument(
        "--dataset-backend",
        default="auto",
        help="Compatibility override: auto/trajectory/vqa/mixed (old *_dataset aliases remain accepted).",
    )
    parser.add_argument("--num-samples", type=int, default=200000, help="Max future-action samples. 0 means all.")
    parser.add_argument("--include-history", action="store_true", help="Also include action_input.past_actions when present.")
    parser.add_argument("--action-dim", type=int, default=None, help="Effective action dim to tokenize. Defaults to data config valid_action_dim.")
    parser.add_argument("--action-horizon", type=int, default=None, help="Override horizon metadata.")
    parser.add_argument("--vocab-size", type=int, default=2048)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--scale", type=float, default=10.0)
    parser.add_argument("--min-token", type=int, default=-354)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shuffle", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--memory-size", type=int, default=4)
    parser.add_argument("--understander-memory-size", type=int, default=0)
    parser.add_argument("--memory-step", type=int, default=1)
    parser.add_argument("--goal-step", type=int, default=1)
    parser.add_argument("--report-samples", type=int, default=4096)
    parser.add_argument(
        "--fast-ce-parquet",
        action="store_true",
        help="Fast path for gr00t seg_ce: read parquet action columns directly, resample h16, q99-normalize.",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.iterdir()):
        raise FileExistsError(f"Output dir is not empty: {args.output_dir}")

    if args.fast_ce_parquet:
        if args.data_config is None:
            raise ValueError("--fast-ce-parquet requires --data-config")
        action_iter, metadata = _iter_actions_from_fast_ce_parquet(args)
        action_dim = int(metadata["action_dim"])
    elif args.data_config is not None:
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
        arr = _load_actions_array(args.actions_npy)
        metadata = {
            "source": "actions_npy",
            "actions_npy": str(args.actions_npy),
            "action_horizon": int(args.action_horizon or arr.shape[1]),
            "action_dim": action_dim,
            "dataset_size": int(arr.shape[0]),
        }

    corpus: list[str] = []
    report_actions: list[np.ndarray] = []
    coeff_min = math.inf
    coeff_max = -math.inf
    clipped = 0
    total_values = 0

    for arr in action_iter:
        arr = np.asarray(arr, dtype=np.float32)[:, :action_dim]
        total_values += int(arr.size)
        clipped += int(np.count_nonzero((arr < -1.0) | (arr > 1.0)))
        dct_coeff = np.around(dct(np.clip(arr, -1.0, 1.0), axis=0, norm="ortho") * args.scale)
        if dct_coeff.size:
            coeff_min = min(coeff_min, float(dct_coeff.min()))
            coeff_max = max(coeff_max, float(dct_coeff.max()))
        corpus.append(
            action_to_pi_fast_string(
                arr,
                action_dim=action_dim,
                scale=args.scale,
                min_token=args.min_token,
            )
        )
        if len(report_actions) < args.report_samples:
            report_actions.append(arr.copy())

    if not corpus:
        raise RuntimeError("No action samples collected; cannot train BPE.")

    metadata.update(
        {
            "num_sequences": len(corpus),
            "include_history": bool(args.include_history),
            "scale": float(args.scale),
            "min_token": int(args.min_token),
            "vocab_size": int(args.vocab_size),
            "min_frequency": int(args.min_frequency),
            "coeff_min_after_scale_round": coeff_min if math.isfinite(coeff_min) else None,
            "coeff_max_after_scale_round": coeff_max if math.isfinite(coeff_max) else None,
            "preclip_out_of_range_fraction": float(clipped / max(total_values, 1)),
        }
    )

    train_bpe(corpus, args, args.output_dir)
    _write_asset_configs(args.output_dir, args, metadata)

    report = {
        "metadata": metadata,
        "trained_tokenizer": evaluate_tokenizer(args.output_dir, report_actions, args, action_dim),
    }
    (args.output_dir / "training_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (args.output_dir / "README.md").write_text(
        "# Enactive action BPE assets\n\n"
        "Generated by `tools/action_tokenizer/train_pi_fast_action_bpe.py`.\n\n"
        "Use with training runtime:\n\n"
        "```yaml\n"
        "fast_tokenizer_type: pi_fast\n"
        f"fast_bpe_dir: {args.output_dir}\n"
        "```\n\n"
        "Do not silently resume checkpoints trained with a different BPE asset directory; "
        "`<nav_bpe_i>` token semantics change when the BPE merges change.\n",
        encoding="utf-8",
    )

    print(f"Saved action BPE assets to: {args.output_dir}")
    print(f"Sequences: {len(corpus)}")
    print(json.dumps(report["trained_tokenizer"], indent=2))


if __name__ == "__main__":
    main()
