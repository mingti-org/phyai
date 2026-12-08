# -*- coding: utf-8 -*-
"""Generic sidecar utilities for post-transform action statistics.

CE-specific computation logic lives in enactive_ce.post_transform_stats.
"""
from __future__ import annotations

import json
import hashlib
import os
import random
import time
import tempfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from enactive.core.common.file_lock import FileLock
from enactive.data.common.episode_steps import EpisodeSteps
from enactive.core.common.spatial_sampling import resolve_sampling_rule
from enactive.core.common.trajectory_ops import (
    keypoints_to_relative_actions,
    sample_forward_keypoints,
)


POST_TRANSFORM_ACTION_STATS_VERSION = 1


def canonical_post_transform_action_stats_path(
    dataset_path: str | Path,
    *,
    action_horizon: int,
    target_path_length_m: float,
    sampling_rule="arc_length_v1",
    decel_zone_m: float = 0.0,
    valid_action_dim: int = 4,
) -> Path:
    """Keep different resolved transforms independent, including across ranks."""
    identity = json.dumps({
        "action_horizon": int(action_horizon),
        "target_path_length_m": float(target_path_length_m),
        "sampling_rule": resolve_sampling_rule(sampling_rule),
        "decel_zone_m": float(decel_zone_m),
        "valid_action_dim": int(valid_action_dim),
    }, sort_keys=True)
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
    return Path(dataset_path) / "meta" / f"post_transform_action_stats_canonical_{digest}.json"


def _load_payload_from_path(path: Path) -> dict | None:
    try:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict) or payload.get("version") != POST_TRANSFORM_ACTION_STATS_VERSION:
        return None
    if not isinstance(payload.get("action"), dict):
        return None
    return payload


def _write_payload(path: Path, payload: dict) -> None:
    """Publish a complete cache so rank readers never observe a partial JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(payload, handle, indent=2)
            handle.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def load_canonical_post_transform_action_stats(
    dataset_path: str | Path,
    *,
    action_horizon: int,
    target_path_length_m: float,
    sampling_rule="arc_length_v1",
    decel_zone_m: float = 0.0,
    valid_action_dim: int = 4,
    atol: float = 1e-6,
) -> dict | None:
    """Load canonical sidecar only when its semantic parameters match."""
    payload = _load_payload_from_path(canonical_post_transform_action_stats_path(
        dataset_path, action_horizon=action_horizon,
        target_path_length_m=target_path_length_m, valid_action_dim=valid_action_dim,
        sampling_rule=sampling_rule, decel_zone_m=decel_zone_m,
    ))
    if (payload is None or payload.get("transform") != resolve_sampling_rule(sampling_rule)["version"]
            or payload.get("sampling_rule") != resolve_sampling_rule(sampling_rule)
            or payload.get("decel_zone_m") != float(decel_zone_m)):
        return None
    if payload.get("window_size") != int(action_horizon):
        return None
    if payload.get("valid_action_dim") != int(valid_action_dim):
        return None
    try:
        saved_target = float(payload.get("target_path_length_m"))
    except (TypeError, ValueError):
        return None
    if abs(saved_target - float(target_path_length_m)) > float(atol):
        return None
    return payload


def get_or_compute_identity_window_post_transform_action_stats(
    dataset_path: str | Path,
    *,
    action_horizon: int,
    max_samples: int = 50000,
    seed: int = 42,
    valid_action_dim: int = 4,
) -> dict:
    path = Path(dataset_path) / "meta" / (
        f"post_transform_action_stats_identity_h{int(action_horizon)}_d{int(valid_action_dim)}.json"
    )
    payload = _load_payload_from_path(path)
    if (
        payload is not None
        and payload.get("transform") == "identity_window_v1"
        and payload.get("window_size") == int(action_horizon)
        and payload.get("valid_action_dim") == int(valid_action_dim)
        and isinstance(payload.get("path_xy"), dict)
    ):
        return payload

    payload = compute_identity_window_post_transform_action_stats(
        dataset_path=dataset_path,
        action_horizon=action_horizon,
        max_samples=max_samples,
        seed=seed,
        valid_action_dim=valid_action_dim,
    )
    _write_payload(path, payload)
    return payload


def get_or_compute_post_transform_action_stats_for_config(
    *,
    dataset_path: str | Path,
    config_name: str,
    action_horizon: int,
    key_action_horizon: int | None = None,
    max_samples: int = 50000,
    seed: int = 42,
    num_workers: int | None = None,
) -> dict:
    """Return post-transform stats for a dataset config.

    Callers should consume the returned payload instead of branching on source
    dataset internals. New data configs extend this helper with the transform
    that produces their model-space action target.
    """
    from enactive.data.adapters import get_adapter_implementation

    config = get_adapter_implementation(config_name, builder="canonical_map")()
    default_key_horizon = getattr(config, "key_action_horizon", None)
    if default_key_horizon is not None:
        from enactive.data.trajectory.map.transform.post_transform_stats import (
            get_or_compute_post_transform_action_stats_for_ce,
        )

        return get_or_compute_post_transform_action_stats_for_ce(
            dataset_path=dataset_path,
            action_horizon=int(action_horizon),
            key_action_horizon=int(default_key_horizon if key_action_horizon is None else key_action_horizon),
            max_samples=int(max_samples),
            seed=int(seed),
            num_workers=num_workers,
        )

    return get_or_compute_identity_window_post_transform_action_stats(
        dataset_path=dataset_path,
        action_horizon=int(action_horizon),
        max_samples=int(max_samples),
        seed=int(seed),
    )


def sample_axis_statistics(arr: np.ndarray) -> dict:
    """Reduce the sample axis, preserving any horizon and feature dimensions."""
    return {
        "min": np.min(arr, axis=0).tolist(),
        "max": np.max(arr, axis=0).tolist(),
        "q01": np.quantile(arr, 0.01, axis=0).tolist(),
        "q99": np.quantile(arr, 0.99, axis=0).tolist(),
        "mean": np.mean(arr, axis=0).tolist(),
        "std": np.std(arr, axis=0).tolist(),
    }


def action_path_xy_length(actions: np.ndarray) -> float:
    """Return cumulative XY path length for a local action sequence."""
    arr = np.asarray(actions, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 2:
        return 0.0
    return float(np.linalg.norm(arr[:, :2], axis=1).sum())


def _path_xy_stats(lengths: list[float] | np.ndarray) -> dict:
    arr = np.asarray(lengths, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("path length stats require at least one length")
    return {
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "p50": float(np.median(arr)),
        "q01": float(np.quantile(arr, 0.01)),
        "q99": float(np.quantile(arr, 0.99)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
    }


def post_transform_path_length_median(payload: dict, *, key: str = "path_xy") -> float:
    stats = payload.get(key)
    if not isinstance(stats, dict):
        raise ValueError(f"post_transform stats missing {key} path statistics")
    for field in ("p50", "median", "q50"):
        if field in stats:
            return float(stats[field])
    raise ValueError(f"post_transform stats missing {key}.p50")


def _load_episode_lengths(dataset_path: Path) -> list[tuple[int, int]]:
    episode_path = dataset_path / "meta" / "episodes.jsonl"
    with open(episode_path, "r", encoding="utf-8") as f:
        return [(int(ep["episode_index"]), int(ep["length"])) for ep in map(json.loads, f)]


def _load_data_info(dataset_path: Path) -> tuple[str, int]:
    info_path = dataset_path / "meta" / "info.json"
    with open(info_path, "r", encoding="utf-8") as f:
        info = json.load(f)
    return str(info["data_path"]), int(info["chunks_size"])


def _episode_path(dataset_path: Path, data_pattern: str, chunk_size: int, episode_index: int) -> Path:
    return dataset_path / data_pattern.format(
        episode_chunk=episode_index // chunk_size,
        episode_index=episode_index,
    )


def _statistics_steps(dataset_path: Path, max_samples: int, seed: int) -> Iterator[tuple[int, int]]:
    steps = EpisodeSteps(_load_episode_lengths(dataset_path))
    if not steps:
        raise ValueError(f"dataset has no steps: {dataset_path}")
    if 0 < max_samples < len(steps):
        positions = sorted(random.Random(seed).sample(range(len(steps)), max_samples))
        return (steps[position] for position in positions)
    return iter(steps)


def compute_identity_window_post_transform_action_stats(
    dataset_path: str | Path,
    *,
    action_horizon: int,
    max_samples: int = 50000,
    seed: int = 42,
    action_key: str = "action",
    valid_action_dim: int = 4,
) -> dict:
    """Compute dense-action post-transform stats from actual local windows."""
    dataset_path = Path(dataset_path)
    data_pattern, chunk_size = _load_data_info(dataset_path)
    loaded_episode = None
    lengths: list[float] = []
    rel_chunks: list[np.ndarray] = []
    horizon = int(action_horizon)
    for episode_index, base_index in _statistics_steps(dataset_path, max_samples, seed):
        if episode_index != loaded_episode:
            parquet_path = _episode_path(dataset_path, data_pattern, chunk_size, episode_index)
            df = pd.read_parquet(parquet_path, columns=[action_key])
            actions = np.asarray(df[action_key].to_list(), dtype=np.float64)
            loaded_episode = episode_index
        if actions.ndim != 2 or actions.shape[1] < valid_action_dim:
            continue
        window = actions[int(base_index) : int(base_index) + horizon, :valid_action_dim]
        if window.shape[0] < horizon:
            if window.shape[0] == 0:
                window = np.zeros((horizon, valid_action_dim), dtype=np.float64)
            else:
                pad = np.repeat(window[-1:], horizon - window.shape[0], axis=0)
                window = np.concatenate([window, pad], axis=0)
        rel_chunks.append(window.astype(np.float32))
        lengths.append(action_path_xy_length(window))

    if not rel_chunks:
        raise ValueError(f"identity window stats produced no actions: {dataset_path}")
    rel_all = np.concatenate(rel_chunks, axis=0)
    return {
        "version": POST_TRANSFORM_ACTION_STATS_VERSION,
        "transform": "identity_window_v1",
        "window_size": int(action_horizon),
        "valid_action_dim": int(valid_action_dim),
        "num_samples": len(rel_chunks),
        "seed": int(seed),
        "action": {
            "delta_pose": sample_axis_statistics(rel_all),
        },
        "path_xy": _path_xy_stats(lengths),
    }


def compute_canonical_post_transform_action_stats(
    dataset_path: str | Path,
    *,
    action_horizon: int,
    target_path_length_m: float,
    sampling_rule="arc_length_v1",
    decel_zone_m: float = 0.0,
    max_samples: int = 50000,
    seed: int = 42,
    state_key: str = "observation.state",
) -> dict:
    """Compute q-stats after canonical spatial resampling.

    This is intentionally independent of a concrete data config. Any LeRobot
    dataset exposing a world pose column can share the same canonical action
    semantics before normalization/tokenization. The exact sampling rule and deceleration zone are shared with training
    and included in the cache identity.
    """
    dataset_path = Path(dataset_path)
    data_pattern, chunk_size = _load_data_info(dataset_path)
    loaded_episode = None
    rel_chunks = []
    for episode_index, base_index in _statistics_steps(dataset_path, max_samples, seed):
        if episode_index != loaded_episode:
            parquet_path = _episode_path(dataset_path, data_pattern, chunk_size, episode_index)
            df = pd.read_parquet(parquet_path, columns=[state_key])
            poses = np.asarray(df[state_key].to_list(), dtype=np.float64)
            loaded_episode = episode_index
        keypoints = sample_forward_keypoints(
            poses,
            base_index=int(base_index),
            horizon=int(action_horizon),
            target_path_length_m=float(target_path_length_m),
            sampling_rule=sampling_rule, decel_zone_m=decel_zone_m,
        )
        rel_chunks.append(keypoints_to_relative_actions(keypoints))

    rel_all = np.concatenate(rel_chunks, axis=0) if rel_chunks else np.zeros((0, 4), dtype=np.float32)
    if rel_all.shape[0] == 0:
        raise ValueError(f"canonical stats produced no actions: {dataset_path}")
    return {
        "version": POST_TRANSFORM_ACTION_STATS_VERSION,
        "transform": resolve_sampling_rule(sampling_rule)["version"],
        "valid_action_dim": 4,
        "window_size": int(action_horizon),
        "target_path_length_m": float(target_path_length_m),
        "sampling_rule": resolve_sampling_rule(sampling_rule),
        "decel_zone_m": float(decel_zone_m),
        "num_samples": len(rel_chunks),
        "seed": int(seed),
        "state_key": state_key,
        "action": {
            "delta_pose": sample_axis_statistics(rel_all),
        },
    }


def get_or_compute_canonical_post_transform_action_stats(
    dataset_path: str | Path,
    *,
    action_horizon: int,
    target_path_length_m: float,
    sampling_rule="arc_length_v1",
    decel_zone_m: float = 0.0,
    max_samples: int = 50000,
    seed: int = 42,
    wait_timeout_sec: int = 43200,
    poll_interval_sec: float = 2.0,
) -> dict:
    path = canonical_post_transform_action_stats_path(
        dataset_path, action_horizon=action_horizon,
        target_path_length_m=target_path_length_m,
        sampling_rule=sampling_rule, decel_zone_m=decel_zone_m,
    )
    payload = load_canonical_post_transform_action_stats(
        dataset_path,
        action_horizon=action_horizon,
        target_path_length_m=target_path_length_m,
        sampling_rule=sampling_rule, decel_zone_m=decel_zone_m,
    )
    if payload is not None:
        return payload

    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1 and rank != 0:
        start_t = time.monotonic()
        while (time.monotonic() - start_t) < wait_timeout_sec:
            payload = load_canonical_post_transform_action_stats(
                dataset_path,
                action_horizon=action_horizon,
                target_path_length_m=target_path_length_m,
                sampling_rule=sampling_rule, decel_zone_m=decel_zone_m,
            )
            if payload is not None:
                return payload
            time.sleep(poll_interval_sec)
        raise TimeoutError(f"Timed out waiting for canonical action stats: {path}")

    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = str(path) + ".lock"
    with FileLock(lock_path):
        payload = load_canonical_post_transform_action_stats(
            dataset_path,
            action_horizon=action_horizon,
            target_path_length_m=target_path_length_m,
            sampling_rule=sampling_rule, decel_zone_m=decel_zone_m,
        )
        if payload is None:
            payload = compute_canonical_post_transform_action_stats(
                dataset_path=dataset_path,
                action_horizon=action_horizon,
                target_path_length_m=target_path_length_m,
                sampling_rule=sampling_rule, decel_zone_m=decel_zone_m,
                max_samples=max_samples,
                seed=seed,
            )
            _write_payload(path, payload)
    return payload
