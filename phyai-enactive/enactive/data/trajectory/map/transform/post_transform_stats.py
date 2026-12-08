# -*- coding: utf-8 -*-
"""CE-specific computation of post-transform action statistics.

Caches statistics by action/key-action horizon for the active transform to
install in dataset metadata.
"""
from __future__ import annotations

import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm

from enactive.core.common.file_lock import FileLock
from enactive.data.trajectory.map.dataset import LeRobotSingleDataset
from enactive.data.trajectory.map.embodiment_tags import EmbodimentTag
from enactive.data.trajectory.map.post_transform_action_stats import (
    POST_TRANSFORM_ACTION_STATS_VERSION,
    _path_xy_stats,
    action_path_xy_length,
    _load_payload_from_path,
    _write_payload,
    sample_axis_statistics,
)
from enactive.data.trajectory.map.transform.base import ComposedModalityTransform
from enactive.data.trajectory.map.transform.action_interpolate import (
    ActionInterpolateTransform,
)


_THREAD_LOCAL = threading.local()


def _build_action_only_ce_dataset(
    dataset_path: str | Path,
    use_absolute_trajectory: bool,
    action_horizon: int,
    key_action_horizon: int,
):
    from enactive.data.trajectory.map.data_configs.enactive_ce_data_config import EnactiveCEDataConfig

    cfg = EnactiveCEDataConfig()
    cfg.action_horizon = int(action_horizon)
    cfg.key_action_horizon = int(key_action_horizon)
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
            "trajectory_representation": "chunk_anchor" if use_absolute_trajectory else "step_delta",
        }
    )
    action_cfg = {"action": cfg.modality_configs["action"]}
    transforms = ComposedModalityTransform(
        transforms=[
            ActionInterpolateTransform(
                apply_to=action_cfg["action"].modality_keys,
                action_horizon=action_horizon,
                hist_action_horizon=key_action_horizon,
                use_absolute_trajectory=use_absolute_trajectory,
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


def _collect_post_transform_action_stats_chunk(
    dataset_path: str,
    indices: list[int],
    action_horizon: int,
    key_action_horizon: int,
):
    cache_key = (dataset_path, action_horizon, key_action_horizon)
    rel_cache = getattr(_THREAD_LOCAL, "ce_rel_cache", {})
    abs_cache = getattr(_THREAD_LOCAL, "ce_abs_cache", {})

    ds_rel = rel_cache.get(cache_key)
    if ds_rel is None:
        ds_rel = _build_action_only_ce_dataset(
            dataset_path=dataset_path,
            use_absolute_trajectory=False,
            action_horizon=action_horizon,
            key_action_horizon=key_action_horizon,
        )
        rel_cache[cache_key] = ds_rel
        _THREAD_LOCAL.ce_rel_cache = rel_cache

    ds_abs = abs_cache.get(cache_key)
    if ds_abs is None:
        ds_abs = _build_action_only_ce_dataset(
            dataset_path=dataset_path,
            use_absolute_trajectory=True,
            action_horizon=action_horizon,
            key_action_horizon=key_action_horizon,
        )
        abs_cache[cache_key] = ds_abs
        _THREAD_LOCAL.ce_abs_cache = abs_cache

    rel_all = []
    abs_all = []
    for index in indices:
        rel = np.asarray(ds_rel[index]["action.delta_pose"][:-1, :4], dtype=np.float32)
        abs_pose = np.asarray(ds_abs[index]["action.abs_pose"][:-1, :4], dtype=np.float32)
        rel_all.append(rel)
        abs_all.append(abs_pose)

    rel_all = np.concatenate(rel_all, axis=0) if rel_all else np.zeros((0, 4), dtype=np.float32)
    abs_all = np.stack(abs_all, axis=0) if abs_all else np.zeros((0, action_horizon, 4), dtype=np.float32)
    return rel_all, abs_all


def compute_post_transform_action_stats_for_ce(
    dataset_path: str | Path,
    action_horizon: int,
    key_action_horizon: int,
    max_samples: int = 200000,
    seed: int = 42,
    num_workers: int | None = None,
) -> dict:
    ds_ref = _build_action_only_ce_dataset(
        dataset_path=dataset_path,
        use_absolute_trajectory=False,
        action_horizon=action_horizon,
        key_action_horizon=key_action_horizon,
    )
    total_steps = len(ds_ref)
    if max_samples and max_samples > 0 and max_samples < total_steps:
        rng = random.Random(seed)
        indices = sorted(rng.sample(range(total_steps), max_samples))
    else:
        indices = list(range(total_steps))

    if num_workers is None or num_workers <= 0:
        num_workers = min(8, max(1, os.cpu_count() or 1))
    num_workers = max(1, num_workers)

    chunk_size = min(2048, max(256, len(indices) // (num_workers * 64)))
    chunks = [indices[i : i + chunk_size] for i in range(0, len(indices), chunk_size)]

    rel_chunks = []
    abs_chunks = []
    path_lengths = []
    with ThreadPoolExecutor(max_workers=num_workers) as ex:
        future_to_chunk_size = {
            ex.submit(
                _collect_post_transform_action_stats_chunk,
                str(dataset_path),
                chunk,
                action_horizon,
                key_action_horizon,
            ): len(chunk)
            for chunk in chunks
            if chunk
        }
        progress = tqdm(
            total=len(indices),
            desc=f"[post_transform_stats] {Path(dataset_path).name}",
            unit="samples",
        )
        for fut in as_completed(future_to_chunk_size):
            rel_chunk, abs_chunk = fut.result()
            if rel_chunk.size > 0:
                rel_chunks.append(rel_chunk)
                rel_windows = rel_chunk.reshape(-1, action_horizon, rel_chunk.shape[-1])
                path_lengths.extend(action_path_xy_length(window) for window in rel_windows)
            if abs_chunk.size > 0:
                abs_chunks.append(abs_chunk)
            progress.update(future_to_chunk_size[fut])
        progress.close()

    rel_all = np.concatenate(rel_chunks, axis=0)
    abs_all = np.concatenate(abs_chunks, axis=0)

    return {
        "version": POST_TRANSFORM_ACTION_STATS_VERSION,
        "transform": "ce_action_interpolate_v1",
        "window_size": int(action_horizon),
        "key_action_horizon": int(key_action_horizon),
        "num_samples": len(indices),
        "seed": int(seed),
        "action": {
            "delta_pose": sample_axis_statistics(rel_all),
            "abs_pose": sample_axis_statistics(abs_all),
        },
        "path_xy": _path_xy_stats(path_lengths),
    }


def get_or_compute_post_transform_action_stats_for_ce(
    dataset_path: str | Path,
    action_horizon: int,
    key_action_horizon: int,
    max_samples: int = 50000,
    seed: int = 42,
    num_workers: int | None = None,
    wait_timeout_sec: int = 43200,
    poll_interval_sec: float = 2.0,
):
    path = Path(dataset_path) / "meta" / (
        f"post_transform_action_stats_ce_h{int(action_horizon)}_k{int(key_action_horizon)}.json"
    )

    def load_cached():
        payload = _load_payload_from_path(path)
        if (payload is not None
                and payload.get("transform") == "ce_action_interpolate_v1"
                and payload.get("window_size") == int(action_horizon)
                and payload.get("key_action_horizon") == int(key_action_horizon)
                and isinstance(payload.get("path_xy"), dict)):
            return payload
        return None

    payload = load_cached()
    if payload is not None:
        return payload
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1 and rank != 0:
        start_t = time.monotonic()
        while (time.monotonic() - start_t) < wait_timeout_sec:
            payload = load_cached()
            if payload is not None:
                return payload
            time.sleep(poll_interval_sec)
        raise TimeoutError(f"Timed out waiting for post-transform action stats: {path}")

    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + ".lock"):
        payload = load_cached()
        if payload is None:
            payload = compute_post_transform_action_stats_for_ce(
                dataset_path=dataset_path,
                action_horizon=action_horizon,
                key_action_horizon=key_action_horizon,
                max_samples=max_samples,
                seed=seed,
                num_workers=num_workers,
            )
            _write_payload(path, payload)
    return payload
