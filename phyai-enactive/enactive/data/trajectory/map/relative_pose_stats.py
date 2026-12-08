import json
import multiprocessing as mp
import os
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm


RELPOSE_STATS_FILENAME = "meta/relative_pose.json"
RELPOSE_STATS_VERSION = 1
RELPOSE_KEY = "drone_relative_pose_understander_to_generator"
_RELPOSE_DATASET = None
_RELPOSE_STATE_KEY = None


def _stats_path(ds_path: Path) -> Path:
    return ds_path / RELPOSE_STATS_FILENAME


def relative_pose_local_4d(generator_state: torch.Tensor, understander_state: torch.Tensor) -> torch.Tensor:
    src = generator_state[:4]
    tgt = understander_state[:4]

    dx = tgt[0] - src[0]
    dy = tgt[1] - src[1]
    dz = tgt[2] - src[2]

    yaw_src_deg = src[3]
    yaw_src_rad = torch.deg2rad(yaw_src_deg)
    cos_a = torch.cos(-yaw_src_rad)
    sin_a = torch.sin(-yaw_src_rad)

    dx_local = dx * cos_a - dy * sin_a
    dy_local = dx * sin_a + dy * cos_a

    dyaw = tgt[3] - src[3]
    dyaw = torch.remainder(dyaw + 180.0, 360.0) - 180.0
    return torch.stack([dx_local, dy_local, dz, dyaw], dim=0)


def get_relpose_default_max_samples() -> int:
    raw = os.getenv("RELPOSE_STATS_MAX_SAMPLES")
    if not raw:
        return 200000
    try:
        return int(raw)
    except Exception:
        return 200000


def get_relpose_default_workers() -> int:
    worker_env = os.getenv("RELPOSE_STATS_WORKERS")
    if not worker_env:
        worker_env = os.getenv("TRAJ_STATS_WORKERS")
    if worker_env:
        try:
            return max(1, int(worker_env))
        except Exception:
            return 1
    cpu_count = os.cpu_count() or 1
    return max(1, cpu_count // 2)


def _compute_relpose_chunk(index_range: tuple[int, int]) -> np.ndarray | None:
    global _RELPOSE_DATASET, _RELPOSE_STATE_KEY
    dataset = _RELPOSE_DATASET
    state_key = _RELPOSE_STATE_KEY
    if dataset is None or state_key is None:
        return None

    start_idx, end_idx = index_range
    local_relpose = []
    all_steps = dataset.all_steps
    last_trajectory_id = None

    for idx in range(start_idx, end_idx):
        trajectory_id, base_index = all_steps[idx]
        try:
            if trajectory_id != last_trajectory_id:
                dataset.get_trajectory_data(trajectory_id)
                last_trajectory_id = trajectory_id
            state_seq = dataset.get_state_or_action(trajectory_id, "state", state_key, base_index)
            state_t = torch.as_tensor(state_seq, dtype=torch.float32)
            if state_t.ndim < 2 or state_t.shape[0] < 2 or state_t.shape[-1] < 4:
                continue
            relpose = relative_pose_local_4d(state_t[0, :4], state_t[1, :4])
            local_relpose.append(relpose.numpy())
        except Exception:
            continue

    if not local_relpose:
        return None
    return np.stack(local_relpose, axis=0)


def load_relative_pose_stats(ds_path: Path) -> dict | None:
    stats_path = _stats_path(ds_path)
    if not stats_path.exists():
        return None
    try:
        with open(stats_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if payload.get("version", 0) != RELPOSE_STATS_VERSION:
            return None
        stats = payload.get("stats", payload)
        min_v = stats.get("min")
        max_v = stats.get("max")
        if not isinstance(min_v, list) or not isinstance(max_v, list):
            return None
        if len(min_v) < 4 or len(max_v) < 4:
            return None
        return {
            "min": min_v,
            "max": max_v,
            "mean": stats.get("mean"),
            "std": stats.get("std"),
            "q01": stats.get("q01"),
            "q99": stats.get("q99"),
            "num_samples": stats.get("num_samples"),
        }
    except Exception:
        return None


def save_relative_pose_stats(ds_path: Path, stats: dict) -> None:
    stats_path = _stats_path(ds_path)
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": RELPOSE_STATS_VERSION,
        "key": RELPOSE_KEY,
        "stats": stats,
    }
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def compute_relative_pose_stats_from_dataset(dataset, max_samples: int | None = None) -> dict | None:
    if max_samples is None:
        max_samples = get_relpose_default_max_samples()

    ds_len = len(dataset)
    target_len = ds_len if max_samples <= 0 else min(ds_len, max_samples)
    ds_path = getattr(dataset, "dataset_path", "unknown")

    workers = get_relpose_default_workers()

    state_keys = getattr(dataset, "modality_keys", {}).get("state", [])
    if not state_keys:
        return None
    state_key = state_keys[0]

    if workers <= 1 or target_len < 2048:
        relpose_list = []
        all_steps = islice(dataset.all_steps, target_len)
        last_trajectory_id = None
        for trajectory_id, base_index in tqdm(all_steps, total=target_len, desc=f"[relpose_stats] {ds_path}"):
            try:
                if trajectory_id != last_trajectory_id:
                    dataset.get_trajectory_data(trajectory_id)
                    last_trajectory_id = trajectory_id
                state_seq = dataset.get_state_or_action(trajectory_id, "state", state_key, base_index)
                state_t = torch.as_tensor(state_seq, dtype=torch.float32)
                if state_t.ndim < 2 or state_t.shape[0] < 2 or state_t.shape[-1] < 4:
                    continue
                relpose = relative_pose_local_4d(state_t[0, :4], state_t[1, :4])
                relpose_list.append(relpose.numpy())
            except Exception:
                continue
        if not relpose_list:
            return None
        arr = np.stack(relpose_list, axis=0)
    else:
        start_method = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
        if start_method != "fork":
            relpose_list = []
            all_steps = islice(dataset.all_steps, target_len)
            last_trajectory_id = None
            for trajectory_id, base_index in tqdm(all_steps, total=target_len, desc=f"[relpose_stats] {ds_path}"):
                try:
                    if trajectory_id != last_trajectory_id:
                        dataset.get_trajectory_data(trajectory_id)
                        last_trajectory_id = trajectory_id
                    state_seq = dataset.get_state_or_action(trajectory_id, "state", state_key, base_index)
                    state_t = torch.as_tensor(state_seq, dtype=torch.float32)
                    if state_t.ndim < 2 or state_t.shape[0] < 2 or state_t.shape[-1] < 4:
                        continue
                    relpose = relative_pose_local_4d(state_t[0, :4], state_t[1, :4])
                    relpose_list.append(relpose.numpy())
                except Exception:
                    continue
            if not relpose_list:
                return None
            arr = np.stack(relpose_list, axis=0)
        else:
            global _RELPOSE_DATASET, _RELPOSE_STATE_KEY
            _RELPOSE_DATASET = dataset
            _RELPOSE_STATE_KEY = state_key
            chunk_size = max(1, target_len // (workers * 8))
            ranges = [(start, min(start + chunk_size, target_len)) for start in range(0, target_len, chunk_size)]

            ctx = mp.get_context(start_method)
            chunks = []
            try:
                with ctx.Pool(processes=workers) as pool:
                    results = pool.imap_unordered(_compute_relpose_chunk, ranges, chunksize=1)
                    for res in tqdm(results, total=len(ranges), desc=f"[relpose_stats] {ds_path}"):
                        if res is not None and res.size > 0:
                            chunks.append(res)
            finally:
                _RELPOSE_DATASET = None
                _RELPOSE_STATE_KEY = None

            if not chunks:
                return None
            arr = np.concatenate(chunks, axis=0)

    if arr.size == 0:
        return None

    if max_samples > 0 and arr.shape[0] > max_samples:
        arr = arr[:max_samples]

    return {
        "max": arr.max(axis=0).tolist(),
        "min": arr.min(axis=0).tolist(),
        "mean": arr.mean(axis=0).tolist(),
        "std": arr.std(axis=0).tolist(),
        "q01": np.quantile(arr, 0.01, axis=0).tolist(),
        "q99": np.quantile(arr, 0.99, axis=0).tolist(),
        "num_samples": int(arr.shape[0]),
    }


def get_or_compute_relative_pose_stats(dataset, max_samples: int | None = None, force_recompute: bool = False) -> dict | None:
    ds_path = getattr(dataset, "dataset_path", None)
    if ds_path is None:
        return None
    ds_path = Path(ds_path)

    if not force_recompute:
        cached = load_relative_pose_stats(ds_path)
        if cached is not None:
            return cached

    computed = compute_relative_pose_stats_from_dataset(dataset, max_samples=max_samples)
    if computed is None:
        return None
    save_relative_pose_stats(ds_path, computed)
    return computed
