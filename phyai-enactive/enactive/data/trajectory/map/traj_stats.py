# find ./datasets/InternData-N1/exp -type f -path '*/meta/traj_stats.json' -delete

import json
import multiprocessing as mp
import os
from functools import partial
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from enactive.core.common.file_lock import FileLock
from enactive.core.common.trajectory_ops import relative_deltas_to_absolute


TRAJ_STATS_VERSION = 4


def _compute_window_traj(rel_window: np.ndarray) -> np.ndarray:
    return relative_deltas_to_absolute(rel_window)


def _compute_traj_stats_from_parquet(
    parquet_path: str,
    window_size: int,
) -> dict | None:
    """Returns dict with 'trajectories': list of (window_size, 4) arrays preserving per-step structure."""
    try:
        df = pd.read_parquet(parquet_path, columns=["action"])
    except Exception:
        return None
    if df.empty:
        return None
    try:
        action_seq = np.asarray(df["action"].tolist(), dtype=np.float32)
    except Exception:
        return None
    if action_seq.size == 0 or action_seq.shape[0] == 0:
        return None
    rel = action_seq[:, :4]
    if rel.shape[0] == 0:
        return None

    if window_size <= 0:
        window_size = 32

    seq_len = rel.shape[0]
    trajectories = []
    if seq_len <= window_size:
        traj = _compute_window_traj(rel)
        # Pad short trajectories to window_size
        if traj.shape[0] < window_size:
            pad = np.tile(traj[-1:], (window_size - traj.shape[0], 1))
            traj = np.concatenate([traj, pad], axis=0)
        trajectories.append(traj)
    else:
        for start in range(0, seq_len - window_size + 1):
            rel_window = rel[start : start + window_size]
            traj = _compute_window_traj(rel_window)
            trajectories.append(traj)

    if not trajectories:
        return None
    return {"trajectories": trajectories}


def _traj_stats_path(ds_path: Path) -> Path:
    return ds_path / "meta" / "traj_stats.json"


def load_traj_stats(ds_path: Path) -> dict | None:
    """Load traj_stats.json. Returns dict with min, max, q01, q99, mean, std or None."""
    traj_path = _traj_stats_path(ds_path)
    if not traj_path.exists():
        return None
    try:
        with open(traj_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if "traj" in payload:
            payload = payload["traj"]
        payload_version = payload.get("version", 1)
        payload_window = payload.get("window_size")
        expected_window = get_traj_window_size()
        if payload_version != TRAJ_STATS_VERSION or payload_window != expected_window:
            return None
        required = ("min", "max", "q01", "q99", "mean", "std")
        if all(k in payload for k in required):
            return {k: payload[k] for k in required}
    except Exception:
        return None
    return None


def save_traj_stats(ds_path: Path, stats: dict) -> None:
    traj_path = _traj_stats_path(ds_path)
    traj_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": TRAJ_STATS_VERSION,
        "window_size": get_traj_window_size(),
    }
    payload.update(stats)
    with open(traj_path, "w", encoding="utf-8") as f:
        json.dump(payload, f)


def _iter_parquet_files(ds_path: Path) -> Iterable[Path]:
    return sorted(ds_path.glob("data/*/*.parquet"))


def get_default_workers() -> int:
    worker_env = os.getenv("TRAJ_STATS_WORKERS")
    if worker_env:
        return max(1, int(worker_env))
    cpu_count = os.cpu_count() or 1
    return max(1, cpu_count // 2)


def get_traj_window_size() -> int:
    window_env = os.getenv("TRAJ_STATS_WINDOW")
    if window_env:
        try:
            return max(1, int(window_env))
        except Exception:
            pass
    return 32


def compute_traj_stats_from_parquets(ds_path: Path) -> dict | None:
    """Compute per-step trajectory statistics (shape (T, 4)) from all parquets."""
    parquet_files = list(_iter_parquet_files(ds_path))
    if not parquet_files:
        return None

    workers = get_default_workers()
    window_size = get_traj_window_size()
    start_method = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
    ctx = mp.get_context(start_method)

    all_trajs = []
    with ctx.Pool(processes=workers) as pool:
        results = pool.imap_unordered(
            partial(_compute_traj_stats_from_parquet, window_size=window_size),
            [str(p) for p in parquet_files],
            chunksize=1,
        )
        for res in tqdm(results, total=len(parquet_files), desc=f"[traj_stats] {ds_path}"):
            if res is None:
                continue
            all_trajs.extend(res["trajectories"])

    if not all_trajs:
        return None

    # (N, window_size, 4) — preserve per-step structure
    all_trajs = np.stack(all_trajs, axis=0)
    # Per-step stats: axis=0 aggregates across samples → shape (window_size, 4)
    return {
        "per_step": True,
        "min": np.min(all_trajs, axis=0).tolist(),
        "max": np.max(all_trajs, axis=0).tolist(),
        "q01": np.percentile(all_trajs, 1, axis=0).tolist(),
        "q99": np.percentile(all_trajs, 99, axis=0).tolist(),
        "mean": np.mean(all_trajs, axis=0).tolist(),
        "std": np.std(all_trajs, axis=0).tolist(),
    }


def get_or_compute_traj_stats(ds_path: Path) -> dict | None:
    """Load cached traj_stats or compute from parquets. Returns full stats dict."""
    cached = load_traj_stats(ds_path)
    if cached is not None:
        return cached

    traj_path = _traj_stats_path(ds_path)
    traj_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = str(traj_path) + ".lock"
    with FileLock(lock_path):
        cached = load_traj_stats(ds_path)
        if cached is not None:
            return cached
        computed = compute_traj_stats_from_parquets(ds_path)
        if computed is None:
            return None
        save_traj_stats(ds_path, computed)
        return computed
