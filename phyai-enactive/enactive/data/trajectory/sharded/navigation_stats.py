"""Prepare only missing task statistics, reusing raw caches and replay labels."""

from __future__ import annotations

import hashlib
import json
import logging
import multiprocessing
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from enactive.core.common.artifacts import file_sha256
from enactive.core.common.navigation_normalization import NavigationStats, navigation_task
from enactive.data.adapters import get_dataset_adapter
from .norm_audit import _atomic_write_json
from .stats import RunningStats, load_norm_stats


def _replay_file_signature(path: Path) -> tuple[int, int, int, int, int]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _horizon_stats(state: dict, index: int) -> RunningStats:
    """Slice a raw [H,4] accumulator into a [4] accumulator without rebinning."""
    if state["shape"] != [16, 4]:
        raise ValueError(f"Raw navigation statistics must have shape [16,4], got {state['shape']}")
    item = {**state, "shape": [4]}
    for key in ("mean", "mean_of_squares", "min", "max"):
        item[key] = state[key][index]
    for key in ("flat_histograms", "flat_bin_edges"):
        item[key] = state[key][index * 4:(index + 1) * 4]
    return RunningStats.from_state_dict(item)


def _statistics(accumulator: RunningStats) -> dict:
    # A horizon can have a single valid target. It still defines a legitimate
    # constant range; RunningStats' sample-variance API requires two samples.
    state = accumulator.state_dict()
    if state["count"] == 1:
        value = np.asarray(state["min"], dtype=np.float32)
        return {"min": value, "max": value, "q01": value, "q99": value}
    result = accumulator.get_statistics()
    constant = result["min"] == result["max"]
    for key in ("q01", "q99"):
        result[key] = np.where(constant, result["min"], result[key])
    return result


def _replay_rows(records, horizon, max_steps):
    count = 0
    for rec in records:
        pose = np.asarray(rec["state_xyzyaw"], dtype=np.float64)
        chunk = np.asarray(rec["teacher_action_chunk"], dtype=np.float64)
        weights = np.asarray(rec["loss_weights"], dtype=np.float64).reshape(-1)
        if pose.shape != (4,) or chunk.ndim != 2 or chunk.shape[1] != 4:
            raise ValueError("Replay navigation statistics require state [4] and action [H,4]")
        if not np.isfinite(pose).all() or not np.isfinite(chunk).all() or not np.isfinite(weights).all():
            raise ValueError("Replay statistics require finite physical labels and weights")
        # State and each action slot are separate ordered streams. The fifth
        # column is validity, not a sample weight (matching the replay contract).
        row = np.zeros((horizon + 1, 5), dtype=np.float64)
        row[0, :4], row[0, 4] = pose, 1.0
        length = min(horizon, len(chunk), len(weights))
        row[1:length + 1, :4] = chunk[:length]
        row[1:length + 1, 4] = weights[:length] > 0
        yield row
        count += 1
        if max_steps > 0 and count >= max_steps:
            break
    if not count:
        raise ValueError("No valid replay records for navigation statistics")


def _replay_slot_accumulator(args):
    path, count, horizon, slot = args
    rows = np.memmap(path, mode="r", dtype=np.float64, shape=(count, horizon + 1, 5))
    stats = RunningStats()
    for row in rows[:, slot]:
        if row[4] > 0:
            stats.update(row[None, :4])
    return stats.state_dict()


def replay_accumulators(records, *, horizon: int = 16, max_steps: int = 0,
                        workers: int | None = None) -> tuple[dict, int]:
    workers = min(max(1, int(workers or 1)), horizon + 1)
    rows = _replay_rows(records, horizon, max_steps)
    count = 0
    if workers == 1:
        accumulators = [RunningStats() for _ in range(horizon + 1)]
        for row in rows:
            for stats, value in zip(accumulators, row):
                if value[4] > 0:
                    stats.update(value[None, :4])
            count += 1
        values = [stats.state_dict() for stats in accumulators]
    else:
        # Parse JSON once and share only compact physical values, never image
        # payloads or Python record dictionaries. Temporary storage is bounded
        # on the Python heap and removed even if a worker fails.
        with tempfile.TemporaryDirectory(prefix="enactive-replay-stats-") as directory:
            path = str(Path(directory) / "rows.bin")
            buffer = np.empty((4096, horizon + 1, 5), dtype=np.float64)
            with open(path, "wb") as stream:
                for row in rows:
                    buffer[count % len(buffer)] = row
                    count += 1
                    if count % len(buffer) == 0:
                        buffer.tofile(stream)
                if count % len(buffer):
                    buffer[:count % len(buffer)].tofile(stream)
            logging.getLogger(__name__).info(
                "Replay statistics: %d records packed; %d ordered streams on %d workers",
                count, horizon + 1, workers,
            )
            with ProcessPoolExecutor(max_workers=workers,
                                     mp_context=multiprocessing.get_context("spawn")) as pool:
                values = list(pool.map(_replay_slot_accumulator,
                                       [(path, count, horizon, i) for i in range(horizon + 1)]))
    return {"state": values[0], "actions": values[1:]}, count


def prepare_task_statistics(
    config: dict, task: str, *, output_dir=None, cache_dir=None, max_steps=None,
    workers=None, generator_memory_size=None, understander_memory_size=None,
    understander_sampling_config=None,
) -> tuple[NavigationStats, dict]:
    from enactive.data.dagger.dataset import iter_dagger_records
    from enactive.data.dagger.replay import resolve_dagger_jsonl
    from .builder import (
        _enactive_norm_stats_file_lock, _ensure_enactive_norm_stats_files_local,
        _prepare_enactive_transform_metadata, _resolve_enactive_norm_stats_cache_dir,
        _resolve_enactive_norm_stats_workers,
    )
    from .factory import load_config

    navigation_task(task)
    max_steps = int(max_steps if max_steps is not None else os.getenv("ENACTIVE_NORM_STATS_MAX_STEPS", "0"))
    if max_steps < 0:
        raise ValueError("Navigation statistics max_steps must be nonnegative")
    cache = _resolve_enactive_norm_stats_cache_dir(cache_dir=cache_dir, output_dir=output_dir)
    unique = {}
    for source in config["datasets"]:
        if source.get("navigation_task") != task:
            continue
        source = {k: v for k, v in source.items() if k not in {"sample_fraction", "step_selection"}}
        source["path"] = str(Path(source["path"]).expanduser().resolve())
        unique[json.dumps(source, sort_keys=True)] = source
    entries = [unique[key] for key in sorted(unique)]
    raw = [e for e in entries if get_dataset_adapter(e["adapter"]).builder == "canonical_sharded"]
    replay = [e for e in entries if e["adapter"] == "dagger_replay"]
    states, actions = [], [[] for _ in range(16)]
    audit = {"navigation_task": task, "datasets": []}
    if raw:
        raw_config = {**config, "datasets": raw}
        mixture = load_config(raw_config)
        metadata = _prepare_enactive_transform_metadata(
            None, dataset_cfg=raw_config, enactive_cfg=mixture, traj_repr="step_delta",
            action_horizon=16, is_main_process=True,
            understander_sampling_config=understander_sampling_config,
            generator_memory_size=generator_memory_size, understander_memory_size=understander_memory_size,
            canonical_action_horizon=16,
        )
        raw_audit = _ensure_enactive_norm_stats_files_local(
            enactive_cfg=mixture, transform_metadata=metadata, output_dir=output_dir,
            is_main_process=True, cache_dir=cache, max_steps=max_steps, workers=workers,
        )
        audit["datasets"].extend(raw_audit["datasets"])
        for source in raw_audit["datasets"]:
            stats = load_norm_stats(source["norm_stats_path"])["DRONE"]
            states.append(RunningStats.from_state_dict(stats["state"]["_running_state"]))
            for index in range(16):
                actions[index].append(_horizon_stats(stats["action"]["_running_state"], index))
    for entry in replay:
        path = resolve_dagger_jsonl(Path(entry["path"]))
        source_signature = _replay_file_signature(path)
        identity = {
            "schema": "navigation_replay_stats_v3",
            "trajectory_representation": "step_delta",
            "sha256": file_sha256(path),
            "horizon": 16,
            "correction_only": bool(entry.get("correction_only", False)),
            "max_steps": max_steps,
        }
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        target = Path(cache) / "navigation_replay" / f"{digest}.json"
        with _enactive_norm_stats_file_lock(target):
            if target.exists():
                payload = json.loads(target.read_text())
                if payload["identity"] != identity:
                    raise ValueError(f"Replay statistics cache identity mismatch: {target}")
                status = "existing"
            else:
                accumulators, count = replay_accumulators(
                    iter_dagger_records(path, correction_only=identity["correction_only"], resolve_resources=False,
                                        trajectory_representation=identity["trajectory_representation"]),
                    horizon=identity["horizon"],
                    max_steps=max_steps,
                    workers=_resolve_enactive_norm_stats_workers(workers),
                )
                payload = {"identity": identity, "accumulators": accumulators, "count": count}
                status = "computed"
            if _replay_file_signature(path) != source_signature:
                raise RuntimeError(f"DAgger replay changed while preparing navigation statistics: {path}")
            if status == "computed":
                _atomic_write_json(target, payload)
        accumulators = payload["accumulators"]
        states.append(RunningStats.from_state_dict(accumulators["state"]))
        for index, value in enumerate(accumulators["actions"]):
            if value["count"]:
                actions[index].append(RunningStats.from_state_dict(value))
        audit["datasets"].append({"dataset_path": str(path), "norm_stats_path": str(target),
                                  "status": status, "processed_steps": payload["count"]})
    if not states or not any(actions):
        raise ValueError(f"No usable physical state/action records for task {task!r}")
    state = _statistics(RunningStats.merge(*states))
    per_step = [_statistics(RunningStats.merge(*items)) for items in actions if items]
    stats = NavigationStats.from_dict({
        "state": {"min": state["min"], "max": state["max"]},
        "action": {"q01": np.min([s["q01"] for s in per_step], axis=0),
                   "q99": np.max([s["q99"] for s in per_step], axis=0)},
    })
    return stats, audit
