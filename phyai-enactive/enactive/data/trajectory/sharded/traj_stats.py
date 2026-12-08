"""Run-local post-transform trajectory statistics for sharded navigation data."""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import timedelta
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch.distributed as dist

from enactive.core.common.trajectory_ops import relative_deltas_to_absolute

from .dataset import ShardedEpisodeDataset
from .episode_loader import LeRobotEpisodeLoader
from .factory import _resolve_dataset_type_config
from .norm_contract import stable_sha256
from .stats import RunningStats

logger = logging.getLogger(__name__)

TRAJ_STATS_FILENAME = "traj_stats.json"
TRAJ_STATS_PIPELINE = "post_transform_relative_trajectory"
TRAJ_STATS_COORDINATE_FRAME = "chunk_start_local"
TRAJ_STATS_FIELDS = ("min", "max", "q01", "q99", "mean", "std")


def build_trajectory_stats_identity(
    *,
    action_horizon: int,
    trajectory_representation: str,
    source_plans: list[dict[str, Any]],
) -> dict[str, Any]:
    representation = str(trajectory_representation).strip().lower()
    if representation != "step_delta":
        raise NotImplementedError(
            "run-local trajectory stats support only trajectory_representation="
            f"'step_delta', got {representation!r}"
        )
    identity = {
        "pipeline": TRAJ_STATS_PIPELINE,
        "action_horizon": int(action_horizon),
        "trajectory_representation": representation,
        "coordinate_frame": TRAJ_STATS_COORDINATE_FRAME,
        "sources": [
            {
                "path": str(plan["path"]),
                "adapter": str(plan["adapter"]),
                "dataset_type": str(plan["dataset_type"]),
                "contract_sha256": str(plan["contract_sha256"]),
                "raw_count": int(plan["raw_count"]),
                "sample_fraction": float(plan["sample_fraction"]),
                "selection_seed": int(plan["selection_seed"]),
                "expected_count": int(plan["expected_count"]),
            }
            for plan in source_plans
        ],
    }
    return {**identity, "fingerprint": stable_sha256(identity)}


def _as_action_array(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    action = np.asarray(value)
    if action.ndim != 2 or action.shape[1] < 4:
        raise ValueError(
            "post-transform action must have shape [horizon, >=4], "
            f"got {action.shape}"
        )
    if not np.isfinite(action[:, :4]).all():
        raise ValueError("post-transform action contains NaN or Inf")
    return action[:, :4]


def _compute_source_worker(
    ds_cfg,
    transform_metadata: dict[str, Any],
    shard_size: int,
    seed: int,
    worker_rank: int,
    num_workers: int,
    action_horizon: int,
) -> tuple[int, dict[str, Any]]:
    ds_type_config = _resolve_dataset_type_config(ds_cfg, transform_metadata)
    loader = LeRobotEpisodeLoader(ds_cfg.path)
    dataset = ShardedEpisodeDataset(
        loader=loader,
        step_extractor=ds_type_config.stats_extractor,
        embodiment_id=ds_type_config.embodiment_id,
        transforms=ds_type_config.stats_transforms,
        shard_size=shard_size,
        shuffle=False,
        seed=seed,
        rank=worker_rank,
        world_size=num_workers,
        pad_across_ranks=False,
        sample_fraction=float(ds_cfg.sample_fraction),
        step_index_path=getattr(ds_cfg, "step_index_path", None),
    )

    running = RunningStats()
    buffer: list[np.ndarray] = []
    count = 0
    for shard_plan in dataset.scheduler.worker_shards():
        for sample in dataset._load_shard_raw(shard_plan):
            for transform in dataset.transforms:
                sample = transform(sample)
            action = _as_action_array(sample.get("action"))
            if action.shape[0] != int(action_horizon):
                raise ValueError(
                    "post-transform action horizon mismatch: "
                    f"dataset={ds_cfg.path}, expected={action_horizon}, "
                    f"actual={action.shape[0]}"
                )
            buffer.append(relative_deltas_to_absolute(action))
            count += 1
            if len(buffer) >= 1024:
                running.update(np.stack(buffer, axis=0))
                buffer.clear()
    if buffer:
        running.update(np.stack(buffer, axis=0))
    return count, running.state_dict() if count else {}


def compute_source_trajectory_stats(
    *,
    ds_cfg,
    transform_metadata: dict[str, Any],
    shard_size: int,
    seed: int,
    workers: int,
    action_horizon: int,
    expected_count: int,
) -> RunningStats:
    start = time.time()
    partials: list[RunningStats] = []
    processed = 0
    if int(workers) == 1:
        count, state = _compute_source_worker(
            ds_cfg,
            transform_metadata,
            shard_size,
            seed,
            0,
            1,
            action_horizon,
        )
        processed += count
        if state:
            partials.append(RunningStats.from_state_dict(state))
    else:
        ctx = get_context("spawn")
        with ProcessPoolExecutor(max_workers=int(workers), mp_context=ctx) as executor:
            futures = [
                executor.submit(
                    _compute_source_worker,
                    ds_cfg,
                    transform_metadata,
                    shard_size,
                    seed,
                    worker_rank,
                    int(workers),
                    action_horizon,
                )
                for worker_rank in range(int(workers))
            ]
            for done, future in enumerate(as_completed(futures), start=1):
                count, state = future.result()
                processed += count
                if state:
                    partials.append(RunningStats.from_state_dict(state))
                elapsed = max(time.time() - start, 1e-6)
                logger.info(
                    "[traj_stats] source progress: path=%s workers=%d/%d "
                    "samples=%d/%d rate=%.0f samples/s",
                    ds_cfg.path,
                    done,
                    workers,
                    processed,
                    expected_count,
                    processed / elapsed,
                )
    if processed != int(expected_count):
        raise RuntimeError(
            "trajectory-stats scan did not process the expected source count: "
            f"path={ds_cfg.path}, processed={processed}, expected={expected_count}"
        )
    if not partials:
        raise ValueError(f"trajectory-stats scan produced no samples: {ds_cfg.path}")
    return RunningStats.merge(*partials)


def _json_statistics(running: RunningStats) -> tuple[int, dict[str, Any]]:
    raw = running.get_statistics()
    count = int(raw.pop("count"))
    return count, {
        key: np.asarray(raw[key], dtype=np.float32).tolist()
        for key in TRAJ_STATS_FIELDS
    }


def compute_trajectory_stats_payload(
    *,
    identity: dict[str, Any],
    source_plans: list[dict[str, Any]],
    transform_metadata: dict[str, Any],
    shard_size: int,
    action_horizon: int,
) -> dict[str, Any]:
    source_entries: list[dict[str, Any]] = []
    source_running: list[RunningStats] = []
    for plan in source_plans:
        running = compute_source_trajectory_stats(
            ds_cfg=plan["dataset"],
            transform_metadata=transform_metadata,
            shard_size=shard_size,
            seed=int(plan["seed"]),
            workers=int(plan["workers"]),
            action_horizon=action_horizon,
            expected_count=int(plan["expected_count"]),
        )
        count, stats = _json_statistics(running)
        source_entries.append(
            {
                "path": str(plan["path"]),
                "adapter": str(plan["adapter"]),
                "dataset_type": str(plan["dataset_type"]),
                "contract_sha256": str(plan["contract_sha256"]),
                "raw_count": int(plan["raw_count"]),
                "sample_fraction": float(plan["sample_fraction"]),
                "selection_seed": int(plan["selection_seed"]),
                "count": count,
                "stats": stats,
            }
        )
        source_running.append(running)

    global_count, global_stats = _json_statistics(RunningStats.merge(*source_running))
    payload = {
        "fingerprint": identity["fingerprint"],
        "pipeline": identity["pipeline"],
        "action_horizon": identity["action_horizon"],
        "trajectory_representation": identity["trajectory_representation"],
        "coordinate_frame": identity["coordinate_frame"],
        "sources": source_entries,
        "global": {"count": global_count, "stats": global_stats},
    }
    validate_trajectory_stats_payload(payload, expected_identity=identity)
    return payload


def _validate_stats_block(stats: Any, *, action_horizon: int, label: str) -> None:
    if not isinstance(stats, dict):
        raise ValueError(f"{label} stats must be a mapping")
    arrays: dict[str, np.ndarray] = {}
    for key in TRAJ_STATS_FIELDS:
        if key not in stats:
            raise ValueError(f"{label} stats missing {key}")
        array = np.asarray(stats[key], dtype=np.float64)
        if array.shape != (int(action_horizon), 4):
            raise ValueError(
                f"{label}.{key} must have shape {(int(action_horizon), 4)}, "
                f"got {array.shape}"
            )
        if not np.isfinite(array).all():
            raise ValueError(f"{label}.{key} contains NaN or Inf")
        arrays[key] = array
    if np.any(arrays["min"] > arrays["max"]):
        raise ValueError(f"{label} min exceeds max")
    if np.any(arrays["q01"] > arrays["q99"]):
        raise ValueError(f"{label} q01 exceeds q99")
    if np.any(arrays["std"] < 0):
        raise ValueError(f"{label} std is negative")


def validate_trajectory_stats_payload(
    payload: Any,
    *,
    expected_identity: dict[str, Any],
) -> None:
    if not isinstance(payload, dict):
        raise ValueError("trajectory stats payload must be a mapping")
    if "schema_version" in payload:
        raise ValueError("trajectory stats must not contain schema_version")
    for key in (
        "fingerprint",
        "pipeline",
        "action_horizon",
        "trajectory_representation",
        "coordinate_frame",
        "sources",
        "global",
    ):
        if key not in payload:
            raise ValueError(f"trajectory stats missing {key}")
    if payload["fingerprint"] != expected_identity["fingerprint"]:
        raise ValueError(
            "trajectory stats fingerprint mismatch: "
            f"stored={payload['fingerprint']}, expected={expected_identity['fingerprint']}"
        )
    for key in (
        "pipeline",
        "action_horizon",
        "trajectory_representation",
        "coordinate_frame",
    ):
        if payload[key] != expected_identity[key]:
            raise ValueError(
                f"trajectory stats {key} mismatch: "
                f"stored={payload[key]!r}, expected={expected_identity[key]!r}"
            )

    sources = payload["sources"]
    expected_sources = expected_identity["sources"]
    if not isinstance(sources, list) or len(sources) != len(expected_sources):
        raise ValueError(
            "trajectory stats source count mismatch: "
            f"stored={len(sources) if isinstance(sources, list) else 'invalid'}, "
            f"expected={len(expected_sources)}"
        )
    total_count = 0
    horizon = int(expected_identity["action_horizon"])
    for index, (source, expected) in enumerate(zip(sources, expected_sources)):
        if not isinstance(source, dict):
            raise ValueError(f"trajectory stats source[{index}] must be a mapping")
        for key in (
            "path",
            "adapter",
            "dataset_type",
            "contract_sha256",
            "raw_count",
            "sample_fraction",
            "selection_seed",
        ):
            if source.get(key) != expected[key]:
                raise ValueError(
                    f"trajectory stats source[{index}].{key} mismatch: "
                    f"stored={source.get(key)!r}, expected={expected[key]!r}"
                )
        count = int(source.get("count", 0))
        if count <= 0 or count != int(expected["expected_count"]):
            raise ValueError(
                f"trajectory stats source[{index}].count mismatch: "
                f"stored={count}, expected={expected['expected_count']}"
            )
        _validate_stats_block(
            source.get("stats"),
            action_horizon=horizon,
            label=f"sources[{index}]",
        )
        total_count += count

    global_block = payload["global"]
    if not isinstance(global_block, dict):
        raise ValueError("trajectory stats global must be a mapping")
    if int(global_block.get("count", 0)) != total_count:
        raise ValueError(
            "trajectory stats global.count must equal the sum of source counts: "
            f"stored={global_block.get('count')}, expected={total_count}"
        )
    _validate_stats_block(
        global_block.get("stats"),
        action_horizon=horizon,
        label="global",
    )


def load_trajectory_stats(
    path: str | os.PathLike[str],
    *,
    expected_identity: dict[str, Any],
) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_trajectory_stats_payload(payload, expected_identity=expected_identity)
    return payload


def save_trajectory_stats(path: str | os.PathLike[str], payload: dict[str, Any]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temp_path = Path(stream.name)
            json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, output_path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def ensure_distributed_trajectory_stats(
    *,
    output_dir: str | os.PathLike[str] | None,
    expected_identity: dict[str, Any],
    compute_payload: Callable[[], dict[str, Any]],
    rank: int,
    world_size: int,
    timeout_seconds: int = 86400,
) -> dict[str, Any]:
    if output_dir is None:
        raise ValueError("run-local trajectory stats require training output_dir")
    output_path = Path(output_dir) / TRAJ_STATS_FILENAME

    def load_or_compute() -> dict[str, Any]:
        if output_path.is_file():
            return load_trajectory_stats(
                output_path,
                expected_identity=expected_identity,
            )
        payload = compute_payload()
        validate_trajectory_stats_payload(payload, expected_identity=expected_identity)
        save_trajectory_stats(output_path, payload)
        return payload

    if int(world_size) <= 1:
        return load_or_compute()
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError(
            "distributed trajectory stats require an initialized torch.distributed "
            "process group before dataset construction"
        )

    group = dist.new_group(
        backend="gloo",
        timeout=timedelta(seconds=int(timeout_seconds)),
    )
    envelope: list[Any] = [None]
    try:
        if int(rank) == 0:
            try:
                envelope[0] = {"ok": True, "payload": load_or_compute()}
            except Exception as exc:  # propagate one failure to every rank
                envelope[0] = {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
        dist.broadcast_object_list(envelope, src=0, group=group)
        result = envelope[0]
        if not isinstance(result, dict) or not result.get("ok"):
            detail = result.get("error") if isinstance(result, dict) else repr(result)
            raise RuntimeError(f"global rank0 trajectory-stats preparation failed: {detail}")
        payload = result["payload"]
        validate_trajectory_stats_payload(payload, expected_identity=expected_identity)

        local_error: str | None = None
        if int(os.environ.get("LOCAL_RANK", "0") or "0") == 0:
            try:
                if output_path.is_file():
                    local_payload = load_trajectory_stats(
                        output_path,
                        expected_identity=expected_identity,
                    )
                    if stable_sha256(local_payload) != stable_sha256(payload):
                        raise ValueError(
                            f"node-local trajectory stats differ from global rank0: {output_path}"
                        )
                else:
                    save_trajectory_stats(output_path, payload)
            except Exception as exc:
                local_error = f"rank={rank}: {type(exc).__name__}: {exc}"
        errors: list[Any] = [None] * int(world_size)
        dist.all_gather_object(errors, local_error, group=group)
        failures = [error for error in errors if error]
        if failures:
            raise RuntimeError(
                "failed to publish node-local trajectory stats: " + "; ".join(failures)
            )
        return payload
    finally:
        dist.destroy_process_group(group)


__all__ = [
    "TRAJ_STATS_FILENAME",
    "build_trajectory_stats_identity",
    "compute_trajectory_stats_payload",
    "ensure_distributed_trajectory_stats",
    "load_trajectory_stats",
    "save_trajectory_stats",
    "validate_trajectory_stats_payload",
]
