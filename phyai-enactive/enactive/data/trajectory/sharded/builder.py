# -*- coding: utf-8 -*-
"""Sharded trajectory builder and its norm-stats pipeline.

Translates a normalized sharded_trajectory config into a streaming training dataset,
ensuring horizon-keyed norm stats exist (computing them on rank0 when missing)
and wiring optional DAgger JSONL replay mixtures.
"""

from __future__ import annotations

import copy
import logging
import os
import time
from contextlib import closing, contextmanager
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from datetime import timedelta
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
from torch.utils.data import Dataset

from enactive.core.common.file_lock import FileLock
from enactive.data.common.norm_stats import align_norm_stats_to_action_horizon
from enactive.data.common.metadata import (
    _install_understander_image_metadata,
    _install_understander_multiview_metadata,
    _positive_int_or_none,
)
from enactive.data.common.canonical import (
    NAVIGATION_STATE_LAYOUT,
    _canonical_action_config_from_dataset_cfg,
    resolved_canonical_history_target_path_length_m,
    resolved_canonical_sampling_rule,
)
from enactive.data.common.mixtures import (
    DeterministicFractionDataset,
    IterableMixtureDataset,
    effective_sample_count,
    normalize_sampling_mode,
    source_sample_fraction,
)
from enactive.data.common.result import (
    VLADataBuildResult,
    merge_canonical_history_target_values,
    merge_canonical_sampling_rules,
)
from enactive.data.trajectory.sharded import build_dataset as build_sharded_dataset
from enactive.data.trajectory.sharded.dataset import ShardedEpisodeDataset
from enactive.data.trajectory.sharded.embodiments import EmbodimentId
from enactive.data.trajectory.sharded.episode_loader import LeRobotEpisodeLoader
from enactive.data.trajectory.sharded.factory import (
    _per_dataset_transform_metadata,
    _resolve_dataset_type_config,
    load_config as load_sharded_dataset_config,
)
from enactive.data.trajectory.sharded.step_index import selected_step_count, step_index_identity
from enactive.data.trajectory.sharded.norm_contract import (
    build_enactive_norm_stats_contract,
    finalize_norm_stats_contract,
    norm_stats_contracts_match,
    stable_sha256,
)
from enactive.data.trajectory.sharded.stats import (
    RunningStats,
    load_norm_stats_artifact,
    load_norm_stats_contract,
    load_norm_stats as load_enactive_norm_stats,
    merge_norm_stats_files,
    save_norm_stats as save_enactive_norm_stats,
    validate_norm_stats_artifact,
)
from enactive.data.trajectory.sharded.traj_stats import (
    build_trajectory_stats_identity,
    compute_trajectory_stats_payload,
    ensure_distributed_trajectory_stats,
)
from enactive.data.trajectory.sharded.step_extractor import FieldExtractor, _call_indices_fn
from enactive.data.trajectory.sharded.transforms import NormalizeTransform
from enactive.data.dagger.dataset import DaggerVLADataset

logger = logging.getLogger(__name__)


def _is_dagger_dataset_entry(item: Any) -> bool:
    if not isinstance(item, dict):
        return False
    item_type = str(item.get("type", "")).strip().lower()
    item_config = str(item.get("profile") or "").strip().lower()
    return item_type == "dagger_jsonl" or item_config == "dagger_jsonl"


def _split_dagger_dataset_entries(config: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    base_config = copy.deepcopy(config)
    base_datasets: list[dict[str, Any]] = []
    dagger_datasets: list[dict[str, Any]] = []
    for item in list(base_config.get("datasets") or []):
        if _is_dagger_dataset_entry(item):
            dagger_datasets.append(item)
        else:
            base_datasets.append(item)
    base_config["datasets"] = base_datasets
    return base_config, dagger_datasets


def _reduce_enactive_action_stats(action_stats: dict) -> dict:
    q99 = action_stats.get("q99")
    q01 = action_stats.get("q01")
    if q99 is None:
        raise ValueError("enactive action stats require q99")

    q99_arr = np.asarray(q99, dtype=np.float32)
    q01_arr = np.asarray(q01, dtype=np.float32) if q01 is not None else None
    if q99_arr.ndim > 1:
        q99_flat = np.abs(q99_arr).max(axis=0)
        if q01_arr is not None:
            q01_flat = q01_arr.min(axis=0)
            max_abs = np.maximum(q99_flat, np.abs(q01_arr).max(axis=0))
        else:
            q01_flat = -q99_flat
            max_abs = q99_flat
    else:
        q99_flat = np.abs(q99_arr)
        if q01_arr is not None:
            q01_flat = q01_arr
            max_abs = np.maximum(q99_flat, np.abs(q01_arr))
        else:
            q01_flat = -q99_flat
            max_abs = q99_flat

    return {
        "min": (-max_abs).tolist(),
        "max": max_abs.tolist(),
        "q01": q01_flat.tolist(),
        "q99": q99_flat.tolist(),
    }


def _wait_for_enactive_norm_stats_contracts(
    plans: list[dict[str, Any]],
    timeout_s: int = 86400,
) -> None:
    deadline = time.time() + timeout_s

    def _pending() -> list[dict[str, Any]]:
        return [
            plan
            for plan in plans
            if not _enactive_norm_stats_contract_matches(
                plan["path"],
                plan["contract"],
                expected_count=plan.get("expected_count"),
            )[0]
        ]

    pending = _pending()
    if pending:
        logger.info(
            "[norm_stats] Waiting for contract-matched enactive stats: missing_or_stale=%d/%d",
            len(pending),
            len(plans),
        )
    while pending and time.time() < deadline:
        time.sleep(5)
        pending = _pending()
    if pending:
        raise TimeoutError(
            "Timed out waiting for contract-matched enactive norm stats: "
            f"{[str(plan['path']) for plan in pending]}"
        )


def _enactive_norm_stats_filename(action_horizon: int) -> str:
    return f"enactive_norm_stats_h{int(action_horizon)}.json"


def _enactive_norm_stats_contract_matches(
    path: Path,
    expected_contract: dict[str, Any],
    *,
    expected_count: int | None = None,
    require_running_state: bool = True,
    require_uniform_field_count: bool = True,
) -> tuple[bool, str]:
    if not path.is_file():
        return False, "stats file does not exist"
    try:
        actual_contract = load_norm_stats_contract(path)
    except Exception as exc:
        return False, f"failed to read contract: {exc}"
    matches, reason = norm_stats_contracts_match(actual_contract, expected_contract)
    if not matches:
        return matches, reason
    spec = expected_contract["spec"]
    artifact = load_norm_stats_artifact(path)
    return validate_norm_stats_artifact(
        artifact,
        expected_action_shape=(
            int(spec["action_horizon"]),
            int(spec["valid_action_dim"]),
        ),
        expected_count=expected_count,
        require_running_state=require_running_state,
        required_fields=tuple(spec.get("required_fields") or ("action", "state")),
        require_uniform_field_count=require_uniform_field_count,
    )


def _resolve_enactive_norm_stats_cache_dir(
    *,
    cache_dir: str | os.PathLike[str] | None,
    output_dir: str | os.PathLike[str] | None,
) -> Path:
    configured = cache_dir or os.getenv("ENACTIVE_NORM_STATS_CACHE_DIR")
    if configured:
        return Path(configured).expanduser()
    if output_dir is not None:
        return Path(output_dir) / "enactive_norm_stats_cache"
    base_cache = Path(os.getenv("ENACTIVE_CACHE_DIR", "~/.cache/enactive")).expanduser()
    return base_cache / "norm_stats"


@contextmanager
def _enactive_norm_stats_file_lock(stats_path: Path):
    """Serialize writers across ranks/nodes when a cache filesystem is shared."""
    lock_path = Path(f"{stats_path}.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(lock_path):
        yield


def _resolve_enactive_norm_stats_workers(workers: int | None) -> int:
    value = (
        int(workers)
        if workers is not None
        else int(os.getenv("ENACTIVE_NORM_STATS_WORKERS", "32") or "32")
    )
    # Logical partitioning is part of the cache contract and must not vary with
    # a node's CPU topology. Per-source shard count still caps this value.
    return max(1, value)


def _enactive_stats_shard_count(episode_lengths: np.ndarray, shard_size: int) -> int:
    """Count scheduler shards without materializing every (episode, step) pair."""
    count = 0
    current_size = 0
    for raw_length in episode_lengths:
        episode_length = int(raw_length)
        if current_size and current_size + episode_length > int(shard_size):
            count += 1
            current_size = 0
        current_size += episode_length
        if current_size >= int(shard_size):
            count += 1
            current_size = 0
    return count + int(current_size > 0)


def _resolve_sharded_trajectory_stats_workers(
    dataset_path: str | os.PathLike[str],
    *,
    shard_size: int,
    requested_workers: int,
) -> int:
    loader = LeRobotEpisodeLoader(dataset_path)
    shard_count = _enactive_stats_shard_count(loader.episode_lengths, shard_size)
    if shard_count <= 0:
        raise ValueError(f"enactive norm-stats source has no schedulable shards: {dataset_path}")
    # ShardScheduler deliberately duplicates shards when world_size exceeds the
    # shard count for training liveness. Stats must cap workers instead so each
    # source step is counted exactly once.
    return min(int(requested_workers), shard_count)


def _safe_cache_component(value: str) -> str:
    cleaned = "".join(char if char.isalnum() or char in "._-" else "_" for char in value)
    return cleaned.strip("._") or "dataset"


def _resolve_enactive_norm_stats_path(
    ds_cfg,
    output_dir: str | os.PathLike[str] | None,
    action_horizon: int,
    *,
    expected_contract: dict[str, Any] | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
) -> Path:
    if getattr(ds_cfg, "norm_stats_path", None):
        return Path(ds_cfg.norm_stats_path).expanduser()

    root = _resolve_enactive_norm_stats_cache_dir(cache_dir=cache_dir, output_dir=output_dir)
    dataset_name = _safe_cache_component(Path(ds_cfg.path).name)
    source_identity = (
        expected_contract.get("spec", {}).get("source_identity", {})
        if isinstance(expected_contract, dict)
        else {}
    )
    source_hash = source_identity.get("sha256") or stable_sha256(
        {"configured_path": os.fspath(ds_cfg.path)}
    )
    contract_hash = (
        str(expected_contract.get("sha256"))
        if isinstance(expected_contract, dict) and expected_contract.get("sha256")
        else "uncontracted"
    )
    return (
        root
        / f"{dataset_name}-{str(source_hash)[:16]}"
        / contract_hash
        / _enactive_norm_stats_filename(action_horizon)
    )


def _build_enactive_merged_norm_stats_contract(
    plans: list[dict[str, Any]],
) -> dict[str, Any]:
    if not plans:
        raise ValueError("Cannot build merged enactive norm stats without source plans")
    first_spec = plans[0]["contract"]["spec"]
    return finalize_norm_stats_contract(
        {
            "pipeline_version": "enactive_post_transform_merged_norm_stats_v1",
            "action_horizon": int(first_spec["action_horizon"]),
            "valid_action_dim": int(first_spec["valid_action_dim"]),
            "merge_algorithm": {
                "name": "running_stats_global_histogram_rebin",
                "version": 1,
                "source_order": "configured",
            },
            "sources": [
                {
                    "contract_sha256": str(plan["contract"]["sha256"]),
                    "expected_count": int(plan["expected_count"]),
                }
                for plan in plans
            ],
        }
    )


def _resolve_enactive_merged_norm_stats_path(
    *,
    cache_dir: Path,
    contract: dict[str, Any],
) -> Path:
    spec = contract["spec"]
    return (
        cache_dir
        / "_merged"
        / str(contract["sha256"])
        / _enactive_norm_stats_filename(int(spec["action_horizon"]))
    )


def _enactive_merged_norm_stats_contract_matches(
    path: Path,
    contract: dict[str, Any],
) -> tuple[bool, str]:
    spec = contract["spec"]
    return _enactive_norm_stats_contract_matches(
        path,
        contract,
        expected_count=sum(
            int(source["expected_count"])
            for source in spec["sources"]
        ),
        require_running_state=False,
        require_uniform_field_count=False,
    )


def _ensure_enactive_merged_norm_stats_file(
    plans: list[dict[str, Any]],
    *,
    cache_dir: Path,
    is_local_main_process: bool,
    timeout_s: int = 86400,
) -> tuple[Path, dict[str, Any], str]:
    contract = _build_enactive_merged_norm_stats_contract(plans)
    path = _resolve_enactive_merged_norm_stats_path(
        cache_dir=cache_dir,
        contract=contract,
    )
    initial_ready, _ = _enactive_merged_norm_stats_contract_matches(path, contract)
    status = "existing" if initial_ready else "missing_or_stale"

    if is_local_main_process:
        with _enactive_norm_stats_file_lock(path):
            ready, _ = _enactive_merged_norm_stats_contract_matches(path, contract)
            if not ready:
                logger.info(
                    "[norm_stats] Building compact merged runtime stats from %d source artifacts: %s",
                    len(plans),
                    path,
                )
                merged = merge_norm_stats_files(
                    [plan["path"] for plan in plans],
                    retain_running_state=False,
                )
                save_enactive_norm_stats(merged, path, contract=contract)
                status = "computed"
            else:
                status = "existing"

    deadline = time.time() + timeout_s
    ready, reason = _enactive_merged_norm_stats_contract_matches(path, contract)
    while not ready and time.time() < deadline:
        time.sleep(5)
        ready, reason = _enactive_merged_norm_stats_contract_matches(path, contract)
    if not ready:
        raise TimeoutError(
            f"Timed out waiting for merged enactive norm stats {path}: {reason}"
        )
    return path, contract, status


def _publish_enactive_merged_runtime_stats(
    summary: dict[str, dict[str, Any]],
    contract: dict[str, Any],
    *,
    runtime_dir: Path,
) -> Path:
    """Atomically publish a compact merged artifact in one node-local run directory."""
    output = _resolve_enactive_merged_norm_stats_path(
        cache_dir=runtime_dir,
        contract=contract,
    )
    ready, _ = _enactive_merged_norm_stats_contract_matches(output, contract)
    if ready:
        return output
    with _enactive_norm_stats_file_lock(output):
        ready, _ = _enactive_merged_norm_stats_contract_matches(output, contract)
        if not ready:
            save_enactive_norm_stats(summary, output, contract=contract)
            ready, reason = _enactive_merged_norm_stats_contract_matches(output, contract)
            if not ready:
                raise ValueError(
                    f"Published merged enactive runtime stats are invalid: {output}: {reason}"
                )
    return output


def _enactive_norm_stats_runtime_config_sha256(
    enactive_cfg,
    transform_metadata: dict[str, Any],
    *,
    max_steps: int | None,
    workers: int | None,
) -> str:
    effective_max_steps = (
        int(max_steps)
        if max_steps is not None
        else int(os.getenv("ENACTIVE_NORM_STATS_MAX_STEPS", "0") or "0")
    )
    datasets = []
    for ds_cfg in enactive_cfg.datasets:
        item_metadata = _per_dataset_transform_metadata(ds_cfg, transform_metadata)
        canonical = item_metadata.get("canonical_action")
        canonical = canonical if isinstance(canonical, dict) else {}
        datasets.append(
            {
                **({"step_index": step_index_identity(ds_cfg.step_index_path)} if getattr(ds_cfg, "step_index_path", None) else {}),
                "path": os.fspath(ds_cfg.path),
                "dataset_type": str(ds_cfg.dataset_type).strip().upper(),
                "step_selection": str(
                    getattr(ds_cfg, "step_selection", "all")
                ),
                "key_action_horizon": int(
                    getattr(ds_cfg, "key_action_horizon", None) or 8
                ),
                "norm_stats_path": (
                    os.fspath(ds_cfg.norm_stats_path)
                    if getattr(ds_cfg, "norm_stats_path", None)
                    else None
                ),
                "trajectory_representation": str(
                    item_metadata.get("trajectory_representation", "step_delta")
                ).strip().lower(),
                "action_horizon": int(item_metadata.get("action_horizon") or 32),
                "valid_action_dim": int(item_metadata.get("valid_action_dim") or 4),
                "canonical_action": {
                    "enabled": bool(canonical.get("enabled", False)),
                    "sampling_rule": resolved_canonical_sampling_rule(canonical),
                    "target_path_length_m": (
                        resolved_canonical_history_target_path_length_m(canonical)
                        if canonical.get("enabled", False)
                        else None
                    ),
                    "decel_zone_m": (
                        float(canonical.get("decel_zone_m", 1.5))
                        if canonical.get("enabled", False)
                        else None
                    ),
                },
            }
        )
    return stable_sha256(
        {
            "schema_version": 1,
            "seed": int(enactive_cfg.seed),
            "shard_size": int(enactive_cfg.shard_size),
            "max_steps": effective_max_steps,
            "workers": _resolve_enactive_norm_stats_workers(workers),
            "datasets": datasets,
        }
    )


def _prepare_enactive_premerged_runtime_stats(
    source_path: str | os.PathLike[str],
    *,
    cache_dir: Path,
    action_horizon: int,
    valid_action_dim: int,
) -> Path:
    """Strip audit histograms from an explicit checkpoint-local stats sidecar."""
    source = Path(source_path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"Premerged enactive norm stats do not exist: {source}")
    stat = source.stat()
    contract = finalize_norm_stats_contract(
        {
            "pipeline_version": "enactive_premerged_runtime_norm_stats_v1",
            "action_horizon": int(action_horizon),
            "valid_action_dim": int(valid_action_dim),
            "source": {
                "path": str(source.resolve()),
                "size_bytes": int(stat.st_size),
                "mtime_ns": int(stat.st_mtime_ns),
            },
        }
    )
    output = (
        cache_dir
        / "_premerged_runtime"
        / str(contract["sha256"])
        / _enactive_norm_stats_filename(action_horizon)
    )

    def _ready() -> tuple[bool, str]:
        return _enactive_norm_stats_contract_matches(
            output,
            contract,
            require_running_state=False,
            require_uniform_field_count=False,
        )

    ready, _ = _ready()
    if ready:
        return output
    with _enactive_norm_stats_file_lock(output):
        ready, _ = _ready()
        if not ready:
            summary = load_enactive_norm_stats(source, include_running_state=False)
            save_enactive_norm_stats(summary, output, contract=contract)
            ready, reason = _ready()
            if not ready:
                raise ValueError(
                    f"Invalid premerged enactive runtime stats derived from {source}: {reason}"
                )
    return output


def _enactive_stats_transform_identifier(
    dataset_type: str,
    *,
    canonical_enabled: bool,
) -> str:
    dataset_type = str(dataset_type).strip().upper()
    prefix = "relative_pose|xyz_quat_xyzw_to_xyz_yaw_deg"
    if dataset_type == "ISAAC_MATRIX_POSE":
        prefix = "matrix_world_from_body_heading_v1|" + prefix
    if dataset_type == "VLN_CE":
        return f"{prefix}|cubic_interpolate|consecutive_delta"
    if canonical_enabled:
        return f"{prefix}|canonical_spatial_trajectory"
    if dataset_type == "HABITAT_POSE_ONLY":
        return f"{prefix}|cubic_interpolate|consecutive_delta"
    return f"{prefix}|consecutive_delta"


def _build_expected_enactive_norm_stats_contract(
    ds_cfg,
    transform_metadata: dict[str, Any],
    *,
    max_steps: int,
    seed: int,
    workers: int | None = None,
    shard_size: int = 2048,
) -> dict[str, Any]:
    item_metadata = _per_dataset_transform_metadata(ds_cfg, transform_metadata)
    canonical = item_metadata.get("canonical_action")
    canonical = canonical if isinstance(canonical, dict) else {}
    canonical_enabled = bool(canonical.get("enabled", False))
    canonical_target_path_length_m = (
        resolved_canonical_history_target_path_length_m(canonical)
        if canonical_enabled
        else None
    )
    dataset_type = str(ds_cfg.dataset_type).strip().upper()
    dynamic_enabled = canonical_enabled and dataset_type in {
        "HABITAT_POSE_ONLY",
        "CONTINUOUS_POSE_ONLY",
        "ISAAC_MATRIX_POSE",
        "POINT_NAV_POSE_ONLY",
    }
    contract = build_enactive_norm_stats_contract(
        dataset_path=ds_cfg.path,
        dataset_type=dataset_type,
        trajectory_representation=str(
            item_metadata.get("trajectory_representation", "step_delta")
        ),
        action_horizon=int(item_metadata.get("action_horizon") or 32),
        key_action_horizon=int(getattr(ds_cfg, "key_action_horizon", None) or 8),
        valid_action_dim=int(item_metadata.get("valid_action_dim") or 4),
        canonical_action_enabled=canonical_enabled,
        canonical_sampling_rule=resolved_canonical_sampling_rule(canonical),
        canonical_target_path_length_m=canonical_target_path_length_m,
        decel_zone_m=(
            float(canonical.get("decel_zone_m", 1.5))
            if canonical_enabled
            else None
        ),
        dynamic_pose_window_enabled=dynamic_enabled,
        dynamic_max_window_frames=128 if dynamic_enabled else None,
        stats_transform=_enactive_stats_transform_identifier(
            dataset_type,
            canonical_enabled=canonical_enabled,
        ),
        max_steps=max_steps,
        seed=seed,
        stats_workers=_resolve_enactive_norm_stats_workers(workers),
        stats_shard_size=shard_size,
    )
    identity = step_index_identity(getattr(ds_cfg, "step_index_path", None))
    if identity is not None:
        contract = finalize_norm_stats_contract({**contract["spec"], "step_index": identity})
    return contract


def _enactive_stats_keys_and_chunk_flags(stats_extractor, loader) -> tuple[list[str], dict[str, bool]]:
    if isinstance(stats_extractor, FieldExtractor):
        stat_keys = [spec.name for spec in stats_extractor.fields]
        is_chunk: dict[str, bool] = {}
        ep0 = loader.load_episode(0)
        try:
            for spec in stats_extractor.fields:
                if spec.name in stat_keys:
                    is_chunk[spec.name] = len(
                        _call_indices_fn(spec.indices_fn, 0, ep0.length, ep0)
                    ) > 1
        finally:
            ep0.close()
    else:
        ep0 = loader.load_episode(0)
        try:
            probe = stats_extractor(ep0, 0)
        finally:
            ep0.close()
        stat_keys = [
            key
            for key, value in probe.items()
            if key not in ("episode_index", "step_index", "episode_length")
            and isinstance(value, np.ndarray)
        ]
        is_chunk = {key: probe[key].shape[0] > 1 for key in stat_keys}

    if not stat_keys:
        raise ValueError("No numeric stat keys found for sharded_trajectory stats.")
    return stat_keys, is_chunk


def _flush_enactive_stats_buffers(
    running: dict[str, RunningStats],
    buffers: dict[str, list[np.ndarray]],
    stat_keys: list[str],
) -> None:
    for key in stat_keys:
        if buffers[key]:
            running[key].update(np.stack(buffers[key], axis=0))
            buffers[key] = []


def _compute_enactive_norm_stats_worker(
    ds_cfg,
    transform_metadata: dict[str, Any],
    shard_size: int,
    seed: int,
    worker_rank: int,
    num_workers: int,
    max_steps: int,
) -> tuple[int, dict[str, dict[str, Any]]]:
    ds_type_config = _resolve_dataset_type_config(ds_cfg, transform_metadata)
    loader = LeRobotEpisodeLoader(ds_cfg.path)
    stats_extractor = ds_type_config.stats_extractor
    stat_keys, is_chunk = _enactive_stats_keys_and_chunk_flags(stats_extractor, loader)

    ds = ShardedEpisodeDataset(
        loader=loader,
        step_extractor=stats_extractor,
        embodiment_id=ds_type_config.embodiment_id,
        transforms=ds_type_config.stats_transforms,
        shard_size=shard_size,
        shuffle=False,
        seed=seed,
        rank=worker_rank,
        world_size=num_workers,
        pad_across_ranks=False,
        step_index_path=getattr(ds_cfg, "step_index_path", None),
    )

    running: dict[str, RunningStats] = {key: RunningStats() for key in stat_keys}
    buffers: dict[str, list[np.ndarray]] = {key: [] for key in stat_keys}
    accum_size = 1024
    count = 0
    if int(max_steps) > 0:
        quotient, remainder = divmod(int(max_steps), num_workers)
        worker_limit = quotient + int(worker_rank < remainder)
        if worker_limit == 0:
            return 0, {}
    else:
        worker_limit = 0

    for shard_plan in ds.scheduler.worker_shards():
        for sample in ds._load_shard_raw(shard_plan):
            for transform in ds.transforms:
                sample = transform(sample)
            for key in stat_keys:
                val = sample[key]
                if not is_chunk[key] and val.ndim > 1 and val.shape[0] == 1:
                    val = val.squeeze(0)
                buffers[key].append(val)
            count += 1

            if len(buffers[stat_keys[0]]) >= accum_size:
                _flush_enactive_stats_buffers(running, buffers, stat_keys)

            if worker_limit and count >= worker_limit:
                break
        if worker_limit and count >= worker_limit:
            break

    _flush_enactive_stats_buffers(running, buffers, stat_keys)
    if count == 0:
        return 0, {}
    return count, {key: running[key].state_dict() for key in stat_keys}


def _compute_enactive_norm_stats_for_dataset(
    *,
    ds_cfg,
    output_path: Path,
    transform_metadata: dict[str, Any],
    shard_size: int,
    seed: int,
    max_steps: int = 0,
    contract: dict[str, Any],
    workers: int | None = None,
) -> int:
    ds_type_config = _resolve_dataset_type_config(ds_cfg, transform_metadata)
    emb_name = EmbodimentId(int(ds_type_config.embodiment_id)).name
    loader = LeRobotEpisodeLoader(ds_cfg.path)
    stats_extractor = ds_type_config.stats_extractor
    stat_keys, _ = _enactive_stats_keys_and_chunk_flags(stats_extractor, loader)

    total_steps = selected_step_count(getattr(ds_cfg, "step_index_path", None), loader.episode_lengths)
    limit = min(int(max_steps), total_steps) if int(max_steps) > 0 else total_steps
    # A bounded scan is a smoke/debug path. One logical worker guarantees the
    # requested quota even when multi-worker shard partitions are imbalanced.
    num_workers = 1 if int(max_steps) > 0 else _resolve_enactive_norm_stats_workers(workers)
    start = time.time()

    logger.info(
        "[norm_stats] Computing enactive stats: path=%s, dataset_type=%s, steps=%s/%s, workers=%s, output=%s",
        ds_cfg.path,
        ds_cfg.dataset_type,
        limit,
        total_steps,
        num_workers,
        output_path,
    )

    partials: list[dict[str, dict[str, Any]]] = []
    count = 0
    if num_workers == 1:
        worker_count, worker_states = _compute_enactive_norm_stats_worker(
            ds_cfg,
            transform_metadata,
            shard_size,
            seed,
            0,
            1,
            max_steps,
        )
        count += worker_count
        if worker_states:
            partials.append(worker_states)
    else:
        ctx = get_context("spawn")
        with ProcessPoolExecutor(max_workers=num_workers, mp_context=ctx) as executor:
            futures = [
                executor.submit(
                    _compute_enactive_norm_stats_worker,
                    ds_cfg,
                    transform_metadata,
                    shard_size,
                    seed,
                    worker_rank,
                    num_workers,
                    max_steps,
                )
                for worker_rank in range(num_workers)
            ]
            for done_workers, future in enumerate(as_completed(futures), start=1):
                worker_count, worker_states = future.result()
                count += worker_count
                if worker_states:
                    partials.append(worker_states)
                elapsed = max(time.time() - start, 1e-6)
                logger.info(
                    "[norm_stats] Worker progress: path=%s, workers=%d/%d, steps=%d/%d, rate=%.0f steps/s",
                    ds_cfg.path,
                    done_workers,
                    num_workers,
                    count,
                    limit,
                    count / elapsed,
                )

    if not partials:
        raise ValueError(f"No enactive norm stats samples were processed: {ds_cfg.path}")
    if count != limit:
        raise RuntimeError(
            "enactive norm-stats scan did not process the exact requested quota: "
            f"path={ds_cfg.path}, processed={count}, expected={limit}, "
            f"workers={num_workers}"
        )

    running: dict[str, RunningStats] = {}
    for key in stat_keys:
        key_stats = [
            RunningStats.from_state_dict(partial[key])
            for partial in partials
            if key in partial
        ]
        if not key_stats:
            raise ValueError(f"No enactive norm stats collected for key={key!r}: {ds_cfg.path}")
        running[key] = RunningStats.merge(*key_stats)

    output: dict[str, dict] = {emb_name: {}}
    for key in stat_keys:
        stats = running[key].get_statistics()
        stats["_running_state"] = running[key].state_dict()
        output[emb_name][key] = stats

    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_enactive_norm_stats(output, output_path, contract=contract)
    elapsed = max(time.time() - start, 1e-6)
    logger.info(
        "[norm_stats] Saved enactive stats: path=%s, steps=%d, elapsed=%.1fs, rate=%.0f steps/s",
        output_path,
        count,
        elapsed,
        count / elapsed,
    )
    return count


def _ensure_enactive_norm_stats_files_local(
    *,
    enactive_cfg,
    transform_metadata: dict[str, Any],
    output_dir: str | os.PathLike[str] | None,
    is_main_process: bool,
    cache_dir: str | os.PathLike[str] | None = None,
    max_steps: int | None = None,
    workers: int | None = None,
) -> dict[str, Any]:
    action_horizon = int(transform_metadata.get("action_horizon") or 32)
    trajectory_representation = str(
        transform_metadata.get("trajectory_representation", "step_delta")
    ).strip().lower()
    if trajectory_representation != "step_delta":
        raise NotImplementedError(
            "Versioned post-transform enactive norm stats currently support only "
            f"trajectory_representation='step_delta', got {trajectory_representation!r}. "
            "Chunk-anchor action stats require a separate contracted traj-stats pipeline."
        )
    max_steps = (
        int(max_steps)
        if max_steps is not None
        else int(os.getenv("ENACTIVE_NORM_STATS_MAX_STEPS", "0") or "0")
    )
    requested_workers = _resolve_enactive_norm_stats_workers(workers)
    stat_datasets = [
        ds_cfg
        for ds_cfg in enactive_cfg.datasets
        if str(getattr(ds_cfg, "step_selection", "all")).strip().lower() == "all"
        if str(getattr(ds_cfg, "type", "") or "").strip().lower() != "dagger_jsonl"
        and str(getattr(ds_cfg, "config", "") or "").strip().lower() != "dagger_jsonl"
        and str(getattr(ds_cfg, "dataset_type", "") or "").strip().lower() != "dagger_jsonl"
    ]
    plans: list[dict[str, Any]] = []
    for idx, ds_cfg in enumerate(stat_datasets):
        source_total_steps = selected_step_count(
            getattr(ds_cfg, "step_index_path", None),
            LeRobotEpisodeLoader(ds_cfg.path).episode_lengths,
        )
        expected_count = (
            min(max_steps, source_total_steps)
            if max_steps > 0
            else source_total_steps
        )
        dataset_workers = (
            1
            if max_steps > 0
            else _resolve_sharded_trajectory_stats_workers(
                ds_cfg.path,
                shard_size=enactive_cfg.shard_size,
                requested_workers=requested_workers,
            )
        )
        contract = _build_expected_enactive_norm_stats_contract(
            ds_cfg,
            transform_metadata,
            max_steps=max_steps,
            seed=enactive_cfg.seed + idx,
            workers=dataset_workers,
            shard_size=enactive_cfg.shard_size,
        )
        path = _resolve_enactive_norm_stats_path(
            ds_cfg,
            output_dir,
            action_horizon,
            expected_contract=contract,
            cache_dir=cache_dir,
        )
        matches, reason = _enactive_norm_stats_contract_matches(
            path,
            contract,
            expected_count=expected_count,
        )
        plans.append(
            {
                "dataset": ds_cfg,
                "path": path,
                "contract": contract,
                "explicit": bool(getattr(ds_cfg, "norm_stats_path", None)),
                "initial_ready": matches,
                "initial_reason": reason,
                "status": "existing" if matches else "missing_or_stale",
                "processed_steps": None,
                "workers": dataset_workers,
                "expected_count": expected_count,
            }
        )

    explicit_failures = [
        plan for plan in plans if plan["explicit"] and not plan["initial_ready"]
    ]
    if explicit_failures:
        detail = "; ".join(
            f"{plan['path']}: {plan['initial_reason']}"
            for plan in explicit_failures
        )
        raise ValueError(
            "Explicit norm_stats_path must contain stats matching the current "
            f"post-transform contract; refusing to overwrite or continue: {detail}"
        )

    if is_main_process:
        ready = sum(bool(plan["initial_ready"]) for plan in plans)
        logger.info(
            "[norm_stats] Checking enactive stats contracts for action_horizon=%d: ready=%d/%d",
            action_horizon,
            ready,
            len(plans),
        )
    local_rank = int(os.environ.get("LOCAL_RANK", "0") or "0")
    is_local_main_process = local_rank == 0

    if is_local_main_process:
        for idx, plan in enumerate(plans):
            ds_cfg = plan["dataset"]
            stats_path = plan["path"]
            with _enactive_norm_stats_file_lock(stats_path):
                matches, _ = _enactive_norm_stats_contract_matches(
                    stats_path,
                    plan["contract"],
                    expected_count=plan["expected_count"],
                )
                if matches:
                    plan["status"] = "existing"
                    if (idx + 1) == len(plans) or (idx + 1) % 25 == 0:
                        logger.info(
                            "[norm_stats] Using existing enactive stats: checked=%d/%d",
                            idx + 1,
                            len(plans),
                        )
                    ds_cfg.norm_stats_path = str(stats_path)
                    continue
                logger.info(
                    "[norm_stats] Missing/stale contract stats [%d/%d], computing: dataset=%s, output=%s, action_horizon=%d",
                    idx + 1,
                    len(plans),
                    ds_cfg.path,
                    stats_path,
                    action_horizon,
                )
                plan["processed_steps"] = _compute_enactive_norm_stats_for_dataset(
                    ds_cfg=ds_cfg,
                    output_path=stats_path,
                    transform_metadata=transform_metadata,
                    shard_size=enactive_cfg.shard_size,
                    seed=enactive_cfg.seed + idx,
                    max_steps=max_steps,
                    contract=plan["contract"],
                    workers=plan["workers"],
                )
                plan["status"] = "computed"
                ds_cfg.norm_stats_path = str(stats_path)

    _wait_for_enactive_norm_stats_contracts(plans)

    for plan in plans:
        ds_cfg = plan["dataset"]
        stats_path = plan["path"]
        matches, reason = _enactive_norm_stats_contract_matches(
            stats_path,
            plan["contract"],
            expected_count=plan["expected_count"],
        )
        if not matches:
            raise FileNotFoundError(
                "enactive norm stats missing or stale after auto-generation: "
                f"{stats_path}: {reason}. "
                "Training must not continue with raw, unnormalized sharded_trajectory actions."
            )
        if plan["status"] == "missing_or_stale":
            plan["status"] = "waited"
        ds_cfg.norm_stats_path = str(stats_path)

    resolved_cache_dir = _resolve_enactive_norm_stats_cache_dir(
        cache_dir=cache_dir,
        output_dir=output_dir,
    )
    merged_path, merged_contract, merged_status = _ensure_enactive_merged_norm_stats_file(
        plans,
        cache_dir=resolved_cache_dir,
        is_local_main_process=is_local_main_process,
    )
    for ds_cfg in enactive_cfg.datasets:
        ds_cfg.norm_stats_path = str(merged_path)
    if is_main_process:
        logger.info(
            "[norm_stats] enactive stats ready for action_horizon=%d: %d/%d",
            action_horizon,
            len(plans),
            len(plans),
        )

    audit_datasets = [
        {
            "dataset_path": str(plan["dataset"].path),
            "dataset_type": str(plan["dataset"].dataset_type),
            "norm_stats_path": str(plan["path"]),
            "explicit_norm_stats_path": bool(plan["explicit"]),
            "contract_sha256": str(plan["contract"]["sha256"]),
            "contract": plan["contract"],
            "status": str(plan["status"]),
            "processed_steps": plan["processed_steps"],
            "workers": int(plan["workers"]),
            "expected_count": int(plan["expected_count"]),
        }
        for plan in plans
    ]
    statuses = [item["status"] for item in audit_datasets]
    return {
        "kind": "trajectory",
        "execution": "sharded",
        "cache_dir": str(resolved_cache_dir),
        "merged_norm_stats_path": str(merged_path),
        "merged_contract_sha256": str(merged_contract["sha256"]),
        "merged_status": merged_status,
        "action_horizon": action_horizon,
        "max_steps": max_steps,
        "requested_workers": requested_workers,
        "datasets": audit_datasets,
        "counts": {
            "datasets": len(audit_datasets),
            "initial_ready": sum(bool(plan["initial_ready"]) for plan in plans),
            "explicit": sum(bool(plan["explicit"]) for plan in plans),
            "existing": statuses.count("existing"),
            "computed": statuses.count("computed"),
            "waited": statuses.count("waited"),
        },
    }


def _ensure_enactive_norm_stats_files(
    *,
    enactive_cfg,
    transform_metadata: dict[str, Any],
    output_dir: str | os.PathLike[str] | None,
    is_main_process: bool,
    cache_dir: str | os.PathLike[str] | None = None,
    max_steps: int | None = None,
    workers: int | None = None,
    rank: int = 0,
    world_size: int = 1,
) -> dict[str, Any]:
    """Compute on global rank0, then publish the compact payload on every node."""
    runtime_config_sha256 = _enactive_norm_stats_runtime_config_sha256(
        enactive_cfg,
        transform_metadata,
        max_steps=max_steps,
        workers=workers,
    )
    if int(world_size) <= 1:
        return _ensure_enactive_norm_stats_files_local(
            enactive_cfg=enactive_cfg,
            transform_metadata=transform_metadata,
            output_dir=output_dir,
            is_main_process=is_main_process,
            cache_dir=cache_dir,
            max_steps=max_steps,
            workers=workers,
        )

    if output_dir is None:
        raise ValueError(
            "Distributed enactive norm-stats coordination requires output_dir for "
            "each node-local compact runtime artifact."
        )
    try:
        import torch.distributed as dist
    except Exception as exc:
        raise RuntimeError(
            "distributed enactive norm stats require torch.distributed"
        ) from exc
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError(
            "distributed enactive norm stats require an initialized "
            "torch.distributed process group before dataset construction"
        )
    timeout_s = int(os.getenv("ENACTIVE_NORM_STATS_WAIT_TIMEOUT_S", "86400") or "86400")
    group = dist.new_group(
        backend="gloo",
        timeout=timedelta(seconds=timeout_s),
    )
    envelope: list[Any] = [None]
    rank0_audit: dict[str, Any] | None = None
    try:
        if int(rank) == 0:
            try:
                rank0_audit = _ensure_enactive_norm_stats_files_local(
                    enactive_cfg=enactive_cfg,
                    transform_metadata=transform_metadata,
                    output_dir=output_dir,
                    is_main_process=is_main_process,
                    cache_dir=cache_dir,
                    max_steps=max_steps,
                    workers=workers,
                )
                source_path = Path(rank0_audit["merged_norm_stats_path"])
                merged_contract = load_norm_stats_contract(source_path)
                if not isinstance(merged_contract, dict):
                    raise ValueError(f"Merged norm stats have no contract: {source_path}")
                summary = load_enactive_norm_stats(
                    source_path,
                    include_running_state=False,
                )
                envelope[0] = {
                    "ok": True,
                    "dataset_count": len(enactive_cfg.datasets),
                    "runtime_config_sha256": runtime_config_sha256,
                    "merged_contract": merged_contract,
                    "summary": summary,
                }
            except Exception as exc:
                envelope[0] = {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }

        dist.broadcast_object_list(envelope, src=0, group=group)
        result = envelope[0]
        if not isinstance(result, dict) or not result.get("ok"):
            detail = result.get("error") if isinstance(result, dict) else repr(result)
            raise RuntimeError(
                f"global rank0 enactive norm-stats preparation failed: {detail}"
            )
        local_error: str | None = None
        if int(result.get("dataset_count", -1)) != len(enactive_cfg.datasets):
            local_error = (
                "enactive norm-stats dataset count differs across ranks: "
                f"rank0={result.get('dataset_count')}, local={len(enactive_cfg.datasets)}"
            )
        elif result.get("runtime_config_sha256") != runtime_config_sha256:
            local_error = (
                "enactive norm-stats runtime config differs across ranks: "
                f"rank0={result.get('runtime_config_sha256')}, "
                f"local={runtime_config_sha256}"
            )

        merged_contract = result["merged_contract"]
        summary = result["summary"]
        runtime_dir = Path(output_dir) / "enactive_norm_stats_runtime"
        merged_path = _resolve_enactive_merged_norm_stats_path(
            cache_dir=runtime_dir,
            contract=merged_contract,
        )
        if (
            local_error is None
            and int(os.environ.get("LOCAL_RANK", "0") or "0") == 0
        ):
            try:
                published_path = _publish_enactive_merged_runtime_stats(
                    summary,
                    merged_contract,
                    runtime_dir=runtime_dir,
                )
                if published_path != merged_path:
                    raise RuntimeError(
                        "node-local norm-stats path resolution changed while publishing: "
                        f"expected={merged_path}, actual={published_path}"
                    )
            except Exception as exc:
                local_error = f"rank={rank}: {type(exc).__name__}: {exc}"
        errors: list[Any] = [None] * int(world_size)
        dist.all_gather_object(errors, local_error, group=group)
        failures = [error for error in errors if error]
        if failures:
            raise RuntimeError(
                "failed to publish node-local enactive norm stats: "
                + "; ".join(failures)
            )

        validation_error: str | None = None
        try:
            ready, reason = _enactive_merged_norm_stats_contract_matches(
                merged_path,
                merged_contract,
            )
            if not ready:
                raise ValueError(
                    "node-local merged enactive norm stats are invalid "
                    f"{merged_path}: {reason}"
                )
        except Exception as exc:
            validation_error = f"rank={rank}: {type(exc).__name__}: {exc}"
        validation_errors: list[Any] = [None] * int(world_size)
        dist.all_gather_object(validation_errors, validation_error, group=group)
        validation_failures = [error for error in validation_errors if error]
        if validation_failures:
            raise RuntimeError(
                "failed to validate node-local enactive norm stats: "
                + "; ".join(validation_failures)
            )
        for ds_cfg in enactive_cfg.datasets:
            ds_cfg.norm_stats_path = str(merged_path)

        if rank0_audit is not None:
            rank0_audit["merged_norm_stats_path"] = str(merged_path)
            rank0_audit["merged_status"] = "published_node_local"
            return rank0_audit
        resolved_cache_dir = _resolve_enactive_norm_stats_cache_dir(
            cache_dir=cache_dir,
            output_dir=output_dir,
        )
        return {
            "kind": "trajectory",
            "execution": "sharded",
            "cache_dir": str(resolved_cache_dir),
            "merged_norm_stats_path": str(merged_path),
            "merged_contract_sha256": str(merged_contract["sha256"]),
            "merged_status": "published_node_local",
            "action_horizon": int(transform_metadata.get("action_horizon") or 32),
            "max_steps": max_steps,
            "requested_workers": workers,
            "datasets": [],
            "counts": {
                "datasets": len(enactive_cfg.datasets),
                "initial_ready": 0,
                "explicit": 0,
                "existing": 0,
                "computed": 0,
                "waited": len(enactive_cfg.datasets),
            },
        }
    finally:
        dist.destroy_process_group(group)


def _enactive_norm_stats_from_dataset(train_dataset) -> tuple[dict | None, dict | None]:
    datasets = getattr(train_dataset, "datasets", None)
    if not datasets:
        return None, None

    stats_by_emb: dict[str, list[dict]] = {}
    for ds in datasets:
        stats = getattr(ds, "_norm_stats", None)
        if not stats:
            continue
        emb_name = EmbodimentId(int(ds.embodiment_id)).name
        stats_by_emb.setdefault(emb_name, []).append(stats)

    merged_by_emb: dict[str, dict] = {}
    for emb_name, source_stats in stats_by_emb.items():
        merged = source_stats[0]
        if any(stats is not merged for stats in source_stats[1:]):
            raise ValueError(
                "Training datasets must share one premerged normalization artifact per "
                f"embodiment; found unmerged stats for {emb_name}. Refusing to let the "
                "training pipeline silently use only the first dataset."
            )
        merged_by_emb[emb_name] = merged

    if not merged_by_emb:
        return None, None

    emb_stats = merged_by_emb.get("DRONE") or next(iter(merged_by_emb.values()))
    action_stats = emb_stats.get("action", {})
    q99 = action_stats.get("q99")
    if q99 is None:
        return None, merged_by_emb

    result_action = _reduce_enactive_action_stats(action_stats)
    result: dict = {
        "action": result_action
    }

    state_stats = emb_stats.get("state", {})
    if isinstance(state_stats, dict) and state_stats.get("min") is not None and state_stats.get("max") is not None:
        result["state"] = {
            "min": np.asarray(state_stats["min"], dtype=np.float32).tolist(),
            "max": np.asarray(state_stats["max"], dtype=np.float32).tolist(),
            "q01": np.asarray(state_stats.get("q01", state_stats["min"]), dtype=np.float32).tolist(),
            "q99": np.asarray(state_stats.get("q99", state_stats["max"]), dtype=np.float32).tolist(),
            "mean": np.asarray(state_stats["mean"], dtype=np.float32).tolist() if state_stats.get("mean") is not None else None,
            "std": np.asarray(state_stats["std"], dtype=np.float32).tolist() if state_stats.get("std") is not None else None,
        }

    return result, merged_by_emb


def _resolve_action_horizon_stats_reduction(train_dataset) -> bool:
    """Resolve the checkpoint contract from the transforms used for training."""

    datasets = getattr(train_dataset, "datasets", None)
    if datasets is None:
        datasets = [train_dataset]

    source_reductions: list[bool] = []
    for dataset in datasets:
        action_normalizers = [
            transform
            for transform in getattr(dataset, "transforms", ())
            if isinstance(transform, NormalizeTransform) and "action" in transform.keys
        ]
        decisions = {
            transform.reduces_horizon_stats("action")
            for transform in action_normalizers
        }
        if len(decisions) > 1:
            raise ValueError(
                "A sharded trajectory source has conflicting action horizon-stat "
                "reduction transforms"
            )
        source_reductions.append(next(iter(decisions), False))

    if len(set(source_reductions)) > 1:
        raise ValueError(
            "All sharded trajectory sources must use the same action horizon-stat "
            "reduction contract so one checkpoint can reproduce training normalization"
        )
    return source_reductions[0] if source_reductions else False


def _build_enactive_trajectory_stats_plans(
    *,
    enactive_cfg,
    transform_metadata: dict[str, Any],
) -> list[dict[str, Any]]:
    plans: list[dict[str, Any]] = []
    for index, ds_cfg in enumerate(enactive_cfg.datasets):
        if str(getattr(ds_cfg, "step_selection", "all")).strip().lower() != "all":
            continue
        raw_count = selected_step_count(getattr(ds_cfg, "step_index_path", None), LeRobotEpisodeLoader(ds_cfg.path).episode_lengths)
        sample_fraction = source_sample_fraction(
            {"sample_fraction": getattr(ds_cfg, "sample_fraction", 1.0)}
        )
        expected_count = effective_sample_count(raw_count, sample_fraction)
        selection_seed = int(enactive_cfg.seed) + index
        workers = _resolve_sharded_trajectory_stats_workers(
            ds_cfg.path,
            shard_size=enactive_cfg.shard_size,
            requested_workers=_resolve_enactive_norm_stats_workers(None),
        )
        source_contract = {
            "path": str(ds_cfg.path),
            "adapter": str(ds_cfg.adapter),
            "dataset_type": str(ds_cfg.dataset_type),
            "key_action_horizon": getattr(ds_cfg, "key_action_horizon", None),
            "raw_count": raw_count,
            **({"step_index": step_index_identity(ds_cfg.step_index_path)} if getattr(ds_cfg, "step_index_path", None) else {}),
            "sample_fraction": sample_fraction,
            "selection_seed": selection_seed,
            "expected_count": expected_count,
            "transform_metadata": _per_dataset_transform_metadata(
                ds_cfg,
                transform_metadata,
            ),
        }
        plans.append(
            {
                "dataset": ds_cfg,
                "path": str(ds_cfg.path),
                "adapter": str(ds_cfg.adapter),
                "dataset_type": str(ds_cfg.dataset_type),
                "contract_sha256": stable_sha256(source_contract),
                "raw_count": raw_count,
                "sample_fraction": sample_fraction,
                "selection_seed": selection_seed,
                "expected_count": expected_count,
                "workers": workers,
                "seed": selection_seed,
            }
        )
    if not plans:
        raise ValueError("sharded trajectory stats require at least one all-step source")
    return plans


def _coerce_enactive_transform_metadata(transform_metadata) -> dict:
    """Convert optional runtime metadata into a mutable dict for sharded_trajectory."""
    if transform_metadata is None:
        return {}
    if isinstance(transform_metadata, dict):
        return dict(transform_metadata)
    if hasattr(transform_metadata, "model_dump"):
        return dict(transform_metadata.model_dump())
    if hasattr(transform_metadata, "dict"):
        return dict(transform_metadata.dict())
    try:
        return dict(transform_metadata)
    except Exception:
        return {"dataset_metadata": transform_metadata}


def _resolve_enactive_canonical_action_config(
    canonical_cfg: dict,
    *,
    enactive_cfg,
    action_horizon: int,
    is_main_process: bool,
) -> dict:
    """Fill ``target_path_length_m`` for sharded trajectory data (``traj_align_length_m: 0``).

    Mirrors the map trajectory canonical-action resolver.
    For each dataset it samples the *un-aligned* pipeline (canonical off, dynamic off) and
    measures the XY arc length spanned by the configured ``action_horizon`` window, takes the
    per-dataset mean, then the mean across datasets as the single global target.
    The horizon comes from config (``action_horizon``), never hardcoded.
    """
    resolved = dict(canonical_cfg)
    if resolved.get("target_path_length_m") is not None:
        return resolved

    auto_max_samples = int(resolved.get("auto_max_samples", 5000))
    seed = int(resolved.get("auto_seed", 42))
    datasets = list(getattr(enactive_cfg, "datasets", []) or [])
    per_ds = max(20, auto_max_samples // max(1, len(datasets)))

    base_meta = {"trajectory_representation": "step_delta", "action_horizon": int(action_horizon)}

    def _arc(action) -> float:
        a = np.asarray(action, dtype=np.float64)
        if a.ndim != 2 or a.shape[1] < 2:
            return 0.0
        return float(np.sum(np.hypot(a[:, 0], a[:, 1])))

    ds_means: list[float] = []
    summaries: list[str] = []
    for ds_cfg in datasets:
        if not os.path.exists(ds_cfg.path):
            continue
        try:
            unaligned_source = replace(ds_cfg, traj_align_length_m=None)
            type_cfg = _resolve_dataset_type_config(unaligned_source, base_meta)
            ds = ShardedEpisodeDataset(
                loader=LeRobotEpisodeLoader(ds_cfg.path),
                step_extractor=type_cfg.stats_extractor,
                embodiment_id=type_cfg.embodiment_id,
                transforms=type_cfg.stats_transforms,
                shard_size=256,
                shuffle=True,
                seed=seed,
                transform_metadata=base_meta,
            )
            arcs: list[float] = []
            for i, step in enumerate(ds):
                arcs.append(_arc(step.get("action")))
                if i + 1 >= per_ds:
                    break
            if arcs:
                m = float(np.mean(arcs))
                ds_means.append(m)
                summaries.append(f"{Path(ds_cfg.path).name}:{m:.4f}m")
        except Exception as e:  # pragma: no cover - per-dataset robustness
            logger.warning("[traj_align auto] skip %s: %s", ds_cfg.path, e)

    if not ds_means:
        raise ValueError(
            "traj_align_length_m=0 (auto) but could not measure any dataset's "
            f"h{action_horizon} path length to infer target_path_length_m"
        )

    target = float(np.mean(np.asarray(ds_means, dtype=np.float64)))
    resolved["target_path_length_m"] = target
    resolved["target_path_length_source"] = "auto_enactive_horizon_path_mean"
    resolved["target_path_length_dataset_means"] = summaries
    if is_main_process:
        logger.info(
            "✓ canonical_action auto target_path_length_m=%.4fm from per-dataset h%d means: %s",
            target,
            int(action_horizon),
            ", ".join(summaries),
        )
    return resolved


def _prepare_enactive_transform_metadata(
    transform_metadata,
    *,
    dataset_cfg: dict[str, Any],
    enactive_cfg,
    traj_repr: str,
    action_horizon: int,
    is_main_process: bool,
    understander_sampling_config: dict | str | None = None,
    generator_memory_size: int | None = None,
    understander_memory_size: int | None = None,
    canonical_action_horizon: int | None = None,
) -> dict:
    """Build the sharded_trajectory transform metadata shared by training and stats warmup.

    ``canonical_action_horizon`` overrides the horizon used to auto-resolve the
    canonical-action target; when None the metadata's ``action_horizon`` is used.
    """
    metadata = _coerce_enactive_transform_metadata(transform_metadata)
    metadata.setdefault("trajectory_representation", traj_repr)
    metadata.setdefault("action_horizon", int(action_horizon))
    metadata.setdefault("valid_action_dim", int(dataset_cfg.get("valid_action_dim") or 4))
    _install_understander_image_metadata(metadata, dataset_cfg.get("understander_image_resolution"))
    _install_understander_multiview_metadata(metadata, dataset_cfg.get("understander_multiview"))
    if dataset_cfg.get("cot_source_key") is not None:
        metadata["cot_source_key"] = str(dataset_cfg.get("cot_source_key"))
    if dataset_cfg.get("decel_zone_m") is not None:
        metadata["decel_zone_m"] = float(dataset_cfg["decel_zone_m"])
    metadata["canonical_sampling_rule"] = dataset_cfg.get("canonical_sampling_rule", "arc_length_v1")
    canonical_cfg = _canonical_action_config_from_dataset_cfg(dataset_cfg)
    if isinstance(canonical_cfg, dict):
        if canonical_cfg.get("enabled") and canonical_cfg.get("target_path_length_m") is None:
            canonical_cfg = _resolve_enactive_canonical_action_config(
                canonical_cfg,
                enactive_cfg=enactive_cfg,
                action_horizon=(
                    int(metadata["action_horizon"])
                    if canonical_action_horizon is None
                    else int(canonical_action_horizon)
                ),
                is_main_process=is_main_process,
            )
        metadata["canonical_action"] = canonical_cfg
    if understander_sampling_config is not None:
        metadata["understander_sampling"] = understander_sampling_config
    if "understander_sampling" in metadata and not metadata["understander_sampling"]:
        metadata.pop("understander_sampling", None)
    generator_memory_size = _positive_int_or_none(generator_memory_size)
    understander_memory_size = _positive_int_or_none(understander_memory_size)
    if generator_memory_size is not None:
        metadata.setdefault("generator_memory_size", generator_memory_size)
    if understander_memory_size is not None:
        metadata["understander_memory_size"] = understander_memory_size
    return metadata


def build_sharded_trajectory_data(
    *,
    config: dict,
    world_size: int,
    rank: int,
    is_main_process: bool,
    traj_repr: str,
    action_horizon: int,
    require_trajectory_stats: bool = False,
    emit_discrete_action_target: bool = False,
    output_dir: str | os.PathLike[str] | None = None,
    generator_memory_size: int | None = None,
    understander_memory_size: int | None = None,
    understander_sampling_config: dict | str | None = None,
    local_batch_size: int | None = None,
    transform_metadata=None,
    eval_mode: bool = False,
    inspect_sample: bool = True,
    cache_dir: str | os.PathLike[str] | None = None,
) -> VLADataBuildResult:
    base_config, dagger_dataset_entries = _split_dagger_dataset_entries(config)
    if base_config.get("sequence") is not None and dagger_dataset_entries:
        raise ValueError("trajectory sequence mode cannot mix single-step DAgger replay sources")
    navigation = base_config.get("_navigation_normalization")
    premerged_norm_stats_path = base_config.get("premerged_norm_stats_path")
    if not base_config.get("datasets"):
        raise RuntimeError("sharded_trajectory DAgger training requires at least one non-DAgger base dataset.")
    enactive_cfg = load_sharded_dataset_config(base_config)
    if is_main_process:
        logger.info(
            f"✓ sharded_trajectory config: {len(enactive_cfg.datasets)} base datasets, "
            f"{len(dagger_dataset_entries)} dagger replay datasets, "
            f"shard_size={enactive_cfg.shard_size}, "
            f"group_by_length={enactive_cfg.group_by_length}, "
            f"length_group_bucket_count={enactive_cfg.length_group_bucket_count}"
        )

    generator_memory_size = _positive_int_or_none(generator_memory_size)
    understander_memory_size = _positive_int_or_none(understander_memory_size)
    enactive_transform_metadata = _prepare_enactive_transform_metadata(
        transform_metadata,
        dataset_cfg=base_config,
        enactive_cfg=enactive_cfg,
        traj_repr=traj_repr,
        action_horizon=int(action_horizon),
        is_main_process=is_main_process,
        understander_sampling_config=understander_sampling_config,
        generator_memory_size=generator_memory_size,
        understander_memory_size=understander_memory_size,
    )
    canonical_history_target_path_length_m = (
        merge_canonical_history_target_values(
            [
                resolved_canonical_history_target_path_length_m(
                    _per_dataset_transform_metadata(
                        ds_cfg,
                        enactive_transform_metadata,
                    ).get("canonical_action")
                )
                for ds_cfg in enactive_cfg.datasets
            ]
        )
    )

    if navigation is not None:
        enactive_transform_metadata["navigation_normalization"] = navigation
        enactive_transform_metadata["navigation_selections"] = config.get("_navigation_selections", {})
    elif premerged_norm_stats_path:
        resolved_cache_dir = _resolve_enactive_norm_stats_cache_dir(
            cache_dir=cache_dir,
            output_dir=output_dir,
        )
        runtime_stats_path = _prepare_enactive_premerged_runtime_stats(
            premerged_norm_stats_path,
            cache_dir=resolved_cache_dir,
            action_horizon=int(action_horizon),
            valid_action_dim=int(enactive_transform_metadata.get("valid_action_dim") or 4),
        )
        for ds_cfg in enactive_cfg.datasets:
            ds_cfg.norm_stats_path = str(runtime_stats_path)
        if is_main_process:
            logger.info(
                "[norm_stats] Using checkpoint-local premerged runtime stats: %s",
                runtime_stats_path,
            )
    else:
        _ensure_enactive_norm_stats_files(
            enactive_cfg=enactive_cfg,
            transform_metadata=enactive_transform_metadata,
            output_dir=output_dir,
            is_main_process=is_main_process,
            cache_dir=cache_dir,
            rank=rank,
            world_size=world_size,
        )

    trajectory_stats_payload = None
    if require_trajectory_stats:
        trajectory_stats_plans = _build_enactive_trajectory_stats_plans(
            enactive_cfg=enactive_cfg,
            transform_metadata=enactive_transform_metadata,
        )
        trajectory_stats_identity = build_trajectory_stats_identity(
            action_horizon=int(action_horizon),
            trajectory_representation=traj_repr,
            source_plans=trajectory_stats_plans,
        )
        trajectory_stats_payload = ensure_distributed_trajectory_stats(
            output_dir=output_dir,
            expected_identity=trajectory_stats_identity,
            compute_payload=lambda: compute_trajectory_stats_payload(
                identity=trajectory_stats_identity,
                source_plans=trajectory_stats_plans,
                transform_metadata=enactive_transform_metadata,
                shard_size=enactive_cfg.shard_size,
                action_horizon=int(action_horizon),
            ),
            rank=rank,
            world_size=world_size,
        )

    train_dataset = build_sharded_dataset(
        enactive_cfg,
        rank=rank,
        world_size=world_size,
        transform_metadata=enactive_transform_metadata,
        emit_discrete_action_target=emit_discrete_action_target,
        local_batch_size=_positive_int_or_none(local_batch_size) or 0,
        eval_mode=eval_mode,
    )
    if is_main_process:
        logger.info(f"✓ Final VLA Dataset created. Per-rank samples: {len(train_dataset)}")
    if is_main_process and inspect_sample:
        try:
            from enactive.data.common.data_inspect import inspect_data

            with closing(iter(train_dataset)) as sample_iter:
                inspect_data(next(sample_iter), name="sharded_trajectory sample")
        except Exception as exc:
            logger.warning("Failed to inspect sharded_trajectory sample: %s", exc)

    if navigation is not None:
        norm_stats = enactive_norm_stats = navigation
    else:
        norm_stats, enactive_norm_stats = _enactive_norm_stats_from_dataset(train_dataset)
    if norm_stats is None:
        raise ValueError(
            "sharded_trajectory norm stats were generated but not loaded into the training dataset. "
            "Training must not continue with raw, unnormalized actions."
        )
    if trajectory_stats_payload is not None:
        norm_stats["traj"] = dict(trajectory_stats_payload["global"]["stats"])
    if navigation is None:
        norm_stats = align_norm_stats_to_action_horizon(norm_stats, action_horizon)
    reduce_action_horizon_stats = _resolve_action_horizon_stats_reduction(train_dataset)
    if dagger_dataset_entries:
        exclude_base_trajectory = config.get("dagger_exclude_base_trajectory", False)
        replay_components: list[tuple[Dataset, str]] = []
        for component_index, item in enumerate(dagger_dataset_entries):
            d_path = item.get("path")
            if not d_path or not os.path.exists(d_path):
                if navigation is not None or exclude_base_trajectory:
                    raise FileNotFoundError(f"Configured replay source does not exist: {d_path}")
                if is_main_process:
                    logger.warning("⚠️ DAgger path not found, skipping: %s", d_path)
                continue
            replay_stats = norm_stats
            selected_task = item.get("navigation_task")
            if navigation is not None:
                from enactive.core.common.navigation_normalization import NavigationNormalization
                selection = config.get("_navigation_selections", {}).get(selected_task)
                selected_task = selection["normalization_task"] if selection else selected_task
                replay_stats = NavigationNormalization.from_dict(navigation)[selected_task].data_statistics()
            dagger_dataset = DaggerVLADataset(
                d_path,
                trajectory_representation=traj_repr,
                action_stats=replay_stats["action"],
                state_stats=replay_stats.get("state", replay_stats["action"]),
                navigation_task=item.get("navigation_task") if navigation is not None else None,
                normalization_task=selected_task if navigation is not None else None,
                action_horizon=action_horizon,
                valid_action_dim=4,
                understander_memory_size=understander_memory_size or 10,
                correction_only=bool(item.get("correction_only", False)),
                understander_image_size=(
                    int(enactive_transform_metadata.get("understander_image_width", 480)),
                    int(enactive_transform_metadata.get("understander_image_height", 270)),
                ),
            )
            sample_fraction = source_sample_fraction(item)
            if sample_fraction < 1.0:
                dagger_dataset = DeterministicFractionDataset(
                    dagger_dataset,
                    sample_fraction=sample_fraction,
                    seed=enactive_cfg.seed + component_index,
                )
            replay_components.append(
                (
                    dagger_dataset,
                    f"dagger_jsonl:{d_path}",
                )
            )
        if replay_components:
            components: list[tuple[object, str]] = []
            if not exclude_base_trajectory:
                components.append((train_dataset, "sharded_base"))
            components.extend(replay_components)
            train_dataset = IterableMixtureDataset(
                components,
                seed=enactive_cfg.seed,
                rank=rank,
                world_size=world_size,
                local_batch_size=_positive_int_or_none(local_batch_size) or 0,
                sampling_mode=normalize_sampling_mode(config.get("sampling")),
            )
            if is_main_process:
                logger.info("✓ Added DAgger JSONL iterable replay mixture: %s", train_dataset.component_summary())
    if is_main_process:
        logger.info("[norm_stats] enactive stats loaded and merged for training/checkpoint metadata.")
        logger.info("✓ Eval disabled for sharded_trajectory IterableDataset.")

    return VLADataBuildResult(
        data_kind="trajectory",
        train_dataset=train_dataset,
        eval_dataset=None,
        norm_stats=norm_stats,
        state_layouts=(NAVIGATION_STATE_LAYOUT,),
        collation_contract="trajectory_sequence" if enactive_cfg.sequence is not None else "single_step",
        checkpoint_norm_stats=enactive_norm_stats,
        navigation_training_tasks=tuple(sorted({entry["navigation_task"] for entry in config["datasets"]})) if navigation is not None else (),
        navigation_normalization_sources=config.get("_navigation_normalization_sources"),
        reduce_action_horizon_stats=reduce_action_horizon_stats,
        canonical_history_target_path_length_m=canonical_history_target_path_length_m,
        canonical_sampling_rule=merge_canonical_sampling_rules([
            resolved_canonical_sampling_rule(_per_dataset_transform_metadata(ds_cfg, enactive_transform_metadata).get("canonical_action"))
            for ds_cfg in enactive_cfg.datasets
        ]),
    )


def ensure_sharded_trajectory_norm_stats_for_config(
    config: dict,
    *,
    output_dir: str | os.PathLike[str] | None = None,
    traj_repr: str = "step_delta",
    action_horizon: int | None = None,
    generator_memory_size: int | None = None,
    understander_memory_size: int | None = None,
    understander_sampling_config: dict | str | None = None,
    transform_metadata=None,
    cache_dir: str | os.PathLike[str] | None = None,
    max_steps: int | None = None,
    workers: int | None = None,
    expected_datasets: int | None = None,
) -> dict[str, Any]:
    """Generate missing sharded_trajectory norm stats without constructing a trainer."""
    # Imported lazily to avoid loading the training data stack in config-only commands.
    from enactive.data.vla import normalize_dataset_config

    dataset_cfg, data_kind = normalize_dataset_config(config, "auto")
    if any(entry.get("navigation_task") is not None for entry in dataset_cfg["datasets"]):
        from enactive.data.adapters import get_dataset_adapter
        from enactive.core.common.navigation_normalization import NavigationNormalization, navigation_task
        from .navigation_stats import prepare_task_statistics
        entries = [entry for entry in dataset_cfg["datasets"] if entry.get("kind") == "trajectory"]
        if dataset_cfg.get("premerged_norm_stats_path") or any(entry.get("norm_stats_path") for entry in entries):
            raise ValueError("Task statistics warmup prepares data statistics; remove premerged/source overrides")
        if (int(action_horizon or dataset_cfg.get("action_horizon") or 16) != 16
                or traj_repr != "step_delta"):
            raise ValueError("Task normalization warmup requires H16 / step_delta")
        if any(get_dataset_adapter(entry["adapter"]).builder not in {"canonical_sharded", "dagger_replay"}
               for entry in entries):
            raise ValueError("Task normalization warmup requires canonical sharded or dagger replay data")
        if expected_datasets is not None and len(entries) != int(expected_datasets):
            raise ValueError("warmup-trajectory-stats dataset-count guard failed before computation")
        tasks = sorted({navigation_task(entry.get("navigation_task")) for entry in entries})
        resolved, audits = [], []
        for task in tasks:
            stats, audit = prepare_task_statistics(
                dataset_cfg, task, output_dir=output_dir, cache_dir=cache_dir,
                max_steps=max_steps, workers=workers, generator_memory_size=generator_memory_size,
                understander_memory_size=understander_memory_size,
                understander_sampling_config=understander_sampling_config,
            )
            resolved.append((task, stats))
            audits.extend(audit["datasets"])
        statuses = [item["status"] for item in audits]
        return {"kind": "trajectory", "execution": "sharded", "action_horizon": 16,
                "cache_dir": str(_resolve_enactive_norm_stats_cache_dir(cache_dir=cache_dir, output_dir=output_dir)),
                "max_steps": max_steps,
                "normalization": NavigationNormalization(tuple(resolved)).to_dict(), "datasets": audits,
                "counts": {"datasets": len(audits), "initial_ready": statuses.count("existing"),
                           "existing": statuses.count("existing"), "computed": statuses.count("computed"),
                           "explicit": 0, "waited": 0}}
    if data_kind == "mixed":
        dataset_cfg = dict(dataset_cfg)
        dataset_cfg["datasets"] = [
            dict(entry)
            for entry in dataset_cfg.get("datasets", [])
            if entry.get("kind") == "trajectory"
        ]
    if data_kind not in {"mixed", "trajectory"}:
        raise ValueError(
            "warmup-trajectory-stats requires trajectory entries, "
            f"got {data_kind!r}"
        )
    dataset_cfg = dict(dataset_cfg)
    dataset_cfg["datasets"] = [
        dict(entry)
        for entry in dataset_cfg.get("datasets", [])
        if str(entry.get("execution", "")).strip().lower() == "sharded"
    ]
    if not dataset_cfg["datasets"]:
        raise ValueError("warmup-trajectory-stats config has no sharded trajectory entries")
    for entry in dataset_cfg["datasets"]:
        entry.pop("kind", None)
        entry.pop("storage", None)
        entry.pop("execution", None)

    actual_datasets = len(dataset_cfg.get("datasets") or [])
    if expected_datasets is not None and actual_datasets != int(expected_datasets):
        raise ValueError(
            "warmup-trajectory-stats dataset-count guard failed before computation: "
            f"expected={int(expected_datasets)}, actual={actual_datasets}"
        )

    resolved_action_horizon = int(action_horizon or dataset_cfg.get("action_horizon") or 32)
    enactive_cfg = load_sharded_dataset_config(dataset_cfg)
    enactive_transform_metadata = _prepare_enactive_transform_metadata(
        transform_metadata,
        dataset_cfg=dataset_cfg,
        enactive_cfg=enactive_cfg,
        traj_repr=traj_repr,
        action_horizon=resolved_action_horizon,
        is_main_process=True,
        understander_sampling_config=understander_sampling_config,
        generator_memory_size=generator_memory_size,
        understander_memory_size=understander_memory_size,
        canonical_action_horizon=resolved_action_horizon,
    )

    return _ensure_enactive_norm_stats_files(
        enactive_cfg=enactive_cfg,
        transform_metadata=enactive_transform_metadata,
        output_dir=output_dir,
        is_main_process=True,
        cache_dir=cache_dir,
        max_steps=max_steps,
        workers=workers,
    )
