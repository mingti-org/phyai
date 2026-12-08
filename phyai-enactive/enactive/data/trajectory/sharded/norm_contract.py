"""Versioned content contract for post-transform normalization statistics."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any


NORM_STATS_CONTRACT_KEY = "__normalization_contract__"
NORM_STATS_CONTRACT_SCHEMA_VERSION = 1
ENACTIVE_NORM_STATS_PIPELINE_VERSION = "post_transform_normalization_v1"
ENACTIVE_NORM_STATS_ALGORITHM_VERSION = 2


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def stable_sha256(value: Any) -> str:
    """Return a stable SHA256 for JSON-compatible data."""
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def finalize_norm_stats_contract(spec: dict[str, Any]) -> dict[str, Any]:
    """Wrap a contract spec with its schema version and stable digest."""
    canonical_spec = json.loads(_canonical_json_bytes(spec))
    return {
        "schema_version": NORM_STATS_CONTRACT_SCHEMA_VERSION,
        "sha256": stable_sha256(canonical_spec),
        "spec": canonical_spec,
    }


def validate_norm_stats_contract(contract: Any) -> tuple[bool, str]:
    if not isinstance(contract, dict):
        return False, "missing contract"
    if contract.get("schema_version") != NORM_STATS_CONTRACT_SCHEMA_VERSION:
        return False, f"unsupported schema_version={contract.get('schema_version')!r}"
    spec = contract.get("spec")
    if not isinstance(spec, dict):
        return False, "missing contract spec"
    expected = stable_sha256(spec)
    actual = contract.get("sha256")
    if actual != expected:
        return False, f"contract sha256 mismatch: stored={actual!r}, computed={expected}"
    return True, "ok"


def norm_stats_contracts_match(
    actual: Any,
    expected: Any,
) -> tuple[bool, str]:
    actual_valid, actual_reason = validate_norm_stats_contract(actual)
    if not actual_valid:
        return False, actual_reason
    expected_valid, expected_reason = validate_norm_stats_contract(expected)
    if not expected_valid:
        raise ValueError(f"Invalid expected norm-stats contract: {expected_reason}")
    if actual["sha256"] != expected["sha256"]:
        return False, (
            "contract digest differs: "
            f"actual={actual['sha256']}, expected={expected['sha256']}"
        )
    return True, "ok"


def _hash_file(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    size = 0
    line_count = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
            line_count += chunk.count(b"\n")
    if size and not _ends_with_newline(path):
        line_count += 1
    return {
        "size_bytes": size,
        "sha256": digest.hexdigest(),
        "line_count": line_count,
    }


def _ends_with_newline(path: Path) -> bool:
    with path.open("rb") as stream:
        if path.stat().st_size == 0:
            return True
        stream.seek(-1, 2)
        return stream.read(1) == b"\n"


def _build_parquet_manifest(dataset_path: Path) -> dict[str, Any]:
    """Fingerprint pose parquet membership without reading large column payloads."""
    data_root = dataset_path / "data"
    digest = hashlib.sha256()
    file_count = 0
    total_size = 0
    newest_mtime_ns = 0
    if data_root.is_dir():
        for directory, dirnames, filenames in os.walk(data_root):
            dirnames.sort()
            for filename in sorted(filenames):
                if not filename.endswith(".parquet"):
                    continue
                path = Path(directory) / filename
                stat = path.stat()
                relative = path.relative_to(dataset_path).as_posix()
                record = f"{relative}\0{stat.st_size}\0{stat.st_mtime_ns}\n"
                digest.update(record.encode("utf-8"))
                file_count += 1
                total_size += int(stat.st_size)
                newest_mtime_ns = max(newest_mtime_ns, int(stat.st_mtime_ns))
    return {
        "format": "relative_path_size_mtime_v1",
        "file_count": file_count,
        "total_size_bytes": total_size,
        "newest_mtime_ns": newest_mtime_ns,
        "sha256": digest.hexdigest(),
    }


def build_enactive_source_identity(dataset_path: str | Path) -> dict[str, Any]:
    """Build a path-independent identity from required LeRobot metadata files."""
    root = Path(dataset_path)
    info_path = root / "meta" / "info.json"
    episodes_path = root / "meta" / "episodes.jsonl"
    missing = [str(path) for path in (info_path, episodes_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Cannot build enactive norm-stats source identity; missing metadata: "
            f"{missing}"
        )

    info = json.loads(info_path.read_text(encoding="utf-8"))
    summary_keys = (
        "codebase_version",
        "robot_type",
        "total_episodes",
        "total_frames",
        "total_tasks",
        "total_videos",
        "total_chunks",
        "chunks_size",
        "fps",
    )
    files = {
        "meta/info.json": _hash_file(info_path),
        "meta/episodes.jsonl": _hash_file(episodes_path),
    }
    # episodes_stats contains per-episode observation.state summaries and is the
    # cheapest content-derived fingerprint available in LeRobot v2.1 datasets.
    # Hash it when present so replacing pose parquet data together with its
    # generated metadata cannot silently reuse an older action-stat cache.
    for relative_path in (
        "meta/episodes_stats.jsonl",
        "meta/modality.json",
    ):
        optional_path = root / relative_path
        if optional_path.is_file():
            files[relative_path] = _hash_file(optional_path)
    payload = {
        "format": "lerobot_metadata_v1",
        "info_summary": {key: info[key] for key in summary_keys if key in info},
        "files": files,
        "parquet_manifest": _build_parquet_manifest(root),
    }
    return {**payload, "sha256": stable_sha256(payload)}


def build_enactive_norm_stats_contract(
    *,
    dataset_path: str | Path,
    dataset_type: str,
    trajectory_representation: str,
    action_horizon: int,
    key_action_horizon: int,
    valid_action_dim: int,
    canonical_action_enabled: bool,
    canonical_target_path_length_m: float | None,
    canonical_sampling_rule: dict | None = None,
    decel_zone_m: float | None,
    dynamic_pose_window_enabled: bool,
    dynamic_max_window_frames: int | None,
    stats_transform: str,
    max_steps: int,
    seed: int,
    stats_workers: int = 32,
    stats_shard_size: int = 2048,
    num_bins: int = 5000,
) -> dict[str, Any]:
    """Build the complete cache contract for one dataset's stats pipeline."""
    from enactive.core.common.spatial_sampling import resolve_sampling_rule
    rule = resolve_sampling_rule("arc_length_v1" if canonical_sampling_rule is None else canonical_sampling_rule) if canonical_action_enabled else None
    spec = {
        "pipeline_version": ENACTIVE_NORM_STATS_PIPELINE_VERSION,
        "trajectory_representation": str(trajectory_representation).strip().lower(),
        "action_horizon": int(action_horizon),
        "dataset_type": str(dataset_type).strip().upper(),
        "key_action_horizon": int(key_action_horizon),
        "valid_action_dim": int(valid_action_dim),
        "pose_representation": {
            "input": "xyz_quat_xyzw",
            "output": "xyz_yaw_deg",
        },
        "canonical_action_enabled": bool(canonical_action_enabled),
        "sampling_rule": rule,
        "canonical_target_path_length_m": (
            float(canonical_target_path_length_m)
            if canonical_target_path_length_m is not None
            else None
        ),
        "decel_zone_m": float(decel_zone_m) if decel_zone_m is not None else None,
        "dynamic_pose_window": {
            "enabled": bool(dynamic_pose_window_enabled),
            "target_path_length_m": (
                float(canonical_target_path_length_m)
                if dynamic_pose_window_enabled
                and canonical_target_path_length_m is not None
                else None
            ),
            "max_window_frames": (
                int(dynamic_max_window_frames)
                if dynamic_max_window_frames is not None
                else None
            ),
        },
        "stats_transform": str(stats_transform),
        "algorithm": {
            "name": "welford_histogram_quantiles",
            "version": ENACTIVE_NORM_STATS_ALGORITHM_VERSION,
            "num_bins": int(num_bins),
            "quantiles": [0.01, 0.99],
            "max_steps": int(max_steps),
            "seed": int(seed),
            "workers": int(stats_workers),
            "shard_size": int(stats_shard_size),
            "partition": "episode_shard_rank_exact_quota_v1",
            "shuffle": False,
        },
        "source_identity": build_enactive_source_identity(dataset_path),
    }
    return finalize_norm_stats_contract(spec)
