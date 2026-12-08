"""Audit and merge contract-matched post-transform enactive norm statistics."""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from .stats import RunningStats, load_norm_stats, save_norm_stats


def _atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temp_path = Path(stream.name)
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def _action_stats(path: str | Path) -> tuple[dict[str, Any], RunningStats]:
    all_stats = load_norm_stats(path)
    embodiment = all_stats.get("DRONE")
    if embodiment is None and all_stats:
        embodiment = next(iter(all_stats.values()))
    action = embodiment.get("action") if isinstance(embodiment, dict) else None
    if not isinstance(action, dict):
        raise ValueError(f"enactive norm stats have no action field: {path}")
    state = action.get("_running_state")
    if not isinstance(state, dict):
        raise ValueError(
            "enactive norm stats need action._running_state for a training-style merged audit: "
            f"{path}"
        )
    running = RunningStats.from_state_dict(state)
    return action, running


def _same_count(left: int, right: float | int | None) -> bool | None:
    if right is None:
        return None
    return math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=1e-6)


def _count_check(count: int, expected: float | int | None) -> dict[str, Any]:
    if expected is None:
        return {"expected": None, "delta": None, "matches": None}
    return {
        "expected": expected,
        "delta": float(count) - float(expected),
        "matches": _same_count(count, expected),
    }


def _episode_length_sum(dataset_path: str | Path) -> int:
    path = Path(dataset_path) / "meta" / "episodes.jsonl"
    total = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                total += int(json.loads(line)["length"])
    return total


def _yaw_horizons(action_stats: dict[str, Any]) -> list[dict[str, float | int]]:
    arrays = {
        key: np.asarray(action_stats[key], dtype=np.float64)
        for key in ("mean", "std", "min", "max", "q01", "q99")
    }
    shape = arrays["q01"].shape
    if len(shape) != 2 or shape[1] < 4:
        raise ValueError(f"Expected action stats shaped [horizon, >=4], got {shape}")
    if any(value.shape != shape for value in arrays.values()):
        shapes = {key: value.shape for key, value in arrays.items()}
        raise ValueError(f"Inconsistent action-stat shapes: {shapes}")
    return [
        {
            "horizon": horizon + 1,
            "mean_deg": float(arrays["mean"][horizon, 3]),
            "std_deg": float(arrays["std"][horizon, 3]),
            "min_deg": float(arrays["min"][horizon, 3]),
            "max_deg": float(arrays["max"][horizon, 3]),
            "q01_deg": float(arrays["q01"][horizon, 3]),
            "q99_deg": float(arrays["q99"][horizon, 3]),
        }
        for horizon in range(shape[0])
    ]


def write_enactive_norm_stats_audit(
    ensure_audit: dict[str, Any],
    output_dir: str | Path,
    *,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Write exact count checks and training-style merged histogram stats."""
    output_dir = Path(output_dir)
    if "normalization" in ensure_audit:
        from enactive.core.common.navigation_normalization import NavigationNormalization
        snapshot = NavigationNormalization.from_dict(ensure_audit["normalization"]).to_dict()
        summary = {**ensure_audit, "config_path": str(config_path) if config_path else None}
        for filename, payload in (("normalization.json", snapshot), ("summary.json", summary)):
            target = output_dir / filename
            if target.exists():
                if json.loads(target.read_text()) != payload:
                    raise FileExistsError(f"Refusing to replace an existing statistics audit: {target}")
            else:
                _atomic_write_json(target, payload)
        return summary
    source_states: list[RunningStats] = []
    source_rows: list[dict[str, Any]] = []
    partial_stats = int(ensure_audit.get("max_steps") or 0) > 0

    for item in ensure_audit.get("datasets", []):
        action, running = _action_stats(item["norm_stats_path"])
        source_states.append(running)
        running_state = action["_running_state"]
        state_count = int(running_state["count"])
        count = int(action.get("count", state_count))
        if count != state_count:
            raise ValueError(
                f"action.count={count} differs from _running_state.count={state_count}: "
                f"{item['norm_stats_path']}"
            )

        contract = item.get("contract") or {}
        spec = contract.get("spec") or {}
        info = (spec.get("source_identity") or {}).get("info_summary") or {}
        info_frames = info.get("total_frames")
        episode_length_sum = _episode_length_sum(item["dataset_path"])
        expected_count = item.get("expected_count")
        processed_steps = item.get("processed_steps")
        checks = {
            "info_total_frames": _count_check(count, info_frames),
            "episode_length_sum": _count_check(count, episode_length_sum),
            "expected_count": _count_check(count, expected_count),
            "processed_steps": _count_check(count, processed_steps),
        }
        abnormal_reasons = []
        for name, check in checks.items():
            if check["matches"] is not False:
                continue
            # A bounded smoke intentionally differs from full source counts;
            # processed_steps is still required to match exactly.
            if partial_stats and name != "processed_steps":
                continue
            if spec.get("step_index") and name in {"info_total_frames", "episode_length_sum"}:
                continue  # Explicit anchors intentionally select a source subset.
            abnormal_reasons.append(name)
        source_rows.append(
            {
                "dataset_path": item["dataset_path"],
                "dataset_type": item["dataset_type"],
                "expected_count": expected_count,
                "status": item["status"],
                "norm_stats_path": item["norm_stats_path"],
                "contract_sha256": item["contract_sha256"],
                "source_total_frames": info_frames,
                "source_total_episodes": info.get("total_episodes"),
                "source_episode_length_sum": episode_length_sum,
                "processed_steps": processed_steps,
                "action_count": count,
                "count_checks": checks,
                "abnormal_count": bool(abnormal_reasons),
                "abnormal_reasons": abnormal_reasons,
                "yaw_q01_deg_by_horizon": np.asarray(
                    action["q01"], dtype=np.float64
                )[:, 3].tolist(),
                "yaw_q99_deg_by_horizon": np.asarray(
                    action["q99"], dtype=np.float64
                )[:, 3].tolist(),
            }
        )

    if not source_states:
        raise ValueError("Cannot audit an empty enactive norm-stats manifest")

    merged = RunningStats.merge(*source_states)
    merged_action = merged.get_statistics()
    merged_action["_running_state"] = merged.state_dict()
    horizons = _yaw_horizons(merged_action)
    type_counts = Counter(row["dataset_type"] for row in source_rows)
    status_counts = Counter(row["status"] for row in source_rows)
    anomalies = [row for row in source_rows if row["abnormal_count"]]
    pointnav_rows = [
        row for row in source_rows if "POINT" in row["dataset_type"].upper()
    ]
    pointnav_anomalies = [row for row in pointnav_rows if row["abnormal_count"]]
    anomaly_reason_counts = Counter(
        reason for row in anomalies for reason in row["abnormal_reasons"]
    )
    pointnav_reason_counts = Counter(
        reason for row in pointnav_anomalies for reason in row["abnormal_reasons"]
    )

    summary = {
        "config": str(config_path) if config_path is not None else None,
        "cache_dir": ensure_audit.get("cache_dir"),
        "action_horizon": ensure_audit.get("action_horizon"),
        "max_steps": ensure_audit.get("max_steps"),
        "partial_stats": partial_stats,
        "dataset_count": len(source_rows),
        "dataset_type_counts": dict(sorted(type_counts.items())),
        "status_counts": dict(sorted(status_counts.items())),
        "merged_action_count": int(merged_action["count"]),
        "source_info_total_frames": int(
            sum(row["source_total_frames"] or 0 for row in source_rows)
        ),
        "source_episode_length_total": int(
            sum(row["source_episode_length_sum"] for row in source_rows)
        ),
        "expected_count_total": int(
            sum(row["expected_count"] or 0 for row in source_rows)
        ),
        "count_anomaly_count": len(anomalies),
        "count_anomaly_reason_counts": dict(sorted(anomaly_reason_counts.items())),
        "processed_count_mismatch_count": anomaly_reason_counts.get(
            "processed_steps", 0
        ),
        "runtime_processed_count_unknown_count": sum(
            row["processed_steps"] is None for row in source_rows
        ),
        "episode_length_count_mismatch_count": anomaly_reason_counts.get(
            "episode_length_sum", 0
        ),
        "source_metadata_count_mismatch_count": anomaly_reason_counts.get(
            "info_total_frames", 0
        ),
        "expected_count_mismatch_count": anomaly_reason_counts.get(
            "expected_count", 0
        ),
        "pointnav_dataset_count": len(pointnav_rows),
        "pointnav_count_anomaly_count": len(pointnav_anomalies),
        "pointnav_count_anomaly_reason_counts": dict(
            sorted(pointnav_reason_counts.items())
        ),
        "pointnav_count_anomalies": [
            {
                "dataset_path": row["dataset_path"],
                "action_count": row["action_count"],
                "source_total_frames": row["source_total_frames"],
                "source_episode_length_sum": row["source_episode_length_sum"],
                "expected_count": row["expected_count"],
                "processed_steps": row["processed_steps"],
                "abnormal_reasons": row["abnormal_reasons"],
            }
            for row in pointnav_anomalies
        ],
        "yaw_by_horizon": horizons,
        "yaw_across_horizons": {
            "q01_min_deg": min(item["q01_deg"] for item in horizons),
            "q01_max_deg": max(item["q01_deg"] for item in horizons),
            "q99_min_deg": min(item["q99_deg"] for item in horizons),
            "q99_max_deg": max(item["q99_deg"] for item in horizons),
        },
        "artifacts": {
            "manifest": str(output_dir / "manifest.json"),
            "summary": str(output_dir / "summary.json"),
            "merged_stats": str(output_dir / "merged_enactive_norm_stats.json"),
        },
    }

    manifest = {**ensure_audit, "datasets": source_rows}
    _atomic_write_json(output_dir / "manifest.json", manifest)
    _atomic_write_json(output_dir / "summary.json", summary)
    save_norm_stats(
        {"DRONE": {"action": merged_action}},
        output_dir / "merged_enactive_norm_stats.json",
    )
    return summary
