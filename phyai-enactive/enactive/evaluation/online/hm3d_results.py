"""Finalize one finite HM3D pass using native terminal metrics and protocol ACKs."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path

from enactive.core.common.navigation_normalization import normalization_usage
from .result_ledger import (
    episode_identity,
    finite_results,
    identity_record,
    load_episode_result,
    policy_release_error,
    scheduled_results,
    write_benchmark_results,
)


METRICS = ("success", "spl", "soft_spl")


def _metric_means(rows: list[dict]) -> dict[str, float | None]:
    return {
        name: sum(float(row["metrics"][name]) for row in rows) / len(rows) if rows else None
        for name in METRICS
    }


def finalize_results(output: Path, summary: dict) -> int:
    config = json.loads((output / "effective_benchmark_config.json").read_text())
    rows, result, missing = finite_results(
        output, summary["episodes"], config["episodes"],
        validate_row=_validate_hm3d_result, release_error=policy_release_error,
    )
    result = {
        "schema": "hm3d_benchmark_summary_v1",
        **result,
        "missing_dataset_indices": sorted(key[0] for key in missing),
        "metrics": _metric_means(rows),
    }
    write_benchmark_results(output, rows, result)
    logging.getLogger(__name__).info(
        "HM3D pass: completed=%d/%d errors=%d partial=%d",
        len(rows), result["requested"], len(result["errors"]), len(result["partial"]),
    )
    return 0 if result["complete"] else 1


def validate_hm3d(task: dict, path: Path | str) -> None:
    """Only native terminal results with confirmed policy release can complete a lease."""
    _validate_hm3d_result(task["payload"], load_episode_result(path))


def _validate_hm3d_result(payload: dict, raw: dict) -> None:
    native = raw.get("termination_info", {})
    if any(
        raw.get(field) in {"server_error", "execution_error", "max_calls"}
        for field in ("end_reason", "termination_kind")
    ):
        raise ValueError("HM3D attempt is not a completed native episode")
    if (
        policy_release_error(raw)
        or native.get("schema") != "hm3d_episode_result_v1"
        or not native.get("native_complete")
    ):
        raise ValueError("HM3D attempt lacks native terminal result or episode_end ACK")
    if episode_identity(native) != episode_identity(payload):
        raise ValueError("HM3D result identity mismatch")
    for key in METRICS:
        if not math.isfinite(float(native["metrics"][key])):
            raise ValueError("non-finite HM3D metric: " + key)


def validate_hm3d_collection(task: dict, path: Path | str) -> None:
    """Validate one assisted collection attempt without inventing native metrics."""
    _validate_hm3d_collection_result(task["payload"], load_episode_result(path))


def _validate_hm3d_collection_result(payload: dict, raw: dict) -> None:
    from enactive.data.dagger.replay import committed_episode_index

    native = raw.get("termination_info", {})
    if (
        raw.get("server_episode_end_error")
        or not raw.get("server_episode_end")
        or native.get("schema") != "hm3d_collection_episode_result_v1"
        or episode_identity(native) != episode_identity(payload)
        or str(native.get("source_scene")) != str(payload["source_scene"])
        or str(native.get("selection_identity")) != str(payload["selection_identity"])
    ):
        raise ValueError("HM3D collection result identity/receipt mismatch")
    unavailable = raw.get("termination_kind") == "accepted_teacher_unavailable"
    if unavailable:
        if native.get("native_complete") or native.get("reason") != "accepted_teacher_unavailable":
            raise ValueError("invalid HM3D teacher-unavailable terminal result")
        return
    if any(
        raw.get(field) in {"server_error", "execution_error", "max_calls"}
        for field in ("end_reason", "termination_kind")
    ) or not native.get("native_complete"):
        raise ValueError("HM3D collection attempt is incomplete")
    for key in METRICS:
        if not math.isfinite(float(native["metrics"][key])):
            raise ValueError("non-finite HM3D collection metric: " + key)
    committed_episode_index(raw)


def merge_scheduled_hm3d_results(paths, output, episodes, *, scheduler_state):
    """Merge native metrics with the shared scheduler attempt ledger."""
    rows, summary = scheduled_results(
        paths, episodes, scheduler_state=scheduler_state,
        validate_row=_validate_hm3d_result, release_error=policy_release_error,
    )
    summary = {
        "schema": "hm3d_benchmark_summary_v1",
        **summary,
        "metrics": _metric_means(rows),
        "missing_dataset_indices": sorted(row["dataset_index"] for row in summary["missing_episodes"]),
    }
    write_benchmark_results(Path(output), rows, summary)
    return rows


def merge_scheduled_hm3d_collection(paths, output, episodes, *, scheduler_state):
    """Summarize assisted outcomes while keeping unavailable attempts out of replay."""
    output = Path(output)
    expected = {episode_identity(item): item for item in episodes}
    completed, unavailable, seen = [], [], set()
    for path in paths:
        raw = load_episode_result(path)
        native = raw["termination_info"]
        identity = episode_identity(native)
        if identity in seen or identity not in expected:
            raise ValueError("duplicate or unexpected HM3D collection result")
        _validate_hm3d_collection_result(expected[identity], raw)
        seen.add(identity)
        row = {**native, "folder": str(Path(path).parent), "wall_time_s": raw.get("wall_time_s")}
        if raw.get("termination_kind") == "accepted_teacher_unavailable":
            unavailable.append(row)
        else:
            completed.append(row)
    missing = set(expected) - seen
    with (output / "result.json").open("w") as stream:
        for row in completed:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "schema": "hm3d_collection_summary_v1",
        "complete": scheduler_state["status"] == "complete" and not missing,
        "status": scheduler_state["status"],
        "requested": len(expected),
        "completed_native": len(completed),
        "accepted_teacher_unavailable": len(unavailable),
        "missing_episodes": [identity_record(key) for key in sorted(missing)],
        "metrics": _metric_means(completed),
        "normalization_usage": normalization_usage(completed),
        "scheduler_state": "scheduler_state.json",
    }
    (output / "collection_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return {"completed": completed, "unavailable": unavailable}
