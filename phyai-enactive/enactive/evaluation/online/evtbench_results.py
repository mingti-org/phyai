"""EVTBench result loading, merging, and official metric summaries."""

from __future__ import annotations

from enactive.core.common.navigation_normalization import normalization_usage

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Iterable
from enactive.core.common.json_utils import atomic_write_text as _atomic_text
from enactive.evaluation.online.result_ledger import load_episode_result


_REQUIRED_METRICS = ("success", "following_step", "total_step", "collision")



def _dataset_index(row: dict[str, Any]) -> int | None:
    termination_info = row.get("termination_info")
    if isinstance(termination_info, dict) and termination_info.get("dataset_index") is not None:
        return int(termination_info["dataset_index"])
    if row.get("dataset_index") is not None:
        return int(row["dataset_index"])
    episode_id = str(row.get("episode_id", ""))
    suffix = episode_id.rsplit("_", 1)[-1]
    return int(suffix) if suffix.isdigit() else None


def _normalized_row(row: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(row)
    termination_info = row.get("termination_info")
    metrics = termination_info if isinstance(termination_info, dict) else {}
    dataset_index = _dataset_index(row)
    if dataset_index is not None:
        normalized["dataset_index"] = dataset_index
    for key in (
        "split",
        "official_episode_id",
        "scene_id",
        *_REQUIRED_METRICS,
        "finish",
        "status",
        "reason",
        "following_rate",
    ):
        if key in metrics:
            normalized[key] = metrics[key]
    return normalized


def _has_metrics(row: dict[str, Any]) -> bool:
    return all(key in row for key in (*_REQUIRED_METRICS, "scene_id", "official_episode_id"))


def _resolve_artifact_folder(row: dict[str, Any], source: Path, artifact_root: Path | None) -> None:
    folder_value = row.get("folder")
    if artifact_root is None or folder_value is None or folder_value == "":
        return
    folder = Path(str(folder_value))
    if folder.is_absolute() or source.parent == artifact_root:
        return
    absolute = (source.parent / folder).resolve()
    try:
        row["folder"] = absolute.relative_to(artifact_root).as_posix()
    except ValueError:
        row["folder"] = str(absolute)


def read_evtbench_rows(
    paths: Iterable[str | Path],
    *,
    artifact_root: str | Path | None = None,
) -> tuple[list[dict[str, Any]], list[int]]:
    artifact_root_path = Path(artifact_root).resolve() if artifact_root is not None else None
    rows_by_index: dict[int, dict[str, Any]] = {}
    duplicate_indices: set[int] = set()
    for path_value in paths:
        path = Path(path_value)
        if not path.is_file():
            continue
        if path.name == "summary.json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            raw_rows = payload.get("episodes", [])
        else:
            raw_rows = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        for raw_row in raw_rows:
            row = _normalized_row(raw_row)
            _resolve_artifact_folder(row, path, artifact_root_path)
            dataset_index = _dataset_index(row)
            if dataset_index is None:
                continue
            if dataset_index in rows_by_index:
                existing = rows_by_index[dataset_index]
                if _has_metrics(existing) and _has_metrics(row):
                    duplicate_indices.add(dataset_index)
                elif not _has_metrics(existing) and _has_metrics(row):
                    rows_by_index[dataset_index] = row
                continue
            rows_by_index[dataset_index] = row
    rows = [rows_by_index[index] for index in sorted(rows_by_index)]
    return rows, sorted(duplicate_indices)


def valid_dataset_indices(rows: Iterable[dict[str, Any]], *, suite: str) -> set[int]:
    return {
        int(row["dataset_index"])
        for row in rows
        if str(row.get("split", "")).lower() == suite.lower()
        and _has_metrics(row)
    }


def _reference_total_steps(evtbench_root: Path, row: dict[str, Any]) -> int:
    scene_key = Path(str(row.get("scene_id", ""))).name.split(".", 1)[0]
    official_episode_id = str(row.get("official_episode_id", ""))
    reference = evtbench_root / "track_episode_step" / scene_key / f"{official_episode_id}.json"
    actual_steps = int(row.get("total_step", 0))
    if not reference.is_file():
        return actual_steps
    payload = json.loads(reference.read_text(encoding="utf-8"))
    return max(int(payload["total_step"]), actual_steps)


def write_evtbench_summary(
    rows: list[dict[str, Any]],
    output_dir: str | Path,
    *,
    evtbench_root: str | Path,
    suite: str,
    expected_indices: Iterable[int],
    duplicate_indices: Iterable[int] = (),
) -> dict[str, Any]:
    output = Path(output_dir)
    root = Path(evtbench_root)
    expected = set(int(index) for index in expected_indices)
    actual = {int(row["dataset_index"]) for row in rows if row.get("dataset_index") is not None}
    invalid = sorted(
        int(row["dataset_index"])
        for row in rows
        if row.get("dataset_index") is not None
        and (
            str(row.get("split", "")).lower() != suite.lower()
            or not _has_metrics(row)
        )
    )
    scored_indices = expected.difference(invalid)
    scored = [row for row in rows if int(row["dataset_index"]) in scored_indices]
    count = len(scored)
    following_steps = sum(int(row["following_step"]) for row in scored)
    following_denominator_steps = sum(_reference_total_steps(root, row) for row in scored)
    failed_statuses = Counter(
        str(
            row.get("status")
            if str(row.get("status", "")).lower() not in ("", "normal")
            else row.get("reason") or row.get("end_reason") or "unknown"
        )
        for row in scored
        if not bool(row["success"])
    )
    summary = {
        "normalization_usage": normalization_usage(rows),
        "suite": suite.lower(),
        "expected_episode_count": len(expected),
        "episode_count": len(rows),
        "scored_episode_count": count,
        "success_rate": (
            float(sum(bool(row["success"]) for row in scored) / count) if count else 0.0
        ),
        "following_rate": (
            float(following_steps / following_denominator_steps)
            if following_denominator_steps
            else 0.0
        ),
        "collision_rate": (
            float(sum(float(row["collision"]) for row in scored) / count) if count else 0.0
        ),
        "following_step": following_steps,
        "following_denominator_step": following_denominator_steps,
        "missing_dataset_indices": sorted(expected - actual),
        "unexpected_dataset_indices": sorted(actual - expected),
        "duplicate_dataset_indices": sorted(set(int(index) for index in duplicate_indices)),
        "invalid_dataset_indices": invalid,
        "failure_status_counts": dict(sorted(failed_statuses.items())),
    }
    for key in ("success_rate", "following_rate", "collision_rate"):
        if not math.isfinite(summary[key]):
            raise ValueError(f"EVTBench summary produced non-finite {key}")
    _atomic_text(output / "summary.json", json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return summary


def merge_evtbench_results(
    result_paths: Iterable[str | Path],
    output_dir: str | Path,
    *,
    evtbench_root: str | Path,
    suite: str,
    expected_indices: Iterable[int],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    output = Path(output_dir)
    rows, duplicate_indices = read_evtbench_rows(result_paths, artifact_root=output)
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    _atomic_text(output / "result.json", payload)
    summary = write_evtbench_summary(
        rows,
        output,
        evtbench_root=evtbench_root,
        suite=suite,
        expected_indices=expected_indices,
        duplicate_indices=duplicate_indices,
    )
    return rows, summary


__all__ = [
    "merge_evtbench_results",
    "read_evtbench_rows",
    "valid_dataset_indices",
    "write_evtbench_summary",
]


def validate_evtbench(task, path):
    raw = load_episode_result(path)
    row = _normalized_row(raw)
    payload = task["payload"]
    if valid_dataset_indices([row], suite=payload["suite"]) != {payload["dataset_index"]}:
        raise ValueError("EVTBench attempt has no unique, complete native result")
    if (
        str(row["scene_id"]) != payload["scene_path"]
        or str(row["official_episode_id"]) != payload["episode_id"]
    ):
        raise ValueError("EVTBench result identity mismatch")
    for field in ("end_reason", "termination_kind"):
        if row.get(field) in {"server_error", "execution_error", "max_calls"}:
            raise ValueError(f"EVTBench attempt is not a completed native episode: {row[field]}")
    if not all(math.isfinite(float(row[key])) for key in ("success", "collision", "total_step", "following_step")):
        raise ValueError("non-finite EVTBench metrics")
    if payload.get("collection"):
        from enactive.data.dagger.replay import committed_episode_index

        committed_episode_index(raw)
