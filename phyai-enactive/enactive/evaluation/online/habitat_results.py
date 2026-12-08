"""Habitat JSONL result loading, merging, and metric summaries."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from enactive.core.common.json_utils import atomic_write_text as _atomic_text
from enactive.core.common.navigation_normalization import normalization_usage
from enactive.evaluation.online.habitat_ndtw import summarize_ndtw, validate_result as validate_ndtw_result


DEFAULT_CLOSED_LOOP_THRESHOLDS_M = (1.0, 3.0)
COMPLETED_TERMINATION_KINDS = frozenset(
    {"model_stop", "budget_exhausted", "environment_done"}
)
ACCEPTED_TEACHER_UNAVAILABLE = "accepted_teacher_unavailable"


def habitat_terminal_status(row: dict[str, Any]) -> str:
    kind = str(row.get("termination_kind") or "").strip()
    if kind in COMPLETED_TERMINATION_KINDS:
        return "completed"
    if kind == ACCEPTED_TEACHER_UNAVAILABLE:
        return "accepted_teacher_unavailable"
    raise ValueError(
        "Habitat result row has no recognized terminal status: "
        f"scene_id={row.get('scene_id')!r} episode_id={row.get('episode_id')!r} "
        f"termination_kind={kind!r}"
    )


def _spl(success: float, shortest_path_length: float, path_length: float) -> float:
    return success * shortest_path_length / max(path_length, shortest_path_length)


def metrics_at_threshold(rows: list[dict[str, Any]], threshold_m: float) -> dict[str, Any]:
    values = {"sr": [], "spl": [], "os": [], "ne": []}
    invalid_episode_ids: list[str] = []
    for row in rows:
        final_distance = float(row["ne"])
        min_distance = float(row["min_distance"])
        path_length = float(row["path_length"])
        shortest_path_length = float(row["shortest_path_length"])
        stopped = bool(row["stopped"])
        native_threshold = float(row["success_distance"])

        if abs(native_threshold - threshold_m) < 1e-6:
            success = float(row["success"])
            oracle_success = float(row["os"])
            spl = float(row["spl"])
        else:
            success = float(stopped and final_distance <= threshold_m)
            oracle_success = float(min_distance <= threshold_m)
            spl = (
                _spl(success, shortest_path_length, path_length)
                if math.isfinite(shortest_path_length) and shortest_path_length > 0.0
                else float("nan")
            )

        values["sr"].append(success)
        values["os"].append(oracle_success)
        if all(
            math.isfinite(value)
            for value in (final_distance, min_distance, path_length, shortest_path_length, spl)
        ) and shortest_path_length > 0.0:
            values["spl"].append(spl)
            values["ne"].append(final_distance)
        else:
            invalid_episode_ids.append(str(row["episode_id"]))

    count = len(rows)
    invalid_count = len(invalid_episode_ids)
    return {
        "sr": float(sum(values["sr"]) / count) if count else 0.0,
        "spl": float(sum(values["spl"]) / count) if count and not invalid_count else None,
        "os": float(sum(values["os"]) / count) if count else 0.0,
        "ne": float(sum(values["ne"]) / count) if count and not invalid_count else None,
        "count": count,
        "valid_count": count - invalid_count,
        "invalid_count": invalid_count,
        "invalid_episode_ids": invalid_episode_ids,
        "threshold_m": float(threshold_m),
    }


def read_result_rows(
    paths: Iterable[str | Path],
    *,
    diagnostics: dict[str, Any] | None = None,
    prepare_to_append: bool = False,
) -> list[dict[str, Any]]:
    """Read unique episodes, optionally retaining pre-deduplication evidence.

    ``input_count`` counts parsed records, excluding interrupted partial tails;
    ``duplicate_episode_keys`` records the identity of each repeated record.
    A single writer resuming a run may set ``prepare_to_append`` to discard an
    interrupted final line or add the missing newline after a complete record.
    """
    rows: list[dict[str, Any]] = []
    seen: dict[tuple[str, str], dict[str, Any]] = {}
    if diagnostics is not None:
        diagnostics.update(input_count=0, duplicate_episode_keys=[])
    for path_value in paths:
        path = Path(path_value)
        if not path.is_file():
            continue
        payload = path.read_bytes()
        lines = payload.splitlines(keepends=True)
        unterminated_tail = bool(payload) and not payload.endswith((b"\n", b"\r"))
        for line_number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                if not unterminated_tail or line_number != len(lines):
                    raise ValueError(f"Malformed Habitat result JSON at {path}:{line_number}: {exc}") from exc
                if prepare_to_append:
                    with path.open("r+b") as stream:
                        stream.truncate(len(payload) - len(line))
                break
            if not isinstance(row, dict):
                raise ValueError(f"Expected a Habitat result object at {path}:{line_number}")
            key = (str(row.get("scene_id", "")), str(row.get("episode_id", "")))
            if diagnostics is not None:
                diagnostics["input_count"] += 1
            if key in seen:
                previous = seen[key]
                contract = previous.get("ndtw_contract")
                validate_ndtw_result(row, contract)
                if contract is not None:
                    validate_ndtw_result(previous, contract)
                    if previous["ndtw"] != row["ndtw"]:
                        raise ValueError(f"conflicting duplicate nDTW result: {key}")
                if diagnostics is not None:
                    diagnostics["duplicate_episode_keys"].append(key)
                continue
            seen[key] = row
            rows.append(row)
        else:
            if prepare_to_append and unterminated_tail:
                with path.open("ab") as stream:
                    stream.write(b"\n")
    return rows


def _episode_sort_key(row: dict[str, Any]) -> tuple[str, int, str]:
    episode_id = str(row.get("episode_id", ""))
    try:
        numeric_id = int(episode_id)
    except ValueError:
        numeric_id = 2**63 - 1
    return str(row.get("scene_id", "")), numeric_id, episode_id



def _mean(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [float(row[key]) for row in rows]
    return float(sum(values) / len(values)) if values and all(map(math.isfinite, values)) else None


def write_habitat_summary(
    rows: list[dict[str, Any]],
    output_dir: str | Path,
    *,
    native_success_distance_m: float,
) -> dict[str, Any]:
    output = Path(output_dir)
    statuses = [habitat_terminal_status(row) for row in rows]
    metric_rows = [row for row, status in zip(rows, statuses) if status == "completed"]
    unavailable_rows = [
        row
        for row, status in zip(rows, statuses)
        if status == "accepted_teacher_unavailable"
    ]
    threshold_metrics = {
        f"{threshold:g}m": metrics_at_threshold(metric_rows, threshold)
        for threshold in DEFAULT_CLOSED_LOOP_THRESHOLDS_M
    }
    ndtw_summary = summarize_ndtw(rows, metric_rows)
    summary = {
        **ndtw_summary,
        "normalization_usage": normalization_usage(rows),
        "sucs_all": _mean(metric_rows, "success"),
        "spls_all": _mean(metric_rows, "spl"),
        "oss_all": _mean(metric_rows, "os"),
        "nes_all": _mean(metric_rows, "ne"),
        "length": len(metric_rows),
        "resolved_total": len(rows),
        "completed_total": len(metric_rows),
        "teacher_unavailable_total": len(unavailable_rows),
        "teacher_unavailable_by_reason": dict(
            sorted(
                Counter(
                    str(row.get("termination_reason") or "unknown")
                    for row in unavailable_rows
                ).items()
            )
        ),
        "success_distance": float(native_success_distance_m),
        "metrics_by_threshold": threshold_metrics,
    }
    metrics_summary = {
        **ndtw_summary,
        "normalization_usage": summary["normalization_usage"],
        "native_success_distance_m": float(native_success_distance_m),
        "thresholds_m": list(DEFAULT_CLOSED_LOOP_THRESHOLDS_M),
        "metrics_by_threshold": threshold_metrics,
        "resolved_total": len(rows),
        "completed_total": len(metric_rows),
        "teacher_unavailable_total": len(unavailable_rows),
        "teacher_unavailable_by_reason": summary[
            "teacher_unavailable_by_reason"
        ],
        "legacy": {
            "sucs_all": summary["sucs_all"],
            "spls_all": summary["spls_all"],
            "oss_all": summary["oss_all"],
            "nes_all": summary["nes_all"],
            "length": summary["length"],
            "success_distance": summary["success_distance"],
        },
    }
    _atomic_text(output / "summary.json", json.dumps(summary, indent=2) + "\n")
    _atomic_text(output / "metrics_summary.json", json.dumps(metrics_summary, indent=2) + "\n")
    return metrics_summary


def merge_habitat_results(
    result_paths: Iterable[str | Path],
    output_dir: str | Path,
    *,
    native_success_distance_m: float,
) -> list[dict[str, Any]]:
    output = Path(output_dir)
    rows = sorted(read_result_rows(result_paths), key=_episode_sort_key)
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    write_habitat_summary(
        rows,
        output,
        native_success_distance_m=native_success_distance_m,
    )
    _atomic_text(output / "result.json", payload)
    return rows


__all__ = [
    "DEFAULT_CLOSED_LOOP_THRESHOLDS_M",
    "ACCEPTED_TEACHER_UNAVAILABLE",
    "COMPLETED_TERMINATION_KINDS",
    "habitat_terminal_status",
    "merge_habitat_results",
    "metrics_at_threshold",
    "read_result_rows",
    "write_habitat_summary",
]


def validate_habitat(task, path):
    with Path(path).open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if len(rows) != 1 or not isinstance(rows[0], dict):
        raise ValueError("Habitat attempt must contain exactly one native result object")
    row, = rows
    payload = task["payload"]
    collection = bool(payload.get("collection"))
    status = habitat_terminal_status(row)
    teacher_unavailable = collection and status == "accepted_teacher_unavailable"
    if (str(row["scene_id"]), str(row["episode_id"])) != (
        payload["scene_id"],
        payload["episode_id"],
    ) or (status != "completed" and not teacher_unavailable):
        raise ValueError("Habitat result identity/termination mismatch")
    validate_ndtw_result(row, payload.get("ndtw_contract"))
    undefined_distances = {"ne", "min_distance", "shortest_path_length"}
    for key in (
        "success",
        "spl",
        "os",
        "ne",
        "min_distance",
        "path_length",
        "shortest_path_length",
        "success_distance",
    ):
        if teacher_unavailable and key in undefined_distances and row[key] is None:
            continue
        if row[key] is None or not math.isfinite(float(row[key])):
            raise ValueError("non-finite Habitat metric: " + key)
    shortest = row["shortest_path_length"]
    if (shortest is not None and float(shortest) <= 0) or "stopped" not in row:
        raise ValueError("incomplete Habitat metric contract")
    if collection:
        from enactive.data.dagger.replay import committed_episode_index

        committed_episode_index(row)
