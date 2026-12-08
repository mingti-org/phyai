"""Validate and merge OVON native terminal results."""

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


METRICS = ("distance_to_goal", "success", "spl", "soft_spl")


def _validate_native_metrics(native):
    metrics = native["metrics"]
    if native.get("benchmark_valid") is False:
        if native.get("reason") != "invalid_benchmark_episode":
            raise ValueError("invalid OVON benchmark result lacks the typed reason")
        error = native.get("benchmark_error")
        if not isinstance(error, dict) or error.get("kind") != "non_finite_native_metrics":
            raise ValueError("invalid OVON benchmark result lacks diagnostics")
        if not error.get("metrics"):
            raise ValueError("invalid OVON benchmark result lacks metric names")
        for key in METRICS:
            value = metrics[key]
            if value is not None and not math.isfinite(float(value)):
                raise ValueError("non-finite OVON metric was not sanitized: " + key)
        return False
    for key in METRICS:
        if not math.isfinite(float(metrics[key])):
            raise ValueError("non-finite OVON metric: " + key)
    return True


def _benchmark_summary(rows):
    valid = [row for row in rows if row.get("benchmark_valid") is not False]
    invalid = [row for row in rows if row.get("benchmark_valid") is False]
    return {
        "benchmark_valid": not invalid,
        "valid_completed": len(valid),
        "invalid_benchmark_episodes": [
            {
                **identity_record(episode_identity(row)),
                "reason": row["reason"],
                "benchmark_error": row["benchmark_error"],
            }
            for row in invalid
        ],
        "metrics": {
            name: (
                sum(float(row["metrics"][name]) for row in valid) / len(valid)
                if valid
                else None
            )
            for name in METRICS
        },
        "metric_denominators": {name: len(valid) for name in METRICS},
    }


def _policy_release_error(raw):
    """Require an ACK unless a typed invalid reset never called the policy."""
    native = raw.get("termination_info", {})
    if (
        not raw.get("server_episode_end_error")
        and not raw.get("server_episode_end")
        and raw.get("server_episode_end_skipped") == "policy_not_started"
        and raw.get("num_act_calls") == 0
        and raw.get("end_reason") == raw.get("termination_kind") == "invalid_benchmark_episode"
        and native.get("schema") == "ovon_episode_result_v1"
        and native.get("native_complete") is True
        and native.get("benchmark_valid") is False
        and native.get("reason") == "invalid_benchmark_episode"
        and native.get("native_step") == 0
        and native.get("policy_calls") == 0
    ):
        return None
    return policy_release_error(raw)


def validate_ovon(task: dict, path: Path | str) -> None:
    """A terminal lease releases its policy session, if one was started."""
    _validate_ovon_result(task["payload"], load_episode_result(path))


def _validate_ovon_result(payload: dict, raw: dict) -> None:
    native = raw.get("termination_info", {})
    if any(
        raw.get(field) in {"server_error", "execution_error", "max_calls"}
        for field in ("end_reason", "termination_kind")
    ):
        raise ValueError("OVON attempt is not a completed native episode")
    if (
        _policy_release_error(raw)
        or native.get("schema") != "ovon_episode_result_v1"
        or not native.get("native_complete")
    ):
        raise ValueError("OVON attempt lacks native terminal result or episode_end ACK")
    if episode_identity(native) != episode_identity(payload):
        raise ValueError("OVON result identity mismatch")
    _validate_native_metrics(native)


def validate_ovon_collection(task: dict, path: Path | str) -> None:
    """Validate an assisted OVON attempt and its committed replay receipt."""
    _validate_ovon_collection_result(task["payload"], load_episode_result(path))


def _validate_ovon_collection_result(payload: dict, raw: dict) -> None:
    from enactive.data.dagger.replay import committed_episode_index

    native = raw.get("termination_info", {})
    if (
        raw.get("server_episode_end_error")
        or not raw.get("server_episode_end")
        or native.get("schema") != "ovon_collection_episode_result_v1"
        or episode_identity(native) != episode_identity(payload)
        or str(native.get("source_scene")) != str(payload["source_scene"])
        or str(native.get("selection_identity")) != str(payload["selection_identity"])
    ):
        raise ValueError("OVON collection result identity/receipt mismatch")
    abort_reasons = {
        "accepted_teacher_unavailable",
        "accepted_teacher_precision_limited",
    }
    abort_reason = str(raw.get("termination_kind", ""))
    if abort_reason in abort_reasons:
        if native.get("native_complete") or native.get("reason") != abort_reason:
            raise ValueError("invalid OVON controlled teacher-abort terminal result")
        committed_episode_index(raw)
        return
    if any(
        raw.get(field) in {"server_error", "execution_error", "max_calls"}
        for field in ("end_reason", "termination_kind")
    ) or not native.get("native_complete"):
        raise ValueError("OVON collection attempt is incomplete")
    for key in METRICS:
        if not math.isfinite(float(native["metrics"][key])):
            raise ValueError("non-finite OVON collection metric: " + key)
    committed_episode_index(raw)


def finalize_results(output: Path, summary: dict) -> int:
    config = json.loads((output / "effective_benchmark_config.json").read_text())
    rows, result, missing = finite_results(
        output, summary["episodes"], config["episodes"],
        validate_row=_validate_ovon_result, release_error=_policy_release_error,
    )
    result = {
        "schema": "ovon_benchmark_summary_v1",
        **result,
        "missing_episodes": [identity_record(key) for key in sorted(missing)],
        **_benchmark_summary(rows),
    }
    write_benchmark_results(output, rows, result)
    logging.getLogger(__name__).info(
        "OVON pass: completed=%d/%d errors=%d partial=%d",
        len(rows), result["requested"], len(result["errors"]), len(result["partial"]),
    )
    return 0 if result["complete"] else 1


def merge_scheduled_ovon_results(paths, output, episodes, *, scheduler_state):
    """Merge native metrics with the shared scheduler attempt ledger."""
    rows, summary = scheduled_results(
        paths, episodes, scheduler_state=scheduler_state,
        validate_row=_validate_ovon_result, release_error=_policy_release_error,
    )
    summary = {
        "schema": "ovon_benchmark_summary_v1",
        **summary,
        **_benchmark_summary(rows),
    }
    write_benchmark_results(Path(output), rows, summary)
    return rows


def merge_scheduled_ovon_collection(paths, output, episodes, *, scheduler_state):
    """Summarize assisted outcomes while excluding unavailable attempts from replay."""
    output = Path(output)
    expected = {episode_identity(item): item for item in episodes}
    completed, unavailable, precision_limited, seen = [], [], [], set()
    errors, duplicates = [], []
    for path in paths:
        path = Path(path)
        try:
            raw = load_episode_result(path)
            native = raw["termination_info"]
            identity = episode_identity(native)
            if identity in seen:
                duplicates.append({"path": str(path), **identity_record(identity)})
                continue
            if identity not in expected:
                raise ValueError("unexpected OVON collection result")
            _validate_ovon_collection_result(expected[identity], raw)
            seen.add(identity)
            row = {
                **native,
                "folder": str(path.parent),
                "wall_time_s": raw.get("wall_time_s"),
            }
            if raw.get("termination_kind") == "accepted_teacher_unavailable":
                unavailable.append(row)
            elif raw.get("termination_kind") == "accepted_teacher_precision_limited":
                precision_limited.append(row)
            else:
                completed.append(row)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append({"path": str(path), "error": str(exc)})
    missing = set(expected) - seen
    with (output / "result.json").open("w") as stream:
        for row in completed:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "schema": "ovon_collection_summary_v1",
        "complete": (
            scheduler_state["status"] == "complete"
            and not missing
            and not errors
            and not duplicates
        ),
        "status": scheduler_state["status"],
        "reason": scheduler_state.get("reason", ""),
        "cleanup_errors": scheduler_state.get("cleanup_errors", []),
        "requested": len(expected),
        "completed_native": len(completed),
        "accepted_teacher_unavailable": len(unavailable),
        "accepted_teacher_precision_limited": len(precision_limited),
        "errors": errors,
        "duplicates": duplicates,
        "teacher_abort_diagnostics": [
            {
                **identity_record(episode_identity(row)),
                "reason": row["reason"],
                "teacher_diagnostics": row.get("teacher_diagnostics", {}),
            }
            for row in [*unavailable, *precision_limited]
        ],
        "missing_episodes": [identity_record(key) for key in sorted(missing)],
        "metrics": {
            name: (
                sum(float(row["metrics"][name]) for row in completed) / len(completed)
                if completed
                else None
            )
            for name in METRICS
        },
        "normalization_usage": normalization_usage(completed),
        "scheduler_state": "scheduler_state.json",
    }
    (output / "collection_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)
    )
    return {
        "completed": completed,
        "unavailable": unavailable,
        "precision_limited": precision_limited,
    }
