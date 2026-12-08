"""Shared finite-pass and scheduler result accounting for navigation benchmarks.

Native validation, policy-release exceptions, and metric denominators remain
owned by each benchmark. Only scheduler-published paths contribute metrics.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
import json
from pathlib import Path
from typing import Any

from enactive.core.common.json_utils import atomic_write_text
from enactive.core.common.navigation_normalization import normalization_usage
from enactive.core.common.policy_protocol import episode_end_acknowledged

EpisodeIdentity = tuple[int, str, str]


def episode_identity(item: dict[str, Any]) -> EpisodeIdentity:
    return int(item["dataset_index"]), str(item["scene_id"]), str(item["episode_id"])


def identity_record(key: EpisodeIdentity) -> dict[str, Any]:
    return dict(zip(("dataset_index", "scene_id", "episode_id"), key))


def load_episode_result(path: Path | str) -> dict[str, Any]:
    """Validate the JSON object boundary shared by validators and result accounting."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("episode result must be a JSON object")
    if not isinstance(raw.get("termination_info", {}), dict):
        raise ValueError("episode result termination_info must be a JSON object")
    for field in ("end_reason", "termination_kind"):
        if field in raw and not isinstance(raw[field], str):
            raise ValueError(f"episode result {field} must be a string")
    return raw


def policy_release_error(raw: dict[str, Any]) -> str | None:
    error = raw.get("server_episode_end_error")
    if error:
        return str(error)
    acknowledgement = raw.get("server_episode_end")
    if not acknowledgement:
        return "Missing episode_end confirmation"
    if not episode_end_acknowledged(acknowledgement):
        return "Invalid episode_end confirmation"
    return None


def scheduled_results(
    paths: Iterable[Path | str],
    episodes: Iterable[dict[str, Any]],
    *,
    scheduler_state: dict[str, Any],
    validate_row: Callable[[dict[str, Any], dict[str, Any]], None],
    release_error: Callable[[dict[str, Any]], str | None],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    expected = {episode_identity(item): item for item in episodes}
    rows, errors, partial, protocol_failures, duplicates = [], [], [], [], []
    completed, seen, inspected = set(), set(), set()
    invalid_completed = False

    def record_failure(path: Path, raw: dict, identity: EpisodeIdentity, error: object) -> None:
        native = raw.get("termination_info", {})
        entry = {
            "path": str(path),
            **identity_record(identity),
            "error": str(error),
            "recovered": identity in completed,
        }
        if any(raw.get(field) == "max_calls" for field in ("end_reason", "termination_kind")):
            partial.append({**entry, "reason": "client_budget"})
        elif raw and release_error(raw):
            protocol_failures.append({**entry, "native_complete": bool(native.get("native_complete"))})
        else:
            errors.append(entry)

    # Paths come exclusively from EpisodeScheduler.result_paths(), not a filesystem scan.
    for path in paths:
        path = Path(path)
        inspected.add(str(path))
        raw, key = {}, None
        try:
            raw = load_episode_result(path)
            key = episode_identity(raw["termination_info"])
            if key in seen:
                duplicates.append({"path": str(path), **identity_record(key)})
                invalid_completed = True
                continue
            seen.add(key)
            if key not in expected:
                raise ValueError("unexpected episode identity")
            validate_row(expected[key], raw)
            completed.add(key)
            rows.append(
                {
                    **raw["termination_info"],
                    "folder": str(path.parent),
                    "normalization": raw.get("normalization"),
                    "wall_time_s": raw.get("wall_time_s"),
                }
            )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            invalid_completed = True
            if key is None:
                errors.append({"path": str(path), "error": str(exc), "recovered": False})
            else:
                record_failure(path, raw, key, exc)

    # A failed attempt can later be retried successfully. Keep its evidence without
    # letting it contribute metrics or invalidate a subsequently completed episode.
    for episode in scheduler_state["episodes"].values():
        key = episode_identity(episode["task"]["payload"])
        attempts = list(episode["history"])
        if episode["status"] != "completed" and episode.get("lease"):
            attempts.append(episode)
        for attempt in attempts:
            path = Path(attempt["lease"]["result_path"])
            if str(path) in inspected:
                continue
            inspected.add(str(path))
            error = attempt.get("error") or "attempt was not published as completed"
            try:
                raw = load_episode_result(path)
            except (OSError, ValueError) as exc:
                raw = {}
                error = f"{error}; {exc}"
            record_failure(path, raw, key, error)

    missing = set(expected) - completed
    summary = {
        "complete": scheduler_state["status"] == "complete" and not missing and not invalid_completed,
        "status": scheduler_state["status"],
        "reason": scheduler_state.get("reason", ""),
        "cleanup_errors": scheduler_state.get("cleanup_errors", []),
        "requested": len(expected),
        "completed": len(rows),
        "errors": errors,
        "partial": partial,
        "protocol_failures": protocol_failures,
        "duplicates": duplicates,
        "native_finished_protocol_failed": sum(item["native_complete"] for item in protocol_failures),
        "completed_episodes": [identity_record(key) for key in sorted(completed)],
        "missing_episodes": [identity_record(key) for key in sorted(missing)],
        "normalization_usage": normalization_usage(rows),
        "scheduler_state": "scheduler_state.json",
    }
    return rows, summary


def finite_results(
    output: Path,
    entries: Iterable[dict[str, Any]],
    episodes: Iterable[dict[str, Any]],
    *,
    validate_row: Callable[[dict[str, Any], dict[str, Any]], None],
    release_error: Callable[[dict[str, Any]], str | None],
) -> tuple[list[dict[str, Any]], dict[str, Any], set[EpisodeIdentity]]:
    expected = {episode_identity(item): item for item in episodes}
    completed, errors, partial, seen = [], [], [], set()
    native_finished_protocol_failed = 0
    for entry in entries:
        artifact = output / entry["folder"] / "client_result.json"
        try:
            episode = load_episode_result(artifact)
            reason = episode["termination_kind"]
            wall_time_s = episode["wall_time_s"]
        except (OSError, ValueError, KeyError) as exc:
            errors.append({"folder": entry["folder"], "error": str(exc)})
            continue
        native = episode.get("termination_info", {})
        protocol_error = release_error(episode)
        try:
            key = episode_identity(native)
        except (KeyError, TypeError, ValueError):
            key = None
        if reason in {"server_error", "execution_error"}:
            errors.append({"folder": entry["folder"], "error": episode.get("execution_error") or reason})
        elif reason == "max_calls":
            partial.append({"folder": entry["folder"], "reason": "client_budget"})
        elif protocol_error:
            native_finished_protocol_failed += int(bool(native.get("native_complete")))
            errors.append({"folder": entry["folder"], "error": protocol_error})
        elif key not in expected or key in seen:
            errors.append({"folder": entry["folder"], "error": "Unexpected or duplicate episode identity"})
        else:
            try:
                validate_row(expected[key], episode)
            except (KeyError, TypeError, ValueError) as exc:
                errors.append({"folder": entry["folder"], "error": str(exc)})
            else:
                seen.add(key)
                completed.append(
                    {
                        **native,
                        "folder": entry["folder"],
                        "normalization": episode.get("normalization"),
                        "wall_time_s": wall_time_s,
                    }
                )
    result = {
        "complete": seen == set(expected) and not errors and not partial,
        "requested": len(expected),
        "completed": len(completed),
        "errors": errors,
        "partial": partial,
        "native_finished_protocol_failed": native_finished_protocol_failed,
        "normalization_usage": normalization_usage(completed),
        "effective_config": "effective_benchmark_config.json",
    }
    return completed, result, set(expected) - seen


def write_benchmark_results(output: Path, rows: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    results_jsonl = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    summary_json = json.dumps(summary, indent=2, ensure_ascii=False)
    atomic_write_text(output / "result.json", results_jsonl)
    atomic_write_text(output / "benchmark_summary.json", summary_json)
