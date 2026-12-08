"""Strict simulator-neutral wire contract for externally driven DAgger.

The client owns simulator coordinates and native correction execution.  The
policy server receives only a canonical reference path and returns a compact
execution directive alongside its ordinary canonical action response.
"""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses import dataclass
import json
import math
from typing import Any


DAGGER_CONTEXT_SCHEMA = "canonical_dagger_context"
DAGGER_CONTEXT_VERSION = 1
DAGGER_CONTEXT_CACHE_KEY = "canonical_dagger_context"
DAGGER_EXECUTION_KINDS = frozenset(
    {
        "student_motion",
        "student_stop",
        "teacher_motion",
        "teacher_stop",
        "oracle_rejoin",
    }
)


class DaggerWireError(ValueError):
    """Raised when a canonical DAgger request or response is not exact."""


@dataclass(frozen=True)
class DaggerWireContext:
    config_sha256: str
    reference_id: str
    reference_path_gps: tuple[tuple[float, float], ...]
    goal_gps: tuple[float, float]


def validate_dagger_context(
    value: Any,
    *,
    request_reset: bool,
    reference_cache: MutableMapping[str, Any],
    expected_config_sha256: str | None = None,
    reset_reference_path_gps: Any = None,
    reset_goal_gps: Any = None,
) -> DaggerWireContext | None:
    """Validate and commit one request's episode-scoped DAgger context.

    A reset frame establishes the immutable config/reference identity, path,
    and goal. Later frames carry only the stable identity. State is committed
    only after full validation.
    """

    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise DaggerWireError("dagger_context must be an object")

    common = {
        "schema",
        "schema_version",
        "mode",
        "config_sha256",
        "reference_id",
    }
    _require_exact_fields(value, common, "dagger_context")
    if value.get("schema") != DAGGER_CONTEXT_SCHEMA:
        raise DaggerWireError("unsupported dagger_context schema")
    version = value.get("schema_version")
    if isinstance(version, bool) or version != DAGGER_CONTEXT_VERSION:
        raise DaggerWireError("unsupported dagger_context schema_version")
    if value.get("mode") != "external":
        raise DaggerWireError("dagger_context.mode must be external")

    config_sha256 = validate_sha256(value.get("config_sha256"))
    if expected_config_sha256 is not None:
        expected = validate_sha256(
            expected_config_sha256,
            label="expected_config_sha256",
        )
        if config_sha256 != expected:
            raise DaggerWireError("dagger_context config digest mismatch")

    reference_id = value.get("reference_id")
    if not isinstance(reference_id, str) or not reference_id.strip():
        raise DaggerWireError("dagger_context.reference_id must be non-empty")
    if reference_id != reference_id.strip():
        raise DaggerWireError(
            "dagger_context.reference_id must not contain surrounding whitespace"
        )
    prior = reference_cache.get(DAGGER_CONTEXT_CACHE_KEY)
    if request_reset:
        if prior is not None:
            raise DaggerWireError(
                "dagger_context reset attempted to replace active reference state"
            )
        reference_path = _reference_path(reset_reference_path_gps)
        goal_gps = _goal(reset_goal_gps)
    else:
        if not isinstance(prior, DaggerWireContext):
            raise DaggerWireError(
                "non-reset dagger_context requires reset-established reference state"
            )
        if config_sha256 != prior.config_sha256:
            raise DaggerWireError(
                "dagger_context.config_sha256 changed after the reset frame"
            )
        if reference_id != prior.reference_id:
            raise DaggerWireError(
                "dagger_context.reference_id changed after the reset frame"
            )
        reference_path = prior.reference_path_gps
        goal_gps = prior.goal_gps

    context = DaggerWireContext(
        config_sha256=config_sha256,
        reference_id=reference_id,
        reference_path_gps=reference_path,
        goal_gps=goal_gps,
    )
    reference_cache[DAGGER_CONTEXT_CACHE_KEY] = context
    return context


def active_dagger_context(
    reference_cache: Mapping[str, Any],
) -> DaggerWireContext | None:
    value = reference_cache.get(DAGGER_CONTEXT_CACHE_KEY)
    return value if isinstance(value, DaggerWireContext) else None


def materialize_dagger_metrics(
    metrics: Mapping[str, Any],
    *,
    context: DaggerWireContext,
) -> dict[str, Any]:
    """Merge cached episode facts into one request's dynamic metrics."""

    result = dict(metrics)
    result["reference_path_gps"] = [
        [float(x), float(y)] for x, y in context.reference_path_gps
    ]
    result["goal_gps"] = [float(context.goal_gps[0]), float(context.goal_gps[1])]
    return result


def build_dagger_execution(
    dagger_record: Mapping[str, Any] | None,
    *,
    wants_stop: bool,
    reference_length: int,
) -> dict[str, Any]:
    """Map a simulator-neutral collector decision to the external directive."""

    if isinstance(reference_length, bool) or reference_length < 2:
        raise DaggerWireError("reference_length must be at least two")
    record = dagger_record if isinstance(dagger_record, Mapping) else {}
    execute_teacher = bool(record.get("execute_teacher"))
    if "execute_teacher_actions" in record:
        execute_teacher = True

    oracle_goal = record.get("oracle_goal_gps")
    if execute_teacher and oracle_goal is not None:
        progress = record.get("oracle_goal_progress_index")
        if progress is None:
            selector = {"episode_goal": True}
        else:
            index = _nonnegative_int(progress, "oracle_goal_progress_index")
            if index >= reference_length:
                raise DaggerWireError(
                    "oracle_goal_progress_index is outside the reference path"
                )
            selector = {"reference_index": index}
        radius_m = _positive_number(
            record.get("oracle_goal_radius_m"),
            "oracle_goal_radius_m",
        )
        max_steps = _positive_int(record.get("oracle_max_steps"), "oracle_max_steps")
        return {
            "kind": "oracle_rejoin",
            "selector": selector,
            "goal_radius_cm": radius_m * 100.0,
            "max_steps": max_steps,
        }

    if execute_teacher:
        teacher_stop = bool(record.get("teacher_wants_stop"))
        if "teacher_wants_stop" not in record:
            actions = record.get("execute_teacher_actions")
            teacher_stop = isinstance(actions, Sequence) and not isinstance(
                actions, (str, bytes)
            ) and list(actions) == [0]
        return {"kind": "teacher_stop" if teacher_stop else "teacher_motion"}
    return {"kind": "student_stop" if wants_stop else "student_motion"}


def validate_dagger_execution(
    value: Any,
    *,
    response_stop: bool,
    reference_length: int,
) -> dict[str, Any]:
    """Validate the exact execution union before it reaches the client."""

    if not isinstance(value, Mapping):
        raise DaggerWireError("dagger_execution must be an object")
    kind = value.get("kind")
    if kind not in DAGGER_EXECUTION_KINDS:
        raise DaggerWireError("unsupported dagger_execution.kind")
    if kind == "oracle_rejoin":
        _require_exact_fields(
            value,
            {"kind", "selector", "goal_radius_cm", "max_steps"},
            "dagger_execution.oracle_rejoin",
        )
        selector = value.get("selector")
        if not isinstance(selector, Mapping):
            raise DaggerWireError("oracle selector must be an object")
        if set(selector) == {"reference_index"}:
            index = _nonnegative_int(
                selector.get("reference_index"),
                "selector.reference_index",
            )
            if index >= reference_length:
                raise DaggerWireError(
                    "selector.reference_index is outside the reference path"
                )
        elif set(selector) == {"episode_goal"} and selector.get("episode_goal") is True:
            pass
        else:
            raise DaggerWireError(
                "selector must be exactly reference_index or episode_goal=true"
            )
        _positive_number(value.get("goal_radius_cm"), "goal_radius_cm")
        _positive_int(value.get("max_steps"), "max_steps")
        if response_stop:
            raise DaggerWireError("oracle_rejoin cannot carry stop=true")
    else:
        _require_exact_fields(value, {"kind"}, f"dagger_execution.{kind}")
        kind_stops = kind in {"student_stop", "teacher_stop"}
        if kind_stops is not response_stop:
            raise DaggerWireError(
                f"dagger_execution {kind} disagrees with response.stop"
            )
    return _canonical_json_object(value, "dagger_execution")


def enforce_dagger_response_boundary(
    response: Mapping[str, Any],
    *,
    context: DaggerWireContext | None,
) -> dict[str, Any]:
    """Require the directive exactly for context-bearing requests."""

    result = dict(response)
    if context is None:
        if "dagger_execution" in result:
            raise DaggerWireError(
                "ordinary policy response carried dagger_execution"
            )
        return result

    execution = result.get("dagger_execution")
    if execution is None:
        execution = build_dagger_execution(
            None,
            wants_stop=result.get("stop") is True,
            reference_length=len(context.reference_path_gps),
        )
    result["dagger_execution"] = validate_dagger_execution(
        execution,
        response_stop=result.get("stop") is True,
        reference_length=len(context.reference_path_gps),
    )
    return result


def validate_sha256(value: Any, *, label: str = "config_sha256") -> str:
    if not isinstance(value, str):
        raise DaggerWireError(f"{label} must be a lowercase SHA-256 digest")
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise DaggerWireError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _reference_path(value: Any) -> tuple[tuple[float, float], ...]:
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        raise DaggerWireError(
            "reset metrics.reference_path_gps must contain at least two points"
        )
    result: list[tuple[float, float]] = []
    for index, point in enumerate(value):
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise DaggerWireError(
                f"reference_path_gps[{index}] must contain exactly x,y"
            )
        result.append(
            (
                _finite_number(point[0], f"reference_path_gps[{index}].x"),
                _finite_number(point[1], f"reference_path_gps[{index}].y"),
            )
        )
    return tuple(result)


def _goal(value: Any) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise DaggerWireError("reset metrics.goal_gps must contain exactly x,y")
    return (
        _finite_number(value[0], "goal_gps.x"),
        _finite_number(value[1], "goal_gps.y"),
    )


def _canonical_json_object(value: Mapping[str, Any], label: str) -> dict[str, Any]:
    if not all(isinstance(key, str) for key in value):
        raise DaggerWireError(f"{label} keys must be strings")
    try:
        encoded = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
        decoded = json.loads(encoded)
    except (TypeError, ValueError) as exc:
        raise DaggerWireError(f"{label} must contain canonical JSON values") from exc
    if not isinstance(decoded, dict):
        raise DaggerWireError(f"{label} must be an object")
    return decoded


def _require_exact_fields(
    value: Mapping[str, Any],
    expected: set[str],
    label: str,
) -> None:
    actual = set(value)
    if not all(isinstance(field, str) for field in actual):
        raise DaggerWireError(f"{label} keys must be strings")
    missing = sorted(expected - actual)
    unknown = sorted(actual - expected)
    if missing or unknown:
        raise DaggerWireError(
            f"{label} fields differ: missing={missing} unknown={unknown}"
        )


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DaggerWireError(f"{label} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise DaggerWireError(f"{label} must be a finite number")
    return result


def _positive_number(value: Any, label: str) -> float:
    result = _finite_number(value, label)
    if result <= 0.0:
        raise DaggerWireError(f"{label} must be positive")
    return result


def _nonnegative_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise DaggerWireError(f"{label} must be a non-negative integer")
    return value


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise DaggerWireError(f"{label} must be a positive integer")
    return value


__all__ = [
    "DAGGER_CONTEXT_CACHE_KEY",
    "DAGGER_CONTEXT_SCHEMA",
    "DAGGER_CONTEXT_VERSION",
    "DAGGER_EXECUTION_KINDS",
    "DaggerWireContext",
    "DaggerWireError",
    "active_dagger_context",
    "build_dagger_execution",
    "enforce_dagger_response_boundary",
    "validate_dagger_context",
    "validate_dagger_execution",
    "validate_sha256",
]
