"""Explicit training-objective contract owned by the runtime config."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Any

from enactive.data.adapters import HIGH_POLICY_TEXT_TARGET, LANGUAGE_TARGET


LANGUAGE_TARGETS = frozenset({LANGUAGE_TARGET, HIGH_POLICY_TEXT_TARGET})


@dataclass(frozen=True)
class TrainingObjectives:
    action_weight: float
    language_weight: float
    language_target: str
    representation_weight: float = 0.0

    @property
    def representation_enabled(self) -> bool:
        return self.representation_weight > 0.0

    @property
    def action_enabled(self) -> bool:
        return self.action_weight > 0.0

    @property
    def language_enabled(self) -> bool:
        return self.language_weight > 0.0

    @property
    def required_targets(self) -> frozenset[str]:
        targets = set()
        # Representation reconstruction consumes the existing action-flow forward
        # and its canonical action inputs, independently of action loss weighting.
        if self.action_enabled or self.representation_enabled:
            targets.add("action")
        if self.language_enabled and self.language_target == HIGH_POLICY_TEXT_TARGET:
            targets.add(HIGH_POLICY_TEXT_TARGET)
        return frozenset(targets)


def _finite_weight(value: object, *, field: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a non-negative number")
    try:
        weight = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be a non-negative number, got {value!r}") from exc
    if not math.isfinite(weight) or weight < 0.0:
        raise ValueError(f"{field} must be a finite non-negative number, got {value!r}")
    return weight


def _mapping(value: object) -> dict[str, Any]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError("runtime.objectives must be a mapping or JSON object") from exc
    if not isinstance(value, dict):
        raise ValueError("runtime.objectives must be a mapping")
    return value


def normalize_training_objectives(value: object) -> TrainingObjectives:
    """Parse the one public objective schema.

    Example::

        objectives:
          action: 10.0
          language:
            weight: 1.0
            target: language
    """

    raw = _mapping(value)
    unknown = sorted(set(raw) - {"action", "language", "representation"})
    if unknown:
        raise ValueError(f"Unknown runtime.objectives fields: {unknown}")

    action_weight = _finite_weight(raw.get("action", 0.0), field="runtime.objectives.action")
    representation_weight = _finite_weight(raw.get("representation", 0.0), field="runtime.objectives.representation")
    language_raw = raw.get("language", 0.0)
    if isinstance(language_raw, dict):
        unknown_language = sorted(set(language_raw) - {"weight", "target"})
        if unknown_language:
            raise ValueError(
                f"Unknown runtime.objectives.language fields: {unknown_language}"
            )
        language_weight = _finite_weight(
            language_raw.get("weight", 0.0),
            field="runtime.objectives.language.weight",
        )
        language_target = str(language_raw.get("target", LANGUAGE_TARGET)).strip().lower()
    else:
        language_weight = _finite_weight(
            language_raw,
            field="runtime.objectives.language",
        )
        language_target = LANGUAGE_TARGET
    if language_target not in LANGUAGE_TARGETS:
        raise ValueError(
            "runtime.objectives.language.target must be one of: "
            + ", ".join(sorted(LANGUAGE_TARGETS))
        )
    if action_weight == 0.0 and language_weight == 0.0 and representation_weight == 0.0:
        raise ValueError("runtime.objectives must enable at least one objective")
    return TrainingObjectives(
        action_weight=action_weight,
        language_weight=language_weight,
        language_target=language_target,
        representation_weight=representation_weight,
    )


__all__ = ["LANGUAGE_TARGETS", "TrainingObjectives", "normalize_training_objectives"]
