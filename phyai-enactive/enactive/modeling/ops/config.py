"""Validate and normalize two-part operator selections without importing torch."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any

from enactive.modeling.ops.arithmetic_spec import ARITHMETIC
from enactive.modeling.ops.attention_spec import MOT_ATTENTION, PREFIX_ATTENTION, VISION_ATTENTION
from enactive.modeling.ops.selection_spec import OperatorSelection, coerce_operator_selection


OPERATORS: dict[str, tuple[OperatorSelection, ...]] = {
    "mot_attention": MOT_ATTENTION,
    "prefix_attention": PREFIX_ATTENTION,
    "vision_attention": VISION_ATTENTION,
    **ARITHMETIC,
}


def operator_selection_from_config(
    config: Mapping[str, Any] | Any,
    name: str,
    *,
    default: OperatorSelection | tuple[str, str] | Mapping[str, Any] | None = None,
) -> OperatorSelection | None:
    """Read one canonical selection from a model/config object.

    Runtime code must use this owner-aware lookup instead of reconstructing an
    implementation name from legacy ``*_implementation`` fields.  The helper
    accepts both a serialized mapping and an object exposing ``operators`` so
    checkpoint reload and live model construction use the same path.
    """

    operators = config.get("operators") if isinstance(config, Mapping) else getattr(config, "operators", None)
    if operators is None:
        value = default
    elif isinstance(operators, Mapping):
        value = operators.get(name, default)
    else:
        raise ValueError("operators must be a mapping of operator names to numerics/backend pairs")
    if value is None:
        return None
    return normalize_operator_selection(name, value, path=f"operators.{name}")


def format_operator_choices(name: str) -> str:
    return ", ".join(selection.key for selection in OPERATORS[name])


def normalize_operator_selection(
    name: str,
    value: OperatorSelection | tuple[str, str] | Mapping[str, Any],
    *,
    path: str | None = None,
) -> OperatorSelection:
    if name not in OPERATORS:
        raise ValueError(f"Unsupported operator {name!r} in operators")
    label = path or f"operators.{name}"
    selection = coerce_operator_selection(value, path=label)
    if selection not in OPERATORS[name]:
        raise ValueError(
            f"Unsupported {label} pair {(selection.numerics, selection.backend)!r}. "
            f"Supported pairs: {format_operator_choices(name)}"
        )
    return selection


def normalize_operators(
    operators: Mapping[str, Any] | None,
    *,
    allowed: Collection[str] | None = None,
) -> dict[str, OperatorSelection]:
    if operators is None:
        return {}
    if not isinstance(operators, Mapping):
        raise ValueError("operators must be a mapping of operator names to numerics/backend pairs")
    normalized: dict[str, OperatorSelection] = {}
    for name, value in operators.items():
        if name not in OPERATORS or (allowed is not None and name not in allowed):
            raise ValueError(f"Unsupported operator {name!r} in operators")
        normalized[name] = normalize_operator_selection(name, value, path=f"operators.{name}")
    return normalized


def operators_to_dicts(
    operators: Mapping[str, OperatorSelection | tuple[str, str] | Mapping[str, Any]],
) -> dict[str, dict[str, str]]:
    return {
        name: coerce_operator_selection(value, path=f"operators.{name}").to_dict()
        for name, value in operators.items()
    }




def normalize_optional_operator_selection(
    name: str,
    value: OperatorSelection | tuple[str, str] | Mapping[str, Any] | None,
    *,
    default: OperatorSelection | None = None,
) -> OperatorSelection:
    resolved = default if value is None else value
    if resolved is None:
        raise ValueError(f"operators.{name} must be explicit")
    return normalize_operator_selection(name, resolved)




def require_operator_selection(
    config: Any,
    name: str,
    *,
    expected: OperatorSelection,
    default: OperatorSelection | None = None,
) -> OperatorSelection:
    expected = normalize_operator_selection(name, expected)
    actual = operator_selection_from_config(config, name, default=default)
    if actual != expected:
        raise ValueError(f"This operation requires operators.{name}={expected.key!r}; got {actual.key!r}")
    return actual


__all__ = [
    "require_operator_selection",
    "normalize_optional_operator_selection",
    "OPERATORS",
    "OperatorSelection",
    "coerce_operator_selection",
    "format_operator_choices",
    "normalize_operator_selection",
    "normalize_operators",
    "operator_selection_from_config",
    "operators_to_dicts",
]
