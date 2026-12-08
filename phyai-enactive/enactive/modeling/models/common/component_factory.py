from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any


_ModelConfigNormalizer = Callable[[Mapping[str, Any]], dict[str, Any]]


@dataclass(frozen=True)
class _ComponentEntry:
    target: str | Callable[..., Any]
    recursive: bool
    model_config_normalizer: str | _ModelConfigNormalizer | None = None


_COMPONENT_TYPES: dict[str, _ComponentEntry] = {}


def register_component_type(
    name: str,
    target: str | Callable[..., Any],
    *,
    recursive: bool = True,
    force: bool = False,
    model_config_normalizer: str | _ModelConfigNormalizer | None = None,
) -> None:
    """Register a stable, checkpoint-facing component type.

    ``target`` is deliberately runtime-only. Checkpoints persist ``name`` and
    constructor arguments, never a Python module or class path.
    """

    key = _normalize_component_type(name)
    if key in _COMPONENT_TYPES and not force:
        raise ValueError(f"component type already registered: {key}")
    if not callable(target) and ":" not in target:
        raise ValueError("lazy component targets must use 'module:attribute' syntax")
    if model_config_normalizer is not None and not callable(model_config_normalizer) and (
        not isinstance(model_config_normalizer, str) or ":" not in model_config_normalizer
    ):
        raise ValueError("lazy model_config_normalizer targets must use 'module:attribute' syntax")
    _COMPONENT_TYPES[key] = _ComponentEntry(target, bool(recursive), model_config_normalizer)


def _registered_component(name: str) -> _ComponentEntry:
    key = _normalize_component_type(name)
    try:
        return _COMPONENT_TYPES[key]
    except KeyError as exc:
        known = ", ".join(sorted(_COMPONENT_TYPES)) or "<none>"
        raise ValueError(f"unknown component_type={key!r}; registered: {known}") from exc


def component_constructor(name: str) -> Callable[..., Any]:
    """Resolve a registered constructor for inspection without building a component."""
    return _resolve_target(_registered_component(name).target)


def normalize_component_model_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a component declaration in the artifact envelope without constructing its network."""
    model = config.get("model") if isinstance(config, Mapping) else None
    if not isinstance(model, Mapping) or not isinstance(model.get("component_type"), str):
        raise ValueError("The component artifact envelope requires model.component_type")
    name = _normalize_component_type(model["component_type"])
    if name not in _COMPONENT_TYPES:
        importlib.import_module("enactive.modeling.components.catalog")
    normalizer = _registered_component(name).model_config_normalizer
    if normalizer is None:
        raise ValueError(f"Component {name!r} has no configuration schema")
    return _resolve_target(normalizer)(config)


def build_component(spec: Mapping[str, Any] | Any) -> Any:
    """Instantiate a component from a package-neutral configuration mapping."""

    if not isinstance(spec, Mapping):
        return spec
    if "_target_" in spec:
        raise ValueError("Hydra _target_ paths are not valid component specifications")
    if "component_type" not in spec:
        raise ValueError("component specification must define component_type")

    entry = _registered_component(spec["component_type"])
    kwargs = {name: value for name, value in spec.items() if name != "component_type"}
    if entry.recursive:
        kwargs = {name: _build_nested(value) for name, value in kwargs.items()}
    factory = _resolve_target(entry.target)
    return factory(**kwargs)


def validate_component_spec(spec: Mapping[str, Any], *, field_name: str = "component") -> None:
    """Validate that a serializable spec contains no executable import paths."""

    if not isinstance(spec, Mapping):
        raise TypeError(f"{field_name} must be a mapping")
    _validate_serialized_value(spec, field_name=field_name)
    if "component_type" not in spec:
        raise ValueError(f"{field_name} must define component_type")


def registered_component_types() -> tuple[str, ...]:
    return tuple(sorted(_COMPONENT_TYPES))


def _build_nested(value: Any) -> Any:
    if isinstance(value, Mapping):
        if "component_type" in value or "_target_" in value:
            return build_component(value)
        return {key: _build_nested(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_build_nested(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_build_nested(item) for item in value)
    return value


def _validate_serialized_value(value: Any, *, field_name: str) -> None:
    if isinstance(value, Mapping):
        if "_target_" in value:
            raise ValueError(f"{field_name} contains a forbidden Hydra _target_")
        for key, item in value.items():
            _validate_serialized_value(item, field_name=f"{field_name}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _validate_serialized_value(item, field_name=f"{field_name}[{index}]")


def _resolve_target(target: str | Callable[..., Any]) -> Callable[..., Any]:
    if callable(target):
        return target
    module_name, attribute = target.split(":", 1)
    return getattr(importlib.import_module(module_name), attribute)


def _normalize_component_type(name: Any) -> str:
    key = str(name).strip().lower().replace("-", "_")
    if not key:
        raise ValueError("component type must be non-empty")
    return key


__all__ = [
    "build_component",
    "component_constructor",
    "normalize_component_model_config",
    "register_component_type",
    "registered_component_types",
    "validate_component_spec",
]
