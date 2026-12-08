"""Strict helpers for small runtime YAML configuration files."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path
from types import UnionType
from typing import Any, Literal, TypeVar, Union, get_args, get_origin, get_type_hints

import yaml


_T = TypeVar("_T")


def load_yaml_mapping(path: str | Path, *, label: str) -> dict[str, Any]:
    config_path = Path(path).expanduser()
    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"{label} config does not exist: {config_path}") from exc
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid {label} YAML {config_path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{label} config must contain a top-level mapping: {config_path}")
    return dict(payload)


def pop_mapping(payload: dict[str, Any], key: str, *, source: str) -> dict[str, Any]:
    value = payload.pop(key, {})
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{source}.{key} must be a mapping")
    return dict(value)


def reject_unknown_keys(payload: dict[str, Any], allowed: set[str], *, source: str) -> None:
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise ValueError(f"{source} contains unknown fields: {', '.join(unknown)}")


def _matches_annotation(value: Any, annotation: Any) -> bool:
    if annotation is Any:
        return True
    if annotation is bool:
        return type(value) is bool
    if annotation is int:
        return type(value) is int
    if annotation is float:
        return type(value) in {int, float}
    if annotation is type(None):
        return value is None

    origin = get_origin(annotation)
    arguments = get_args(annotation)
    if origin in {Union, UnionType}:
        return any(_matches_annotation(value, item) for item in arguments)
    if origin is Literal:
        return any(type(value) is type(item) and value == item for item in arguments)
    if origin is list:
        return isinstance(value, list) and (
            not arguments or all(_matches_annotation(item, arguments[0]) for item in value)
        )
    if origin is dict:
        return isinstance(value, dict) and (
            len(arguments) != 2
            or all(
                _matches_annotation(key, arguments[0]) and _matches_annotation(item, arguments[1])
                for key, item in value.items()
            )
        )
    if origin is tuple:
        if not isinstance(value, tuple):
            return False
        if not arguments:
            return True
        if len(arguments) == 2 and arguments[1] is Ellipsis:
            return all(_matches_annotation(item, arguments[0]) for item in value)
        return len(value) == len(arguments) and all(
            _matches_annotation(item, expected) for item, expected in zip(value, arguments)
        )
    if isinstance(annotation, type):
        return isinstance(value, annotation)
    return False


def _annotation_name(annotation: Any) -> str:
    if annotation is Any:
        return "any value"
    if annotation is type(None):
        return "null"
    origin = get_origin(annotation)
    arguments = get_args(annotation)
    if origin in {Union, UnionType}:
        return " or ".join(_annotation_name(item) for item in arguments)
    if origin is Literal:
        return "one of " + ", ".join(repr(item) for item in arguments)
    if origin is not None:
        name = getattr(origin, "__name__", str(origin))
        if arguments:
            return f"{name}[{', '.join(_annotation_name(item) for item in arguments)}]"
        return name
    return getattr(annotation, "__name__", str(annotation))


def dataclass_from_mapping(cls: type[_T], payload: dict[str, Any], *, source: str) -> _T:
    dataclass_fields = {item.name: item for item in fields(cls)}
    allowed = set(dataclass_fields)
    reject_unknown_keys(payload, allowed, source=source)
    annotations = get_type_hints(cls)
    for name, value in payload.items():
        annotation = annotations.get(name, dataclass_fields[name].type)
        if not _matches_annotation(value, annotation):
            raise ValueError(
                f"{source}.{name} must be {_annotation_name(annotation)}, "
                f"got {type(value).__name__}"
            )
    try:
        return cls(**payload)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {source}: {exc}") from exc


__all__ = [
    "dataclass_from_mapping",
    "load_yaml_mapping",
    "pop_mapping",
    "reject_unknown_keys",
]
