from __future__ import annotations

from enactive.core.config.presets import (
    CONFIG_DIRS,
    KIND_ALIASES,
    ConfigRef,
    PresetResolver as _BasePresetResolver,
    normalize_kind as _normalize_kind,
)

from .errors import CliError


def normalize_kind(kind: str) -> str:
    return _normalize_kind(kind, error_cls=CliError)


class PresetResolver(_BasePresetResolver):
    error_cls = CliError


__all__ = [
    "CONFIG_DIRS",
    "KIND_ALIASES",
    "ConfigRef",
    "PresetResolver",
    "normalize_kind",
]
