"""Simulator-neutral DAgger collection utilities."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .schema import (
        DaggerConfig,
        DaggerLabel,
        DaggerModelFeatures,
        DaggerPolicyOutput,
        DaggerRolloutMetrics,
        DaggerStepContext,
    )

__all__ = [
    "DaggerCollector",
    "DaggerConfig",
    "DaggerLabel",
    "DaggerModelFeatures",
    "DaggerPolicyOutput",
    "DaggerRolloutMetrics",
    "DaggerStepContext",
    "HeuristicDaggerTeacher",
]


def __getattr__(name: str):
    if name in {"DaggerCollector", "HeuristicDaggerTeacher"}:
        from .collector import DaggerCollector, HeuristicDaggerTeacher

        return {
            "DaggerCollector": DaggerCollector,
            "HeuristicDaggerTeacher": HeuristicDaggerTeacher,
        }[name]
    if name in __all__:
        from . import schema

        return getattr(schema, name)
    raise AttributeError(name)
