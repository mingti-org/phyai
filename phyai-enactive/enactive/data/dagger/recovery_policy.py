"""Explicit recovery budgets persisted inside the DAgger configuration artifact."""

from __future__ import annotations

from dataclasses import dataclass, fields
import math


def _integer(value, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _number(value, name: str, *, zero_allowed: bool = False) -> None:
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or (value < 0 if zero_allowed else value <= 0)):
        qualifier = "non-negative" if zero_allowed else "positive"
        raise ValueError(f"{name} must be a finite {qualifier} number")


def _from_dict(cls, value):
    expected = {item.name for item in fields(cls)}
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"{cls.__name__} requires exactly {sorted(expected)}")
    return cls(**value).validate()


@dataclass(frozen=True)
class TrackingRecoveryPolicy:
    """Student grace measured in native tracking ticks, with an absolute cap."""

    invisible_ticks: int = 10
    far_observation_ticks: int = 10
    far_extended_ticks: int = 15
    far_progress_m: float = 0.5

    def validate(self) -> TrackingRecoveryPolicy:
        for name in ("invisible_ticks", "far_observation_ticks", "far_extended_ticks"):
            _integer(getattr(self, name), f"tracking_recovery.{name}")
        if self.far_extended_ticks < self.far_observation_ticks:
            raise ValueError("tracking_recovery.far_extended_ticks must be >= far_observation_ticks")
        _number(self.far_progress_m, "tracking_recovery.far_progress_m", zero_allowed=True)
        return self

    @classmethod
    def from_dict(cls, value) -> TrackingRecoveryPolicy:
        return _from_dict(cls, value)


@dataclass(frozen=True)
class ObjectNavRecoveryPolicy:
    """Progress criteria in meters and the native teacher's declared clock units."""

    student_window: float = 5.0
    student_min_progress_m: float = 0.1
    progress_grace: float = 5.0
    teacher_min_progress_m: float = 0.01
    handoff_progress_m: float = 0.25
    max_corrections: int = 3
    wrong_stop_as_correction: bool = False
    stationary_max_travel_m: float = 0.1

    def validate(self) -> ObjectNavRecoveryPolicy:
        _number(self.student_window, "objectnav_recovery.student_window")
        for name in ("student_min_progress_m", "progress_grace", "teacher_min_progress_m", "handoff_progress_m", "stationary_max_travel_m"):
            _number(getattr(self, name), f"objectnav_recovery.{name}", zero_allowed=True)
        _integer(self.max_corrections, "objectnav_recovery.max_corrections")
        if not isinstance(self.wrong_stop_as_correction, bool):
            raise ValueError("objectnav_recovery.wrong_stop_as_correction must be boolean")
        return self

    @classmethod
    def from_dict(cls, value) -> ObjectNavRecoveryPolicy:
        return _from_dict(cls, value)
