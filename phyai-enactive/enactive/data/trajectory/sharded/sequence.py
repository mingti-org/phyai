"""Trajectory window and full-episode contracts for sharded datasets."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class TrajectorySequenceConfig:
    """Sequence policy applied before rank and worker sharding."""

    length: int | None = None
    stride: int | None = None
    pad_tail: bool = True
    mode: str = "fixed_window"

    def __post_init__(self) -> None:
        if self.mode not in {"fixed_window", "full_episode"}:
            raise ValueError("sequence.mode must be 'fixed_window' or 'full_episode'")
        if not isinstance(self.pad_tail, bool):
            raise ValueError("sequence.pad_tail must be a boolean")
        if self.mode == "full_episode":
            if self.length is not None or self.stride is not None or not self.pad_tail:
                raise ValueError("full_episode sequence does not accept window length/stride/pad_tail")
            return
        for name in ("length", "stride"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"sequence.{name} must be a positive integer")

    @classmethod
    def from_value(cls, value: Mapping[str, Any] | TrajectorySequenceConfig | None) -> TrajectorySequenceConfig | None:
        if value is None or isinstance(value, cls):
            return value
        if not isinstance(value, Mapping):
            raise ValueError("sequence must be a mapping or null")
        mode = value.get("mode", "fixed_window")
        allowed = {"mode"} if mode == "full_episode" else {"mode", "length", "stride", "pad_tail"}
        unknown = sorted(set(value) - allowed)
        if unknown:
            raise ValueError(f"sequence contains unsupported fields: {unknown}")
        if mode == "full_episode":
            return cls(mode=mode)
        if "length" not in value or "stride" not in value:
            raise ValueError("sequence requires length and stride")
        return cls(length=value["length"], stride=value["stride"],
                   pad_tail=value.get("pad_tail", True), mode=mode)

    def window_starts(self, episode_length: int) -> tuple[int, ...]:
        episode_length = int(episode_length)
        if episode_length <= 0:
            return ()
        if self.mode == "full_episode":
            return (0,)
        if self.pad_tail:
            return tuple(range(0, episode_length, self.stride))
        final_start = episode_length - self.length
        return tuple(range(0, final_start + 1, self.stride)) if final_start >= 0 else ()

    def valid_length(self, episode_length: int, window_start: int) -> int:
        if self.mode == "full_episode" and window_start != 0:
            raise ValueError("full_episode sequence must start at step zero")
        available = max(0, int(episode_length) - int(window_start))
        return available if self.mode == "full_episode" else min(self.length, available)

    def padded_length(self, episode_length: int) -> int:
        return int(episode_length) if self.mode == "full_episode" else self.length



def parse_sequence_config(value: Mapping[str, Any] | TrajectorySequenceConfig | None) -> TrajectorySequenceConfig | None:
    return TrajectorySequenceConfig.from_value(value)


def build_sequence_masks(*, length: int, valid_length: int) -> dict[str, list[bool]]:
    """Only real timesteps update memory and contribute outer supervision."""
    if valid_length <= 0 or valid_length > length:
        raise ValueError(f"sequence valid_length must be in [1, {length}], got {valid_length}")
    step_mask = [index < valid_length for index in range(length)]
    return {"step_mask": step_mask, "action_loss_mask": list(step_mask)}
