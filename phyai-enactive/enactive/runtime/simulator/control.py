"""Hardware-independent, fail-closed ownership for one physical episode.

This module is also imported by the system-Python ROS worker: stdlib only.
"""

from __future__ import annotations

import math
import threading
import time


class ControlCancelled(RuntimeError):
    """The command no longer owns the robot; never treat as a motion request."""


def validate_intervention_config(config: dict, *, command_topics=(), feedback_topics=()) -> dict:
    if not isinstance(config, dict):
        raise ValueError("human intervention requires an explicit configuration")
    keys = {
        "master_state_topics",
        "master_scale",
        "master_offset",
        "max_alignment_delta",
        "max_stop_velocity",
        "max_master_age_s",
        "handover_timeout_s",
    }
    if set(config) != keys:
        raise ValueError(
            f"intervention config keys missing={sorted(keys - set(config))}, unknown={sorted(set(config) - keys)}"
        )
    topics = config["master_state_topics"]
    if not isinstance(topics, dict) or set(topics) != {"left", "right"}:
        raise ValueError("master_state_topics requires left and right read-only topics")
    if any(not isinstance(t, str) or not t.startswith("/") for t in topics.values()) or len(set(topics.values())) != 2:
        raise ValueError("master_state_topics must be distinct absolute ROS names")
    if set(topics.values()) & (set(command_topics) | set(feedback_topics)):
        raise ValueError("master topics must not alias slave commands or feedback")
    result = {**config, "master_state_topics": dict(topics)}
    for name in ("master_scale", "master_offset", "max_alignment_delta", "max_stop_velocity"):
        values = config[name]
        if not isinstance(values, (list, tuple)) or len(values) != 14:
            raise ValueError(f"{name} requires 14 calibrated values")
        values = [float(v) for v in values]
        if not all(math.isfinite(v) for v in values):
            raise ValueError(f"{name} must be finite")
        if name == "master_scale" and any(v == 0 for v in values):
            raise ValueError("master_scale must be invertible")
        if name.startswith("max_") and any(v <= 0 for v in values):
            raise ValueError(f"{name} must be positive")
        result[name] = values
    for name in ("max_master_age_s", "handover_timeout_s"):
        value = float(config[name])
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
        result[name] = value
    return result


class ControlArbiter:
    """Serialize gate changes and the actual publisher call under the same lock."""

    def __init__(self, episode_id: str):
        self.lock = threading.RLock()
        self.episode_id = str(episode_id)
        self.epoch = 0
        self.phase = "SAFE_HOLD"
        self.owner = None
        self.target = "hold"
        self.events: list[dict] = []
        self._record("episode_start")

    def _record(self, reason: str) -> None:
        # Only transitions are retained, not every high-frequency command.
        self.events.append(
            {
                "schema_version": "enactive_control_event_v1",
                "episode_id": self.episode_id,
                "event_seq": len(self.events),
                "control_epoch": self.epoch,
                "phase": self.phase,
                "control_source": self.owner or "transition",
                "reason": str(reason),
                "timestamp_ns": time.time_ns(),
                "monotonic_ns": time.monotonic_ns(),
            }
        )

    def begin(self, target: str, *, reason: str = "operator") -> int:
        if target not in {"policy", "human", "hold", "end"}:
            raise ValueError("unknown control source")
        with self.lock:
            if self.phase in {"ENDING", "ENDED"}:
                if target == "end":
                    return self.epoch
                raise ControlCancelled("episode is ending or ended")
            self.epoch += 1
            self.owner = None
            self.target = target
            self.phase = {"policy": "TO_POLICY", "human": "TO_HUMAN", "hold": "SAFE_HOLD", "end": "ENDING"}[target]
            self._record(reason)
            return self.epoch

    def confirm(self, epoch: int, source: str) -> None:
        with self.lock:
            self.check(epoch)
            if source != self.target:
                raise ControlCancelled("confirmation does not match pending handover")
            self.phase = {"policy": "POLICY", "human": "HUMAN", "hold": "SAFE_HOLD", "end": "ENDED"}[source]
            self.owner = source if source in {"policy", "human"} else None
            self._record("control_confirmed")

    def check(self, epoch: int, source: str | None = None) -> None:
        with self.lock:
            if epoch != self.epoch or (source is not None and source != self.owner):
                raise ControlCancelled("stale control token or wrong command source")

    def publish(self, epoch: int, source: str, publisher) -> None:
        with self.lock:
            self.check(epoch, source)
            publisher()

    def hold(self, epoch: int, publisher) -> None:
        with self.lock:
            self.check(epoch)
            if self.owner is not None:
                raise ControlCancelled("cannot publish a hold over an active source")
            publisher()

    def fault(self, reason: str) -> None:
        with self.lock:
            if self.phase in {"ENDING", "ENDED"}:
                return  # a late action error cannot defeat a terminal request
            self.begin("hold", reason=reason)

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "episode_id": self.episode_id,
                "control_epoch": self.epoch,
                "phase": self.phase,
                "control_source": self.owner or "transition",
                "events": [dict(e) for e in self.events],
            }
