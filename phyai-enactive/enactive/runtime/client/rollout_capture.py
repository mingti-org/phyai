"""Client-owned lifecycle for continuous robot rollout capture.

The policy server must not own physical capture.  This module keeps the capture
service boundary in the deployment client and writes the operator outcome next
to the raw episode after capture has stopped.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

ROLLOUT_OUTCOME_SCHEMA = "enactive_rollout_outcome_v1"


class RolloutCaptureError(RuntimeError):
    """Raised when a rollout cannot be safely started or finalized."""


@dataclass(frozen=True)
class RolloutCaptureConfig:
    enabled: bool = False
    output_dir: Path = Path("outputs/rollout_raw")
    service_name: str = "/data_tools_dataCapture/capture_service"
    timeout_s: float = 15.0
    # Maximum allowed gap from the last sensor sample to the capture stop request.
    sensor_tail_tolerance_s: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "output_dir", Path(self.output_dir).expanduser())
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError("rollout capture timeout must be positive and finite")
        if not math.isfinite(self.sensor_tail_tolerance_s) or self.sensor_tail_tolerance_s < 0:
            raise ValueError("rollout sensor tail tolerance must be finite and non-negative")
        if not self.service_name.strip():
            raise ValueError("rollout capture service name must not be empty")

    @classmethod
    def from_args(cls, args: Any) -> "RolloutCaptureConfig":
        return cls(
            enabled=bool(getattr(args, "collect_rollout", False)),
            output_dir=Path(
                getattr(args, "rollout_dir", None) or "outputs/rollout_raw"
            ),
            service_name=str(
                getattr(args, "rollout_capture_service", None)
                or "/data_tools_dataCapture/capture_service"
            ),
            timeout_s=float(getattr(args, "rollout_capture_timeout", 15.0)),
            sensor_tail_tolerance_s=float(getattr(args, "rollout_sensor_tail_tolerance", 1.0)),
        )


@dataclass(frozen=True)
class RolloutEpisode:
    client_episode_index: int
    raw_episode_index: int
    episode_id: str
    instruction: str
    scene_id: str
    dataset_dir: Path
    started_at: float

    @property
    def directory(self) -> Path:
        return self.dataset_dir / f"episode{self.raw_episode_index}"


class RolloutCaptureSession:
    """One capture-service session owned by the deployment client."""

    def __init__(self, backend: Any, config: RolloutCaptureConfig, *, logger: Any = None) -> None:
        self.backend = backend
        self.config = config
        self.logger = logger
        self._episode: RolloutEpisode | None = None
        self._capture_start_ok = False
        self._capture_stop_ok = False
        self._stopped_at: float | None = None
        self._stop_completed_at: float | None = None
        self._sensor_coverage: dict[str, Any] | None = None
        self._capture_duration_s: float | None = None
        self._coverage_error = ""
        self._outcome_written = False

    @property
    def enabled(self) -> bool:
        return bool(self.config.enabled)

    @property
    def episode(self) -> RolloutEpisode | None:
        return self._episode

    @property
    def is_active(self) -> bool:
        return self._episode is not None and self._capture_start_ok and not self._capture_stop_ok

    @property
    def coverage_error(self) -> str:
        return self._coverage_error

    def start(
        self,
        *,
        episode_index: int,
        episode_id: str,
        instruction: str,
        scene_id: str = "",
    ) -> RolloutEpisode:
        if not self.enabled:
            raise RolloutCaptureError("rollout capture is disabled")
        if self._episode is not None:
            raise RolloutCaptureError("a rollout capture is already active")
        if not self.backend.capabilities.rollout_capture:
            raise ValueError("backend does not support rollout capture")

        dataset_dir = self.config.output_dir.expanduser().resolve()
        dataset_dir.mkdir(parents=True, exist_ok=True)
        raw_index = self._allocate_raw_episode_index(dataset_dir, preferred=int(episode_index))
        target = dataset_dir / f"episode{raw_index}"
        # The remote capture service deletes an existing episode directory in
        # its constructor.  Refuse races rather than allowing data loss.
        if target.exists():
            raise RolloutCaptureError(f"refusing to reuse existing raw episode: {target}")
        response = self.backend.start_rollout_capture(
            dataset_dir=str(dataset_dir),
            episode_index=raw_index,
            instruction=str(instruction),
            service_name=self.config.service_name,
            timeout_s=self.config.timeout_s,
        )
        if not isinstance(response, Mapping) or not bool(response.get("success", response.get("ok", False))):
            detail = response.get("message") if isinstance(response, Mapping) else response
            raise RolloutCaptureError(f"capture service start failed: {detail or 'unknown error'}")
        episode = RolloutEpisode(
            client_episode_index=int(episode_index),
            raw_episode_index=raw_index,
            episode_id=str(episode_id),
            instruction=str(instruction),
            scene_id=str(scene_id),
            dataset_dir=dataset_dir,
            started_at=time.time(),
        )
        self._episode = episode
        self._capture_start_ok = True
        self._capture_stop_ok = False
        self._stopped_at = None
        self._stop_completed_at = None
        self._sensor_coverage = None
        self._capture_duration_s = None
        self._coverage_error = ""
        self._outcome_written = False
        try:
            _atomic_write_json(
                episode.directory / "rollout_meta.json",
                {
                    "schema_version": ROLLOUT_OUTCOME_SCHEMA,
                    "episode_index": int(episode_index),
                    "raw_episode_index": raw_index,
                    "episode_id": episode.episode_id,
                    "instruction": episode.instruction,
                    "scene_id": episode.scene_id,
                    "started_at": episode.started_at,
                    "capture_service": self.config.service_name,
                    "capture_start_ok": True,
                },
            )
        except OSError as exc:
            raise RolloutCaptureError("rollout metadata could not be written") from exc
        return episode

    def stop(self) -> bool:
        if self._episode is None:
            return False
        if self._capture_stop_ok:
            return True
        # The service may acknowledge stop after its watchdog already stopped writing.
        # Exclude stop/flush latency from the expected recording duration.
        # Freeze the logical boundary before asking the recorder to drain. A
        # retry must not extend the episode into time after recording stopped.
        if self._stopped_at is None:
            self._stopped_at = time.time()
        requested_end = self._stopped_at
        response = None
        try:
            response = self.backend.stop_rollout_capture(
                dataset_dir=str(self._episode.dataset_dir),
                episode_index=self._episode.raw_episode_index,
                service_name=self.config.service_name,
                timeout_s=self.config.timeout_s,
            )
            ok = isinstance(response, Mapping) and bool(response.get("success", response.get("ok", False)))
        except Exception as exc:  # noqa: BLE001 - caller will mark invalid
            self._log("warning", "rollout capture stop failed: %s", exc)
            ok = False
        self._capture_stop_ok = ok
        self._stop_completed_at = time.time()
        if ok:
            self._capture_duration_s, self._coverage_error = _check_capture_coverage(
                self._episode.directory, requested_end - self._episode.started_at
            )
            # Native storage layout belongs to the backend; the client only
            # consumes timestamp bounds after the service has drained its writers.
            self._sensor_coverage = response.get("sensor_coverage")
            sensor_error = _check_sensor_coverage(
                self._sensor_coverage, self._episode.started_at, requested_end,
                self.config.sensor_tail_tolerance_s,
            )
            self._coverage_error = "; ".join(filter(None, (self._coverage_error, sensor_error)))
            if self._coverage_error:
                self._log("warning", "rollout capture incomplete: %s", self._coverage_error)
        return ok

    def write_outcome(
        self,
        *,
        outcome: str,
        termination_kind: str,
        termination_reason: str = "",
        capture_stop_ok: bool | None = None,
    ) -> bool:
        episode = self._episode
        if episode is None:
            return False
        normalized = str(outcome).strip().lower()
        if normalized not in {"success", "failure", "invalid"}:
            raise ValueError("rollout outcome must be success, failure, or invalid")
        stop_ok = self._capture_stop_ok and capture_stop_ok is not False
        if normalized in {"success", "failure"} and (not stop_ok or self._coverage_error):
            normalized = "invalid"
            termination_kind = "capture_stop_failed" if not stop_ok else "capture_incomplete"
            termination_reason = "capture_stop_failed" if not stop_ok else self._coverage_error
        payload = {
            "schema_version": ROLLOUT_OUTCOME_SCHEMA,
            "episode_index": episode.client_episode_index,
            "raw_episode_index": episode.raw_episode_index,
            "episode_id": episode.episode_id,
            "instruction": episode.instruction,
            "scene_id": episode.scene_id,
            "outcome": normalized,
            "success": True if normalized == "success" else False if normalized == "failure" else None,
            "termination_kind": str(termination_kind or "client_end"),
            "termination_reason": str(termination_reason or ""),
            "client_episode_folder": str(episode.directory),
            "started_at": episode.started_at,
            "ended_at": float(self._stopped_at or time.time()),
            "capture_start_ok": bool(self._capture_start_ok),
            "capture_stop_ok": stop_ok,
            "capture_complete_ok": stop_ok and not self._coverage_error,
            "capture_duration_s": self._capture_duration_s,
            "capture_stop_requested_at": self._stopped_at,
            "capture_stop_completed_at": self._stop_completed_at,
            "sensor_coverage": self._sensor_coverage,
            "capture_coverage_error": self._coverage_error,

        }
        try:
            _atomic_write_json(episode.directory / "outcome.json", payload)
        except OSError as exc:
            self._log("warning", "rollout outcome could not be written: %s", exc)
            return False
        self._outcome_written = True
        return True

    def finish(self) -> None:
        """Release a labeled capture after its recorder acknowledges stopping."""
        if not self._capture_stop_ok or not self._outcome_written:
            raise RolloutCaptureError("capture must stop and persist its outcome before starting another episode")
        self._episode = None

    def close_invalid(self, *, reason: str) -> bool:
        if self._episode is None:
            return False
        self.stop()
        return self.write_outcome(
            outcome="invalid",
            termination_kind="client_error",
            termination_reason=reason,
        )

    @staticmethod
    def _allocate_raw_episode_index(root: Path, *, preferred: int) -> int:
        index = max(0, int(preferred))
        while (root / f"episode{index}").exists():
            index += 1
        return index

    def _log(self, level: str, message: str, *args: Any) -> None:
        if self.logger is not None:
            getattr(self.logger, level, self.logger.info)(message, *args)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(dict(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


__all__ = [
    "ROLLOUT_OUTCOME_SCHEMA",
    "RolloutCaptureConfig",
    "RolloutCaptureError",
    "RolloutCaptureSession",
    "RolloutEpisode",
]


def _check_capture_coverage(directory: Path, expected_s: float) -> tuple[float | None, str]:
    """Reject a service-acknowledged episode whose recorder stopped early."""
    try:
        first_line = (directory / "statistic.txt").read_text(encoding="utf-8").splitlines()[0]
        recorded_s = float(first_line.strip())
    except (OSError, IndexError, ValueError):
        return None, "capture statistics missing or unreadable"
    if not math.isfinite(recorded_s) or recorded_s < 0:
        return None, "capture statistics contain an invalid duration"
    # Recorder statistics refresh once per second; allow scheduling/round-trip slack.
    if expected_s - recorded_s > 3.0:
        return recorded_s, f"capture ended early: recorded={recorded_s:.1f}s expected={expected_s:.1f}s"
    return recorded_s, ""


def _check_sensor_coverage(
    coverage: Any, started_at: float, ended_at: float, tail_tolerance_s: float = 1.0
) -> str:
    """Validate persisted sensor endpoints without trimming or inventing samples.

    Require sensor coverage within one second of capture start. The tail bound
    defaults to the same one second and is configurable (RolloutCaptureConfig).
    This is an endpoint check, not proof that there are no gaps within a stream.
    """
    if not isinstance(coverage, Mapping) or not coverage:
        return "capture sensor coverage missing or unreadable"
    errors = []
    for name, bounds in coverage.items():
        try:
            first, last = float(bounds["first_at"]), float(bounds["last_at"])
            count = bounds["count"]
            if (type(count) is not int or count < 1 or not all(math.isfinite(value) for value in (first, last))
                    or last < first):
                raise ValueError("invalid bounds")
        except (KeyError, TypeError, ValueError, OverflowError):
            errors.append(f"capture sensor {name}: missing or invalid timestamps")
            continue
        head, tail = first - started_at, ended_at - last
        if head > 1.0 or tail > tail_tolerance_s or first > ended_at or last < started_at:
            errors.append(f"truncated sensor coverage in {name}: missing head={head:.3f}s tail={tail:.3f}s")
    return "; ".join(errors)


class ControlEventWriter:
    def __init__(self, directory: Path):
        self.path = Path(directory) / "control_events.jsonl"
        # A new capture must never silently overwrite another episode's events.
        self._file = self.path.open("x", encoding="utf-8")
        self._next = 0
        self._episode_id = None

    def append(self, state: dict) -> None:
        for event in state.get("events", ()):
            seq = int(event["event_seq"])
            identity = str(event["episode_id"])
            if self._episode_id is not None and identity != self._episode_id:
                raise ValueError("control event episode identity changed")
            if seq < self._next:
                continue
            if seq != self._next:
                raise ValueError("control event sequence gap")
            self._file.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
            self._file.flush()
            os.fsync(self._file.fileno())
            self._episode_id = identity
            self._next += 1

    def close(self) -> None:
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
