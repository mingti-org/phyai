"""Read selected-slot previews from a NavBench gateway into the dashboard."""

from __future__ import annotations

import base64
import binascii
import io
import logging
import math
import threading
from collections.abc import Mapping
from typing import Any

import numpy as np
from PIL import Image
import requests

from .dashboard import Dashboard


logger = logging.getLogger(__name__)

LIVE_VIEW_SCHEMA = "navbench.live-view"
LIVE_VIEW_SCHEMA_VERSION = 1
LIVE_VIEW_NAMES = ("front", "left", "right", "rear", "overhead")


class NavBenchLiveViewError(ValueError):
    """Raised when a gateway snapshot violates the public live-view contract."""


def _finite(value: Any, path: str) -> float:
    if isinstance(value, bool):
        raise NavBenchLiveViewError(f"{path} must be finite")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise NavBenchLiveViewError(f"{path} must be finite") from exc
    if not math.isfinite(number):
        raise NavBenchLiveViewError(f"{path} must be finite")
    return number


def decode_live_view_snapshot(
    payload: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Validate one snapshot and decode its five base64 PNG views as RGB."""

    if not isinstance(payload, Mapping):
        raise NavBenchLiveViewError("snapshot must be an object")
    if payload.get("schema") != LIVE_VIEW_SCHEMA:
        raise NavBenchLiveViewError(f"snapshot schema must be {LIVE_VIEW_SCHEMA!r}")
    if payload.get("schema_version") != LIVE_VIEW_SCHEMA_VERSION:
        raise NavBenchLiveViewError("snapshot schema_version must be 1")
    normalized = dict(payload)
    for name in ("assignment_id", "env_id", "episode_id"):
        value = payload.get(name)
        if not isinstance(value, str) or not value.strip():
            raise NavBenchLiveViewError(f"snapshot {name} must be non-empty")
        normalized[name] = value.strip()
    for name in ("sequence", "slot_index", "step_id"):
        value = payload.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise NavBenchLiveViewError(
                f"snapshot {name} must be a non-negative integer"
            )
    position = payload.get("position_cm")
    if not isinstance(position, (list, tuple)) or len(position) != 3:
        raise NavBenchLiveViewError("snapshot position_cm must have three values")
    normalized["position_cm"] = [
        _finite(value, f"position_cm[{index}]")
        for index, value in enumerate(position)
    ]
    normalized["yaw_deg"] = _finite(payload.get("yaw_deg"), "yaw_deg")
    encoded_views = payload.get("views")
    if not isinstance(encoded_views, Mapping) or set(encoded_views) != set(
        LIVE_VIEW_NAMES
    ):
        raise NavBenchLiveViewError(
            f"snapshot views must contain exactly {list(LIVE_VIEW_NAMES)}"
        )
    views: dict[str, np.ndarray] = {}
    for name in LIVE_VIEW_NAMES:
        encoded = encoded_views[name]
        if not isinstance(encoded, str) or not encoded:
            raise NavBenchLiveViewError(f"views.{name} must be a base64 PNG")
        try:
            raw = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise NavBenchLiveViewError(f"views.{name} is not valid base64") from exc
        try:
            with Image.open(io.BytesIO(raw)) as image:
                if image.format != "PNG":
                    raise NavBenchLiveViewError(f"views.{name} is not PNG")
                views[name] = np.asarray(image.convert("RGB"), dtype=np.uint8)
        except NavBenchLiveViewError:
            raise
        except Exception as exc:
            raise NavBenchLiveViewError(f"views.{name} is not a valid PNG") from exc
    return normalized, views


class NavBenchLiveViewSource:
    """Long-poll one NavBench gateway and feed a read-only Dashboard."""

    def __init__(
        self,
        source_url: str,
        dashboard: Dashboard,
        *,
        poll_timeout: float = 1.0,
        request_timeout: float = 3.0,
        session: Any | None = None,
    ) -> None:
        self.source_url = str(source_url).strip()
        if not self.source_url:
            raise ValueError("source_url must be non-empty")
        if not dashboard.observer_mode:
            raise ValueError("NavBench live view requires an observer-mode dashboard")
        self.dashboard = dashboard
        self.poll_timeout = max(0.05, min(5.0, float(poll_timeout)))
        self.request_timeout = max(self.poll_timeout + 0.25, float(request_timeout))
        self._session = session or requests.Session()
        self._owns_session = session is None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._sequence = 0
        self._identity: tuple[str, str, str, int] | None = None
        self._origin: tuple[float, float, float, float] | None = None
        self._instruction = ""

    def start(self) -> "NavBenchLiveViewSource":
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop.clear()
        self._thread = threading.Thread(
            target=self.run,
            name="enactive-navbench-live-view",
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self, *, timeout: float = 4.0) -> None:
        self._stop.set()
        if self._owns_session:
            self._session.close()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=max(0.0, float(timeout)))
            if thread.is_alive():
                raise RuntimeError("NavBench live-view source did not stop promptly")
        self._thread = None

    def run(self) -> None:
        while not self._stop.is_set():
            try:
                response = self._session.get(
                    self.source_url,
                    params={"after": self._sequence, "timeout": self.poll_timeout},
                    timeout=self.request_timeout,
                )
                if response.status_code == 204:
                    self.dashboard.set_server_status(
                        True, "waiting for benchmark job"
                    )
                    continue
                response.raise_for_status()
                self.dashboard.set_server_status(True)
                self.consume_snapshot(response.json())
            except Exception as exc:  # observation must not affect benchmark execution
                if self._stop.wait(0.2):
                    break
                self.dashboard.set_server_status(False, str(exc))
                logger.debug("NavBench live-view poll failed: %s", exc)

    def consume_snapshot(self, payload: Mapping[str, Any]) -> None:
        snapshot, views = decode_live_view_snapshot(payload)
        sequence = int(snapshot["sequence"])
        if sequence <= self._sequence:
            return
        identity = (
            snapshot["assignment_id"],
            snapshot["env_id"],
            snapshot["episode_id"],
            int(snapshot["slot_index"]),
        )
        if identity != self._identity:
            position = snapshot["position_cm"]
            self._origin = (
                float(position[0]),
                float(position[1]),
                float(position[2]),
                float(snapshot["yaw_deg"]),
            )
            self._identity = identity
            self._instruction = str(snapshot.get("instruction", "") or "")
            self.dashboard.set_instruction(self._instruction)
        snapshot_instruction = str(snapshot.get("instruction", "") or "")
        if snapshot_instruction and snapshot_instruction != self._instruction:
            self._instruction = snapshot_instruction
            self.dashboard.set_instruction(self._instruction)
        pose = self.episode_local_pose(
            snapshot["position_cm"], snapshot["yaw_deg"]
        )
        termination_kind = str(snapshot.get("termination_kind", "") or "")
        termination_reason = str(snapshot.get("termination_reason", "") or "")
        terminated = bool(snapshot.get("terminated", False) or termination_kind)
        execution_event = snapshot.get("execution_event")
        if not isinstance(execution_event, Mapping):
            execution_event = {}
        external_dagger = snapshot.get("external_dagger")
        if not isinstance(external_dagger, Mapping):
            external_dagger = {}
        dagger_execution_kind = str(
            snapshot.get("dagger_execution_kind")
            or external_dagger.get("execution_kind")
            or ""
        )
        meta = {
            "backend": "navbench",
            "assignment_id": snapshot["assignment_id"],
            "env_id": snapshot["env_id"],
            "episode_id": snapshot["episode_id"],
            "slot": int(snapshot["slot_index"]),
            "slot_index": int(snapshot["slot_index"]),
            "call": int(snapshot["step_id"]),
            "task_type": str(snapshot.get("task_type", "") or ""),
            "instruction": str(snapshot.get("instruction", "") or ""),
            "scene_id": str(snapshot.get("scene", "") or ""),
            "pose": list(pose),
            "decision_source": str(snapshot.get("decision_source", "") or ""),
            "action_kind": str(snapshot.get("action_kind", "") or ""),
            "execution_event": dict(execution_event),
            "collision": bool(
                snapshot.get("collision", False)
                or execution_event.get("type") == "collision_blocked"
                or termination_kind == "collision"
            ),
            "termination_kind": termination_kind,
            "termination_reason": termination_reason,
            "dagger_execution_kind": dagger_execution_kind,
            "running": not terminated,
            "finished": terminated,
            "run_status": termination_kind if terminated else "running",
            "message": termination_reason,
        }
        trajectory = snapshot.get("trajectory")
        if not isinstance(trajectory, list):
            trajectory = []
        self.dashboard.update_live_views(
            views,
            pose,
            instruction=meta["instruction"],
            trajectory=trajectory,
            meta=meta,
        )
        self._sequence = sequence

    def episode_local_pose(
        self,
        position_cm: Any,
        yaw_deg: Any,
    ) -> tuple[float, float, float]:
        """Apply the UE x-forward/y-left/yaw-sign client convention."""

        if self._origin is None:
            return (0.0, 0.0, 0.0)
        if not isinstance(position_cm, (list, tuple)) or len(position_cm) < 2:
            raise NavBenchLiveViewError(
                "position_cm must contain at least x and y"
            )
        ox, oy, _, origin_yaw = self._origin
        return (
            (_finite(position_cm[0], "position_cm[0]") - ox) / 100.0,
            -(_finite(position_cm[1], "position_cm[1]") - oy) / 100.0,
            -(_finite(yaw_deg, "yaw_deg") - origin_yaw),
        )


__all__ = [
    "LIVE_VIEW_NAMES",
    "NavBenchLiveViewError",
    "NavBenchLiveViewSource",
    "decode_live_view_snapshot",
]
