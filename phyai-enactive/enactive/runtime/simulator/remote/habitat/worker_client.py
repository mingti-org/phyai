"""HTTP client for remote Habitat farm workers."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import numpy as np

from enactive.core.common.wire_io import parse_numpy_field
from enactive.runtime.simulator.remote.http import (
    post_worker_control,
    wait_for_worker_health,
)
from enactive.runtime.simulator import EpisodeSpec, SimulatorClient


class HabitatFarmClient(SimulatorClient):
    """SimulatorClient proxy for one slot in a remote Habitat worker service."""

    name = "habitat"

    def __init__(
        self,
        *,
        worker_url: str,
        slot_index: int = 0,
        timeout: float = 30.0,
        client_config: dict[str, Any] | None = None,
    ) -> None:
        self.worker_url = str(worker_url).strip().rstrip("/")
        if not self.worker_url:
            raise ValueError("remote Habitat worker_url must be non-empty")
        self.slot_index = int(slot_index)
        if self.slot_index < 0:
            raise ValueError("remote Habitat slot_index must be non-negative")
        self.timeout = float(timeout)
        self.client_config = dict(client_config or {})
        self._last_observation: dict[str, Any] | None = None

    def episodes(self) -> list[EpisodeSpec]:
        payload = self._post(
            "episodes",
            {"client": self.client_config},
        )
        episodes = payload.get("episodes", payload.get("items", []))
        if not isinstance(episodes, list):
            raise ValueError("remote Habitat /v1/episodes must return episodes list")
        return [_episode_spec_from_payload(item) for item in episodes]

    def reset(self, spec: EpisodeSpec) -> None:
        self._post(
            "reset",
            {
                "client": self.client_config,
                "episode": _episode_spec_to_payload(spec),
            },
        )

    def get_observation(self) -> dict[str, Any]:
        payload = self._post("observation")
        observation = payload.get("observation", payload)
        if not isinstance(observation, dict):
            raise ValueError("remote Habitat /v1/observation must return an object")
        self._last_observation = dict(observation)
        return observation

    def apply_actions(self, result: dict[str, Any]) -> None:
        self._post("actions", {"result": dict(result or {})})

    def is_done(self) -> bool:
        payload = self._post("done")
        return bool(payload.get("done", False))

    def metrics(self) -> dict[str, Any]:
        payload = self._post("metrics")
        metrics = payload.get("metrics", payload)
        out = dict(metrics) if isinstance(metrics, dict) else {}
        observation = self._last_observation or {}
        reference_path = observation.get("reference_path_xy_model")
        if reference_path is not None:
            out.setdefault("reference_path_xy_model", reference_path)
            out.setdefault("reference_path_gps", reference_path)
        elif observation.get("reference_path_gps") is not None:
            out.setdefault("reference_path_gps", observation["reference_path_gps"])
        return out

    def pose_xyyaw(self) -> tuple[float, float, float]:
        observation = self._last_observation or self.get_observation()
        return _observation_pose_xyyaw(observation)

    def close(self) -> None:
        try:
            self._post("close")
        except Exception:
            # Close is best-effort; worker readiness/cleanup owns hard failures.
            return

    def _post(self, action: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        body = {"slot_index": self.slot_index}
        if payload:
            body.update(payload)
        return post_worker_control(
            self.worker_url,
            action,
            body,
            timeout=self.timeout,
        )


def _observation_pose_xyyaw(observation: dict[str, Any]) -> tuple[float, float, float]:
    gps = np.asarray(
        parse_numpy_field(observation.get("gps"), default=np.zeros(2, dtype=np.float32)),
        dtype=np.float32,
    ).reshape(-1)
    yaw = np.asarray(
        parse_numpy_field(observation.get("yaw"), default=None)
        if observation.get("yaw") is not None
        else parse_numpy_field(observation.get("compass"), default=np.zeros(1, dtype=np.float32)),
        dtype=np.float32,
    ).reshape(-1)
    x = float(gps[0]) if gps.size else 0.0
    y_left = -float(gps[1]) if gps.size > 1 else 0.0
    yaw_deg = math.degrees(float(yaw[0])) if yaw.size else 0.0
    return (x, y_left, yaw_deg)


def wait_for_habitat_workers_ready(
    worker_urls: list[str],
    *,
    timeout: float = 30.0,
    poll_interval: float = 0.5,
    request_timeout: float = 2.0,
    require_running: bool = False,
) -> list[dict]:
    return wait_for_worker_health(
        worker_urls,
        timeout=timeout,
        poll_interval=poll_interval,
        request_timeout=request_timeout,
        is_ready=lambda health: bool(health.get("ok", False))
        and (not require_running or bool(health.get("running", False))),
        label="Habitat farm workers" if require_running else "Habitat farm services",
    )


def episode_specs_to_tasks(episodes: Iterable[EpisodeSpec]) -> list[dict[str, Any]]:
    tasks = []
    for index, spec in enumerate(episodes):
        task_id = str(spec.episode_id or f"habitat_{index}")
        row = {
            "task_id": task_id,
            "episode_id": str(spec.episode_id or task_id),
            "instruction": str(spec.instruction or "Move forward."),
            "scene_id": str(spec.scene_id or ""),
        }
        row.update(dict(spec.extra or {}))
        tasks.append(row)
    return tasks


def _episode_spec_to_payload(spec: EpisodeSpec) -> dict[str, Any]:
    return {
        "episode_id": str(spec.episode_id),
        "instruction": str(spec.instruction),
        "scene_id": str(spec.scene_id),
        "extra": dict(spec.extra or {}),
    }


def _episode_spec_from_payload(item: Any) -> EpisodeSpec:
    if isinstance(item, EpisodeSpec):
        return item
    if not isinstance(item, dict):
        raise ValueError("episode entry must be an object")
    extra = dict(item.get("extra") or {})
    for key, value in item.items():
        if key not in {"episode_id", "instruction", "scene_id", "extra"}:
            extra.setdefault(str(key), value)
    episode_id = str(item.get("episode_id", item.get("task_id", ""))).strip()
    return EpisodeSpec(
        episode_id=episode_id,
        instruction=str(item.get("instruction", "Move forward.")),
        scene_id=str(item.get("scene_id", "")),
        extra=extra,
    )


__all__ = [
    "HabitatFarmClient",
    "episode_specs_to_tasks",
    "wait_for_habitat_workers_ready",
]
