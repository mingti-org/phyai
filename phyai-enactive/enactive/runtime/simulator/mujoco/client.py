"""MuJoCo manipulation adapter for the unified policy server.

The adapter only owns simulator-level observation and action semantics. Dataset
or benchmark field names, normalization, and model tensor layouts belong to
their respective adapters.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..base import (
    ResetDecision,
    SimulatorActionPlan,
    SimulatorObservation,
)

from .libero_profile import build_libero_environment_profile
from .robocasa_profile import build_robocasa_environment_profile
from ..manipulation import ManipulationSimulatorClient, build_profile_client


class MuJoCoAdapter:
    """Parse canonical MuJoCo observations and emit continuous joint actions."""

    name = "mujoco"
    action_transport = "chunk"
    supported_action_transports = ("chunk",)
    discretizes = False
    positive_yaw_action = None
    supports_oracle_goal = False

    def __init__(self, *, debug_dir_fallback: Path):
        self.debug_dir_fallback = Path(debug_dir_fallback)

    def parse_request(self, req_data: dict[str, Any]) -> SimulatorObservation:
        obs = req_data.get("observation", req_data)
        if not isinstance(obs, dict):
            raise TypeError("MuJoCo observation must be a mapping")

        raw_views = obs.get("rgb_views")
        if not isinstance(raw_views, dict) or not raw_views:
            raise ValueError("MuJoCo observation requires a non-empty rgb_views mapping")
        rgb_views = {str(name): self._rgb(value, field=f"rgb_views.{name}") for name, value in raw_views.items()}
        rgb = rgb_views.get("base")
        if rgb is None:
            rgb = next(iter(rgb_views.values()))

        proprio = np.asarray(obs.get("proprio_state"), dtype=np.float32).reshape(-1)
        if proprio.size == 0 or not np.all(np.isfinite(proprio)):
            raise ValueError("MuJoCo proprio_state must contain finite values")

        state_xyzyaw = np.asarray(
            obs.get("state_xyzyaw", np.zeros(4, dtype=np.float32)),
            dtype=np.float32,
        ).reshape(-1)
        if state_xyzyaw.shape != (4,) or not np.all(np.isfinite(state_xyzyaw)):
            raise ValueError("MuJoCo state_xyzyaw must contain four finite values")

        return SimulatorObservation(
            rgb=rgb,
            rgb_views=rgb_views,
            proprio_state=np.ascontiguousarray(proprio),
            state_xyzyaw=state_xyzyaw,
            instruction=str(obs.get("instruction", "") or ""),
            step_id=self._optional_int(obs.get("step_id")),
            episode_id=str(obs.get("episode_id", "") or ""),
            scene_id=str(obs.get("scene_id", "") or ""),
            task_type=str(obs.get("task_type", "") or ""),
            split=str(obs.get("split", "") or ""),
            debug_output_path=self.debug_dir_fallback,
            raw=dict(obs),
        )

    def parse_episode_end_trajectory(self, payload: dict[str, Any]) -> np.ndarray | None:
        del payload
        return None

    def detect_reset(
        self,
        *,
        prev_episode_id: str | None,
        prev_instruction: str | None,
        prev_step_id: int | None,
        obs: SimulatorObservation,
    ) -> ResetDecision:
        del prev_instruction
        if obs.episode_id and prev_episode_id is not None and obs.episode_id != prev_episode_id:
            return ResetDecision(True, "episode_id_changed")
        if obs.step_id == 0 and prev_step_id is not None and prev_step_id > 0:
            return ResetDecision(True, "step_id_restarted")
        return ResetDecision(False, "")

    def trajectory_to_actions(self, trajectory: np.ndarray, *, max_actions: int) -> list[int]:
        del trajectory, max_actions
        raise NotImplementedError("MuJoCo manipulation uses continuous action chunks")

    def action_response(self, plan: SimulatorActionPlan) -> dict[str, Any]:
        if plan.wants_stop:
            raise ValueError("MuJoCo manipulation responses require an action chunk")
        if plan.action_chunk is None:
            raise ValueError("MuJoCo manipulation response is missing action_chunk")
        actions = np.asarray(plan.action_chunk, dtype=np.float32)
        if actions.ndim != 2 or not np.all(np.isfinite(actions)):
            raise ValueError("MuJoCo action_chunk must be a finite [horizon, action_dim] array")
        return {"actions": np.ascontiguousarray(actions)}

    @staticmethod
    def _rgb(value: Any, *, field: str) -> np.ndarray:
        image = np.asarray(value)
        if image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError(f"MuJoCo {field} must be an HWC RGB image, got {image.shape}")
        if np.issubdtype(image.dtype, np.floating):
            image = np.clip(image * 255.0, 0.0, 255.0).astype(np.uint8)
        else:
            image = image.astype(np.uint8, copy=False)
        return np.ascontiguousarray(image)

    @staticmethod
    def _optional_int(value: Any) -> int | None:
        if value is None:
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None


_MUJOCO_ENV_PROFILE_BUILDERS = {
    "libero": build_libero_environment_profile,
    "robocasa": build_robocasa_environment_profile,
}


def build_simulator_client(**options: Any) -> ManipulationSimulatorClient:
    return build_profile_client(name="mujoco", profile_builders=_MUJOCO_ENV_PROFILE_BUILDERS, **options)
