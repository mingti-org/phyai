"""Per-episode navigation observation state updates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from enactive.runtime.inference.navigation.inputs import append_sim_history
from enactive.runtime.inference.navigation.segment_lifecycle import update_segment_progress


@dataclass(frozen=True)
class ObservationRuntime:
    history_append: Any
    raw_rgb_np: np.ndarray | None
    instruction: str
    obs: dict[str, Any]
    history_scheduler_debug: dict[str, Any]
    step_id: int | None
    current_state: np.ndarray
    current_global: np.ndarray | None
    selected_history_indices: list[int]
    current_pose_3d: np.ndarray
    current_xy: np.ndarray
    move_dist: float
    yaw_frozen: bool


def update_episode_observation(
    sim_obs,
    *,
    episode_state,
    selected_understander_sampling: dict,
    history_scheduler_debug: dict,
    reuse_observation: bool,
    reported_executed_actions: list[int] | None,
    logger,
) -> ObservationRuntime:
    """Append one observation and update episode-local motion state."""

    history_append = append_sim_history(
        sim_obs,
        history=episode_state.history,
        selected_understander_sampling=selected_understander_sampling,
        history_scheduler_debug=history_scheduler_debug,
        logger=logger,
        skip_append=reuse_observation,
    )
    raw_rgb_np = history_append.raw_rgb_np
    current_state = episode_state.history.get_generator_states_np()[-1]
    current_global = episode_state.history.get_current_global_state()
    selected_history_indices = episode_state.history.get_understander_indices()
    current_pose_3d = np.array(
        [current_state[0], current_state[1], current_state[3]],
        dtype=np.float32,
    )
    current_xy = current_pose_3d[:2]
    move_dist = (
        float(np.linalg.norm(current_xy - episode_state.last_xy_pos))
        if episode_state.last_xy_pos is not None
        else 0.0
    )
    yaw_frozen = False
    if episode_state.last_pose_for_stag is not None:
        yaw_delta = float(current_pose_3d[2]) - float(episode_state.last_pose_for_stag[2])
        yaw_delta = (yaw_delta + 180.0) % 360.0 - 180.0
        yaw_frozen = abs(yaw_delta) < 3.0

    if not reuse_observation:
        client_trajectory = getattr(sim_obs, "client_trajectory_xyyaw", None)
        if client_trajectory is not None:
            client_trajectory = np.asarray(client_trajectory, dtype=np.float32)
            if (
                client_trajectory.ndim == 2
                and client_trajectory.shape[0] > 0
                and client_trajectory.shape[1] >= 3
                and np.all(np.isfinite(client_trajectory[:, :3]))
            ):
                episode_state.client_trajectory_xyyaw = [
                    row.copy() for row in client_trajectory[:, :3]
                ]
        if raw_rgb_np is not None:
            episode_state.episode_frames.append(raw_rgb_np)
        episode_state.episode_positions.append(current_pose_3d)
        mapping_state = np.asarray(
            current_global if current_global is not None else current_state,
            dtype=np.float32,
        ).reshape(-1)
        if raw_rgb_np is not None:
            episode_state.mapping_frames.append(np.asarray(raw_rgb_np, dtype=np.uint8))
            episode_state.mapping_states_xyzyaw.append(mapping_state.copy())

        if episode_state.last_xy_pos is not None and move_dist < 0.05:
            episode_state.consecutive_state_stagnation_count += 1
        else:
            episode_state.consecutive_state_stagnation_count = 0
        episode_state.last_xy_pos = current_xy
        if reported_executed_actions is not None:
            episode_state.last_executed_actions = reported_executed_actions
        if episode_state.last_pose_for_stag is not None and move_dist < 0.05 and yaw_frozen:
            episode_state.consecutive_pose_stagnation_count += 1
        else:
            episode_state.consecutive_pose_stagnation_count = 0
        episode_state.last_pose_for_stag = current_pose_3d.copy()
        update_segment_progress(
            episode_state.high_policy_segment,
            made_progress=bool(move_dist >= 0.05 or not yaw_frozen),
            step_id=sim_obs.step_id,
        )
    else:
        move_dist = 0.0

    return ObservationRuntime(
        history_append=history_append,
        raw_rgb_np=raw_rgb_np,
        instruction=history_append.instruction,
        obs=history_append.obs,
        history_scheduler_debug=history_append.history_scheduler_debug,
        step_id=sim_obs.step_id,
        current_state=current_state,
        current_global=current_global,
        selected_history_indices=selected_history_indices,
        current_pose_3d=current_pose_3d,
        current_xy=current_xy,
        move_dist=move_dist,
        yaw_frozen=yaw_frozen,
    )
