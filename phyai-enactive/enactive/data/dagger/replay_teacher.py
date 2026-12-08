"""Habitat replay-style expert rollouts for online DAgger labels.

The online path owns a sensor-free shadow Habitat-Sim instance.  It copies the
student's exact pose into that isolated simulator and executes the same primitive
greedy-follower policy used by the original VLN-CE replay collector.  The student
simulator is never stepped or rendered by this module.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from enactive.core.geometry.action import relative_action_to_trajectory
from enactive.runtime.simulator.habitat_utils import trajectory_to_discrete_actions_close_to_goal


ACTION_TO_ID = {
    "STOP": 0,
    "move_forward": 1,
    "turn_left": 2,
    "turn_right": 3,
}

REPLAY_TEACHER_SCHEMA = "habitat_replay_teacher_v1"
REPLAY_TEACHER_LABEL_MODE = "habitat_replay"

C_HABITAT_TO_MODEL = np.asarray(
    [
        [0.0, 0.0, -1.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)


class ReplayTeacherUnavailableError(ValueError):
    """Expected planner failure that makes only the current episode unusable."""

    def __init__(self, reason: str) -> None:
        normalized = str(reason or "unknown").strip() or "unknown"
        self.reason = normalized
        super().__init__(normalized)


def normalize_scene_key(value: str | Path) -> str:
    """Return the stable MP3D scene key from a relative or absolute GLB path."""

    return Path(str(value)).stem


def quaternion_angle_error_deg(left: Sequence[float], right: Sequence[float]) -> float:
    """Return the shortest orientation difference between two XYZW quaternions."""

    lhs = Rotation.from_quat(np.asarray(left, dtype=np.float64).reshape(4))
    rhs = Rotation.from_quat(np.asarray(right, dtype=np.float64).reshape(4))
    return float(np.rad2deg((lhs.inv() * rhs).magnitude()))


def habitat_world_poses_to_model(
    positions: np.ndarray,
    rotations_xyzw: np.ndarray,
    *,
    origin_position: Sequence[float],
    origin_rotation_xyzw: Sequence[float],
) -> np.ndarray:
    """Express Habitat world poses as Enactive xyz/yaw poses in one origin frame."""

    positions = np.asarray(positions, dtype=np.float64)
    rotations_xyzw = np.asarray(rotations_xyzw, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3 or positions.shape[0] == 0:
        raise ValueError(f"positions must have shape [N,3], got {positions.shape}")
    if rotations_xyzw.shape != (positions.shape[0], 4):
        raise ValueError(
            "rotations_xyzw must have shape [N,4] matching positions, "
            f"got {rotations_xyzw.shape}"
        )

    origin_position = np.asarray(origin_position, dtype=np.float64).reshape(3)
    origin_rotation = Rotation.from_quat(
        np.asarray(origin_rotation_xyzw, dtype=np.float64).reshape(4)
    )
    origin_inverse = origin_rotation.inv()
    local_habitat = origin_inverse.apply(positions - origin_position)
    local_model = (C_HABITAT_TO_MODEL @ local_habitat.T).T

    world_rotations = Rotation.from_quat(rotations_xyzw)
    yaws = np.empty((positions.shape[0],), dtype=np.float64)
    for index, rotation in enumerate(world_rotations):
        relative_habitat = (origin_inverse * rotation).as_matrix()
        relative_model = C_HABITAT_TO_MODEL @ relative_habitat @ C_HABITAT_TO_MODEL.T
        yaws[index] = Rotation.from_matrix(relative_model).as_euler(
            "xyz", degrees=True
        )[2]
    yaws = np.rad2deg(np.unwrap(np.deg2rad(yaws)))
    return np.column_stack([local_model, yaws]).astype(np.float32)


def episode_reference_model_xy(
    reference_path_world: np.ndarray,
    *,
    episode_start_position: Sequence[float],
    episode_start_rotation_xyzw: Sequence[float],
) -> np.ndarray:
    """Convert an episode reference path into Enactive episode-frame XY."""

    reference = np.asarray(reference_path_world, dtype=np.float64)
    rotations = np.repeat(
        np.asarray(episode_start_rotation_xyzw, dtype=np.float64).reshape(1, 4),
        reference.shape[0],
        axis=0,
    )
    return habitat_world_poses_to_model(
        reference,
        rotations,
        origin_position=episode_start_position,
        origin_rotation_xyzw=episode_start_rotation_xyzw,
    )[:, :2]


def select_reference_anchor(
    current_xy: Sequence[float],
    reference_xy: np.ndarray,
    progress_index: int | None,
) -> tuple[int, int]:
    """Return ``(nearest, monotonic_anchor)`` using the current DAgger rule."""

    current = np.asarray(current_xy, dtype=np.float64).reshape(2)
    reference = np.asarray(reference_xy, dtype=np.float64)
    if reference.ndim != 2 or reference.shape[0] < 2 or reference.shape[1] < 2:
        raise ValueError("reference_xy must have shape [N,>=2] with N>=2")
    nearest = int(np.argmin(np.linalg.norm(reference[:, :2] - current[None], axis=1)))
    anchor = max(nearest, int(progress_index or 0))
    anchor = int(np.clip(anchor, 0, reference.shape[0] - 1))
    return nearest, anchor


@dataclass(frozen=True)
class ReplayTeacherRollout:
    positions_world: np.ndarray
    rotations_world_xyzw: np.ndarray
    poses_model_local: np.ndarray
    actions: tuple[str, ...]
    action_ids: tuple[int, ...]
    target_indices: tuple[int, ...]
    collisions: tuple[bool, ...]
    traveled_xy_m: float
    stop_reason: str

class ReplayTeacherSimulator:
    """Sensor-free Habitat-Sim expert matching ``vln_ce_replay`` semantics."""

    def __init__(
        self,
        scene_path: str | Path,
        *,
        gpu_device_id: int = 0,
        move_forward_m: float = 0.25,
        turn_angle_deg: float = 15.0,
    ) -> None:
        import habitat_sim

        scene_path = Path(scene_path)
        if not scene_path.is_file():
            raise FileNotFoundError(scene_path)
        sim_config = habitat_sim.SimulatorConfiguration()
        sim_config.scene_id = str(scene_path)
        sim_config.enable_physics = False
        sim_config.create_renderer = False
        sim_config.load_semantic_mesh = False
        sim_config.gpu_device_id = int(gpu_device_id)

        agent_config = habitat_sim.AgentConfiguration()
        agent_config.sensor_specifications = []
        agent_config.action_space = {
            "move_forward": habitat_sim.ActionSpec(
                "move_forward", habitat_sim.ActuationSpec(amount=float(move_forward_m))
            ),
            "turn_left": habitat_sim.ActionSpec(
                "turn_left", habitat_sim.ActuationSpec(amount=float(turn_angle_deg))
            ),
            "turn_right": habitat_sim.ActionSpec(
                "turn_right", habitat_sim.ActuationSpec(amount=float(turn_angle_deg))
            ),
        }
        self._sim = habitat_sim.Simulator(
            habitat_sim.Configuration(sim_config, [agent_config])
        )
        self._turn_angle_deg = float(turn_angle_deg)

    @property
    def pathfinder(self):
        return self._sim.pathfinder

    def close(self) -> None:
        self._sim.close()

    def _make_greedy_follower(self, waypoint_radius_m: float):
        return self._sim.make_greedy_follower(
            0,
            float(waypoint_radius_m),
            stop_key="stop",
            forward_key="move_forward",
            left_key="turn_left",
            right_key="turn_right",
        )

    def _geodesic_distance(
        self,
        start_world: np.ndarray,
        target_world: np.ndarray,
    ) -> float:
        import habitat_sim

        path = habitat_sim.ShortestPath()
        path.requested_start = np.asarray(start_world, dtype=np.float32)
        path.requested_end = np.asarray(target_world, dtype=np.float32)
        if not self.pathfinder.find_path(path):
            return float("inf")
        distance = float(path.geodesic_distance)
        return distance if math.isfinite(distance) else float("inf")

    def _target_reached(
        self,
        *,
        agent: Any,
        target_world: np.ndarray,
        waypoint_radius_m: float,
    ) -> bool:
        position = np.asarray(agent.get_state().position, dtype=np.float32)
        return self._geodesic_distance(position, target_world) <= (
            float(waypoint_radius_m) + 1e-4
        )

    def _first_reachable_target(
        self,
        *,
        agent: Any,
        targets_world: np.ndarray,
        start_offset: int,
    ) -> int | None:
        position = np.asarray(agent.get_state().position, dtype=np.float32)
        for offset in range(int(start_offset), int(targets_world.shape[0])):
            if math.isfinite(
                self._geodesic_distance(position, targets_world[offset])
            ):
                return offset
        return None

    def _find_recovery_primitive(
        self,
        *,
        agent: Any,
        target_world: np.ndarray,
        waypoint_radius_m: float,
        max_actions: int,
    ) -> tuple[str, ...] | None:
        """Find one real Habitat primitive that escapes a greedy local minimum."""

        from habitat_sim.utils.common import quat_from_coeffs, quat_to_coeffs
        import habitat_sim

        if int(max_actions) < 1:
            return None

        initial = agent.get_state()
        initial_position = np.asarray(initial.position, dtype=np.float32).copy()
        initial_rotation = np.asarray(
            quat_to_coeffs(initial.rotation), dtype=np.float32
        ).copy()

        def restore_initial_state() -> None:
            state = habitat_sim.AgentState()
            state.position = initial_position.copy()
            state.rotation = quat_from_coeffs(initial_rotation.copy())
            agent.set_state(state)

        max_turns = max(1, int(math.floor(180.0 / self._turn_angle_deg)))
        candidates: list[tuple[str, ...]] = [("move_forward",)]
        for count in range(1, max_turns + 1):
            candidates.append(("turn_left",) * count + ("move_forward",))
            candidates.append(("turn_right",) * count + ("move_forward",))

        best: tuple[tuple[float, int, tuple[str, ...]], tuple[str, ...]] | None = None
        try:
            for actions in candidates:
                if len(actions) > int(max_actions):
                    continue
                restore_initial_state()
                before_forward = None
                for action in actions:
                    if action == "move_forward":
                        before_forward = np.asarray(
                            agent.get_state().position, dtype=np.float32
                        ).copy()
                    self._sim.step(action)
                after = np.asarray(agent.get_state().position, dtype=np.float32).copy()
                if before_forward is None:
                    continue
                moved_xy = float(np.linalg.norm((after - before_forward)[[0, 2]]))
                if moved_xy < 1e-4:
                    continue

                path = habitat_sim.ShortestPath()
                path.requested_start = after
                path.requested_end = np.asarray(target_world, dtype=np.float32)
                if not self.pathfinder.find_path(path) or not math.isfinite(
                    float(path.geodesic_distance)
                ):
                    continue

                successor_follower = self._make_greedy_follower(waypoint_radius_m)
                try:
                    successor_follower.next_action_along(target_world)
                except habitat_sim.errors.GreedyFollowerError:
                    continue

                rank = (float(path.geodesic_distance), len(actions), actions)
                if best is None or rank < best[0]:
                    best = (rank, actions)
        finally:
            restore_initial_state()
        return None if best is None else best[1]

    def navmesh_transition_diagnostics(
        self, points_world: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        points = np.asarray(points_world, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] == 0:
            raise ValueError(
                "points_world must have shape [N,3] with N>=1, "
                f"got {points.shape}"
            )
        # The first position is copied from the live Habitat agent and checked
        # separately by the shadow-start invariant.  Validate each subsequent
        # executed move using the same filter as Habitat's agent controls.
        horizontal_residuals = [0.0]
        vertical_residuals = [0.0]
        geodesic_distances = [0.0]
        for previous, point in zip(points[:-1], points[1:]):
            # Use the same motion filter as Habitat's agent controls.  On stairs
            # and polygon edges, is_navigable/snap_point can select an adjacent
            # polygon even though the executed transition is valid.
            filtered = np.asarray(
                self.pathfinder.try_step(previous, point), dtype=np.float32
            )
            if filtered.shape != (3,) or not np.all(np.isfinite(filtered)):
                horizontal_residuals.append(float("inf"))
                vertical_residuals.append(float("inf"))
            else:
                residual = filtered - point
                horizontal_residuals.append(
                    float(np.linalg.norm(residual[[0, 2]]))
                )
                vertical_residuals.append(float(abs(residual[1])))
            geodesic_distances.append(self._geodesic_distance(previous, point))
        return (
            np.asarray(horizontal_residuals, dtype=np.float32),
            np.asarray(vertical_residuals, dtype=np.float32),
            np.asarray(geodesic_distances, dtype=np.float32),
        )

    def rollout(
        self,
        *,
        start_position: Sequence[float],
        start_rotation_xyzw: Sequence[float],
        targets_world: np.ndarray,
        target_indices: Sequence[int],
        target_path_length_m: float = 1.5,
        waypoint_radius_m: float = 0.5,
        max_steps: int = 128,
    ) -> ReplayTeacherRollout:
        from habitat_sim.utils.common import quat_from_coeffs, quat_to_coeffs
        import habitat_sim

        targets = np.asarray(targets_world, dtype=np.float32)
        if targets.ndim != 2 or targets.shape[1] != 3:
            raise ValueError(f"targets_world must have shape [N,3], got {targets.shape}")
        target_indices = tuple(int(value) for value in target_indices)
        if len(target_indices) != targets.shape[0]:
            raise ValueError("target_indices must align with targets_world")

        agent = self._sim.get_agent(0)
        state = habitat_sim.AgentState()
        state.position = np.asarray(start_position, dtype=np.float32).reshape(3)
        state.rotation = quat_from_coeffs(
            np.asarray(start_rotation_xyzw, dtype=np.float32).reshape(4)
        )
        agent.set_state(state)

        follower = self._make_greedy_follower(waypoint_radius_m)

        initial = agent.get_state()
        positions = [np.asarray(initial.position, dtype=np.float32).copy()]
        rotations = [
            np.asarray(quat_to_coeffs(initial.rotation), dtype=np.float32).copy()
        ]
        actions: list[str] = []
        action_ids: list[int] = []
        executed_targets: list[int] = []
        collisions: list[bool] = []
        traveled = 0.0
        target_offset = 0
        stop_reason = "targets_exhausted"
        recovery_actions: list[str] = []
        reset_follower = False

        if targets.shape[0] == 0:
            positions_array = np.stack(positions).astype(np.float32)
            rotations_array = np.stack(rotations).astype(np.float32)
            return ReplayTeacherRollout(
                positions_world=positions_array,
                rotations_world_xyzw=rotations_array,
                poses_model_local=np.zeros((1, 4), dtype=np.float32),
                actions=(),
                action_ids=(),
                target_indices=(),
                collisions=(),
                traveled_xy_m=0.0,
                stop_reason=stop_reason,
            )

        while target_offset < targets.shape[0] and len(actions) < int(max_steps):
            if recovery_actions:
                action = recovery_actions.pop(0)
            else:
                if reset_follower:
                    follower = self._make_greedy_follower(waypoint_radius_m)
                    reset_follower = False
                try:
                    action = follower.next_action_along(targets[target_offset])
                except habitat_sim.errors.GreedyFollowerError:
                    primitive = self._find_recovery_primitive(
                        agent=agent,
                        target_world=targets[target_offset],
                        waypoint_radius_m=waypoint_radius_m,
                        max_actions=int(max_steps) - len(actions),
                    )
                    if primitive is None:
                        reachable = self._first_reachable_target(
                            agent=agent,
                            targets_world=targets,
                            start_offset=target_offset + 1,
                        )
                        if reachable is None:
                            stop_reason = "target_unreachable"
                            break
                        target_offset = reachable
                        follower = self._make_greedy_follower(waypoint_radius_m)
                        continue
                    recovery_actions.extend(primitive)
                    reset_follower = True
                    action = recovery_actions.pop(0)
            if action is None or str(action).lower() == "stop":
                if self._target_reached(
                    agent=agent,
                    target_world=targets[target_offset],
                    waypoint_radius_m=waypoint_radius_m,
                ):
                    target_offset += 1
                    follower = self._make_greedy_follower(waypoint_radius_m)
                    continue
                primitive = self._find_recovery_primitive(
                    agent=agent,
                    target_world=targets[target_offset],
                    waypoint_radius_m=waypoint_radius_m,
                    max_actions=int(max_steps) - len(actions),
                )
                if primitive is not None:
                    recovery_actions.extend(primitive)
                    reset_follower = True
                    action = recovery_actions.pop(0)
                else:
                    reachable = self._first_reachable_target(
                        agent=agent,
                        targets_world=targets,
                        start_offset=target_offset + 1,
                    )
                    if reachable is None:
                        stop_reason = "target_unreachable"
                        break
                    target_offset = reachable
                    follower = self._make_greedy_follower(waypoint_radius_m)
                    continue
            action_name = str(action)
            if action_name not in ACTION_TO_ID:
                stop_reason = f"unsupported_action:{action_name}"
                break

            before = np.asarray(agent.get_state().position, dtype=np.float32).copy()
            self._sim.step(action_name)
            after_state = agent.get_state()
            after = np.asarray(after_state.position, dtype=np.float32).copy()
            moved = float(np.linalg.norm((after - before)[[0, 2]]))
            traveled += moved

            positions.append(after)
            rotations.append(
                np.asarray(quat_to_coeffs(after_state.rotation), dtype=np.float32).copy()
            )
            actions.append(action_name)
            action_ids.append(ACTION_TO_ID[action_name])
            executed_targets.append(target_indices[target_offset])
            collisions.append(bool(action_name == "move_forward" and moved < 1e-4))
            if traveled + 1e-6 >= float(target_path_length_m):
                stop_reason = "target_path_length"
                break
        else:
            if len(actions) >= int(max_steps):
                stop_reason = "max_steps"

        positions_array = np.stack(positions).astype(np.float32)
        rotations_array = np.stack(rotations).astype(np.float32)
        poses_model = habitat_world_poses_to_model(
            positions_array,
            rotations_array,
            origin_position=positions_array[0],
            origin_rotation_xyzw=rotations_array[0],
        )
        return ReplayTeacherRollout(
            positions_world=positions_array,
            rotations_world_xyzw=rotations_array,
            poses_model_local=poses_model,
            actions=tuple(actions),
            action_ids=tuple(action_ids),
            target_indices=tuple(executed_targets),
            collisions=tuple(collisions),
            traveled_xy_m=float(traveled),
            stop_reason=stop_reason,
        )


def _reference_targets(
    reference_world: np.ndarray,
    goal_world: np.ndarray,
    anchor: int,
) -> tuple[np.ndarray, tuple[int, ...]]:
    """Build the remaining reference targets followed by the official goal."""

    reference = np.asarray(reference_world, dtype=np.float32)
    goal = np.asarray(goal_world, dtype=np.float32).reshape(3)
    targets = [point.copy() for point in reference[int(anchor) + 1 :]]
    indices = list(range(int(anchor) + 1, reference.shape[0]))
    if not targets or float(np.linalg.norm(targets[-1] - goal)) > 1e-4:
        targets.append(goal.copy())
        indices.append(reference.shape[0])
    return np.asarray(targets, dtype=np.float32).reshape(-1, 3), tuple(indices)


class ReplayTeacherSession:
    """Reuse one isolated, sensor-free shadow simulator within a Habitat worker."""

    def __init__(
        self,
        *,
        gpu_device_id: int,
        target_path_length_m: float = 1.5,
        waypoint_radius_m: float = 0.5,
        max_steps: int = 128,
    ) -> None:
        self.gpu_device_id = int(gpu_device_id)
        self.target_path_length_m = float(target_path_length_m)
        self.waypoint_radius_m = float(waypoint_radius_m)
        self.max_steps = int(max_steps)
        self._scene_path: Path | None = None
        self._simulator: ReplayTeacherSimulator | None = None

    def close(self) -> None:
        if self._simulator is not None:
            self._simulator.close()
        self._simulator = None
        self._scene_path = None

    def _simulator_for_scene(self, scene_path: str | Path) -> ReplayTeacherSimulator:
        resolved = Path(scene_path).resolve()
        if not resolved.is_file():
            raise FileNotFoundError(resolved)
        if self._simulator is None or resolved != self._scene_path:
            self.close()
            self._simulator = ReplayTeacherSimulator(
                resolved,
                gpu_device_id=self.gpu_device_id,
            )
            self._scene_path = resolved
        return self._simulator

    def rollout(
        self,
        *,
        scene_path: str | Path,
        episode_start_position: Sequence[float],
        episode_start_rotation_xyzw: Sequence[float],
        reference_path_world: np.ndarray,
        goal_world: Sequence[float],
        student_position_world: Sequence[float],
        student_rotation_world_xyzw: Sequence[float],
        progress_index: int | None,
    ) -> dict[str, Any]:
        """Execute one expert chunk from the student's exact Habitat state."""

        reference = np.asarray(reference_path_world, dtype=np.float32)
        if reference.ndim != 2 or reference.shape[0] < 2 or reference.shape[1] != 3:
            raise ValueError(
                "reference_path_world must have shape [N,3] with N>=2, "
                f"got {reference.shape}"
            )
        student_position = np.asarray(student_position_world, dtype=np.float32).reshape(3)
        student_rotation = np.asarray(
            student_rotation_world_xyzw, dtype=np.float32
        ).reshape(4)
        if not np.all(np.isfinite(reference)) or not np.all(np.isfinite(student_position)):
            raise ValueError("shadow teacher inputs must contain finite positions")

        reference_xy = episode_reference_model_xy(
            reference,
            episode_start_position=episode_start_position,
            episode_start_rotation_xyzw=episode_start_rotation_xyzw,
        )
        student_episode_pose = habitat_world_poses_to_model(
            student_position.reshape(1, 3),
            student_rotation.reshape(1, 4),
            origin_position=episode_start_position,
            origin_rotation_xyzw=episode_start_rotation_xyzw,
        )[0]
        nearest, anchor = select_reference_anchor(
            student_episode_pose[:2], reference_xy, progress_index
        )
        goal = np.asarray(goal_world, dtype=np.float32).reshape(3)
        targets, target_indices = _reference_targets(reference, goal, anchor)

        started = time.perf_counter()
        simulator = self._simulator_for_scene(scene_path)
        rollout = simulator.rollout(
            start_position=student_position,
            start_rotation_xyzw=student_rotation,
            targets_world=targets,
            target_indices=target_indices,
            target_path_length_m=self.target_path_length_m,
            waypoint_radius_m=self.waypoint_radius_m,
            max_steps=self.max_steps,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        goal_model = habitat_world_poses_to_model(
            goal.reshape(1, 3),
            student_rotation.reshape(1, 4),
            origin_position=student_position,
            origin_rotation_xyzw=student_rotation,
        )[0]
        (
            navmesh_horizontal_residuals,
            navmesh_vertical_residuals,
            navmesh_geodesic_distances,
        ) = simulator.navmesh_transition_diagnostics(rollout.positions_world)

        return {
            "schema": REPLAY_TEACHER_SCHEMA,
            "scene_key": normalize_scene_key(scene_path),
            "progress_index": int(anchor),
            "nearest_reference_index": int(nearest),
            "target_reference_indices": [int(value) for value in target_indices],
            "start_position_world": student_position.astype(float).tolist(),
            "start_rotation_world_xyzw": student_rotation.astype(float).tolist(),
            "goal_model_local": goal_model.astype(float).tolist(),
            "positions_world": rollout.positions_world.astype(float).tolist(),
            "rotations_world_xyzw": rollout.rotations_world_xyzw.astype(float).tolist(),
            "poses_model_local": rollout.poses_model_local.astype(float).tolist(),
            "actions": list(rollout.actions),
            "action_ids": [int(value) for value in rollout.action_ids],
            "collisions": [bool(value) for value in rollout.collisions],
            "navmesh_horizontal_residuals_m": navmesh_horizontal_residuals.astype(float).tolist(),
            "navmesh_vertical_residuals_m": navmesh_vertical_residuals.astype(float).tolist(),
            "navmesh_geodesic_distances_m": navmesh_geodesic_distances.astype(float).tolist(),
            "traveled_xy_m": float(rollout.traveled_xy_m),
            "stop_reason": str(rollout.stop_reason),
            "rollout_ms": float(elapsed_ms),
            # Filled by the Habitat caller after the shadow rollout.
            "main_pose_position_error_m": None,
            "main_pose_rotation_error_deg": None,
            "shadow_start_position_error_m": float(
                np.linalg.norm(rollout.positions_world[0] - student_position)
            ),
            "shadow_start_rotation_error_deg": quaternion_angle_error_deg(
                rollout.rotations_world_xyzw[0], student_rotation
            ),
        }


_REPLAY_TEACHER_FIELDS = frozenset(
    {
        "schema",
        "scene_key",
        "progress_index",
        "nearest_reference_index",
        "target_reference_indices",
        "start_position_world",
        "start_rotation_world_xyzw",
        "goal_model_local",
        "positions_world",
        "rotations_world_xyzw",
        "poses_model_local",
        "actions",
        "action_ids",
        "collisions",
        "navmesh_horizontal_residuals_m",
        "navmesh_vertical_residuals_m",
        "navmesh_geodesic_distances_m",
        "traveled_xy_m",
        "stop_reason",
        "rollout_ms",
        "main_pose_position_error_m",
        "main_pose_rotation_error_deg",
        "shadow_start_position_error_m",
        "shadow_start_rotation_error_deg",
    }
)


def canonicalize_replay_teacher_payload(
    payload: Any,
    *,
    action_horizon: int,
    target_path_length_m: float,
    decel_zone_m: float,
    expected_progress_index: int | None = None,
) -> tuple[np.ndarray, list[int]]:
    """Strictly validate an online shadow rollout and emit its canonical h16."""

    if not isinstance(payload, dict):
        raise ValueError("Habitat replay teacher payload is required")
    if set(payload) != _REPLAY_TEACHER_FIELDS:
        raise ValueError(
            "Habitat replay teacher payload fields differ: "
            f"missing={sorted(_REPLAY_TEACHER_FIELDS - set(payload))} "
            f"unknown={sorted(set(payload) - _REPLAY_TEACHER_FIELDS)}"
        )
    if payload["schema"] != REPLAY_TEACHER_SCHEMA:
        raise ValueError("unsupported Habitat replay teacher payload schema")
    if expected_progress_index is not None and int(payload["progress_index"]) != int(
        expected_progress_index
    ):
        raise ValueError(
            "shadow/client reference progress disagrees with collector: "
            f"payload={payload['progress_index']} collector={expected_progress_index}"
        )

    poses = np.asarray(payload["poses_model_local"], dtype=np.float64)
    positions = np.asarray(payload["positions_world"], dtype=np.float64)
    rotations = np.asarray(payload["rotations_world_xyzw"], dtype=np.float64)
    goal = np.asarray(payload["goal_model_local"], dtype=np.float64).reshape(-1)
    horizontal_residuals = np.asarray(
        payload["navmesh_horizontal_residuals_m"], dtype=np.float64
    ).reshape(-1)
    vertical_residuals = np.asarray(
        payload["navmesh_vertical_residuals_m"], dtype=np.float64
    ).reshape(-1)
    geodesic_distances = np.asarray(
        payload["navmesh_geodesic_distances_m"], dtype=np.float64
    ).reshape(-1)
    action_ids = [int(value) for value in payload["action_ids"]]
    actions = [str(value) for value in payload["actions"]]
    collisions = [bool(value) for value in payload["collisions"]]

    stop_reason = str(payload["stop_reason"])
    if stop_reason.startswith("unsupported_action"):
        raise ValueError(f"shadow teacher rollout failed: {stop_reason}")
    if stop_reason not in {
        "targets_exhausted",
        "target_path_length",
        "target_unreachable",
        "max_steps",
    }:
        raise ValueError(f"unknown shadow teacher stop reason: {stop_reason}")
    if poses.ndim != 2 or poses.shape[1] != 4:
        raise ValueError(f"shadow poses_model_local must have shape [N,4], got {poses.shape}")
    if positions.shape != (poses.shape[0], 3) or rotations.shape != (poses.shape[0], 4):
        raise ValueError("shadow world poses must align with poses_model_local")
    for name, values in (
        ("horizontal residuals", horizontal_residuals),
        ("vertical residuals", vertical_residuals),
        ("geodesic distances", geodesic_distances),
    ):
        if values.shape != (poses.shape[0],):
            raise ValueError(
                f"shadow navmesh {name} must align with poses_model_local"
            )
    if len(action_ids) != poses.shape[0] - 1 or len(actions) != len(action_ids):
        raise ValueError("shadow primitive actions must align with pose transitions")
    if len(collisions) != len(action_ids):
        raise ValueError("shadow collision flags must align with primitive actions")
    if any(ACTION_TO_ID.get(name) != action_id for name, action_id in zip(actions, action_ids)):
        raise ValueError("shadow primitive action names and ids disagree")
    if goal.shape != (4,) or not all(
        np.all(np.isfinite(array))
        for array in (
            poses,
            positions,
            rotations,
            goal,
        )
    ):
        raise ValueError("shadow teacher payload must contain finite pose values")
    traveled_xy_m = float(payload["traveled_xy_m"])
    if not math.isfinite(traveled_xy_m):
        raise ValueError("shadow teacher traveled_xy_m must be finite")
    for field, tolerance in (
        ("main_pose_position_error_m", 1e-6),
        ("main_pose_rotation_error_deg", 1e-5),
        ("shadow_start_position_error_m", 1e-6),
        ("shadow_start_rotation_error_deg", 1e-5),
    ):
        value = float(payload[field])
        if not math.isfinite(value) or value > tolerance:
            raise ValueError(f"invalid shadow isolation invariant {field}={value}")
    if not np.all(np.isfinite(horizontal_residuals)) or not np.all(
        np.isfinite(vertical_residuals)
    ):
        raise ReplayTeacherUnavailableError("navmesh_motion_filter_unavailable")
    if not np.all(np.isfinite(geodesic_distances)):
        raise ReplayTeacherUnavailableError("navmesh_path_unreachable")
    if float(np.linalg.norm(poses[0, :3])) > 1e-4 or abs(float(poses[0, 3])) > 1e-3:
        raise ValueError("shadow teacher rollout does not start at the local origin")
    if float(np.max(horizontal_residuals)) > 1e-3:
        raise ReplayTeacherUnavailableError(
            "navmesh_horizontal_residual:"
            f"{float(np.max(horizontal_residuals)):.6f}"
        )
    segment_distances = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    continuity_limits = np.maximum(0.5, 2.0 * segment_distances + 0.05)
    if np.any(geodesic_distances[1:] > continuity_limits):
        worst = float(np.max(geodesic_distances[1:] - continuity_limits))
        raise ReplayTeacherUnavailableError(
            f"navmesh_path_discontinuity:{worst:.6f}"
        )
    if stop_reason == "max_steps":
        raise ReplayTeacherUnavailableError("budget_exhausted:max_steps")
    if stop_reason == "target_unreachable":
        raise ReplayTeacherUnavailableError(stop_reason)
    if not action_ids or traveled_xy_m <= 0.0:
        raise ReplayTeacherUnavailableError(
            f"no_executable_path:{stop_reason}"
        )

    from enactive.data.trajectory.sharded.transforms.pose import (
        CanonicalSpatialTrajectoryTransform,
    )

    transform = CanonicalSpatialTrajectoryTransform(
        action_key="action",
        past_action_key=None,
        action_horizon=int(action_horizon),
        target_path_length_m=float(target_path_length_m),
        decel_zone_m=float(decel_zone_m),
    )
    transform.set_metadata({"trajectory_representation": "step_delta"})
    sample = {
        "action": poses,
        "state": np.zeros((1, 4), dtype=np.float64),
        "goal_state": goal.reshape(1, 4),
    }
    chunk = np.asarray(transform(sample)["action"], dtype=np.float32)
    if chunk.shape != (int(action_horizon), 4) or not np.all(np.isfinite(chunk)):
        raise ValueError(f"canonical shadow teacher chunk has invalid shape {chunk.shape}")
    return chunk, action_ids


def replay_student_action_disagrees(
    student_chunk: np.ndarray | None,
    teacher_chunk: np.ndarray,
    teacher_actions: Sequence[int],
) -> bool:
    """Compare Habitat H1 motion and H8 direction for step-delta collection.

    Zero-displacement H8 uses final heading, matching the offline handoff audit.
    STOP remains owned by the collector's existing escort/goal logic.
    """
    if student_chunk is None or not teacher_actions or teacher_actions[0] not in (1, 2, 3):
        return False
    student = np.asarray(student_chunk, dtype=np.float64)
    teacher = np.asarray(teacher_chunk, dtype=np.float64)
    for chunk in (student, teacher):
        if chunk.ndim != 2 or chunk.shape[0] < 8 or chunk.shape[1] != 4:
            return False
        if not np.isfinite(chunk[:8]).all():
            return False
    origin = np.zeros(4, dtype=np.float64)
    # Habitat receives one delta in single_step_student mode. Include origin,
    # use explicit degrees, and retain the client's empty-plan FORWARD behavior.
    first_path = np.vstack([origin, relative_action_to_trajectory(origin, student[:1])])
    actions = trajectory_to_discrete_actions_close_to_goal(
        first_path, max_actions=1, yaw_unit="degree", positive_yaw_action=2,
        final_yaw_alignment_distance_m=0.25,
    )
    first_action = actions[0] if actions else 1
    if first_action == teacher_actions[0]:
        return False

    def bearing(chunk: np.ndarray) -> float:
        endpoint = relative_action_to_trajectory(origin, chunk[:8])[-1]
        if np.linalg.norm(endpoint[:2]) <= 1e-6:
            return float(endpoint[3])
        return math.degrees(math.atan2(float(endpoint[1]), float(endpoint[0])))

    angle_error = (bearing(student) - bearing(teacher) + 180.0) % 360.0 - 180.0
    return abs(angle_error) > 30.0
