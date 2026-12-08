from __future__ import annotations

import os
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from types import ModuleType

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from enactive.data.dagger.replay_teacher import (
    ReplayTeacherSimulator,
    ReplayTeacherUnavailableError,
    canonicalize_replay_teacher_payload,
    episode_reference_model_xy,
    select_reference_anchor,
)


class _Pathfinder:
    def __init__(self, *, try_step_offset: list[float]) -> None:
        self.try_step_offset = np.asarray(try_step_offset, dtype=np.float32)

    def try_step(self, start: np.ndarray, end: np.ndarray) -> np.ndarray:
        return np.asarray(end, dtype=np.float32) + self.try_step_offset


def _simulator_with_pathfinder(pathfinder: _Pathfinder) -> ReplayTeacherSimulator:
    simulator = object.__new__(ReplayTeacherSimulator)
    simulator._sim = SimpleNamespace(pathfinder=pathfinder)
    return simulator


def _install_fake_habitat(monkeypatch):
    habitat_sim = ModuleType("habitat_sim")
    common = ModuleType("habitat_sim.utils.common")
    utils = ModuleType("habitat_sim.utils")

    class AgentState:
        def __init__(self) -> None:
            self.position = np.zeros(3, dtype=np.float32)
            self.rotation = np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

    class GreedyFollowerError(RuntimeError):
        pass

    common.quat_from_coeffs = lambda value: np.asarray(value, dtype=np.float32)
    common.quat_to_coeffs = lambda value: np.asarray(value, dtype=np.float32)
    habitat_sim.AgentState = AgentState
    habitat_sim.errors = SimpleNamespace(GreedyFollowerError=GreedyFollowerError)
    monkeypatch.setitem(sys.modules, "habitat_sim", habitat_sim)
    monkeypatch.setitem(sys.modules, "habitat_sim.utils", utils)
    monkeypatch.setitem(sys.modules, "habitat_sim.utils.common", common)
    return habitat_sim


class _FakeAgent:
    def __init__(self) -> None:
        self.state = SimpleNamespace(
            position=np.zeros(3, dtype=np.float32),
            rotation=np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        )

    def set_state(self, state) -> None:
        self.state = SimpleNamespace(
            position=np.asarray(state.position, dtype=np.float32).copy(),
            rotation=np.asarray(state.rotation, dtype=np.float32).copy(),
        )

    def get_state(self):
        return self.state


class _FakeSim:
    def __init__(self) -> None:
        self.agent = _FakeAgent()
        self.pathfinder = SimpleNamespace()

    def get_agent(self, index: int) -> _FakeAgent:
        assert index == 0
        return self.agent

    def step(self, action: str) -> None:
        if action == "move_forward":
            self.agent.state.position[2] -= 0.25


def test_navmesh_transition_accepts_pose_unchanged_by_motion_filter() -> None:
    simulator = _simulator_with_pathfinder(
        _Pathfinder(try_step_offset=[0.0, 0.0, 0.0])
    )

    simulator._geodesic_distance = lambda start, end: float(  # type: ignore[method-assign]
        np.linalg.norm(np.asarray(end) - np.asarray(start))
    )
    horizontal, vertical, geodesic = simulator.navmesh_transition_diagnostics(
        np.asarray([[1.0, 2.0, 3.0], [1.0, 1.9, 2.75]])
    )

    np.testing.assert_array_equal(horizontal, np.asarray([0.0, 0.0], dtype=np.float32))
    np.testing.assert_array_equal(vertical, np.asarray([0.0, 0.0], dtype=np.float32))
    assert geodesic[1] > 0.0


def test_navmesh_transition_preserves_horizontal_residual() -> None:
    simulator = _simulator_with_pathfinder(
        _Pathfinder(try_step_offset=[0.01, 0.0, 0.0])
    )

    simulator._geodesic_distance = lambda start, end: float(  # type: ignore[method-assign]
        np.linalg.norm(np.asarray(end) - np.asarray(start))
    )
    horizontal, vertical, _ = simulator.navmesh_transition_diagnostics(
        np.asarray([[1.0, 2.0, 3.0], [1.25, 2.0, 3.0]])
    )

    np.testing.assert_allclose(
        horizontal, np.asarray([0.0, 0.01], dtype=np.float32), atol=1e-7
    )
    np.testing.assert_array_equal(vertical, np.asarray([0.0, 0.0], dtype=np.float32))


@pytest.mark.parametrize("follower_action", [None, "stop"])
@pytest.mark.parametrize(
    ("target_reached", "expected_reason"),
    [(True, "targets_exhausted"), (False, "target_unreachable")],
)
def test_follower_stop_advances_only_after_independent_reached_check(
    monkeypatch,
    follower_action: str | None,
    target_reached: bool,
    expected_reason: str,
) -> None:
    _install_fake_habitat(monkeypatch)
    simulator = object.__new__(ReplayTeacherSimulator)
    simulator._sim = _FakeSim()
    simulator._turn_angle_deg = 15.0
    follower = SimpleNamespace(next_action_along=lambda target: follower_action)
    simulator._make_greedy_follower = lambda radius: follower
    simulator._target_reached = lambda **kwargs: target_reached
    simulator._find_recovery_primitive = lambda **kwargs: None
    simulator._first_reachable_target = lambda **kwargs: None

    rollout = simulator.rollout(
        start_position=[0.0, 0.0, 0.0],
        start_rotation_xyzw=[0.0, 0.0, 0.0, 1.0],
        targets_world=np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32),
        target_indices=[7],
    )

    assert rollout.stop_reason == expected_reason
    assert rollout.actions == ()


def test_reachable_waypoint_search_is_monotonic_and_cannot_skip_official_goal() -> None:
    simulator = object.__new__(ReplayTeacherSimulator)
    agent = _FakeAgent()
    distances = {1.0: float("inf"), 2.0: 2.0, 3.0: float("inf")}
    simulator._geodesic_distance = lambda start, target: distances[float(target[0])]
    targets = np.asarray(
        [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
        dtype=np.float32,
    )

    assert simulator._first_reachable_target(
        agent=agent,
        targets_world=targets,
        start_offset=0,
    ) == 1
    assert simulator._first_reachable_target(
        agent=agent,
        targets_world=targets,
        start_offset=2,
    ) is None


_EPISODE_9407_SCENE = Path(
    "/jfs/datasets/glx/Enactive/navigation/datasets/eval/habitat/mp3d/"
    "SN83YJsR3w2/SN83YJsR3w2.glb"
)


@pytest.mark.skipif(
    not os.access(_EPISODE_9407_SCENE, os.R_OK) or not _EPISODE_9407_SCENE.is_file() or importlib.util.find_spec("habitat_sim") is None,
    reason="MP3D regression scene or Habitat-Sim is unavailable",
)
def test_replay_teacher_recovers_from_episode_9407_greedy_local_minimum() -> None:
    simulator = ReplayTeacherSimulator(_EPISODE_9407_SCENE)
    try:
        rollout = simulator.rollout(
            start_position=[-0.53174257, 0.09144998, 3.52018332],
            start_rotation_xyzw=[0.0, 0.70710675, 0.0, -0.70710681],
            targets_world=np.asarray(
                [
                    [-2.86332011, 0.09144998, 1.41367996],
                    [-1.75670004, 0.09144998, -2.37687993],
                    [-1.51757002, 0.09144998, -4.26204014],
                    [-1.53950000, 0.09144998, -6.07350016],
                    [0.48728299, 0.26322919, -6.67047977],
                    [2.12289000, 0.99666160, -6.64429998],
                ],
                dtype=np.float32,
            ),
            target_indices=[1, 2, 3, 4, 5, 6],
        )

        assert rollout.stop_reason == "target_path_length"
        assert rollout.traveled_xy_m == pytest.approx(1.5, abs=1e-5)
        assert len(rollout.actions) > 17
        assert rollout.actions[-1] == "move_forward"
        horizontal, _, geodesic = simulator.navmesh_transition_diagnostics(
            rollout.positions_world
        )
        assert float(horizontal.max()) <= 1e-3
        assert np.all(np.isfinite(geodesic))
    finally:
        simulator.close()


def test_reference_anchor_never_moves_behind_saved_progress() -> None:
    reference = np.asarray([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])

    nearest, anchor = select_reference_anchor([0.1, 0.0], reference, progress_index=2)

    assert nearest == 0
    assert anchor == 2


def test_reference_and_local_world_position_conversions_agree() -> None:
    episode_start = np.asarray([4.0, 1.25, -7.0])
    episode_rotation = Rotation.from_euler("y", -35.0, degrees=True).as_quat()
    model_positions = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.2, 0.0], [2.0, -0.4, 0.0]])

    local_habitat = np.column_stack(
        [-model_positions[:, 1], model_positions[:, 2], -model_positions[:, 0]]
    )
    world = episode_start + Rotation.from_quat(episode_rotation).apply(local_habitat)
    converted = episode_reference_model_xy(
        world,
        episode_start_position=episode_start,
        episode_start_rotation_xyzw=episode_rotation,
    )

    np.testing.assert_allclose(converted, model_positions[:, :2], atol=1e-5)


def _valid_payload() -> dict[str, object]:
    return {
        "schema": "habitat_replay_teacher_v1",
        "scene_key": "test-scene",
        "progress_index": 2,
        "nearest_reference_index": 1,
        "target_reference_indices": [3],
        "start_position_world": [0.0, 0.0, 0.0],
        "start_rotation_world_xyzw": [0.0, 0.0, 0.0, 1.0],
        "goal_model_local": [1.5, 0.0, 0.0, 0.0],
        "positions_world": [[0.0, 0.0, 0.0], [0.0, 0.0, -0.25]],
        "rotations_world_xyzw": [
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        "poses_model_local": [[0.0, 0.0, 0.0, 0.0], [0.25, 0.0, 0.0, 0.0]],
        "actions": ["move_forward"],
        "action_ids": [1],
        "collisions": [False],
        "navmesh_horizontal_residuals_m": [0.0, 0.0],
        "navmesh_vertical_residuals_m": [0.0, 0.0],
        "navmesh_geodesic_distances_m": [0.0, 0.25],
        "traveled_xy_m": 0.25,
        "stop_reason": "targets_exhausted",
        "rollout_ms": 1.0,
        "main_pose_position_error_m": 0.0,
        "main_pose_rotation_error_deg": 0.0,
        "shadow_start_position_error_m": 0.0,
        "shadow_start_rotation_error_deg": 0.0,
    }


def test_replay_teacher_payload_produces_canonical_training_chunk() -> None:
    chunk, action_ids = canonicalize_replay_teacher_payload(
        _valid_payload(),
        action_horizon=16,
        target_path_length_m=1.5,
        decel_zone_m=1.5,
        expected_progress_index=2,
    )

    assert chunk.shape == (16, 4)
    assert np.all(np.isfinite(chunk))
    assert action_ids == [1]


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("main_pose_position_error_m", 0.01, "shadow isolation invariant"),
        (
            "navmesh_horizontal_residuals_m",
            [0.0, 0.01],
            "navmesh_horizontal_residual",
        ),
    ],
)
def test_replay_teacher_payload_fails_closed_on_invalid_rollout(
    field: str,
    value: object,
    message: str,
) -> None:
    payload = _valid_payload()
    payload[field] = value

    with pytest.raises(ValueError, match=message):
        canonicalize_replay_teacher_payload(
            payload,
            action_horizon=16,
            target_path_length_m=1.5,
            decel_zone_m=1.5,
            expected_progress_index=2,
        )


def test_replay_teacher_payload_rejects_progress_disagreement() -> None:
    with pytest.raises(ValueError, match="progress disagrees"):
        canonicalize_replay_teacher_payload(
            _valid_payload(),
            action_horizon=16,
            target_path_length_m=1.5,
            decel_zone_m=1.5,
            expected_progress_index=3,
        )


def test_replay_teacher_single_pose_is_typed_teacher_unavailable() -> None:
    payload = _valid_payload()
    payload.update(
        {
            "positions_world": [[0.0, 0.0, 0.0]],
            "rotations_world_xyzw": [[0.0, 0.0, 0.0, 1.0]],
            "poses_model_local": [[0.0, 0.0, 0.0, 0.0]],
            "actions": [],
            "action_ids": [],
            "collisions": [],
            "navmesh_horizontal_residuals_m": [0.0],
            "navmesh_vertical_residuals_m": [0.0],
            "navmesh_geodesic_distances_m": [0.0],
            "traveled_xy_m": 0.0,
            "stop_reason": "target_unreachable",
        }
    )

    with pytest.raises(ReplayTeacherUnavailableError, match="target_unreachable"):
        canonicalize_replay_teacher_payload(
            payload,
            action_horizon=16,
            target_path_length_m=1.5,
            decel_zone_m=1.5,
            expected_progress_index=2,
        )


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        (
            "navmesh_horizontal_residuals_m",
            [0.0, float("inf")],
            "navmesh_motion_filter_unavailable",
        ),
        (
            "navmesh_vertical_residuals_m",
            [0.0, float("nan")],
            "navmesh_motion_filter_unavailable",
        ),
        (
            "navmesh_geodesic_distances_m",
            [0.0, float("inf")],
            "navmesh_path_unreachable",
        ),
    ],
)
def test_nonfinite_navmesh_diagnostics_are_typed_teacher_unavailable(
    field: str,
    value: object,
    reason: str,
) -> None:
    payload = _valid_payload()
    payload[field] = value

    with pytest.raises(ReplayTeacherUnavailableError, match=reason):
        canonicalize_replay_teacher_payload(
            payload,
            action_horizon=16,
            target_path_length_m=1.5,
            decel_zone_m=1.5,
            expected_progress_index=2,
        )


def test_nonfinite_pose_remains_a_hard_protocol_failure() -> None:
    payload = _valid_payload()
    payload["poses_model_local"] = [
        [0.0, 0.0, 0.0, 0.0],
        [float("nan"), 0.0, 0.0, 0.0],
    ]

    with pytest.raises(ValueError, match="finite pose values") as exc_info:
        canonicalize_replay_teacher_payload(
            payload,
            action_horizon=16,
            target_path_length_m=1.5,
            decel_zone_m=1.5,
            expected_progress_index=2,
        )

    assert type(exc_info.value) is ValueError


def test_replay_teacher_budget_exhaustion_is_typed_unavailable() -> None:
    payload = _valid_payload()
    payload["stop_reason"] = "max_steps"

    with pytest.raises(
        ReplayTeacherUnavailableError,
        match="budget_exhausted:max_steps",
    ):
        canonicalize_replay_teacher_payload(
            payload,
            action_horizon=16,
            target_path_length_m=1.5,
            decel_zone_m=1.5,
            expected_progress_index=2,
        )


def test_single_pose_unsupported_action_remains_a_hard_failure() -> None:
    payload = _valid_payload()
    payload.update(
        {
            "positions_world": [[0.0, 0.0, 0.0]],
            "rotations_world_xyzw": [[0.0, 0.0, 0.0, 1.0]],
            "poses_model_local": [[0.0, 0.0, 0.0, 0.0]],
            "actions": [],
            "action_ids": [],
            "collisions": [],
            "navmesh_horizontal_residuals_m": [0.0],
            "navmesh_vertical_residuals_m": [0.0],
            "navmesh_geodesic_distances_m": [0.0],
            "traveled_xy_m": 0.0,
            "stop_reason": "unsupported_action:teleport",
        }
    )

    with pytest.raises(ValueError, match="unsupported_action") as exc_info:
        canonicalize_replay_teacher_payload(
            payload,
            action_horizon=16,
            target_path_length_m=1.5,
            decel_zone_m=1.5,
            expected_progress_index=2,
        )

    assert type(exc_info.value) is ValueError


def test_single_pose_alignment_error_remains_a_hard_failure() -> None:
    payload = _valid_payload()
    payload.update(
        {
            "poses_model_local": [[0.0, 0.0, 0.0, 0.0]],
            "actions": [],
            "action_ids": [],
            "collisions": [],
            "navmesh_horizontal_residuals_m": [0.0],
            "navmesh_vertical_residuals_m": [0.0],
            "navmesh_geodesic_distances_m": [0.0],
            "traveled_xy_m": 0.0,
            "stop_reason": "target_unreachable",
        }
    )

    with pytest.raises(ValueError, match="world poses must align") as exc_info:
        canonicalize_replay_teacher_payload(
            payload,
            action_horizon=16,
            target_path_length_m=1.5,
            decel_zone_m=1.5,
            expected_progress_index=2,
        )

    assert type(exc_info.value) is ValueError


def test_navmesh_continuity_accepts_vertical_stair_motion() -> None:
    payload = _valid_payload()
    payload["positions_world"] = [[0.0, 0.0, 0.0], [0.0, 0.24, -0.25]]
    payload["navmesh_vertical_residuals_m"] = [0.0, 0.24]
    payload["navmesh_geodesic_distances_m"] = [0.0, 0.36]

    chunk, _ = canonicalize_replay_teacher_payload(
        payload,
        action_horizon=16,
        target_path_length_m=1.5,
        decel_zone_m=1.5,
        expected_progress_index=2,
    )

    assert chunk.shape == (16, 4)


def test_navmesh_continuity_rejects_nearby_cross_layer_path() -> None:
    payload = _valid_payload()
    payload["positions_world"] = [[0.0, 0.0, 0.0], [0.0, 0.10, -0.05]]
    payload["navmesh_geodesic_distances_m"] = [0.0, 3.0]

    with pytest.raises(
        ReplayTeacherUnavailableError,
        match="navmesh_path_discontinuity",
    ):
        canonicalize_replay_teacher_payload(
            payload,
            action_horizon=16,
            target_path_length_m=1.5,
            decel_zone_m=1.5,
            expected_progress_index=2,
        )
