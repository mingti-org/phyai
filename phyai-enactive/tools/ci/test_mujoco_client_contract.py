from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from enactive.runtime.simulator.base import EpisodeSpec

from enactive.runtime.client.deploy import run_episodes
from enactive.runtime.simulator import SIMULATOR_CLIENTS
from enactive.runtime.simulator.mujoco import libero_worker as libero_worker_runtime
from enactive.runtime.simulator.mujoco import client as mujoco_runtime
from enactive.runtime.simulator.continuous import (
    CONTINUOUS_SCHEMA_VERSION,
    JOINT_ACTION_FORMAT,
    JOINT_EXECUTION_SEMANTICS,
    joint_action_response_fields,
)
from enactive.runtime.simulator.mujoco.libero_profile import (
    LIBERO_SPATIAL_GUIDANCE,
    LiberoEnvironmentProfile,
    _libero_runtime_tmp_root,
)


def _profile_builder(worker_factory):
    def build(**options: Any) -> LiberoEnvironmentProfile:
        return LiberoEnvironmentProfile(**options, worker_factory=worker_factory)

    return build


def _observation(step_id: int = 0) -> dict[str, Any]:
    base = np.zeros((16, 16, 3), dtype=np.uint8)
    wrist = np.ones((16, 16, 3), dtype=np.uint8)
    return {
        "rgb": base,
        "rgb_views": {"base": base, "left_wrist": wrist},
        "proprio_state": np.zeros(8, dtype=np.float32),
        "state_xyzyaw": np.zeros(4, dtype=np.float32),
        "instruction": "pick up the bowl",
        "episode_id": "libero_spatial:task-00:trial-00",
        "scene_id": "libero_spatial",
        "step_id": step_id,
        "backend": "mujoco",
        "task_type": "libero",
        "split": "spatial",
    }


def test_libero_runtime_temporary_root_stays_under_outputs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)

    root = _libero_runtime_tmp_root()

    assert root == tmp_path / "outputs" / "tmp"
    assert root.is_dir()


def test_mujoco_profile_scene_and_episode_controls_are_optional(
    monkeypatch,
    tmp_path: Path,
) -> None:
    class MinimalProfile:
        action_dim = 7
        temporal_action_chunks = True
        name = "minimal"

        def episodes(self):
            return []

        def reset(self, _spec):
            return {"observation": _observation()}

        def step(self, _actions):
            raise AssertionError("not used")

        def decorate_observation(self, observation, _spec):
            return dict(observation)

        def termination_info(self, _spec, *, success, action_steps):
            return {"success": success, "action_steps": action_steps}

        def diagnostics(self):
            return {}

        def close(self):
            return None

    monkeypatch.setitem(
        mujoco_runtime._MUJOCO_ENV_PROFILE_BUILDERS,
        "minimal",
        lambda **_options: MinimalProfile(),
    )
    client = mujoco_runtime.build_simulator_client(
        env_profile="minimal",
        env_config="fixture",
        env_root=tmp_path,
        env_python=Path(__file__),
    )

    assert client.capabilities.episode_reset is False
    assert client.available_scenes() == []
    assert client.reset_episode(EpisodeSpec("episode", "instruction"))["ok"] is False


def test_mujoco_live_scene_is_not_sent_to_policy(monkeypatch, tmp_path: Path) -> None:
    class MinimalProfile:
        action_dim = 7
        temporal_action_chunks = True
        name = "minimal"

        def episodes(self):
            return []

        def decorate_observation(self, observation, _spec):
            return dict(observation)

        def diagnostics(self):
            return {}

        def close(self):
            return None

    monkeypatch.setitem(
        mujoco_runtime._MUJOCO_ENV_PROFILE_BUILDERS,
        "minimal",
        lambda **_options: MinimalProfile(),
    )
    client = mujoco_runtime.build_simulator_client(
        env_profile="minimal",
        env_config="fixture",
        env_root=tmp_path,
        env_python=Path(__file__),
    )
    observation = {**_observation(), "manipulation_scene": {"schema_version": "fixture"}}

    prepared = client.prepare_observation_for_act(observation)

    assert "manipulation_scene" not in prepared
    assert "client_capabilities" in prepared


def test_libero_rgb_depth_and_backprojection_share_the_pi0_policy_frame() -> None:
    class _Value:
        pass

    height, width = 3, 5
    raw_rgb = np.arange(height * width * 3, dtype=np.uint8).reshape(height, width, 3)
    raw_wrist = np.flip(raw_rgb, axis=1).copy()
    raw_depth = np.linspace(0.1, 0.8, height * width, dtype=np.float64).reshape(height, width, 1)
    raw_wrist_depth = raw_depth[::-1].copy()

    model = _Value()
    model.stat = _Value()
    model.stat.extent = 1.0
    model.vis = _Value()
    model.vis.map = _Value()
    model.vis.map.znear = 0.1
    model.vis.map.zfar = 10.0
    model.camera_name2id = lambda name: 0 if name == "agentview" else 1
    model.cam_fovy = np.asarray([60.0, 75.0], dtype=np.float64)
    data = _Value()
    data.cam_xmat = np.asarray(
        [
            np.eye(3).reshape(-1),
            np.asarray([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]).reshape(-1),
        ]
    )
    data.cam_xpos = np.asarray([[0.2, -0.1, 1.3], [-0.4, 0.2, 0.7]])
    sim = _Value()
    sim.model = model
    sim.data = data
    sim.render = lambda width, height, camera_name, depth: (
        np.full((height, width, 3), 17 if camera_name == "agentview" else 29, dtype=np.uint8),
        np.full((height, width), 0.5, dtype=np.float64),
    )
    env = _Value()
    env.sim = sim

    state = {
        "obs": {
            "agentview_image": raw_rgb,
            "robot0_eye_in_hand_image": raw_wrist,
            "agentview_depth": raw_depth,
            "robot0_eye_in_hand_depth": raw_wrist_depth,
            "robot0_eef_pos": np.asarray([0.0, 0.0, 0.5], dtype=np.float32),
            "robot0_eef_quat": np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            "robot0_gripper_qpos": np.asarray([0.04, -0.04], dtype=np.float32),
        },
        "instruction": "place the mug",
        "episode_id": "libero_10:task-04:trial-00",
        "scene_id": "libero_10",
        "split": "10",
        "action_steps": 0,
        "success": False,
        "perception_resolution": 7,
    }

    wire = libero_worker_runtime._wire_observation(state, env, np)
    assert wire["manipulation_capabilities"]["grasp_macros"] is True
    assert wire["manipulation_capabilities"]["gripper_command"] == {"open": -1.0, "close": 1.0}
    calibration_depth, calibration_to_world = libero_worker_runtime._camera_geometry(
        env,
        raw_depth,
        height,
        width,
        np,
    )
    wrist_calibration_depth, wrist_calibration_to_world = libero_worker_runtime._camera_geometry(
        env,
        raw_wrist_depth,
        height,
        width,
        np,
        camera_name="robot0_eye_in_hand",
    )

    np.testing.assert_array_equal(wire["rgb"], raw_rgb[::-1, ::-1])
    np.testing.assert_array_equal(wire["rgb_views"]["base"], wire["rgb"])
    np.testing.assert_array_equal(wire["rgb_views"]["left_wrist"], raw_wrist[::-1, ::-1])
    np.testing.assert_array_equal(wire["depth"], calibration_depth[:, ::-1])
    np.testing.assert_array_equal(wire["depth_views"]["left_wrist"], wrist_calibration_depth[:, ::-1])
    assert set(wire["depth_views"]) == {
        "base",
        "left_wrist",
        "agentview_high",
        "wrist_high",
    }
    assert set(wire["camera_to_world_views"]) == set(wire["depth_views"])
    assert wire["rgb_views"]["agentview_high"].shape == (7, 7, 3)
    assert wire["rgb_views"]["wrist_high"].shape == (7, 7, 3)
    assert wire["depth_views"]["agentview_high"].shape == (7, 7)
    assert wire["perception_resolution"] == 7
    assert "grounding_rgb" not in wire
    assert wire["pixel_frame_id"] == "rgb_views.base"
    assert wire["pixel_frame_convention"] == "libero_pi0_policy_180_v1"

    for row in range(height):
        for policy_col in range(width):
            calibration_col = width - 1 - policy_col
            z = float(wire["depth"][row, policy_col])
            actual = wire["camera_to_world"] @ np.asarray(
                [policy_col * z, row * z, z, 1.0],
                dtype=np.float64,
            )
            expected = calibration_to_world @ np.asarray(
                [calibration_col * z, row * z, z, 1.0],
                dtype=np.float64,
            )
            np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-12)
            wrist_actual = wire["camera_to_world_views"]["left_wrist"] @ np.asarray(
                [
                    policy_col * float(wire["depth_views"]["left_wrist"][row, policy_col]),
                    row * float(wire["depth_views"]["left_wrist"][row, policy_col]),
                    float(wire["depth_views"]["left_wrist"][row, policy_col]),
                    1.0,
                ],
                dtype=np.float64,
            )
            wrist_z = float(wrist_calibration_depth[row, calibration_col])
            wrist_expected = wrist_calibration_to_world @ np.asarray(
                [calibration_col * wrist_z, row * wrist_z, wrist_z, 1.0],
                dtype=np.float64,
            )
            np.testing.assert_allclose(wrist_actual, wrist_expected, rtol=0.0, atol=1e-12)

            # Independently backproject each named camera using native MuJoCo
            # +x right, +y up, -z forward, its own pose and its own FOV. This
            # also catches exchanging the base/wrist calibration dictionaries.
            for camera_id, view in enumerate(("base", "left_wrist")):
                view_depth = float(wire["depth_views"][view][row, policy_col])
                focal = height / (2 * np.tan(np.deg2rad(model.cam_fovy[camera_id]) / 2))
                camera_point = np.asarray(
                    [
                        (calibration_col - width / 2) * view_depth / focal,
                        -(row - height / 2) * view_depth / focal,
                        -view_depth,
                    ]
                )
                expected_world = data.cam_xmat[camera_id].reshape(3, 3) @ camera_point + data.cam_xpos[camera_id]
                actual_world = wire["camera_to_world_views"][view] @ np.asarray(
                    [
                        policy_col * view_depth,
                        row * view_depth,
                        view_depth,
                        1.0,
                    ]
                )
                np.testing.assert_allclose(actual_world[:3], expected_world, rtol=0, atol=1e-12)


def test_libero_live_scene_uses_real_mujoco_robot_body_tree() -> None:
    class _Model:
        body_parentid = np.asarray([0, 0, 1, 2], dtype=np.int32)

        @staticmethod
        def body_name2id(name: str) -> int:
            return {"robot0_link0": 1, "robot0_link1": 2, "gripper0_eef": 3}[name]

    robot_model = SimpleNamespace(
        bodies=["robot0_link0", "robot0_link1"],
        models=[SimpleNamespace(bodies=["gripper0_eef"])],
    )
    env = SimpleNamespace(
        robots=[SimpleNamespace(robot_model=robot_model)],
        sim=SimpleNamespace(
            model=_Model(),
            data=SimpleNamespace(
                body_xpos=np.asarray(
                    [
                        [0.0, 0.0, 0.0],
                        [0.1, 0.2, 0.3],
                        [0.2, 0.3, 0.5],
                        [0.3, 0.4, 0.6],
                    ],
                    dtype=np.float64,
                )
            ),
        ),
    )

    scene = libero_worker_runtime._robot_articulation_scene(
        env,
        {"robot0_eef_pos": np.asarray([0.31, 0.42, 0.63], dtype=np.float32)},
        np,
    )

    assert scene["schema_version"] == "enactive_live_articulation_v1"
    assert scene["articulation_labels"] == ["robot0_link0", "robot0_link1", "gripper0_eef"]
    assert scene["articulation_edges"] == [[0, 1], [1, 2]]
    np.testing.assert_allclose(scene["articulation_points"][2], [0.3, 0.4, 0.6])
    np.testing.assert_allclose(scene["end_effectors"][0]["position"], [0.31, 0.42, 0.63])


def test_libero_policy_frame_mirror_matches_benchmark_left_right_contract() -> None:
    calibration_rgb = np.zeros((3, 5, 3), dtype=np.uint8)
    calibration_depth = np.ones((3, 5), dtype=np.float32)
    calibration_to_world = np.eye(4, dtype=np.float64)
    calibration_to_world[1, 0] = 0.01

    _, _, policy_to_world = libero_worker_runtime._calibration_to_policy_frame(
        calibration_rgb,
        calibration_depth,
        calibration_to_world,
        np,
    )

    assert calibration_to_world[1, 0] > 0.0
    assert policy_to_world[1, 0] < 0.0
    assert "task-left = -world-y = canonical agentview image-right" in LIBERO_SPATIAL_GUIDANCE
    assert "task-right = +world-y = canonical agentview image-left" in LIBERO_SPATIAL_GUIDANCE
    assert "applies only to agentview" in LIBERO_SPATIAL_GUIDANCE


def test_libero_step_budget_override_is_explicit_and_positive(monkeypatch, tmp_path: Path) -> None:
    captured: dict[str, Any] = {}

    class Worker(_FakeWorker):
        def __init__(self, **options: Any) -> None:
            captured.update(options)
            super().__init__(**options)
            for episode in self.hello["episodes"]:
                episode["max_steps"] = int(options["max_steps"])
                episode["max_act_calls"] = int(options["max_steps"] // 5)

    monkeypatch.setitem(
        mujoco_runtime._MUJOCO_ENV_PROFILE_BUILDERS,
        "libero",
        _profile_builder(Worker),
    )
    client = mujoco_runtime.build_simulator_client(
        env_profile="libero",
        env_config="libero_10",
        env_root=tmp_path,
        env_python=tmp_path / "python",
        env_max_steps=1200,
    )

    assert client.episodes()[0].extra["max_steps"] == 1200
    assert captured["max_steps"] == 1200
    assert libero_worker_runtime._max_steps("libero_10", 1200) == 1200
    assert libero_worker_runtime._max_steps("libero_10_task", variant="pro") == 10000


def test_libero_native_horizon_includes_reset_stabilization_steps() -> None:
    assert libero_worker_runtime._native_episode_horizon(10000, 10) == 10010


def test_libero_move_pose_controls_xyz_pitch_and_yaw_with_explicit_feedback() -> None:
    state = {
        "obs": {
            "robot0_eef_pos": np.asarray([0.0, 0.0, 1.0], dtype=np.float64),
            # 180 degrees around world X is LIBERO's canonical gripper-down pose.
            "robot0_eef_quat": np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        }
    }
    actions: list[np.ndarray] = []

    result = libero_worker_runtime._execute_primitive(
        "move_pose",
        {
            "xyz": [0.02, -0.03, 1.01],
            "target_pitch": 0.20,
            "target_yaw": -0.30,
            "gripper": 1.0,
            "step_clip": 0.007,
            "pitch_step": 0.05,
            "yaw_step": 0.06,
            "tol": 0.001,
            "ori_tol": 0.01,
            "action_scale": 0.05,
            "max_steps": 1,
        },
        state,
        lambda action: actions.append(np.asarray(action).copy()) or True,
        np,
    )

    assert len(actions) == 1
    np.testing.assert_allclose(actions[0][:3], [0.14, -0.14, 0.14], rtol=0.0, atol=1e-6)
    assert actions[0][3] == pytest.approx(0.5)
    assert actions[0][4] == 0.0
    assert actions[0][5] == pytest.approx(-0.6)
    assert actions[0][6] == 1.0
    assert result["target_pitch"] == pytest.approx(0.20)
    assert result["target_yaw"] == pytest.approx(-0.30)
    assert result["final_pitch"] == pytest.approx(0.0)
    assert result["final_yaw"] == pytest.approx(0.0)
    assert result["final_pitch_error"] == pytest.approx(0.20)
    assert result["final_yaw_error"] == pytest.approx(-0.30)
    assert result["final_eef_quat_xyzw"] == [1.0, 0.0, 0.0, 0.0]
    assert result["converged"] is False
    assert result["pose_stable"] is True


def test_libero_move_pose_matches_reference_step_budget_without_extra_early_stop() -> None:
    state = {
        "obs": {
            "robot0_eef_pos": np.asarray([0.0, 0.0, 1.0], dtype=np.float64),
            "robot0_eef_quat": np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        }
    }
    actions: list[np.ndarray] = []

    def diverging_step(action: np.ndarray) -> bool:
        actions.append(np.asarray(action).copy())
        state["obs"]["robot0_eef_pos"][0] -= 0.02
        return True

    result = libero_worker_runtime._execute_primitive(
        "move_pose",
        {
            "xyz": [0.1, 0.0, 1.0],
            "target_pitch": 0.0,
            "target_yaw": 0.0,
            "max_steps": 100,
        },
        state,
        diverging_step,
        np,
    )

    assert len(actions) == 100
    assert result["steps_used"] == 100
    assert result["pose_stable"] is True
    assert result["instability_reason"] is None
    assert "error" not in result


def test_libero_move_to_can_reach_official_task5_target_beyond_point34() -> None:
    state = {
        "obs": {
            "robot0_eef_pos": np.asarray([-0.30, -0.095, 1.23], dtype=np.float64),
            "robot0_eef_quat": np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        }
    }

    actions: list[np.ndarray] = []

    def reference_like_step(action: np.ndarray) -> bool:
        actions.append(np.asarray(action).copy())
        state["obs"]["robot0_eef_pos"] += np.asarray(action[:3], dtype=np.float64) * 0.05
        return True

    result = libero_worker_runtime._execute_primitive(
        "move_to",
        {
            "xyz": [-0.423, -0.095, 1.23],
            "gripper": 1.0,
            "step_clip": 0.012,
            "tol": 0.012,
            "action_scale": 0.05,
            "max_steps": 100,
        },
        state,
        reference_like_step,
        np,
    )

    assert result["converged"] is True
    assert result["final_eef_pos"][0] < -0.40
    assert result["pose_stable"] is True
    assert len(actions) == result["steps_used"]
    np.testing.assert_allclose(actions[0][0], -0.24, rtol=0.0, atol=1e-6)


@pytest.mark.parametrize("angle", [-0.7, -0.2, 0.2, 0.7])
def test_libero_eef_quaternion_uses_xyzw_and_world_axis_signs(angle: float) -> None:
    half = angle / 2.0
    # World-axis deltas left-multiplied onto LIBERO's gripper-down Rx(pi) pose.
    pitch_quat_xyzw = np.asarray([np.cos(half), 0.0, 0.0, -np.sin(half)])
    yaw_quat_xyzw = np.asarray([np.cos(half), np.sin(half), 0.0, 0.0])

    assert libero_worker_runtime._eef_pitch(pitch_quat_xyzw, np) == pytest.approx(angle)
    assert libero_worker_runtime._eef_yaw(yaw_quat_xyzw, np) == pytest.approx(angle)


def test_libero_move_to_preserves_orientation_when_yaw_target_is_null() -> None:
    state = {
        "obs": {
            "robot0_eef_pos": np.asarray([0.0, 0.0, 1.0], dtype=np.float64),
            "robot0_eef_quat": np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        }
    }
    actions: list[np.ndarray] = []

    result = libero_worker_runtime._execute_primitive(
        "move_to",
        {
            "xyz": [0.02, 0.0, 1.0],
            "target_yaw": None,
            "gripper": -1.0,
            "tol": 0.001,
            "step_clip": 0.005,
            "action_scale": 0.05,
            "yaw_step_clip": 0.10,
            "max_steps": 1,
        },
        state,
        lambda action: actions.append(np.asarray(action).copy()) or True,
        np,
    )

    assert len(actions) == 1
    np.testing.assert_allclose(actions[0][3:6], np.zeros(3), rtol=0.0, atol=0.0)
    assert result["target_pitch"] is None
    assert result["target_yaw"] is None
    assert result["orientation_drift_rad"] == pytest.approx(0.0)
    assert result["orientation_reached"] is True


def test_libero_move_to_matches_reference_world_yaw_action() -> None:
    state = {
        "obs": {
            "robot0_eef_pos": np.asarray([0.0, 0.0, 1.0], dtype=np.float64),
            "robot0_eef_quat": np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        }
    }
    actions: list[np.ndarray] = []

    result = libero_worker_runtime._execute_primitive(
        "move_to",
        {
            "xyz": [0.005, -0.01, 1.0],
            "target_yaw": -0.30,
            "gripper": 1.0,
            "tol": 0.001,
            "step_clip": 0.025,
            "action_scale": 0.05,
            "yaw_step_clip": 0.10,
            "max_steps": 1,
        },
        state,
        lambda action: actions.append(np.asarray(action).copy()) or True,
        np,
    )

    np.testing.assert_allclose(actions[0][:3], [0.1, -0.2, 0.0], rtol=0.0, atol=1e-7)
    np.testing.assert_allclose(actions[0][3:5], [0.0, 0.0], rtol=0.0, atol=0.0)
    assert actions[0][5] == pytest.approx(-1.0)
    assert actions[0][6] == pytest.approx(1.0)
    assert result["final_yaw_error"] == pytest.approx(-0.30)
    assert result["orientation_reached"] is False


@pytest.mark.parametrize(
    ("name", "arguments", "budget"),
    [
        ("move_to", {"xyz": [0.0, 0.0, 1.1], "max_steps": 350}, 350),
        (
            "move_pose",
            {
                "xyz": [0.0, 0.0, 1.1],
                "target_pitch": None,
                "target_yaw": None,
                "max_steps": 450,
            },
            450,
        ),
        ("rotate_wrist", {"target_yaw": 0.3, "max_steps": 160}, 160),
        ("rotate_pitch", {"target_pitch": 0.3, "max_steps": 160}, 160),
    ],
)
def test_libero_primitives_accept_reference_budgets_above_default(
    name: str,
    arguments: dict,
    budget: int,
) -> None:
    state = {
        "obs": {
            "robot0_eef_pos": np.asarray([0.0, 0.0, 1.0], dtype=np.float64),
            "robot0_eef_quat": np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        }
    }

    result = libero_worker_runtime._execute_primitive(
        name,
        arguments,
        state,
        lambda _action: False,
        np,
    )

    assert result["max_steps"] == budget


def test_libero_gripper_primitives_accept_unbounded_positive_budgets() -> None:
    state = {
        "obs": {
            "robot0_eef_pos": np.asarray([0.0, 0.0, 1.0], dtype=np.float64),
            "robot0_eef_quat": np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        }
    }

    release = libero_worker_runtime._execute_primitive(
        "release",
        {"max_steps": 80},
        state,
        lambda _action: False,
        np,
    )
    grip = libero_worker_runtime._execute_primitive(
        "set_gripper",
        {"gripper": 1.0, "steps": 80},
        state,
        lambda _action: False,
        np,
    )

    assert release["steps_used"] == 0
    assert release["max_steps"] == 80
    assert grip["steps_used"] == 0
    assert grip["steps"] == 80


@pytest.mark.parametrize(
    ("name", "arguments", "axis_index", "expected_action"),
    [
        (
            "rotate_wrist",
            {"target_yaw": 0.30, "delta_yaw": None},
            5,
            1.0,
        ),
        (
            "rotate_pitch",
            {"target_pitch": -0.20, "delta_pitch": None},
            3,
            -1.0,
        ),
    ],
)
def test_libero_rotation_primitives_match_reference_world_axis_actions(
    name: str,
    arguments: dict[str, float | None],
    axis_index: int,
    expected_action: float,
) -> None:
    state = {
        "obs": {
            "robot0_eef_pos": np.asarray([0.0, 0.0, 1.0], dtype=np.float64),
            "robot0_eef_quat": np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        }
    }
    actions: list[np.ndarray] = []

    result = libero_worker_runtime._execute_primitive(
        name,
        {
            **arguments,
            "gripper": 0.75,
            "max_steps": 1,
            "tol": 0.01,
            "step_clip": 0.10,
        },
        state,
        lambda action: actions.append(np.asarray(action).copy()) or True,
        np,
    )

    expected = np.zeros(7, dtype=np.float32)
    expected[axis_index] = expected_action
    expected[6] = 0.75
    np.testing.assert_allclose(actions[0], expected, rtol=0.0, atol=1e-7)
    assert result["orientation_reached"] is False
    assert result["converged"] is False
    assert "error" not in result


def test_libero_rotation_primitives_counteract_translation_drift() -> None:
    state = {
        "obs": {
            "robot0_eef_pos": np.asarray([0.0, 0.0, 1.0], dtype=np.float64),
            "robot0_eef_quat": np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        }
    }
    actions: list[np.ndarray] = []

    def step_action(action: np.ndarray) -> bool:
        actions.append(np.asarray(action).copy())
        if len(actions) == 1:
            state["obs"]["robot0_eef_pos"] = np.asarray([0.02, -0.01, 1.0], dtype=np.float64)
        return True

    result = libero_worker_runtime._execute_primitive(
        "rotate_pitch",
        {
            "target_pitch": 0.30,
            "max_steps": 2,
            "tol": 0.01,
            "step_clip": 0.10,
        },
        state,
        step_action,
        np,
    )

    np.testing.assert_allclose(actions[0][:3], [0.0, 0.0, 0.0], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(actions[1][:3], [-0.2, 0.2, 0.0], rtol=0.0, atol=1e-7)
    assert result["start_eef_pos"] == [0.0, 0.0, 1.0]
    assert result["position_error_m"] == pytest.approx(np.sqrt(0.0005))
    assert result["position_reached"] is True


def test_libero_rotation_primitives_abort_after_unsafe_translation_drift() -> None:
    state = {
        "obs": {
            "robot0_eef_pos": np.asarray([0.0, 0.0, 1.0], dtype=np.float64),
            "robot0_eef_quat": np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        }
    }
    actions: list[np.ndarray] = []

    def unstable_step(action: np.ndarray) -> bool:
        actions.append(np.asarray(action).copy())
        state["obs"]["robot0_eef_pos"][0] = 0.09
        return True

    result = libero_worker_runtime._execute_primitive(
        "rotate_wrist",
        {"target_yaw": 0.5, "max_steps": 10},
        state,
        unstable_step,
        np,
    )

    assert len(actions) == 1
    assert result["converged"] is False
    assert result["pose_stable"] is False
    assert "position drift exceeded" in result["instability_reason"]
    assert result["error"].startswith("rotation instability:")


def test_libero_rotation_absolute_target_precedes_delta_and_missing_target_is_structured() -> None:
    state = {
        "obs": {
            "robot0_eef_pos": np.asarray([0.0, 0.0, 1.0], dtype=np.float64),
            "robot0_eef_quat": np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        }
    }
    actions: list[np.ndarray] = []

    absolute = libero_worker_runtime._execute_primitive(
        "rotate_wrist",
        {
            "target_yaw": 0.30,
            "delta_yaw": -0.70,
            "max_steps": 1,
        },
        state,
        lambda action: actions.append(np.asarray(action).copy()) or True,
        np,
    )
    missing = libero_worker_runtime._execute_primitive(
        "rotate_wrist",
        {"target_yaw": None, "delta_yaw": None},
        state,
        lambda _action: pytest.fail("missing rotation target must not step the environment"),
        np,
    )

    assert absolute["target"] == pytest.approx(0.30)
    assert actions[0][5] == pytest.approx(1.0)
    assert missing["error"] == "need target_yaw or delta_yaw"
    assert missing["steps_used"] == 0


def test_libero_episode_catalog_excludes_tasks_without_valid_initial_states(monkeypatch) -> None:
    tasks = [SimpleNamespace(language=f"task {task_id}", problem_folder=f"scene_{task_id}") for task_id in range(3)]
    suite = SimpleNamespace(n_tasks=len(tasks), get_task=lambda task_id: tasks[task_id])
    args = SimpleNamespace(
        variant="pro",
        trials_per_task=3,
        suite="libero_10_task",
        execute_horizon=5,
        num_episodes=-1,
    )

    def initial_states(_suite, task_id, _get_libero_path, _variant):
        if task_id == 0:
            return ["state-0", "state-1"]
        if task_id == 1:
            return []
        raise ValueError("malformed init state")

    monkeypatch.setattr(libero_worker_runtime, "_task_init_states", initial_states)

    episodes, states_by_task, unavailable = libero_worker_runtime._build_episode_catalog(
        suite,
        lambda _name: "unused",
        args,
        10000,
    )

    assert [(episode["task_id"], episode["trial_index"]) for episode in episodes] == [(0, 0), (0, 1)]
    assert states_by_task == {0: ["state-0", "state-1"]}
    assert [task["task_id"] for task in unavailable] == [1, 2]
    assert unavailable[0]["reason"] == "no initial states"
    assert unavailable[1]["reason"] == "malformed init state"


@pytest.mark.parametrize("variant", ["standard", "pro"])
def test_libero_loads_numpy_initial_states_with_weights_only(tmp_path, variant) -> None:
    import pickle

    import torch

    path = tmp_path / "states.pruned_init"
    task = SimpleNamespace(problem_folder=".", init_states_file=path.name)
    suite = SimpleNamespace(
        get_task=lambda _index: task,
        get_task_init_states=lambda _index: torch.load(path, weights_only=True),
    )
    states = np.arange(6, dtype=np.float64).reshape(2, 3)
    torch.save(states, path)
    with pytest.raises(pickle.UnpicklingError):
        suite.get_task_init_states(0)
    loaded = libero_worker_runtime._task_init_states(suite, 0, lambda _asset: tmp_path, variant)
    np.testing.assert_array_equal(loaded, states)

    torch.save(SimpleNamespace(states=states), path)
    with pytest.raises(pickle.UnpicklingError):
        libero_worker_runtime._task_init_states(suite, 0, lambda _asset: tmp_path, variant)


def test_libero_detects_native_termination_hidden_by_task_done_wrapper() -> None:
    class NativeEnv:
        _terminated = True

    class TaskDoneWrapper:
        done = False
        env = NativeEnv()

    state = {"action_steps": 623, "success": False, "done": False}

    assert (
        libero_worker_runtime._update_episode_terminal_state(
            state,
            TaskDoneWrapper(),
            task_success=False,
            max_steps=10000,
        )
        is True
    )
    assert state == {"action_steps": 623, "success": False, "done": True}


def test_libero_execution_result_sequence_advances_without_environment_steps() -> None:
    state = {"result_sequence": 7, "action_steps": 25, "success": False}

    coarse = libero_worker_runtime._finalize_execution_result(
        state,
        "move_to",
        {"target_xyz": [0.1, 0.2, 0.3], "final_dist_m": 0.0},
    )
    fine = libero_worker_runtime._finalize_execution_result(
        state,
        "move_to",
        {"target_xyz": [0.11, 0.21, 0.3], "final_dist_m": 0.0},
    )

    assert coarse["sequence"] == 8
    assert fine["sequence"] == 9
    assert coarse["action_steps"] == fine["action_steps"] == 25


def test_libero_primitive_result_round_trips_internal_grounding_context() -> None:
    result = libero_worker_runtime._attach_primitive_context(
        {"final_eef_pos": [0.1, 0.2, 0.3]},
        {"grounding_id": "episode:2", "grounding_stage": "fine_correction"},
    )

    assert result == {
        "final_eef_pos": [0.1, 0.2, 0.3],
        "grounding_id": "episode:2",
        "grounding_stage": "fine_correction",
    }


class _FakeWorker:
    def __init__(self, **options: Any) -> None:
        self.options = options
        self.closed = False
        num_episodes = max(1, int(options.get("num_episodes", 1)))
        self.hello = {
            "ok": True,
            "episodes": [
                {
                    "episode_id": f"libero_spatial:task-00:trial-{index:02d}",
                    "instruction": "pick up the bowl",
                    "scene_id": "libero_spatial",
                    "task_id": 0,
                    "trial_index": index,
                    "split": "spatial",
                    "max_steps": 220,
                    "max_act_calls": 44,
                }
                for index in range(num_episodes)
            ],
        }

    def request(self, command: dict[str, Any]) -> dict[str, Any]:
        if command["command"] == "reset":
            return {"ok": True, "observation": _observation()}
        if command["command"] == "step":
            actions = np.asarray(command["actions"])
            assert actions.ndim == 2 and actions.shape[1] == 7 and len(actions) > 0
            steps = len(actions)
            return {
                "ok": True,
                "observation": _observation(step_id=steps),
                "frames": [np.zeros((16, 16, 3), dtype=np.uint8) for _ in range(steps)],
                "done": True,
                "success": True,
                "action_steps": steps,
            }
        raise AssertionError(command)

    def close(self) -> None:
        self.closed = True


class _FakePolicyServer:
    url = "http://127.0.0.1:9998/act"

    def act(self, observation: dict[str, Any]) -> dict[str, Any]:
        capabilities = observation["client_capabilities"]
        assert capabilities["execution_semantics"] == [JOINT_EXECUTION_SEMANTICS]
        assert capabilities["chunk_execute_horizon"] == 5
        assert observation["max_steps"] == 220
        assert observation["max_act_calls"] == 44
        return {
            "schema_version": CONTINUOUS_SCHEMA_VERSION,
            "control_mode": "continuous",
            "stop": False,
            "action_horizon": 10,
            "valid_action_dim": 7,
            "execution_semantics": JOINT_EXECUTION_SEMANTICS,
            "action_format": JOINT_ACTION_FORMAT,
            "action_reference_frame": "robot",
            "action_unit": {},
            "continuous_action": np.zeros((10, 7), dtype=np.float32).tolist(),
            "chunk_execute_horizon": 5,
        }


def test_mujoco_client_uses_registry_and_shared_run_loop(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setitem(
        mujoco_runtime._MUJOCO_ENV_PROFILE_BUILDERS,
        "libero",
        _profile_builder(_FakeWorker),
    )
    assert "mujoco" in SIMULATOR_CLIENTS
    client = mujoco_runtime.build_simulator_client(
        env_profile="libero",
        env_config="libero_spatial",
        env_root=tmp_path / "libero",
        env_python=tmp_path / "libero-python",
        num_episodes=1,
        trials_per_task=1,
        action_execute_horizon=5,
        env_seed=7,
    )

    summary = run_episodes(
        client,
        _FakePolicyServer(),
        tmp_path / "artifacts",
        save_snapshots=True,
    )

    assert summary["backend"] == "mujoco"
    assert summary["num_episodes"] == 1
    assert summary["num_successes"] == 1
    assert summary["success_rate"] == 1.0
    assert summary["episodes"][0]["termination_info"]["action_steps"] == 5
    assert summary["episodes"][0]["folder"].startswith("libero_spatial/")
    episode_dir = tmp_path / "artifacts" / summary["episodes"][0]["folder"]
    result = json.loads((episode_dir / "client_result.json").read_text(encoding="utf-8"))
    assert result["frame_call_indices"] == [0, 0, 0, 0, 0]
    assert len(list((episode_dir / "client_frames").glob("frame_*.png"))) == 5


@pytest.fixture
def joint_client(monkeypatch, tmp_path):
    monkeypatch.setitem(mujoco_runtime._MUJOCO_ENV_PROFILE_BUILDERS, "libero", _profile_builder(_FakeWorker))
    client = mujoco_runtime.build_simulator_client(
        env_profile="libero", env_config="libero_spatial", env_root=tmp_path, env_python="",
        num_episodes=1, trials_per_task=1, action_execute_horizon=6,
    )
    try:
        client.reset(client.episodes()[0])
        yield client
    finally:
        client.close()


@pytest.mark.parametrize("field,value", [
    ("continuous_action", [[0.0] * 7] * 6), ("action_horizon", None), ("action_horizon", 10.5),
    ("valid_action_dim", 9), ("valid_action_dim", True), ("chunk_execute_horizon", "6"),
    ("continuous_action", [[0.0] * 7] * 9 + [[np.nan] * 7]),
])
def test_full_joint_shape_checked_before_sync_or_rtc_slice(joint_client, field, value):
    response = joint_action_response_fields(np.zeros((10, 7)), execute_horizon=6, consumer="test")
    response[field] = value
    for execute in (joint_client.apply_actions, lambda result: joint_client.commit_action_slice(
            result, start=1, count=5, policy_call_complete=True)):
        with pytest.raises(ValueError, match="declared shape|action_horizon|valid_action_dim|chunk_execute_horizon"):
            execute(response)
    assert joint_client.termination_info()["action_steps"] == 0


@pytest.mark.parametrize("start,count,complete", [(1, 5, True), (6, 2, False)])
def test_rtc_subchunk_uses_committed_range_and_own_window(joint_client, monkeypatch, start, count, complete):
    actions = np.arange(70, dtype=np.float32).reshape(10, 7) / 100
    response = joint_action_response_fields(actions, execute_horizon=6, consumer="test")
    committed, prefix = joint_client.commit_action_slice(response, start=start, count=count, policy_call_complete=complete)
    np.testing.assert_array_equal(prefix, actions[start:start + count])
    assert committed["action_horizon"] == committed["chunk_execute_horizon"] == count
    step = joint_client._profile.step

    def checked_step(values):
        np.testing.assert_array_equal(values, prefix)
        return step(values)

    monkeypatch.setattr(joint_client._profile, "step", checked_step)
    with pytest.raises(ValueError, match="configured action_execute_horizon"):
        joint_client.apply_actions(committed)
    with pytest.raises(ValueError, match="STOP"):
        joint_client.execute_committed_action_slice({**committed, "stop": True})
    joint_client.execute_committed_action_slice(committed)
    assert joint_client.termination_info()["action_steps"] == count


def test_mujoco_auto_mode_executes_server_resolved_half_chunk(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setitem(
        mujoco_runtime._MUJOCO_ENV_PROFILE_BUILDERS,
        "libero",
        _profile_builder(_FakeWorker),
    )
    client = mujoco_runtime.build_simulator_client(
        env_profile="libero",
        env_config="libero_spatial",
        env_root=tmp_path / "libero",
        env_python=tmp_path / "libero-python",
        num_episodes=1,
        trials_per_task=1,
        action_execute_horizon=None,
        env_seed=7,
    )
    spec = client.episodes()[0]
    client.reset(spec)
    observation = client.prepare_observation_for_act(client.get_observation())
    assert "chunk_execute_horizon" not in observation["client_capabilities"]

    response = {
        "schema_version": CONTINUOUS_SCHEMA_VERSION,
        "control_mode": "continuous",
        "stop": False,
        "action_horizon": 10,
        "valid_action_dim": 7,
        "execution_semantics": JOINT_EXECUTION_SEMANTICS,
        "action_format": JOINT_ACTION_FORMAT,
        "action_reference_frame": "robot",
        "action_unit": {},
        "continuous_action": np.zeros((10, 7), dtype=np.float32).tolist(),
        "chunk_execute_horizon": 5,
    }
    client.apply_actions(response)

    assert client.termination_info()["action_steps"] == 5
    client.close()


@pytest.mark.parametrize("save_snapshots", [False, True])
def test_batch_run_video_is_rendered_once_after_all_episodes(monkeypatch, tmp_path: Path, save_snapshots) -> None:
    monkeypatch.setitem(
        mujoco_runtime._MUJOCO_ENV_PROFILE_BUILDERS,
        "libero",
        _profile_builder(_FakeWorker),
    )
    rendered_episode_counts: list[int] = []
    monkeypatch.setattr("enactive.runtime.client.deploy.render_episode_video", lambda *args, **kwargs: None)

    def _render_run_video(out_dir: Path, episodes: list[dict[str, Any]], *, fps: float) -> Path:
        del fps
        rendered_episode_counts.append(len(episodes))
        path = out_dir / "client_run_video.mp4"
        path.write_bytes(b"new video")
        return path

    monkeypatch.setattr("enactive.runtime.client.deploy.render_run_video", _render_run_video)
    client = mujoco_runtime.build_simulator_client(
        env_profile="libero",
        env_config="libero_spatial",
        env_root=tmp_path / "libero",
        env_python=tmp_path / "libero-python",
        num_episodes=3,
        trials_per_task=3,
        action_execute_horizon=5,
        env_seed=7,
    )

    output = tmp_path / "artifacts"
    output.mkdir()
    video = output / "client_run_video.mp4"
    video.write_bytes(b"previous video")
    summary = run_episodes(client, _FakePolicyServer(), output, save_snapshots=save_snapshots)

    assert summary["num_episodes"] == 3
    if save_snapshots:
        assert rendered_episode_counts == [3]
        assert summary["run_video"] == str(video)
        assert video.read_bytes() == b"new video"
    else:
        assert rendered_episode_counts == []
        assert "run_video" not in summary
        assert video.read_bytes() == b"previous video"


def test_mujoco_client_rejects_hidden_action_prefix_mismatch(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setitem(
        mujoco_runtime._MUJOCO_ENV_PROFILE_BUILDERS,
        "libero",
        _profile_builder(_FakeWorker),
    )
    client = mujoco_runtime.build_simulator_client(
        env_profile="libero",
        env_config="libero_spatial",
        env_root=tmp_path,
        env_python=tmp_path / "python",
        num_episodes=1,
        action_execute_horizon=5,
    )
    spec = client.episodes()[0]
    client.reset(spec)

    response = _FakePolicyServer().act(client.prepare_observation_for_act(client.get_observation()))
    response["chunk_execute_horizon"] = 10
    try:
        client.apply_actions(response)
    except ValueError as exc:
        assert "did not honor" in str(exc)
    else:
        raise AssertionError("MuJoCo client accepted a hidden execute-horizon mismatch")
    finally:
        client.close()


def test_mujoco_dashboard_instruction_and_task_controls_use_live_observation(
    monkeypatch,
    tmp_path: Path,
) -> None:
    class InteractiveWorker:
        def __init__(self, **options: Any) -> None:
            del options
            self.closed = False
            self.commands: list[dict[str, Any]] = []
            self.hello = {
                "ok": True,
                "episodes": [
                    {
                        "episode_id": f"libero_10:task-{task:02d}:trial-{trial:02d}",
                        "instruction": f"benchmark task {task}",
                        "scene_id": f"libero_10_scene_{task}",
                        "task_id": task,
                        "trial_index": trial,
                        "split": "10",
                        "max_steps": 520,
                        "max_act_calls": 104,
                    }
                    for task in range(2)
                    for trial in range(2)
                ],
            }

        def request(self, command: dict[str, Any]) -> dict[str, Any]:
            self.commands.append(dict(command))
            if command["command"] != "reset":
                raise AssertionError(command)
            task = int(command["task_id"])
            trial = int(command["trial_index"])
            observation = _observation()
            observation.update(
                {
                    "instruction": f"benchmark task {task}",
                    "episode_id": f"libero_10:task-{task:02d}:trial-{trial:02d}",
                    "scene_id": f"libero_10_scene_{task}",
                }
            )
            return {"ok": True, "observation": observation}

        def close(self) -> None:
            self.closed = True

    monkeypatch.setitem(
        mujoco_runtime._MUJOCO_ENV_PROFILE_BUILDERS,
        "libero",
        _profile_builder(InteractiveWorker),
    )
    client = mujoco_runtime.build_simulator_client(
        env_profile="libero",
        env_config="libero_10",
        env_root=tmp_path,
        env_python=tmp_path / "python",
        num_episodes=-1,
        trials_per_task=2,
        action_execute_horizon=5,
    )
    instruction = ["", 0]
    client.set_instruction_provider(lambda: (instruction[0], instruction[1]))

    specs = client.episodes()
    client.reset(specs[0])
    assert client.capabilities.episode_reset is True
    assert [scene["task_id"] for scene in client.available_scenes()] == ["0", "1"]

    instruction[:] = ["move the mug into the cabinet", 1]
    observation = client.get_observation()
    assert observation["instruction"] == "move the mug into the cabinet"
    assert observation["benchmark_instruction"] == "benchmark task 0"
    assert observation["benchmark_task_id"] == "0"
    assert observation["benchmark_trial_index"] == 0
    assert observation["high_policy_spatial_guidance"] == LIBERO_SPATIAL_GUIDANCE
    assert observation["interactive_instruction"] is True
    assert observation["episode_id"].endswith(":cmd-000001")

    instruction[:] = ["", 1]
    switched = client.switch_scene(specs[0], "1")
    assert switched["ok"] is True
    switched_observation = client.get_observation()
    assert switched_observation["instruction"] == "benchmark task 1"
    assert switched_observation["benchmark_task_id"] == "1"
    assert switched_observation["benchmark_trial_index"] == 0

    instruction[:] = ["put the bowl on the plate", 2]
    assert client.get_observation()["instruction"] == "put the bowl on the plate"
    client._done = True
    instruction[:] = ["open the drawer", 3]
    restarted = client.get_observation()
    assert restarted["instruction"] == "open the drawer"
    assert client._current_spec is not None
    assert client._current_spec.extra["task_id"] == 1
    assert client._current_spec.extra["trial_index"] == 1
    assert restarted["benchmark_task_id"] == "1"
    assert restarted["benchmark_trial_index"] == 1
    client.close()


def test_mujoco_scene_switch_failure_rebuilds_worker_and_restores_previous_task(
    monkeypatch,
    tmp_path: Path,
) -> None:
    workers = []

    class RecoverableWorker:
        def __init__(self, **options: Any) -> None:
            del options
            self.closed = False
            self.hello = {
                "ok": True,
                "episodes": [
                    {
                        "episode_id": f"libero_10:task-{task_id:02d}:trial-00",
                        "instruction": f"benchmark task {task_id}",
                        "scene_id": f"libero_10_scene_{task_id}",
                        "task_id": task_id,
                        "trial_index": 0,
                        "split": "10",
                        "max_steps": 520,
                        "max_act_calls": 104,
                    }
                    for task_id in range(2)
                ],
            }
            workers.append(self)

        def request(self, command: dict[str, Any]) -> dict[str, Any]:
            task_id = int(command["task_id"])
            if task_id == 1:
                raise RuntimeError("task 1 has no usable init state")
            observation = _observation()
            observation.update(
                {
                    "instruction": "benchmark task 0",
                    "episode_id": "libero_10:task-00:trial-00",
                    "scene_id": "libero_10_scene_0",
                }
            )
            return {"ok": True, "observation": observation}

        def close(self) -> None:
            self.closed = True

    monkeypatch.setitem(
        mujoco_runtime._MUJOCO_ENV_PROFILE_BUILDERS,
        "libero",
        _profile_builder(RecoverableWorker),
    )
    client = mujoco_runtime.build_simulator_client(
        env_profile="libero",
        env_config="libero_10",
        env_root=tmp_path,
        env_python=tmp_path / "python",
        num_episodes=-1,
        trials_per_task=1,
    )
    specs = client.episodes()
    client.reset(specs[0])

    result = client.switch_scene(specs[0], "1")

    assert result["ok"] is False
    assert result["recovered"] is True
    assert result["task_id"] == "0"
    assert "no usable init state" in result["error"]
    # Initial episode, failed fresh task reset, then fresh recovery episode.
    assert len(workers) == 3
    assert workers[0].closed is True
    assert workers[1].closed is True
    assert workers[2].closed is False
    assert client._current_spec is not None
    assert client._current_spec.extra["task_id"] == 0
    assert client.get_observation()["benchmark_task_id"] == "0"
    client.close()
