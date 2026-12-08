"""RoboTwin worker canonical observation and isolation contracts."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from enactive.runtime.simulator import robotwin_worker as worker
from enactive.runtime.simulator.robotwin_profile import (
    _worker_environment,
)


def _runtime_observation() -> dict:
    cameras = {}
    for index, name in enumerate(("head_camera", "left_camera", "right_camera"), start=1):
        cam2world = np.eye(4, dtype=np.float64)
        cam2world[:3, 3] = [index, index + 0.1, index + 0.2]
        cameras[name] = {
            "rgb": np.full((3, 5, 3), index, dtype=np.uint8),
            "depth": np.full((3, 5), index * 1000.0, dtype=np.float64),
            "intrinsic_cv": np.array([[100.0, 0.0, 2.0], [0.0, 101.0, 1.0], [0.0, 0.0, 1.0]]),
            "extrinsic_cv": np.eye(4),
            "cam2world_gl": cam2world,
            "actor_segmentation": np.full((3, 5), 99),
        }
    state = np.array(
        [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 0.0, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 1.0]
    )
    return {
        "observation": cameras,
        "joint_action": {
            "vector": state,
            "left_arm": state[:6],
            "left_gripper": state[6],
            "right_arm": state[7:13],
            "right_gripper": state[13],
        },
        "endpose": {
            "left_endpose": [0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0],
            "right_endpose": [0.4, 0.5, 0.6, 0.0, 1.0, 0.0, 0.0],
        },
        "pointcloud": np.full((10, 6), 7.0),
        "object_pose": [9.0, 9.0, 9.0],
    }


def _canonical(
    *,
    info: dict | None = None,
    episode_id: str | None = None,
    observation_sequence: int = 0,
    step: int = 0,
    last_primitive_result: dict | None = None,
) -> dict:
    identity = episode_id or "robotwin:click_bell:demo_clean:seed-0000:trial-00"
    return worker._canonical_observation(
        _runtime_observation(),
        instruction="Tap the plastic and metal bell's top center with the left arm.",
        episode_id=identity,
        task_name="click_bell",
        config_name="demo_clean",
        step=step,
        observation_sequence=observation_sequence,
        max_steps=400,
        reward=0.0,
        terminated=False,
        truncated=False,
        info=info or {"success": False},
        last_primitive_result=last_primitive_result or {},
        np=np,
    )


def test_robotwin_worker_subprocess_environment_is_explicit(tmp_path):
    environment = _worker_environment(tmp_path)
    assert environment["ROBOTWIN_PATH"] == str(tmp_path)
    assert environment["ASSETS_PATH"] == str(tmp_path)
    assert environment["PYTHONPATH"].split(os.pathsep)[0] == str(tmp_path)


def test_robotwin_worker_module_does_not_import_runtime_in_enactive_process() -> None:
    source = Path(worker.__file__).read_text(encoding="utf-8")
    prefix = source.split("def _serve", 1)[0]
    assert "from robotwin.envs.vector_env import VectorEnv" not in prefix
    assert "import sapien" not in prefix
    assert "import torch" not in prefix


def test_robotwin_camera_alias_depth_and_calibration_contract() -> None:
    observation = _canonical()
    assert list(observation["rgb_views"]) == ["head", "left_wrist", "right_wrist"]
    assert int(observation["rgb_views"]["head"][0, 0, 0]) == 1
    assert int(observation["rgb_views"]["left_wrist"][0, 0, 0]) == 2
    assert int(observation["rgb_views"]["right_wrist"][0, 0, 0]) == 3
    assert observation["source_depth_unit"] == "mm"
    assert observation["depth_unit"] == "m"
    assert observation["depth_scale_to_m"] == 0.001
    np.testing.assert_allclose(observation["depth_views"]["head"], 1.0)
    np.testing.assert_allclose(observation["depth_views"]["left_wrist"], 2.0)
    np.testing.assert_allclose(observation["depth_views"]["right_wrist"], 3.0)
    assert set(observation["camera_intrinsics_views"]) == {"head", "left_wrist", "right_wrist"}
    assert set(observation["camera_to_world_views"]) == {"head", "left_wrist", "right_wrist"}
    camera = _runtime_observation()["observation"]["head_camera"]
    camera_pose = np.asarray(camera["cam2world_gl"]) @ np.diag([1.0, -1.0, -1.0, 1.0])
    intrinsic_4 = np.eye(4)
    intrinsic_4[:3, :3] = camera["intrinsic_cv"]
    expected = camera_pose @ np.linalg.inv(intrinsic_4)
    np.testing.assert_allclose(observation["camera_to_world_views"]["head"], expected)
    depth = float(observation["depth_views"]["head"][1, 2])
    world = observation["camera_to_world_views"]["head"] @ np.array([2 * depth, depth, depth, 1.0])
    expected_camera = np.linalg.inv(camera["intrinsic_cv"]) @ np.array([2.0, 1.0, 1.0]) * depth
    expected_world = camera_pose @ np.r_[expected_camera, 1.0]
    np.testing.assert_allclose(world, expected_world)


def test_robotwin_complete_14d_state_and_dual_eef_are_preserved() -> None:
    observation = _canonical()
    state = _runtime_observation()["joint_action"]["vector"]
    np.testing.assert_array_equal(observation["proprio_state"], state)
    for arm, index in (("left", 6), ("right", 13)):
        pose = np.asarray(_runtime_observation()["endpose"][f"{arm}_endpose"])
        actual = observation["eef_poses"][arm]
        np.testing.assert_array_equal(actual["position_xyz"], pose[:3])
        np.testing.assert_array_equal(actual["quaternion_xyzw"], pose[[4, 5, 6, 3]])
        assert actual["gripper_normalized"] == state[index]
        assert actual["frame"] == "sapien_world"
    assert observation["manipulation_capabilities"]["dual_arm"] is True
    assert observation["manipulation_capabilities"]["grasp_macros"] is False
    assert "gripper_command" not in observation["manipulation_capabilities"]
    assert observation["manipulation_primitives"] == ["move_to", "rotate_wrist"]


def test_robotwin_observation_sequence_is_independent_of_native_action_count() -> None:
    observation = _canonical(observation_sequence=3, step=0, last_primitive_result={"arm": "left"})
    assert observation["step_id"] == 3
    assert observation["observation_sequence"] == 3
    assert observation["take_action_cnt"] == 0
    assert observation["last_primitive_result"] == {"arm": "left"}


def test_robotwin_action_order_dimension_and_gripper_semantics() -> None:
    assert worker._ACTION_SCHEMA[6] == "left_gripper_normalized_0_closed_1_open"
    assert worker._ACTION_SCHEMA[13] == "right_gripper_normalized_0_closed_1_open"
    action = _runtime_observation()["joint_action"]["vector"][None, :]
    np.testing.assert_array_equal(worker._validate_native_actions(action, np), action)
    with pytest.raises(ValueError, match=r"\[horizon, 14\]"):
        worker._validate_native_actions(np.zeros((1, 15)), np)
    action[0, 13] = 1.1
    np.testing.assert_array_equal(worker._validate_native_actions(action, np), action)


def test_robotwin_episode_identity_and_authoritative_success_contract() -> None:
    first = worker._episode_id("click_bell", "demo_clean", 0, 0)
    assert first == "robotwin:click_bell:demo_clean:seed-0000:trial-00"
    assert worker._episode_id("click_bell", "demo_clean", 0, 0) == first
    assert worker._episode_id("click_bell", "demo_clean", 1, 1) != first
    assert _canonical(info={"success": True})["task_success"] is True
    assert _canonical(info={"success": False, "reward": 1, "check_success": True})["task_success"] is False
    assert _canonical(info={})["task_success"] is False


def test_robotwin_no_privileged_ground_truth_leaks_into_canonical_observation() -> None:
    observation = _canonical()
    forbidden_tokens = ("object_pose", "bbox", "segmentation", "contact", "handle", "pointcloud")
    for key in observation:
        assert not any(token in key.casefold() for token in forbidden_tokens)
    assert set(observation) == worker._PLANNER_VISIBLE_KEYS


def test_native_prefix_stops_at_environment_termination_with_exact_count():
    class Env:
        def __init__(self): self.calls = []
        def step(self, actions):
            self.calls.append(actions.copy())
            return None, [0.], [len(self.calls) == 2], [False], [{'success': len(self.calls) == 2}]
    env = Env()
    actions = np.arange(56).reshape(4, 14)
    response = worker._step_native_chunk(env, actions, np)
    assert response[-1] == 2
    assert len(env.calls) == 2
    np.testing.assert_array_equal(env.calls[1], actions[None, 1:2])
