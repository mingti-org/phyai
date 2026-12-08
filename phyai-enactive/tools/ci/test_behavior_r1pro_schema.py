"""Offline contract tests for the official BEHAVIOR R1Pro schema adapter."""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from enactive.runtime.simulator.behavior import schema as behavior_schema
from enactive.runtime.simulator.behavior.schema import (
    R1PRO_ACTION_SLICES,
    R1PRO_CAMERA_INTRINSICS,
    R1PRO_CAMERA_ORDER,
    R1PRO_PROPRIO_SLICES,
    R1ProSchemaError,
    adapt_r1pro_observation,
    canonicalize_r1pro_rgba,
    extract_r1pro_state,
    join_r1pro_action,
    split_r1pro_action,
    split_r1pro_camera_poses,
    split_r1pro_proprio,
)


def _official_observation_fixture() -> dict[str, np.ndarray]:
    observation = {
        "robot_r1::proprio": np.arange(61, dtype=np.float32),
        "robot_r1::cam_rel_poses": np.arange(21, dtype=np.float32),
    }
    camera_shapes = {
        "robot_r1:zed_link:Camera:0": (720, 720),
        "robot_r1:left_realsense_link:Camera:0": (480, 480),
        "robot_r1:right_realsense_link:Camera:0": (480, 480),
    }
    for sensor_name, shape in camera_shapes.items():
        observation[f"robot_r1::{sensor_name}::rgb"] = np.zeros((*shape, 4), dtype=np.uint8)
        observation[f"robot_r1::{sensor_name}::depth_linear"] = np.zeros(shape, dtype=np.float32)
    return observation


def test_r1pro_rgba_to_rgb_preserves_native_resolution() -> None:
    observation = _official_observation_fixture()
    head_key = "robot_r1::robot_r1:zed_link:Camera:0::rgb"
    head_depth_key = "robot_r1::robot_r1:zed_link:Camera:0::depth_linear"
    observation[head_key][..., 0] = 17
    observation[head_key][..., 3] = 255
    observation[head_depth_key][0, 0] = np.float32(1.25)

    adapted = adapt_r1pro_observation(observation)

    assert adapted.head_rgb.shape == (720, 720, 3)
    assert adapted.left_wrist_rgb.shape == (480, 480, 3)
    assert adapted.right_wrist_rgb.shape == (480, 480, 3)
    assert adapted.head_rgb.dtype == np.uint8
    assert np.all(adapted.head_rgb[..., 0] == 17)
    assert adapted.head_rgb.flags.c_contiguous
    assert adapted.head_depth.shape == (720, 720)
    assert adapted.head_depth is observation[head_depth_key]
    assert adapted.head_depth.dtype == np.float32
    assert adapted.head_depth[0, 0] == np.float32(1.25)
    assert adapted.left_wrist_depth.shape == (480, 480)
    assert adapted.right_wrist_depth.shape == (480, 480)
    for camera, calibration in adapted.camera_calibrations.items():
        np.testing.assert_array_equal(calibration.intrinsics, R1PRO_CAMERA_INTRINSICS[camera])


def test_r1pro_raw_proprio_requires_61d() -> None:
    with pytest.raises(R1ProSchemaError, match=r"shape \(61,\)"):
        split_r1pro_proprio(np.zeros(60, dtype=np.float32))


def test_r1pro_proprio_named_slices() -> None:
    raw = np.arange(61, dtype=np.float32)
    proprio = split_r1pro_proprio(raw)

    assert tuple(R1PRO_PROPRIO_SLICES) == (
        "base_qvel",
        "arm_left_qpos",
        "arm_left_qvel",
        "eef_left_pos",
        "eef_left_quat",
        "gripper_left_qpos",
        "gripper_left_qvel",
        "arm_right_qpos",
        "arm_right_qvel",
        "eef_right_pos",
        "eef_right_quat",
        "gripper_right_qpos",
        "gripper_right_qvel",
        "trunk_qpos",
        "trunk_qvel",
    )
    for name, index in R1PRO_PROPRIO_SLICES.items():
        np.testing.assert_array_equal(getattr(proprio, name), raw[index])
    np.testing.assert_array_equal(proprio.raw, raw)


def test_r1pro_state_is_23d() -> None:
    state = extract_r1pro_state(np.arange(61, dtype=np.float32))

    assert state.shape == (23,)
    assert state.dtype == np.float32


def test_r1pro_state_matches_official_transform() -> None:
    raw = np.arange(61, dtype=np.float32)
    expected = np.concatenate(
        (
            raw[0:3],
            raw[53:57],
            raw[3:10],
            raw[24:26].sum(keepdims=True),
            raw[28:35],
            raw[49:51].sum(keepdims=True),
        )
    )

    np.testing.assert_array_equal(extract_r1pro_state(raw), expected)


def test_r1pro_camera_pose_layout() -> None:
    raw = np.arange(21, dtype=np.float32)
    poses = split_r1pro_camera_poses(raw)

    assert tuple(poses) == R1PRO_CAMERA_ORDER == ("left_wrist", "right_wrist", "head")
    np.testing.assert_array_equal(poses["left_wrist"].position_xyz, raw[0:3])
    np.testing.assert_array_equal(poses["left_wrist"].quaternion_xyzw, raw[3:7])
    np.testing.assert_array_equal(poses["right_wrist"].position_xyz, raw[7:10])
    np.testing.assert_array_equal(poses["right_wrist"].quaternion_xyzw, raw[10:14])
    np.testing.assert_array_equal(poses["head"].position_xyz, raw[14:17])
    np.testing.assert_array_equal(poses["head"].quaternion_xyzw, raw[17:21])


def test_r1pro_action_requires_23d() -> None:
    with pytest.raises(R1ProSchemaError, match=r"shape \(23,\)"):
        split_r1pro_action(np.zeros(22, dtype=np.float32))


def test_r1pro_action_split_join_round_trip() -> None:
    action = np.linspace(-1.0, 1.0, 23, dtype=np.float64)
    split = split_r1pro_action(action)

    assert tuple(R1PRO_ACTION_SLICES) == (
        "base",
        "torso",
        "left_arm",
        "left_gripper",
        "right_arm",
        "right_gripper",
    )
    np.testing.assert_array_equal(join_r1pro_action(split), action)


def test_r1pro_rejects_wrong_camera_channels() -> None:
    with pytest.raises(R1ProSchemaError, match=r"shape \(720, 720, 4\)"):
        canonicalize_r1pro_rgba(np.zeros((720, 720, 3), dtype=np.uint8), "head")


def test_r1pro_adapter_contains_no_task_specific_contract() -> None:
    source = inspect.getsource(behavior_schema).lower()

    for forbidden in ("turning_on_radio", "bddl", "scene graph", "object pose", "waypoint"):
        assert forbidden not in source


@pytest.mark.parametrize('field', ['robot_r1::proprio', 'robot_r1::cam_rel_poses'])
def test_nonfinite_native_state_is_rejected(field):
    observation = _official_observation_fixture()
    observation[field][0] = np.nan
    with pytest.raises(R1ProSchemaError, match='finite'):
        adapt_r1pro_observation(observation)


def test_gripper_primitive_uses_canonical_argument_and_other_arm_hold():
    from enactive.runtime.simulator.behavior.analytic import BehaviorGripperPrimitive
    from enactive.runtime.simulator.behavior.schema import build_r1pro_hold_action
    raw = np.zeros(61, np.float32)
    raw[24:26] = raw[49:51] = .025
    hold = build_r1pro_hold_action(raw)
    primitive = BehaviorGripperPrimitive.from_decision('set_gripper', {'arm': 'left', 'gripper': 1., 'steps': 2}, raw)
    action = primitive.next_action(hold)
    np.testing.assert_array_equal(action[15:], hold[15:])
    assert action[14] == 1.
    with pytest.raises(ValueError, match='accepts only'):
        BehaviorGripperPrimitive.from_decision('set_gripper', {'arm': 'left', 'command': 1.}, raw)
    with pytest.raises(ValueError, match='integer'):
        BehaviorGripperPrimitive.from_decision('release', {'arm': 'right', 'max_steps': True}, raw)
