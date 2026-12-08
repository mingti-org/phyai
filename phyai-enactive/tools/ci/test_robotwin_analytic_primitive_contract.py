"""No-runtime unit contracts for RoboTwin arm-specific analytic primitives."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from enactive.runtime.simulator.robotwin_worker import _execute_move_to, _execute_rotate_wrist


def _wxyz_from_yaw(yaw: float) -> np.ndarray:
    xyzw = Rotation.from_rotvec([0.0, 0.0, yaw]).as_quat()
    return xyzw[[3, 0, 1, 2]]


class _FakeTask:
    def __init__(self) -> None:
        self.poses = {
            "left": np.array([0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0]),
            "right": np.array([0.4, 0.5, 0.6, 1.0, 0.0, 0.0, 0.0]),
        }
        self.calls: list[str] = []
        self.targets: dict[str, np.ndarray] = {}

    def get_arm_pose(self, arm: str):
        return self.poses[arm].copy()

    def left_move_to_pose(self, pose):
        self.calls.append("left_plan_path")
        self.targets["left"] = np.asarray(pose)
        return {"status": "Success", "position": np.zeros((1, 6)), "velocity": np.zeros((1, 6))}

    def right_move_to_pose(self, pose):
        self.calls.append("right_plan_path")
        self.targets["right"] = np.asarray(pose)
        return {"status": "Success", "position": np.zeros((1, 6)), "velocity": np.zeros((1, 6))}

    def take_dense_action(self, control):
        self.calls.append("take_dense_action")
        selected = "left" if control["left_arm"] is not None else "right"
        assert control[("right" if selected == "left" else "left") + "_arm"] is None
        self.poses[selected] = self.targets[selected].copy()
        return True


def test_left_move_uses_only_left_planner_and_holds_right() -> None:
    task = _FakeTask()
    result = _execute_move_to(task, {"arm": "left", "xyz": [0.12, 0.22, 0.34]}, np)
    assert task.calls == ["left_plan_path", "take_dense_action"]
    assert result["arm"] == "left" and result["converged"] is True
    assert result["other_arm_position_drift_m"] == 0.0
    np.testing.assert_array_equal(result["final_eef_pose"][3:], [1.0, 0.0, 0.0, 0.0])


def test_right_move_uses_only_right_planner_and_holds_left() -> None:
    task = _FakeTask()
    result = _execute_move_to(task, {"arm": "right", "xyz": [0.42, 0.52, 0.64]}, np)
    assert task.calls == ["right_plan_path", "take_dense_action"]
    assert result["arm"] == "right" and result["converged"] is True
    assert result["other_arm_position_drift_m"] == 0.0


def test_left_rotate_uses_absolute_world_yaw_wxyz_and_holds_xyz() -> None:
    task = _FakeTask()
    task.poses["left"][3:] = _wxyz_from_yaw(3.0)
    start_xyz = task.poses["left"][:3].copy()
    result = _execute_rotate_wrist(task, {"arm": "left", "target_yaw": -3.0}, np)

    assert task.calls == ["left_plan_path", "take_dense_action"]
    np.testing.assert_array_equal(task.targets["left"][:3], start_xyz)
    assert result["wrapped_yaw_correction_rad"] == pytest.approx(2 * np.pi - 6.0)
    assert result["final_yaw_rad"] == pytest.approx(-3.0)
    assert result["yaw_error_rad"] == pytest.approx(0.0, abs=1e-12)
    assert result["position_drift_m"] == 0.0
    assert result["other_arm_position_drift_m"] == 0.0
    assert result["converged"] is True


def test_right_rotate_submits_wxyz_and_never_plans_left() -> None:
    task = _FakeTask()
    result = _execute_rotate_wrist(task, {"arm": "right", "target_yaw": np.pi / 2}, np)

    assert task.calls == ["right_plan_path", "take_dense_action"]
    expected_wxyz = np.array([np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)])
    np.testing.assert_allclose(task.targets["right"][3:], expected_wxyz, atol=1e-12)
    np.testing.assert_allclose(result["target_eef_pose"][3:], expected_wxyz, atol=1e-6)
    assert result["arm"] == "right"
    assert result["other_arm"] == "left"


def test_rotate_rejects_invalid_arm_and_nonfinite_target_without_task_semantics() -> None:
    task = _FakeTask()
    with pytest.raises(ValueError, match="arm='left' or arm='right'"):
        _execute_rotate_wrist(task, {"arm": "", "target_yaw": 0.1}, np)
    with pytest.raises(ValueError, match="finite target_yaw"):
        _execute_rotate_wrist(task, {"arm": "left", "target_yaw": np.nan}, np)

    result = _execute_rotate_wrist(task, {"arm": "left", "target_yaw": 0.1}, np)
    forbidden = {"active_arm", "tap_ready", "contact_ready", "orientation_good", "should_vla", "should_retry"}
    assert forbidden.isdisjoint(result)


def main() -> None:
    test_left_move_uses_only_left_planner_and_holds_right()
    test_right_move_uses_only_right_planner_and_holds_left()
    test_left_rotate_uses_absolute_world_yaw_wxyz_and_holds_xyz()
    test_right_rotate_submits_wxyz_and_never_plans_left()
    test_rotate_rejects_invalid_arm_and_nonfinite_target_without_task_semantics()
    print("ROBOTWIN_ANALYTIC_PRIMITIVE_CONTRACT_PASS=true")


if __name__ == "__main__":
    main()


@pytest.mark.parametrize('fn,args', [
    (_execute_move_to, {'arm': 'left', 'xyz': [0.,0.,0.], 'step_clip': .01}),
    (_execute_rotate_wrist, {'arm': 'right', 'target_yaw': 0., 'delta_yaw': 1.}),
])
def test_native_primitives_reject_unsupported_knobs(fn, args):
    task = _FakeTask()
    with pytest.raises(ValueError, match='does not support'):
        fn(task, args, np)
    assert not task.calls
