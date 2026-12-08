"""Unit tests for AlignmentMoveSkill and LinearPullPushSkill."""

from __future__ import annotations

import unittest

import numpy as np

from src.contracts.pose import Pose, WrenchSample, WrenchWindow
from src.contracts.robot import (
    ArmSpec,
    Capabilities,
    CartesianMoveResult,
    GripperReading,
    HardwareSnapshot,
)
from src.kinematics.serial_chain import SerialChain
from src.skills.alignment_move import AlignmentMoveParams, AlignmentMoveSkill
from src.skills.linear_pull_push import LinearPullPushParams, LinearPullPushSkill
from src.skills.registry import build_skill_registry


def _chain() -> SerialChain:
    eye = np.eye(3).tolist()
    return SerialChain.from_declaration(
        {
            "schema": "serial_chain_fk_v1",
            "joint_names": [f"j{i}" for i in range(6)],
            "segments": [
                {
                    "position": [0, 0, 0.1],
                    "rotation": eye,
                    "joint_index": 0,
                    "joint_position": [0, 0, 0],
                    "joint_axis": [0, 0, 1],
                },
                {
                    "position": [0, 0, 0.25],
                    "rotation": eye,
                    "joint_index": 1,
                    "joint_position": [0, 0, 0],
                    "joint_axis": [0, 1, 0],
                },
                {
                    "position": [0, 0, 0.25],
                    "rotation": eye,
                    "joint_index": 2,
                    "joint_position": [0, 0, 0],
                    "joint_axis": [0, 1, 0],
                },
                {
                    "position": [0, 0, 0.1],
                    "rotation": eye,
                    "joint_index": 3,
                    "joint_position": [0, 0, 0],
                    "joint_axis": [1, 0, 0],
                },
                {
                    "position": [0, 0, 0.1],
                    "rotation": eye,
                    "joint_index": 4,
                    "joint_position": [0, 0, 0],
                    "joint_axis": [0, 1, 0],
                },
                {
                    "position": [0, 0, 0.05],
                    "rotation": eye,
                    "joint_index": 5,
                    "joint_position": [0, 0, 0],
                    "joint_axis": [0, 0, 1],
                },
                {"position": [0, 0, 0.05], "rotation": eye, "joint_index": None},
            ],
        }
    )


class _CompliantPort:
    def __init__(self, *, hard_stop_z_m: float = 10.0) -> None:
        self.chain = _chain()
        self.q = np.array([0.1, 0.4, -0.6, 0.0, 0.2, 0.0], dtype=float)
        self.t = 0.0
        self.hard_stop_z_m = hard_stop_z_m
        self.force = (0.0, 0.0, 0.0)

    def capabilities(self) -> Capabilities:
        return Capabilities(
            backend_name="mock",
            arms=(ArmSpec(arm_id="main"),),
            active_arm="main",
            control_hz=50.0,
            has_wrist_wrench=True,
            supports_joint_servo=True,
        )

    def serial_chain(self, arm_id=None):
        return self.chain

    def observe_hardware(self, cameras=None) -> HardwareSnapshot:
        p, r = self.chain.forward(self.q)
        sample = WrenchSample(
            timestamp_ns=int(self.t * 1e9),
            force_n=self.force,
            torque_nm=(0.0, 0.0, 0.0),
        )
        return HardwareSnapshot(
            sim_time_s=self.t,
            frame_name="cubesat_bus",
            frame_epoch=0,
            active_arm="main",
            arm_poses={"main": Pose.of(p, r)},
            arm_joints={"main": tuple(float(v) for v in self.q)},
            grippers={"main": GripperReading(opening_m=0.025, commanded="close")},
            cameras={},
            wrist_wrench=WrenchWindow.from_samples("cubesat_bus", (sample,)),
        )

    def move_cartesian(
        self,
        goal,
        *,
        linear_speed_m_s,
        angular_speed_rad_s,
        stop_on_contact=False,
        contact_force_limit_n=None,
        contact_torque_limit_nm=None,
    ):
        before = self.observe_hardware().active_pose()
        self.t += 0.4
        self.force = (0.0, 0.0, float(contact_force_limit_n or 8.0) + 1.0)
        return CartesianMoveResult(
            outcome="contact_stopped" if stop_on_contact else "completed",
            pose_before=before,
            pose_after=before.moved([0.0, 0.0, -0.015]),
            moved_m=0.015,
            along_axis_m=0.015,
            lateral_m=0.0,
            turned_rad=0.0,
            elapsed_s=0.4,
            executed_steps=20,
            abort_reason="contact_force_limit" if stop_on_contact else "",
            peak_force_n=self.force[2],
        )

    def step_joint_targets(self, joint_rows, *, gripper_opening_norm=None):
        for row in joint_rows:
            self.q = np.asarray(row[:6], dtype=float)
            self.t += 0.02
            p, _ = self.chain.forward(self.q)
            if p[2] >= self.hard_stop_z_m:
                self.force = (0.0, 0.0, -25.0)
            else:
                self.force = (0.0, 0.0, -2.0)
        return self.observe_hardware()

    def actuate_gripper(self, state, **kwargs):
        return self.observe_hardware()

    def wait_seconds(self, seconds):
        self.t += seconds
        return self.observe_hardware()

    def go_home(self):
        raise NotImplementedError


class TestAlignmentAndPullPushSkills(unittest.TestCase):
    def test_registry_builds_all_five_skills(self) -> None:
        reg = build_skill_registry(
            (
                "capture_handoff",
                "alignment_move",
                "linear_pull_push",
                "keyed_insertion",
                "fastener_actuation",
            )
        )
        self.assertEqual(len(reg.names()), 5)
        self.assertEqual(len(reg.specs()), 5)

    def test_alignment_move_stops_on_contact_and_unloads(self) -> None:
        port = _CompliantPort()
        skill = AlignmentMoveSkill()
        receipt = skill.execute(
            AlignmentMoveParams(direction="down", distance_mm=40.0, force_limit_n=6.0),
            port,
        )
        self.assertEqual(receipt.outcome, "contact_stopped")
        self.assertTrue(receipt.metrics["contact_detected"])
        self.assertGreater(receipt.executed_steps, 20)

    def test_linear_pull_push_stops_on_axial_force_limit(self) -> None:
        port = _CompliantPort()
        p0 = port.observe_hardware().active_pose().position_m
        port.hard_stop_z_m = float(p0[2]) + 0.015
        skill = LinearPullPushSkill()
        receipt = skill.execute(
            LinearPullPushParams(
                direction="up", max_distance_mm=80.0, axial_force_limit_n=20.0
            ),
            port,
        )
        self.assertEqual(receipt.outcome, "force_limited")
        self.assertEqual(receipt.stop_reason, "axial_force_limit")
        self.assertGreater(receipt.along_axis_mm, 5.0)
        self.assertIn("end_force_n", receipt.metrics)
        self.assertFalse(receipt.metrics["disengaged"])

    def test_linear_pull_push_clamps_smoothly_at_workspace_ceiling(self) -> None:
        port = _CompliantPort()
        p0 = port.observe_hardware().active_pose().position_m
        ceiling = float(p0[2]) + 0.03

        def _caps_with_ceiling() -> Capabilities:
            return Capabilities(
                backend_name="mock",
                arms=(ArmSpec(arm_id="main"),),
                active_arm="main",
                control_hz=50.0,
                has_table=True,
                table_z_m=0.0,
                floor_above_table_m=-0.015,
                ceiling_above_table_m=ceiling,
                has_wrist_wrench=True,
                supports_joint_servo=True,
            )

        port.capabilities = _caps_with_ceiling  # type: ignore[method-assign]
        skill = LinearPullPushSkill()
        receipt = skill.execute(
            LinearPullPushParams(
                direction="up", max_distance_mm=120.0, axial_force_limit_n=35.0
            ),
            port,
        )
        self.assertEqual(receipt.outcome, "limited")
        self.assertEqual(receipt.stop_reason, "workspace_ceiling_limit")
        self.assertLessEqual(receipt.along_axis_mm, 36.0)


if __name__ == "__main__":
    unittest.main()
