"""Unit tests for CaptureHandoffSkill (proprioceptive clamp/pull + panel calibration, zero scorer)."""

from __future__ import annotations

import unittest

import numpy as np

from src.contracts.pose import CaptureJawState, Pose
from src.contracts.robot import ArmSpec, Capabilities, GripperReading, HardwareSnapshot
from src.kinematics.serial_chain import SerialChain
from src.skills.capture_handoff import CaptureHandoffParams, CaptureHandoffSkill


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
                    "position": [0, 0, 0.2],
                    "rotation": eye,
                    "joint_index": 1,
                    "joint_position": [0, 0, 0],
                    "joint_axis": [0, 1, 0],
                },
                {
                    "position": [0, 0, 0.2],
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


class _FakeCapturePort:
    def __init__(self) -> None:
        self.chain = _chain()
        self.q = np.array([0.1, 0.2, -0.3, 0.0, 0.1, 0.0], dtype=float)
        self.t = 0.0
        self.jaws = CaptureJawState(
            jaw_contact=(False, False, False, False), pad_force_n=0.0
        )
        self.calibrated = False
        p_goal, _ = self.chain.forward(
            self.q + np.array([0.05, 0.0, 0.0, 0.0, 0.0, 0.0])
        )
        self.goal_pos = p_goal.tolist()

    def capabilities(self) -> Capabilities:
        return Capabilities(
            backend_name="mock_capture",
            frame_name="cubesat_bus",
            frame_epoch=0,
            arms=(ArmSpec(arm_id="capture"), ArmSpec(arm_id="operating")),
            active_arm="capture",
            control_hz=50.0,
            supports_joint_servo=True,
        )

    def serial_chain(self, arm_id=None):
        return self.chain

    def observe_hardware(self, cameras=None) -> HardwareSnapshot:
        p, r = self.chain.forward(self.q)
        return HardwareSnapshot(
            sim_time_s=self.t,
            frame_name="target_panel" if self.calibrated else "cubesat_bus",
            frame_epoch=1 if self.calibrated else 0,
            active_arm="operating" if self.calibrated else "capture",
            arm_poses={"capture": Pose.of(p, r), "operating": Pose.identity()},
            arm_joints={
                "capture": tuple(float(v) for v in self.q),
                "operating": (0.0,) * 6,
            },
            grippers={"capture": GripperReading(), "operating": GripperReading()},
            cameras={},
            capture_jaws=self.jaws,
            handoff_goal={
                "target_position_service_m": self.goal_pos,
                "target_orientation_service_wxyz": [1.0, 0.0, 0.0, 0.0],
            },
        )

    def step_capture_arm_8d(
        self, capture_action_rows_8d, *, operating_prepark_rows_7d=None
    ) -> HardwareSnapshot:
        for row in capture_action_rows_8d:
            self.q = np.asarray(row[:6], dtype=float)
            self.t += 0.02
            if row[7] <= 0.6:
                self.jaws = CaptureJawState(
                    jaw_contact=(True, True, True, True), pad_force_n=6.8
                )
        return self.observe_hardware()

    def complete_handoff_and_calibrate_panel(self):
        self.calibrated = True
        return self.observe_hardware(), {
            "panel_frame_source": "wrist_rgbd_3dof_plane",
            "frame_epoch": 1,
        }

    def move_cartesian(self, goal, **kwargs):
        raise NotImplementedError

    def step_joint_targets(self, joint_rows, **kwargs):
        return self.observe_hardware()

    def actuate_gripper(self, state, **kwargs):
        return self.observe_hardware()

    def wait_seconds(self, seconds):
        self.t += seconds
        return self.observe_hardware()

    def go_home(self):
        raise NotImplementedError


class TestCaptureHandoffSkill(unittest.TestCase):
    def test_grasp_and_pull_succeed_purely_from_proprioception(self) -> None:
        port = _FakeCapturePort()
        skill = CaptureHandoffSkill()

        # Grasp before align fails precondition when no jaws are in contact
        err_grasp = skill.check_precondition(
            CaptureHandoffParams(phase="grasp"),
            port.observe_hardware(),
            port.capabilities(),
        )
        self.assertIsNotNone(err_grasp)

        # Pull before grasp fails precondition
        err = skill.check_precondition(
            CaptureHandoffParams(phase="pull"),
            port.observe_hardware(),
            port.capabilities(),
        )
        self.assertIsNotNone(err)

        # Grasp closes jaws and achieves preload
        r_grasp = skill.execute(
            CaptureHandoffParams(phase="grasp", hold_duration_s=0.1, max_steps=300),
            port,
        )
        self.assertEqual(r_grasp.outcome, "completed")
        self.assertEqual(r_grasp.stop_reason, "four_jaw_clamped_and_preloaded")
        self.assertEqual(r_grasp.metrics["jaws_in_contact"], 4)

        # Pull stabilizes and triggers post-park 3-DoF panel calibration
        r_pull = skill.execute(
            CaptureHandoffParams(phase="pull", hold_duration_s=0.1, max_steps=300), port
        )
        self.assertEqual(r_pull.outcome, "completed")
        self.assertEqual(r_pull.stop_reason, "handoff_stabilized_and_panel_calibrated")
        self.assertEqual(r_pull.metrics["panel_frame_source"], "wrist_rgbd_3dof_plane")

    def test_align_idempotent_at_seat_and_fails_fast_when_not_visible(self) -> None:
        port = _FakeCapturePort()
        skill = CaptureHandoffSkill()

        # Without a visible docking interface, align fails fast cleanly instead of burning max_steps
        r_miss = skill.execute(
            CaptureHandoffParams(phase="align", max_steps=1000), port
        )
        self.assertEqual(r_miss.outcome, "stalled")
        self.assertEqual(r_miss.stop_reason, "target_not_visible")
        self.assertLessEqual(r_miss.executed_steps, 160)

        # Once locked at seat, a redundant align returns completed immediately (Bug #8)
        p0, r0 = port.chain.forward(port.q)
        skill._locked_pos_m = p0 - 0.006 * r0[:, 2]
        skill._locked_rot = r0.copy()
        r_idem = skill.execute(CaptureHandoffParams(phase="align", max_steps=500), port)
        self.assertEqual(r_idem.outcome, "completed")
        self.assertEqual(r_idem.stop_reason, "already_aligned_at_seat")
        self.assertEqual(r_idem.executed_steps, 0)

    def test_switch_worksurface_delegates_to_worksurface_port(self) -> None:
        from src.contracts.pose import Pose
        from src.contracts.robot import (
            ArmSpec,
            Capabilities,
            GripperReading,
            HardwareSnapshot,
        )

        class _WorksurfaceMockPort:
            def __init__(self) -> None:
                self.frame = "target_panel"
                self.epoch = 1
                self.switched_to: list[str] = []

            def capabilities(self) -> Capabilities:
                return Capabilities(
                    backend_name="mock",
                    frame_name=self.frame,
                    frame_epoch=self.epoch,
                    arms=(ArmSpec(arm_id="capture"), ArmSpec(arm_id="operating")),
                    active_arm="operating",
                    supports_joint_servo=True,
                    available_worksurfaces=("target_panel", "service_panel"),
                )

            def observe_hardware(self, cameras=None) -> HardwareSnapshot:
                return HardwareSnapshot(
                    sim_time_s=1.0,
                    frame_name=self.frame,
                    frame_epoch=self.epoch,
                    active_arm="operating",
                    arm_poses={"operating": Pose.identity()},
                    arm_joints={"operating": (0.0,) * 6},
                    grippers={
                        "operating": GripperReading(opening_m=0.04, commanded="close")
                    },
                    cameras={},
                )

            def serial_chain(self, arm_id=None):
                return None

            def move_cartesian(self, *args, **kwargs):
                raise NotImplementedError

            def step_joint_targets(self, *args, **kwargs):
                raise NotImplementedError

            def actuate_gripper(self, *args, **kwargs):
                raise NotImplementedError

            def wait_seconds(self, seconds: float):
                return self.observe_hardware()

            def go_home(self):
                raise NotImplementedError

            def available_worksurfaces(self):
                return ("target_panel", "service_panel")

            def switch_worksurface(self, worksurface: str):
                self.switched_to.append(worksurface)
                self.frame = worksurface
                self.epoch += 1
                return self.observe_hardware(), {
                    "worksurface": worksurface,
                    "frame_epoch": self.epoch,
                    "executed_steps": 45,
                    "aborted": False,
                }

        port = _WorksurfaceMockPort()
        skill = CaptureHandoffSkill()
        params = CaptureHandoffParams(
            phase="switch_worksurface", worksurface="service_panel"
        )
        self.assertIsNone(
            skill.check_precondition(
                params, port.observe_hardware(), port.capabilities()
            )
        )
        receipt = skill.execute(params, port)  # type: ignore[arg-type]
        self.assertEqual(receipt.outcome, "completed")
        self.assertEqual(port.switched_to, ["service_panel"])
        self.assertEqual(receipt.metrics["worksurface"], "service_panel")
        self.assertEqual(receipt.metrics["frame_epoch"], 2)


if __name__ == "__main__":
    unittest.main()
