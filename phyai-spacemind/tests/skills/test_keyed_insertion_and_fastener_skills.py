"""Unit tests for KeyedInsertionSkill and FastenerActuationSkill."""

from __future__ import annotations

import math
import unittest

import numpy as np

from src.contracts.pose import Pose, WrenchSample, WrenchWindow
from src.contracts.robot import ArmSpec, Capabilities, GripperReading, HardwareSnapshot
from src.kinematics.serial_chain import SerialChain
from src.skills.fastener_actuation import (
    FastenerActuationParams,
    FastenerActuationSkill,
)
from src.skills.keyed_insertion import KeyedInsertionParams, KeyedInsertionSkill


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


class _ForceSkillPort:
    def __init__(self, *, q_init: np.ndarray, torque_spike_at_step: int = 9999) -> None:
        self.chain = _chain()
        self.q = q_init.copy()
        self.t = 0.0
        self.step_count = 0
        self.torque_spike_at_step = torque_spike_at_step
        self.gripper_actions: list[str] = []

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
        tz = 2.5 if self.step_count >= self.torque_spike_at_step else 0.1
        sample = WrenchSample(
            timestamp_ns=int(self.t * 1e9),
            force_n=(0.0, 0.0, 2.0),
            torque_nm=(0.0, 0.0, tz),
        )
        return HardwareSnapshot(
            sim_time_s=self.t,
            frame_name="cubesat_bus",
            frame_epoch=0,
            active_arm="main",
            arm_poses={"main": Pose.of(p, r)},
            arm_joints={"main": tuple(float(v) for v in self.q)},
            grippers={"main": GripperReading(opening_m=0.02, commanded="close")},
            cameras={},
            wrist_wrench=WrenchWindow.from_samples("cubesat_bus", (sample,)),
        )

    def step_joint_targets(self, joint_rows, *, gripper_opening_norm=None):
        for row in joint_rows:
            self.q = np.asarray(row[:6], dtype=float)
            self.t += 0.02
            self.step_count += 1
        return self.observe_hardware()

    def actuate_gripper(self, state, **kwargs):
        self.gripper_actions.append(state)
        self.t += 0.1
        return self.observe_hardware()

    def wait_seconds(self, seconds):
        self.t += seconds
        return self.observe_hardware()

    def move_cartesian(self, goal, **kwargs):
        raise NotImplementedError

    def go_home(self):
        raise NotImplementedError


class TestKeyedInsertionAndFastenerSkills(unittest.TestCase):
    def test_keyed_insertion_advances_to_target_depth(self) -> None:
        port = _ForceSkillPort(q_init=np.array([0.1, 0.4, -0.6, 0.0, 0.2, 0.0]))
        skill = KeyedInsertionSkill()
        receipt = skill.execute(
            KeyedInsertionParams(
                direction="down", max_insertion_mm=10.0, timeout_s=4.0
            ),
            port,
        )
        self.assertEqual(receipt.outcome, "completed")
        self.assertGreater(receipt.metrics["loaded_window_descent_mm"], 8.0)

    def test_fastener_axial_rotate_auto_ratchets_near_joint_limit(self) -> None:
        port = _ForceSkillPort(
            q_init=np.array([0.1, 0.4, -0.6, 0.0, 0.2, math.pi - 0.1])
        )
        skill = FastenerActuationSkill()
        receipt = skill.execute(
            FastenerActuationParams(
                mode="axial_rotate", angle_deg=45.0, sense="ccw", allow_ratchet=True
            ),
            port,
        )
        self.assertEqual(receipt.outcome, "completed")
        self.assertGreaterEqual(receipt.metrics["ratchet_cycles"], 1)
        self.assertIn("open", port.gripper_actions)
        self.assertIn("close", port.gripper_actions)

    def test_fastener_hinge_arc_stops_on_endstop_torque(self) -> None:
        port = _ForceSkillPort(
            q_init=np.array([0.1, 0.4, -0.6, 0.0, 0.2, 0.0]), torque_spike_at_step=15
        )
        skill = FastenerActuationSkill()
        receipt = skill.execute(
            FastenerActuationParams(
                mode="hinge_arc",
                direction="forward",
                angle_deg=90.0,
                torque_limit_nm=1.5,
            ),
            port,
        )
        self.assertEqual(receipt.outcome, "force_limited")
        self.assertEqual(receipt.stop_reason, "hinge_endstop_torque")

    def test_keyed_insertion_preserves_entry_contact_force_above_bias(self) -> None:
        snap0 = _ForceSkillPort(
            q_init=np.array([0.1, 0.4, -0.6, 0.0, 0.2, 0.0])
        ).observe_hardware()
        high_contact = WrenchWindow.from_samples(
            "cubesat_bus",
            (
                WrenchSample(
                    timestamp_ns=0, force_n=(0.0, 0.0, 5.2), torque_nm=(0.0, 0.0, 0.0)
                ),
            ),
        )
        snap_contact = HardwareSnapshot(
            sim_time_s=0.0,
            frame_name=snap0.frame_name,
            frame_epoch=0,
            active_arm="main",
            arm_poses=snap0.arm_poses,
            arm_joints=snap0.arm_joints,
            grippers=snap0.grippers,
            cameras={},
            wrist_wrench=high_contact,
        )
        tare = KeyedInsertionSkill._entry_tare(snap_contact)
        self.assertTrue(np.allclose(tare.force_bias_n, 0.0))

    def test_keyed_insertion_tolerates_elastic_cantilever_deflection_and_seats(
        self,
    ) -> None:
        class _ElasticWorkpiecePort(_ForceSkillPort):
            def __init__(self) -> None:
                super().__init__(q_init=np.array([0.1, 0.4, -0.6, 0.0, 0.2, 0.0]))
                p0, _ = self.chain.forward(self.q)
                self.z0 = float(p0[2])
                self.x0 = float(p0[0])
                self.seated = False

            def observe_hardware(self, cameras=None) -> HardwareSnapshot:
                p, r = self.chain.forward(self.q)
                dz = max(0.0, self.z0 - float(p[2]))
                # First 55mm is bore travel (light 4N drag), then hard seat stop with elastic cantilever flex
                if dz < 0.055:
                    fz = 3.0 if dz > 0.002 else 0.0
                    fx = 0.0
                else:
                    comp = dz - 0.055
                    fz = min(35.0, 3.0 + 1800.0 * comp)
                    # Simulate cantilevered workpiece shifting +1.5mm/N in +X relative to entry axis
                    target_x = self.x0 + 0.0015 * fz
                    fx = float(np.clip((target_x - float(p[0])) * 400.0, -8.0, 8.0))
                sample = WrenchSample(
                    timestamp_ns=int(self.t * 1e9),
                    force_n=(fx, 0.0, fz),
                    torque_nm=(0.0, 0.0, 0.0),
                )
                return HardwareSnapshot(
                    sim_time_s=self.t,
                    frame_name="target_panel",
                    frame_epoch=0,
                    active_arm="main",
                    arm_poses={"main": Pose.of(p, r)},
                    arm_joints={"main": tuple(float(v) for v in self.q)},
                    grippers={
                        "main": GripperReading(opening_m=0.046, commanded="close")
                    },
                    cameras={},
                    wrist_wrench=WrenchWindow.from_samples("target_panel", (sample,)),
                )

        port = _ElasticWorkpiecePort()
        skill = KeyedInsertionSkill()
        receipt = skill.execute(
            KeyedInsertionParams(
                direction="down",
                max_insertion_mm=95.0,
                axial_preload_n=7.5,
                timeout_s=15.0,
            ),
            port,
        )
        self.assertEqual(receipt.outcome, "completed")
        self.assertEqual(receipt.stop_reason, "seated_loaded_stop")
        self.assertGreater(receipt.metrics["loaded_window_descent_mm"], 50.0)

    def test_keyed_insertion_spiral_finds_offset_bore_without_false_rim_seat_push(
        self,
    ) -> None:
        class _OffsetBoreElasticPort(_ForceSkillPort):
            def __init__(self) -> None:
                super().__init__(q_init=np.array([0.1, 0.4, -0.6, 0.0, 0.2, 0.0]))
                p0, _ = self.chain.forward(self.q)
                self.z0 = float(p0[2])
                self.hole_xy = np.array(
                    [float(p0[0]) + 0.005, float(p0[1])], dtype=float
                )

            def observe_hardware(self, cameras=None) -> HardwareSnapshot:
                p, r = self.chain.forward(self.q)
                dz = max(0.0, self.z0 - float(p[2]))
                radial_err = float(np.linalg.norm(p[:2] - self.hole_xy))
                if radial_err > 0.0025 and dz < 0.015:
                    fz = min(40.0, 830.0 * dz)
                    fx, fy = 0.0, 0.0
                elif dz < 0.055:
                    fz = 0.5
                    fx = float(
                        np.clip((self.hole_xy[0] - float(p[0])) * 200.0, -5.0, 5.0)
                    )
                    fy = float(
                        np.clip((self.hole_xy[1] - float(p[1])) * 200.0, -5.0, 5.0)
                    )
                else:
                    fz = min(40.0, 20.0 + 1800.0 * (dz - 0.055))
                    fx, fy = 0.0, 0.0
                sample = WrenchSample(
                    timestamp_ns=int(self.t * 1e9),
                    force_n=(fx, fy, fz),
                    torque_nm=(0.0, 0.0, 0.0),
                )
                return HardwareSnapshot(
                    sim_time_s=self.t,
                    frame_name="target_panel",
                    frame_epoch=0,
                    active_arm="main",
                    arm_poses={"main": Pose.of(p, r)},
                    arm_joints={"main": tuple(float(v) for v in self.q)},
                    grippers={
                        "main": GripperReading(opening_m=0.046, commanded="close")
                    },
                    cameras={},
                    wrist_wrench=WrenchWindow.from_samples("target_panel", (sample,)),
                )

        port = _OffsetBoreElasticPort()
        receipt = KeyedInsertionSkill().execute(
            KeyedInsertionParams(
                direction="down",
                max_insertion_mm=95.0,
                axial_preload_n=7.5,
                timeout_s=20.0,
            ),
            port,
        )
        self.assertEqual(receipt.outcome, "completed")
        self.assertEqual(receipt.metrics["final_stage"], "seat_push")

    def test_fastener_ratchet_opens_wide_and_rewinds_180_deg_for_wide_head(
        self,
    ) -> None:
        class _WideBoltPort(_ForceSkillPort):
            def __init__(self) -> None:
                super().__init__(
                    q_init=np.array([0.1, 0.4, -0.6, 0.0, 0.2, math.pi - 0.1])
                )
                self.open_widths: list[float] = []
                self.min_q5 = float(self.q[-1])

            def observe_hardware(self, cameras=None) -> HardwareSnapshot:
                snap = super().observe_hardware(cameras=cameras)
                return HardwareSnapshot(
                    sim_time_s=snap.sim_time_s,
                    frame_name=snap.frame_name,
                    frame_epoch=snap.frame_epoch,
                    active_arm=snap.active_arm,
                    arm_poses=snap.arm_poses,
                    arm_joints=snap.arm_joints,
                    grippers={
                        "main": GripperReading(opening_m=0.046, commanded="close")
                    },
                    cameras={},
                    wrist_wrench=snap.wrist_wrench,
                )

            def actuate_gripper(self, state, **kwargs):
                if state == "open" and "width_mm" in kwargs:
                    self.open_widths.append(float(kwargs["width_mm"]))
                return super().actuate_gripper(state, **kwargs)

            def step_joint_targets(self, joint_rows, *, gripper_opening_norm=None):
                snap = super().step_joint_targets(
                    joint_rows, gripper_opening_norm=gripper_opening_norm
                )
                self.min_q5 = min(self.min_q5, float(self.q[-1]))
                return snap

        port = _WideBoltPort()
        receipt = FastenerActuationSkill().execute(
            FastenerActuationParams(
                mode="axial_rotate", angle_deg=30.0, sense="ccw", allow_ratchet=True
            ),
            port,
        )
        self.assertEqual(receipt.outcome, "completed")
        self.assertGreaterEqual(receipt.metrics["ratchet_cycles"], 1)
        self.assertTrue(port.open_widths and port.open_widths[0] >= 60.0)
        self.assertLess(port.min_q5, 0.5)

    def test_fastener_hinge_arc_preserves_explicit_direction_with_cw_sense(
        self,
    ) -> None:
        port = _ForceSkillPort(q_init=np.array([0.1, 0.4, -0.6, 0.0, 0.2, 0.0]))
        p0, _ = port.chain.forward(port.q)
        receipt = FastenerActuationSkill().execute(
            FastenerActuationParams(
                mode="hinge_arc",
                direction="forward",
                sense="cw",
                angle_deg=20.0,
                torque_limit_nm=5.0,
            ),
            port,
        )
        self.assertEqual(receipt.outcome, "completed")
        p1, _ = port.chain.forward(port.q)
        self.assertGreater(float(p1[0] - p0[0]), 0.005)

    def test_keyed_insertion_peck_spiral_defeats_floating_panel_friction_drag(
        self,
    ) -> None:
        class _FloatingDragPort(_ForceSkillPort):
            def __init__(self) -> None:
                super().__init__(q_init=np.array([0.1, 0.4, -0.6, 0.0, 0.2, 0.0]))
                p0, _ = self.chain.forward(self.q)
                self.z0 = float(p0[2])
                self.hole_nom = np.array(
                    [float(p0[0]) + 0.0025, float(p0[1]) - 0.0015], dtype=float
                )
                self.panel_shift = np.zeros(2, dtype=float)
                self.prev_xy = p0[:2].copy()
                self.in_contact = False

            def step_joint_targets(self, joint_rows, *, gripper_opening_norm=None):
                snap = super().step_joint_targets(
                    joint_rows, gripper_opening_norm=gripper_opening_norm
                )
                p = snap.active_pose().position_m
                dz = max(0.0, self.z0 - float(p[2]))
                hole_live = self.hole_nom + self.panel_shift
                radial_err = float(np.linalg.norm(p[:2] - hole_live))
                if dz > 0.0002 and radial_err > 0.0008 and dz < 0.008:
                    # Static friction pins floating panel to TCP during contact sliding!
                    self.panel_shift += p[:2] - self.prev_xy
                else:
                    # In free air (F=0), floating spacecraft springs back to equilibrium!
                    self.panel_shift *= 0.2
                self.prev_xy = p[:2].copy()
                return self.observe_hardware()

            def observe_hardware(self, cameras=None) -> HardwareSnapshot:
                p, r = self.chain.forward(self.q)
                dz = max(0.0, self.z0 - float(p[2]))
                hole_live = self.hole_nom + self.panel_shift
                radial_err = float(np.linalg.norm(p[:2] - hole_live))
                if radial_err > 0.0008 and dz < 0.008:
                    fz = min(40.0, 2000.0 * dz)
                    fx, fy = 0.0, 0.0
                elif dz < 0.055:
                    fz = 0.4
                    fx = float(np.clip((hole_live[0] - float(p[0])) * 200.0, -5.0, 5.0))
                    fy = float(np.clip((hole_live[1] - float(p[1])) * 200.0, -5.0, 5.0))
                else:
                    fz = min(40.0, 20.0 + 1800.0 * (dz - 0.055))
                    fx, fy = 0.0, 0.0
                sample = WrenchSample(
                    timestamp_ns=int(self.t * 1e9),
                    force_n=(fx, fy, fz),
                    torque_nm=(0.0, 0.0, 0.0),
                )
                return HardwareSnapshot(
                    sim_time_s=self.t,
                    frame_name="target_panel",
                    frame_epoch=0,
                    active_arm="main",
                    arm_poses={"main": Pose.of(p, r)},
                    arm_joints={"main": tuple(float(v) for v in self.q)},
                    grippers={
                        "main": GripperReading(opening_m=0.046, commanded="close")
                    },
                    cameras={},
                    wrist_wrench=WrenchWindow.from_samples("target_panel", (sample,)),
                )

        port = _FloatingDragPort()
        receipt = KeyedInsertionSkill().execute(
            KeyedInsertionParams(
                direction="down",
                max_insertion_mm=95.0,
                axial_preload_n=7.5,
                timeout_s=25.0,
            ),
            port,
        )
        self.assertEqual(receipt.outcome, "completed")
        self.assertEqual(receipt.metrics["final_stage"], "seat_push")
        self.assertGreaterEqual(receipt.metrics["peck_probes"], 1)

    def test_bore_mouth_searcher_ignores_midair_inertial_spike(self) -> None:
        from src.skills.insertion_search import BoreMouthSearcher

        pose0 = Pose.of(np.array([0.0, 0.0, 0.086]), np.eye(3))
        axis = np.array([0.0, 0.0, -1.0])
        searcher = BoreMouthSearcher(
            pose0=pose0, axis=axis, spiral_max_m=0.008, max_lat_search_m=0.020, dt=0.02
        )
        searcher.state.stage = "peck_probe"
        searcher.state.peck_idx = 1
        searcher.state.rim_depth_m = 0.004
        searcher.state.lift_rim_m = 0.004
        for _ in range(6):
            out = searcher.step(
                cur_pose=Pose.of(np.array([0.0, 0.0, 0.085]), np.eye(3)),
                depth_m=0.001,
                lat_vec=np.zeros(3),
                f_net=np.array([-1.6, -0.6, 3.6]),
                f_axial=3.6,
                f_orth=np.array([-1.6, -0.6, 0.0]),
                probe_vel_mm_s=0.5,
                is_compliant=True,
                deep_in_bore=False,
                axial_preload_n=7.5,
            )
            self.assertFalse(out.entered_bore)
            self.assertEqual(searcher.state.stage, "peck_probe")
            self.assertEqual(searcher.state.peck_idx, 1)

    def test_keyed_insertion_supports_explicit_direction_table(self) -> None:
        port = _ForceSkillPort(q_init=np.array([0.1, 0.4, -0.6, 0.0, 0.2, 0.0]))
        skill = KeyedInsertionSkill(direction_table={"down": (0.0, 0.0, -1.0)})
        receipt = skill.execute(
            KeyedInsertionParams(
                direction="down",
                max_insertion_mm=20.0,
                axial_preload_n=4.0,
                timeout_s=2.0,
            ),
            port,
        )
        self.assertIn(receipt.outcome, ("completed", "stalled", "limited"))

    def test_bore_mouth_searcher_zero_surf_on_flat_rim(self) -> None:
        from src.skills.insertion_search import BoreMouthSearcher

        pose0 = Pose.of(np.array([0.0, 0.0, 0.086]), np.eye(3))
        axis = np.array([0.0, 0.0, -1.0])
        searcher = BoreMouthSearcher(
            pose0=pose0, axis=axis, spiral_max_m=0.008, max_lat_search_m=0.020, dt=0.02
        )
        searcher.state.stage = "peck_probe"
        searcher.state.rim_depth_m = 0.004
        searcher.state.lift_rim_m = 0.004
        # Flat-rim friction drag F_x=+0.3 N at zero descent must NOT produce lateral surfing velocity
        searcher.step(
            cur_pose=Pose.of(np.array([0.0, 0.0, 0.082]), np.eye(3)),
            depth_m=0.0042,
            lat_vec=np.zeros(3),
            f_net=np.array([0.3, 0.1, 0.9]),
            f_axial=0.9,
            f_orth=np.array([0.3, 0.1, 0.0]),
            probe_vel_mm_s=0.2,
            is_compliant=True,
            deep_in_bore=False,
            axial_preload_n=7.5,
        )
        self.assertTrue(np.allclose(searcher.state.v_filt, 0.0))

    def test_capture_hold_levels_only_after_axial_stop_and_freezes_on_unload(
        self,
    ) -> None:
        from adapters.spacesim.capture_hold import (
            CaptureArmActuator,
            CaptureHoldRegulator,
        )
        from src.contracts.pose import CaptureJawState

        reg = CaptureHoldRegulator()
        q0 = np.array([0.1, -0.5, 0.6, 0.0, 0.2, 0.0])
        reg.latch(q0, 0.0028, -0.012)
        # Light load (pad=30 N): must NOT move capture joints
        st_light = CaptureArmActuator.encode_8d(q0 - 0.01, -0.004, -0.012) + [0.0] * 7
        jaw_light = CaptureJawState(
            jaw_contact=(True, True, True, True),
            jaw_forces_n=(5.0, 5.0, 5.0, 5.0),
            pad_force_n=30.0,
        )
        out_light = reg.next_hold_8d(jaw_light, st_light)
        self.assertTrue(np.allclose(out_light[:6], q0))
        # Heavy axial-stop load (pad=90 N, ax_meas=-0.006 -> slip=8.8 mm): advances gently along load_err
        st_heavy = CaptureArmActuator.encode_8d(q0 - 0.015, -0.006, -0.012) + [0.0] * 7
        jaw_heavy = CaptureJawState(
            jaw_contact=(True, True, False, False),
            jaw_forces_n=(20.0, 20.0, 0.0, 0.0),
            pad_force_n=90.0,
        )
        out_heavy = reg.next_hold_8d(jaw_heavy, st_heavy)
        self.assertGreater(float(np.min(np.asarray(out_heavy[1:6]) - q0[1:6])), 0.0004)
        self.assertAlmostEqual(float(out_heavy[0]), float(q0[0]), places=6)
        # Unload (pad=15 N): freezes compensation without snapping back
        jaw_unload = CaptureJawState(
            jaw_contact=(True, True, True, True),
            jaw_forces_n=(4.0, 4.0, 4.0, 4.0),
            pad_force_n=15.0,
        )
        out_unload = reg.next_hold_8d(jaw_unload, st_light)
        self.assertTrue(np.allclose(out_unload[:6], out_heavy[:6]))

    def test_compliant_peck_free_air_does_not_abort_before_contact_and_chamfer_dithers_yaw(
        self,
    ) -> None:
        from src.skills.insertion_search import BoreMouthSearcher

        pose0 = Pose(position_m=np.zeros(3), rotation=np.eye(3))
        searcher = BoreMouthSearcher(
            pose0=pose0,
            axis=np.array([0.0, 0.0, 1.0]),
            dt=0.02,
            spiral_max_m=0.015,
            max_lat_search_m=0.02,
        )
        searcher.state.stage = "peck_probe"
        searcher.state.peck_idx = 1
        searcher.state.rim_depth_m = 0.010
        # 1.2 s of low-force free-air descent (f_axial=0.1 N) must NOT prematurely abort to peck_lift
        for _ in range(60):
            out = searcher.step(
                cur_pose=Pose(
                    position_m=np.array([0.0, 0.0, 0.009]), rotation=np.eye(3)
                ),
                depth_m=0.009,
                lat_vec=np.zeros(3),
                f_net=np.array([0.0, 0.0, 0.1]),
                f_axial=0.1,
                f_orth=np.zeros(3),
                probe_vel_mm_s=2.0,
                is_compliant=True,
                deep_in_bore=False,
                axial_preload_n=7.5,
            )
            self.assertFalse(out.entered_bore)
            self.assertEqual(searcher.state.stage, "peck_probe")
        # During compliant chamfer contact (f_axial >= 0.40), torsional dither rotates r_ref about axis
        out_c = searcher.step(
            cur_pose=Pose(position_m=np.array([0.0, 0.0, 0.0135]), rotation=np.eye(3)),
            depth_m=0.0135,
            lat_vec=np.zeros(3),
            f_net=np.array([0.5, 0.0, 1.0]),
            f_axial=1.0,
            f_orth=np.array([0.5, 0.0, 0.0]),
            probe_vel_mm_s=1.0,
            is_compliant=True,
            deep_in_bore=False,
            axial_preload_n=7.5,
        )
        yaw_deg = abs(
            float(np.degrees(np.arctan2(out_c.r_ref[1, 0], out_c.r_ref[0, 0])))
        )
        self.assertGreater(yaw_deg, 0.05)

    def test_peck_step_sidewall_contact_detects_already_entered_bore(self) -> None:
        from src.skills.insertion_search import BoreMouthSearcher

        pose0 = Pose(position_m=np.zeros(3), rotation=np.eye(3))
        searcher = BoreMouthSearcher(
            pose0=pose0,
            axis=np.array([0.0, 0.0, -1.0]),
            dt=0.02,
            spiral_max_m=0.015,
            max_lat_search_m=0.02,
        )
        searcher.state.stage = "peck_step"
        searcher.state.peck_idx = 1
        searcher.state.peck_target = np.array([0.001, 0.0, 0.0])
        out1 = searcher.step(
            cur_pose=pose0,
            depth_m=0.0,
            lat_vec=np.zeros(3),
            f_net=np.array([4.5, 0.0, 0.2]),
            f_axial=-0.2,
            f_orth=np.array([4.5, 0.0, 0.0]),
            t_net=np.array([0.0, 0.6, 0.0]),
            probe_vel_mm_s=0.0,
            is_compliant=True,
            deep_in_bore=False,
            axial_preload_n=7.5,
        )
        self.assertFalse(out1.entered_bore)
        out2 = searcher.step(
            cur_pose=pose0,
            depth_m=0.0,
            lat_vec=np.zeros(3),
            f_net=np.array([4.5, 0.0, 0.2]),
            f_axial=-0.2,
            f_orth=np.array([4.5, 0.0, 0.0]),
            t_net=np.array([0.0, 0.6, 0.0]),
            probe_vel_mm_s=0.0,
            is_compliant=True,
            deep_in_bore=False,
            axial_preload_n=7.5,
        )
        self.assertTrue(out2.entered_bore)
        self.assertTrue(searcher.state.pre_entered_bore)


if __name__ == "__main__":
    unittest.main()
