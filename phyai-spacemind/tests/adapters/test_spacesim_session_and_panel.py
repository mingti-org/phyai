"""Unit tests for SpaceSimSessionCore, TargetPanelFrame 3-DoF fit, and zero-truth client."""

from __future__ import annotations

import base64
import io
import math
import unittest

import numpy as np
from PIL import Image

from adapters.spacesim.client import SpaceSimClient, SpaceSimError
from adapters.spacesim.panel_frame import TargetPanelFrame
from adapters.spacesim.session import (
    SpaceSimSessionCore,
    decode_capture_jaws,
    decode_wrench_window,
    extract_wrist_to_tcp_offset_m,
)
from src.kinematics.transforms import axis_angle_to_matrix, matrix_to_quat_wxyz


def _encode_depth_png16(depth_m: np.ndarray, scale: float = 0.001) -> str:
    mm = np.clip(depth_m / scale, 0.0, 65535.0).astype(np.uint16)
    buf = io.BytesIO()
    Image.fromarray(mm).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class _StubClient:
    def __init__(self) -> None:
        self.t_ns = 1_000_000_000
        self.closed = False
        self.steps_seen = 0

    def start_policy_session(self, **kwargs):
        return {
            "session_id": "s-1",
            "done": False,
            "observation": {
                "render_session_id": "r1",
                "render_frame_id": "0",
                "sim_time_ns": self.t_ns,
                "images": {},
                "wrist_wrench_samples": [
                    {
                        "sim_time_ns": self.t_ns,
                        "force_n": [0.0, 0.0, 3.0],
                        "torque_nm": [0.0, 0.0, 0.1],
                    },
                    {
                        "sim_time_ns": self.t_ns + 5_000_000,
                        "force_n": [0.0, 0.0, 5.0],
                        "torque_nm": [0.0, 0.0, 0.2],
                    },
                ],
                "capture_jaws": {
                    "jaw_contact": [True, True, True, True],
                    "pad_force_n": 7.8,
                },
            },
        }

    def step_policy(
        self,
        session_id,
        *,
        expected_observation,
        actions,
        action_space,
        kinematics=None,
        gripper_mode=None,
    ):
        self.steps_seen += len(actions)
        self.t_ns += len(actions) * 20_000_000
        return {
            "done": self.steps_seen >= 20,
            "execution": {"executed_steps": len(actions)},
            "observation": {
                "render_session_id": "r1",
                "render_frame_id": str(self.steps_seen),
                "sim_time_ns": self.t_ns,
                "images": {},
            },
        }

    def close_policy_session(self, session_id):
        self.closed = True
        return {
            "evaluation": {
                "success_available": True,
                "success": True,
                "benchmark": {"score": 100.0, "status": "passed"},
            }
        }

    def close(self) -> None:
        return


class TestSpaceSimSessionAndPanel(unittest.TestCase):
    def test_client_has_no_state_endpoint(self) -> None:
        self.assertFalse(hasattr(SpaceSimClient, "state"))

    def test_session_core_wrench_steps_done_lock_and_post_close_eval(self) -> None:
        client = _StubClient()
        core = SpaceSimSessionCore(client)  # type: ignore[arg-type]
        core.start_session(
            instruction="test", task_name="t", max_steps=100, idle_timeout_s=60.0
        )
        w = decode_wrench_window(core.raw_obs)
        self.assertIsNotNone(w)
        assert w is not None
        self.assertEqual(len(w.samples), 2)
        self.assertAlmostEqual(w.peak_force_n, 5.0)

        jaws = decode_capture_jaws(core.raw_obs)
        self.assertIsNotNone(jaws)
        assert jaws is not None
        self.assertTrue(jaws.all_in_contact)
        self.assertEqual(jaws.jaws_in_contact, 4)

        core.step_actions([[0.0] * 7] * 10, action_space="eef_pose_absolute")
        self.assertEqual(core.state.driven_steps, 10)
        self.assertAlmostEqual(core.sim_time_s, 1.2, places=4)

        core.step_actions([[0.0] * 7] * 10, action_space="eef_pose_absolute")
        self.assertTrue(core.state.episode_over)
        with self.assertRaises(SpaceSimError):
            core.step_actions([[0.0] * 7], action_space="eef_pose_absolute")

        # Post-close evaluation only available after close
        self.assertFalse(core.collect_evaluation().available)
        report = core.close()
        self.assertTrue(report.available)
        self.assertTrue(report.passed)
        self.assertEqual(report.score, 100.0)

    def test_target_panel_3dof_rgbd_calibration_and_fallback(self) -> None:
        # Nominal handoff goal: target at [0, 0, 1.0], identity orientation -> z_w = [0, 0, -1], origin_z = 1.0 - 0.9085 = 0.0915
        hg = {
            "target_position_service_m": [0.0, 0.0, 1.0],
            "target_orientation_service_wxyz": [1.0, 0.0, 0.0, 0.0],
        }
        w0 = TargetPanelFrame.from_nominal_handoff_goal(hg)
        self.assertEqual(w0.source, "nominal_w0_fallback")

        # Simulate operating_wrist camera parked at z_W = 0.265 looking straight -Z_W at a panel shifted +0.015 m and tilted 5 deg
        w, h = 64, 64
        k = np.array([[80.0, 0.0, 32.0], [0.0, 80.0, 32.0], [0.0, 0.0, 1.0]])
        t_w0_cam = np.eye(4)
        t_w0_cam[:3, :3] = np.array(
            [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]
        )
        t_w0_cam[:3, 3] = np.array([0.0, 0.0, 0.265])
        cam2bus = w0.transform_bus_from_w @ t_w0_cam

        tilt_rot = axis_angle_to_matrix([0.0, 1.0, 0.0], math.radians(5.0))
        plane_n = tilt_rot @ np.array([0.0, 0.0, 1.0])
        plane_p = np.array([0.0, 0.0, 0.015])

        depth = np.zeros((h, w), dtype=np.float32)
        for v in range(h):
            for u in range(w):
                ray_cam = np.linalg.inv(k) @ np.array([u, v, 1.0])
                ray_w0 = t_w0_cam[:3, :3] @ ray_cam
                denom = float(np.dot(plane_n, ray_w0))
                if abs(denom) > 1e-6:
                    s = float(np.dot(plane_n, plane_p - t_w0_cam[:3, 3])) / denom
                    if s > 0.05:
                        depth[v, u] = s * ray_cam[2]

        cam_payload = {
            "width": w,
            "height": h,
            "intrinsic": k.tolist(),
            "cam2base": cam2bus.tolist(),
            "depth_png16": _encode_depth_png16(depth),
            "depth_scale": 0.001,
        }
        w_cal = w0.calibrate_from_wrist_rgbd(cam_payload)
        self.assertEqual(w_cal.source, "wrist_rgbd_3dof_plane")
        self.assertAlmostEqual(w_cal.height_correction_mm, 15.0, delta=2.0)
        self.assertAlmostEqual(w_cal.tilt_correction_deg, 5.0, delta=0.8)

        # Fallback when depth is absent
        w_fb = w0.calibrate_from_wrist_rgbd(None)
        self.assertEqual(w_fb.source, "nominal_w0_fallback")

    def test_vertical_solar_panel_w0_and_capture_hold_deadband(self) -> None:
        from adapters.spacesim.capture_hold import CaptureHoldRegulator
        from src.contracts.pose import CaptureJawState

        hg = {
            "target_position_service_m": [1.5435, 0.10865, 0.08765],
            "target_orientation_service_wxyz": [0.5, -0.5, 0.5, -0.5],
        }
        w0 = TargetPanelFrame.from_nominal_handoff_goal(hg)
        # Vertical solar panel faces -X_bus (+Z_W = [-1, 0, 0]) and tracks +X handoff shift beyond 1.5285 m
        np.testing.assert_allclose(
            w0.rotation_bus_from_w[:, 2], [-1.0, 0.0, 0.0], atol=1e-6
        )
        self.assertAlmostEqual(float(w0.origin_bus_m[0]), 0.615, places=3)

        reg = CaptureHoldRegulator()
        reg.latch([0.0] * 6, 0.003, -0.012)
        jaws_ok = CaptureJawState(
            jaw_contact=(True, True, True, True),
            jaw_forces_n=(2.8, 2.8, 2.7, 2.7),
            pad_force_n=11.0,
        )
        reg.next_hold_8d(jaws_ok, [0.0] * 15)
        self.assertAlmostEqual(reg.cmd_axial_m, 0.003, places=6)
        # Single-sided pitching load (1 jaw pinched at 14.3 N, 3 jaws unloaded at 0 N) must HOLD rigidly, NEVER loosen!
        jaws_pitch = CaptureJawState(
            jaw_contact=(False, True, False, False),
            jaw_forces_n=(0.0, 14.3, 0.0, 0.0),
            pad_force_n=14.6,
        )
        reg.next_hold_8d(jaws_pitch, [0.0] * 15)
        self.assertGreaterEqual(reg.cmd_axial_m, 0.003)
        # Eccentric operating load spikes pad_force_n while unloading total jaws -> must TIGHTEN, never loosen!
        reg.latch([0.0] * 6, 0.003, -0.012)
        jaws_ecc = CaptureJawState(
            jaw_contact=(False, True, False, True),
            jaw_forces_n=(0.0, 2.5, 0.0, 2.5),
            pad_force_n=16.0,
        )
        reg.next_hold_8d(jaws_ecc, [0.0] * 15)
        self.assertGreater(reg.cmd_axial_m, 0.003)

    def test_session_clamps_budget_and_handles_http_409_gracefully(self) -> None:
        client = _StubClient()
        core = SpaceSimSessionCore(client)  # type: ignore[arg-type]
        core.start_session(
            instruction="test", task_name="t", max_steps=12, idle_timeout_s=60.0
        )
        core.step_actions([[0.0] * 7] * 10, action_space="joint_position")
        self.assertEqual(core.state.driven_steps, 10)
        self.assertFalse(core.state.episode_over)
        # Sending 10 actions with only 2 steps left clamps to 2 and marks episode_over cleanly
        core.step_actions([[0.0] * 7] * 10, action_space="joint_position")
        self.assertEqual(core.state.driven_steps, 12)
        self.assertTrue(core.state.episode_over)

        # Server-side HTTP 409 budget exceeded also sets episode_over cleanly instead of crashing
        class _Client409(_StubClient):
            def step_policy(self, *args, **kwargs):
                raise SpaceSimError(
                    'SpaceSim POST /api/policy/sessions/sess-1/step returned HTTP 409: {"detail":"episode action budget exceeded or task already completed"}'
                )

        core2 = SpaceSimSessionCore(_Client409())  # type: ignore[arg-type]
        core2.start_session(
            instruction="test", task_name="t", max_steps=100, idle_timeout_s=60.0
        )
        resp = core2.step_actions([[0.0] * 7] * 5, action_space="joint_position")
        self.assertTrue(resp["done"])
        self.assertTrue(core2.state.episode_over)
        self.assertEqual(core2.state.episode_end_reason, "budget_exhausted_409")

    def test_measure_clamp_axis_roll_error_rad(self) -> None:
        from adapters.spacesim.panel_frame import measure_clamp_axis_roll_error_rad
        from src.kinematics.transforms import rotvec_to_matrix

        hg = {
            "target_position_service_m": [1.5435, 0.10865, 0.08765],
            "target_orientation_service_wxyz": [0.5, -0.5, 0.5, -0.5],
        }
        w0 = TargetPanelFrame.from_nominal_handoff_goal(hg)
        z_grip = np.array([0.0, 0.0, -1.0], dtype=float)
        # Simulate +2.5 deg torsional slip around +z_grip plus 0.6 deg orthogonal pitch noise
        slip = math.radians(2.5)
        r_slipped = rotvec_to_matrix(slip * z_grip) @ rotvec_to_matrix(
            math.radians(0.6) * np.array([0.0, 1.0, 0.0])
        )
        w_cal = TargetPanelFrame(
            origin_bus_m=w0.origin_bus_m.copy(),
            rotation_bus_from_w=r_slipped @ w0.rotation_bus_from_w,
            source="wrist_rgbd_3dof_plane",
            inlier_count=15000,
        )
        measured = measure_clamp_axis_roll_error_rad(w0, w_cal, z_grip)
        self.assertIsNotNone(measured)
        assert measured is not None
        self.assertAlmostEqual(math.degrees(measured), 2.5, delta=0.05)

    def test_decode_wrench_window_normalizes_mujoco_sign_convention(self) -> None:
        obs_mj = {
            "sim_time_ns": 1_000_000_000,
            "wrist_wrench_samples": [
                {
                    "sim_time_ns": 1_000_000_000,
                    "frame": "sensor_site",
                    "sign_convention": "mujoco_force_torque",
                    "force_n": [0.0, 0.0, -12.0],
                    "torque_nm": [0.2, -0.5, 0.1],
                }
            ],
        }
        w_mj = decode_wrench_window(obs_mj, sensor_rotation_in_frame=np.eye(3))
        self.assertIsNotNone(w_mj)
        assert w_mj is not None
        # MuJoCo reports parent-on-child (-12 N when pushing down); normalized environment_on_robot is +12 N upward reaction.
        np.testing.assert_allclose(w_mj.mean_force_n, [0.0, 0.0, 12.0], atol=1e-6)
        np.testing.assert_allclose(w_mj.mean_torque_nm, [-0.2, 0.5, -0.1], atol=1e-6)

        obs_env = {
            "sim_time_ns": 1_000_000_000,
            "wrist_wrench_samples": [
                {
                    "sim_time_ns": 1_000_000_000,
                    "frame": "sensor_site",
                    "sign_convention": "environment_on_robot",
                    "force_n": [0.0, 0.0, 12.0],
                    "torque_nm": [-0.2, 0.5, -0.1],
                }
            ],
        }
        w_env = decode_wrench_window(obs_env, sensor_rotation_in_frame=np.eye(3))
        self.assertIsNotNone(w_env)
        assert w_env is not None
        np.testing.assert_allclose(w_env.mean_force_n, [0.0, 0.0, 12.0], atol=1e-6)
        np.testing.assert_allclose(w_env.mean_torque_nm, [-0.2, 0.5, -0.1], atol=1e-6)

    def test_decode_wrench_window_transports_torque_to_tcp(self) -> None:
        decl = {
            "segments": [
                {
                    "joint_index": 5,
                    "position": [0.0, 0.0, 0.0],
                    "rotation": np.eye(3).tolist(),
                },
                {
                    "joint_index": None,
                    "position": [0.0, 0.0, 0.0],
                    "rotation": np.eye(3).tolist(),
                },
                {
                    "joint_index": None,
                    "position": [0.0, 0.0, 0.2],
                    "rotation": np.eye(3).tolist(),
                },
            ]
        }
        offset = extract_wrist_to_tcp_offset_m(decl)
        self.assertIsNotNone(offset)
        np.testing.assert_allclose(offset, [0.0, 0.0, 0.2], atol=1e-9)
        # Pure lateral force Fx=+2N at TCP (0,0,-0.2) creates parasitic wrist torque Ty=-0.4Nm when tool +Z points -Z
        rot = np.diag([1.0, -1.0, -1.0])
        obs = {
            "sim_time_ns": 1000,
            "wrist_wrench_samples": [
                {
                    "sample_time_ns": 1000,
                    "frame": "sensor_site",
                    "sign_convention": "environment_on_robot",
                    "force_n": [2.0, 0.0, 0.0],
                    "torque_nm": [
                        0.0,
                        0.4,
                        0.0,
                    ],  # in sensor frame: +0.2 * z_s x (+2 x_s) = +0.4 y_s -> rot -> -0.4 y_w
                }
            ],
        }
        w_tcp = decode_wrench_window(
            obs, sensor_rotation_in_frame=rot, sensor_to_tcp_m=offset
        )
        self.assertIsNotNone(w_tcp)
        np.testing.assert_allclose(w_tcp.mean_force_n, [2.0, 0.0, 0.0], atol=1e-9)
        np.testing.assert_allclose(w_tcp.mean_torque_nm, [0.0, 0.0, 0.0], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
