"""Unit tests for SpaceSimCaptureServiceAdapter (P0-4 park-before-calibrate & P0-5 phase mapping)."""

from __future__ import annotations

import unittest

import numpy as np

from adapters.spacesim.capture_hold import CaptureHoldRegulator
from adapters.spacesim.capture_service_adapter import SpaceSimCaptureServiceAdapter
from adapters.spacesim.config import SpaceSimConfig
from adapters.spacesim.panel_frame import TargetPanelFrame
from adapters.spacesim.worksurface_transit import (
    SERVICE_READY_ROT_BUS,
    preserve_worksurface_yaw_rotation,
)
from src.contracts.pose import CaptureJawState
from src.contracts.robot import CaptureCapablePort, RobotAdapter, WorksurfacePort


def _chain_decl() -> dict:
    eye = np.eye(3).tolist()
    return {
        "schema": "serial_chain_fk_v1",
        "joint_names": [f"j{i}" for i in range(6)],
        "segments": [
            {
                "position": [0.0, 0.0, 0.05],
                "rotation": eye,
                "joint_index": 0,
                "joint_position": [0, 0, 0],
                "joint_axis": [0, 0, 1],
            },
            {
                "position": [0.0, 0.0, 0.15],
                "rotation": eye,
                "joint_index": 1,
                "joint_position": [0, 0, 0],
                "joint_axis": [0, 1, 0],
            },
            {
                "position": [0.0, 0.0, 0.25],
                "rotation": eye,
                "joint_index": 2,
                "joint_position": [0, 0, 0],
                "joint_axis": [0, 1, 0],
            },
            {
                "position": [0.0, 0.0, 0.20],
                "rotation": eye,
                "joint_index": 3,
                "joint_position": [0, 0, 0],
                "joint_axis": [1, 0, 0],
            },
            {
                "position": [0.0, 0.0, 0.10],
                "rotation": eye,
                "joint_index": 4,
                "joint_position": [0, 0, 0],
                "joint_axis": [0, 1, 0],
            },
            {
                "position": [0.0, 0.0, 0.05],
                "rotation": eye,
                "joint_index": 5,
                "joint_position": [0, 0, 0],
                "joint_axis": [0, 0, 1],
            },
            {"position": [0.0, 0.0, 0.08], "rotation": eye, "joint_index": None},
        ],
    }


class _MockCaptureClient:
    def __init__(self) -> None:
        self.t_ns = 0
        self.state = [0.0] * 6 + [0.5, 0.0] + [0.1, -0.5, 0.6, 0.0, 0.2, 0.0, 1.0]
        self.step_calls = 0

    def login(self):
        return {"ok": True}

    def start_policy_session(self, **kwargs):
        return {"session_id": "cap-1", "done": False, "observation": self._obs()}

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
        self.step_calls += 1
        self.t_ns += len(actions) * 20_000_000
        self.state = list(actions[-1])
        return {
            "done": False,
            "execution": {"executed_steps": len(actions)},
            "observation": self._obs(),
        }

    def close_policy_session(self, session_id):
        return {
            "evaluation": {"success_available": True, "success": False, "score": 40.0}
        }

    def close(self) -> None:
        return

    def _obs(self):
        return {
            "render_session_id": "rs",
            "render_frame_id": str(self.step_calls),
            "sim_time_ns": self.t_ns,
            "instruction": "capture and flip locking rod",
            "state": list(self.state),
            "arms_pose": {
                "capture": {
                    "position_m": [0.0, 0.0, 0.4],
                    "orientation_wxyz": [1.0, 0.0, 0.0, 0.0],
                },
                "operating": {
                    "position_m": [0.1, 0.0, 0.3],
                    "orientation_wxyz": [1.0, 0.0, 0.0, 0.0],
                },
            },
            "kinematics": {
                "chains": {"capture": _chain_decl(), "operating": _chain_decl()}
            },
            "capture_jaws": {
                "jaw_contact": [True, True, True, True],
                "pad_force_n": 8.0,
            },
            "handoff_goal": {
                "target_position_service_m": [0.0, 0.0, 1.0],
                "target_orientation_service_wxyz": [1.0, 0.0, 0.0, 0.0],
            },
            "wrist_wrench_samples": [
                {
                    "sim_time_ns": self.t_ns,
                    "force_n": [0.0, 0.0, 1.0],
                    "torque_nm": [0.0, 0.0, 0.0],
                }
            ],
            "images": {
                "capture_global": {"width": 8, "height": 8},
                "capture_wrist": {"width": 8, "height": 8},
                "operating_wrist": {"width": 8, "height": 8},
            },
        }


class TestSpaceSimCaptureServiceAdapter(unittest.TestCase):
    def test_protocol_phase_camera_mapping_and_park_before_calibrate(self) -> None:
        cfg = SpaceSimConfig.for_capture_service(
            start_scene=False, stop_scene_on_close=False
        )
        client = _MockCaptureClient()
        adapter = SpaceSimCaptureServiceAdapter(config=cfg, client=client)  # type: ignore[arg-type]
        self.assertIsInstance(adapter, RobotAdapter)
        self.assertIsInstance(adapter, CaptureCapablePort)
        adapter.connect()

        # Pre-handoff: capture arm active, cubesat_bus frame, frame_epoch == 0, capture_wrist exposed (P0-5)
        caps_pre = adapter.capabilities()
        self.assertEqual(caps_pre.active_arm, "capture")
        self.assertEqual(caps_pre.frame_name, "cubesat_bus")
        self.assertEqual(caps_pre.frame_epoch, 0)
        snap_pre = adapter.observe_hardware()
        self.assertIn("capture_wrist", snap_pre.cameras)
        self.assertNotIn("wrist", snap_pre.cameras)

        # Complete handoff: must step parking trajectory BEFORE calibrating panel, then flip to operating + target_panel
        steps_before = client.step_calls
        snap_post, diag = adapter.complete_handoff_and_calibrate_panel()
        self.assertGreater(client.step_calls, steps_before)
        self.assertEqual(snap_post.active_arm, "operating")
        self.assertEqual(snap_post.frame_name, "target_panel")
        self.assertEqual(snap_post.frame_epoch, 1)
        self.assertIn("wrist", snap_post.cameras)
        self.assertEqual(diag["frame_epoch"], 1)

        # Driven steps counted across both capture/park phases (P0-3)
        self.assertGreater(adapter.step_counters()["driven_steps"], 0)
        adapter.close()
        self.assertTrue(adapter.collect_evaluation().available)

    def test_prefers_onboard_base_camera_in_capture_phase_when_present(self) -> None:
        cfg = SpaceSimConfig.for_capture_service(
            start_scene=False, stop_scene_on_close=False
        )
        client = _MockCaptureClient()
        orig_obs = client._obs

        def _obs_with_base():
            obs = orig_obs()
            obs["images"]["base"] = {"width": 16, "height": 16}
            return obs

        client._obs = _obs_with_base  # type: ignore[method-assign]
        adapter = SpaceSimCaptureServiceAdapter(config=cfg, client=client)  # type: ignore[arg-type]
        adapter.connect()
        snap_pre = adapter.observe_hardware()
        # Must bind `scene` to onboard `base` (16x16) rather than external `capture_global` (8x8)
        self.assertEqual(snap_pre.cameras["scene"].width, 16)
        self.assertIn("capture_wrist", snap_pre.cameras)
        self.assertIn("operating_wrist", snap_pre.cameras)
        adapter.close()

    def test_worksurface_switching_preserves_grip_and_bumps_frame_epoch(self) -> None:
        cfg = SpaceSimConfig.for_capture_service(
            start_scene=False, stop_scene_on_close=False
        )
        client = _MockCaptureClient()
        adapter = SpaceSimCaptureServiceAdapter(config=cfg, client=client)  # type: ignore[arg-type]
        self.assertIsInstance(adapter, WorksurfacePort)
        adapter.connect()
        self.assertEqual(adapter.available_worksurfaces(), ())

        adapter.complete_handoff_and_calibrate_panel()
        self.assertEqual(
            adapter.available_worksurfaces(), ("target_panel", "service_panel")
        )
        adapter.actuate_gripper("close")
        self.assertEqual(adapter._op_gripper_target, 0.0)

        snap_srv, diag_srv = adapter.switch_worksurface("service_panel")
        self.assertFalse(diag_srv["aborted"])
        self.assertEqual(snap_srv.frame_name, "service_panel")
        self.assertEqual(snap_srv.frame_epoch, 2)
        self.assertEqual(adapter.capabilities().table_z_m, 0.0)
        self.assertAlmostEqual(client.state[14], 0.0, places=4)

        snap_tgt, diag_tgt = adapter.switch_worksurface("target_panel")
        self.assertFalse(diag_tgt["aborted"])
        self.assertEqual(snap_tgt.frame_name, "target_panel")
        self.assertEqual(snap_tgt.frame_epoch, 3)
        self.assertAlmostEqual(client.state[14], 0.0, places=4)
        adapter.close()

    def test_capture_hold_regulator_freezes_commands_when_mechanical_latch_locked(
        self,
    ) -> None:
        reg = CaptureHoldRegulator()
        q0 = [0.4, -0.7, 1.8, 0.4, -0.4, 0.0]
        reg.latch(q0, 0.002, -0.012)
        locked_jaws = CaptureJawState(
            jaw_contact=(False, True, True, False),
            jaw_forces_n=(0.0, 2.0, 2.0, 0.0),
            pad_force_n=75.0,
            latch_equipped=True,
            latch_locked=True,
        )
        cmd1 = reg.next_hold_8d(locked_jaws, [*q0, 0.0, 0.0] + [0.0] * 7)
        cmd2 = reg.next_hold_8d(locked_jaws, [*q0, 0.0, 0.0] + [0.0] * 7)
        self.assertEqual(cmd1, cmd2)
        np.testing.assert_allclose(cmd1[:6], q0)

    def test_service_panel_ceiling_and_capture_source_colors_defaults(self) -> None:
        cfg = SpaceSimConfig.for_capture_service(
            start_scene=False, stop_scene_on_close=False
        )
        self.assertFalse(cfg.capture_source_colors)
        client = _MockCaptureClient()
        adapter = SpaceSimCaptureServiceAdapter(config=cfg, client=client)  # type: ignore[arg-type]
        adapter.connect()
        adapter.complete_handoff_and_calibrate_panel()
        self.assertAlmostEqual(
            adapter.capabilities().ceiling_above_table_m or 0.0, 0.165, places=4
        )
        adapter.switch_worksurface("service_panel")
        self.assertAlmostEqual(
            adapter.capabilities().ceiling_above_table_m or 0.0, 0.55, places=4
        )
        adapter.switch_worksurface("target_panel")
        self.assertAlmostEqual(
            adapter.capabilities().ceiling_above_table_m or 0.0, 0.165, places=4
        )
        adapter.close()

    def test_target_panel_frame_tracks_cross_transfer_handoff_x_shift(self) -> None:
        # Target panel facing -X_bus (vertical panel rotation: R_tgt[:, 2] == +X_bus -> (-R_tgt[:,2])[0] == -1.0 < -0.7)
        # Quaternion for 90 deg rotation about +Y_bus maps +Z -> +X: w=cos(45), y=sin(45)
        q_vertical = [float(np.cos(np.pi / 4.0)), 0.0, float(np.sin(np.pi / 4.0)), 0.0]
        w0_nom = TargetPanelFrame.from_nominal_handoff_goal(
            {
                "target_position_service_m": [1.5285, 0.0, 0.05],
                "target_orientation_service_wxyz": q_vertical,
            }
        )
        w0_av = TargetPanelFrame.from_nominal_handoff_goal(
            {
                "target_position_service_m": [1.6235, 0.0, 0.05],
                "target_orientation_service_wxyz": q_vertical,
            }
        )
        self.assertAlmostEqual(
            float(w0_av.origin_bus_m[0] - w0_nom.origin_bus_m[0]), 0.095, places=5
        )

    def test_preserve_worksurface_yaw_rotation_retains_jaw_azimuth(self) -> None:
        # Source tool jaw axis +Y_ee rotated 90 deg in XY -> +X_source (1, 0, 0)
        rot_90 = np.array(
            [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=float
        )
        preserved = preserve_worksurface_yaw_rotation(rot_90, SERVICE_READY_ROT_BUS)
        np.testing.assert_allclose(preserved[:, 1], [1.0, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(preserved[:, 2], [0.0, 0.0, -1.0], atol=1e-6)
        self.assertAlmostEqual(float(np.linalg.det(preserved)), 1.0, places=6)

    def test_start_capture_service_scene_forwards_panel400_layout_fields(self) -> None:
        from adapters.spacesim.client import SpaceSimClient

        captured = {}
        client = SpaceSimClient("http://127.0.0.1:9999", "u", "p")
        client._request = lambda method, path, json_body=None, **kw: captured.update(
            json_body or {}
        ) or {"ok": True}  # type: ignore[method-assign]
        client.start_capture_service_scene(
            policy_evaluation_task="cross_transfer_aviation_plug",
            layout_pool_path="/data/panel400/pool.json",
            target_layout_id="001",
            service_layout_id="002",
            target_spacecraft="panel400-closed-hull",
        )
        self.assertEqual(captured["layout_pool_path"], "/data/panel400/pool.json")
        self.assertEqual(captured["target_layout_id"], "001")
        self.assertEqual(captured["service_layout_id"], "002")
        self.assertEqual(captured["target_spacecraft"], "panel400-closed-hull")
        self.assertNotIn("capture_source_colors", captured)


if __name__ == "__main__":
    unittest.main()
