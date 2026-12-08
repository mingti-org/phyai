"""Unit tests for cross-worksurface visual grounding safety and occlusion continuity."""

from __future__ import annotations

import base64
import io
import unittest

import numpy as np
from PIL import Image

from src.contracts.actions import SkillCall
from src.contracts.observation import Observation, TelemetrySnapshot
from src.contracts.pose import CameraFrame, Pose
from src.contracts.robot import Capabilities
from src.core.execution.safety_gates import CaptureInterlockGate
from src.core.grounding.locator import VisualLocator


def _make_depth_camera(name: str, depth_mm: int, cam_z_m: float) -> CameraFrame:
    buf = io.BytesIO()
    Image.fromarray(np.full((32, 32), int(depth_mm), dtype=np.uint16)).save(
        buf, format="PNG"
    )
    depth_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    c2b = np.eye(4)
    c2b[:3, :3] = np.diag([1.0, -1.0, -1.0])
    c2b[:3, 3] = [0.0, 0.0, float(cam_z_m)]
    intr = ((32.0, 0.0, 16.0), (0.0, 32.0, 16.0), (0.0, 0.0, 1.0))
    return CameraFrame(
        name=name,
        width=32,
        height=32,
        rgb_jpeg="AA",
        depth_png16=depth_b64,
        cam2base=tuple(tuple(float(v) for v in row) for row in c2b),
        intrinsic=intr,
    )


class TestWorksurfaceGrounding(unittest.TestCase):
    def test_scene_overview_rejects_wrong_spacecraft_box_off_active_worksurface(
        self,
    ) -> None:
        cam_scene = _make_depth_camera("scene", depth_mm=220, cam_z_m=0.60)
        loc = VisualLocator(vlm_client=None, locate_prompt={})
        res = loc.fuse_boxes_to_3d(
            "service socket",
            {"scene": [300, 300, 500, 500]},
            {"scene": cam_scene},
            table_z_m=0.0,
        )
        self.assertIsNone(res)

    def test_wrist_plane_candidate_rejects_far_off_surface_but_keeps_close_occlusion(
        self,
    ) -> None:
        loc = VisualLocator(vlm_client=None, locate_prompt={})
        # Far off-surface spacecraft hull (0.50 m away from camera at z=0.80 -> z_world = +0.30 m > +0.18 m, dist=0.50 > 0.30)
        cam_far = _make_depth_camera("wrist", depth_mm=500, cam_z_m=0.80)
        self.assertIsNone(
            loc._plane_candidate(
                "wrist",
                [350, 350, 650, 650],
                cam_far,
                "socket",
                {"wrist": [350, 350, 650, 650]},
                0.0,
            )
        )
        # Behind active worksurface plane (0.85 m away from camera at z=0.60 -> z_world = -0.25 m < -0.12 m)
        cam_behind = _make_depth_camera("wrist", depth_mm=850, cam_z_m=0.60)
        self.assertIsNone(
            loc._plane_candidate(
                "wrist",
                [350, 350, 650, 650],
                cam_behind,
                "socket",
                {"wrist": [350, 350, 650, 650]},
                0.0,
            )
        )
        # Close-range foreground occlusion (held plug 0.14 m from wrist at z=0.35 -> z_world=+0.21 > +0.18, dist=0.14 <= 0.30)
        cam_close = _make_depth_camera("wrist", depth_mm=140, cam_z_m=0.35)
        res = loc._plane_candidate(
            "wrist",
            [350, 350, 650, 650],
            cam_close,
            "socket",
            {"wrist": [350, 350, 650, 650]},
            0.0,
        )
        self.assertIsNotNone(res)
        self.assertEqual(res.source, "plane:wrist")

    def test_capture_interlock_gate_allows_switch_worksurface_only_in_operating_phase(
        self,
    ) -> None:
        gate = CaptureInterlockGate()
        caps = Capabilities(
            backend_name="mock",
            active_arm="operating",
            frame_name="target_panel",
            frame_epoch=1,
        )
        obs_op = Observation(
            capture_time=0.0,
            images=(),
            camera_names=(),
            raw_cameras={},
            pose=Pose(position_m=np.zeros(3), rotation=np.eye(3)),
            telemetry=TelemetrySnapshot(
                sim_time_s=0.0,
                frame_name="target_panel",
                frame_epoch=1,
                active_arm="operating",
                tcp_position_mm=(0.0, 0.0, 0.0),
                tool_approach_dir="-Z",
                jaw_opening_axis_desc="Y",
                gripper_commanded="open",
                jaw_separation_mm=40.0,
                holding_inferred=False,
                clearance_mm=150.0,
                clearance_measured_live=True,
            ),
        )
        obs_cap = Observation(
            capture_time=0.0,
            images=(),
            camera_names=(),
            raw_cameras={},
            pose=Pose(position_m=np.zeros(3), rotation=np.eye(3)),
            telemetry=TelemetrySnapshot(
                sim_time_s=0.0,
                frame_name="cubesat_bus",
                frame_epoch=0,
                active_arm="capture",
                tcp_position_mm=(0.0, 0.0, 0.0),
                tool_approach_dir="+X",
                jaw_opening_axis_desc="Y",
                gripper_commanded="open",
                jaw_separation_mm=40.0,
                holding_inferred=False,
                clearance_mm=150.0,
                clearance_measured_live=False,
            ),
        )
        switch_call = SkillCall(
            skill="capture_handoff",
            params={"phase": "switch_worksurface", "worksurface": "service_panel"},
        )
        pull_call = SkillCall(skill="capture_handoff", params={"phase": "pull"})
        self.assertTrue(gate.check(switch_call, obs_op, caps, {}).allowed)
        self.assertFalse(gate.check(switch_call, obs_cap, caps, {}).allowed)
        self.assertFalse(gate.check(pull_call, obs_op, caps, {}).allowed)
        self.assertTrue(gate.check(pull_call, obs_cap, caps, {}).allowed)


if __name__ == "__main__":
    unittest.main()
