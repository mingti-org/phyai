"""Unit tests for L4a grounding and L4b safety gates + ActionDispatcher."""

from __future__ import annotations

import unittest

import numpy as np

from src.contracts.actions import CommandBatch, PrimitiveCall, SkillCall
from src.contracts.observation import Observation, TelemetrySnapshot
from src.contracts.pose import Pose
from src.contracts.robot import (
    ArmSpec,
    Capabilities,
    CartesianMoveResult,
    GripperReading,
    HardwareSnapshot,
)
from src.core.execution.dispatcher import ActionDispatcher
from src.core.execution.primitives import PrimitiveExecutor
from src.core.execution.safety_gates import build_safety_gates
from src.core.grounding.box_matching import clean_boxes, marked_at_text
from src.skills.registry import build_skill_registry


class _DummyPort:
    def __init__(self) -> None:
        self.pose = Pose.of([0.2, 0.0, 0.2], np.eye(3))
        self.t = 0.0

    def capabilities(self) -> Capabilities:
        return Capabilities(
            backend_name="dummy",
            frame_name="cubesat_bus",
            arms=(ArmSpec(arm_id="main", reach_m=0.8),),
            active_arm="main",
            table_z_m=0.0,
            floor_above_table_m=0.015,
            has_wrist_wrench=True,
            supports_joint_servo=False,
        )

    def observe_hardware(self, cameras=None) -> HardwareSnapshot:
        return HardwareSnapshot(
            sim_time_s=self.t,
            frame_name="cubesat_bus",
            frame_epoch=0,
            active_arm="main",
            arm_poses={"main": self.pose},
            arm_joints={"main": (0.0,) * 6},
            grippers={"main": GripperReading(opening_m=0.05, commanded="open")},
            cameras={},
        )

    def serial_chain(self, arm_id=None):
        return None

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
        before = self.pose
        self.pose = goal
        self.t += 0.5
        dp = goal.position_m - before.position_m
        d = float(np.linalg.norm(dp))
        return CartesianMoveResult("completed", before, goal, d, d, 0.0, 0.0, 0.5, 10)

    def step_joint_targets(self, joint_rows, **kwargs):
        return self.observe_hardware()

    def actuate_gripper(self, state, **kwargs):
        self.t += 0.2
        return self.observe_hardware()

    def wait_seconds(self, seconds):
        self.t += seconds
        return self.observe_hardware()

    def go_home(self):
        return self.move_cartesian(
            Pose.identity(), linear_speed_m_s=0.05, angular_speed_rad_s=0.5
        )


class TestGroundingAndExecution(unittest.TestCase):
    def test_clean_boxes_rejects_oversized_and_unknown_camera(self) -> None:
        cleaned, notes = clean_boxes(
            {
                "scene": [100, 100, 300, 300],
                "huge": [0, 0, 900, 900],
                "bad": [10, 10, 50, 50],
            },
            cameras=("scene", "huge"),
        )
        self.assertEqual(list(cleaned.keys()), ["scene"])
        self.assertEqual(len(notes), 2)
        self.assertIn("scene at (200, 200)", marked_at_text(cleaned, "handle"))

    def test_safety_gates_block_floor_violation_and_capture_interlock(self) -> None:
        dirs = {"up": [0, 0, 1], "down": [0, 0, -1], "forward": [1, 0, 0]}
        gates = build_safety_gates(dirs)
        caps = _DummyPort().capabilities()
        obs = Observation(
            capture_time=0.0,
            images=(),
            camera_names=(),
            raw_cameras={},
            pose=Pose.of([0.2, 0.0, 0.05], np.eye(3)),
            telemetry=TelemetrySnapshot(
                0.0,
                "cubesat_bus",
                0,
                "main",
                (200.0, 0.0, 50.0),
                "DOWN",
                "LEFT",
                "open",
                70.0,
                None,
                None,
                False,
            ),
        )
        # Moving down 40 mm from z=50 mm hits z=10 mm < floor 15 mm -> refused
        v = gates.validate(
            CommandBatch(
                (PrimitiveCall(kind="move", direction="down", distance_mm=40.0),)
            ),
            obs,
            caps,
        )
        self.assertFalse(v.allowed)
        self.assertIn("hard_floor", v.reason)

        # Calling capture_handoff while active_arm=='main' -> refused
        v2 = gates.validate(
            CommandBatch(
                (SkillCall(skill="capture_handoff", params={"phase": "grasp"}),)
            ),
            obs,
            caps,
        )
        self.assertFalse(v2.allowed)
        self.assertIn("capture_interlock", v2.reason)

    def test_dispatcher_routes_primitives_and_skills_to_same_receipt(self) -> None:
        port = _DummyPort()
        table = {
            "directions": {"up": [0, 0, 1], "down": [0, 0, -1]},
            "rotations": {"yaw_left": {"axis": [0, 0, 1], "sign": 1}},
            "aliases": {},
        }
        dispatcher = ActionDispatcher(
            PrimitiveExecutor(table), build_skill_registry(("alignment_move",))
        )
        r_move = dispatcher.execute_action(
            PrimitiveCall(kind="move", direction="up", distance_mm=30.0), port
        )
        self.assertEqual(r_move.outcome, "completed")
        self.assertAlmostEqual(r_move.along_axis_mm, 30.0, places=1)

        r_skill = dispatcher.execute_action(
            SkillCall(
                skill="alignment_move",
                params={"direction": "down", "distance_mm": 20.0},
            ),
            port,
        )
        self.assertEqual(r_skill.action_type, "skill:alignment_move")
        self.assertEqual(r_skill.outcome, "completed")

    def test_visual_locator_refreshes_with_wrist_when_hint_only_has_scene(self) -> None:
        import base64
        import io
        from types import SimpleNamespace
        from PIL import Image
        from src.contracts.pose import CameraFrame
        from src.core.grounding.locator import VisualLocator

        def _depth_png16(mm: int) -> str:
            arr = np.full((32, 32), mm, dtype=np.uint16)
            buf = io.BytesIO()
            Image.fromarray(arr).save(buf, format="PNG")
            return base64.b64encode(buf.getvalue()).decode("ascii")

        class _MockLocateClient:
            def __init__(self) -> None:
                self.calls = 0

            def ask_json(self, prompt, images=(), system="", **kwargs):
                self.calls += 1
                return SimpleNamespace(
                    ok=True, text="{}", data={"boxes": {"wrist": [300, 300, 700, 700]}}
                )

        intr = ((32.0, 0.0, 16.0), (0.0, 32.0, 16.0), (0.0, 0.0, 1.0))
        cam_scene = CameraFrame(
            name="scene",
            width=32,
            height=32,
            rgb_jpeg="AA",
            depth_png16=_depth_png16(1000),
            cam2base=tuple(tuple(float(v) for v in row) for row in np.eye(4)),
            intrinsic=intr,
        )
        cam_wrist = CameraFrame(
            name="wrist",
            width=32,
            height=32,
            rgb_jpeg="AA",
            depth_png16=_depth_png16(200),
            cam2base=tuple(tuple(float(v) for v in row) for row in np.eye(4)),
            intrinsic=intr,
        )
        obs = Observation(
            capture_time=1.0,
            images=("AA", "AA"),
            camera_names=("scene", "wrist"),
            raw_cameras={"scene": cam_scene, "wrist": cam_wrist},
            pose=Pose.identity(),
            telemetry=TelemetrySnapshot(
                1.0,
                "target_panel",
                1,
                "operating",
                (0.0, 0.0, 200.0),
                "DOWN",
                "FORWARD",
                "open",
                72.5,
                None,
                None,
                False,
            ),
        )
        client = _MockLocateClient()
        loc = VisualLocator(client, {"system": "locate", "text": "{target} {cameras}"})
        res = loc.locate("grey_plug", obs, hint_boxes={"scene": [100, 100, 500, 500]})
        self.assertIsNotNone(res)
        self.assertEqual(client.calls, 1)
        self.assertEqual(res.source, "rgbd:wrist")

    def test_visual_locator_retries_full_image_box_drops_capture_wrist_and_passes_context_and_labels(
        self,
    ) -> None:
        import base64
        import io
        from types import SimpleNamespace
        from PIL import Image
        from src.contracts.pose import CameraFrame
        from src.core.grounding.locator import VisualLocator
        from src.vlm.client import QwenClient

        def _depth_png16(mm: int) -> str:
            arr = np.full((32, 32), mm, dtype=np.uint16)
            buf = io.BytesIO()
            Image.fromarray(arr).save(buf, format="PNG")
            return base64.b64encode(buf.getvalue()).decode("ascii")

        seen_prompts = []
        seen_labels = []

        class _RetryLocateClient:
            def ask_json(
                self, prompt, images=(), system="", image_labels=None, **kwargs
            ):
                seen_prompts.append(prompt)
                seen_labels.append(list(image_labels or ()))
                if len(seen_prompts) == 1:
                    return SimpleNamespace(
                        ok=True,
                        text="{}",
                        data={"boxes": {"wrist": [0, 0, 1000, 1000]}},
                    )
                return SimpleNamespace(
                    ok=True, text="{}", data={"boxes": {"wrist": [300, 300, 500, 500]}}
                )

        intr = ((32.0, 0.0, 16.0), (0.0, 32.0, 16.0), (0.0, 0.0, 1.0))
        cam_scene = CameraFrame(
            name="scene",
            width=32,
            height=32,
            rgb_jpeg="AA",
            depth_png16=_depth_png16(1000),
            cam2base=tuple(tuple(float(v) for v in row) for row in np.eye(4)),
            intrinsic=intr,
        )
        cam_wrist = CameraFrame(
            name="wrist",
            width=32,
            height=32,
            rgb_jpeg="AA",
            depth_png16=_depth_png16(200),
            cam2base=tuple(tuple(float(v) for v in row) for row in np.eye(4)),
            intrinsic=intr,
        )
        cam_cap = CameraFrame(name="capture_wrist", width=32, height=32, rgb_jpeg="AA")
        obs = Observation(
            capture_time=1.0,
            images=("S", "W", "C"),
            camera_names=("scene", "wrist", "capture_wrist"),
            raw_cameras={
                "scene": cam_scene,
                "wrist": cam_wrist,
                "capture_wrist": cam_cap,
            },
            pose=Pose.identity(),
            telemetry=TelemetrySnapshot(
                1.0,
                "target_panel",
                1,
                "operating",
                (0.0, 0.0, 200.0),
                "DOWN",
                "FORWARD",
                "open",
                72.5,
                None,
                None,
                False,
            ),
        )
        loc = VisualLocator(
            _RetryLocateClient(),
            {
                "system": "locate",
                "text": 'TARGET TO LOCATE\n{target}\n\nCAMERAS PROVIDED\n{cameras}\n\nOUTPUT JSON SCHEMA\n{{"boxes": {{"wrist": [x0, y0, x1, y1]}}, "notes": ""}}',
            },
        )
        res = loc.locate(
            "drawer_handle",
            obs,
            context="Grasp the right-edge drawer handle on the white panel.",
        )
        self.assertIsNotNone(res)
        self.assertEqual(res.source, "rgbd:wrist")
        self.assertEqual(len(seen_prompts), 2)
        self.assertEqual(seen_labels[0], ["scene", "wrist"])
        self.assertIn(
            "SUBGOAL CONTEXT: Grasp the right-edge drawer handle", seen_prompts[0]
        )
        self.assertIn("PREVIOUS BOX REJECTED", seen_prompts[1])

        # Verify QwenClient interleaves image labels cleanly
        qc = QwenClient(url="http://127.0.0.1:9999/v1", model="test", api_key="k")
        payload, _ = qc._build_payload(
            "hi", [b"a", b"b"], "sys", 256, 0.0, False, image_labels=["scene", "wrist"]
        )
        content = payload["messages"][1]["content"]
        self.assertEqual(
            [c["type"] for c in content],
            ["text", "text", "image_url", "text", "image_url"],
        )
        self.assertIn("scene", content[1]["text"])
        self.assertIn("wrist", content[3]["text"])

    def test_visual_locator_rejects_off_panel_foreground_depth(self) -> None:
        import base64
        import io
        from types import SimpleNamespace
        from PIL import Image
        from src.contracts.pose import CameraFrame
        from src.core.grounding.locator import VisualLocator

        buf = io.BytesIO()
        Image.fromarray(np.full((32, 32), 200, dtype=np.uint16)).save(buf, format="PNG")
        depth_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        # Camera at z=0.45 looking down -Z -> depth 0.20 m lands at z = +0.25 m (> table_z + 0.14 m)
        c2b = np.eye(4)
        c2b[:3, :3] = np.diag([1.0, -1.0, -1.0])
        c2b[:3, 3] = [0.0, 0.0, 0.45]
        intr = ((32.0, 0.0, 16.0), (0.0, 32.0, 16.0), (0.0, 0.0, 1.0))
        cam_wrist = CameraFrame(
            name="wrist",
            width=32,
            height=32,
            rgb_jpeg="AA",
            depth_png16=depth_b64,
            cam2base=tuple(tuple(float(v) for v in row) for row in c2b),
            intrinsic=intr,
        )
        loc = VisualLocator(SimpleNamespace(), {"system": "s", "text": "{target}"})
        res = loc.fuse_boxes_to_3d(
            "drawer",
            {"wrist": [300, 300, 500, 500]},
            {"wrist": cam_wrist},
            table_z_m=0.0,
        )
        # Should skip off-panel rgbd:wrist (z=+0.25 m) and fall back to plane projection at z=0.0
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.source, "plane:wrist")

    def test_safety_gate_blocks_move_above_workspace_ceiling_and_locator_refreshes_plane_hint(
        self,
    ) -> None:
        from types import SimpleNamespace
        from src.contracts.pose import CameraFrame
        from src.core.grounding.locator import VisualLocator

        dirs = {"up": [0, 0, 1], "down": [0, 0, -1]}
        gates = build_safety_gates(dirs)
        caps = Capabilities(
            backend_name="dummy",
            frame_name="target_panel",
            arms=(ArmSpec(arm_id="operating", reach_m=0.8),),
            active_arm="operating",
            table_z_m=0.0,
            floor_above_table_m=-0.015,
            ceiling_above_table_m=0.185,
            has_wrist_wrench=True,
        )
        obs = Observation(
            capture_time=0.0,
            images=("W",),
            camera_names=("wrist",),
            raw_cameras={},
            pose=Pose.of([0.0, 0.0, 0.16], np.eye(3)),
            telemetry=TelemetrySnapshot(
                0.0,
                "target_panel",
                1,
                "operating",
                (0.0, 0.0, 160.0),
                "DOWN",
                "FORWARD",
                "close",
                45.0,
                True,
                None,
                False,
            ),
        )
        # Raw move up 40 mm -> z=200 mm > ceiling 185 mm -> refused
        v = gates.validate(
            CommandBatch(
                (PrimitiveCall(kind="move", direction="up", distance_mm=40.0),)
            ),
            obs,
            caps,
        )
        self.assertFalse(v.allowed)
        self.assertIn("workspace ceiling", v.reason)
        # linear_pull_push is allowed (clamps smoothly at ceiling and floor inside skill)
        v_skill = gates.validate(
            CommandBatch(
                (
                    SkillCall(
                        skill="linear_pull_push",
                        params={"direction": "up", "max_distance_mm": 120.0},
                    ),
                )
            ),
            obs,
            caps,
        )
        self.assertTrue(v_skill.allowed)
        v_down_skill = gates.validate(
            CommandBatch(
                (
                    SkillCall(
                        skill="linear_pull_push",
                        params={"direction": "down", "max_distance_mm": 220.0},
                    ),
                )
            ),
            obs,
            caps,
        )
        self.assertTrue(v_down_skill.allowed)

        # Locator must refresh via VLM when plan-time hint falls back to non-RGB-D plane projection
        c2b = np.eye(4)
        c2b[:3, :3] = np.diag([1.0, -1.0, -1.0])
        c2b[:3, 3] = [0.0, 0.0, 0.25]
        intr = ((32.0, 0.0, 16.0), (0.0, 32.0, 16.0), (0.0, 0.0, 1.0))
        cam_no_depth = CameraFrame(
            name="wrist",
            width=32,
            height=32,
            rgb_jpeg="AA",
            depth_png16=None,
            cam2base=tuple(tuple(float(v) for v in row) for row in c2b),
            intrinsic=intr,
        )
        obs_cam = Observation(
            capture_time=0.0,
            images=("W",),
            camera_names=("wrist",),
            raw_cameras={"wrist": cam_no_depth},
            pose=Pose.identity(),
            telemetry=obs.telemetry,
        )
        calls = []

        class _RefreshClient:
            def ask_json(self, prompt, images=(), system="", **kwargs):
                calls.append(prompt)
                return SimpleNamespace(
                    ok=True, text="{}", data={"boxes": {"wrist": [800, 250, 920, 420]}}
                )

        loc = VisualLocator(
            _RefreshClient(), {"system": "s", "text": "{target} {cameras}"}
        )
        res = loc.locate(
            "right-edge drawer handle",
            obs_cam,
            hint_boxes={"wrist": [180, 480, 380, 620]},
            table_z_m=0.0,
        )
        self.assertIsNotNone(res)
        self.assertEqual(len(calls), 1)

    def test_visual_locator_strips_background_panel_for_protruding_object_in_wrist_rgbd(
        self,
    ) -> None:
        import base64
        import io
        from types import SimpleNamespace
        from PIL import Image
        from src.contracts.pose import CameraFrame
        from src.core.grounding.locator import VisualLocator

        # 40x40 depth map from camera at z=0.20 looking down (-Z):
        # Upper half of box (rows 10..20) = flat background panel at z=0.0 (depth 200 mm)
        # Lower half of box (rows 20..30) = protruding plug/handle at z=0.028 m (depth 172 mm)
        arr = np.full((40, 40), 200, dtype=np.uint16)
        arr[20:30, 12:28] = 172
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        depth_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        c2b = np.eye(4)
        c2b[:3, :3] = np.diag([1.0, -1.0, -1.0])
        c2b[:3, 3] = [0.0, 0.0, 0.20]
        intr = ((40.0, 0.0, 20.0), (0.0, 40.0, 20.0), (0.0, 0.0, 1.0))
        cam_wrist = CameraFrame(
            name="wrist",
            width=40,
            height=40,
            rgb_jpeg="AA",
            depth_png16=depth_b64,
            cam2base=tuple(tuple(float(v) for v in row) for row in c2b),
            intrinsic=intr,
        )
        loc = VisualLocator(SimpleNamespace(), {"system": "s", "text": "{target}"})
        res = loc.fuse_boxes_to_3d(
            "protruding_plug",
            {"wrist": [250, 250, 750, 750]},
            {"wrist": cam_wrist},
            table_z_m=0.0,
        )
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.source, "rgbd:wrist")
        # Centroid must snap to protruding object (z ~ 28 mm, y < 0), NOT dragged to panel z ~ 14 mm
        self.assertGreater(float(res.point_m[2]), 0.024)

    def test_lateral_move_allowed_at_ceiling_and_reground_skips_occlusion_zone(
        self,
    ) -> None:
        from src.contracts.pose import CameraFrame
        from src.core.execution.subgoal_runner import SubgoalRunner
        from src.core.grounding.locator import LocatedTarget

        dirs = {"up": [0, 0, 1], "down": [0, 0, -1], "backward": [-1, 0, 0]}
        gates = build_safety_gates(dirs)
        caps = Capabilities(
            backend_name="dummy",
            frame_name="target_panel",
            arms=(ArmSpec(arm_id="operating", reach_m=0.8),),
            active_arm="operating",
            table_z_m=0.0,
            floor_above_table_m=-0.015,
            ceiling_above_table_m=0.185,
            has_wrist_wrench=True,
        )
        obs_high = Observation(
            capture_time=0.0,
            images=("W",),
            camera_names=("wrist",),
            raw_cameras={
                "wrist": CameraFrame(name="wrist", width=32, height=32, rgb_jpeg="AA")
            },
            pose=Pose.of([0.07, 0.0, 0.186], np.eye(3)),
            telemetry=TelemetrySnapshot(
                0.0,
                "target_panel",
                1,
                "operating",
                (70.0, 0.0, 186.0),
                "DOWN",
                "FORWARD",
                "open",
                72.5,
                None,
                None,
                False,
            ),
        )
        # Pure lateral move at z=186 mm > ceiling 185 mm must NOT be blocked
        v_lat = gates.validate(
            CommandBatch(
                (PrimitiveCall(kind="move", direction="backward", distance_mm=50.0),)
            ),
            obs_high,
            caps,
        )
        self.assertTrue(v_lat.allowed)
        # Upward move from z=186 mm must still be blocked
        v_up = gates.validate(
            CommandBatch(
                (PrimitiveCall(kind="move", direction="up", distance_mm=10.0),)
            ),
            obs_high,
            caps,
        )
        self.assertFalse(v_up.allowed)

        loc = LocatedTarget(
            target="plug",
            point_m=np.array([0.005, -0.12, 0.029]),
            source="rgbd:wrist",
            error_mm=10.0,
        )
        ref_pos = np.array([0.07, 0.0, 0.175])
        # Lateral shift at high standoff (z=175 mm >= 84 mm, xy=120 mm) -> reground allowed
        obs_overhead = Observation(
            capture_time=1.0,
            images=("W",),
            camera_names=("wrist",),
            raw_cameras={
                "wrist": CameraFrame(name="wrist", width=32, height=32, rgb_jpeg="AA")
            },
            pose=Pose.of([0.005, -0.12, 0.175], np.eye(3)),
            telemetry=obs_high.telemetry,
        )
        self.assertTrue(
            SubgoalRunner._should_reground(
                obs_overhead, ref_pos, 0, located=loc, table_z_m=0.0
            )
        )
        # Descended into finger-occlusion zone (z=20 mm < 84 mm) -> NEVER clobber overhead rgbd:wrist lock
        obs_close = Observation(
            capture_time=2.0,
            images=("W",),
            camera_names=("wrist",),
            raw_cameras={
                "wrist": CameraFrame(name="wrist", width=32, height=32, rgb_jpeg="AA")
            },
            pose=Pose.of([0.005, -0.12, 0.020], np.eye(3)),
            telemetry=obs_high.telemetry,
        )
        self.assertFalse(
            SubgoalRunner._should_reground(
                obs_close,
                np.array([0.005, -0.12, 0.175]),
                1,
                located=loc,
                table_z_m=0.0,
            )
        )


if __name__ == "__main__":
    unittest.main()


def test_recessed_cavity_center_recovers_shifted_box_and_through_hole():
    """Oblique 45-deg wrist camera + 25px VLM box jitter + see-through hole + foreground plug corner."""
    import base64
    import io
    import math
    import numpy as np
    from PIL import Image
    from src.contracts.pose import CameraFrame
    from src.core.grounding.locator import VisualLocator

    w, h = 256, 256
    fx = fy = 260.0
    cx, cy = 128.0, 128.0
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=float)
    eye = np.array([0.015, -0.065, 0.160], dtype=float)
    z_cam = np.array(
        [math.sin(math.radians(45)), 0.0, -math.cos(math.radians(45))], dtype=float
    )
    x_cam = np.array([0.0, -1.0, 0.0], dtype=float)
    y_cam = np.cross(z_cam, x_cam)
    T = np.eye(4, dtype=float)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x_cam, y_cam, z_cam, eye

    hole_x, hole_y, hole_r = (
        0.175,
        -0.065,
        0.02025,
    )  # 40.5 mm circular through-hole on z=0
    rows, cols = np.mgrid[0:h, 0:w]
    xc = (cols - cx) / fx
    yc = (rows - cy) / fy
    dirs = T[:3, :3] @ np.vstack((xc.ravel(), yc.ravel(), np.ones(h * w)))
    dist_plane = (0.0 - eye[2]) / dirs[2, :]
    pts_plane = eye[:, None] + dirs * dist_plane[None, :]
    px_x = pts_plane[0, :].reshape(h, w)
    px_y = pts_plane[1, :].reshape(h, w)
    depth_plane = dist_plane.reshape(h, w)
    r_hole = np.hypot(px_x - hole_x, px_y - hole_y)
    depth_m = depth_plane.copy()
    in_hole = r_hole < hole_r
    depth_m[in_hole] = depth_plane[in_hole] + 0.08  # deep inner wall (Z < -0.05m)
    depth_m[r_hole < hole_r * 0.5] = 0.0  # through-hole open to infinite sky!
    depth_m[142:165, 110:128] = 0.095  # Z ≈ +0.093m foreground held plug corner!

    arr16 = np.clip(np.round(depth_m * 1000.0), 0, 65535).astype(np.uint16)
    buf = io.BytesIO()
    Image.fromarray(arr16).save(buf, format="PNG")
    cam = CameraFrame(
        name="wrist",
        width=w,
        height=h,
        intrinsic=K.tolist(),
        cam2base=T.tolist(),
        depth_png16=base64.b64encode(buf.getvalue()).decode("ascii"),
        depth_scale=0.001,
    )
    in_c = T[:3, :3].T @ (np.array([hole_x, hole_y, 0.0]) - eye)
    u_true = float(fx * in_c[0] / in_c[2] + cx)
    v_true = float(fy * in_c[1] / in_c[2] + cy)
    box_shifted = [
        int((u_true - 8) / w * 1000),
        int((v_true - 34) / h * 1000),
        int((u_true + 44) / w * 1000),
        int((v_true + 24) / h * 1000),
    ]
    locator = VisualLocator(vlm_client=None, locate_prompt={})
    res = locator.fuse_boxes_to_3d(
        "socket", {"wrist": box_shifted}, {"wrist": cam}, table_z_m=0.0
    )
    assert res is not None
    err_xy_mm = float(
        np.hypot(res.point_m[0] - hole_x, res.point_m[1] - hole_y) * 1000.0
    )
    assert (
        err_xy_mm < 2.5
    ), f"Expected <2.5mm cavity center accuracy, got {err_xy_mm:.2f} mm ({res.point_m})"
    assert abs(float(res.point_m[2])) < 1e-4

    # Non-regression: protruding plug (Z=+30mm) must NOT trigger cavity mode!
    depth_plug = depth_plane.copy()
    in_plug = r_hole < 0.022
    depth_plug[in_plug] = ((0.030 - eye[2]) / dirs[2, :].reshape(h, w))[in_plug]
    arr16_p = np.clip(np.round(depth_plug * 1000.0), 0, 65535).astype(np.uint16)
    buf_p = io.BytesIO()
    Image.fromarray(arr16_p).save(buf_p, format="PNG")
    cam_plug = CameraFrame(
        name="wrist",
        width=w,
        height=h,
        intrinsic=K.tolist(),
        cam2base=T.tolist(),
        depth_png16=base64.b64encode(buf_p.getvalue()).decode("ascii"),
        depth_scale=0.001,
    )
    box_plug = [
        int((u_true - 28) / w * 1000),
        int((v_true - 28) / h * 1000),
        int((u_true + 28) / w * 1000),
        int((v_true + 28) / h * 1000),
    ]
    res_p = locator.fuse_boxes_to_3d(
        "plug", {"wrist": box_plug}, {"wrist": cam_plug}, table_z_m=0.0
    )
    assert res_p is not None
    assert (
        float(res_p.point_m[2]) > 0.020
    ), f"Expected protruding plug Z>20mm, got {res_p.point_m}"
