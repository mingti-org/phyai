from __future__ import annotations

import numpy as np


def test_recessed_cavity_rejects_open_border_deep_space_and_plane_skips_empty_box() -> (
    None
):
    import base64, io
    from src.contracts.pose import CameraFrame
    from PIL import Image
    from src.kinematics.camera_geometry import recessed_cavity_center_on_plane
    from src.core.grounding.locator import VisualLocator

    w, h = 160, 120
    k = [[200.0, 0.0, 80.0], [0.0, 200.0, 60.0], [0.0, 0.0, 1.0]]
    # Camera looking straight down from z=0.30m
    t = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.30],
        [0.0, 0.0, 0.0, 1.0],
    ]
    # Left half is open deep space (depth=0.0), right half is solid panel at z=0.0 (depth=0.30m)
    depth = np.full((h, w), 0.30, dtype=np.float32)
    depth[:, :70] = 0.0
    cam_wrist = CameraFrame(
        name="wrist", width=w, height=h, intrinsic=k, cam2base=t, depth_scale=0.001
    )
    # Box overlapping the left deep-space border must NOT be mistaken for a recessed cavity!
    assert (
        recessed_cavity_center_on_plane(cam_wrist, [5.0, 25.0, 55.0, 85.0], depth, 0.0)
        is None
    )

    # Encode depth_png16 for wrist (all empty space in box) and scene (valid surface)
    arr_w = np.round(depth * 1000.0).astype(np.uint16)
    buf_w = io.BytesIO()
    Image.fromarray(arr_w).save(buf_w, format="PNG")
    cam_w = CameraFrame(
        name="wrist",
        width=w,
        height=h,
        intrinsic=k,
        cam2base=t,
        depth_png16=base64.b64encode(buf_w.getvalue()).decode("ascii"),
        depth_scale=0.001,
    )

    depth_s = np.full((h, w), 0.30, dtype=np.float32)
    buf_s = io.BytesIO()
    Image.fromarray(np.round(depth_s * 1000.0).astype(np.uint16)).save(
        buf_s, format="PNG"
    )
    cam_s = CameraFrame(
        name="scene",
        width=w,
        height=h,
        intrinsic=k,
        cam2base=t,
        depth_png16=base64.b64encode(buf_s.getvalue()).decode("ascii"),
        depth_scale=0.001,
    )

    loc = VisualLocator(None, {}, max_range_m=1.2)
    # Wrist boxes deep space [0, 200, 350, 700] while scene boxes solid surface [450, 450, 550, 550]
    res = loc.fuse_boxes_to_3d(
        "target socket",
        {"wrist": [0, 200, 350, 700], "scene": [450, 450, 550, 550]},
        {"wrist": cam_w, "scene": cam_s},
        table_z_m=0.0,
    )
    assert res is not None
    assert res.source.endswith("scene")


def test_subgoal_runner_reuses_verified_anchor_only_when_same_target_and_aligned() -> (
    None
):
    from src.contracts.deliberation import (
        EpisodeExecutionContext,
        Subgoal,
        SubgoalState,
    )
    from types import SimpleNamespace
    from src.contracts.pose import Pose
    from src.core.execution.subgoal_runner import SubgoalRunner

    ctx = EpisodeExecutionContext(frame_epoch=1, table_z_m=0.0)
    ctx.anchor_point_by_arm["operating"] = (
        "LARGE circular socket with four pin holes on upper green plate",
        np.array([0.164, -0.135, 0.0]),
    )
    obs = SimpleNamespace(
        pose=Pose.of([0.166, -0.136, 0.160], np.eye(3)),
        telemetry=SimpleNamespace(
            frame_name="target_panel", frame_epoch=1, active_arm="operating"
        ),
    )
    sg_same = Subgoal(
        name="insert_plug",
        subgoal="insert plug",
        criterion="seated",
        target="LARGE circular socket with four pin holes on upper green plate",
    )
    st = SubgoalState(subgoal_name="insert_plug", target_label=sg_same.target)
    loc = SubgoalRunner._reuse_verified_anchor(sg_same, ctx, obs, st)
    assert loc is not None
    assert loc.source == "rgbd:wrist"
    assert np.allclose(loc.point_m, [0.164, -0.135, 0.0])

    # Different target must NOT reuse anchor
    sg_diff = Subgoal(
        name="retract",
        subgoal="retract",
        criterion="clear",
        target="triangular green plate",
    )
    assert (
        SubgoalRunner._reuse_verified_anchor(
            sg_diff, ctx, obs, SubgoalState(subgoal_name="retract")
        )
        is None
    )

    # Far-away TCP (> 18 mm) must NOT reuse anchor
    obs_far = SimpleNamespace(
        pose=Pose.of([0.050, -0.135, 0.160], np.eye(3)),
        telemetry=SimpleNamespace(
            frame_name="target_panel", frame_epoch=1, active_arm="operating"
        ),
    )
    assert (
        SubgoalRunner._reuse_verified_anchor(
            sg_same, ctx, obs_far, SubgoalState(subgoal_name="insert_plug")
        )
        is None
    )


def test_locator_rejects_elevated_off_panel_wrist_decoy_when_scene_agrees_with_panel() -> (
    None
):
    import base64, io
    from PIL import Image
    from src.contracts.pose import CameraFrame
    from src.core.grounding.locator import VisualLocator

    w, h = 160, 120
    k = [[200.0, 0.0, 80.0], [0.0, 200.0, 60.0], [0.0, 0.0, 1.0]]
    # Wrist camera over [-0.15, 0.0, 0.30] sees detached lower bus deck at z=+0.075m (depth=0.225m)
    t_w = [
        [1.0, 0.0, 0.0, -0.15],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.30],
        [0.0, 0.0, 0.0, 1.0],
    ]
    depth_w = np.full((h, w), 0.225, dtype=np.float32)
    buf_w = io.BytesIO()
    Image.fromarray(np.round(depth_w * 1000.0).astype(np.uint16)).save(
        buf_w, format="PNG"
    )
    cam_w = CameraFrame(
        name="wrist",
        width=w,
        height=h,
        intrinsic=k,
        cam2base=t_w,
        depth_png16=base64.b64encode(buf_w.getvalue()).decode("ascii"),
        depth_scale=0.001,
    )

    # Scene camera over [+0.16, 0.0, 0.50] sees real panel surface at z=0.0m (depth=0.50m)
    t_s = [
        [1.0, 0.0, 0.0, 0.16],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.50],
        [0.0, 0.0, 0.0, 1.0],
    ]
    depth_s = np.full((h, w), 0.50, dtype=np.float32)
    buf_s = io.BytesIO()
    Image.fromarray(np.round(depth_s * 1000.0).astype(np.uint16)).save(
        buf_s, format="PNG"
    )
    cam_s = CameraFrame(
        name="scene",
        width=w,
        height=h,
        intrinsic=k,
        cam2base=t_s,
        depth_png16=base64.b64encode(buf_s.getvalue()).decode("ascii"),
        depth_scale=0.001,
    )

    loc = VisualLocator(None, {}, max_range_m=1.5)
    res = loc.fuse_boxes_to_3d(
        "upper plate socket",
        {"wrist": [0, 500, 300, 700], "scene": [400, 400, 600, 600]},
        {"wrist": cam_w, "scene": cam_s},
        table_z_m=0.0,
    )
    assert res is not None
    assert res.source == "rgbd:scene"
    assert abs(float(res.point_m[0]) - 0.16) < 0.02
    assert abs(float(res.point_m[2])) < 0.02


def test_primitive_move_auto_guards_downward_descent_while_holding_part() -> None:
    from src.contracts.actions import PrimitiveCall
    from src.contracts.pose import Pose
    from src.contracts.robot import (
        Capabilities,
        CartesianMoveResult,
        GripperReading,
        HardwareSnapshot,
    )
    from src.core.execution.primitives import PrimitiveExecutor

    recorded = []

    class _Port:
        def capabilities(self):
            return Capabilities(
                backend_name="test",
                frame_name="target_panel",
                has_table=True,
                table_z_m=0.0,
                supports_contact_stop=True,
            )

        def observe_hardware(self, cameras=()):
            return HardwareSnapshot(
                sim_time_s=0.0,
                frame_name="target_panel",
                frame_epoch=1,
                active_arm="operating",
                arm_poses={"operating": Pose.of([0.16, -0.07, 0.166], np.eye(3))},
                arm_joints={"operating": (0.0,) * 6},
                grippers={
                    "operating": GripperReading(commanded="close", opening_m=0.046)
                },
                cameras={},
            )

        def move_cartesian(self, goal, **kwargs):
            recorded.append(kwargs)
            p0 = self.observe_hardware().active_pose()
            return CartesianMoveResult(
                "contact_stopped",
                p0,
                p0.moved([0, 0, -0.08]),
                0.08,
                0.08,
                0.0,
                0.0,
                1.0,
                20,
                abort_reason="contact_force_limit",
            )

    ex = PrimitiveExecutor(
        {
            "directions": {"down": [0, 0, -1], "up": [0, 0, 1]},
            "rotations": {},
            "aliases": {},
        }
    )
    ex.execute(PrimitiveCall(kind="move", direction="down", distance_mm=160.0), _Port())  # type: ignore[arg-type]
    assert recorded and recorded[0]["stop_on_contact"] is True
    assert recorded[0]["contact_force_limit_n"] == 7.0


def test_recessed_cavity_rejects_thin_seam() -> None:
    from src.contracts.pose import CameraFrame
    from src.kinematics.camera_geometry import recessed_cavity_center_on_plane

    w, h = 160, 120
    k = [[200.0, 0.0, 80.0], [0.0, 200.0, 60.0], [0.0, 0.0, 1.0]]
    t = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.30],
        [0.0, 0.0, 0.0, 1.0],
    ]
    depth = np.full((h, w), 0.30, dtype=np.float32)
    # Thin 4px x 50px seam slit (aspect > 10:1) surrounded by panel at z=0
    depth[35:85, 78:82] = 0.34
    cam = CameraFrame(
        name="wrist", width=w, height=h, intrinsic=k, cam2base=t, depth_scale=0.001
    )
    assert (
        recessed_cavity_center_on_plane(cam, [60.0, 30.0, 100.0, 90.0], depth, 0.0)
        is None
    )
