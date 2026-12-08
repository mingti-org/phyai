"""High-fidelity SpaceSim wire-contract and Carbon-review regression tests (P0-1..P0-8, P1-1..P1-5)."""

from __future__ import annotations

import base64
import io
import os
import unittest
from typing import Any, Dict, List
from unittest.mock import patch

import numpy as np
from PIL import Image

from adapters.spacesim.capture_service_adapter import SpaceSimCaptureServiceAdapter
from adapters.spacesim.config import SpaceSimConfig
from adapters.spacesim.panel_frame import TargetPanelFrame
from adapters.spacesim.session import SpaceSimSessionCore, decode_wrench_window
from adapters.spacesim.workbench_adapter import SpaceSimWorkbenchAdapter
from evals.run_mission import _instantiate_adapter, build_parser
from src.contracts.actions import PrimitiveCall
from src.contracts.pose import Pose
from src.contracts.profiles import load_control_profile, load_env_profile
from src.core.execution.primitives import PrimitiveExecutor
from src.kinematics.transforms import axis_angle_to_matrix, quat_wxyz_to_matrix


def _tiny_jpeg_b64() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), (120, 140, 160)).save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _sample_single_obs(sim_ns: int = 1_000_000_000, seq: int = 0) -> Dict[str, Any]:
    img = {"width": 16, "height": 16, "rgb_jpeg": _tiny_jpeg_b64()}
    return {
        "render_session_id": "render-1",
        "render_frame_id": f"frame-{seq}",
        "observation_sequence": seq,
        "sim_time_ns": sim_ns,
        "state": [0.0] * 6 + [1.0],
        "arms_pose": {
            "single": {
                "position_m": [0.3, 0.0, 0.25],
                "orientation_wxyz": [0.0, 1.0, 0.0, 0.0],  # 180 deg about X (facing -Z)
            }
        },
        "images": {"base": img, "left_wrist": img},
        "kinematics": {
            "schema": "serial_chain_fk_v1",
            "frame": "cubesat_bus",
            "joint_names": [f"j{i}" for i in range(6)],
            "joint_limits_rad": [[-3.14, 3.14] for _ in range(6)],
            "segments": [
                {
                    "name": f"seg{i}",
                    "position": [0.05, 0.0, 0.0],
                    "rotation": np.eye(3).tolist(),
                    "axis": [0.0, 0.0, 1.0],
                    "joint_index": i,
                }
                for i in range(6)
            ],
        },
        "wrist_wrench_samples": [
            {
                "frame": "sensor_site",
                "sample_time_ns": str(sim_ns - 5_000_000),
                "interval_end_time_ns": str(sim_ns),
                "force_n": [0.0, 0.0, 10.0],
                "torque_nm": [0.0, 0.0, 0.5],
            }
        ],
    }


class _StrictSpaceSimWireClient:
    """Enforces exact SpaceSim PolicyStart / PolicyStep / restore_checkpoint wire rules."""

    def __init__(self) -> None:
        self.active_session_id = "sess-1"
        self.step_calls: List[Dict[str, Any]] = []
        self.closed = False

    def login(self) -> None:
        return

    def start_layout_scene(self, **kwargs: Any) -> Dict[str, Any]:
        return {"ok": True}

    def wait_for_scene_ready(self) -> Dict[str, Any]:
        return {"ready": True}

    def start_policy_session(self, **kwargs: Any) -> Dict[str, Any]:
        instr = str(kwargs.get("instruction") or "")
        if len(instr.strip()) < 1:
            raise AssertionError(
                "HTTP 422: PolicyStart.instruction must satisfy min_length=1"
            )
        return {
            "session_id": self.active_session_id,
            "done": False,
            "steps": 0,
            "observation": _sample_single_obs(),
        }

    def step_policy(self, session_id: str, **kwargs: Any) -> Dict[str, Any]:
        if session_id != self.active_session_id:
            raise AssertionError(
                f"HTTP 404: stale session_id {session_id!r} != {self.active_session_id!r}"
            )
        action_space = kwargs.get("action_space")
        if action_space not in ("joint_position", "eef_pose_absolute"):
            raise AssertionError(f"HTTP 422: illegal action_space={action_space!r}")
        if action_space == "eef_pose_absolute" and kwargs.get("kinematics") is None:
            raise AssertionError(
                "HTTP 422: eef_pose_absolute requires kinematics payload"
            )
        self.step_calls.append(dict(kwargs))
        return {
            "session_id": self.active_session_id,
            "done": False,
            "steps": len(self.step_calls),
            "observation": _sample_single_obs(
                1_020_000_000 + len(self.step_calls) * 20_000_000,
                seq=len(self.step_calls),
            ),
        }

    def save_policy_checkpoint(self, session_id: str, obs: Any) -> Dict[str, Any]:
        return {"checkpoint_id": "ckpt-1"}

    def restore_policy_checkpoint(
        self, session_id: str, checkpoint_id: str, obs: Any
    ) -> Dict[str, Any]:
        self.active_session_id = "sess-2-restored"
        return {
            "session_id": self.active_session_id,
            "done": False,
            "steps": 0,
            "observation": _sample_single_obs(1_000_000_000),
        }

    def close_policy_session(self, session_id: str) -> Dict[str, Any]:
        self.closed = True
        return {
            "evaluation": {
                "success_available": True,
                "success": True,
                "benchmark": {"score": 100.0, "status": "success"},
            }
        }

    def stop_scene(self) -> Dict[str, Any]:
        return {"ok": True}

    def close(self) -> None:
        return


class TestSpaceSimWireContracts(unittest.TestCase):
    def test_workbench_strict_wire_single_pose_cameras_kinematics_and_checkpoint_session_id(
        self,
    ) -> None:
        client = _StrictSpaceSimWireClient()
        env = load_env_profile("spacesim_single_workbench")
        cfg = SpaceSimConfig.for_single_workbench(start_scene=False, instruction="")
        adapter = SpaceSimWorkbenchAdapter(config=cfg, client=client, env_profile=env)
        adapter.connect()

        snap = adapter.observe_hardware()
        self.assertIn("scene", snap.cameras)
        self.assertIn("wrist", snap.cameras)
        # P0-8: sensor_site +10 N along +Z rotated by 180 deg about X becomes -10 N in cubesat_bus!
        self.assertIsNotNone(snap.wrist_wrench)
        self.assertAlmostEqual(snap.wrist_wrench.mean_force_n[2], -10.0, places=3)
        self.assertEqual(snap.wrist_wrench.samples[0].timestamp_ns, 995_000_000)

        # P0-2: eef_pose_absolute auto-populates kinematics
        adapter.move_cartesian(
            snap.active_pose().moved(np.array([0.0, 0.0, 0.01])),
            linear_speed_m_s=0.05,
            angular_speed_rad_s=0.5,
        )
        # P0-1: joint stepping sends "joint_position" (NOT "joint_position_absolute")
        adapter.step_joint_targets([[0.0] * 6])
        self.assertEqual(client.step_calls[-1]["action_space"], "joint_position")

        # P0-2: restore_checkpoint switches to new session_id cleanly
        adapter.session.restore_checkpoint("ckpt-1")
        self.assertEqual(adapter.session.state.session_id, "sess-2-restored")
        adapter.step_joint_targets([[0.0] * 6])
        adapter.close()
        self.assertTrue(adapter.collect_evaluation().passed)

    def test_target_panel_nominal_w0_stays_reachable_for_spacesim_handoff_rotation(
        self,
    ) -> None:
        hg = {
            "target_position_service_m": [0.79285, 0.01, 0.311035],
            "target_orientation_service_wxyz": [0.5, 0.5, 0.5, -0.5],
        }
        w0 = TargetPanelFrame.from_nominal_handoff_goal(hg)
        self.assertLessEqual(float(np.linalg.norm(w0.origin_bus_m)), 0.72)
        self.assertAlmostEqual(float(w0.origin_bus_m[1]), 0.01, places=3)

    def test_primitive_executor_transforms_tool_frame_by_pose_rotation(self) -> None:
        dir_table = load_env_profile("spacesim_single_workbench").load_directions()
        ex = PrimitiveExecutor(dir_table)
        # Tool rotated 180 deg around X -> tool +Z ("up") points along base -Z!
        rot_down = axis_angle_to_matrix(np.array([1.0, 0.0, 0.0]), np.pi)
        p0 = Pose.of([0.3, 0.0, 0.3], rot_down)
        recorded_goals: List[Pose] = []

        class _Port:
            def capabilities(self):
                from src.contracts.robot import Capabilities

                return Capabilities(backend_name="test", frame_name="cubesat_bus")

            def observe_hardware(self, cameras=None):
                from src.contracts.robot import GripperReading, HardwareSnapshot

                return HardwareSnapshot(
                    sim_time_s=0.0,
                    frame_name="cubesat_bus",
                    frame_epoch=0,
                    active_arm="main",
                    arm_poses={"main": p0},
                    arm_joints={"main": (0.0,) * 6},
                    grippers={"main": GripperReading()},
                    cameras={},
                )

            def move_cartesian(self, goal, **kwargs):
                from src.contracts.robot import CartesianMoveResult

                recorded_goals.append(goal)
                return CartesianMoveResult(
                    "completed", p0, goal, 0.02, 0.02, 0.0, 0.0, 0.1, 2
                )

        call = PrimitiveCall(
            kind="move", frame="tool", direction="up", distance_mm=20.0
        )
        ex.execute(call, _Port())  # type: ignore[arg-type]
        self.assertAlmostEqual(float(recorded_goals[0].position_m[2]), 0.28, places=4)

    def test_cli_instantiates_all_spacesim_and_xarm6_adapters_without_type_error(
        self,
    ) -> None:
        parser = build_parser()
        cases = [
            ["--env", "xarm6", "--instruction", "pick block"],
            ["--env", "spacesim_dual_floating", "--spacesim-episode", "ep-1"],
            [
                "--env",
                "spacesim_single_workbench",
                "--spacesim-layout-pool",
                "/p.json",
                "--spacesim-layout-id",
                "001",
                "--spacesim-task",
                "drawer_cycle",
            ],
            ["--env", "spacesim_capture_service", "--spacesim-task", "drawer_cycle"],
        ]
        with patch.dict(os.environ, {"SARM_PASSWORD": "test-secret"}):
            for argv in cases:
                args = parser.parse_args(argv)
                ep = load_env_profile(args.env)
                cp = load_control_profile(args.action_mode or ep.default_action_mode)
                adapter = _instantiate_adapter(args, ep, cp)
                self.assertTrue(hasattr(adapter, "task_instruction"))

    def test_xarm6_decodes_rgb_array_and_zero_control_point_offset(self) -> None:
        from adapters.xarm6.adapter import XArm6Adapter

        class _FakeBridge:
            def state(self):
                return {
                    "tcp_pose": [300.0, 0.0, 200.0, 3.14159, 0.0, 0.0],
                    "joints": [0.0] * 6,
                    "gripper": {"gap_m": 0.05},
                }

            def health(self):
                return {"cameras": ["scene"], "motion_ready": True}

            def frames(self, **kwargs):
                return {
                    "cameras": {
                        "scene": {
                            "width": 16,
                            "height": 16,
                            "rgb_jpeg": _tiny_jpeg_b64(),
                        }
                    }
                }

        adapter = XArm6Adapter(url="http://127.0.0.1:18765")
        adapter.client = _FakeBridge()  # type: ignore[assignment]
        self.assertEqual(adapter.capabilities().control_point_offset_m, 0.0)
        snap = adapter.observe_hardware()
        self.assertIsNotNone(snap.cameras["scene"].rgb_array)
        self.assertEqual(snap.cameras["scene"].rgb_array.shape, (16, 16, 3))

    def test_mission_runner_invokes_task_level_verifier_when_subgoals_only_say_done(
        self,
    ) -> None:
        from src.contracts.deliberation import Plan, Subgoal, Verdict
        from src.contracts.evidence import EvidenceLog
        from src.contracts.observation import Observation, TelemetrySnapshot
        from src.contracts.robot import Capabilities
        from src.core.execution.subgoal_runner import CycleRecord, SubgoalRunReport
        from src.core.mission.planner import PlanResult
        from src.core.mission.runner import MissionRunner
        from src.core.mission.verifier import VerdictResult

        obs = Observation(
            capture_time=0.0,
            images=(),
            camera_names=(),
            raw_cameras={},
            pose=Pose.identity(),
            telemetry=TelemetrySnapshot(
                0.0,
                "base",
                0,
                "main",
                (0.0, 0.0, 0.0),
                "DOWN",
                "LEFT",
                "open",
                50.0,
                False,
                None,
                False,
            ),
        )

        class _Adapter:
            def capabilities(self):
                return Capabilities(backend_name="test", frame_name="base")

            def episode_over(self):
                return False

        class _Planner:
            def plan(self, task, obs0):
                return PlanResult(
                    plan=Plan(
                        subgoals=[Subgoal(name="sg1", subgoal="step 1", criterion="ok")]
                    )
                )

            def replan(self, **kwargs):
                return PlanResult(plan=None, error="no more plans")

        class _SubRunner:
            def run(self, sg, ctx, **kwargs):
                return SubgoalRunReport(
                    sg.name, "done", (CycleRecord(1, True, "ok"),), (), obs, obs, False
                )

        verify_names: List[str] = []

        class _Verifier:
            def verify(self, *, task, subgoal, before_obs, after_obs, receipts):
                verify_names.append(subgoal.name)
                if subgoal.name == "sg1":
                    return VerdictResult(
                        verdict=Verdict(status="done", because="sg1 ok", replan=False)
                    )
                return VerdictResult(
                    verdict=Verdict(
                        status="task_done", because="full task ok", replan=False
                    )
                )

        runner = MissionRunner(
            adapter=_Adapter(),  # type: ignore[arg-type]
            observe=lambda: obs,
            planner=_Planner(),  # type: ignore[arg-type]
            subgoal_runner=_SubRunner(),  # type: ignore[arg-type]
            verifier=_Verifier(),  # type: ignore[arg-type]
            evidence=EvidenceLog(),
        )
        res = runner.run("complete test task")
        self.assertEqual(res.status, "task_done")
        self.assertEqual(verify_names, ["sg1", "task"])

    def test_wait_for_scene_ready_waits_for_ready_for_policy_and_eval_parses_stage_list(
        self,
    ) -> None:
        from adapters.spacesim.client import SpaceSimClient
        from adapters.spacesim.session import parse_evaluation_payload

        client = SpaceSimClient("http://127.0.0.1:9", username="u", password="p")
        states = iter(
            [
                {"phase": "launching", "ready_for_policy": False},
                {"phase": "running", "ready_for_policy": False},
                {"phase": "running", "ready_for_policy": True},
            ]
        )
        client.scene_runtime = lambda: next(states)  # type: ignore[method-assign]
        res = client.wait_for_scene_ready(timeout_s=5.0, poll_s=0.0)
        self.assertTrue(res["ready_for_policy"])

        ev = parse_evaluation_payload(
            {
                "evaluation": {
                    "success_available": True,
                    "success": False,
                    "benchmark": {
                        "score": 0.25,
                        "status": "in_progress",
                        "stage_results": [
                            {"label": "drawer_open", "score": 0.5, "achieved": False},
                            {"label": "drawer_close", "score": 1.0, "achieved": False},
                        ],
                    },
                }
            }
        )
        self.assertTrue(ev.available)
        self.assertFalse(ev.passed)
        self.assertEqual(ev.score, 0.25)
        self.assertIn("drawer_open", ev.stage_results)
        self.assertEqual(ev.stage_results["drawer_close"]["score"], 1.0)


if __name__ == "__main__":
    unittest.main()
