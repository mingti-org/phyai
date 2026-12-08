"""L6 application tests covering training export, timing_report, checks, run_mission, and web/server."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from evals.checks import moved_axis, task_success
from evals.run_mission import (
    _build_mission_runner,
    _evaluation_to_dict,
    build_parser,
    validate_task_instruction,
)
from evals.timing_report import analyze_payload, render_detailed, render_table
from src.contracts.evidence import EvidenceLog
from src.contracts.profiles import load_control_profile, load_env_profile
from src.contracts.pose import CameraFrame, Pose
from src.contracts.robot import (
    ArmSpec,
    Capabilities,
    CartesianMoveResult,
    EvaluationReport,
    GripperReading,
    HardwareSnapshot,
)
from training.data.export_messages import export_recording_to_messages
from web.server import build_app


class _FakeServerAdapter:
    def __init__(self) -> None:
        self.task_instruction = "pick up the test block"
        self.pose = Pose(
            position_m=np.array([0.2, 0.0, 0.3], dtype=float),
            rotation=np.eye(3, dtype=float),
        )
        self.closed = False

    def bind_recorder(self, recorder) -> None:
        return

    def capabilities(self) -> Capabilities:
        return Capabilities(
            backend_name="xarm6",
            frame_name="base",
            arms=(ArmSpec(arm_id="main", dof=6),),
            active_arm="main",
        )

    def connect(self) -> None:
        return

    def set_active_arm(self, arm_id: str) -> None:
        return

    def serial_chain(self, arm_id=None):
        return None

    def observe_hardware(self, cameras=None) -> HardwareSnapshot:
        return HardwareSnapshot(
            sim_time_s=1.0,
            frame_name="base",
            frame_epoch=0,
            active_arm="main",
            arm_poses={"main": self.pose},
            arm_joints={"main": (0.0,) * 6},
            grippers={
                "main": GripperReading(
                    opening_m=0.04, open_span_m=0.08, commanded="open"
                )
            },
            cameras={
                "scene": CameraFrame(name="scene", width=16, height=16, rgb_jpeg="")
            },
        )

    def move_cartesian(self, goal: Pose, **kwargs) -> CartesianMoveResult:
        before = self.pose
        self.pose = goal
        return CartesianMoveResult(
            outcome="completed",
            pose_before=before,
            pose_after=goal,
            moved_m=float(np.linalg.norm(goal.position_m - before.position_m)),
            along_axis_m=float(np.linalg.norm(goal.position_m - before.position_m)),
            lateral_m=0.0,
            turned_rad=0.0,
            elapsed_s=0.1,
            executed_steps=2,
        )

    def step_joint_targets(
        self, joint_rows, *, gripper_opening_norm=None
    ) -> HardwareSnapshot:
        return self.observe_hardware()

    def actuate_gripper(self, state: str, *, width_mm=None) -> HardwareSnapshot:
        return self.observe_hardware()

    def wait_seconds(self, seconds: float) -> HardwareSnapshot:
        return self.observe_hardware()

    def go_home(self) -> CartesianMoveResult:
        return self.move_cartesian(
            Pose(position_m=np.array([0.2, 0.0, 0.3]), rotation=np.eye(3))
        )

    def sample_history_frames(self, window_s=5.0, step_s=1.0, min_gap_s=0.6):
        return ()

    def episode_over(self) -> bool:
        return False

    def step_counters(self):
        return {"driven_steps": 4}

    def stop(self) -> None:
        return

    def close(self) -> None:
        self.closed = True

    def collect_evaluation(self) -> EvaluationReport:
        return EvaluationReport(
            available=True, passed=True, score=100.0, status="success"
        )


class TestTrainingAndEvalApps(unittest.TestCase):
    def test_training_export_rejects_privileged_leaks_and_keeps_clean_rows(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as td:
            rec = Path(td) / "rec"
            rec.mkdir()
            calls = [
                {
                    "n": 1,
                    "role": "executor",
                    "ok": True,
                    "system": "clean",
                    "prompt": "TELEMETRY tcp_pose_mm: [0,0,0]",
                    "reply_text": '{"actions":[]}',
                },
                {
                    "n": 2,
                    "role": "executor",
                    "ok": True,
                    "system": "clean",
                    "prompt": "policy_task_state score=50 CAPTURE_LOCKED",
                    "reply_text": '{"actions":[]}',
                },
            ]
            (rec / "calls.jsonl").write_text(
                "\n".join(json.dumps(c) for c in calls), encoding="utf-8"
            )
            out = Path(td) / "out.jsonl"
            stats = export_recording_to_messages(rec, out)
            self.assertEqual(stats["exported"], 1)
            self.assertEqual(stats["rejected_leaks"], 1)
            exported_rows = [
                json.loads(ln)
                for ln in out.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertEqual(len(exported_rows), 1)
            self.assertEqual(exported_rows[0]["metadata"]["call_n"], 1)

    def test_timing_report_and_checks_and_run_mission_helpers(self) -> None:
        row = analyze_payload(
            {
                "mission": {
                    "status": "task_done",
                    "elapsed_s": 12.0,
                    "total_cycles": 3,
                    "replans": 1,
                },
                "task_success": {"passed": True},
            },
            "sample.json",
        )
        self.assertIn("sample", render_table([row]))
        self.assertIn("task_done", render_detailed([row]))

        adapter = _FakeServerAdapter()
        self.assertTrue(task_success(adapter, {}).passed)
        chk = moved_axis(adapter, {"tool": [0.2, 0.0, 0.2]}, axis="z", at_least_mm=80.0)
        self.assertTrue(chk.passed)

        args = build_parser().parse_args(["--env", "xarm6", "--instruction", "move up"])
        self.assertEqual(args.env, "xarm6")
        ev = _evaluation_to_dict(adapter.collect_evaluation())
        self.assertTrue(ev["passed"])
        env_p = load_env_profile("xarm6")
        ctrl_p = load_control_profile(env_p.default_action_mode)
        planner, runner, observe = _build_mission_runner(
            args=args,
            adapter=adapter,
            env_profile=env_p,
            control_profile=ctrl_p,
            make_client=lambda _role: object(),
            recorder=None,
            evidence=EvidenceLog(),
        )
        self.assertIsNotNone(planner)
        self.assertIsNotNone(runner)
        self.assertEqual(observe().telemetry.frame_name, "base")

    def test_validate_task_instruction_rejects_empty_placeholder_and_bare_ids(
        self,
    ) -> None:
        from adapters.spacesim.config import SpaceSimConfig

        for bad in (
            "",
            "   ",
            "complete manipulation task",
            "capture_then_cylindrical_plug_insert",
            "drawer_cycle",
            "ep-01",
        ):
            with self.assertRaises(ValueError, msg=f"expected rejection for {bad!r}"):
                validate_task_instruction(bad)
        self.assertEqual(
            validate_task_instruction(
                "Capture the target spacecraft and pull the drawer."
            ),
            "Capture the target spacecraft and pull the drawer.",
        )
        self.assertEqual(
            validate_task_instruction("抓取目标星并拔出灰色插头"),
            "抓取目标星并拔出灰色插头",
        )
        cfg = SpaceSimConfig(
            policy_evaluation_task="capture_then_drawer_cycle",
            task_name="capture_then_drawer_cycle",
        )
        self.assertNotEqual(cfg.effective_instruction(), "capture_then_drawer_cycle")
        with self.assertRaises(ValueError):
            validate_task_instruction(cfg.effective_instruction())

    def test_web_server_routes_plan_execute_status_and_reset(self) -> None:
        adapter = _FakeServerAdapter()
        client = TestClient(build_app(adapter, env_name="xarm6"))
        try:
            st = client.get("/api/status").json()
            self.assertEqual(st["backend"], "xarm6")
            cfg = client.get("/api/config").json()
            self.assertIn("schema", cfg)
            planned = client.post(
                "/api/plan",
                json={
                    "command": {
                        "actions": [
                            {"type": "move", "direction": "up", "distance_mm": 20}
                        ]
                    }
                },
            )
            self.assertEqual(planned.status_code, 200)
            executed = client.post(
                "/api/execute",
                json={
                    "command": {
                        "actions": [
                            {"type": "move", "direction": "up", "distance_mm": 20}
                        ]
                    }
                },
            )
            self.assertEqual(executed.status_code, 200)
            self.assertEqual(executed.json()["receipts"][0]["outcome"], "completed")
            self.assertEqual(client.post("/api/reset").status_code, 200)
        finally:
            client.close()


if __name__ == "__main__":
    unittest.main()
