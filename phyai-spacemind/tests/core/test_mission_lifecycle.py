"""Unit tests for L4c MissionRunner: unified VLM Verifier, frame_epoch replan, and SceneMonitor."""

from __future__ import annotations

import unittest

import numpy as np

from src.contracts.evidence import EvidenceLog
from src.contracts.pose import Pose
from src.contracts.profiles import load_env_profile
from src.contracts.robot import (
    ArmSpec,
    Capabilities,
    CartesianMoveResult,
    EvaluationReport,
    GripperReading,
    HardwareSnapshot,
)
from src.core.execution.dispatcher import ActionDispatcher
from src.core.execution.primitives import PrimitiveExecutor
from src.core.execution.proposer import Proposer
from src.core.execution.safety_gates import build_safety_gates
from src.core.execution.subgoal_runner import SubgoalRunner
from src.core.execution.telemetry import TelemetryRenderer, build_observer
from src.core.grounding.locator import VisualLocator
from src.core.mission.memory import MemorySummarizer
from src.core.mission.monitor import InvalidationToken, SceneMonitor
from src.core.mission.planner import Planner
from src.core.mission.runner import MissionRunner
from src.core.mission.verifier import Verifier
from src.prompts.composer import PromptComposer
from src.skills.registry import build_skill_registry
from src.vlm.client import VlmReply


class _ScriptedClient:
    def __init__(self, replies: list[dict]) -> None:
        self._replies = list(replies)
        self.prompts_seen: list[str] = []

    def ask_json(self, prompt: str, images=(), system=None, **kw) -> VlmReply:
        self.prompts_seen.append(prompt)
        data = self._replies.pop(0) if self._replies else {}
        return VlmReply(data=data)


class _FakeAdapter:
    def __init__(self) -> None:
        self.task_instruction = "move up"
        self.task_suite_name = "mock"
        self.pose = Pose.of([0.2, 0.0, 0.2], np.eye(3))
        self.t = 0.0
        self.epoch = 0

    def bind_recorder(self, recorder) -> None:
        return

    def connect(self) -> None:
        return

    def set_active_arm(self, arm_id: str) -> None:
        return

    def capabilities(self) -> Capabilities:
        return Capabilities(
            backend_name="spacesim_workbench",
            frame_name="cubesat_bus",
            frame_epoch=self.epoch,
            arms=(ArmSpec(arm_id="main", reach_m=0.9),),
            active_arm="main",
            table_z_m=0.0,
            floor_above_table_m=0.015,
            has_wrist_wrench=True,
        )

    def observe_hardware(self, cameras=None) -> HardwareSnapshot:
        return HardwareSnapshot(
            sim_time_s=self.t,
            frame_name="cubesat_bus",
            frame_epoch=self.epoch,
            active_arm="main",
            arm_poses={"main": self.pose},
            arm_joints={"main": (0.0,) * 6},
            grippers={"main": GripperReading(opening_m=0.05, commanded="open")},
            cameras={},
        )

    def serial_chain(self, arm_id=None):
        return None

    def move_cartesian(self, goal, **kwargs):
        before = self.pose
        self.pose = goal
        self.t += 0.5
        d = float(np.linalg.norm(goal.position_m - before.position_m))
        return CartesianMoveResult("completed", before, goal, d, d, 0.0, 0.0, 0.5, 10)

    def step_joint_targets(self, joint_rows, **kwargs):
        return self.observe_hardware()

    def actuate_gripper(self, state, **kwargs):
        return self.observe_hardware()

    def wait_seconds(self, seconds):
        self.t += seconds
        return self.observe_hardware()

    def go_home(self):
        return self.move_cartesian(Pose.identity())

    def sample_history_frames(self, **kwargs):
        return ()

    def episode_over(self) -> bool:
        return False

    def step_counters(self):
        return {"driven_steps": 10, "max_steps": 1000, "sim_time_s": self.t}

    def stop(self) -> None:
        return

    def close(self) -> None:
        return

    def collect_evaluation(self) -> EvaluationReport:
        return EvaluationReport(available=True, passed=True, score=100.0)


class TestMissionLifecycle(unittest.TestCase):
    def test_end_to_end_mission_uses_unified_vlm_verifier(self) -> None:
        profile = load_env_profile("spacesim_single_workbench")
        adapter = _FakeAdapter()
        reg = build_skill_registry(profile.skills)
        composed = PromptComposer().compose(
            profile, adapter.capabilities(), reg.specs()
        )
        dir_table = profile.load_directions()
        renderer = TelemetryRenderer(dir_table["directions"])
        observe = build_observer(adapter, profile)
        evidence = EvidenceLog()

        planner_client = _ScriptedClient(
            [
                {
                    "clauses": ["lift gripper 30 mm"],
                    "rationale": "single step",
                    "subgoals": [
                        {
                            "name": "lift",
                            "subgoal": "move up 30 mm",
                            "criterion": "gripper moved up",
                            "max_cycles": 3,
                        }
                    ],
                }
            ]
        )
        exec_client = _ScriptedClient(
            [
                {
                    "assessment": "lifting",
                    "done": False,
                    "command": {
                        "actions": [
                            {"type": "move", "direction": "up", "distance_mm": 30}
                        ]
                    },
                    "expect": "up 30 mm",
                    "confidence": 0.9,
                },
                {
                    "assessment": "lifted",
                    "done": True,
                    "command": None,
                    "expect": "",
                    "confidence": 0.95,
                },
            ]
        )
        verify_client = _ScriptedClient(
            [
                {
                    "status": "task_done",
                    "because": "moved up 30 mm",
                    "evidence": "receipt shows along=30.0 mm",
                    "identity": "",
                    "replan": False,
                    "clauses": [{"what": "lift", "met": True, "evidence": "30 mm"}],
                }
            ]
        )
        mem_client = _ScriptedClient(
            [
                {
                    "summary": "lifted 30 mm",
                    "failures": [],
                    "facts": ["moved up"],
                    "advice": [],
                }
            ]
        )

        proposer = Proposer(
            exec_client,
            composed.executor,
            renderer,
            build_safety_gates(dir_table["directions"]),
            allowed_frames=("base", "cubesat_bus"),
            allowed_skills=reg.names(),
            terminating_skills=reg.terminating_names(),
        )
        runner = MissionRunner(
            adapter=adapter,
            observe=observe,
            planner=Planner(planner_client, composed.planner, renderer),
            subgoal_runner=SubgoalRunner(
                adapter=adapter,
                observe=observe,
                locator=VisualLocator(exec_client, composed.executor["locate"]),
                proposer=proposer,
                dispatcher=ActionDispatcher(PrimitiveExecutor(dir_table), reg),
                evidence=evidence,
            ),
            verifier=Verifier(verify_client, composed.planner, renderer),
            evidence=evidence,
            memory=MemorySummarizer(mem_client, composed.memory),
        )
        result = runner.run("lift gripper 30 mm")
        self.assertEqual(result.status, "task_done")
        self.assertEqual(result.completed_subgoals, ("lift",))
        self.assertEqual(len(verify_client.prompts_seen), 1)
        self.assertIn("along=30.0 mm", verify_client.prompts_seen[0])

    def test_scene_monitor_uses_thread_safe_invalidation_token(self) -> None:
        profile = load_env_profile("spacesim_single_workbench")
        adapter = _FakeAdapter()
        composed = PromptComposer().compose(profile, adapter.capabilities(), ())
        renderer = TelemetryRenderer(profile.load_directions()["directions"])
        obs = build_observer(adapter, profile)()
        evidence = EvidenceLog()
        mon_client = _ScriptedClient(
            [{"level": "stop", "finding": "scene_changed", "because": "target shifted"}]
        )
        monitor = SceneMonitor(mon_client, composed.planner, renderer, evidence)
        token = InvalidationToken()
        from src.contracts.deliberation import Subgoal

        alert = monitor.check_once(
            Subgoal(name="s1", subgoal="move", criterion="done"), obs, token
        )
        self.assertIsNotNone(alert)
        self.assertTrue(token.stop_event.is_set())
        self.assertTrue(token.invalidate_anchor_event.is_set())

    def test_scene_monitor_skips_unchanged_snapshot_and_telemetry_labels_gripper_arm(
        self,
    ) -> None:
        import time
        from src.contracts.deliberation import Subgoal

        profile = load_env_profile("spacesim_single_workbench")
        adapter = _FakeAdapter()
        composed = PromptComposer().compose(profile, adapter.capabilities(), ())
        renderer = TelemetryRenderer(profile.load_directions()["directions"])
        obs = build_observer(adapter, profile)()
        rendered = renderer.render_telemetry(obs.telemetry)
        self.assertIn("- gripper[main]:", rendered)

        evidence = EvidenceLog()
        mon_client = _ScriptedClient(
            [
                {"level": "fine", "finding": "fine", "because": "ok"},
                {"level": "fine", "finding": "fine", "because": "ok2"},
            ]
        )
        monitor = SceneMonitor(
            mon_client, composed.planner, renderer, evidence, poll_interval_s=0.5
        )
        token = InvalidationToken()
        monitor.start(
            Subgoal(name="s1", subgoal="move", criterion="done"), lambda: obs, token
        )
        time.sleep(1.25)
        monitor.stop()
        # Snapshot sim_time_s & frame_epoch never changed -> must only call VLM once, not twice
        self.assertEqual(len(mon_client.prompts_seen), 1)

    def test_derive_gripper_only_does_not_skip_locate_and_grasp_subgoals(self) -> None:
        from src.core.mission.text_utils import derive_gripper_only

        self.assertFalse(
            derive_gripper_only(
                "Locate the grey plug on the upper-left of the triangular green plate and close the gripper to grasp it.",
                "Gripper jaws are closed around the grey plug with non-zero holding force detected.",
            )
        )
        self.assertTrue(
            derive_gripper_only(
                "Open the gripper jaws to release the plug.", "Gripper is open."
            )
        )


if __name__ == "__main__":
    unittest.main()
