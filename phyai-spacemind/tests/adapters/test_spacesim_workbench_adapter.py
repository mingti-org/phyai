"""Unit tests for SpaceSimWorkbenchAdapter, SpaceSimDualFloatingAdapter, and AdapterRegistry."""

from __future__ import annotations

import unittest

from adapters.registry import available_adapters, get_adapter_spec
from adapters.spacesim.config import SpaceSimConfig
from adapters.spacesim.dual_floating_adapter import SpaceSimDualFloatingAdapter
from adapters.spacesim.workbench_adapter import SpaceSimWorkbenchAdapter
from src.contracts.robot import RobotAdapter


class _MockSingleClient:
    def __init__(self) -> None:
        self.t_ns = 0

    def login(self):
        return {"ok": True}

    def start_policy_session(self, **kwargs):
        return {"session_id": "w1", "done": False, "observation": self._obs()}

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
        self.t_ns += len(actions) * 20_000_000
        return {
            "done": False,
            "execution": {"executed_steps": len(actions)},
            "observation": self._obs(),
        }

    def close_policy_session(self, session_id):
        return {
            "evaluation": {"success_available": True, "success": True, "score": 100.0}
        }

    def close(self) -> None:
        return

    def _obs(self):
        return {
            "render_session_id": "rs",
            "render_frame_id": str(self.t_ns),
            "sim_time_ns": self.t_ns,
            "instruction": "pull drawer",
            "state": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            "arms_pose": {
                "main": {
                    "position_m": [0.2, 0.0, 0.25],
                    "orientation_wxyz": [1.0, 0.0, 0.0, 0.0],
                }
            },
            "wrist_wrench_samples": [
                {
                    "sim_time_ns": self.t_ns,
                    "force_n": [0.0, 0.0, 2.0],
                    "torque_nm": [0.0, 0.0, 0.0],
                }
            ],
            "images": {},
        }


class _MockDualClient(_MockSingleClient):
    def _obs(self):
        return {
            "render_session_id": "rs",
            "render_frame_id": str(self.t_ns),
            "sim_time_ns": self.t_ns,
            "instruction": "grasp floating antenna",
            "state": [0.0] * 14,
            "arms_pose": {
                "left": {
                    "position_m": [0.3, 0.2, 0.5],
                    "orientation_wxyz": [1.0, 0.0, 0.0, 0.0],
                },
                "right": {
                    "position_m": [-0.3, 0.2, 0.5],
                    "orientation_wxyz": [1.0, 0.0, 0.0, 0.0],
                },
            },
            "images": {},
        }


class TestWorkbenchAndDualAdapters(unittest.TestCase):
    def test_registry_has_all_five_canonical_adapters(self) -> None:
        self.assertEqual(
            available_adapters(),
            [
                "libero",
                "spacesim_capture_service",
                "spacesim_dual",
                "spacesim_workbench",
                "xarm6",
            ],
        )
        self.assertEqual(get_adapter_spec("xarm6").default_env_profile, "xarm6")

    def test_workbench_adapter_lifecycle(self) -> None:
        cfg = SpaceSimConfig.for_single_workbench(
            start_scene=False, stop_scene_on_close=False
        )
        adapter = SpaceSimWorkbenchAdapter(config=cfg, client=_MockSingleClient())  # type: ignore[arg-type]
        self.assertIsInstance(adapter, RobotAdapter)
        adapter.connect()
        snap = adapter.observe_hardware()
        self.assertEqual(snap.active_arm, "main")
        self.assertIsNotNone(snap.wrist_wrench)
        adapter.actuate_gripper("close")
        self.assertGreater(adapter.step_counters()["driven_steps"], 0)
        adapter.close()
        self.assertTrue(adapter.collect_evaluation().passed)

    def test_dual_floating_adapter_arm_switching(self) -> None:
        cfg = SpaceSimConfig.for_dual_floating(
            start_scene=False, stop_scene_on_close=False
        )
        adapter = SpaceSimDualFloatingAdapter(config=cfg, client=_MockDualClient())  # type: ignore[arg-type]
        self.assertIsInstance(adapter, RobotAdapter)
        adapter.connect()
        adapter.set_active_arm("right")
        self.assertEqual(adapter.capabilities().active_arm, "right")
        adapter.wait_seconds(0.1)
        self.assertGreaterEqual(adapter.step_counters()["driven_steps"], 5)
        adapter.close()


if __name__ == "__main__":
    unittest.main()
