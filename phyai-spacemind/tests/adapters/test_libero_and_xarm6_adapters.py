"""Protocol conformance tests for migrated LiberoAdapter and XArm6Adapter."""

from __future__ import annotations

import unittest

from adapters.libero.adapter import LiberoAdapter
from adapters.xarm6.adapter import XArm6Adapter
from src.contracts.robot import RobotAdapter


class _MockXArmClient:
    def check_health(self, expected_offset=None, tol=1.0):
        return {
            "motion_ready": True,
            "cameras": ["scene", "wrist"],
            "gripper_config": {"open_raw": 850, "close_raw": 0},
        }

    def health(self):
        return {
            "motion_ready": True,
            "cameras": ["scene", "wrist"],
            "robot": {"state": 1, "error_code": 0},
        }

    def state(self):
        return {
            "tcp_pose": [300.0, 0.0, 250.0, 3.14, 0.0, 0.0],
            "joints": [0.0] * 6,
            "gripper": {"raw": 800, "moving": False},
        }

    def frames(self, cameras="", size=256):
        return {"cameras": {"scene": {"width": 64, "height": 64}}}

    def stop(self):
        return {"ok": True}


class TestLiberoAndXArm6Adapters(unittest.TestCase):
    def test_libero_lazy_export_and_protocol(self) -> None:
        adapter = LiberoAdapter(env=None)
        self.assertIsInstance(adapter, RobotAdapter)
        self.assertEqual(adapter.capabilities().backend_name, "libero")

    def test_xarm6_protocol_and_observe(self) -> None:
        adapter = XArm6Adapter(client=_MockXArmClient())  # type: ignore[arg-type]
        self.assertIsInstance(adapter, RobotAdapter)
        adapter.connect()
        snap = adapter.observe_hardware()
        self.assertEqual(snap.active_arm, "main")
        self.assertIn("scene", snap.cameras)
        self.assertFalse(adapter.collect_evaluation().available)


if __name__ == "__main__":
    unittest.main()
