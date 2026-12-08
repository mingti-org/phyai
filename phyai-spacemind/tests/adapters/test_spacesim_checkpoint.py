"""Unit tests for SpaceSim checkpoint uniform nanosecond clock shift (P1-4)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from adapters.spacesim.checkpoint import (
    restore_session_checkpoint,
    save_session_checkpoint,
)
from adapters.spacesim.session import SpaceSimSessionCore


class _CkptClient:
    def __init__(self) -> None:
        self.t_ns = 10_000_000_000

    def start_policy_session(self, **kwargs):
        return {
            "session_id": "s1",
            "done": False,
            "observation": {
                "render_session_id": "r",
                "render_frame_id": "1",
                "sim_time_ns": self.t_ns,
                "images": {},
            },
        }

    def save_policy_checkpoint(self, session_id, obs):
        return {"checkpoint_id": "ckpt-42"}

    def restore_policy_checkpoint(self, session_id, ckpt_id, obs):
        self.t_ns += 5_000_000_000
        return {
            "done": False,
            "observation": {
                "render_session_id": "r",
                "render_frame_id": "2",
                "sim_time_ns": self.t_ns,
                "images": {},
            },
        }


class TestSpaceSimCheckpoint(unittest.TestCase):
    def test_clock_shift_applies_to_all_ns_fields(self) -> None:
        core = SpaceSimSessionCore(_CkptClient())  # type: ignore[arg-type]
        core.start_session(
            instruction="i", task_name="t", max_steps=100, idle_timeout_s=60.0
        )
        with tempfile.TemporaryDirectory() as td:
            ckpt_path = Path(td) / "ckpt.json"
            saved = save_session_checkpoint(
                core,
                ckpt_path,
                frame_name="target_panel",
                frame_epoch=1,
                active_arm="operating",
                extra={
                    "nested": {"window_start_ns": 9_500_000_000},
                    "reobserve_start_ns": 9_900_000_000,
                },
            )
            self.assertEqual(saved.checkpoint_id, "ckpt-42")
            restored = restore_session_checkpoint(core, ckpt_path)
            self.assertEqual(restored.sim_time_ns, 15_000_000_000)
            self.assertEqual(restored.extra["reobserve_start_ns"], 14_900_000_000)
            self.assertEqual(
                restored.extra["nested"]["window_start_ns"], 14_500_000_000
            )


if __name__ == "__main__":
    unittest.main()
