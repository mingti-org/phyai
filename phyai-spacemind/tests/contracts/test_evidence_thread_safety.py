"""Thread-safety and note-feedback isolation tests for L0 EvidenceLog."""

from __future__ import annotations

import threading
import unittest

from src.contracts.actions import ExecutionReceipt
from src.contracts.evidence import EvidenceLog
from src.contracts.pose import Pose


class TestEvidenceThreadSafety(unittest.TestCase):
    def test_concurrent_writes_and_summarizer_excludes_notes(self) -> None:
        log = EvidenceLog()
        errors: list[Exception] = []

        def writer(tid: int) -> None:
            try:
                for i in range(40):
                    log.record("cycle", f"sg_{tid}", f"step {i}", {"cycle": i})
                    if i % 5 == 0:
                        log.record("note", "", f"summary {tid}-{i}")
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=writer, args=(t,)) for t in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertFalse(errors)
        all_rows = log.rows
        self.assertEqual(len(all_rows), 4 * (40 + 8))
        snap = log.snapshot_for_summarizer()
        self.assertEqual(len(snap), 4 * 40)
        self.assertTrue(all(row.kind != "note" for row in snap))

    def test_from_execution_event_aggregates_receipts(self) -> None:
        log = EvidenceLog()
        r = ExecutionReceipt(
            action_type="move",
            label="move down 20 mm",
            outcome="completed",
            stop_reason="target_reached",
            pose_before=Pose.identity(),
            pose_after=Pose.of([0.0, 0.0, -0.02], Pose.identity().rotation),
            displacement_xyz_mm=(0.0, 0.0, -20.0),
            along_axis_mm=20.0,
            lateral_drift_mm=0.2,
            turned_deg=0.0,
            elapsed_s=0.5,
            executed_steps=25,
            peak_force_n=2.1,
        )
        row = log.from_execution_event("approach", 1, [r])
        self.assertEqual(row.kind, "cycle")
        self.assertIn("target_reached", row.text)
        self.assertAlmostEqual(row.data["along_axis_mm"], 20.0)


if __name__ == "__main__":
    unittest.main()
