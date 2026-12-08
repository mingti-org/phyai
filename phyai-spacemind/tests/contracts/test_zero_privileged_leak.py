"""Static AST and end-to-end runtime zero-privileged-leak contract tests."""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

from src.contracts.actions import ExecutionReceipt
from src.contracts.observation import TelemetrySnapshot, WrenchSummary
from src.contracts.pose import CaptureJawState, Pose
from src.core.execution.telemetry import TelemetryRenderer, assert_clean_prompt_text

ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN_RUNTIME_LITERALS = (
    "policy_task_state",
    "benchmark_score",
    "at_work_pose",
    "interface_center_target_m",
    "jaw_contact_counts",
    "/api/state",
)


class TestZeroPrivilegedLeak(unittest.TestCase):
    def test_static_ast_zero_privileged_reads_in_src_and_spacesim_adapters(
        self,
    ) -> None:
        violations: list[str] = []
        scan_dirs = (ROOT / "src", ROOT / "adapters" / "spacesim")
        for base in scan_dirs:
            for path in sorted(base.rglob("*.py")):
                rel = path.relative_to(ROOT).as_posix()
                if rel == "src/core/execution/telemetry.py":
                    continue  # owns the forbidden-pattern regex table itself
                tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
                for node in ast.walk(tree):
                    if isinstance(node, ast.Constant) and isinstance(node.value, str):
                        for forbidden in FORBIDDEN_RUNTIME_LITERALS:
                            if forbidden in node.value:
                                violations.append(
                                    f"{rel}:{node.lineno}: forbidden literal {forbidden!r}"
                                )
                    elif (
                        isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Attribute)
                        and node.func.attr == "state"
                    ):
                        violations.append(
                            f"{rel}:{node.lineno}: forbidden .state() call"
                        )
        self.assertEqual(violations, [], "\n".join(violations))

    def test_telemetry_renderer_outputs_clean_objective_text_and_blocks_leaks(
        self,
    ) -> None:
        renderer = TelemetryRenderer(
            {
                "forward": [1, 0, 0],
                "left": [0, 1, 0],
                "up": [0, 0, 1],
                "down": [0, 0, -1],
            }
        )
        snap = TelemetrySnapshot(
            sim_time_s=42.5,
            frame_name="target_panel",
            frame_epoch=1,
            active_arm="operating",
            tcp_position_mm=(120.0, -15.0, 265.0),
            tool_approach_dir="DOWN",
            jaw_opening_axis_desc="LEFT (0 deg from horizontal)",
            gripper_commanded="open",
            jaw_separation_mm=72.5,
            holding_inferred=None,
            clearance_mm=240.0,
            clearance_measured_live=True,
            wrist_wrench=WrenchSummary(
                (0.1, -0.2, 1.5), (0.01, 0.0, 0.02), 1.52, 0.022, 1.8, 0.03, 4
            ),
            capture_jaws=CaptureJawState(
                jaw_contact=(True, True, True, True), pad_force_n=8.1
            ),
            panel_frame_source="wrist_rgbd_3dof_plane",
        )
        rendered = renderer.render_telemetry(snap)
        assert_clean_prompt_text(rendered)
        self.assertIn("wrist_rgbd_3dof_plane", rendered)
        self.assertIn("jaw_contact=[True, True, True, True]", rendered)

        receipt = ExecutionReceipt(
            action_type="skill:linear_pull_push",
            label="pull up",
            outcome="completed",
            stop_reason="target_reached",
            pose_before=Pose.identity(),
            pose_after=Pose.of([0, 0, 0.05], Pose.identity().rotation),
            displacement_xyz_mm=(0.0, 0.0, 50.0),
            along_axis_mm=50.0,
            lateral_drift_mm=0.3,
            turned_deg=0.0,
            elapsed_s=2.0,
            executed_steps=100,
            peak_force_n=9.5,
        )
        assert_clean_prompt_text(renderer.render_receipts([receipt]))

        for bad in (
            "score=40",
            "CAPTURE_LOCKED",
            "NEXT: issue move up",
            "policy_task_state",
        ):
            with self.assertRaises(ValueError):
                assert_clean_prompt_text(f"telemetry {bad}")


if __name__ == "__main__":
    unittest.main()
