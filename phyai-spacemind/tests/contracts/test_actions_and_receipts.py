"""Unit tests for L0 unified Action AST, SkillCall validation, and ExecutionReceipt."""

from __future__ import annotations

import unittest

from src.contracts.actions import (
    ActionError,
    ExecutionReceipt,
    PrimitiveCall,
    SkillCall,
    build_command_schema,
    parse_command,
)
from src.contracts.pose import Pose
from src.contracts.skill_spec import SkillSpec


class TestActionsAndReceipts(unittest.TestCase):
    def test_parse_five_primitives_and_rejects_legacy_kinds(self) -> None:
        cmd = parse_command(
            {
                "speed_mm_s": 25,
                "actions": [
                    {"type": "move", "direction": "down", "distance_mm": 40},
                    {"type": "rotate", "direction": "yaw_left", "angle_deg": 15},
                    {"type": "gripper", "state": "close"},
                    {"type": "wait", "seconds": 0.5},
                    {"type": "home"},
                ],
            }
        )
        self.assertEqual(len(cmd.actions), 5)
        self.assertIsInstance(cmd.actions[0], PrimitiveCall)
        self.assertEqual(cmd.actions[0].speed_mm_s, 25.0)

        for legacy in (
            {"actions": [{"type": "swing", "direction": "fold"}]},
            {"actions": [{"type": "capture", "phase": "grasp"}]},
            {
                "actions": [
                    {
                        "type": "move",
                        "direction": "down",
                        "distance_mm": 10,
                        "intent": "insert",
                    }
                ]
            },
        ):
            with self.assertRaises(ActionError):
                parse_command(legacy)

    def test_parse_skill_call_and_block_chaining_after_terminating_skill(self) -> None:
        batch = parse_command(
            {
                "actions": [
                    {
                        "type": "skill",
                        "skill": "linear_pull_push",
                        "params": {"direction": "up", "max_distance_mm": 90},
                    }
                ]
            },
            allowed_skills=("linear_pull_push",),
            terminating_skills=("linear_pull_push",),
        )
        self.assertEqual(len(batch.actions), 1)
        self.assertIsInstance(batch.actions[0], SkillCall)
        self.assertEqual(batch.actions[0].skill, "linear_pull_push")

        with self.assertRaises(ActionError):
            parse_command(
                {
                    "actions": [
                        {"type": "skill", "skill": "linear_pull_push", "params": {}},
                        {"type": "move", "direction": "up", "distance_mm": 10},
                    ]
                },
                allowed_skills=("linear_pull_push",),
                terminating_skills=("linear_pull_push",),
            )

        with self.assertRaises(ActionError):
            parse_command(
                {
                    "actions": [
                        {"type": "skill", "skill": "unknown_skill", "params": {}}
                    ]
                },
                allowed_skills=("linear_pull_push",),
            )

    def test_build_command_schema_includes_active_skills(self) -> None:
        spec = SkillSpec(
            name="linear_pull_push",
            summary="Compliant linear push/pull",
            params_json_schema={"type": "object", "required": ["direction"]},
        )
        schema = build_command_schema(
            directions=("up", "down"), rotations=("yaw_left",), active_skills=(spec,)
        )
        variants = schema["properties"]["actions"]["items"]["oneOf"]
        self.assertEqual(len(variants), 6)
        self.assertEqual(
            variants[-1]["properties"]["skill"]["const"], "linear_pull_push"
        )

    def test_execution_receipt_serialization(self) -> None:
        receipt = ExecutionReceipt(
            action_type="skill:linear_pull_push",
            label="pull up",
            outcome="force_limited",
            stop_reason="axial_force_limit",
            pose_before=Pose.identity(),
            pose_after=Pose.of([0.0, 0.0, 0.04], Pose.identity().rotation),
            displacement_xyz_mm=(0.0, 0.0, 40.0),
            along_axis_mm=40.0,
            lateral_drift_mm=0.4,
            turned_deg=0.0,
            elapsed_s=1.2,
            executed_steps=60,
            peak_force_n=12.4,
            metrics={"stalled": False},
        )
        data = receipt.as_dict()
        self.assertEqual(data["outcome"], "force_limited")
        self.assertEqual(data["peak_force_n"], 12.4)
        self.assertEqual(data["metrics"]["stalled"], False)


if __name__ == "__main__":
    unittest.main()
