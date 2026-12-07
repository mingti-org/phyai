"""Contract tests guaranteeing configs, PromptComposer layers, and JSON examples stay 100% synced."""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

from adapters.registry import available_adapters
from src.contracts.actions import parse_command
from src.contracts.profiles import load_control_profile, load_env_profile
from src.contracts.robot import Capabilities
from src.core.execution.telemetry import assert_clean_prompt_text
from src.prompts.composer import PromptComposer
from src.skills.registry import build_skill_registry

ROOT = Path(__file__).resolve().parents[2]
JSON_FENCE = re.compile(r"```json\s*(\{.*?\})\s*```", re.S)


class TestPromptAndSchemaContracts(unittest.TestCase):
    def test_all_env_and_control_configs_resolve_and_compose_cleanly(self) -> None:
        composer = PromptComposer(ROOT / "src" / "prompts")
        registered = set(available_adapters())

        for cfg_path in sorted((ROOT / "configs" / "control").glob("*.yaml")):
            ctrl = load_control_profile(str(cfg_path))
            self.assertEqual(ctrl.action_schema, "unified_v1")

        env_paths = sorted((ROOT / "configs" / "envs").glob("*.yaml"))
        self.assertGreaterEqual(len(env_paths), 5)
        for env_path in env_paths:
            profile = load_env_profile(str(env_path))
            self.assertIn(profile.adapter, registered)
            reg = build_skill_registry(profile.skills)
            caps = Capabilities(
                backend_name=profile.adapter, frame_name=profile.frame_name
            )
            composed = composer.compose(profile, caps, reg.specs())
            self.assertTrue(composed.loaded_layers)
            # Check composed prompts never contain forbidden steering or privileged strings
            assert_clean_prompt_text(str(composed.planner.get("vocabulary", "")))
            assert_clean_prompt_text(
                str((composed.executor.get("propose") or {}).get("system", ""))
            )
            assert_clean_prompt_text(profile.camera_legend)

    def test_all_json_examples_in_prompt_yamls_parse_with_canonical_parser(
        self,
    ) -> None:
        all_skills = (
            "capture_handoff",
            "alignment_move",
            "linear_pull_push",
            "keyed_insertion",
            "fastener_actuation",
        )
        found = 0
        for yaml_path in sorted((ROOT / "src" / "prompts").rglob("*.yaml")):
            text = yaml_path.read_text(encoding="utf-8")
            for match in JSON_FENCE.finditer(text):
                raw = json.loads(match.group(1))
                if "actions" in raw:
                    batch = parse_command(
                        raw, allowed_skills=all_skills, terminating_skills=all_skills
                    )
                    self.assertGreater(len(batch.actions), 0)
                    found += 1
        self.assertGreaterEqual(found, 5)


if __name__ == "__main__":
    unittest.main()
