"""Unit tests for tools/spacesim_custom_suite.py (custom episode spec & manifest export)."""

from __future__ import annotations

from pathlib import Path
import shutil
import tempfile
import unittest

from evals.run_spacesim_parallel import parse_manifest
from tools.spacesim_custom_suite import (
    build_remote_command,
    load_suite,
    normalize_episode_spec,
    write_manifest,
)


class CustomSuiteToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="spacemind-custom-suite-"))
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))

    def test_example_yaml_validates_and_exports_6col_manifest(self) -> None:
        example = (
            Path(__file__).resolve().parents[2] / "tools/spacesim_custom_examples.yaml"
        )
        defaults, raw = load_suite(example)
        self.assertGreaterEqual(len(raw), 5)
        entries = [normalize_episode_spec(ep, defaults) for ep in raw]
        self.assertEqual(entries[0]["max_steps"], 4000)
        self.assertEqual(
            entries[2]["spacesim_spec"]["velocities"]["left"]["angular_deg_s"],
            [0.0, 0.0, 15.0],
        )

        manifest_path = self.tmp / "custom.tsv"
        write_manifest(entries, manifest_path)
        parsed = parse_manifest(manifest_path)
        self.assertEqual(len(parsed), len(entries))
        self.assertEqual(parsed[0].episode_id, "episode-custom-cross-plug-left-01")
        self.assertEqual(parsed[0].max_steps, 4000)
        self.assertIn("left hand", parsed[0].instruction.lower())
        self.assertNotIn("left hand", parsed[4].instruction.lower())

    def test_rejects_non_custom_episode_id_and_sets_dual_default_budget_6000(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            normalize_episode_spec(
                {"episode_id": "episode-20261122-213020-f4decb4c"}, {}
            )

        dual = normalize_episode_spec(
            {"episode_id": "episode-custom-dual-01", "arm_sequence": ["left", "right"]},
            {},
        )
        self.assertEqual(dual["max_steps"], 6000)
        self.assertEqual(dual["budget_s"], 900)
        self.assertEqual(dual["mode"], "left-right")

    def test_remote_command_uses_spacesim_tools_without_touching_core(self) -> None:
        cmd = build_remote_command(
            ssh_host="spacesim-host",
            spacesim_root="/path/to/SpaceSim",
            spacesim_python="/path/to/venv/bin/python",
            episodes_root="/path/to/spacesim-episodes",
            batch_id="custom-scenarios",
            overwrite=True,
        )
        self.assertEqual(cmd[:3], ["ssh", "-o", "BatchMode=yes"])
        self.assertIn("create_custom_episode.py", cmd[-1])
        self.assertIn("--overwrite", cmd[-1])


if __name__ == "__main__":
    unittest.main()
