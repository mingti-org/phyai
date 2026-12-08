"""CPU contracts for task statistics, training lineage, and zero-shot selection."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from enactive.core.common.navigation_normalization import (
    NavigationNormalization, NavigationStats, normalize_state, normalize_action,
    denormalize_action, select_normalization, normalization_usage,
)
from enactive.training.sft.navigation_normalization import resolve_training_normalization
from enactive.data.trajectory.sharded.navigation_stats import replay_accumulators


def pair(yaw=100.0, z=2.0):
    return NavigationStats.from_dict({
        "state": {"min": [-10., -10., 0., -180.], "max": [10., 10., z, 180.]},
        "action": {"q01": [-1., -1., 0., -yaw], "q99": [1., 1., 0., yaw]},
    })


class NavigationContractTests(unittest.TestCase):
    def test_physical_height_depends_on_selected_statistics(self):
        values = np.array([[0., 0., h, 0.] for h in (0, 1, 2)], dtype=np.float32)
        for convert in (np.asarray, torch.as_tensor):
            encoded = normalize_state(convert(values), pair().state_min, pair().state_max)
            np.testing.assert_allclose(np.asarray(encoded)[:, 2], [-1, 0, 1])
            encoded = normalize_state(convert(values[:1]), pair(z=0).state_min, pair(z=0).state_max)
            self.assertEqual(float(encoded[0, 2]), 0)
        actual = np.array([0., 0., 0., 0.], dtype=np.float64)
        encoded = normalize_state(actual, [-10, -10, -3.256929874420166, -180], [10, 10, 3.6000003814697266, 180])
        self.assertAlmostEqual(encoded[2], -0.05003266684)

    def test_same_action_roundtrip_and_wrong_task_effect(self):
        physical = torch.tensor([[0., 0., 0., -1.24521935]], dtype=torch.float64)
        encoded = []
        for bounds in ((-105.048004, 104.975990), (-7.397188, 7.398182)):
            low, high = [-1., -1., 0., bounds[0]], [1., 1., 0., bounds[1]]
            norm = normalize_action(physical, low, high)
            self.assertEqual(float(norm[0, 2]), -1)
            torch.testing.assert_close(denormalize_action(norm, low, high), physical, atol=2e-5, rtol=0)
            encoded.append(norm)
        self.assertGreater(abs(encoded[1][0, 3]), abs(encoded[0][0, 3]) * 10)
        wrong = denormalize_action(encoded[1], [-1, -1, 0, -105.048004], [1, 1, 0, 104.975990])
        self.assertAlmostEqual(float(wrong[0, 3]), -17.7193, places=3)

    def test_selection_preserves_real_task_and_usage(self):
        table = NavigationNormalization((("vln", pair()),))
        fallback = select_normalization(table, "tracking")
        self.assertEqual((fallback.navigation_task, fallback.normalization_task, fallback.selection),
                         ("tracking", "vln", "single_task_fallback"))
        self.assertEqual(table.tasks, ("vln",))
        with self.assertRaises(ValueError):
            select_normalization(table, "tracking", explicit_task="tracking")
        with self.assertRaises(ValueError):
            select_normalization(table, "pointnav")
        rows = [{"normalization": fallback.to_dict()}] * 2
        rows.append({"normalization": select_normalization(table, "vln").to_dict()})
        self.assertEqual(sorted(v["episode_count"] for v in normalization_usage(rows)), [1, 2])

    def test_lineage_cases_and_exact_resume(self):
        stats = {"vln": pair(), "tracking": pair(yaw=7, z=0)}
        cases = [([], ["vln"]), ([], ["tracking"]), ([], ["vln", "tracking"]),
                 (["vln"], ["tracking"]), (["vln"], ["vln", "tracking"]),
                 (["vln"], ["vln"]), (["tracking"], ["tracking"]),
                 (["vln", "tracking"], ["vln", "tracking"]),
                 (["vln", "tracking"], ["tracking"]), (["tracking"], ["vln"])]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for before, tasks in cases:
                with self.subTest(before=before, tasks=tasks):
                    manifest = {"runtime": {"artifact_stage": "training" if before else "initialization",
                                            "navigation_training_tasks": tasks}}
                    if before:
                        manifest["normalization_file"] = "normalization.json"
                        (root / "normalization.json").write_text(json.dumps(NavigationNormalization(tuple((t, stats[t]) for t in before)).to_dict()))
                    (root / "checkpoint_manifest.json").write_text(json.dumps(manifest))
                    config = {"action_horizon": 16, "datasets": [{"adapter": "dagger_replay", "navigation_task": t} for t in tasks]}
                    computed = []

                    def prepare(task, computed=computed):
                        computed.append(task)
                        return stats[task], {}

                    table, _ = resolve_training_normalization(config, checkpoint=root, prepare=prepare)
                    self.assertEqual(set(table.tasks), set(before + tasks))
                    self.assertEqual(set(computed), set(tasks) - set(before))
                    for task in before:
                        self.assertEqual(table[task], stats[task])
            manifest = {"normalization_file": "normalization.json", "runtime": {"navigation_training_tasks": ["tracking"]}}
            (root / "checkpoint_manifest.json").write_text(json.dumps(manifest))
            (root / "normalization.json").write_text(json.dumps(NavigationNormalization(tuple(stats.items())).to_dict()))
            config = {"action_horizon": 16, "datasets": [{"adapter": "dagger_replay", "navigation_task": "tracking"}],
                      "navigation_normalization": {"stats_paths": {"tracking": str(root / "removed.json")}}}
            table, _ = resolve_training_normalization(config, checkpoint=root, resume=True, prepare=lambda _: self.fail("resume recomputed statistics"))
            self.assertEqual(table["vln"], stats["vln"])
            with self.assertRaises(FileNotFoundError):
                resolve_training_normalization(config, checkpoint=root, prepare=prepare)

    def test_replay_statistics_ignore_masked_and_padded_targets(self):
        payload, count = replay_accumulators([
            {"state_xyzyaw": [0, 0, 0, 0], "teacher_action_chunk": [[1, 2, 0, 3], [999, 999, 0, 999]], "loss_weights": [1, 0]},
            {"state_xyzyaw": [1, 0, 0, 0], "teacher_action_chunk": [[2, 1, 0, -3]], "loss_weights": [1]},
        ])
        self.assertEqual(count, 2)
        self.assertEqual(payload["actions"][0]["max"], [2, 2, 0, 3])
        self.assertEqual(payload["actions"][1]["count"], 0)
        self.assertEqual(payload["state"]["max"][2], 0)

    def test_new_task_run_resolves_data_when_weights_have_only_global_statistics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "checkpoint_manifest.json").write_text(json.dumps({
                "normalization_file": "normalization.json", "runtime": {"artifact_stage": "training"},
            }))
            (root / "normalization.json").write_text(json.dumps(pair(yaw=100).to_dict()))
            config = {"action_horizon": 16, "datasets": [{"adapter": "dagger_replay", "navigation_task": "tracking"}]}
            resolved, sources = resolve_training_normalization(
                config, checkpoint=root, prepare=lambda task: (pair(yaw=7), {}),
            )
            self.assertEqual(resolved["tracking"], pair(yaw=7))
            self.assertEqual(sources["tracking"]["source"], "data")
            with self.assertRaisesRegex(ValueError, "Resume requires"):
                resolve_training_normalization(config, checkpoint=root, resume=True, prepare=None)

    def test_manifestless_weights_do_not_infer_task_statistics_from_a_filename(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "normalization.json").write_text(json.dumps(
                NavigationNormalization((("tracking", pair(yaw=100)),)).to_dict(),
            ))
            config = {"action_horizon": 16, "datasets": [{"adapter": "dagger_replay", "navigation_task": "tracking"}]}
            resolved, sources = resolve_training_normalization(
                config, checkpoint=root, prepare=lambda task: (pair(yaw=7), {}),
            )
            self.assertEqual(resolved["tracking"], pair(yaw=7))
            self.assertEqual(sources["tracking"]["source"], "data")
            with self.assertRaisesRegex(ValueError, "Resume requires"):
                resolve_training_normalization(config, checkpoint=root, resume=True, prepare=None)
            (root / "checkpoint_manifest.json").write_text("invalid json")
            with self.assertRaises(json.JSONDecodeError):
                resolve_training_normalization(config, checkpoint=root, prepare=None)

    def test_rtc_prefix_uses_selected_task_bounds_and_rejects_invalid_values(self):
        from enactive.runtime.inference.navigation.normalization import TaskNormalizer
        table = NavigationNormalization((("vln", pair()), ("tracking", pair(yaw=7))))
        physical = np.array([[0.3, -0.1, 0.0, -2.0]], dtype=np.float64)
        encoded = []
        for task in table.tasks:
            normalizer = TaskNormalizer(select_normalization(table, task))
            prefix = normalizer.normalize_action_prefix(physical)
            decoded = normalizer.denormalize_action_pred(torch.from_numpy(prefix))
            np.testing.assert_allclose(decoded.numpy(), physical, atol=2e-5)
            encoded.append(prefix)
            with self.assertRaisesRegex(ValueError, "finite"):
                normalizer.normalize_action_prefix([[0, 0, 0, float("nan")]])
        self.assertFalse(np.allclose(encoded[0], encoded[1]))

    def test_raw_replay_and_inference_share_selected_state_and_action_scale(self):
        from enactive.data.dagger.dataset import DaggerVLADataset
        from enactive.data.trajectory.sharded.transforms.base import NormalizeTransform
        from enactive.runtime.inference.navigation.normalization import TaskNormalizer
        from tools.ci.test_dagger_indexed_replay import _record, _write
        from transformers import BatchFeature

        table = NavigationNormalization((("vln", pair()), ("tracking", pair(yaw=7))))
        record = _record(1)
        record["state_xyzyaw"] = [0.3, -0.1, 1.0, 3.0]
        record["teacher_action_chunk"] = [[0.3, -0.1, 0.0, 3.0]] * 16
        with tempfile.TemporaryDirectory() as directory:
            path = _write(Path(directory), [record])
            for task in table.tasks:
                with self.subTest(task=task):
                    stats = table[task].data_statistics()
                    raw = NormalizeTransform(["state", "action"])
                    raw.set_metadata({"navigation_normalization": table.to_dict(), "norm_stats": stats})
                    sample = raw({"state": np.array(record["state_xyzyaw"]),
                                  "action": np.array(record["teacher_action_chunk"])})
                    replay = DaggerVLADataset(path, action_stats=stats["action"], state_stats=stats["state"],
                        navigation_task=task, normalization_task=task,
                        understander_memory_size=2, understander_image_size=(8, 6))[0]["action_input"]
                    normalizer = TaskNormalizer(select_normalization(table, task))
                    infer_state = normalizer.normalize_action_input(BatchFeature({
                        "state": torch.tensor([record["state_xyzyaw"]]),
                    }))["state"]
                    np.testing.assert_allclose(replay["state"][0, 0, :4], sample["state"], atol=1e-6)
                    np.testing.assert_allclose(infer_state[0], sample["state"], atol=1e-6)
                    np.testing.assert_allclose(replay["action"][0, :, :4], sample["action"], atol=1e-6)
                    np.testing.assert_allclose(normalizer.normalize_action_prefix(record["teacher_action_chunk"]),
                                               sample["action"], atol=1e-6)
                    self.assertEqual(replay["navigation_task"], [task])

    def test_checkpoint_task_abi_rejects_duplicate_and_unknown_tasks(self):
        from enactive.core.checkpoint.schema import validate_checkpoint_runtime_abi
        validate_checkpoint_runtime_abi({"navigation_training_tasks": ["vln", "tracking"]})
        for tasks in ([], ["vln", "vln"], ["unknown"], "vln"):
            with self.subTest(tasks=tasks), self.assertRaisesRegex(ValueError, "navigation_training_tasks"):
                validate_checkpoint_runtime_abi({"navigation_training_tasks": tasks})

    def test_checkpoint_selects_task_normalization_from_sidecar_contract(self):
        from enactive.runtime.inference.navigation.normalization import uses_task_normalization
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "checkpoint_manifest.json").write_text(json.dumps({
                "model_family": "understander", "normalization_file": "normalization.json",
            }))
            (root / "normalization.json").write_text(json.dumps(
                NavigationNormalization((("vln", pair()),)).to_dict()
            ))
            self.assertTrue(uses_task_normalization(root))
            (root / "normalization.json").write_text(json.dumps({"action": {}}))
            self.assertFalse(uses_task_normalization(root))


if __name__ == "__main__":
    unittest.main()
