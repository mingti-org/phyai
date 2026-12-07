"""Evaluation grouping and predicate-based statistics, including incomplete sweeps."""

import json
from pathlib import Path
import tempfile
import unittest
from web.catalog import Catalog
from web.replay import create_app
from fastapi.testclient import TestClient


class CatalogTest(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1] / "tmp"
        root.mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix="catalog-test-", dir=root)
        self.root = Path(self.temp.name).resolve()
        self.batch = self.root / "model/round1"
        self.batch.mkdir(parents=True)
        self.episodes = [
            {
                "suite": "libero_spatial",
                "task_number": i,
                "seed": 0,
                "language": f"task {i}",
                "recording": f"libero_spatial/task{i}_seed0",
                "result": f"libero_spatial/task{i}_seed0.json",
            }
            for i in range(6)
        ]
        self.write(
            "evaluation.json",
            {"model": "model", "name": "round1", "episodes": self.episodes},
        )
        self.write("evaluation-status.json", {"state": "running"})
        self.catalog = Catalog(self.root)

    def write(self, name, data):
        p = self.batch / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data))

    def tearDown(self):
        self.temp.cleanup()

    def test_predicate_not_model_claim_and_errors_not_failures(self):
        self.write(
            self.episodes[0]["result"],
            {"task_success": {"passed": True}, "mission": {"status": "timeout"}},
        )
        self.write(
            self.episodes[1]["result"],
            {"task_success": {"passed": False}, "mission": {"status": "task_done"}},
        )
        self.write(self.episodes[2]["result"], {"status": "crashed"})
        self.write(self.episodes[3]["recording"] + "/calls.jsonl", {})
        batch = self.catalog.all()[0]
        self.assertEqual(
            [e["state"] for e in batch["episodes"]],
            ["success", "failure", "error", "running", "pending", "pending"],
        )
        self.assertEqual(batch["counts"]["success_rate"], 0.5)
        self.assertFalse(batch["counts"]["complete"])
        self.write("evaluation-status.json", {"state": "error"})
        batch = self.catalog.all()[0]
        self.assertEqual(batch["counts"]["unrun"], 3)
        self.assertEqual(batch["counts"]["failure"], 1)

    def test_partial_result_becomes_valid_and_native_detail_loads(self):
        path = self.batch / self.episodes[0]["result"]
        path.parent.mkdir(parents=True)
        path.write_text("{")
        self.assertIsNone(self.catalog.all()[0]["counts"]["success_rate"])
        self.write(
            self.episodes[0]["result"],
            {
                "language": "bowl task",
                "task_success": {"passed": True},
                "mission": {"status": "env_success"},
            },
        )
        self.write(self.episodes[0]["recording"] + "/calls.jsonl", {"n": 1, "t": 3})
        self.assertEqual(self.catalog.all()[0]["counts"]["success"], 1)
        with TestClient(create_app(self.root)) as client:
            self.assertEqual(
                client.get("/api/evaluations").json()[0]["counts"]["total"], 6
            )
            result = client.get(
                "/api/run",
                params={"run": "model/round1/" + self.episodes[0]["recording"]},
            )
            self.assertEqual(result.status_code, 200)
            self.assertEqual(result.json()["task"], "bowl task")
            self.assertTrue(result.json()["passed"])

    def test_catalog_does_not_follow_paths_outside_recordings(self):
        self.write(
            "evaluation.json",
            {
                "episodes": [
                    {"recording": "../../../escape", "result": "../../../secret"}
                ]
            },
        )
        self.assertEqual(self.catalog.all()[0]["counts"]["total"], 0)

    def test_instruction_and_identity_available_before_final_result(self):
        entry = self.episodes[0]
        entry.update(
            source_episode_id="guide_plug_insert:layout-001",
            seed=0,
            language="Insert the black guide plug fully into the purple socket.",
        )
        self.write("evaluation.json", {"episodes": self.episodes})
        self.write(entry["recording"] + "/calls.jsonl", {"n": 1, "t": 3})
        with TestClient(create_app(self.root)) as client:
            run = "model/round1/" + entry["recording"]
            result = client.get("/api/run", params={"run": run}).json()
            self.assertEqual(result["task"], entry["language"])
            self.assertEqual(result["source_episode_id"], entry["source_episode_id"])
            self.assertEqual(result["seed"], 0)
            self.assertEqual(result["status"], "running")
            self.assertIsNone(result["passed"])
            self.write("evaluation-status.json", {"state": "interrupted"})
            result = client.get("/api/run", params={"run": run}).json()
            self.assertEqual(result["status"], "interrupted")
        batch = self.catalog.all()[0]
        self.assertEqual(batch["episodes"][0]["state"], "interrupted")
        self.assertEqual(batch["counts"]["interrupted"], 1)
        self.assertEqual(batch["counts"]["unrun"], 5)
        self.assertEqual(batch["counts"]["evaluated"], 0)

    def test_transport_failure_is_not_counted_as_policy_failure(self):
        self.write(
            self.episodes[0]["result"],
            {
                "task_success": {"passed": False},
                "mission": {
                    "status": "error",
                    "error": "cannot reach the model: ReadTimeout",
                },
            },
        )
        self.write(
            self.episodes[1]["result"],
            {
                "task_success": {"passed": False},
                "mission": {"status": "env_step_limit"},
            },
        )
        self.write(
            self.episodes[2]["result"],
            {
                "task_success": {"passed": False},
                "mission": {"status": "error", "error": "invalid model plan"},
            },
        )
        batch = self.catalog.all()[0]
        self.assertEqual(
            [e["state"] for e in batch["episodes"][:3]], ["error", "failure", "failure"]
        )
        self.assertEqual(batch["counts"]["evaluated"], 2)
        self.assertEqual(batch["counts"]["error"], 1)

    def test_spacesim_same_source_episode_with_distinct_prompts_stays_separate_and_exposes_metrics(
        self,
    ):
        self.write(
            "evaluation.json",
            {
                "model": "model",
                "name": "spacesim-optb",
                "episodes": [
                    {
                        "suite": "spacesim_dual_floating",
                        "task_number": None,
                        "seed": 0,
                        "source_episode_id": "ep-shared",
                        "language": "With the right hand, catch box",
                        "recording": "recording-03-ep-shared",
                        "result": "mission-03-ep-shared.json",
                    },
                    {
                        "suite": "spacesim_dual_floating",
                        "task_number": None,
                        "seed": 0,
                        "source_episode_id": "ep-shared",
                        "language": "Catch box",
                        "recording": "recording-08-ep-shared",
                        "result": "mission-08-ep-shared.json",
                    },
                ],
            },
        )
        self.write(
            "mission-03-ep-shared.json",
            {
                "source_episode_id": "ep-shared",
                "language": "With the right hand, catch box",
                "task_success": {"passed": None, "available": False},
                "mission": {
                    "status": "task_done",
                    "total_cycles": 6,
                    "elapsed_s": 112.5,
                },
                "evaluation": {"control_steps": 1850},
            },
        )
        self.write(
            "mission-08-ep-shared.json",
            {
                "source_episode_id": "ep-shared",
                "language": "Catch box",
                "task_success": {"passed": None, "available": False},
                "mission": {
                    "status": "exhausted",
                    "total_cycles": 12,
                    "elapsed_s": 240.0,
                },
                "evaluation": {"control_steps": 4000},
            },
        )
        batch = self.catalog.all()[0]
        self.assertEqual(len(batch["tasks"]), 2)
        self.assertEqual(
            [t["task"] for t in batch["tasks"]],
            ["With the right hand, catch box", "Catch box"],
        )
        self.assertEqual(batch["episodes"][0]["control_steps"], 1850)
        self.assertEqual(batch["episodes"][0]["total_cycles"], 6)
        self.assertEqual(batch["episodes"][1]["status"], "exhausted")

    def test_catalog_sorts_newest_runs_first_across_timezones_and_updated_at(self):
        # Older UTC batch vs newer +08:00 batch vs batch updated later via evaluation-status.json.
        b_old = self.root / "model/old_run"
        b_old.mkdir(parents=True)
        (b_old / "evaluation.json").write_text(
            json.dumps(
                {
                    "model": "model",
                    "name": "old",
                    "created_at": "2026-11-25T10:00:00+00:00",
                    "episodes": [],
                }
            )
        )
        b_mid = self.root / "model/mid_run"
        b_mid.mkdir(parents=True)
        (b_mid / "evaluation.json").write_text(
            json.dumps(
                {
                    "model": "model",
                    "name": "mid",
                    "created_at": "2026-11-25T20:00:00+08:00",
                    "episodes": [],
                }
            )
        )
        b_new = self.root / "model/new_run"
        b_new.mkdir(parents=True)
        (b_new / "evaluation.json").write_text(
            json.dumps(
                {
                    "model": "model",
                    "name": "new",
                    "created_at": "2026-11-25T09:00:00+00:00",
                    "episodes": [],
                }
            )
        )
        (b_new / "evaluation-status.json").write_text(
            json.dumps(
                {
                    "state": "running",
                    "updated_at": "2026-11-25T15:00:00+00:00",
                }
            )
        )
        names = [
            b["name"] for b in self.catalog.all() if b["name"] in ("old", "mid", "new")
        ]
        self.assertEqual(names, ["new", "mid", "old"])


if __name__ == "__main__":
    unittest.main()
