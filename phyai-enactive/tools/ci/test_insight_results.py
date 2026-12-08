from __future__ import annotations

import json
from pathlib import Path

import pytest

from enactive.runtime.client.policy import episode_end_event_id
from enactive.core.common.episode_scheduler_protocol import atomic_json
from enactive.evaluation.online.insight_results import SCHEMA, merge_insight_results, validate_insight


def saved_result(directory, status="failed"):
    path = directory / "result.json"
    identity = {"assignment_id": "lease", "env_id": "worker:1", "episode_id": "episode-a"}
    native = {"episode_id": "episode-a", "status": status,
              "metrics": {"success": int(status == "passed"), "spl": .2, "distance_to_goal": 3., "path_length": 1.}}
    paths = {name: str(directory / "native/episode-a" / f"{name}.json") for name in ("result", "trace")}
    atomic_json(paths["result"], native)
    atomic_json(paths["trace"], {"episode_id": "episode-a", "steps": []})
    row = {"schema": SCHEMA, "task_key": "key", "episode_id": "episode-a", "scene_id": "scene",
           "identity": identity, "native_result": native, "native_paths": paths,
           "manifest": {"fixture": True}, "adapter_descriptor": {"fixture": True},
           "runtime_attestation": {"fixture": True},
           "session_end_ack": {"status": "success", "event_id": episode_end_event_id(identity)}}
    task = {"key": "key", "lease_id": "lease", "payload": {"episode_id": "episode-a", "scene_id": "scene"}}
    atomic_json(path, row)
    return task, path, row


@pytest.mark.parametrize("status", ["passed", "failed"])
def test_scored_outcomes_complete_and_project_native_metrics(tmp_path, status):
    task, path, row = saved_result(tmp_path / "attempt", status)
    assert validate_insight(task, path) == row
    merged = merge_insight_results([path], tmp_path, tasks=[task])
    assert (merged[0]["success"], merged[0]["spl"], merged[0]["ne"]) == (int(status == "passed"), .2, 3.)
    assert json.loads((tmp_path / "coverage.json").read_text()) == {
        "expected": 1, "completed": 1, "missing": [], "unexpected": []}


@pytest.mark.parametrize("case", ["error", "trace", "native_result", "episode", "scene", "assignment",
                                  "ack", "nan", "saved_score", "foreign_path", "attestation"])
def test_invalid_attempt_cannot_be_committed(tmp_path, case):
    task, path, row = saved_result(tmp_path)
    if case in {"trace", "native_result"}:
        Path(row["native_paths"]["trace" if case == "trace" else "result"]).unlink()
    elif case == "error":
        row["native_result"]["status"] = "error"
    elif case in {"episode", "scene"}:
        row[case + "_id"] = "wrong"
    elif case == "assignment":
        row["identity"]["assignment_id"] = "other-lease"
    elif case == "ack":
        row["session_end_ack"] = {"status": "ignored"}
    elif case == "nan":
        row["native_result"]["metrics"]["spl"] = float("nan")
    elif case == "saved_score":
        row["native_result"]["metrics"]["spl"] = .5
    elif case == "foreign_path":
        row["native_paths"]["trace"] = str(tmp_path.parent / "trace.json")
    elif case == "attestation":
        row["runtime_attestation"] = None
    path.write_text(json.dumps(row))
    with pytest.raises((ValueError, FileNotFoundError)):
        validate_insight(task, path)


def test_zero_completed_coverage_and_duplicate_rejection(tmp_path):
    task, path, _ = saved_result(tmp_path / "attempt")
    assert merge_insight_results([], tmp_path, tasks=[task]) == []
    assert json.loads((tmp_path / "summary.json").read_text())["success"] is None
    assert json.loads((tmp_path / "coverage.json").read_text())["missing"] == ["episode-a"]
    assert not (tmp_path / "run-result.json").exists()
    with pytest.raises(ValueError, match="duplicate"):
        merge_insight_results([path, path], tmp_path, tasks=[task])
