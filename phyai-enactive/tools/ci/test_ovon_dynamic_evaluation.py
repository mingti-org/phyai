"""OVON scheduler/result contracts with CPU-only process fixtures."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from enactive.evaluation.online import dynamic_evaluation as evaluation, ovon_pool
from enactive.core.common.episode_scheduler_protocol import atomic_json
from enactive.evaluation.online.ovon_results import (
    merge_scheduled_ovon_results,
    validate_ovon,
)


ROOT = Path(__file__).resolve().parents[2]
FIXTURE = Path(__file__).parent / "fixtures/episode_scheduler_process.py"


def episode(index, scene="same-scene"):
    return {
        "dataset_index": index,
        "episode_id": "0",
        "scene_id": scene,
        "object_category": "bench",
    }


def native_row(item):
    return {
        "end_reason": "model_stop",
        "termination_kind": "model_stop",
        "wall_time_s": 1,
        "server_episode_end": {"status": "success"},
        "termination_info": {
            **item,
            "schema": "ovon_episode_result_v1",
            "native_complete": True,
            "metrics": {
                "distance_to_goal": 1.25,
                "success": 0.0,
                "spl": 0.0,
                "soft_spl": 0.25,
            },
        },
    }


def invalid_native_row(item):
    row = native_row(item)
    row["end_reason"] = row["termination_kind"] = "invalid_benchmark_episode"
    row.pop("server_episode_end")
    row["num_act_calls"] = 0
    row["server_episode_end_skipped"] = "policy_not_started"
    row["termination_info"].update(
        {
            "reason": "invalid_benchmark_episode",
            "benchmark_valid": False,
            "native_step": 0,
            "policy_calls": 0,
            "benchmark_error": {
                "kind": "non_finite_native_metrics",
                "metrics": ["distance_to_goal", "spl", "soft_spl"],
                "episode_geodesic_distance": 4.5,
            },
            "metrics": {
                "distance_to_goal": None,
                "success": 0.0,
                "spl": None,
                "soft_spl": None,
            },
        }
    )
    return row


def test_invalid_reset_needs_no_ack_but_cannot_hide_a_started_session(tmp_path):
    item = episode(0)
    path = tmp_path / "result.json"
    row = invalid_native_row(item)
    atomic_json(path, row)
    validate_ovon({"payload": item}, path)
    mutations = [
        ("raw", "num_act_calls", 1),
        ("raw", "server_episode_end_skipped", None),
        ("raw", "server_episode_end_error", "HTTP 409"),
        ("raw", "termination_kind", "model_stop"),
        ("native", "native_step", 1),
        ("native", "policy_calls", 1),
        ("native", "policy_calls", None),
        ("native", "benchmark_valid", True),
        ("native", "native_complete", False),
        ("native", "benchmark_error", None),
    ]
    for location, key, value in mutations:
        bad = invalid_native_row(item)
        (bad if location == "raw" else bad["termination_info"])[key] = value
        atomic_json(path, bad)
        with pytest.raises(ValueError):
            validate_ovon({"payload": item}, path)


def test_scheduled_invalid_reset_does_not_register_session_and_continues(tmp_path):
    from enactive.runtime.client.policy import EnactiveServerClient
    from enactive.runtime.simulator.base import EpisodeSpec, SimulatorClientCapabilities

    items = [episode(0), episode(1)]
    tasks = [
        {"payload": item, "seed": 7, "lease_id": str(i),
         "result_path": str(tmp_path / str(i) / "result.json")}
        for i, item in enumerate(items)
    ]
    claims = iter([{"task": task} for task in tasks] + [{"stop": True, "reason": "finished"}])
    sessions, completed = [], []
    scheduler = SimpleNamespace(
        claim=lambda: next(claims), start=lambda task: None,
        session=lambda task, identity: sessions.append(task["payload"]["dataset_index"]),
        complete=lambda task, row, **_options: completed.append(task["payload"]["dataset_index"]),
        error=lambda *args, **kwargs: pytest.fail(f"unexpected scheduler error: {args}"),
    )

    class Backend:
        capabilities = SimulatorClientCapabilities(scheduled_episode_evaluation=True)
        name = "ovon"
        index = -1
        closed = False
        def episodes(self):
            return [EpisodeSpec(i["episode_id"], "Find bench.", i["scene_id"], i) for i in items]
        def reset(self, spec):
            self.index = spec.extra["dataset_index"]
        def reset_episode_history(self):
            pass
        def is_done(self):
            return self.index == 0
        def get_observation(self):
            return {"assignment_id": "a", "env_id": "e", "episode_id": str(self.index)}
        def close(self):
            self.closed = True

    backend = Backend()
    client = EnactiveServerClient("http://unused/act")
    def run_one(_backend, _client, _out, *, spec, **kwargs):
        item = items[spec.extra["dataset_index"]]
        return invalid_native_row(item) if item["dataset_index"] == 0 else native_row(item)
    result = evaluation.run_scheduled_backend(
        backend, client, tmp_path, scheduler, run_one_episode=run_one,
    )
    assert result["completed"] == 2 and completed == [0, 1]
    assert sessions == [1]
    assert backend.closed


def catalog():
    return {
        "backend": "ovon",
        "split": "val_seen",
        "dataset_identity": "native-ovon-metadata",
        "benchmark_seed": 7,
        "native_config": {"habitat": {"environment": {"max_episode_steps": 500}}},
        "episodes": [episode(0), episode(1)],
    }


def test_ovon_task_identity_and_action_contract_are_independent(tmp_path):
    data = catalog()
    tasks = evaluation.make_tasks(data, data["episodes"], "ovon")
    assert len({task["key"] for task in tasks}) == 2
    assert json.loads(tasks[0]["key"])[-1] == [0, "same-scene", "0"]

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    prompt = tmp_path / "prompt.py"
    prompt.write_text("CURRENT_VIEW_NAMES = ('front',)")
    args = type("Args", (), {"checkpoint": checkpoint, "prompt": prompt})()
    assert evaluation.inference_contract(args, backend="ovon")["action_execution_version"] == (
        "ovon_habitat_discrete_v1"
    )
    assert evaluation.inference_contract(args, backend="hm3d")["action_execution_version"] == (
        "hm3d_path_tracking_sliding_h8_v3"
    )


@pytest.mark.parametrize(
    "fault",
    ["wrong_index", "no_ack", "partial", "non_terminal", "nan", "missing_metric"],
)
def test_ovon_validator_rejects_incomplete_or_foreign_result(tmp_path, fault):
    item = episode(0)
    row = native_row(item)
    if fault == "wrong_index":
        row["termination_info"]["dataset_index"] = 1
    elif fault == "no_ack":
        row["server_episode_end"] = None
    elif fault == "partial":
        row["termination_kind"] = "max_calls"
    elif fault == "non_terminal":
        row["termination_info"]["native_complete"] = False
    elif fault == "nan":
        row["termination_info"]["metrics"]["spl"] = float("nan")
    else:
        del row["termination_info"]["metrics"]["soft_spl"]
    path = tmp_path / "result.json"
    path.write_text(json.dumps(row))
    with pytest.raises((ValueError, KeyError)):
        validate_ovon({"payload": item}, path)


def test_ovon_merge_keeps_valid_success_zero(tmp_path):
    items = [episode(0), episode(1)]
    paths = []
    state_episodes = {}
    for item in items:
        path = tmp_path / f"{item['dataset_index']}.json"
        atomic_json(path, native_row(item))
        paths.append(path)
        state_episodes[str(item["dataset_index"])] = {
            "task": {"payload": item},
            "status": "completed",
            "history": [],
            "lease": {"result_path": str(path)},
        }
    rows = merge_scheduled_ovon_results(
        paths,
        tmp_path,
        items,
        scheduler_state={"status": "complete", "episodes": state_episodes},
    )
    summary = json.loads((tmp_path / "benchmark_summary.json").read_text())
    assert len(rows) == 2 and summary["complete"]
    assert summary["metrics"]["success"] == 0.0
    assert len(summary["completed_episodes"]) == 2


def test_ovon_merge_reports_invalid_benchmark_episode_without_faking_metrics(tmp_path):
    items = [episode(0), episode(1)]
    rows = [native_row(items[0]), invalid_native_row(items[1])]
    paths = []
    state_episodes = {}
    for item, row in zip(items, rows):
        path = tmp_path / f"{item['dataset_index']}.json"
        atomic_json(path, row)
        paths.append(path)
        state_episodes[str(item["dataset_index"])] = {
            "task": {"payload": item},
            "status": "completed",
            "history": [],
            "lease": {"result_path": str(path)},
        }
    merged = merge_scheduled_ovon_results(
        paths,
        tmp_path,
        items,
        scheduler_state={"status": "complete", "episodes": state_episodes},
    )
    summary = json.loads((tmp_path / "benchmark_summary.json").read_text())
    assert len(merged) == 2 and summary["complete"]
    assert summary["benchmark_valid"] is False
    assert summary["valid_completed"] == 1
    assert summary["metric_denominators"]["success"] == 1
    assert summary["metrics"]["distance_to_goal"] == 1.25
    assert summary["invalid_benchmark_episodes"][0]["dataset_index"] == 1


@pytest.mark.parametrize("crash", [None, "crash_before_start"])
def test_ovon_pool_publishes_retries_and_resumes_two_fixed_episodes(
    tmp_path, monkeypatch, crash, reserve_tcp_port
):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    prompt = tmp_path / "prompt.py"
    prompt.write_text("CURRENT_VIEW_NAMES = ('front',)")
    profile = tmp_path / "profile.yaml"
    profile.write_text("camera: shared\n")
    config = tmp_path / "task.yaml"
    config.write_text("habitat: {}\n")
    scene_config = tmp_path / "basis.scene_dataset_config.json"
    scene_config.write_text("{}")
    normalization = tmp_path / "normalization.json"
    normalization.write_text("{}")
    args = ovon_pool.build_parser().parse_args(
        [
            str(model),
            "--repo", str(ROOT),
            "--prompt", str(prompt),
            "--output", str(tmp_path / "output"),
            "--gpus", "0",
            "--workers-per-gpu", "2",
            "--ovon-data-root", str(tmp_path / "data"),
            "--ovon-python", sys.executable,
            "--ovon-config", str(config),
            "--ovon-profile", str(profile),
            "--ovon-scenes-dir", str(tmp_path / "scenes"),
            "--ovon-scene-dataset-config", str(scene_config),
            "--normalization-task", "objectnav",
            "--normalization-path", str(normalization),
        ]
    )
    args.base_port = reserve_tcp_port()
    data = catalog()
    monkeypatch.setattr(evaluation, "load_catalog", lambda *a, **k: data)
    original_tasks = evaluation.make_tasks
    original_specs = evaluation.process_specs
    original_run = evaluation.run_dynamic_pool

    def tasks(*values, **kwargs):
        result = original_tasks(*values, **kwargs)
        for task in result:
            task["payload"]["row"] = native_row(task["payload"])
            if crash and task["payload"]["dataset_index"] == 0:
                task["payload"].update(
                    {crash: True, "once_file": str(tmp_path / "crash-once")}
                )
        return result

    def specs(*values, **kwargs):
        result = original_specs(*values, **kwargs)
        for spec in result:
            spec.command = [sys.executable, str(FIXTURE), spec.kind]
            if spec.kind == "server":
                spec.command += ["--port", str(spec.port)]
            spec.environment["PYTHONPATH"] = str(ROOT)
        return result

    def run(**kwargs):
        assert kwargs["validate_result"] is validate_ovon
        for spec in kwargs["specs"]:
            if spec.kind == "worker":
                assert json.loads(
                    Path(spec.environment["OVON_EPISODE_INDICES_FILE"]).read_text()
                ) == [0, 1]
                assert spec.environment["OVON_NUM_EPISODES"] == "2"
        return original_run(**kwargs)

    monkeypatch.setattr(evaluation, "make_tasks", tasks)
    monkeypatch.setattr(evaluation, "process_specs", specs)
    monkeypatch.setattr(evaluation, "run_dynamic_pool", run)
    state = ovon_pool.run_pool(args)
    assert state["status"] == "complete" and state["completed_total"] == 2
    if crash:
        assert (tmp_path / "crash-once").is_file()
    summary = json.loads((Path(args.output) / "benchmark_summary.json").read_text())
    assert summary["complete"] and summary["completed"] == 2
    resumed = ovon_pool.run_pool(args)
    assert resumed["process_generations"] == state["process_generations"]
    prompt.write_text("CURRENT_VIEW_NAMES = ('front', 'left', 'right', 'rear')")
    with pytest.raises(ValueError, match="resume contract/episode population mismatch"):
        ovon_pool.run_pool(args)


def test_ovon_ledger_recovers_attempts_without_counting_failed_metrics(tmp_path):
    item = episode(0)
    paths, history = [], []
    for reason in ("max_calls", "protocol", "missing"):
        path = tmp_path / f"{reason}.json"
        if reason != "missing":
            raw = native_row(item)
            raw["termination_info"]["metrics"]["success"] = 1
            if reason == "max_calls":
                raw["end_reason"] = reason
            else:
                raw.pop("server_episode_end")
            atomic_json(path, raw)
        history.append({"lease": {"result_path": str(path)}, "error": "attempt failed"})
    completed = tmp_path / "completed.json"
    atomic_json(completed, native_row(item))
    paths.append(completed)
    state = {
        "status": "complete",
        "episodes": {"one": {
            "task": {"payload": item}, "status": "completed", "history": history,
            "lease": {"result_path": str(completed)},
        }},
    }
    merge_scheduled_ovon_results(paths, tmp_path, [item], scheduler_state=state)
    summary = json.loads((tmp_path / "benchmark_summary.json").read_text())
    assert summary["complete"] and summary["completed"] == 1
    assert summary["metrics"]["success"] == 0
    for category in ("errors", "partial", "protocol_failures"):
        assert len(summary[category]) == 1
        assert summary[category][0]["recovered"] is True
    assert summary["native_finished_protocol_failed"] == 1
    merge_scheduled_ovon_results(paths * 2, tmp_path, [item], scheduler_state=state)
    summary = json.loads((tmp_path / "benchmark_summary.json").read_text())
    assert not summary["complete"] and summary["completed"] == 1
    assert len(summary["duplicates"]) == 1


def test_ovon_finite_pass_uses_valid_only_denominator_and_invalid_reset_exception(tmp_path):
    from enactive.evaluation.online.ovon_results import finalize_results

    items = [episode(0), episode(1)]
    atomic_json(tmp_path / "effective_benchmark_config.json", {"episodes": items})
    entries = []
    for item, raw in zip(items, (native_row(items[0]), invalid_native_row(items[1]))):
        folder = str(item["dataset_index"])
        (tmp_path / folder).mkdir()
        atomic_json(tmp_path / folder / "client_result.json", raw)
        entries.append({"folder": folder})
    assert finalize_results(tmp_path, {"episodes": entries}) == 0
    summary = json.loads((tmp_path / "benchmark_summary.json").read_text())
    assert summary["completed"] == 2 and summary["valid_completed"] == 1
    assert summary["metric_denominators"]["success"] == 1
    assert summary["metrics"]["distance_to_goal"] == 1.25
    assert summary["native_finished_protocol_failed"] == 0


def test_ovon_interrupted_finalization_preserves_published_artifacts(tmp_path, monkeypatch):
    from enactive.evaluation.online.ovon_results import finalize_results

    items = [episode(0), episode(1)]
    atomic_json(tmp_path / "effective_benchmark_config.json", {"episodes": items})
    entries = [{"folder": str(item["dataset_index"])} for item in items]
    for item, entry in zip(items, entries):
        atomic_json(tmp_path / entry["folder"] / "client_result.json", native_row(item))
    previous_summary = {"episodes": entries}
    assert finalize_results(tmp_path, previous_summary) == 0
    artifacts = [tmp_path / name for name in ("result.json", "benchmark_summary.json")]
    previous = {path: path.read_bytes() for path in artifacts}
    dumps = json.dumps

    def interrupt_second_row(value, *args, **kwargs):
        if isinstance(value, dict) and value.get("dataset_index") == 1 and "folder" in value:
            raise KeyboardInterrupt("fixture interrupted during result publication")
        return dumps(value, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(json, "dumps", interrupt_second_row)
        with pytest.raises(KeyboardInterrupt, match="fixture interrupted"):
            finalize_results(tmp_path, previous_summary)

    assert {path: path.read_bytes() for path in artifacts} == previous
    assert finalize_results(tmp_path, previous_summary) == 0
    assert {path: path.read_bytes() for path in artifacts} == previous
