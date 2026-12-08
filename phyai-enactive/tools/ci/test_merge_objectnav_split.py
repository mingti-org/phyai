"""Distributed ObjectNav merges require complete, disjoint native Runs."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from enactive.evaluation.online.dynamic_evaluation import make_tasks
from enactive.core.common.episode_scheduler_protocol import SCHEMA, atomic_json, stable_digest
from scripts.entrypoints.eval import merge_objectnav_split as entry


@pytest.mark.parametrize("valid,exit_code", [(True, 0), (False, 1)])
def test_merge_cli_reports_invalid_benchmark_as_stage_failure(monkeypatch, valid, exit_code):
    monkeypatch.setattr("sys.argv", [
        "merge", "--backend", "ovon", "--catalog", "catalog.json",
        "--source", "node0", "--output", "merged",
    ])
    monkeypatch.setattr(entry, "merge_split", lambda **kwargs: {"benchmark_valid": valid})
    assert entry.main() == exit_code


def _catalog(backend: str) -> dict:
    return {
        "backend": backend,
        "split": "val" if backend == "hm3d" else "val_unseen_easy",
        "dataset_identity": f"{backend}-fixture",
        "benchmark_seed": 7,
        "native_config": {"habitat": {"seed": 7}},
        "episodes": [
            {
                "dataset_index": index,
                "scene_id": f"scene-{index}",
                "scene_path": f"data/scene-{index}.glb",
                "episode_id": str(index),
                "object_category": "chair",
            }
            for index in range(4)
        ],
    }


def _native_row(task: dict, backend: str) -> dict:
    payload = task["payload"]
    metrics = {"success": 0.0, "spl": 0.0, "soft_spl": 0.2}
    if backend == "ovon":
        metrics["distance_to_goal"] = 2.0
    return {
        "termination_kind": "native_complete",
        "server_episode_end": {"status": "success"},
        "server_episode_end_error": None,
        "wall_time_s": 1.0,
        "normalization": {"navigation_task": "objectnav"},
        "termination_info": {
            "schema": f"{backend}_episode_result_v1",
            "native_complete": True,
            "dataset_index": payload["dataset_index"],
            "scene_id": payload["scene_id"],
            "episode_id": payload["episode_id"],
            "metrics": metrics,
        },
    }


def _node(path: Path, tasks: list[dict], contract: dict, backend: str) -> Path:
    state = {
        "schema": SCHEMA,
        "run_id": path.name,
        "status": "complete",
        "identity": {"contract": copy.deepcopy(contract), "tasks": copy.deepcopy(tasks)},
        "episodes": {},
    }
    for index, task in enumerate(tasks):
        lease_id = f"lease-{index}"
        result = path / "attempts" / stable_digest(task["key"])[:20] / lease_id / "result.json"
        lease = {
            **task,
            "run_id": state["run_id"],
            "worker": "0",
            "generation": 1,
            "lease_id": lease_id,
            "result_path": str(result),
        }
        state["episodes"][task["key"]] = {
            "task": copy.deepcopy(task),
            "status": "completed",
            "attempts": 1,
            "history": [],
            "lease": lease,
        }
        atomic_json(result, _native_row(task, backend))
        atomic_json(
            result.parent / "completion.json",
            {
                "schema": SCHEMA,
                "key": task["key"],
                "lease_id": lease_id,
                "result_path": str(result),
            },
        )
    atomic_json(path / "scheduler_state.json", state)
    atomic_json(path / "run_manifest.json", state)
    return path


@pytest.fixture(params=["hm3d", "ovon"])
def split_run(tmp_path: Path, request):
    backend = request.param
    catalog = _catalog(backend)
    catalog_path = tmp_path / "catalog.json"
    atomic_json(catalog_path, catalog)
    tasks = make_tasks(catalog, catalog["episodes"], backend)
    contract = {
        "backend": backend,
        "split": catalog["split"],
        "dataset_identity": catalog["dataset_identity"],
        "checkpoint": "/models/checkpoint",
        "model_files": {"model.safetensors": {"size": 10, "mtime_ns": 20, "sha256": "a" * 64}},
    }
    sources = [
        _node(tmp_path / "node-0", tasks[::2], contract, backend),
        _node(tmp_path / "node-1", tasks[1::2], contract, backend),
    ]
    return backend, catalog_path, tasks, contract, sources, tmp_path / "merged"


@pytest.mark.parametrize("precreated", [False, True])
def test_merge_publishes_one_complete_native_split(split_run, precreated) -> None:
    backend, catalog, tasks, contract, sources, output = split_run
    if precreated:
        output.mkdir()
    second_contract = copy.deepcopy(contract)
    second_contract["model_files"]["model.safetensors"]["mtime_ns"] = 999
    second_contract["model_files"]["trainer_state.json"] = {"size": 1234, "mtime_ns": 99}
    _node(sources[1], tasks[1::2], second_contract, backend)

    manifest = entry.merge_split(backend=backend, catalog=catalog, sources=sources, output=output)

    assert manifest["status"] == "complete"
    assert manifest["requested_total"] == manifest["completed_total"] == 4
    summary = json.loads((output / "benchmark_summary.json").read_text())
    assert summary["complete"] and summary["completed"] == 4
    assert (output / f"EVALUATION_COMPLETE_{contract['split']}").is_file()


def test_relocated_sources_keep_recovered_budget_diagnostics(split_run) -> None:
    backend, catalog, tasks, _, sources, output = split_run
    source = sources[0]
    task = tasks[0]
    state = json.loads((source / "scheduler_state.json").read_text())
    active = state["episodes"][task["key"]]
    prior_path = Path(active["lease"]["result_path"]).parent.with_name("prior-lease") / "result.json"
    prior_lease = {**active["lease"], "lease_id": "prior-lease", "result_path": str(prior_path)}
    active["attempts"] = 2
    active["history"] = [{"lease": prior_lease, "attempts": 1, "error": "policy call budget"}]
    partial_row = _native_row(task, backend)
    partial_row["end_reason"] = partial_row["termination_kind"] = "max_calls"
    partial_row["termination_info"]["metrics"]["success"] = 1.0
    atomic_json(prior_path, partial_row)
    for name in ("scheduler_state.json", "run_manifest.json"):
        atomic_json(source / name, state)
    source_copy = source.rename(source.with_name("relocated"))
    sources[0] = source_copy

    manifest = entry.merge_split(backend=backend, catalog=catalog, sources=sources, output=output)

    summary = json.loads((output / "benchmark_summary.json").read_text())
    assert manifest["status"] == "complete"
    assert summary["completed"] == 4 and summary["metrics"]["success"] == 0.0
    assert summary["errors"] == []
    assert len(summary["partial"]) == 1
    partial = summary["partial"][0]
    assert partial["recovered"] and partial["reason"] == "client_budget"
    assert Path(partial["path"]) == source_copy / prior_path.relative_to(source)
    assert json.loads((source_copy / "scheduler_state.json").read_text()) == state


@pytest.mark.parametrize("destination", ["source", "nested", "ancestor"])
def test_merge_rejects_overlapping_output_before_writing(split_run, destination):
    backend, catalog, _, _, sources, _ = split_run
    root = sources[0].parent
    before = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    output = {
        "source": sources[0], "nested": sources[0] / "merged", "ancestor": root,
    }[destination]
    with pytest.raises(ValueError, match="output must not overlap"):
        entry.merge_split(backend=backend, catalog=catalog, sources=sources, output=output)
    assert {path: path.read_bytes() for path in root.rglob("*") if path.is_file()} == before
    assert not (sources[0] / "merged").exists()


def test_merge_preserves_existing_output(split_run):
    backend, catalog, _, _, sources, output = split_run
    entry.merge_split(backend=backend, catalog=catalog, sources=sources, output=output)
    before = {path: path.read_bytes() for path in output.iterdir() if path.is_file()}
    with pytest.raises(ValueError, match="new or empty"):
        entry.merge_split(backend=backend, catalog=catalog, sources=sources, output=output)
    assert {path: path.read_bytes() for path in output.iterdir() if path.is_file()} == before


@pytest.mark.parametrize("digest", [None, "", "not-a-sha256", "x" * 64])
def test_merge_keeps_timestamps_without_valid_content_digests(split_run, digest):
    backend, catalog, tasks, contract, sources, output = split_run
    info = contract["model_files"]["model.safetensors"]
    info.pop("sha256")
    if digest is not None:
        info["sha256"] = digest
    for index, source in enumerate(sources):
        info["mtime_ns"] = 20 + index
        _node(source, tasks[index::2], contract, backend)
    with pytest.raises(ValueError, match="inference contracts differ"):
        entry.merge_split(backend=backend, catalog=catalog, sources=sources, output=output)
    assert not output.exists()


@pytest.mark.parametrize("artifact,field,value", [
    ("model.safetensors", "size", 11),
    ("model.safetensors", "sha256", "b" * 64),
    ("normalization.json", "size", 101),
    ("normalization.json", "sha256", "c" * 64),
])
def test_merge_rejects_different_inference_artifacts(split_run, artifact, field, value):
    backend, catalog, tasks, contract, sources, output = split_run
    contract["model_files"]["normalization.json"] = {"size": 100, "sha256": "d" * 64}
    _node(sources[0], tasks[::2], contract, backend)
    contract["model_files"][artifact][field] = value
    _node(sources[1], tasks[1::2], contract, backend)
    with pytest.raises(ValueError, match="inference contracts differ"):
        entry.merge_split(backend=backend, catalog=catalog, sources=sources, output=output)
    assert not output.exists()


@pytest.mark.parametrize("digest,second_digest,second_task,accepted", [
    ("b" * 64, "b" * 64, "objectnav", True),
    ("b" * 64, "c" * 64, "objectnav", False),
    ("b" * 64, "b" * 64, "vln", False),
    (None, None, "objectnav", False),
    ("invalid", "invalid", "objectnav", False),
])
def test_merge_normalization_copies_require_same_task_and_content(
    split_run, digest, second_digest, second_task, accepted,
):
    backend, catalog, tasks, contract, sources, output = split_run
    contract.update(normalization_task="objectnav", normalization_path="/node-0/stats.json")
    if digest is not None:
        contract["normalization_sha256"] = digest
    _node(sources[0], tasks[::2], contract, backend)
    contract.update(normalization_task=second_task, normalization_path="/node-1/stats.json")
    if second_digest is not None:
        contract["normalization_sha256"] = second_digest
    _node(sources[1], tasks[1::2], contract, backend)
    if accepted:
        manifest = entry.merge_split(backend=backend, catalog=catalog, sources=sources, output=output)
        assert manifest["status"] == "complete"
        assert manifest["completed_total"] == 4
    else:
        with pytest.raises(ValueError, match="inference contracts differ"):
            entry.merge_split(backend=backend, catalog=catalog, sources=sources, output=output)
        assert not output.exists()


def test_merge_marks_invalid_ovon_data_as_execution_only(tmp_path: Path) -> None:
    backend = "ovon"
    catalog = _catalog(backend)
    catalog_path = tmp_path / "catalog.json"
    atomic_json(catalog_path, catalog)
    tasks = make_tasks(catalog, catalog["episodes"], backend)
    contract = {
        "backend": backend,
        "split": catalog["split"],
        "dataset_identity": catalog["dataset_identity"],
        "checkpoint": "/models/checkpoint",
    }
    sources = [
        _node(tmp_path / "node-0", tasks[::2], contract, backend),
        _node(tmp_path / "node-1", tasks[1::2], contract, backend),
    ]
    state = json.loads((sources[1] / "scheduler_state.json").read_text())
    task = next(iter(state["episodes"].values()))
    result_path = Path(task["lease"]["result_path"])
    row = json.loads(result_path.read_text())
    row["termination_kind"] = "invalid_benchmark_episode"
    row["termination_info"].update(
        {
            "reason": "invalid_benchmark_episode",
            "benchmark_valid": False,
            "benchmark_error": {
                "kind": "non_finite_native_metrics",
                "metrics": ["distance_to_goal", "spl", "soft_spl"],
            },
            "metrics": {
                "distance_to_goal": None,
                "success": 0.0,
                "spl": None,
                "soft_spl": None,
            },
        }
    )
    atomic_json(result_path, row)

    manifest = entry.merge_split(
        backend=backend,
        catalog=catalog_path,
        sources=sources,
        output=tmp_path / "merged",
    )

    assert manifest["status"] == "complete_with_invalid_benchmark_episodes"
    assert manifest["benchmark_valid"] is False
    assert manifest["invalid_benchmark_episode_count"] == 1
    assert not (tmp_path / f"merged/EVALUATION_COMPLETE_{catalog['split']}").exists()
    assert (tmp_path / f"merged/EVALUATION_EXECUTION_COMPLETE_{catalog['split']}").is_file()


@pytest.mark.parametrize("fault", ["missing", "overlap", "different_contract", "invalid_result"])
def test_merge_rejects_invalid_population_before_publication(tmp_path: Path, fault: str) -> None:
    backend = "ovon"
    catalog = _catalog(backend)
    catalog_path = tmp_path / "catalog.json"
    atomic_json(catalog_path, catalog)
    tasks = make_tasks(catalog, catalog["episodes"], backend)
    contract = {
        "backend": backend,
        "split": catalog["split"],
        "dataset_identity": catalog["dataset_identity"],
        "checkpoint": "/models/checkpoint",
    }
    second_tasks = tasks[1::2]
    if fault == "missing":
        second_tasks = second_tasks[:1]
    elif fault == "overlap":
        second_tasks = [tasks[0], *second_tasks]
    second_contract = copy.deepcopy(contract)
    if fault == "different_contract":
        second_contract["checkpoint"] = "/models/other"
    sources = [
        _node(tmp_path / "node-0", tasks[::2], contract, backend),
        _node(tmp_path / "node-1", second_tasks, second_contract, backend),
    ]
    if fault == "invalid_result":
        state = json.loads((sources[1] / "scheduler_state.json").read_text())
        row = next(iter(state["episodes"].values()))
        result = Path(row["lease"]["result_path"])
        payload = json.loads(result.read_text())
        payload["server_episode_end"] = None
        atomic_json(result, payload)

    with pytest.raises(ValueError):
        entry.merge_split(
            backend=backend,
            catalog=catalog_path,
            sources=sources,
            output=tmp_path / "merged",
        )
    assert not (tmp_path / "merged").exists()
