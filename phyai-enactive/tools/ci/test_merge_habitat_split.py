"""Distributed Habitat merges consume completed leases from the full catalog."""

import copy
import json
import shutil
import sys
from pathlib import Path

import pytest

from enactive.evaluation.online.dynamic_evaluation import make_tasks
from enactive.core.common.episode_scheduler_protocol import SCHEMA, atomic_json, stable_digest
from enactive.evaluation.online.habitat_ndtw import PROTOCOL, SCALE_M
from scripts.entrypoints.eval import merge_habitat_split as entry


def _catalog():
    return {
        "backend": "habitat", "split": "val_unseen", "dataset_identity": "fixture-dataset",
        "benchmark_seed": 7, "native_config": {"habitat": {"seed": 7}},
        "episodes": [
            {"dataset_index": index, "scene_id": scene, "scene_path": f"data/{scene}/{scene}.glb",
             "episode_id": episode}
            for index, (scene, episode) in enumerate((("scene-a", "7"), ("scene-b", "7"), ("scene-b", "8")))
        ],
    }


def _native_row(task):
    return {
        "scene_id": task["payload"]["scene_id"], "episode_id": task["payload"]["episode_id"],
        "termination_kind": "budget_exhausted", "success": 0, "spl": 0, "os": 0,
        "ne": 5, "min_distance": 4, "path_length": 3, "shortest_path_length": 6,
        "stopped": False, "success_distance": 3,
        **({"ndtw_contract": task["payload"]["ndtw_contract"], "ndtw": 0.75}
           if "ndtw_contract" in task["payload"] else {}),
    }


def _node(path, tasks, contract):
    state = {
        "schema": SCHEMA, "run_id": path.name, "status": "complete",
        "identity": {"contract": copy.deepcopy(contract), "tasks": copy.deepcopy(tasks)},
        "episodes": {},
    }
    for index, task in enumerate(tasks):
        lease_id = f"lease-{index}"
        result_path = path / "attempts" / stable_digest(task["key"])[:20] / lease_id / "result.json"
        lease = {**task, "run_id": state["run_id"], "worker": "0", "generation": 1,
                 "lease_id": lease_id, "result_path": str(result_path)}
        state["episodes"][task["key"]] = {
            "task": copy.deepcopy(task), "status": "completed", "attempts": 1,
            "history": [], "lease": lease,
        }
        atomic_json(result_path, _native_row(task))
        atomic_json(result_path.parent / "completion.json", {
            "schema": SCHEMA, "key": task["key"], "lease_id": lease_id, "result_path": str(result_path),
        })
    atomic_json(path / "scheduler_state.json", state)
    atomic_json(path / "run_manifest.json", {**state, "completed_total": len(tasks),
                                             "requested_episode_count": len(tasks)})
    return path


@pytest.fixture
def split_run(tmp_path):
    catalog = _catalog()
    catalog_path = tmp_path / "native_catalog.json"
    atomic_json(catalog_path, catalog)
    tasks = make_tasks(catalog, catalog["episodes"], "habitat")
    contract = {
        "backend": "habitat", "split": catalog["split"], "dataset_identity": catalog["dataset_identity"],
        "native_config_digest": stable_digest(catalog["native_config"]), "success_distance": 3,
        "checkpoint": "/models/same-checkpoint",
        "model_files": {"model.safetensors": {"size": 100, "mtime_ns": 200, "sha256": "a" * 64}},
        "prompt_sha256": "same-prompt",
    }
    sources = [_node(tmp_path / "node-a", tasks[:2], contract),
               _node(tmp_path / "node-b", tasks[2:], contract)]
    return catalog_path, tasks, contract, sources, tmp_path / "merged"


@pytest.mark.parametrize("copied", [False, True])
@pytest.mark.parametrize("precreated", [False, True])
def test_merge_uses_current_committed_leaves_and_preserves_scene_identity(split_run, copied, precreated):
    catalog_path, tasks, contract, sources, output = split_run
    if precreated:
        output.mkdir()
    for source in sources:
        # Neither aggregate files nor abandoned attempts have commit authority.
        atomic_json(source / "result.json", {"not": "a native result"})
        atomic_json(source / "attempts" / "uncommitted" / "result.json", _native_row(tasks[0]))
        atomic_json(source / "attempts" / stable_digest(tasks[0]["key"])[:20] / "old-lease" / "result.json",
                    {"not": "a valid old result"})
    if copied:
        copies = []
        for source in sources:
            copied_source = source.with_name(source.name + "-copy")
            shutil.copytree(source, copied_source)
            source.rename(source.with_name(source.name + "-unavailable"))
            copies.append(copied_source)
        sources = copies

    manifest = entry.merge_split(catalog=catalog_path, sources=sources, output=output)
    assert manifest["status"] == "complete"
    assert manifest["contract"] == contract
    assert manifest["completed_total"] == manifest["requested_total"] == 3
    rows = [json.loads(line) for line in (output / "result.json").read_text().splitlines()]
    assert {(row["scene_id"], row["episode_id"]) for row in rows} == {
        (task["payload"]["scene_id"], task["payload"]["episode_id"]) for task in tasks
    }
    assert len(rows) == 3
    assert json.loads((output / "coverage.json").read_text()) == {
        "expected": 3, "completed": 3, "missing": [], "unexpected": [],
    }
    assert (output / "EVALUATION_COMPLETE_val_unseen").is_file()


def _edit_documents(source, change, names=("scheduler_state.json", "run_manifest.json")):
    for name in names:
        path = source / name
        value = json.loads(path.read_text())
        change(value)
        atomic_json(path, value)


@pytest.mark.parametrize("mismatch", [None, "run", "result"])
def test_split_merge_binds_ndtw_ground_truth(tmp_path, mismatch):
    catalog = _catalog()
    ndtw = {"protocol": PROTOCOL, "scale_m": SCALE_M, "gt_sha256": "a" * 64}
    catalog["ndtw_contract"] = ndtw
    catalog_path = tmp_path / "catalog.json"
    atomic_json(catalog_path, catalog)
    tasks = make_tasks(catalog, catalog["episodes"], "habitat")
    contract = {
        "backend": "habitat", "split": catalog["split"], "dataset_identity": catalog["dataset_identity"],
        "native_config_digest": stable_digest(catalog["native_config"]), "success_distance": 3,
        "ndtw_contract": ndtw,
    }
    other = {**ndtw, "gt_sha256": "b" * 64}
    first = _node(tmp_path / "node-a", tasks[:2], contract)
    second = _node(tmp_path / "node-b", tasks[2:], {**contract, "ndtw_contract": other} if mismatch == "run" else contract)
    if mismatch == "result":
        result, = second.glob("attempts/*/*/result.json")
        atomic_json(result, {**json.loads(result.read_text()), "ndtw_contract": other})
    output = tmp_path / "merged"

    if mismatch:
        with pytest.raises(ValueError, match="contract"):
            entry.merge_split(catalog=catalog_path, sources=[first, second], output=output)
        assert not (output / "result.json").exists()
        return

    entry.merge_split(catalog=catalog_path, sources=[first, second], output=output)
    summary = json.loads((output / "metrics_summary.json").read_text())
    assert (summary["ndtw"], summary["ndtw_valid_count"], summary["ndtw_contract"]) == (0.75, 3, ndtw)


def test_merge_accepts_nodes_that_copied_the_checkpoint_at_different_times(split_run):
    catalog_path, _, _, sources, output = split_run

    def change(value):
        value["identity"]["contract"]["model_files"]["model.safetensors"]["mtime_ns"] = 999

    _edit_documents(sources[1], change)
    manifest = entry.merge_split(catalog=catalog_path, sources=sources, output=output)
    assert manifest["status"] == "complete"
    assert manifest["completed_total"] == manifest["requested_total"] == 3


@pytest.mark.parametrize("legacy_digest", [None, "", "not-a-sha256", "x" * 64])
def test_legacy_metadata_does_not_hide_same_size_checkpoint_changes(split_run, legacy_digest):
    catalog_path, _, _, sources, output = split_run

    def legacy(value):
        info = value["identity"]["contract"]["model_files"]["model.safetensors"]
        info.pop("sha256")
        if legacy_digest is not None:
            info["sha256"] = legacy_digest

    for source in sources:
        _edit_documents(source, legacy)
    _edit_documents(sources[1], lambda value: value["identity"]["contract"]["model_files"]
                    ["model.safetensors"].update(mtime_ns=999))
    with pytest.raises(ValueError, match="without SHA-256"):
        entry.merge_split(catalog=catalog_path, sources=sources, output=output)
    assert not output.exists()


@pytest.mark.parametrize("fault", [
    "overlap", "equal_count_replacement", "missing_node", "duplicate_catalog", "empty_catalog",
    "checkpoint_path", "model_size", "model_digest", "prompt_digest", "runtime_digest",
    "catalog_backend", "catalog_split", "catalog_dataset", "catalog_config",
    "ledger_incomplete", "manifest_incomplete", "schema", "run_id", "manifest_identity",
    "episode_keys", "task_payload", "row_incomplete", "missing_ledger", "completion_pointer",
    "native_terminal", "native_nonfinite", "native_threshold", "cleanup_errors",
])
def test_invalid_node_or_population_never_publishes_completion(split_run, fault):
    catalog_path, tasks, contract, sources, output = split_run
    source = sources[1]
    if fault in {"overlap", "equal_count_replacement"}:
        other = copy.deepcopy(tasks[0])
        if fault == "equal_count_replacement":
            catalog = json.loads(catalog_path.read_text())
            episode = {**catalog["episodes"][2], "episode_id": "unexpected"}
            other = make_tasks(catalog, [episode], "habitat")[0]
        node_tasks = [other, tasks[2]] if fault == "overlap" else [other]
        sources[1] = _node(source.with_name("replacement-node"), node_tasks, contract)
    elif fault == "missing_node":
        sources = sources[:1]
    elif fault in {"duplicate_catalog", "empty_catalog"} or fault.startswith("catalog_"):
        catalog = json.loads(catalog_path.read_text())
        if fault == "duplicate_catalog":
            catalog["episodes"].append(catalog["episodes"][0])
        elif fault == "empty_catalog":
            catalog["episodes"] = []
        elif fault == "catalog_config":
            catalog["native_config"]["habitat"]["seed"] += 1
        else:
            key = {"catalog_backend": "backend", "catalog_split": "split", "catalog_dataset": "dataset_identity"}[fault]
            catalog[key] = "different"
        atomic_json(catalog_path, catalog)
    elif fault == "missing_ledger":
        (source / "scheduler_state.json").unlink()
    elif fault in {"completion_pointer", "native_terminal", "native_nonfinite", "native_threshold"}:
        state = json.loads((source / "scheduler_state.json").read_text())
        result_path = Path(next(iter(state["episodes"].values()))["lease"]["result_path"])
        if fault == "completion_pointer":
            path = result_path.parent / "completion.json"
            value = json.loads(path.read_text())
            value["lease_id"] = "old-lease"
        else:
            path = result_path
            value = json.loads(path.read_text())
            key, changed = {"native_terminal": ("termination_kind", "execution_error"),
                            "native_nonfinite": ("ne", float("nan")),
                            "native_threshold": ("success_distance", 1)}[fault]
            value[key] = changed
        path.write_text(json.dumps(value) + "\n")
    else:
        def change(value):
            row = next(iter(value["episodes"].values()))
            if fault == "checkpoint_path":
                value["identity"]["contract"]["checkpoint"] = "/models/another-location"
            elif fault == "model_size":
                value["identity"]["contract"]["model_files"]["model.safetensors"]["size"] += 1
            elif fault == "model_digest":
                value["identity"]["contract"]["model_files"]["model.safetensors"]["sha256"] = "b" * 64
            elif fault in {"prompt_digest", "runtime_digest"}:
                key = "prompt_sha256" if fault == "prompt_digest" else "inference_runtime_sha256"
                value["identity"]["contract"][key] = "different"
            elif fault in {"ledger_incomplete", "manifest_incomplete"}:
                value["status"] = "incomplete"
            elif fault == "cleanup_errors":
                value["cleanup_errors"] = ["worker did not stop"]
            elif fault == "schema":
                value["schema"] = "static-format"
            elif fault == "run_id":
                value["run_id"] = "another-run"
            elif fault == "manifest_identity":
                value["identity"]["tasks"][0]["seed"] += 1
            elif fault == "episode_keys":
                value["episodes"].clear()
            elif fault == "task_payload":
                row["task"]["seed"] += 1
            elif fault == "row_incomplete":
                row["status"] = "exhausted"
        names = {"ledger_incomplete": ("scheduler_state.json",),
                 "manifest_incomplete": ("run_manifest.json",),
                 "run_id": ("run_manifest.json",),
                 "manifest_identity": ("run_manifest.json",)}.get(fault, ("scheduler_state.json", "run_manifest.json"))
        _edit_documents(source, change, names)

    with pytest.raises((ValueError, OSError)):
        entry.merge_split(catalog=catalog_path, sources=sources, output=output)
    assert not output.exists()


@pytest.mark.parametrize("destination", ["source", "lease", "parent"])
def test_merge_refuses_to_overwrite_a_source(split_run, destination):
    catalog, _, _, sources, _ = split_run
    manifest_path = sources[0] / "run_manifest.json"
    state = json.loads(manifest_path.read_text())
    result_path = Path(next(iter(state["episodes"].values()))["lease"]["result_path"])
    before = {path: path.read_bytes() for path in (manifest_path, result_path)}
    output = {"source": sources[0], "lease": result_path.parent, "parent": sources[0].parent}[destination]
    with pytest.raises(ValueError, match="output"):
        entry.merge_split(catalog=catalog, sources=sources, output=output)
    assert {path: path.read_bytes() for path in before} == before


def test_merge_refuses_nonempty_output_and_preserves_prior_completion(split_run):
    catalog, _, _, sources, output = split_run
    entry.merge_split(catalog=catalog, sources=sources, output=output)
    before = {path: path.read_bytes() for path in output.iterdir()}
    with pytest.raises(ValueError, match="new or empty"):
        entry.merge_split(catalog=catalog, sources=sources, output=output)
    assert {path: path.read_bytes() for path in output.iterdir()} == before


def test_cli_requires_catalog_and_publishes_verified_split(split_run, monkeypatch):
    catalog, _, _, sources, output = split_run
    monkeypatch.setattr(sys, "argv", [
        "merge_habitat_split", "--output", str(output), "--expected", "3",
        "--split", "val_unseen", "--source", str(sources[0]),
    ])
    with pytest.raises(SystemExit) as error:
        entry.main()
    assert error.value.code == 2
    assert not output.exists()
    monkeypatch.setattr(sys, "argv", [
        "merge_habitat_split", "--output", str(output), "--catalog", str(catalog),
        "--source", str(sources[0]), "--source", str(sources[1]),
    ])
    assert entry.main() == 0
    assert json.loads((output / "run_manifest.json").read_text())["completed_total"] == 3
