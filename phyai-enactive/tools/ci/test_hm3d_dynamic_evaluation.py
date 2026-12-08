"""HM3D scheduler contracts with native metadata and CPU process fixtures only."""

from __future__ import annotations

import gzip
import hashlib
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from enactive.runtime.simulator.base import SimulatorClientCapabilities

from enactive.evaluation.online import dynamic_evaluation as evaluation, hm3d_pool
from enactive.evaluation.online.episode_scheduler import EpisodeScheduler, SchedulerServer
from enactive.core.common.episode_scheduler_protocol import SchedulerClient, atomic_json
from enactive.evaluation.online.evaluation_catalog import native_catalog, select_catalog
from enactive.evaluation.online.hm3d_results import (
    merge_scheduled_hm3d_collection,
    merge_scheduled_hm3d_results,
    validate_hm3d,
    validate_hm3d_collection,
)

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = Path(__file__).parent / "fixtures/episode_scheduler_process.py"


def episode(index, scene="a"):
    # Episode IDs are deliberately shared across scenes.
    return dict(dataset_index=index, episode_id="0", scene_id=scene, object_category="chair")


def native_row(item):
    return dict(
        end_reason="model_stop",
        termination_kind="model_stop",
        wall_time_s=1,
        server_episode_end={"status": "success"},
        termination_info={
            **item,
            "schema": "hm3d_episode_result_v1",
            "native_complete": True,
            "metrics": {"success": 0, "spl": 0, "soft_spl": 0.5},
        },
    )


def catalog():
    return dict(
        backend="hm3d",
        split="val",
        dataset_identity="loaded-native-metadata",
        benchmark_seed=7,
        native_config={"habitat": {"environment": {"max_episode_steps": 1000}}},
        episodes=[episode(0), episode(1, "b"), episode(2, "c")],
    )


def collection_episode(index=0, scene="scene-a"):
    return {
        "dataset_index": index,
        "output_dataset_index": index,
        "episode_id": f"source-{index}",
        "source_episode_id": f"source-{index}",
        "source_scene": scene,
        "scene_path": scene,
        "scene_id": f"hm3d_v0.2/train/{scene}/{scene}.basis.glb",
        "object_category": "chair",
        "instruction": "Find a chair.",
        "selection_identity": "subset-sha",
    }


def collection_row(item, *, unavailable=False):
    return {
        "end_reason": "accepted_teacher_unavailable" if unavailable else "model_stop",
        "termination_kind": "accepted_teacher_unavailable" if unavailable else "model_stop",
        "wall_time_s": 1,
        "server_episode_end": {"status": "success", "ok": True},
        "termination_info": {
            "schema": "hm3d_collection_episode_result_v1",
            "native_complete": not unavailable,
            "reason": "accepted_teacher_unavailable" if unavailable else "model_stop",
            "dataset_index": item["dataset_index"],
            "scene_id": item["scene_id"],
            "source_scene": item["source_scene"],
            "episode_id": item["episode_id"],
            "selection_identity": item["selection_identity"],
            **({} if unavailable else {"metrics": {"success": 0, "spl": 0, "soft_spl": 0.5}}),
        },
    }


def write_collection_manifest(subset, rows):
    subset.mkdir(exist_ok=True)
    root = subset / "train.json.gz"
    config = subset / "hm3d_train_basis.scene_dataset_config.json"
    root.write_bytes(b"root fixture")
    config.write_bytes(b"config fixture")
    shards = []
    for scene in sorted({row["source_scene"] for row in rows}):
        path = subset / "content" / f"{scene}.json.gz"
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(("shard " + scene).encode())
        shards.append({
            "scene": scene,
            "file": f"content/{scene}.json.gz",
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        })
    manifest = {
        "schema": "hm3d_v2_train_subset_v1",
        "selection_identity": "subset-sha",
        "target": len(rows),
        "root_file": root.name,
        "root_sha256": hashlib.sha256(root.read_bytes()).hexdigest(),
        "scene_dataset_config": config.name,
        "scene_dataset_config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "shards": shards,
        "episodes": rows,
    }
    (subset / "manifest.json").write_text(json.dumps(manifest))
    return manifest


def test_hm3d_collection_catalog_comes_only_from_frozen_manifest(tmp_path):
    subset = tmp_path / "subset"
    rows = []
    for index, scene in enumerate(("scene-b", "scene-a")):
        item = collection_episode(index, scene)
        rows.append({key: item[key] for key in (
            "output_dataset_index", "source_episode_id", "source_scene", "scene_id",
            "object_category", "instruction",
        )})
    write_collection_manifest(subset, rows)
    loaded = evaluation.load_hm3d_subset_catalog(subset, benchmark_seed=17)
    assert loaded["split"] == "train" and loaded["benchmark_seed"] == 17
    assert loaded["selection_identity"] == "subset-sha"
    assert [row["dataset_index"] for row in loaded["episodes"]] == [0, 1]
    assert [row["scene_path"] for row in loaded["episodes"]] == ["scene-b", "scene-a"]


@pytest.mark.parametrize("filename", ["train.json.gz", "hm3d_train_basis.scene_dataset_config.json"])
def test_hm3d_collection_catalog_rejects_changed_subset_basis(tmp_path, filename):
    subset = tmp_path / "subset"
    item = collection_episode()
    row = {key: item[key] for key in (
        "output_dataset_index", "source_episode_id", "source_scene", "scene_id",
        "object_category", "instruction",
    )}
    write_collection_manifest(subset, [row])
    (subset / filename).write_bytes(b"changed after manifest")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        evaluation.load_hm3d_subset_catalog(subset, benchmark_seed=17)


def test_hm3d_collection_pool_passes_manifest_identity_and_journal_mode(tmp_path, monkeypatch):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    prompt = tmp_path / "prompt.py"
    prompt.write_text("CURRENT_VIEW_NAMES = ('front',)")
    profile = tmp_path / "camera.yaml"
    profile.write_text("camera: fixture\n")
    native_config = tmp_path / "native.yaml"
    native_config.write_text("habitat: {}\n")
    subset = tmp_path / "subset"
    item = collection_episode()
    manifest_row = {key: item[key] for key in (
        "output_dataset_index", "source_episode_id", "source_scene", "scene_id",
        "object_category", "instruction",
    )}
    write_collection_manifest(subset, [manifest_row])
    args = hm3d_pool.build_parser().parse_args([
        str(model), "--repo", str(ROOT), "--prompt", str(prompt), "--output", str(tmp_path / "out"),
        "--gpus", "0", "--hm3d-root", str(tmp_path / "data"), "--hm3d-python", sys.executable,
        "--hm3d-config", str(native_config), "--hm3d-profile", str(profile),
        "--hm3d-subset-root", str(subset), "--eval-split", "train", "--mode", "dagger",
        "--replay-teacher-mode", "hm3d_navmesh_objectnav_v1", "--target", "1",
    ])

    def capture(**kwargs):
        assert kwargs["persistence_mode"] == "journal"
        assert kwargs["validate_result"] is validate_hm3d_collection
        worker = next(spec for spec in kwargs["specs"] if spec.kind == "worker")
        assert worker.environment["HM3D_COLLECTION"] == "1"
        assert worker.environment["HM3D_SUBSET_ROOT"] == str(subset)
        assert worker.environment["HM3D_SELECTION_IDENTITY"] == "subset-sha"
        assert "HM3D_EPISODE_INDICES_FILE" not in worker.environment
        assert kwargs["tasks"][0]["payload"]["scene_path"] == "scene-a"
        return {"status": "complete"}, []

    monkeypatch.setattr(evaluation, "run_dynamic_pool", capture)
    assert hm3d_pool.run_pool(args)["status"] == "complete"


def test_collection_worker_builds_spec_from_lease_without_enumerating_backend(tmp_path, monkeypatch):
    item = collection_episode()
    task = {
        "key": "task",
        "payload": {**item, "backend": "hm3d", "collection": True},
        "seed": 11,
        "lease_id": "lease",
        "result_path": str(tmp_path / "attempt/result.json"),
    }

    class Scheduler:
        def __init__(self):
            self.claims = 0
            self.completed = []

        def claim(self, scene_path=None):
            self.claims += 1
            if self.claims == 1:
                assert scene_path is None
                return {"task": task}
            assert scene_path == item["source_scene"]
            return {"stop": True, "reason": "finished"}

        def start(self, _task): pass
        def session(self, _task, _identity): pass
        def complete(self, _task, row, *, validate_result): self.completed.append(row)
        def error(self, *_args, **_kwargs): pytest.fail("unexpected scheduler error")

    class Backend:
        capabilities = SimulatorClientCapabilities(scheduled_episode_evaluation=True)
        name = "hm3d"

        def is_done(self):
            return False
        def episodes(self):
            pytest.fail("HM3D collection must not enumerate backend episodes")

        def reset(self, spec):
            self.spec = spec

        def reset_episode_history(self): pass
        def get_observation(self):
            return {"assignment_id": "assignment", "env_id": "env", "episode_id": self.spec.episode_id}
        def close(self): pass

    policy = NS(debug_output_path="", end_episode=lambda **_kwargs: {"status": "success", "ok": True})
    backend = Backend()
    monkeypatch.setenv("ENACTIVE_DAGGER_COLLECT", "1")
    result = evaluation.run_scheduled_backend(
        backend,
        policy,
        tmp_path,
        Scheduler(),
        run_one_episode=lambda *_args, **_kwargs: collection_row(item, unavailable=True),
    )
    assert result == {"completed": 1, "scheduler_stop": "finished"}
    assert backend.spec.episode_id == item["source_episode_id"]
    assert backend.spec.extra["scheduler_seed"] == 11


def test_collection_validator_and_summary_keep_unavailable_attempt_separate(tmp_path, monkeypatch):
    completed_item = collection_episode(0, "scene-a")
    unavailable_item = collection_episode(1, "scene-b")
    completed_path = tmp_path / "completed.json"
    unavailable_path = tmp_path / "unavailable.json"
    atomic_json(completed_path, collection_row(completed_item))
    atomic_json(unavailable_path, collection_row(unavailable_item, unavailable=True))
    monkeypatch.setattr("enactive.data.dagger.replay.committed_episode_index", lambda _row: tmp_path / "records.jsonl")
    validate_hm3d_collection({"payload": completed_item}, completed_path)
    validate_hm3d_collection({"payload": unavailable_item}, unavailable_path)
    rows = merge_scheduled_hm3d_collection(
        [completed_path, unavailable_path],
        tmp_path,
        [completed_item, unavailable_item],
        scheduler_state={"status": "complete"},
    )
    assert len(rows["completed"]) == len(rows["unavailable"]) == 1
    summary = json.loads((tmp_path / "collection_summary.json").read_text())
    assert summary["complete"]
    assert summary["completed_native"] == 1
    assert summary["accepted_teacher_unavailable"] == 1
    assert len((tmp_path / "result.json").read_text().splitlines()) == 1


@pytest.fixture
def setup_pool(tmp_path, monkeypatch, reserve_tcp_port):
    monkeypatch.delenv("ENACTIVE_DAGGER_COLLECT", raising=False)
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    prompt = tmp_path / "prompt.py"
    prompt.write_text("CURRENT_VIEW_NAMES = ('front',)")
    profile = tmp_path / "camera.yaml"
    profile.write_text("camera: first\n")
    normalization = tmp_path / "normalization.json"
    normalization.write_text("{}")
    native_config = tmp_path / "native.yaml"
    native_config.write_text("habitat: {}\n")
    data = catalog()
    args = hm3d_pool.build_parser().parse_args(
        [
            str(model),
            "--repo",
            str(ROOT),
            "--prompt",
            str(prompt),
            "--output",
            str(tmp_path / "output"),
            "--gpus",
            "0",
            "--workers-per-gpu",
            "2",
            "--hm3d-root",
            str(tmp_path / "data"),
            "--hm3d-python",
            sys.executable,
            "--hm3d-config",
            str(native_config),
            "--hm3d-profile",
            str(profile),
            "--normalization-task",
            "objectnav",
            "--normalization-path",
            str(normalization),
        ]
    )
    args.base_port = reserve_tcp_port()
    monkeypatch.setattr(evaluation, "load_catalog", lambda *a, **k: data)
    return args, data


@pytest.mark.parametrize("crash", [None, "crash_after_publish", "crash_before_start"])
def test_hm3d_pool_publishes_recovers_and_resumes_without_duplicate_work(setup_pool, monkeypatch, crash, tmp_path):
    args, data = setup_pool
    args.episode_indices = [2, 0]  # The worker must load more than the former default prefix.
    make_tasks, make_specs, run_pool = evaluation.make_tasks, evaluation.process_specs, evaluation.run_dynamic_pool

    def tasks(*a, **k):
        result = make_tasks(*a, **k)
        for task in result:
            task["payload"]["row"] = native_row(task["payload"])
            if crash and task["payload"]["dataset_index"] == 2:
                task["payload"].update({crash: True, "once_file": str(tmp_path / "once")})
        return result

    def specs(*a, **k):
        result = make_specs(*a, **k)
        for spec in result:
            spec.command = [sys.executable, str(FIXTURE), spec.kind]
            if spec.kind == "server":
                spec.command += ["--port", str(spec.port)]
            spec.environment["PYTHONPATH"] = str(ROOT)
        return result

    def run(**k):
        assert k["validate_result"] is validate_hm3d
        for spec in k["specs"]:
            if spec.kind == "worker":
                assert json.loads(Path(spec.environment["HM3D_EPISODE_INDICES_FILE"]).read_text()) == [2, 0]
                assert spec.environment["HM3D_NUM_EPISODES"] == "2"
                assert spec.environment["HM3D_CONFIG"] == str(Path(args.hm3d_config))
        return run_pool(**k)

    monkeypatch.setattr(evaluation, "make_tasks", tasks)
    monkeypatch.setattr(evaluation, "process_specs", specs)
    monkeypatch.setattr(evaluation, "run_dynamic_pool", run)
    state = hm3d_pool.run_pool(args)
    assert state["status"] == "complete" and state["completed_total"] == 2
    assert {row["attempts"] for row in state["episodes"].values()} == {1}
    output = Path(args.output)
    summary = json.loads((output / "benchmark_summary.json").read_text())
    assert summary["complete"] and summary["completed"] == 2 and not summary["missing_episodes"]
    assert {(r["scene_id"], r["episode_id"]) for r in summary["completed_episodes"]} == {("a", "0"), ("c", "0")}
    original = (output / "result.json").read_bytes()
    resumed = hm3d_pool.run_pool(args)
    assert resumed["process_generations"] == state["process_generations"]
    assert (output / "result.json").read_bytes() == original
    assert all(r["status"] == "completed" for r in resumed["episodes"].values())


@pytest.mark.parametrize(
    "change",
    [
        "profile",
        "default_profile",
        "horizon",
        "budget",
        "prompt",
        "normalization",
        "normalization_task",
        "population",
        "native_content",
        "native_config",
        "seed",
        "execution_version",
    ],
)
def test_hm3d_resume_rejects_changed_effective_contract(setup_pool, monkeypatch, change):
    args, data = setup_pool
    if change == "default_profile":
        from enactive.runtime.simulator import hm3d

        monkeypatch.setattr(hm3d, "DEFAULT_PROFILE", Path(args.hm3d_profile))
        args.hm3d_profile = ""
    saved = []
    index_files = []

    def persist(**kwargs):
        ledger = EpisodeScheduler(kwargs["output"], kwargs["tasks"], kwargs["contract"], kwargs["validate_result"])
        saved.append(ledger.state["identity"])
        index_files.append(
            Path(next(s for s in kwargs["specs"] if s.kind == "worker").environment["HM3D_EPISODE_INDICES_FILE"])
        )
        ledger.close()
        raise RuntimeError("saved fixture contract")

    monkeypatch.setattr(evaluation, "run_dynamic_pool", persist)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="saved fixture"):
            hm3d_pool.run_pool(args)
    original_indices = index_files[0].read_bytes()
    contract = saved[0]["contract"]
    assert contract["camera_profile_sha256"] and contract["native_step_budget"] == 500
    assert contract["native_config_sha256"]
    assert contract["action_execute_horizon"] == 8
    assert contract["action_execution_version"] == "hm3d_path_tracking_sliding_h8_v3"
    if change in {"profile", "default_profile"}:
        Path(args.hm3d_profile).write_text("camera: changed\n")
    elif change == "horizon":
        args.action_execute_horizon = 4
    elif change == "budget":
        args.env_max_steps = 17
    elif change == "prompt":
        Path(args.prompt).write_text("CURRENT_VIEW_NAMES = ('front', 'rear')")
    elif change == "normalization":
        Path(args.normalization_path).write_text('{"changed": true}')
    elif change == "normalization_task":
        args.normalization_task = "vln"
    elif change == "native_config":
        Path(args.hm3d_config).write_text("habitat: {changed: true}\n")
    elif change == "seed":
        args.env_seed = 23
    elif change == "population":
        args.episode_indices = [2, 0]
    elif change == "execution_version":
        state_path = Path(args.output) / "scheduler_state.json"
        state = json.loads(state_path.read_text())
        state["identity"]["contract"]["action_execution_version"] = "hm3d_path_tracking_sliding_v2"
        state_path.write_text(json.dumps(state))
        assert evaluation.inference_contract(args, backend="hm3d")["action_execution_version"] == (
            "hm3d_path_tracking_sliding_h8_v3"
        )
    else:
        data["dataset_identity"] = "different-native-content"
    with pytest.raises(ValueError, match="resume contract/episode population mismatch"):
        hm3d_pool.run_pool(args)
    assert index_files[0].read_bytes() == original_indices


@pytest.mark.parametrize(
    "fault",
    [
        "wrong_scene",
        "wrong_index",
        "no_ack",
        "ack_error",
        "partial",
        "execution_error",
        "non_terminal",
        "nan",
        "missing_metric",
    ],
)
def test_hm3d_validator_rejects_incomplete_or_foreign_result(tmp_path, fault):
    item = episode(0)
    row = native_row(item)
    if fault == "wrong_scene":
        row["termination_info"]["scene_id"] = "other"
    elif fault == "wrong_index":
        row["termination_info"]["dataset_index"] = 4
    elif fault == "no_ack":
        row["server_episode_end"] = None
    elif fault == "ack_error":
        row["server_episode_end_error"] = "timeout"
    elif fault == "partial":
        row["termination_kind"] = "max_calls"
    elif fault == "execution_error":
        row["end_reason"] = "execution_error"
    elif fault == "non_terminal":
        row["termination_info"]["native_complete"] = False
    elif fault == "nan":
        row["termination_info"]["metrics"]["spl"] = float("nan")
    else:
        del row["termination_info"]["metrics"]["soft_spl"]
    path = tmp_path / "result.json"
    path.write_text(json.dumps(row))
    with pytest.raises((ValueError, KeyError)):
        validate_hm3d({"payload": item}, path)


def test_hm3d_publish_recovery_revalidates_pointer_and_native_ack(tmp_path):
    item = episode(0)
    task = evaluation.make_tasks(catalog(), [item], "hm3d")[0]
    scheduler = EpisodeScheduler(tmp_path, [task], {}, validate_hm3d)
    server = SchedulerServer(scheduler)
    scheduler.state["processes"]["worker:0"] = {"generation": 1, "closed": False}
    client = SchedulerClient(server.address, scheduler.token, "0", 1)
    try:
        lease = client.claim()["task"]
        client.start(lease)
        path = Path(lease["result_path"])
        row = native_row(item)
        row["server_episode_end"] = None
        with pytest.raises(RuntimeError, match="ACK"):
            client.complete(lease, row)
        assert json.loads(path.read_text())["server_episode_end"] is None
        assert not path.with_name("completion.json").exists()
        scheduler.recover_published("0", 1)
        assert not scheduler.result_paths()
        row["server_episode_end"] = {"status": "success"}
        client.complete(lease, row)
        client.complete(lease, row)  # Duplicate notification is idempotent.
        assert scheduler.result_paths() == [path]
    finally:
        server.close()
        scheduler.close()
    resumed = EpisodeScheduler(tmp_path, [task], {}, validate_hm3d)
    resumed.close()
    pointer = json.loads((path.parent / "completion.json").read_text())
    pointer["lease_id"] = "foreign"
    atomic_json(path.parent / "completion.json", pointer)
    with pytest.raises(ValueError, match="completion pointer"):
        EpisodeScheduler(tmp_path, [task], {}, validate_hm3d)


def state_episode(item, status, path=None, history=()):
    return {
        "task": {"payload": item},
        "status": status,
        "history": list(history),
        **({"lease": {"result_path": str(path)}} if path else {}),
    }


def test_hm3d_merge_reports_failed_attempts_and_keeps_them_out_of_coverage(tmp_path):
    items = [episode(i, str(i)) for i in range(5)]
    paths = []
    for index, item in enumerate(items[:4]):
        row = native_row(item)
        if index == 1:
            row["end_reason"] = "max_calls"
        if index == 2:
            row["server_episode_end"] = None
        if index == 3:
            row["end_reason"] = "execution_error"
        path = tmp_path / f"{index}.json"
        atomic_json(path, row)
        paths.append(path)
    state = {
        "status": "incomplete",
        "reason": "exhausted attempts",
        "episodes": {
            str(i): state_episode(
                item,
                "completed" if i == 0 else "exhausted",
                paths[i] if i < 4 else None,
                [{"lease": {"result_path": str(paths[i])}, "error": "attempt failed"}] if 0 < i < 4 else [],
            )
            for i, item in enumerate(items)
        },
    }
    rows = merge_scheduled_hm3d_results(paths[:1], tmp_path, items, scheduler_state=state)
    summary = json.loads((tmp_path / "benchmark_summary.json").read_text())
    assert len(rows) == 1 and not summary["complete"]
    assert len(summary["partial"]) == len(summary["protocol_failures"]) == len(summary["errors"]) == 1
    assert summary["native_finished_protocol_failed"] == 1
    assert summary["missing_dataset_indices"] == [1, 2, 3, 4]
    assert [r["scene_id"] for r in summary["missing_episodes"]] == ["1", "2", "3", "4"]
    # A successful retry replaces no prior artifact; its old failure remains diagnostic.
    for i in range(1, 5):
        path = tmp_path / f"retry-{i}.json"
        atomic_json(path, native_row(items[i]))
        state["episodes"][str(i)]["status"] = "completed"
        state["episodes"][str(i)]["lease"] = {"result_path": str(path)}
    state["status"] = "complete"
    completed_paths = [Path(e["lease"]["result_path"]) for e in state["episodes"].values()]
    merge_scheduled_hm3d_results(completed_paths, tmp_path, items, scheduler_state=state)
    summary = json.loads((tmp_path / "benchmark_summary.json").read_text())
    assert summary["complete"] and summary["completed"] == 5
    assert summary["partial"][0]["recovered"] and summary["protocol_failures"][0]["recovered"]
    assert not summary["missing_episodes"]


@pytest.mark.parametrize("status", ["cancelled", "incomplete"])
def test_hm3d_merge_cannot_hide_shutdown_failure(tmp_path, status):
    item = episode(0)
    path = tmp_path / "completed.json"
    atomic_json(path, native_row(item))
    state = {
        "status": status,
        "reason": "shutdown failure",
        "cleanup_errors": ["owned cleanup failed"],
        "episodes": {"one": state_episode(item, "completed", path)},
    }
    merge_scheduled_hm3d_results([path], tmp_path, [item], scheduler_state=state)
    summary = json.loads((tmp_path / "benchmark_summary.json").read_text())
    assert not summary["complete"] and summary["completed"] == 1
    assert summary["cleanup_errors"] == ["owned cleanup failed"]
    merge_scheduled_hm3d_results([path, path], tmp_path, [item], scheduler_state={**state, "status": "complete"})
    summary = json.loads((tmp_path / "benchmark_summary.json").read_text())
    assert not summary["complete"] and summary["completed"] == 1 and summary["duplicates"][0]["scene_id"] == "a"


def test_hm3d_catalog_uses_loaded_content_identity_and_explicit_root(tmp_path, monkeypatch):
    config = NS(
        habitat=NS(dataset=NS(type="ObjectNav-v1", split="", data_path="", scenes_dir=""), simulator=NS(seed=7))
    )
    episodes = [NS(episode_id="0", scene_id="a", object_category="chair")]
    content = {"episodes": [{"episode_id": "0", "goal": 1}]}
    dataset = NS(episodes=episodes, to_json=lambda: json.dumps(content))

    def make_dataset(kind, config):
        assert kind == "ObjectNav-v1"
        assert config.data_path == str(tmp_path / "{split}/{split}.json.gz")
        assert config.scenes_dir == str(tmp_path)
        return dataset

    def get_config(path, overrides):
        assert overrides == [f"hydra.searchpath=[file://{ROOT / 'benchmarks/HM3D-ObjectNav/configs'}]"]
        return config

    for name, module in {
        "habitat": NS(config=NS(read_write=lambda _: nullcontext()), get_config=get_config),
        "habitat.datasets": NS(make_dataset=make_dataset),
        "omegaconf": NS(OmegaConf=NS(to_container=lambda *a, **k: {})),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    (tmp_path / "val").mkdir()
    with gzip.open(tmp_path / "val/val.json.gz", "wt") as stream:
        json.dump({"episodes": []}, stream)
    first = native_catalog(
        "hm3d", str(ROOT / "benchmarks/HM3D-ObjectNav/configs/benchmark/nav/objectnav/official.yaml"), "val", tmp_path
    )
    content["episodes"][0]["goal"] = 2
    second = native_catalog(
        "hm3d", str(ROOT / "benchmarks/HM3D-ObjectNav/configs/benchmark/nav/objectnav/official.yaml"), "val", tmp_path
    )
    assert first["dataset_identity"] != second["dataset_identity"]
    assert first["episodes"][0]["scene_id"] == "a"
    assert select_catalog([episode(0), episode(1, "b")], backend="hm3d", indices=[1, 0])[0]["scene_id"] == "b"
    with pytest.raises(ValueError, match="indices"):
        select_catalog([episode(0)], backend="hm3d", indices=[1])
