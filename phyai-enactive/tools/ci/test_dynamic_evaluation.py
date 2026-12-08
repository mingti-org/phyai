from __future__ import annotations

import contextlib
import importlib.util
import json
import signal
import socket
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from enactive.evaluation.online import dynamic_evaluation as evaluation
from enactive.evaluation.online import evtbench_pool, habitat_pool
from enactive.evaluation.online.dynamic_pool import PoolSupervisor, ProcessSpec
from enactive.evaluation.online.episode_scheduler import EpisodeScheduler, SchedulerServer
from enactive.core.common.episode_scheduler_protocol import atomic_json
from enactive.evaluation.online.evaluation_catalog import select_catalog
from enactive.evaluation.online.worker_resources import stop_owned_group
from enactive.runtime.simulator.base import EpisodeSpec, SimulatorClientCapabilities


ROOT = Path(__file__).resolve().parents[2]
FIXTURE = Path(__file__).parent / "fixtures/episode_scheduler_process.py"


def episode(index, scene="scene"):
    return {"dataset_index": index, "episode_id": str(index), "scene_id": scene,
            "scene_path": f"data/{scene}/{scene}.glb"}


def native_row(backend, item):
    if backend == "evtbench":
        return {"episode_id": f"stt_{item['dataset_index']:06d}", "end_reason": "Lost", "termination_kind": "Lost",
                "termination_info": {"dataset_index": item["dataset_index"], "split": "stt",
                    "scene_id": item["scene_path"], "official_episode_id": item["episode_id"],
                    "success": False, "following_step": 2, "total_step": 5, "collision": 0}}
    return {"scene_id": item["scene_id"], "episode_id": item["episode_id"], "success": 0,
            "spl": 0, "os": 0, "ne": 5, "min_distance": 4, "path_length": 3,
            "shortest_path_length": 6, "stopped": True, "success_distance": 3,
            "termination_kind": "model_stop"}


def catalog(backend):
    return {"backend": backend, "split": "val" if backend == "evtbench" else "val_unseen",
            "dataset_identity": "fixture-metadata", "native_config": {}, "benchmark_seed": 7,
            "episodes": [episode(0), episode(1), episode(2, "other")]}


def test_cancelled_pool_reaps_bootstrap_before_registration(tmp_path, monkeypatch):
    output = tmp_path / "pool"
    marker = output / "processes/server_0/1/process.json"
    command_started = tmp_path / "native-command-started"
    command = [sys.executable, "-c", "from pathlib import Path; import sys; Path(sys.argv[1]).touch()",
               str(command_started)]
    spec = ProcessSpec("server:0", "server", 0, command, ROOT, {"PYTHONPATH": str(ROOT)})
    scheduler = EpisodeScheduler(output, [{"key": "fixture"}], {}, lambda *_: None)
    pool = PoolSupervisor(scheduler, [spec])
    spawned = []
    is_file = Path.is_file

    def cancel_during_registration(path):
        if path == marker and not spawned and spec.key in pool.processes:
            spawned.append(pool.processes[spec.key])
            signal.raise_signal(signal.SIGTERM)
        return is_file(path)

    monkeypatch.setattr(Path, "is_file", cancel_during_registration)
    try:
        with pytest.raises(KeyboardInterrupt, match=f"signal {signal.SIGTERM}"):
            pool.run()
        assert spawned[0].returncode is not None
        assert not pool.processes and not pool.logs
        assert not marker.with_name("permit.json").exists()
        assert not command_started.exists()
        state = json.loads(scheduler.path.read_bytes())
        assert state["status"] == "cancelled"
        assert state["processes"][spec.key]["closed"]
        assert state["cleanup_errors"] == []
    finally:
        for process in spawned:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)
        for log in pool.logs.values():
            log.close()
        scheduler.close()


@pytest.mark.parametrize("backend", ["evtbench", "habitat"])
@pytest.mark.parametrize("restart,collection", [
    (restart, collection) for restart in ("fresh", "owned_listener", "foreign_listener")
    for collection in (False, True)
] + [("partial_attempt", True), ("existing_eval", False)])
def test_formal_pool_routes_to_shared_scheduler_and_native_final_summary(
    tmp_path, monkeypatch, backend, restart, collection, reserve_tcp_port,
):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    prompt = tmp_path / "prompt.py"
    prompt.write_text("prompt = 'fixture'")
    pool = evtbench_pool if backend == "evtbench" else habitat_pool
    argv = [str(model), "--repo", str(ROOT), "--prompt", str(prompt), "--output", str(tmp_path / "output"),
            "--gpus", "0", "--workers-per-gpu", "2"]
    if backend == "evtbench":
        argv += ["--suite", "stt", "--evtbench-root", str(tmp_path / "native"), "--evtbench-python", sys.executable]
    else:
        argv += ["--habitat-python", sys.executable, "--success-distance", "3"]
    args = pool.build_parser().parse_args(argv)
    args.base_port = reserve_tcp_port()
    args.episode_ids = []
    monkeypatch.delenv("ENACTIVE_DAGGER_COLLECT", raising=False)
    data = catalog(backend)
    if collection:
        monkeypatch.setenv("ENACTIVE_DAGGER_COLLECT", "1")
        data["split"] = "train"
        if backend == "habitat":
            args.mode = "eval" if restart == "fresh" else "dagger"
            args.eval_split = "train"
        else:
            args.dataset_split = "train"
    monkeypatch.setattr(evaluation, "load_catalog", lambda *_a, **_k: data)
    make_tasks = evaluation.make_tasks
    def fixture_tasks(*args, **kwargs):
        tasks = make_tasks(*args, **kwargs)
        for task in tasks:
            task["payload"]["row"] = native_row(backend, task["payload"])
            if restart == "partial_attempt" and task["payload"]["dataset_index"] == 0:
                task["payload"].update(crash_after_records=True, once_file=str(tmp_path / "crashed"))
        return tasks
    monkeypatch.setattr(evaluation, "make_tasks", fixture_tasks)
    make_specs = evaluation.process_specs
    def fixture_specs(*args, **kwargs):
        specs = make_specs(*args, **kwargs)
        for spec in specs:
            spec.command = [sys.executable, str(FIXTURE), spec.kind]
            if spec.kind == "server":
                if collection:
                    assert spec.environment["ENACTIVE_DAGGER_DIR"] == "dagger_samples"
                spec.command += ["--port", str(spec.port)]
            spec.environment["PYTHONPATH"] = str(ROOT)
        return specs
    monkeypatch.setattr(evaluation, "process_specs", fixture_specs)
    run_dynamic_pool = evaluation.run_dynamic_pool
    def checked_pool(**kwargs):
        expected = "journal" if collection and backend == "habitat" else "snapshot"
        assert kwargs["persistence_mode"] == expected
        return run_dynamic_pool(**kwargs)
    monkeypatch.setattr(evaluation, "run_dynamic_pool", checked_pool)
    old = None
    existing_run_id = None
    try:
        if restart == "existing_eval":
            def persist_existing_eval(**kwargs):
                nonlocal existing_run_id
                ledger = EpisodeScheduler(kwargs["output"], kwargs["tasks"],
                                          kwargs["contract"], kwargs["validate_result"])
                existing_run_id = ledger.state["run_id"]
                ledger.close()
                raise RuntimeError("fixture existing evaluation saved")
            with monkeypatch.context() as first:
                first.setattr(evaluation, "run_dynamic_pool", persist_existing_eval)
                with pytest.raises(RuntimeError, match="fixture existing evaluation saved"):
                    pool.run_pool(args)
        elif restart == "owned_listener":
            def lose_coordinator(**kwargs):
                nonlocal old
                ledger = EpisodeScheduler(kwargs["output"], kwargs["tasks"], kwargs["contract"], kwargs["validate_result"])
                old = PoolSupervisor(ledger, kwargs["specs"])
                server = next(spec for spec in kwargs["specs"] if spec.kind == "server")
                old._spawn(server)
                deadline = time.monotonic() + 5
                while server.key not in old.ready and time.monotonic() < deadline:
                    old._inspect()
                    time.sleep(.01)
                assert server.key in old.ready
                old.server.close()
                ledger.close()  # The process and its persisted ownership survive the coordinator.
                raise RuntimeError("fixture coordinator lost")
            with monkeypatch.context() as first:
                first.setattr(evaluation, "run_dynamic_pool", lose_coordinator)
                with pytest.raises(RuntimeError, match="fixture coordinator lost"):
                    pool.run_pool(args)
        elif restart == "foreign_listener":
            with socket.socket() as foreign:
                foreign.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                foreign.bind(("127.0.0.1", args.base_port))
                foreign.listen()
                with pytest.raises(RuntimeError, match="Port .* is unavailable"):
                    pool.run_pool(args)
                with socket.create_connection(("127.0.0.1", args.base_port), timeout=1):
                    pass
                state = json.loads((Path(args.output) / "scheduler_state.json").read_text())
                assert state["status"] == "incomplete" and not state["processes"]
            return
        manifest = pool.run_pool(args)
    finally:
        if old is not None:
            for key, process in old.processes.items():
                stop_owned_group(old.scheduler.state["processes"][key]["identity"], process=process, grace=.2)
            for log in old.logs.values():
                log.close()
            old.scheduler.close()
    assert manifest["status"] == "complete"
    assert manifest["completed_total"] == 3
    if restart == "existing_eval":
        assert manifest["run_id"] == existing_run_id
    contract = manifest["identity"]["contract"]
    assert contract["scheduler_rng"] == ("episode_sha256_reset_v2" if collection else "episode_sha256_v1")
    assert contract["normalization_task"] is None
    assert contract["normalization_path"] is None
    assert contract["normalization_sha256"] is None
    if collection:
        assert manifest["dagger_merge"]["kept"] == 3
        assert (Path(args.output) / "dagger_samples" / "all_samples.jsonl").is_file()
        assert all(row["task"]["payload"]["collection"] for row in manifest["episodes"].values())
    attempts = sorted(row["attempts"] for row in manifest["episodes"].values())
    assert attempts == ([1, 1, 2] if restart == "partial_attempt" else [1, 1, 1])
    if restart == "partial_attempt":
        from enactive.data.dagger.record_io import iter_records
        index = Path(args.output) / "dagger_samples" / "all_samples.jsonl"
        assert {row["failure_type"] for row in iter_records(index)} == {"committed"}
        assert len(list(Path(args.output).glob("attempts/*/*/dagger_samples/all_samples.jsonl"))) == 4
        original = index.read_bytes()
        resumed = pool.run_pool(args)
        assert resumed["process_generations"] == manifest["process_generations"]
        assert sorted(row["attempts"] for row in resumed["episodes"].values()) == attempts
        assert index.read_bytes() == original
        monkeypatch.setenv("ENACTIVE_DAGGER_MAX_ORACLE_STEPS", "17")
        with pytest.raises(ValueError, match="contract"):
            pool.run_pool(args)
    assert manifest["process_generations"]["server:0"] == (2 if restart == "owned_listener" else 1)
    summary = json.loads((Path(args.output) / "summary.json").read_text())
    assert summary["success_rate" if backend == "evtbench" else "sucs_all"] == 0
    if backend == "evtbench":
        assert summary["missing_dataset_indices"] == []
    else:
        assert json.loads((Path(args.output) / "coverage.json").read_text())["missing"] == []


@pytest.mark.parametrize("backend", ["evtbench", "habitat"])
def test_adapter_rejects_wrong_identity_and_non_finite_native_results(tmp_path, backend):
    item = episode(0)
    task = evaluation.make_tasks(catalog(backend), [item], backend, "stt")[0]
    row = native_row(backend, item)
    path = tmp_path / "result.json"
    atomic_json(path, row)
    validate = evaluation.validate_evtbench if backend == "evtbench" else evaluation.validate_habitat
    validate(task, path)
    if backend == "evtbench":
        row["termination_info"]["official_episode_id"] = "wrong"
    else:
        row["episode_id"] = "wrong"
    atomic_json(path, row)
    with pytest.raises(ValueError, match="identity"):
        validate(task, path)
    row = native_row(backend, item)
    if backend == "evtbench":
        row["termination_info"]["following_step"] = float("nan")
    else:
        row["ne"] = float("nan")
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="finite"):
        validate(task, path)


def test_scheduled_habitat_result_preserves_unicode_and_requires_one_jsonl_record(tmp_path):
    item = episode(0)
    task = evaluation.make_tasks(catalog("habitat"), [item], "habitat")[0]
    row = {**native_row("habitat", item), "episode_instruction": "观察四周\u2028向前走"}
    path = tmp_path / "result.json"
    atomic_json(path, row)

    evaluation.validate_habitat(task, path)

    payload = path.read_bytes()
    path.write_bytes(payload + payload)
    with pytest.raises(ValueError):
        evaluation.validate_habitat(task, path)

    path.write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
    with pytest.raises(ValueError):
        evaluation.validate_habitat(task, path)


def test_catalog_selection_owns_global_population_and_does_not_drop_scene_identity():
    items = [episode(0, "b"), episode(0, "a"), episode(1, "a")]
    chosen = select_catalog(items, backend="habitat", ids=["0"])
    assert [(item["scene_id"], item["episode_id"]) for item in chosen] == [("a", "0"), ("b", "0")]
    with pytest.raises(ValueError, match="absent"):
        select_catalog(items, backend="habitat", ids=["unknown"])
    with pytest.raises(ValueError, match="indices"):
        select_catalog(items, backend="evtbench", indices=[0, 0])
    with pytest.raises(ValueError, match="target"):
        select_catalog(items, backend="evtbench", target=4)


def test_habitat_cli_does_not_count_bare_ids_as_unique_global_episodes(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["habitat_pool", "model", "--repo", str(ROOT), "--prompt", "prompt",
                                     "--output", str(tmp_path), "--gpus", "0", "--ids", "1", "--target", "2"])
    seen = []
    monkeypatch.setattr(habitat_pool, "run_pool", lambda args: seen.append(args.episode_ids) or {})
    habitat_pool.main()
    assert seen == [["1"]]


@pytest.mark.parametrize("configured_root", [None, "", "datasets/prepared", "/mnt/prepared/"])
def test_managed_habitat_propagates_scalevln_root_to_catalog_and_worker(tmp_path, monkeypatch, configured_root):
    repo = tmp_path / "enactive"
    benchmark = repo / "benchmarks/Habitat-Navigation-Benchmark"
    benchmark.mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HABITAT_ROOT", raising=False)
    monkeypatch.delenv("ENACTIVE_DAGGER_COLLECT", raising=False)
    if configured_root is None:
        monkeypatch.delenv("SCALEVLN_ROOT", raising=False)
    else:
        monkeypatch.setenv("SCALEVLN_ROOT", configured_root)

    args = habitat_pool.build_parser().parse_args([
        "model", "--repo", str(repo), "--prompt", "prompt",
        "--output", str(tmp_path / "run"), "--gpus", "0", "--mode", "dagger", "--eval-split", "train",
    ])
    args.episode_ids = []
    expected = str(repo / configured_root) if configured_root == "datasets/prepared" else configured_root

    def catalog_probe(command, *, cwd, env, **_kwargs):
        assert cwd == benchmark
        assert env.get("SCALEVLN_ROOT") == expected
        atomic_json(Path(command[command.index("--output") + 1]), catalog("habitat"))

    def check_worker(args, *, pool, **_kwargs):
        spec = SimpleNamespace(gpu=0, port=9998, output_dir=tmp_path)
        assert pool.worker_environment(args, spec).get("SCALEVLN_ROOT") == expected

    monkeypatch.setattr(evaluation.subprocess, "run", catalog_probe)
    monkeypatch.setattr(evaluation, "execute_evaluation", check_worker)
    habitat_pool.run_pool(args)
    assert evaluation.os.environ.get("SCALEVLN_ROOT") == configured_root


def control_environment(monkeypatch, scheduler, server):
    scheduler.state["processes"]["worker:0"] = {"generation": 1, "closed": False}
    for key, value in {"ADDRESS": server.address, "TOKEN": scheduler.token, "WORKER": "0", "GENERATION": "1"}.items():
        monkeypatch.setenv("ENACTIVE_SCHEDULER_" + key, value)


@pytest.mark.parametrize("backend_name", ["evtbench", "hm3d", "ovon"])
def test_deploy_routes_scheduled_benchmarks_to_shared_backend(tmp_path, monkeypatch, backend_name):
    from enactive.runtime.client import deploy
    from enactive.core.common.episode_scheduler_protocol import SchedulerClient

    scheduler = object()
    backend = SimpleNamespace(name=backend_name)
    client = object()
    expected = {"completed": 3, "scheduler_stop": "finished"}
    calls = []

    monkeypatch.setattr(SchedulerClient, "from_environment", classmethod(lambda cls: scheduler))
    monkeypatch.setattr(
        evaluation,
        "run_scheduled_backend",
        lambda *args, **kwargs: calls.append((args, kwargs)) or expected,
    )

    result = deploy.run_episodes(
        backend,
        client,
        tmp_path,
        scheduled_runner=evaluation.run_scheduled_backend,
    )

    assert result == expected
    assert calls == [
        (
            (backend, client, tmp_path, scheduler),
            {
                "run_one_episode": deploy._run_one_episode,
                "dashboard": None,
                "max_act_calls": None,
                "save_snapshots": False,
                "video_fps": 2.0,
                "logger": None,
            },
        )
    ]


@pytest.mark.parametrize("end_fails", [False, True])
@pytest.mark.parametrize("collection", [False, True])
def test_evtbench_actual_deploy_entry_receives_leases_and_preserves_seed(tmp_path, monkeypatch, end_fails, collection):
    from enactive.runtime.client import deploy
    from enactive.data.dagger.record_io import record_index_receipt
    from enactive.core.common.episode_scheduler_protocol import SchedulerClient

    claims = []
    original_claim = SchedulerClient.claim

    def claim(client, **options):
        claims.append(options)
        return original_claim(client, **options)

    monkeypatch.setattr(SchedulerClient, "claim", claim)
    monkeypatch.setenv("ENACTIVE_DAGGER_COLLECT", "1" if collection else "0")
    data = catalog("evtbench")
    tasks = evaluation.make_tasks(data, data["episodes"], "evtbench", "stt", collection=collection)
    scheduler = EpisodeScheduler(tmp_path, tasks, {}, evaluation.validate_evtbench)
    server = SchedulerServer(scheduler)
    control_environment(monkeypatch, scheduler, server)
    seen = []
    class Backend:
        capabilities = SimulatorClientCapabilities(scheduled_episode_evaluation=True)
        name = "evtbench"
        def is_done(self):
            return False
        def episodes(self):
            return [EpisodeSpec(f"stt_{item['dataset_index']:06d}", "follow", item["scene_path"],
                    {"dataset_index": item["dataset_index"], "official_episode_id": item["episode_id"]})
                    for item in data["episodes"]]
        def reset(self, spec):
            self.spec = spec
            seen.append(spec)
        def reset_episode_history(self):
            pass
        def get_observation(self):
            return {"assignment_id": "assignment-" + self.spec.episode_id, "env_id": "test", "episode_id": self.spec.episode_id}
        def close(self):
            pass
    ended = []
    def end_episode(*, termination_kind):
        if termination_kind == "Lost":
            assert len(scheduler.result_paths()) == len(ended)
            if end_fails:
                raise RuntimeError("policy release unconfirmed")
            ended.append(termination_kind)
            if collection:
                index = Path(client.debug_output_path) / "dagger_samples/all_samples.jsonl"
                index.parent.mkdir(parents=True)
                index.touch()
                return {"status": "success", "dagger_receipt": record_index_receipt(index)}
    client = SimpleNamespace(end_episode=end_episode)
    monkeypatch.setattr(deploy, "_run_one_episode", lambda *_a, spec, **_kw:
                        native_row("evtbench", data["episodes"][spec.extra["dataset_index"]]))
    try:
        if end_fails:
            with pytest.raises(RuntimeError, match="policy release unconfirmed"):
                deploy.run_episodes(
                    Backend(),
                    client,
                    tmp_path,
                    scheduled_runner=evaluation.run_scheduled_backend,
                )
            assert not scheduler.result_paths()
            assert not list(tmp_path.rglob("completion.json"))
            assert scheduler.snapshot()["counts"].get("running") == 1
            return
        result = deploy.run_episodes(
            Backend(),
            client,
            tmp_path,
            scheduled_runner=evaluation.run_scheduled_backend,
        )
        assert result["completed"] == 3
        assert [spec.extra["scheduler_seed"] for spec in seen] == [task["seed"] for task in tasks]
        assert len({spec.extra["scheduler_lease_id"] for spec in seen}) == 3
        assert len(scheduler.result_paths()) == 3
        assert len(ended) == 3
        assert claims == (
            [{"scene_path": None}, *({"scene_path": spec.scene_id} for spec in seen)]
            if collection else [{}, {}, {}, {}]
        )
    finally:
        server.close()
        scheduler.close()


def test_real_deploy_cli_accepts_coordinator_owned_summary(tmp_path, monkeypatch):
    from scripts.entrypoints.realworld import deploy_client
    from unittest.mock import Mock
    args = deploy_client._build_parser().parse_args(["--backend", "evtbench", "--output", str(tmp_path)])
    client = Mock()
    client.health_status.return_value = (True, "ready")
    client.runtime_status.return_value = {}
    backend = Mock()
    backend.deployment_diagnostics.return_value = {}
    monkeypatch.setenv("ENACTIVE_SCHEDULER_ADDRESS", "127.0.0.1:1")
    monkeypatch.setattr(deploy_client, "EnactiveServerClient", lambda *_a, **_k: client)
    monkeypatch.setattr(deploy_client, "create_simulator_client", lambda *_a, **_k: backend)
    monkeypatch.setattr(deploy_client, "run_episodes", lambda *_a, **_k: {"completed": 3, "scheduler_stop": "finished"})
    assert deploy_client._run_client(args, Mock()) == 0


@pytest.mark.parametrize("collection", [False, True])
def test_inference_contract_detects_effective_runtime_and_execution_budget(tmp_path, monkeypatch, collection):
    model = tmp_path / "model"
    model.mkdir()
    prompt = tmp_path / "prompt.py"
    prompt.write_text("prompt = 'test'")
    runtime = tmp_path / "runtime.yaml"
    runtime.write_text("inference: {compute_precision: bf16}")
    monkeypatch.setenv("ENACTIVE_SIM_INFERENCE_RUNTIME", str(runtime))
    args = SimpleNamespace(checkpoint=model, prompt=prompt)
    original = evaluation.inference_contract(args, collection=collection)
    runtime.write_text("inference: {compute_precision: fp32}")
    changed = evaluation.inference_contract(args, collection=collection)
    assert changed != original
    monkeypatch.setenv("MAX_STEPS", "100")
    assert evaluation.inference_contract(args, collection=collection) != changed


@pytest.mark.parametrize("source", ["args", "environment"])
@pytest.mark.parametrize("backend", ["habitat", "evtbench", "hm3d", "ovon", "insight"])
@pytest.mark.parametrize("collection", [False, True])
def test_resume_rejects_changed_normalization(tmp_path, monkeypatch, source, backend, collection):
    model = tmp_path / "model"
    model.mkdir()
    prompt = tmp_path / "prompt.py"
    prompt.write_text("prompt = 'test'")
    normalization = tmp_path / "normalization.json"
    normalization.write_text('{"state": "fixture"}')
    args = SimpleNamespace(checkpoint=model, prompt=prompt, repo=tmp_path)
    if source == "args":
        args.normalization_path = str(normalization)
        args.normalization_task = "tracking"
    else:
        monkeypatch.setenv("ENACTIVE_SIM_NORMALIZATION_PATH", str(normalization))
        monkeypatch.setenv("ENACTIVE_SIM_NORMALIZATION_TASK", "tracking")
    tasks = evaluation.make_tasks(catalog("evtbench"), [episode(0)], "evtbench", "stt", collection=True)
    output = tmp_path / "output"
    contract = evaluation.inference_contract(args, collection=collection, backend=backend)
    assert contract["normalization_task"] == "tracking"
    EpisodeScheduler(output, tasks, contract, evaluation.validate_evtbench).close()
    EpisodeScheduler(output, tasks, evaluation.inference_contract(args, collection=collection, backend=backend), evaluation.validate_evtbench).close()
    normalization.write_text('{"state": "changed"}')
    with pytest.raises(ValueError, match="contract"):
        EpisodeScheduler(output, tasks, evaluation.inference_contract(args, collection=collection, backend=backend), evaluation.validate_evtbench)
    normalization.write_text('{"state": "fixture"}')
    if source == "args":
        args.normalization_task = "vln"
    else:
        monkeypatch.setenv("ENACTIVE_SIM_NORMALIZATION_TASK", "vln")
    with pytest.raises(ValueError, match="contract"):
        EpisodeScheduler(output, tasks, evaluation.inference_contract(args, collection=collection, backend=backend), evaluation.validate_evtbench)


def test_normalization_fingerprint_uses_effective_cli_values_and_repo_relative_paths(tmp_path, monkeypatch):
    model = tmp_path / "model"
    model.mkdir()
    prompt = tmp_path / "prompt.py"
    prompt.write_text("# fixture")
    (tmp_path / "stats.json").write_text("{}")
    args = SimpleNamespace(repo=tmp_path, checkpoint=model, prompt=prompt,
                           normalization_task="vln", normalization_path="stats.json")
    monkeypatch.setenv("ENACTIVE_SIM_NORMALIZATION_TASK", "tracking")
    monkeypatch.setenv("ENACTIVE_SIM_NORMALIZATION_PATH", "missing.json")
    original = evaluation.inference_contract(args)
    unbound = {key: value for key, value in original.items() if not key.startswith("normalization_")}
    output = tmp_path / "unbound-run"
    EpisodeScheduler(output, [], unbound, evaluation.validate_evtbench).close()
    with pytest.raises(ValueError, match="resume contract"):
        EpisodeScheduler(output, [], original, evaluation.validate_evtbench)
    assert original["normalization_task"] == "vln"
    assert original["normalization_path"] == str(tmp_path / "stats.json")
    monkeypatch.setenv("ENACTIVE_SIM_NORMALIZATION_TASK", "objectnav")
    assert evaluation.inference_contract(args) == original
    expanduser = Path.expanduser
    monkeypatch.setattr(Path, "expanduser", lambda path: tmp_path / "stats.json"
                        if str(path) == "~/stats.json" else expanduser(path))
    args.normalization_path = "~/stats.json"
    assert evaluation.inference_contract(args) == original
    args.normalization_path = None
    with pytest.raises(FileNotFoundError):
        evaluation.inference_contract(args)
    args.normalization_task = None
    monkeypatch.delenv("ENACTIVE_SIM_NORMALIZATION_TASK")
    monkeypatch.delenv("ENACTIVE_SIM_NORMALIZATION_PATH")
    default = evaluation.inference_contract(args)
    assert all(default["normalization_" + field] is None for field in ("task", "path", "sha256"))


@pytest.mark.parametrize("collection", [False, True])
def test_habitat_native_task_loop_reuses_same_scene_and_releases_between_scenes(tmp_path, monkeypatch, collection):
    import random
    import numpy as np
    from enactive.data.dagger.record_io import record_index_receipt
    monkeypatch.setenv("ENACTIVE_DAGGER_COLLECT", "1" if collection else "0")
    path = ROOT / "benchmarks/Habitat-Navigation-Benchmark/internnav/evaluator/scheduled_evaluation.py"
    assert path.is_file(), "Habitat main must provide the scheduled evaluator"
    spec = importlib.util.spec_from_file_location("scheduled_habitat_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    data = catalog("habitat")
    tasks = evaluation.make_tasks(data, data["episodes"], "habitat", collection=collection)
    scheduler = EpisodeScheduler(tmp_path, tasks, {}, evaluation.validate_habitat)
    server = SchedulerServer(scheduler)
    control_environment(monkeypatch, scheduler, server)
    catalog_path = tmp_path / "catalog.json"
    atomic_json(catalog_path, data)
    monkeypatch.setenv("ENACTIVE_EVALUATION_CATALOG", str(catalog_path))
    environments = []
    class Env:
        def __init__(self, **_kwargs):
            random.random()
            np.random.random()
            self.seeds = []
            self.closed = False
            environments.append(self)
        def seed(self, seed):
            self.seeds.append(seed)
        def close(self):
            self.closed = True
    monkeypatch.setitem(sys.modules, "habitat", SimpleNamespace(Env=Env, config=SimpleNamespace(read_write=lambda _: contextlib.nullcontext())))
    items = [SimpleNamespace(scene_id=item["scene_path"], episode_id=item["episode_id"]) for item in data["episodes"]]
    evaluator = SimpleNamespace(_scheduled_dataset=SimpleNamespace(episodes=items), env=None,
                                agent=SimpleNamespace(set_env=lambda env: None, traj_client=SimpleNamespace()),
                                config=SimpleNamespace(habitat=SimpleNamespace(seed=0, simulator=SimpleNamespace(seed=0))))
    def run_episode(ep, *, append_result=True):
        item = next(item for item in data["episodes"] if item["episode_id"] == ep.episode_id)
        client = evaluator.agent.traj_client
        seed = client._scheduler_task["seed"]
        assert random.random() == random.Random(seed).random()
        assert np.random.random() == np.random.RandomState(seed).random()
        evaluator._last_result_record = native_row("habitat", item)
        if collection:
            if item["dataset_index"] == 0:
                evaluator._last_result_record["termination_kind"] = "accepted_teacher_unavailable"
                evaluator._last_result_record["termination_reason"] = "habitat_replay_teacher_unavailable_target_unreachable"
                for key in ("ne", "final_distance_to_goal", "min_distance", "shortest_path_length"):
                    evaluator._last_result_record[key] = float("inf")
                client.episode_end_result = {"status": "not_started", "no_policy_session": True}
            else:
                index = Path(client.debug_output_path) / "dagger_samples/all_samples.jsonl"
                index.parent.mkdir(parents=True)
                index.touch()
                client.episode_end_result = {"status": "success", "dagger_receipt": record_index_receipt(index)}
    evaluator.run_episode = run_episode
    try:
        module.run_scheduled(evaluator)
        assert len(environments) == 2
        assert all(env.closed for env in environments)
        assert [seed for env in environments for seed in env.seeds] == [task["seed"] for task in tasks]
        assert len(scheduler.result_paths()) == 3
        if collection:
            rows = [json.loads(p.read_text()) for p in scheduler.result_paths()]
            unavailable = next(row for row in rows if row["episode_id"] == "0")
            assert unavailable["ne"] is None
            assert unavailable["shortest_path_length"] is None
            assert all(row["attempts"] == 1 for row in scheduler.state["episodes"].values())
            from enactive.evaluation.online.habitat_results import write_habitat_summary
            summary = write_habitat_summary(rows, tmp_path / "summary", native_success_distance_m=3)
            assert summary["teacher_unavailable_total"] == 1
            assert summary["completed_total"] == 2
    finally:
        server.close()
        scheduler.close()


@pytest.mark.parametrize("collection", [False, True])
def test_unreachable_habitat_collection_finishes_without_policy_request(tmp_path, monkeypatch, collection):
    import ast
    import os
    import numpy as np
    from enactive.evaluation.online.habitat_ndtw import validate_result as validate_ndtw_result
    path = ROOT / "benchmarks/Habitat-Navigation-Benchmark/internnav/evaluator/final_habitat_vln_evaluator.py"
    tree = ast.parse(path.read_text())
    method = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "run_episode")
    namespace = {
        "np": np,
        "os": os,
        "json": json,
        "Action": SimpleNamespace(STOP=SimpleNamespace(value=0)),
        "ndtw": SimpleNamespace(NDTW=SimpleNamespace(cls_uuid="ndtw")),
        "validate_ndtw_result": validate_ndtw_result,
    }
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
    monkeypatch.setenv("ENACTIVE_DAGGER_COLLECT", "1" if collection else "0")
    events = []
    metrics = {"distance_to_goal": float("inf"), "success": 0, "spl": float("nan")}
    def unexpected_policy(*_args, **_kwargs):
        raise AssertionError("policy path reached")
    evaluator = SimpleNamespace(
        _init_episode=lambda ep: ({}, 1.5, float("inf")),
        _ndtw_contract=lambda: None,
        _episode_instruction_text=lambda ep: "go", initial_yaw=0, initial_height=1.5,
        agent=SimpleNamespace(reset=lambda *a, **k: None, act=unexpected_policy, on_episode_end=events.append),
        env=SimpleNamespace(episode_over=False, get_metrics=lambda: metrics,
                            sim=SimpleNamespace(get_agent_state=lambda: SimpleNamespace(position=np.zeros(3)))),
        _model_pose_xyyaw=lambda obs: [0, 0, 0], _build_observation=unexpected_policy,
        max_steps=500, config=SimpleNamespace(habitat=SimpleNamespace(task=SimpleNamespace(
            measurements=SimpleNamespace(success=SimpleNamespace(success_distance=1))))),
        sucs=[], spls=[], oss=[], nes=[], steps=[], args=SimpleNamespace(),
        output_path=str(tmp_path), save_snapshots=False,
    )
    ep = SimpleNamespace(episode_id="4497", scene_id="/data/D7N2EKCX4Sj/scene.glb")
    if not collection:
        with pytest.raises(AssertionError, match="policy path reached"):
            namespace["run_episode"](evaluator, ep)
        return
    namespace["run_episode"](evaluator, ep)
    row = evaluator._last_result_record
    assert row["termination_kind"] == "accepted_teacher_unavailable"
    assert row["termination_reason"] == "navmesh_unreachable"
    assert row["steps"] == 0 and row["success"] == 0 and row["spl"] == 0
    assert len(events) == 1 and events[0]["termination_reason"] == "navmesh_unreachable"


def test_habitat_undefined_distance_requires_collection_abort_and_receipt(tmp_path):
    item = episode(0)
    task = evaluation.make_tasks(catalog("habitat"), [item], "habitat", collection=True)[0]
    row = native_row("habitat", item)
    row.update(termination_kind="accepted_teacher_unavailable", ne=None, min_distance=None,
               shortest_path_length=None, server_episode_end={"status": "not_started", "no_policy_session": True})
    path = tmp_path / "result.json"
    atomic_json(path, row)
    evaluation.validate_habitat(task, path)
    row["server_episode_end"] = {"status": "failed"}
    atomic_json(path, row)
    with pytest.raises(ValueError, match="session"):
        evaluation.validate_habitat(task, path)
    row["termination_kind"] = "model_stop"
    atomic_json(path, row)
    with pytest.raises(ValueError, match="finite"):
        evaluation.validate_habitat(task, path)
    row["termination_kind"] = "accepted_teacher_unavailable"
    task["payload"]["collection"] = False
    atomic_json(path, row)
    with pytest.raises(ValueError, match="termination"):
        evaluation.validate_habitat(task, path)


def test_checkpoint_content_identity_ignores_copy_times_but_detects_same_size_replacement(tmp_path):
    import os

    model = tmp_path / "model"
    model.mkdir()
    weights = model / "model.safetensors"
    weights.write_bytes(b"original-weights")
    prompt = tmp_path / "prompt.py"
    prompt.write_text("prompt = 'test'")
    args = SimpleNamespace(checkpoint=model, prompt=prompt, output=tmp_path / "run")
    original = evaluation.inference_contract(args)
    stat = weights.stat()
    os.utime(weights, ns=(stat.st_atime_ns, stat.st_mtime_ns + 100_000))
    assert evaluation.inference_contract(args) == original
    weights.write_bytes(b"modified-weights")
    os.utime(weights, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert evaluation.inference_contract(args) != original
