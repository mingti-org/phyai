from __future__ import annotations

import json
from pathlib import Path
import socket
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest
import requests

from enactive.evaluation.online import dynamic_evaluation, insight, insight_runner as insight_worker
from enactive.core.common.episode_scheduler_protocol import atomic_json
from enactive.evaluation.online.insight_results import validate_insight
from enactive.runtime.simulator.insight import InsightConfig
from tools.ci.fixtures import insight_native

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tools/ci/fixtures"


@pytest.fixture
def catalog(tmp_path):
    config = {"episodes_path": str(tmp_path / "episodes.jsonl"), "scene_root": str(tmp_path),
              "benchmark": "insight-bench-v1@1.0.0", "chunk_execute_horizon": 8,
              "camera": {"width": 6, "height": 4, "hfov_deg": 120., "height_m": 1.5,
                         "view_yaw_offsets_deg": {"front": 0, "left": 90, "right": -90, "rear": 180}},
              "control": {"dt_sec": .1, "max_steps": 300, "max_horizontal_step_m": .25, "max_yaw_step_deg": 30.}}
    episode = {"episode_id": "episode-a", "scene_id": "scene-a", "scene_path": "scene.usda",
               "scene_dataset": "habitatgs", "renderer": "neural",
               "native_episode": {"episode_id": "episode-a", "scene": {
                   "scene_id": "scene-a", "asset_path": "scene.usda", "dataset": "habitatgs"}}}
    return {"backend": "insight", "split": config["benchmark"], "benchmark_seed": 0, "dataset_identity": "fixture",
            "manifest": {"metadata": {"episode_count": 1097}}, "native_config": config, "episodes": [episode]}


@pytest.fixture
def fixed_server(tmp_path):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    process = subprocess.Popen([sys.executable, str(FIXTURES / "insight_protocol.py"), "--port", str(port),
                                "--events", str(tmp_path / "events.jsonl")], cwd=ROOT)
    import time
    for _ in range(100):
        try:
            requests.get(f"http://127.0.0.1:{port}/", timeout=.2).raise_for_status()
            break
        except requests.RequestException:
            time.sleep(.05)
    else:
        process.terminate()
        process.wait()
        raise RuntimeError("fixture server failed to start")
    try:
        yield f"http://127.0.0.1:{port}/act"
    finally:
        process.terminate()
        process.wait(timeout=5)


def test_standalone_uses_episode_transaction_and_isolates_run_identity(tmp_path, catalog, monkeypatch, fixed_server):
    insight_native.install(monkeypatch)
    for suffix in ("first", "second"):
        output = tmp_path / suffix
        insight_worker.run_standalone(catalog, insight_native.Backend(), server_url=fixed_server,
                                     output=output, save_snapshots=False)
        paths = json.loads((output / "completed.json").read_text())
        task = dynamic_evaluation.make_tasks(catalog, catalog["episodes"], "insight")[0]
        row = validate_insight(task, paths[0])
        assert len(row["client_trajectory_xyyaw_m"]) == 3
        assert not list(output.rglob("*.jpg"))
    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert [event["step"] for event in events if event["kind"] == "act"] == [0, 1, 2] * 2
    ends = [event for event in events if event["kind"] == "episode_end"]
    assert len(ends) == 2 and ends[0]["env_id"] != ends[1]["env_id"]
    assert all(len(event["client_trajectory_xyyaw_m"]) == 3 for event in ends)


@pytest.mark.parametrize("assets", [("scene.usda",), ("first.usda", "first.usda", "second.usda", "third.usda")])
def test_real_scheduler_process_claims_registers_and_commits(tmp_path, catalog, monkeypatch, assets):
    from copy import deepcopy
    from enactive.evaluation.online.dynamic_pool import run_dynamic_pool

    template = catalog["episodes"][0]
    catalog["episodes"] = []
    for index, asset in enumerate(assets):
        episode = deepcopy(template)
        episode.update(episode_id=str(index), scene_path=asset)
        episode["native_episode"]["episode_id"] = str(index)
        episode["native_episode"]["scene"]["asset_path"] = asset
        catalog["episodes"].append(episode)
    config = tmp_path / "catalog.json"
    atomic_json(config, catalog)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    args = SimpleNamespace(repo=ROOT, checkpoint=tmp_path / "checkpoint", prompt=tmp_path / "prompt.py",
                           output=tmp_path / "run", gpus=[0], workers_per_gpu=1, policy_servers_per_gpu=1,
                           base_port=port, policy_cpu_threads=1, policy_inference_concurrency=1, save_snapshots=False,
                           insight_python=Path(sys.executable), insight_root=tmp_path / "absent-native")
    tasks = dynamic_evaluation.make_tasks(catalog, catalog["episodes"], "insight")
    specs = dynamic_evaluation.process_specs(args, insight, backend="insight", tasks=tasks, catalog_path=config,
                                           session_end_event_id=insight.episode_end_event_id)
    for spec in specs:
        spec.command = [sys.executable, str(FIXTURES / ("insight_protocol.py" if spec.kind == "server" else "insight_native.py"))]
        if spec.kind == "server":
            spec.command += ["--port", str(port), "--events", str(tmp_path / "managed-events.jsonl")]
    state, paths = run_dynamic_pool(output=args.output, tasks=tasks, contract={"fixture": True}, specs=specs,
                                    validate_result=validate_insight)
    assert state["status"] == "complete" and len(paths) == len(assets)
    row = validate_insight(tasks[0], paths[0])
    assert row["native_result"]["status"] == "failed"
    assert Path(paths[0]).with_name("completion.json").is_file()
    lease = next(iter(state["episodes"].values()))["lease"]
    assert row["identity"]["assignment_id"] == lease["lease_id"]
    assert state["process_generations"] == {"server:0": 1, "worker:0": len(set(assets))}
    assert not state["process_failures"]
    assert all(row["attempts"] == 1 for row in state["episodes"].values())
    if len(assets) > 1:
        leases = [row["lease"] for row in state["episodes"].values()]
        assert [lease["generation"] for lease in leases] == [1, 1, 2, 3]


@pytest.mark.parametrize("failure", ["timeout", "score"])
def test_execution_error_cleans_known_identity_and_never_completes(tmp_path, catalog, monkeypatch, failure):
    insight_native.install(monkeypatch)
    identity = {"assignment_id": "lease", "env_id": "worker", "episode_id": "episode-a"}
    task = dynamic_evaluation.make_tasks(catalog, catalog["episodes"], "insight")[0]
    task["result_path"] = str(tmp_path / "attempt/result.json")
    ended = []
    from enactive.runtime.client.policy import EnactiveServerClient
    monkeypatch.setattr(EnactiveServerClient, "health_status", lambda self: (True, "ok"))
    def act(self, observation):
        raise requests.Timeout("first act timed out")
    monkeypatch.setattr(EnactiveServerClient, "act", act)
    monkeypatch.setattr(EnactiveServerClient, "end_episode", lambda self, **kwargs: ended.append(kwargs["observation"]))
    if failure == "score":
        monkeypatch.setenv("INSIGHT_FIXTURE_FAILURE", "score")
    with pytest.raises((requests.Timeout, RuntimeError)):
        insight_worker.execute_episode(insight_native.Backend(), catalog=catalog, task=task,
                                       identity=identity, server_url="http://unused/act")
    assert len(ended) == 1 and ended[0]["assignment_id"] == "lease"
    assert not Path(task["result_path"]).exists()
    assert not Path(task["result_path"]).with_name("completion.json").exists()
    assert json.loads(Path(task["result_path"]).with_name("session.json").read_text())["identity"] == identity


def test_catalog_selects_before_binding_and_orders_mixed_renderers(tmp_path, catalog, monkeypatch):
    insight_native.install(monkeypatch)
    records = [{"episode_id": str(i), "scene": {"asset": f"scene-{i}", "dataset": "habitatgs"}} for i in range(3)]
    Path(catalog["native_config"]["episodes_path"]).write_text("metadata fixture")
    def module(name, **members):
        value = ModuleType(name)
        vars(value).update(members)
        monkeypatch.setitem(sys.modules, name, value)
    module("insight_bench.registry", Registry=SimpleNamespace(load=lambda: SimpleNamespace(
        get=lambda name: insight_native.Record(**catalog["manifest"])) ))
    module("insight_bench.vln_runtime.episodes.loader", load_episode_records=lambda path: records)
    module("insight_bench.vln_runtime.episodes.selection", select_episode_records=lambda rows, **kw: rows)
    module("insight_bench.vln_runtime.episodes.scenes", scene_renderer=lambda scene: scene.renderer)
    bound = []
    def bind(*args, episode_ids):
        bound.append(episode_ids)
        assert "2" not in episode_ids, "unselected broken asset was bound"
        return [insight_native.Episode(episode_id=i, scene=insight_native.Record(
            scene_id=i, asset_path=f"scene-{i}", dataset="habitatgs", renderer="mesh" if i == "0" else "neural"))
                for i in episode_ids]
    monkeypatch.setattr(sys.modules["insight_bench.runners.api"], "load_selected_episodes", bind, raising=False)
    config = InsightConfig.from_dict(catalog["native_config"])
    selected = insight_worker.build_catalog(config, ids=("1",), target=1)
    assert bound == [("1",)] and selected["episodes"][0]["episode_id"] == "1"
    mixed = insight_worker.build_catalog(config, ids=("1", "0"), target=0)
    assert [(row["episode_id"], row["scheduling_stage"]) for row in mixed["episodes"]] == [("0", 0), ("1", 1)]
    assert [task["payload"]["scheduling_stage"] for task in
            dynamic_evaluation.make_tasks(mixed, mixed["episodes"], "insight")] == [0, 1]
    with pytest.raises(ValueError, match="absent"):
        insight_worker.build_catalog(config, ids=("unknown",))
    monkeypatch.setattr(sys.modules["insight_bench.vln_runtime.episodes.scenes"], "scene_renderer", lambda _: "other")
    with pytest.raises(ValueError, match="unsupported INSIGHT renderer"):
        insight_worker.build_catalog(config, ids=("1",))


def test_worker_requests_recycling_and_reuses_loaded_asset(tmp_path, catalog, monkeypatch, fixed_server):
    from copy import deepcopy
    insight_native.install(monkeypatch)
    episodes = []
    for index, asset in enumerate(("first.usda", "first.usda", "second.usda")):
        row = deepcopy(catalog["episodes"][0])
        row.update(episode_id=str(index), scene_path=asset)
        row["native_episode"]["episode_id"] = str(index)
        row["native_episode"]["scene"]["asset_path"] = asset
        episodes.append(row)
    tasks = dynamic_evaluation.make_tasks(catalog, episodes, "insight")
    for index, task in enumerate(tasks):
        task.update(lease_id=str(index), result_path=str(tmp_path / str(index) / "result.json"))
    claims, completed = [], []
    def claim(*, scene_path, recycle_on_scene_change):
        assert recycle_on_scene_change is True
        claims.append(scene_path)
        if scene_path and tasks and tasks[0]["payload"]["scene_path"] != scene_path:
            return {"stop": True, "reason": "scene_change"}
        return {"task": tasks.pop(0)} if tasks else {"stop": True}
    scheduler = SimpleNamespace(claim=claim, start=lambda task: None, session=lambda *args: None,
                                worker="0", generation=1, complete=lambda task, row: completed.append(row))
    backend = insight_native.Backend()
    insight_worker.run_worker(catalog, backend, scheduler, server_url=fixed_server, save_snapshots=False)
    assert claims == [None, "first.usda", "first.usda"]
    assert len(backend.scene_loads) == 1
    assert backend.episode_resets == ["0", "1"]
    assert len({row["identity"]["assignment_id"] for row in completed}) == 2
    assert len(tasks) == 1 and tasks[0]["payload"]["scene_path"] == "second.usda"


def test_lightweight_import_and_cli_help():
    code = "import enactive.evaluation.online.insight, sys; assert not {'torch','isaacsim','omni','insight_bench'} & sys.modules.keys()"
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)
    result = subprocess.run([sys.executable, "-m", "cli", "online", "insight", "--help"], cwd=ROOT,
                            capture_output=True, text=True, check=True)
    for option in ("--ids", "--resume-from", "--save-snapshots", "--insight-python", "--policy-servers-per-gpu"):
        assert option in result.stdout


@pytest.mark.parametrize("field,value", [("ENACTIVE_DAGGER_COLLECT", "1"),
                                         ("ENACTIVE_SIM_LOW_POLICY_MODE", "oracle")])
def test_unsupported_policy_modes_rejected_before_catalog_or_startup(monkeypatch, field, value):
    monkeypatch.setenv(field, value)
    with pytest.raises(ValueError, match="high=off, low=model"):
        insight.run_insight(SimpleNamespace())


@pytest.mark.parametrize("change", ["unchanged", "cli_task", "cli_path", "env_task", "env_path", "content"])
def test_normalization_contract_is_used_by_managed_resume(tmp_path, catalog, monkeypatch, change):
    from enactive.evaluation.online.episode_scheduler import EpisodeScheduler
    root = tmp_path / "repo"
    root.mkdir()
    (root / "stats.json").write_text('{"fixture":1}')
    (root / "other.json").write_text('{"fixture":1}')
    checkpoint = root / "checkpoint"
    checkpoint.mkdir()
    prompt = root / "prompt.py"
    prompt.write_text("# fixture")
    args = SimpleNamespace(repo=root, checkpoint=checkpoint, prompt=prompt, output=tmp_path / "run",
        insight_root=root, insight_python=sys.executable, insight_config=root / "config.yaml", resume_from=[],
        gpus=[0], workers_per_gpu=2, policy_servers_per_gpu=2, policy_cpu_threads=1, policy_inference_concurrency=1,
        ids="", target=1, scene_datasets="", normalization_task=None, normalization_path=None)
    monkeypatch.setenv("ENACTIVE_SIM_NORMALIZATION_TASK", " vln ")
    monkeypatch.setenv("ENACTIVE_SIM_NORMALIZATION_PATH", " stats.json ")
    def subprocess_run(command, **kwargs):
        atomic_json(command[command.index("--out") + 1], catalog)
    monkeypatch.setattr(insight.subprocess, "run", subprocess_run)
    seen = []
    def execute(args, **kwargs):
        from enactive.evaluation.online.dynamic_evaluation import inference_contract
        contract = {**inference_contract(args, backend="insight"), **kwargs["extra_contract"]}
        seen.append(contract)
        scheduler = EpisodeScheduler(args.output, [], contract, lambda *_: None)
        scheduler.close()
    monkeypatch.setattr(insight, "execute_evaluation", execute)
    insight.run_insight(args)
    assert seen[-1]["normalization_path"] == str(root / "stats.json")
    assert seen[-1]["normalization_task"] == "vln" and seen[-1]["normalization_sha256"]
    args.resume_from = [args.output]
    if change == "cli_task":
        args.normalization_task = "tracking"
    elif change == "cli_path":
        args.normalization_path = "other.json"
    elif change == "env_task":
        monkeypatch.setenv("ENACTIVE_SIM_NORMALIZATION_TASK", "tracking")
    elif change == "env_path":
        monkeypatch.setenv("ENACTIVE_SIM_NORMALIZATION_PATH", "other.json")
    elif change == "content":
        (root / "stats.json").write_text('{"fixture":2}')
    if change == "unchanged":
        insight.run_insight(args)
    else:
        with pytest.raises(ValueError, match="resume contract"):
            insight.run_insight(args)


def managed_batch(tmp_path, catalog, replicas, *, fault=None, gates=False):
    from copy import deepcopy
    from enactive.evaluation.online.dynamic_pool import PoolSupervisor
    from enactive.evaluation.online.episode_scheduler import EpisodeScheduler
    control = {"lifecycle_events": str(tmp_path / "lifecycle.jsonl"), "gate_timeout": 20}
    if fault:
        control["fault"] = {"kind": fault, "episode_id": "episode-0", "once_file": str(tmp_path / "fault-once")}
    if gates:
        control.update(gate_dir=str(tmp_path), start_gate_ids=["episode-0", "episode-1"])
    atomic_json(tmp_path / "control.json", control)
    catalog = deepcopy(catalog)
    source = catalog["episodes"][0]
    episodes = []
    for index in range(6):
        episode = deepcopy(source)
        stage = int(index >= 3)
        asset = f"scene-{stage}.usda"
        episode.update(episode_id=f"episode-{index}", scene_id=f"scene-{stage}", scene_path=asset,
                       renderer="neural" if stage else "mesh", scheduling_stage=stage)
        episode["native_episode"]["episode_id"] = episode["episode_id"]
        episode["native_episode"]["scene"].update(scene_id=episode["scene_id"], asset_path=asset)
        episodes.append(episode)
    catalog["episodes"] = episodes
    atomic_json(tmp_path / "catalog.json", catalog)
    # process_specs allocates a contiguous port per replica; reserving only the
    # first port can pick an occupied neighbour and fail before any fault runs.
    from contextlib import ExitStack
    for attempt in range(32):
        with ExitStack() as reservations:
            first = reservations.enter_context(socket.socket())
            first.bind(("127.0.0.1", 0))
            port = first.getsockname()[1]
            try:
                for offset in range(1, replicas):
                    other = reservations.enter_context(socket.socket())
                    other.bind(("127.0.0.1", port + offset))
            except OSError:
                continue
            break
    else:
        pytest.fail("Could not reserve a contiguous test server port range")
    args = SimpleNamespace(repo=ROOT, checkpoint=tmp_path / "checkpoint", prompt=tmp_path / "prompt.py",
        output=tmp_path / "run", gpus=[0], workers_per_gpu=2, policy_servers_per_gpu=replicas,
        base_port=port, policy_cpu_threads=1, policy_inference_concurrency=2, save_snapshots=False,
        insight_python=Path(sys.executable), insight_root=tmp_path / "absent-native")
    tasks = dynamic_evaluation.make_tasks(catalog, episodes, "insight")
    specs = dynamic_evaluation.process_specs(args, insight, backend="insight", tasks=tasks,
        catalog_path=tmp_path / "catalog.json", session_end_event_id=insight.episode_end_event_id)
    for spec in specs:
        spec.environment["INSIGHT_PROBE_CONTROL"] = str(tmp_path / "control.json")
        spec.command = [sys.executable, str(FIXTURES / ("insight_protocol.py" if spec.kind == "server" else "insight_native.py"))]
        if spec.kind == "server":
            spec.command += ["--port", str(spec.port), "--events", str(tmp_path / "events.jsonl")]
    scheduler = EpisodeScheduler(args.output, tasks, {"fixture": True}, validate_insight)
    manager = PoolSupervisor(scheduler, specs, poll_seconds=.03, startup_timeout=15)
    return scheduler, manager, tasks


def read_events(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


@pytest.mark.parametrize("replicas", [1, 2])
def test_parallel_batches_use_stages_scenes_and_isolated_sessions(tmp_path, catalog, replicas):
    from threading import Thread
    import time
    from enactive.evaluation.online.insight_results import merge_insight_results
    scheduler, manager, tasks = managed_batch(tmp_path, catalog, replicas, gates=True)
    errors = []
    def release():
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            ready = [event for event in read_events(tmp_path / "events.jsonl") if event["kind"] == "gate"]
            if len({event["identity"]["env_id"] for event in ready}) == 2:
                (tmp_path / "start").touch()
                return
            time.sleep(.02)
        errors.append("two active episode requests did not reach the gate")
        (tmp_path / "start").touch()
    controller = Thread(target=release)
    controller.start()
    try:
        manager.run()
        controller.join(timeout=20)
        assert not controller.is_alive() and not errors
        assert scheduler.state["status"] == "complete"
        rows = merge_insight_results(scheduler.result_paths(), tmp_path / "run", tasks=tasks)
        assert len(rows) == 6
        events = read_events(tmp_path / "events.jsonl")
        acts = [event for event in events if event["kind"] == "act"]
        ends = [event for event in events if event["kind"] == "episode_end"]
        assert len(ends) == 6
        for row in rows:
            requests_for_row = [event for event in acts if event["identity"] == row["identity"]]
            assert [event["step"] for event in requests_for_row] == [0, 1, 2]
            assert [event["request_sequence"] for event in requests_for_row] == [0, 1, 2]
        states = scheduler.state["episodes"]
        assert min(row["started_at"] for row in states.values() if row["task"]["payload"]["scheduling_stage"] == 1) >= max(
            row["completed_at"] for row in states.values() if row["task"]["payload"]["scheduling_stage"] == 0)
        assert len({event["port"] for event in acts}) == replicas
        life = [event for event in read_events(tmp_path / "lifecycle.jsonl") if event["kind"] == "lifecycle_end"]
        assert sum(event["method"] == "reset" for event in life) == 6
        assert sum(event["method"] == "open_scene" for event in life) <= 4
        for worker in ("0", "1"):
            loaded = [event["asset"] for event in life if event["worker"] == worker and event["method"] == "open_scene"]
            assert loaded in (["scene-0.usda"], ["scene-0.usda", "scene-1.usda"])
    finally:
        (tmp_path / "start").touch()
        controller.join(timeout=20)
        scheduler.close()


@pytest.mark.parametrize("fault", ["worker_error", "request_timeout", "server_exit", "ack_lost", "before_publish", "after_publish"])
def test_managed_faults_recover_one_committed_result_per_episode(tmp_path, catalog, monkeypatch, fault):
    from enactive.evaluation.online import episode_scheduler
    from tools.ci.test_episode_scheduler_process import short_process_backoff
    from enactive.evaluation.online.insight_results import merge_insight_results
    monkeypatch.setattr(episode_scheduler, "RETRY_DELAYS", (.05, .05, .05))
    short_process_backoff(monkeypatch)
    scheduler, manager, tasks = managed_batch(tmp_path, catalog, 2, fault=fault)
    try:
        manager.run()
        assert scheduler.state["status"] == "complete", scheduler.state["reason"]
        rows = merge_insight_results(scheduler.result_paths(), tmp_path / "run", tasks=tasks)
        assert len(rows) == len({row["episode_id"] for row in rows}) == 6
        target = next(row for row in scheduler.state["episodes"].values() if row["task"]["payload"]["episode_id"] == "episode-0")
        assert target["attempts"] == (1 if fault in {"ack_lost", "after_publish"} else 2)
        assert (tmp_path / "fault-once").exists()
        if fault == "server_exit":
            first_worker = target["history"][0]["lease"]["worker"]
            generations = scheduler.state["process_generations"]
            assert generations[f"server:{first_worker}"] == 2
            assert generations[f"server:{1 - int(first_worker)}"] == 1
        if fault == "ack_lost":
            ends = [event for event in read_events(tmp_path / "events.jsonl")
                    if event["kind"] == "episode_end" and event["episode_id"] == "episode-0"]
            assert len(ends) == 2 and ends[0]["event_id"] == ends[1]["event_id"]
        if fault == "before_publish":
            prior = Path(target["history"][0]["lease"]["result_path"])
            assert prior.is_file() and not prior.with_name("completion.json").exists()
            assert prior != Path(target["lease"]["result_path"])
    finally:
        scheduler.close()


def test_cancelled_batch_resumes_same_ledger_without_replaying_committed(tmp_path, catalog, monkeypatch):
    import time
    from enactive.evaluation.online import episode_scheduler
    from enactive.evaluation.online.dynamic_pool import PoolSupervisor
    from enactive.evaluation.online.episode_scheduler import EpisodeScheduler
    from enactive.evaluation.online.insight_results import merge_insight_results
    monkeypatch.setattr(episode_scheduler, "RETRY_DELAYS", (.05, .05, .05))
    scheduler, manager, tasks = managed_batch(tmp_path, catalog, 2, gates=True)
    control = json.loads((tmp_path / "control.json").read_text())
    control["hold_episode_id"] = "episode-1"
    atomic_json(tmp_path / "control.json", control)
    original = manager._inspect
    deadline = time.monotonic() + 25
    before = {}
    def inspect():
        nonlocal before
        original()
        events = read_events(tmp_path / "events.jsonl")
        gates = [event for event in events if event["kind"] == "gate"]
        if len({event["identity"]["env_id"] for event in gates if event["name"] == "start"}) == 2:
            (tmp_path / "start").touch()
        before = {key: row["lease"]["result_path"] for key, row in scheduler.state["episodes"].items()
                  if row["status"] == "completed"}
        if before and any(event["name"] == "hold" for event in gates):
            raise KeyboardInterrupt("controlled coordinator cancellation")
        if time.monotonic() > deadline:
            raise TimeoutError("cancel gate was not reached")
    monkeypatch.setattr(manager, "_inspect", inspect)
    specs = list(manager.specs.values())
    try:
        with pytest.raises(KeyboardInterrupt, match="controlled"):
            manager.run()
        assert scheduler.state["status"] == "cancelled" and 0 < len(before) < 6
        assert all(record.get("closed") for record in scheduler.state["processes"].values())
        confirmed = {key: row["lease"]["result_path"] for key, row in scheduler.state["episodes"].items()
                     if row["status"] == "completed"}
        assert before.items() <= confirmed.items()
        before = confirmed  # Shutdown may recover a result published just before cancellation.
        partial = merge_insight_results(scheduler.result_paths(), tmp_path / "run", tasks=tasks)
        assert len(partial) == len(before)
    finally:
        scheduler.close()
    (tmp_path / "hold").touch()
    scheduler = EpisodeScheduler(tmp_path / "run", tasks, {"fixture": True}, validate_insight)
    try:
        PoolSupervisor(scheduler, specs, poll_seconds=.03, startup_timeout=15).run()
        assert scheduler.state["status"] == "complete"
        for key, path in before.items():
            assert scheduler.state["episodes"][key]["lease"]["result_path"] == path
            assert scheduler.state["episodes"][key]["attempts"] == 1
        assert len(merge_insight_results(scheduler.result_paths(), tmp_path / "run", tasks=tasks)) == 6
    finally:
        scheduler.close()
