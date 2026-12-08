from __future__ import annotations

import json
import os
import socket
import signal
import sys
import time
from pathlib import Path

import pytest

from enactive.evaluation.online.dynamic_pool import PoolSupervisor, ProcessSpec
from enactive.evaluation.online.episode_scheduler import EpisodeScheduler


ROOT = Path(__file__).resolve().parents[2]
FIXTURE = Path(__file__).parent / "fixtures/episode_scheduler_process.py"


def specs(count=2, worker_kind="worker", *, port: int):
    environment = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"}
    values = [ProcessSpec("server:0", "server", 0,
                         [sys.executable, str(FIXTURE), "server", "--port", str(port)], ROOT, environment, port=port)]
    values.extend(ProcessSpec(f"worker:{i}", "worker", 0,
                  [sys.executable, str(FIXTURE), worker_kind], ROOT, environment, server_key="server:0")
                  for i in range(count))
    return values


def validate(task, path):
    assert json.loads(path.read_text())["id"] == task["key"]


def run(tmp_path, tasks, *, port: int, count=2, worker_kind="worker"):
    scheduler = EpisodeScheduler(tmp_path, tasks, {"model": "fixture"}, validate)
    try:
        supervisor = PoolSupervisor(scheduler, specs(count, worker_kind, port=port),
                                    poll_seconds=.03, startup_timeout=5)
        supervisor.run()
        rows = [json.loads(path.read_text()) for path in scheduler.result_paths()]
        return scheduler.state, rows
    finally:
        scheduler.close()


def test_fast_worker_consumes_more_tasks_without_waiting_for_slow_worker(tmp_path, reserve_tcp_port):
    tasks = [{"key": str(i), "payload": {"delay": .8 if i == 0 else .03}, "seed": i} for i in range(7)]
    state, rows = run(tmp_path, tasks, port=reserve_tcp_port())
    assert state["status"] == "complete"
    assert len(rows) == 7
    slow = next(row for row in rows if row["id"] == "0")
    assert sum(row["end"] < slow["end"] for row in rows) >= 2
    assert len({row["worker"] for row in rows}) == 2
    assert state["process_generations"]["server:0"] == 1
    assert all(row["attempts"] == 1 for row in state["episodes"].values())
    assert all(record["closed"] for record in state["processes"].values())


@pytest.mark.parametrize("worker_kind", ["worker", "recycling-worker"])
def test_published_result_survives_process_crash_before_ack(tmp_path, worker_kind, reserve_tcp_port):
    tasks = [{"key": "a", "payload": {"scene_path": "a", "crash_after_publish": True,
                                       "once_file": str(tmp_path / "once")}, "seed": 0},
             {"key": "b", "payload": {"scene_path": "b", "delay": .2}, "seed": 1}]
    state, rows = run(tmp_path, tasks, worker_kind=worker_kind, port=reserve_tcp_port())
    assert state["status"] == "complete" and len(rows) == 2
    assert state["episodes"]["a"]["attempts"] == 1
    assert state["process_generations"]["server:0"] == 1


def test_native_crash_retries_are_bounded_not_repeated_until_success(tmp_path, monkeypatch, reserve_tcp_port):
    from enactive.evaluation.online import episode_scheduler
    monkeypatch.setattr(episode_scheduler, "RETRY_DELAYS", (.01, .01, .01))
    state, rows = run(tmp_path, [{"key": "bad", "payload": {"crash_always": True}, "seed": 0}], port=reserve_tcp_port())
    assert not rows
    assert state["status"] == "incomplete"
    assert state["episodes"]["bad"]["attempts"] == 4
    assert state["episodes"]["bad"]["status"] == "exhausted"


def test_unstarted_crash_does_not_consume_episode_attempt(tmp_path, reserve_tcp_port):
    tasks = [{"key": "a", "payload": {"crash_before_start": True, "once_file": str(tmp_path / "once")}, "seed": 0}]
    state, rows = run(tmp_path, tasks, port=reserve_tcp_port())
    assert len(rows) == 1 and state["episodes"]["a"]["attempts"] == 1
    assert sum(state["process_failures"].values()) == 1


def test_registered_processes_are_recovered_before_old_lease_is_released(tmp_path, reserve_tcp_port):
    tasks = [{"key": "a", "payload": {}, "seed": 0}]
    state, _ = run(tmp_path, tasks, port=reserve_tcp_port())
    scheduler = EpisodeScheduler(tmp_path, tasks, {"model": "fixture"}, validate)
    try:
        supervisor = PoolSupervisor(scheduler, specs(2, port=reserve_tcp_port()))
        supervisor.run()
        assert scheduler.snapshot()["counts"] == {"completed": 1}
        assert scheduler.state["process_generations"] == state["process_generations"]
    finally:
        scheduler.close()


@pytest.mark.parametrize("count", [1, 2])
def test_scene_recycling_completes_many_assets_without_failure_budget(tmp_path, count, reserve_tcp_port):
    from enactive.evaluation.online.worker_resources import process_groups
    tasks = [{"key": str(i), "payload": {"scene_path": str(i // 2), "scheduling_stage": i // 6}, "seed": i}
             for i in range(12)]
    state, rows = run(tmp_path, tasks, count=count, worker_kind="recycling-worker", port=reserve_tcp_port())
    assert state["status"] == "complete" and len(rows) == 12
    assert state["process_generations"]["server:0"] == 1
    assert not state["process_failures"]
    assert not state["resource"]["worker_launch_blocked"]
    assert all(row["attempts"] == 1 and not row["history"] for row in state["episodes"].values())
    assets_by_generation = {}
    for row in rows:
        assets_by_generation.setdefault((row["worker"], row["generation"]), set()).add(row["scene_path"])
    assert all(len(assets) == 1 for assets in assets_by_generation.values())
    assert min(row["start"] for row in rows if int(row["id"]) >= 6) >= max(
        row["end"] for row in rows if int(row["id"]) < 6)
    if count == 1:
        assert state["process_generations"]["worker:0"] == 6
        assert len(assets_by_generation) == 6
    groups = process_groups()
    assert all(json.loads(path.read_text())["pgid"] not in groups
               for path in (tmp_path / "processes").glob("*/*/process.json"))


def test_scene_recycling_bounds_native_close_and_keeps_resume_results(tmp_path, reserve_tcp_port):
    tasks = [{"key": asset, "payload": {"scene_path": asset}, "seed": 0} for asset in ("a", "b")]
    state, rows = run(tmp_path, tasks, count=1, worker_kind="recycling-worker-hang", port=reserve_tcp_port())
    assert state["status"] == "complete" and len(rows) == 2
    assert state["process_generations"] == {"server:0": 1, "worker:0": 2}
    assert not state["process_failures"] and not state["resource"]["worker_launch_blocked"]
    assert all(row["attempts"] == 1 for row in state["episodes"].values())
    resumed, saved = run(tmp_path, tasks, count=1, worker_kind="recycling-worker", port=reserve_tcp_port())
    assert resumed["process_generations"] == state["process_generations"]
    assert saved == rows


def test_scene_recycle_request_does_not_hide_a_worker_error(tmp_path, monkeypatch, reserve_tcp_port):
    from types import SimpleNamespace
    scheduler = EpisodeScheduler(tmp_path, [], {}, validate)
    supervisor = PoolSupervisor(scheduler, specs(1, port=reserve_tcp_port()))
    scheduler.state["processes"]["worker:0"] = {"stop_reason": "scene_change"}
    supervisor.processes["worker:0"] = SimpleNamespace(poll=lambda: 17)
    failures, closes = [], []
    monkeypatch.setattr(supervisor, "_inspect_failure", lambda key, code: failures.append((key, code)))
    monkeypatch.setattr(supervisor, "_close", lambda key, **kwargs: closes.append((key, kwargs)))
    try:
        supervisor._inspect()
        assert failures == [("worker:0", 17)]
        assert closes == [("worker:0", {"failed": True, "reason": "worker exited 17"})]
    finally:
        supervisor.server.close()
        scheduler.close()


def test_resume_between_scene_recycle_request_and_teardown(tmp_path, monkeypatch, reserve_tcp_port):
    tasks = [{"key": asset, "payload": {"scene_path": asset}, "seed": 0} for asset in ("a", "b")]
    scheduler = EpisodeScheduler(tmp_path, tasks, {"model": "fixture"}, validate)
    supervisor = PoolSupervisor(scheduler, specs(1, "recycling-worker", port=reserve_tcp_port()), poll_seconds=.03)
    inspect = supervisor._inspect
    def interrupt_at_recycle():
        if scheduler.state["processes"].get("worker:0", {}).get("stop_reason") == "scene_change":
            raise KeyboardInterrupt("cancel at scene boundary")
        inspect()
    monkeypatch.setattr(supervisor, "_inspect", interrupt_at_recycle)
    try:
        with pytest.raises(KeyboardInterrupt, match="scene boundary"):
            supervisor.run()
        assert scheduler.state["status"] == "cancelled"
        assert scheduler.snapshot()["counts"] == {"completed": 1, "pending": 1}
        assert all(record["closed"] for record in scheduler.state["processes"].values())
        first_result = scheduler.result_paths()[0]
    finally:
        scheduler.close()
    state, rows = run(tmp_path, tasks, count=1, worker_kind="recycling-worker", port=reserve_tcp_port())
    assert state["status"] == "complete" and len(rows) == 2
    assert state["episodes"]["a"]["lease"]["result_path"] == str(first_result)
    assert all(row["attempts"] == 1 for row in state["episodes"].values())
    assert not state["process_failures"]


def short_process_backoff(monkeypatch):
    original = PoolSupervisor._failure
    def failure(self, key, reason):
        original(self, key, reason)
        self.next_launch[key] = time.monotonic() + .01
    monkeypatch.setattr(PoolSupervisor, "_failure", failure)


def test_later_stage_waits_for_exhausted_mesh_retries(tmp_path, monkeypatch, reserve_tcp_port):
    from enactive.evaluation.online import episode_scheduler
    monkeypatch.setattr(episode_scheduler, "RETRY_DELAYS", (.05, .05, .05))
    short_process_backoff(monkeypatch)
    tasks = [{"key": "gs", "payload": {"scheduling_stage": 1}, "seed": 0},
             {"key": "mesh", "payload": {"scheduling_stage": 0, "crash_always": True}, "seed": 1}]
    state, rows = run(tmp_path, tasks, port=reserve_tcp_port())
    mesh = state["episodes"]["mesh"]
    assert state["status"] == "incomplete"
    assert mesh["status"] == "exhausted" and mesh["attempts"] == 4
    assert len(rows) == 1 and rows[0]["id"] == "gs"
    assert rows[0]["start"] >= max(attempt["ended_at"] for attempt in mesh["history"])


def test_port_probe_accepts_time_wait_and_refuses_live_listener(tmp_path, reserve_tcp_port):
    port = reserve_tcp_port()
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", port))
        listener.listen()
        with socket.create_connection(("127.0.0.1", port)) as client:
            accepted, _ = listener.accept()
            accepted.close()  # The server side actively closes, producing TIME_WAIT.
            assert client.recv(1) == b""
    scheduler = EpisodeScheduler(tmp_path, [], {}, validate)
    spec = ProcessSpec("server:0", "server", 0, [], ROOT, {}, port=port)
    manager = PoolSupervisor(scheduler, [spec])
    try:
        assert manager.server.address != f"127.0.0.1:{port}"
        manager._check_ports()
        with socket.socket() as live:
            live.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            live.bind(("127.0.0.1", port))
            live.listen()
            with pytest.raises(RuntimeError, match="Port .* unavailable"):
                manager._check_ports()
    finally:
        manager.server.close()
        scheduler.close()


def test_model_restart_only_releases_its_own_group(tmp_path, monkeypatch, reserve_tcp_port):
    from enactive.evaluation.online import episode_scheduler
    monkeypatch.setattr(episode_scheduler, "RETRY_DELAYS", (.01, .01, .01))
    short_process_backoff(monkeypatch)
    gate = tmp_path / "allow_publish"
    tasks = [{"key": str(i), "payload": {"publish_gate": str(gate)}, "seed": i} for i in range(6)]
    scheduler = EpisodeScheduler(tmp_path, tasks, {}, validate)
    first, second = specs(1, port=reserve_tcp_port()), specs(1, port=reserve_tcp_port())
    second[0].key = "server:1"
    second[1].key = "worker:1"
    second[1].server_key = "server:1"
    values = [first[0], second[0], first[1], second[1]]
    supervisor = PoolSupervisor(scheduler, values, poll_seconds=.02)
    inspect = supervisor._inspect
    killed = []
    deadline = time.monotonic() + 30
    def crash_once():
        assert killed or time.monotonic() < deadline, "fixture workers did not reach the publication barrier"
        running = [row for row in scheduler.state["episodes"].values() if row["status"] == "running"]
        if not killed and {row["lease"]["worker"] for row in running} == {"0", "1"}:
            killed.append(next(row["task"]["key"] for row in running if row["lease"]["worker"] == "0"))
            supervisor.processes["server:0"].send_signal(signal.SIGUSR1)
            supervisor.processes["server:0"].wait(timeout=5)
        inspect()
        if killed and "server:0" in supervisor.ready:
            # Hold unfinished work until the replacement replica is ready. A
            # fixed delay can expire while native process teardown is running.
            gate.touch()
    monkeypatch.setattr(supervisor, "_inspect", crash_once)
    try:
        supervisor.run()
        assert killed and scheduler.state["status"] == "complete"
        assert scheduler.state["episodes"][killed[0]]["attempts"] == 2
        assert scheduler.state["process_generations"]["server:0"] == 2
        assert scheduler.state["process_generations"]["server:1"] == 1
        assert scheduler.state["process_generations"]["worker:1"] == 1
    finally:
        scheduler.close()


@pytest.mark.parametrize("kind", ["worker", "server"])
def test_startup_failures_are_bounded_even_if_worker_exits_zero(tmp_path, monkeypatch, kind, reserve_tcp_port):
    short_process_backoff(monkeypatch)
    values = specs(1, "empty-worker", port=reserve_tcp_port())
    if kind == "server":
        values[0].command = [sys.executable, "-c", "raise SystemExit(17)"]
    scheduler = EpisodeScheduler(tmp_path, [{"key": "a", "payload": {}, "seed": 0}], {}, validate)
    try:
        supervisor = PoolSupervisor(scheduler, values, poll_seconds=.02)
        supervisor.run()
        assert scheduler.state["status"] == "incomplete"
        assert scheduler.state["process_failures"][kind + ":0"] == 4
        assert scheduler.state["episodes"]["a"]["attempts"] == 0
        assert all(record["closed"] for record in scheduler.state["processes"].values())
    finally:
        scheduler.close()


def test_recovery_stops_live_old_execution_before_reassigning(tmp_path, monkeypatch, reserve_tcp_port):
    from enactive.evaluation.online import episode_scheduler
    from enactive.evaluation.online.worker_resources import process_groups
    monkeypatch.setattr(episode_scheduler, "RETRY_DELAYS", (.01, .01, .01))
    tasks = [{"key": "a", "payload": {"delay": .01, "first_generation_delay": 5}, "seed": 0}]
    first = EpisodeScheduler(tmp_path, tasks, {}, validate)
    old = PoolSupervisor(first, specs(1, port=reserve_tcp_port()), poll_seconds=.02)
    for spec in old.specs.values():
        old._spawn(spec)
    deadline = time.monotonic() + 5
    while first.snapshot()["counts"].get("running") != 1 and time.monotonic() < deadline:
        time.sleep(.01)
    assert first.snapshot()["counts"].get("running") == 1
    old_group = first.state["processes"]["worker:0"]["identity"]["pgid"]
    old.server.close()
    first.close()  # Emulate a lost coordinator, leaving its children alive.
    recovered = EpisodeScheduler(tmp_path, tasks, {}, validate)
    try:
        fresh = PoolSupervisor(recovered, specs(1, port=reserve_tcp_port()), poll_seconds=.02)
        fresh.run()
        assert old_group not in process_groups()
        assert recovered.state["status"] == "complete"
        assert recovered.state["episodes"]["a"]["attempts"] == 2
    finally:
        recovered.close()
        for process in old.processes.values():
            process.wait(timeout=5)
        for log in old.logs.values():
            log.close()


def test_cleanup_failure_never_reports_clean_completion_or_frees_lease(tmp_path, monkeypatch, reserve_tcp_port):
    scheduler = EpisodeScheduler(tmp_path, [{"key": "a", "payload": {}, "seed": 0}], {}, validate)
    supervisor = PoolSupervisor(scheduler, specs(1, port=reserve_tcp_port()))
    # No real process is killed in this fault-injection case.
    supervisor.processes["worker:0"] = object()
    def stop_loop():
        raise ValueError("injected coordinator fault")
    monkeypatch.setattr(supervisor, "_inspect", stop_loop)
    monkeypatch.setattr(supervisor, "_close", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("ownership unknown")))
    try:
        with pytest.raises(RuntimeError, match="ownership unknown"):
            supervisor.run()
        assert scheduler.state["status"] == "incomplete"
        assert scheduler.state["cleanup_errors"]
        assert scheduler.state["episodes"]["a"]["status"] == "pending"
    finally:
        scheduler.close()


@pytest.mark.parametrize("failure", ["cpu_oom", "unknown_termination"])
def test_oom_or_unknown_kill_freezes_launches_but_survivor_finishes_retries(tmp_path, monkeypatch, failure, reserve_tcp_port):
    from enactive.evaluation.online import episode_scheduler
    monkeypatch.setattr(episode_scheduler, "RETRY_DELAYS", (.01, .01, .01))
    tasks = [{"key": str(i), "payload": {"delay": .2}, "seed": i} for i in range(7)]
    scheduler = EpisodeScheduler(tmp_path, tasks, {}, validate)
    supervisor = PoolSupervisor(scheduler, specs(2, port=reserve_tcp_port()), poll_seconds=.02)
    inspect = supervisor._inspect
    victim = []
    def fail_once():
        active = [row for row in scheduler.state["episodes"].values() if row["status"] == "running"]
        if not victim and len(active) == 2:
            row = next(row for row in active if row["lease"]["worker"] == "0")
            victim.append(row["task"]["key"])
            if failure == "cpu_oom":
                from enactive.core.common.episode_scheduler_protocol import SchedulerClient
                client = SchedulerClient(supervisor.server.address, scheduler.token, "0", 1)
                client.error(row["lease"], MemoryError())
            supervisor.processes["worker:0"].kill()
            supervisor.processes["worker:0"].wait(timeout=5)
        inspect()
    monkeypatch.setattr(supervisor, "_inspect", fail_once)
    try:
        supervisor.run()
        assert victim and scheduler.state["status"] == "complete"
        assert scheduler.state["resource"]["worker_launch_blocked"]
        assert scheduler.state["episodes"][victim[0]]["attempts"] == 2
        assert scheduler.state["process_generations"] == {"server:0": 1, "worker:0": 1, "worker:1": 1}
        assert all(row["status"] == "completed" for row in scheduler.state["episodes"].values())
    finally:
        scheduler.close()


def test_no_survivor_exits_incomplete_and_explicit_resume_builds_new_pool(tmp_path, monkeypatch, reserve_tcp_port):
    from enactive.evaluation.online import episode_scheduler
    monkeypatch.setattr(episode_scheduler, "RETRY_DELAYS", (.01, .01, .01))
    tasks = [{"key": "a", "payload": {"delay": .2}, "seed": 0}]
    scheduler = EpisodeScheduler(tmp_path, tasks, {}, validate)
    supervisor = PoolSupervisor(scheduler, specs(1, port=reserve_tcp_port()), poll_seconds=.02)
    inspect = supervisor._inspect
    killed = []
    def fail_once():
        if not killed and scheduler.snapshot()["counts"].get("running"):
            killed.append(True)
            supervisor.processes["worker:0"].kill()
            supervisor.processes["worker:0"].wait(timeout=5)
        inspect()
    monkeypatch.setattr(supervisor, "_inspect", fail_once)
    try:
        supervisor.run()
        assert scheduler.state["status"] == "incomplete"
        assert scheduler.state["episodes"]["a"]["attempts"] == 1
        assert not supervisor.processes
    finally:
        scheduler.close()
    resumed = EpisodeScheduler(tmp_path, tasks, {}, validate)
    try:
        fresh = PoolSupervisor(resumed, specs(2, port=reserve_tcp_port()), poll_seconds=.02)
        assert not fresh.worker_launch_blocked
        fresh.run()
        assert resumed.state["status"] == "complete"
        assert resumed.state["episodes"]["a"]["attempts"] == 2
        assert resumed.state["process_generations"]["worker:0"] == 2
    finally:
        resumed.close()


@pytest.mark.parametrize("backend", ["habitat", "evtbench"])
@pytest.mark.parametrize("failure", [
    "raise MemoryError()\n",
    "try:\n    raise RuntimeError('CUDA out of memory')\nexcept RuntimeError:\n    raise MemoryError()\n",
    "raise RuntimeError('numpy._core._exceptions._ArrayMemoryError: Unable to allocate array')\n",
])
def test_real_client_hook_startup_oom_blocks_replacement(tmp_path, backend, failure, reserve_tcp_port):
    # Execute the actual hook with a CPU-only stand-in Python entrypoint. The
    # exception occurs before START and goes through the hook's real redirection.
    native = tmp_path / "native"
    entry = native / ("scripts/eval/eval_main.py" if backend == "habitat"
                      else "scripts/entrypoints/realworld/deploy_client.py")
    entry.parent.mkdir(parents=True)
    entry.write_text(failure)
    python = native / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    values = specs(1, port=reserve_tcp_port())
    values[1].command = ["bash", str(ROOT / f"scripts/entrypoints/eval/clients/{backend}.sh")]
    values[1].environment.update(REPO_ROOT=str(native), HABITAT_ROOT=str(native), HABITAT_PYTHON=sys.executable,
                                 GPU="", PORT=str(values[0].port))
    scheduler = EpisodeScheduler(tmp_path / "run", [{"key": "a", "payload": {}, "seed": 0}], {}, validate)
    try:
        supervisor = PoolSupervisor(scheduler, values, poll_seconds=.02)
        supervisor.run()
        assert scheduler.state["status"] == "incomplete"
        assert scheduler.state["resource"]["worker_launch_blocked"]
        assert scheduler.state["process_generations"]["worker:0"] == 1
        assert scheduler.state["episodes"]["a"]["attempts"] == 0
        record = scheduler.state["processes"]["worker:0"]
        assert record["error_kind"] == "cpu_oom"
        assert "MemoryError" in Path(record["marker"]).with_name("client.log").read_text()
    finally:
        scheduler.close()


@pytest.mark.parametrize("kind", ["worker", "server"])
def test_explicit_resume_resets_startup_failure_allowance_only(tmp_path, monkeypatch, kind, reserve_tcp_port):
    short_process_backoff(monkeypatch)
    tasks = [{"key": "a", "payload": {}, "seed": 0}]
    first = EpisodeScheduler(tmp_path, tasks, {}, validate)
    values = specs(1, port=reserve_tcp_port())
    next(spec for spec in values if spec.kind == kind).command = [sys.executable, "-c", "raise SystemExit(17)"]
    try:
        PoolSupervisor(first, values, poll_seconds=.02).run()
        assert first.state["status"] == "incomplete"
        assert first.state["process_failures"][kind + ":0"] == 4
        assert first.state["episodes"]["a"]["attempts"] == 0
    finally:
        first.close()
    resumed = EpisodeScheduler(tmp_path, tasks, {}, validate)
    try:
        fresh = PoolSupervisor(resumed, specs(1, port=reserve_tcp_port()), poll_seconds=.02)
        assert resumed.state["previous_invocation"]["process_failures"][kind + ":0"] == 4
        assert resumed.state["process_failures"] == {}
        fresh.run()
        assert resumed.state["status"] == "complete"
        assert resumed.state["episodes"]["a"]["attempts"] == 1
        assert resumed.state["process_generations"][kind + ":0"] == 5
    finally:
        resumed.close()


@pytest.mark.parametrize("stage", ["popen", "bootstrap"])
def test_pre_registration_allocation_failure_also_blocks_launches(tmp_path, monkeypatch, stage, reserve_tcp_port):
    import subprocess
    scheduler = EpisodeScheduler(tmp_path, [{"key": "a", "payload": {}, "seed": 0}], {}, validate)
    supervisor = PoolSupervisor(scheduler, specs(1, port=reserve_tcp_port()))
    popen = subprocess.Popen
    def fail_before_registration(_command, **kwargs):
        if stage == "popen":
            raise MemoryError()
        return popen([sys.executable, "-c", "raise MemoryError()"], **kwargs)
    monkeypatch.setattr(subprocess, "Popen", fail_before_registration)
    try:
        supervisor._spawn(supervisor.specs["worker:0"])
        assert supervisor.worker_launch_blocked
        assert not supervisor.processes
        assert scheduler.state["episodes"]["a"]["attempts"] == 0
    finally:
        supervisor.server.close()
        scheduler.close()
