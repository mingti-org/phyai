from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from enactive.evaluation.online import episode_scheduler
from enactive.evaluation.online.episode_scheduler import EpisodeScheduler, SchedulerServer
from enactive.core.common.episode_scheduler_protocol import SCHEMA, SchedulerClient, atomic_json, episode_seed


def task(key):
    return {"key": key, "payload": {"id": key}, "seed": 123}


def validate(task, path):
    assert json.loads(path.read_text())["id"] == task["key"]


def test_failed_scheduler_json_write_preserves_result_and_cleans_staging(tmp_path):
    result = tmp_path / "result.json"
    atomic_json(result, {"distance": 1.0})

    with pytest.raises(ValueError, match="Out of range float"):
        atomic_json(result, {"distance": float("nan")})

    assert json.loads(result.read_text(encoding="utf-8")) == {"distance": 1.0}
    assert set(tmp_path.iterdir()) == {result}


def test_client_retains_invalid_result_for_diagnostics_without_publishing_completion(tmp_path, monkeypatch):
    result_path = tmp_path / "result.json"
    lease = {"key": "fixture", "lease_id": "fixture-lease", "result_path": str(result_path)}
    client = SchedulerClient("127.0.0.1:1", "fixture-token", "0", 1)
    monkeypatch.setattr(client, "request", lambda *args, **kwargs: pytest.fail("invalid result was acknowledged"))

    def reject(task, path):
        assert task == lease and path == result_path
        assert json.loads(path.read_text()) == {"id": "wrong"}
        raise ValueError("invalid fixture result")

    with pytest.raises(ValueError, match="invalid fixture result"):
        client.complete(lease, {"id": "wrong"}, validate_result=reject)

    assert result_path.is_file()
    assert not (tmp_path / "completion.json").exists()


def register(scheduler, worker="0", generation=1):
    scheduler.state["processes"]["worker:" + worker] = {"generation": generation, "closed": False}
    scheduler.save()


def event(scheduler, operation, lease=None, worker="0", generation=1, **payload):
    return scheduler.dispatch({"token": scheduler.token, "worker": worker, "generation": generation,
                               "operation": operation, **({"key": lease["key"], "lease_id": lease["lease_id"]}
                                                          if lease else {}), **payload})


def publish(lease, row=None):
    path = Path(lease["result_path"])
    atomic_json(path, row or {"id": lease["key"], "success": False})
    atomic_json(path.parent / "completion.json", {"schema": SCHEMA, "lease_id": lease["lease_id"],
                                                "key": lease["key"], "result_path": str(path)})


@pytest.fixture
def scheduler(tmp_path):
    value = EpisodeScheduler(tmp_path, [task(str(i)) for i in range(9)], {"model": "fixed"}, validate)
    register(value)
    yield value
    value.close()


def test_claim_and_start_are_idempotent_normal_failure_never_retried(scheduler):
    lease = event(scheduler, "claim")["task"]
    assert event(scheduler, "claim")["task"] == lease
    assert scheduler.state["episodes"][lease["key"]]["attempts"] == 0
    event(scheduler, "start", lease)
    event(scheduler, "start", lease)
    assert scheduler.state["episodes"][lease["key"]]["attempts"] == 1
    publish(lease)
    event(scheduler, "complete", lease)
    event(scheduler, "complete", lease)
    assert event(scheduler, "claim")["task"]["key"] != lease["key"]


@pytest.mark.parametrize("persistence_mode", ["snapshot", "journal"])
def test_repeated_completion_preserves_durable_commit(tmp_path, persistence_mode):
    tasks = [task("episode")]
    now = 100.0
    coordinator = EpisodeScheduler(
        tmp_path, tasks, {}, validate, clock=lambda: now, persistence_mode=persistence_mode,
    )
    try:
        register(coordinator)
        lease = event(coordinator, "claim")["task"]
        event(coordinator, "start", lease)
        publish(lease)
        ack = event(coordinator, "complete", lease)
        ledger = coordinator.journal_path if persistence_mode == "journal" else coordinator.path
        committed = ledger.read_bytes()

        now = 200.0
        assert event(coordinator, "complete", lease) == ack
        assert ledger.read_bytes() == committed
    finally:
        coordinator.close()

    resumed = EpisodeScheduler(tmp_path, tasks, {}, validate, persistence_mode=persistence_mode)
    try:
        assert resumed.state["episodes"]["episode"]["completed_at"] == 100.0
        assert resumed.result_paths() == [Path(lease["result_path"])]
    finally:
        resumed.close()


def test_retry_after_lost_ack_cannot_replace_episode_result(scheduler, monkeypatch):
    server = SchedulerServer(scheduler)
    client = SchedulerClient(server.address, scheduler.token, "0", 1)
    try:
        lease = client.claim()["task"]
        client.start(lease)
        result_path = Path(lease["result_path"])
        result = {"id": lease["key"], "success": True, "actions": (2, 0)}
        request = client.request

        def lose_ack(*args, **kwargs):
            request(*args, **kwargs)
            raise ConnectionError("fixture lost completion ACK")

        with monkeypatch.context() as temporary:
            temporary.setattr(client, "request", lose_ack)
            with pytest.raises(ConnectionError, match="lost completion ACK"):
                client.complete(lease, result)
        published = result_path.read_bytes()
        ledger = scheduler.path.read_bytes()

        with pytest.raises(ValueError, match="already published"):
            client.complete(lease, {**result, "success": False})

        assert client.complete(lease, {"actions": [2, 0], "success": True, "id": lease["key"]}) == {"ok": True}
        assert result_path.read_bytes() == published
        assert scheduler.path.read_bytes() == ledger
    finally:
        server.close()


def test_concurrent_completion_publishes_only_one_result(scheduler):
    server = SchedulerServer(scheduler)
    client = SchedulerClient(server.address, scheduler.token, "0", 1)
    try:
        lease = client.claim()["task"]
        client.start(lease)

        def complete(distance):
            try:
                client.complete(lease, {"id": lease["key"], "distance": distance})
            except ValueError as error:
                assert "already published" in str(error)
                return None
            return distance

        with ThreadPoolExecutor(max_workers=2) as pool:
            accepted = [result for result in pool.map(complete, (1.0, 2.0)) if result is not None]
        assert len(accepted) == 1
        result_path = Path(lease["result_path"])
        assert json.loads(result_path.read_bytes())["distance"] == accepted[0]
        assert scheduler.result_paths() == [result_path]
    finally:
        server.close()


def test_ledger_write_failure_keeps_published_result_for_retry(scheduler, monkeypatch):
    server = SchedulerServer(scheduler)
    client = SchedulerClient(server.address, scheduler.token, "0", 1)
    try:
        lease = client.claim()["task"]
        client.start(lease)
        path = Path(lease["result_path"])
        result = {"id": lease["key"], "success": True}

        def fail_ledger_write(path, payload):
            raise OSError("fixture ledger write failure")

        with monkeypatch.context() as temporary:
            temporary.setattr(episode_scheduler, "atomic_json", fail_ledger_write)
            with pytest.raises(RuntimeError, match="ledger write failure"):
                client.complete(lease, result)

        assert path.with_name("completion.json").is_file()
        assert json.loads(path.read_bytes()) == result
        assert client.complete(lease, result) == {"ok": True}
        assert scheduler.result_paths() == [path]
    finally:
        server.close()


@pytest.mark.parametrize("persistence_mode", ["snapshot", "journal"])
@pytest.mark.parametrize("next_request", ["complete", "claim"])
def test_completion_retry_persists_after_failed_write(
    tmp_path, monkeypatch, persistence_mode, next_request,
):
    tasks = [task("episode")]
    coordinator = EpisodeScheduler(tmp_path, tasks, {}, validate, persistence_mode=persistence_mode)
    try:
        register(coordinator)
        lease = event(coordinator, "claim")["task"]
        event(coordinator, "start", lease)
        publish(lease)

        def fail_fsync(descriptor):
            if persistence_mode == "journal":
                os.ftruncate(descriptor, os.fstat(descriptor).st_size - 5)
            raise OSError("fixture write failure")

        with monkeypatch.context() as temporary:
            temporary.setattr(os, "fsync", fail_fsync)
            with pytest.raises(OSError, match="fixture write failure"):
                event(coordinator, "complete", lease)
            with pytest.raises(OSError, match="fixture write failure"):
                event(coordinator, next_request, lease if next_request == "complete" else None)

        if next_request == "complete":
            assert event(coordinator, "complete", lease) == {"ok": True}
        else:
            assert event(coordinator, "claim")["reason"] == "finished"
    finally:
        coordinator.close()

    resumed = EpisodeScheduler(tmp_path, tasks, {}, validate, persistence_mode=persistence_mode)
    try:
        assert resumed.result_paths() == [Path(lease["result_path"])]
        assert resumed.state["episodes"]["episode"]["attempts"] == 1
    finally:
        resumed.close()


def test_parallel_claims_are_exclusive(scheduler):
    for index in range(9):
        register(scheduler, str(index))
    with ThreadPoolExecutor(max_workers=9) as pool:
        leases = list(pool.map(lambda i: event(scheduler, "claim", worker=str(i))["task"], range(9)))
    assert len({lease["key"] for lease in leases}) == 9


def test_fast_worker_claims_more_work_while_another_episode_is_running(scheduler):
    register(scheduler, "slow")
    slow = event(scheduler, "claim", worker="slow")["task"]
    event(scheduler, "start", slow, worker="slow")
    processed = []
    for _ in range(3):
        lease = event(scheduler, "claim")["task"]
        event(scheduler, "start", lease)
        publish(lease)
        event(scheduler, "complete", lease)
        processed.append(lease["key"])
    assert len(set(processed)) == 3 and slow["key"] not in processed
    assert scheduler.state["episodes"][slow["key"]]["status"] == "running"


def test_claim_prefers_loaded_scene_without_stranding_other_scenes(scheduler):
    for index, row in enumerate(scheduler.state["episodes"].values()):
        row["task"]["payload"]["scene_path"] = "other" if index < 7 else "loaded"
    for expected in ("7", "8", "0"):
        lease = event(scheduler, "claim", scene_path="loaded")["task"]
        assert lease["key"] == expected
        event(scheduler, "start", lease)
        publish(lease)
        event(scheduler, "complete", lease)


def test_scene_recycle_is_sticky_and_leaves_next_task_unleased_after_resume(tmp_path):
    tasks = [{"key": key, "payload": {"scene_path": scene}, "seed": 0}
             for key, scene in (("a1", "a"), ("a2", "a"), ("b", "b"))]
    scheduler = EpisodeScheduler(tmp_path, tasks, {}, validate)
    try:
        register(scheduler)
        for key in ("a1", "a2"):
            lease = event(scheduler, "claim", scene_path="a", recycle_on_scene_change=True)["task"]
            assert lease["key"] == key
            event(scheduler, "start", lease)
            # Recycling cannot interrupt a still-owned episode, even on a repeated claim.
            assert event(scheduler, "claim", scene_path="other", recycle_on_scene_change=True)["task"] == lease
            publish(lease)
            event(scheduler, "complete", lease)
        before = json.dumps(scheduler.state["episodes"], sort_keys=True)
        fairness = scheduler.state["prefer_retry"]
        stop = event(scheduler, "claim", scene_path="a", recycle_on_scene_change=True)
        assert stop == {"ok": True, "stop": True, "reason": "scene_change"}
        assert json.dumps(scheduler.state["episodes"], sort_keys=True) == before
        assert scheduler.state["prefer_retry"] == fairness
        assert event(scheduler, "claim") == stop  # The stop response may have been lost.
    finally:
        scheduler.close()
    scheduler = EpisodeScheduler(tmp_path, tasks, {}, validate)
    try:
        assert event(scheduler, "claim") == stop
        register(scheduler, generation=2)
        lease = event(scheduler, "claim", generation=2, recycle_on_scene_change=True)["task"]
        assert lease["key"] == "b" and scheduler.state["episodes"]["b"]["attempts"] == 0
        assert len(scheduler.result_paths()) == 2
    finally:
        scheduler.close()


def test_scene_recycle_preserves_due_retry_preference_and_stage_barrier(tmp_path):
    tasks = [{"key": key, "payload": {"scene_path": scene, "scheduling_stage": stage}, "seed": 0}
             for key, scene, stage in (("retry", "b", 0), ("fresh", "a", 0), ("gs", "a", 1))]
    scheduler = EpisodeScheduler(tmp_path, tasks, {}, validate, clock=lambda: 100.)
    try:
        register(scheduler)
        retry = event(scheduler, "claim")["task"]
        event(scheduler, "start", retry)
        scheduler.release_dead_worker("0", 1, "crash")
        scheduler.clock = lambda: 200.
        assert scheduler.state["prefer_retry"]
        stop = event(scheduler, "claim", scene_path="a", recycle_on_scene_change=True)
        assert stop["reason"] == "scene_change"  # Do not skip the retry just to retain scene a.
        assert scheduler.state["prefer_retry"]
        register(scheduler, generation=2)
        lease = event(scheduler, "claim", generation=2, recycle_on_scene_change=True)["task"]
        assert lease["key"] == "retry"
        event(scheduler, "start", lease, generation=2)
        register(scheduler, "1")
        fresh = event(scheduler, "claim", worker="1", scene_path="a", recycle_on_scene_change=True)["task"]
        event(scheduler, "start", fresh, worker="1")
        publish(fresh)
        event(scheduler, "complete", fresh, worker="1")
        assert "wait_seconds" in event(scheduler, "claim", worker="1", scene_path="a",
                                       recycle_on_scene_change=True)
        assert scheduler.state["episodes"]["gs"]["status"] == "pending"
    finally:
        scheduler.close()


def test_start_before_publish_and_foreign_token_rejected(scheduler):
    lease = event(scheduler, "claim")["task"]
    publish(lease)
    with pytest.raises(ValueError, match="START"):
        event(scheduler, "complete", lease)
    with pytest.raises(ValueError, match="token"):
        scheduler.dispatch({"token": "wrong"})
    with pytest.raises(ValueError, match="stale"):
        event(scheduler, "start", {**lease, "lease_id": "stale"})


def test_started_attempt_cap_survives_restart_and_unstarted_lease_is_free(tmp_path):
    now = [1.0]
    tasks = [task("a")]
    for attempt in range(4):
        scheduler = EpisodeScheduler(tmp_path, tasks, {}, validate, clock=lambda: now[0])
        register(scheduler, generation=attempt + 1)
        if attempt == 0:
            lease = event(scheduler, "claim")["task"]
            scheduler.release_dead_worker("0", 1, "before START")
            assert scheduler.state["episodes"]["a"]["attempts"] == 0
        lease = event(scheduler, "claim", generation=attempt + 1)["task"]
        event(scheduler, "start", lease, generation=attempt + 1)
        scheduler.release_dead_worker("0", attempt + 1, "native crash")
        assert scheduler.state["episodes"]["a"]["attempts"] == attempt + 1
        now[0] += 100
        scheduler.close()
    scheduler = EpisodeScheduler(tmp_path, tasks, {}, validate)
    assert scheduler.state["episodes"]["a"]["status"] == "exhausted"
    assert scheduler.snapshot()["finished"]
    scheduler.close()


def test_commit_before_ack_is_recovered_without_rerun(scheduler):
    lease = event(scheduler, "claim")["task"]
    event(scheduler, "start", lease)
    publish(lease)
    scheduler.recover_published("0", 1)
    scheduler.release_dead_worker("0", 1, "lost ACK")
    assert scheduler.state["episodes"][lease["key"]]["status"] == "completed"
    assert len(scheduler.result_paths()) == 1


def test_due_retries_and_fresh_tasks_alternate(scheduler):
    scheduler.clock = lambda: 1000
    lease = event(scheduler, "claim")["task"]
    event(scheduler, "start", lease)
    scheduler.release_dead_worker("0", 1, "crash")
    scheduler.clock = lambda: 2000
    retry = event(scheduler, "claim")["task"]
    assert retry["key"] == lease["key"]
    event(scheduler, "start", retry)
    scheduler.release_dead_worker("0", 1, "second crash")
    scheduler.clock = lambda: 3000
    assert event(scheduler, "claim")["task"]["key"] != lease["key"]


def test_contract_change_and_second_coordinator_rejected(scheduler, tmp_path):
    with pytest.raises(BlockingIOError):
        EpisodeScheduler(tmp_path, [task("other")], {}, validate)
    scheduler.close()
    with pytest.raises(ValueError, match="mismatch"):
        EpisodeScheduler(tmp_path, [task("other")], {}, validate)


def test_old_output_has_no_invented_attempt_ledger(tmp_path):
    atomic_json(tmp_path / "run_manifest.json", {"status": "complete"})
    with pytest.raises(ValueError, match="static Run"):
        EpisodeScheduler(tmp_path, [task("0")], {}, validate)


def test_invalid_episode_is_not_requeued_and_late_generation_is_rejected(scheduler):
    lease = event(scheduler, "claim")["task"]
    event(scheduler, "start", lease)
    event(scheduler, "error", lease, invalid=True, error="bad dataset identity")
    event(scheduler, "error", lease, error="generic outer exception")
    scheduler.release_dead_worker("0", 1, "exit")
    assert scheduler.state["episodes"][lease["key"]]["status"] == "invalid"
    register(scheduler, generation=2)
    with pytest.raises(ValueError, match="generation"):
        event(scheduler, "complete", lease)


def test_episode_seed_is_stable_and_has_no_worker_or_attempt_inputs():
    value = episode_seed(7, "dataset", ["scene", "episode"])
    assert 0 <= value < 2**32
    assert value == episode_seed(7, "dataset", ["scene", "episode"])
    assert value != episode_seed(7, "dataset", ["scene", "another"])


@pytest.mark.parametrize("stage", [-1, True, 1.5, "1", None])
def test_invalid_scheduling_stage_rejected_before_ledger(tmp_path, stage):
    with pytest.raises(ValueError, match="scheduling_stage"):
        EpisodeScheduler(tmp_path, [{"key": "a", "payload": {"scheduling_stage": stage}}], {}, validate)
    assert not (tmp_path / "scheduler_state.json").exists()


def test_stage_barrier_includes_leases_running_and_future_retries_after_resume(tmp_path):
    tasks = [{"key": "gs", "payload": {"scheduling_stage": 1, "scene_path": "loaded"}},
             {"key": "mesh", "payload": {"scheduling_stage": 0}}]
    now = [10.]
    scheduler = EpisodeScheduler(tmp_path, tasks, {}, validate, clock=lambda: now[0])
    try:
        register(scheduler)
        register(scheduler, "1")
        mesh = event(scheduler, "claim")["task"]
        assert mesh["key"] == "mesh"
        assert event(scheduler, "claim")["task"] == mesh
        assert "wait_seconds" in event(scheduler, "claim", worker="1", scene_path="loaded")
        event(scheduler, "start", mesh)
        assert "wait_seconds" in event(scheduler, "claim", worker="1")
        scheduler.release_dead_worker("0", 1, "crash")
        assert "wait_seconds" in event(scheduler, "claim", worker="1")
    finally:
        scheduler.close()
    scheduler = EpisodeScheduler(tmp_path, tasks, {}, validate, clock=lambda: now[0])
    try:
        assert "wait_seconds" in event(scheduler, "claim", worker="1")
        now[0] += 6
        retry = event(scheduler, "claim", worker="1")["task"]
        assert retry["key"] == "mesh" and retry["lease_id"] != mesh["lease_id"]
        event(scheduler, "start", retry, worker="1")
        publish(retry)
        scheduler.recover_published("1", 1)
        scheduler.release_dead_worker("1", 1, "complete RPC lost")
        assert event(scheduler, "claim")["task"]["key"] == "gs"
        assert len(scheduler.result_paths()) == 1
    finally:
        scheduler.close()


@pytest.mark.parametrize("terminal", ["invalid", "exhausted"])
def test_terminal_failure_releases_next_stage_without_completed_result(tmp_path, terminal):
    tasks = [{"key": "mesh", "payload": {}}, {"key": "gs", "payload": {"scheduling_stage": 1}}]
    scheduler = EpisodeScheduler(tmp_path, tasks, {}, validate)
    try:
        register(scheduler)
        lease = event(scheduler, "claim")["task"]
        event(scheduler, "start", lease)
        if terminal == "invalid":
            event(scheduler, "error", lease, invalid=True)
        else:
            scheduler.state["episodes"]["mesh"]["attempts"] = 4
        scheduler.release_dead_worker("0", 1, "failed")
        assert scheduler.state["episodes"]["mesh"]["status"] == terminal
        assert event(scheduler, "claim")["task"]["key"] == "gs"
        assert scheduler.result_paths() == []
    finally:
        scheduler.close()


def test_stage_zero_default_and_scene_preference_keep_retry_fairness(tmp_path):
    tasks = [{"key": "bare"}, {"key": "fresh", "payload": {"scene_path": "loaded"}},
             {"key": "gs", "payload": {"scheduling_stage": 1, "scene_path": "loaded"}}]
    now = [0.]
    scheduler = EpisodeScheduler(tmp_path, tasks, {}, validate, clock=lambda: now[0])
    try:
        register(scheduler)
        lease = event(scheduler, "claim")["task"]
        assert lease["key"] == "bare"
        event(scheduler, "start", lease)
        scheduler.release_dead_worker("0", 1, "retry")
        now[0] += 100
        retry = event(scheduler, "claim", scene_path="loaded")["task"]
        assert retry["key"] == "bare", "scene preference must not bypass the retry queue"
        event(scheduler, "start", retry)
        scheduler.release_dead_worker("0", 1, "retry again")
        now[0] += 100
        assert event(scheduler, "claim", scene_path="loaded")["task"]["key"] == "fresh"
    finally:
        scheduler.close()
def test_journal_mode_replays_uncheckpointed_episode_and_process_updates(tmp_path):
    tasks = [task("a"), task("b")]
    first = EpisodeScheduler(tmp_path, tasks, {"mode": "journal"}, validate, persistence_mode="journal")
    register(first)
    lease = event(first, "claim")["task"]
    event(first, "start", lease)
    event(first, "error", lease, error="native unavailable")
    snapshot = json.loads((tmp_path / "scheduler_state.json").read_text())
    assert snapshot["episodes"]["a"]["status"] == "pending"
    assert (tmp_path / "scheduler_journal.jsonl").stat().st_size > 0
    first.close()

    resumed = EpisodeScheduler(tmp_path, tasks, {"mode": "journal"}, validate, persistence_mode="journal")
    assert resumed.state["episodes"]["a"]["status"] == "running"
    assert resumed.state["episodes"]["a"]["error"] == "native unavailable"
    assert resumed.state["processes"]["worker:0"]["generation"] == 1
    resumed.checkpoint()
    resumed.close()
    checkpoint = json.loads((tmp_path / "scheduler_state.json").read_text())
    assert checkpoint["episodes"]["a"]["status"] == "running"
    assert (tmp_path / "scheduler_journal.jsonl").read_text() == ""


def test_journal_mode_truncates_torn_tail_before_later_appends(tmp_path):
    tasks = [task("a")]
    first = EpisodeScheduler(tmp_path, tasks, {}, validate, persistence_mode="journal")
    first.state["resource"]["before"] = True
    first.save()
    first.close()
    journal = tmp_path / "scheduler_journal.jsonl"
    with journal.open("ab") as stream:
        stream.write(b'{"schema":"enactive_episode_scheduler_journal_v1","sequence":2')

    resumed = EpisodeScheduler(tmp_path, tasks, {}, validate, persistence_mode="journal")
    assert resumed.state["resource"]["before"] is True
    resumed.state["resource"]["after"] = True
    resumed.save()
    resumed.close()

    again = EpisodeScheduler(tmp_path, tasks, {}, validate, persistence_mode="journal")
    assert again.state["resource"] == {"before": True, "after": True}
    again.close()


def test_snapshot_resume_as_journal_preserves_committed_results_and_leases(tmp_path):
    tasks = [task('done'), task('pending')]
    old = EpisodeScheduler(tmp_path, tasks, {}, validate)
    register(old)
    lease = event(old, 'claim')['task']
    event(old, 'start', lease)
    publish(lease)
    event(old, 'complete', lease)
    old.close()

    resumed = EpisodeScheduler(tmp_path, tasks, {}, validate, persistence_mode='journal')
    assert resumed.state['episodes']['done']['status'] == 'completed'
    pending = event(resumed, 'claim')['task']
    assert pending['key'] == 'pending'
    event(resumed, 'start', pending)
    resumed.close()

    replayed = EpisodeScheduler(tmp_path, tasks, {}, validate, persistence_mode='journal')
    assert replayed.state['episodes']['done']['lease'] == lease
    assert replayed.state['episodes']['pending']['lease'] == pending
    assert replayed.state['episodes']['pending']['status'] == 'running'
    assert len(replayed.result_paths()) == 1
    replayed.close()


def test_snapshot_resume_keeps_committed_journal_results_and_newer_state(tmp_path):
    tasks = [task("done"), task("pending")]
    initial = EpisodeScheduler(tmp_path, tasks, {}, validate, persistence_mode="journal")
    try:
        register(initial)
        done = event(initial, "claim")["task"]
        event(initial, "start", done)
        publish(done)
        event(initial, "complete", done)
        initial.state["resource"]["worker_launch_blocked"] = True
        initial.save()
    finally:
        initial.close()

    resumed = EpisodeScheduler(tmp_path, tasks, {}, validate, persistence_mode="snapshot")
    try:
        assert resumed.result_paths() == [Path(done["result_path"])]
        pending = event(resumed, "claim")["task"]
        assert pending["key"] == "pending"
        event(resumed, "start", pending)
        resumed.state["resource"]["worker_launch_blocked"] = False
        resumed.save()
    finally:
        resumed.close()

    replayed = EpisodeScheduler(tmp_path, tasks, {}, validate, persistence_mode="journal")
    try:
        assert replayed.result_paths() == [Path(done["result_path"])]
        assert event(replayed, "claim")["task"] == pending
        assert replayed.state["resource"]["worker_launch_blocked"] is False
    finally:
        replayed.close()
