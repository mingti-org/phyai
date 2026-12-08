from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
import time
from types import SimpleNamespace

from fastapi.testclient import TestClient
import numpy as np
import pytest

from enactive.runtime.client.dashboard import Dashboard
from enactive.runtime.simulator.arx_rlt import ArxRLTExecutor, RLTControlSuperseded, validate_executor_url


class FakeRobot:
    chunk_execute_horizon = 2
    motion_enabled = True
    config = SimpleNamespace(model_hz=30)

    def __init__(self, directory: Path):
        self.config_path = directory / "robot.yaml"
        self.config_path.write_text("test robot\n")
        self.targets = []
        self.barriers = 0
        self.stale = False
        self.enabled = True

    def get_observation(self, *, fresh):
        assert fresh
        requested = time.monotonic()
        received = requested - 1 if self.stale else requested + 0.001
        return {
            "proprio_state": np.zeros(14, dtype=np.float32),
            "rgb_views": {key: np.zeros((2, 3, 3), dtype=np.uint8) for key in ("base", "left_wrist", "right_wrist")},
            "sensor_timestamps": {
                key: received
                for key in ("image:base", "image:left_wrist", "image:right_wrist", "joint:left", "joint:right")
            },
            "observation_requested_at": requested,
            "observation_captured_at": requested + 0.002,
        }

    def rlt_continuation_ready(self):
        return self.enabled

    def quiesce_rlt(self):
        self.barriers += 1

    def execute_rlt_step(self, target, *, trajectory_id):
        self.targets.append((target.tolist(), trajectory_id))
        return {"executed_steps": 1, "last_joint_target": target.tolist(), "completed_at": time.monotonic()}


@pytest.fixture
def paused_executor(tmp_path):
    token_file = tmp_path / "token"
    token_file.write_text("a" * 40)
    token = {"Authorization": f"Bearer {token_file.read_text()}"}
    robot = FakeRobot(tmp_path)
    claims = []
    dashboard = Dashboard(host="127.0.0.1", autostart=False)
    executor = ArxRLTExecutor(robot, idle=dashboard.rlt_executor_idle, on_claim=lambda: claims.append(True),
                              token_file=token_file)
    dashboard.set_rlt_executor(executor)
    wait = threading.Thread(target=dashboard.wait_until_running, daemon=True)
    wait.start()
    try:
        with TestClient(dashboard._app()) as http:
            yield robot, executor, dashboard, claims, http, token
    finally:
        dashboard.set_running(True)
        wait.join(timeout=2)
        assert not wait.is_alive()


def post(http, token, operation, *, owner="local-owner", request_id="unique-request", **body):
    return http.post(f"/rlt/{operation}", json={"owner": owner, "request_id": request_id, **body}, headers=token)


def event_for(episode):
    return {"schema": "rlt_end_event_v1", "episode_id": episode, "event_id": "episode-result"}


def test_authenticated_continue_uses_current_pose_and_pairs_ending(paused_executor):
    robot, executor, _, claims, http, token = paused_executor
    assert http.get("/rlt/health").status_code == 401
    assert not http.get("/rlt/health", headers=token).json()["leased"]
    assert post(http, token, "claim").json()["leased"]
    assert claims == [True]
    refused = http.post("/control", json={"action": "run"})
    assert refused.status_code == 409
    continuation = post(http, token, "continue").json()
    assert robot.targets == [] and robot.barriers == 0

    identity = {name: continuation[name] for name in ("episode_id", "control_generation")}
    payload = {**identity, "actions": [[0.1] * 14, [0.2] * 14]}
    result = post(http, token, "execute", request_id="action-request", **payload).json()
    assert result["valid_count"] == 2 and result["q_eligible"]
    assert result["robot_targets"] == result["actions"]
    assert len({trajectory for _, trajectory in robot.targets}) == 1
    assert post(http, token, "execute", request_id="action-request", **payload).json() == result
    assert len(robot.targets) == 2
    assert post(http, token, "execute", request_id="action-request", **{**payload, "actions": [[0.4] * 14]}).status_code == 409

    end = post(http, token, "end", event=event_for(identity["episode_id"])).json()
    assert end["status"] == "observed" and end["result_id"] == result["result_id"]
    assert end["execution_authority"] == result["execution_authority"]
    assert post(http, token, "end", event=event_for(identity["episode_id"])).json() == end
    assert post(http, token, "release").json()["leased"] is False
    assert not executor.health()["active"]


def test_rejects_stale_terminal_feedback_and_preserves_stop(paused_executor):
    robot, executor, _, _, http, token = paused_executor
    post(http, token, "claim").raise_for_status()
    continuation = post(http, token, "continue").json()
    current = {name: continuation[name] for name in ("episode_id", "control_generation")}
    post(http, token, "execute", request_id="test-request", actions=[[0.0] * 14], **current).raise_for_status()
    robot.stale = True
    end = post(http, token, "end", event=event_for(current["episode_id"])).json()
    assert end["status"] == "missing" and end["result_id"] is None
    assert http.post("/control", json={"action": "stop"}).status_code == 200
    assert not executor.health()["leased"]


def test_end_fences_an_execute_queued_behind_a_committed_step(paused_executor):
    robot, executor, _, _, http, token = paused_executor
    post(http, token, "claim").raise_for_status()
    continuation = post(http, token, "continue").json()
    current = {name: continuation[name] for name in ("episode_id", "control_generation")}
    entered, allow_finish = threading.Event(), threading.Event()
    do_step = robot.execute_rlt_step

    def execute_step(target, *, trajectory_id):
        entered.set()
        if not allow_finish.wait(5):
            raise TimeoutError("test did not finish an in-flight step")
        return do_step(target, trajectory_id=trajectory_id)

    robot.execute_rlt_step = execute_step

    def send(operation, request_id, **body):
        return executor.submit(operation, {"owner": "local-owner", "request_id": request_id, **body}, timeout=5)

    with ThreadPoolExecutor(max_workers=3) as pool:
        running = pool.submit(send, "execute", "action-request", actions=[[0.1] * 14] * 2, **current)
        try:
            assert entered.wait(2)
            queued = pool.submit(send, "execute", "later-request", actions=[[0.2] * 14], **current)
            stopping = pool.submit(send, "end", "ending-request", event=event_for(current["episode_id"]))
            deadline = time.monotonic() + 2
            while not executor._end_pending and time.monotonic() < deadline:
                time.sleep(0.005)
            assert executor._end_pending
        finally:
            allow_finish.set()
        assert running.result()["valid_count"] == 1
        with pytest.raises(RLTControlSuperseded):
            queued.result()
        assert stopping.result()["result_id"] == "action-request"
    assert len(robot.targets) == 1


@pytest.mark.parametrize("transition", ["expiry", "release", "hold", "failed_takeover", "timed_out_takeover"])
def test_teaching_exit_stays_fenced_until_worker_confirms(paused_executor, transition):
    robot, executor, _, _, http, token = paused_executor
    teaching = False
    exit_attempted, allow_exit, entered, finish_enter = [threading.Event() for _ in range(4)]

    def set_teaching(enabled):
        nonlocal teaching
        if enabled:
            teaching = True
            if transition == "failed_takeover":
                raise RuntimeError("worker lost the teaching acknowledgement")
            if transition == "timed_out_takeover":
                entered.set()
                assert finish_enter.wait(5)
        else:
            assert robot.barriers >= 2
            exit_attempted.set()
            if not allow_exit.is_set():
                raise RuntimeError("joint feedback temporarily unavailable")
            teaching = False

    robot.rlt_takeover_supported = lambda: True
    robot.set_rlt_teaching = set_teaching
    post(http, token, "claim").raise_for_status()
    start = post(http, token, "continue").json()
    identity = {name: start[name] for name in ("episode_id", "control_generation")}
    if transition == "timed_out_takeover":
        with ThreadPoolExecutor(max_workers=1) as pool:
            takeover = pool.submit(
                executor.submit, "takeover", {"owner": "local-owner", "request_id": "fixture-timeout", **identity},
                timeout=0.5,
            )
            try:
                assert entered.wait(2)
                with pytest.raises(RuntimeError, match="request timed out"):
                    takeover.result(timeout=2)
                assert executor.health()["teaching"] and teaching
            finally:
                finish_enter.set()
    else:
        takeover = post(http, token, "takeover", **identity)
        assert takeover.status_code == (409 if transition == "failed_takeover" else 200)
        if transition == "expiry":
            with executor._lock:
                executor._expiry = time.monotonic() - 1
        elif transition in {"hold", "release"}:
            assert post(http, token, transition).status_code == 409

    try:
        assert exit_attempted.wait(2)
        assert teaching and executor.health()["teaching"]
        assert executor.health()["leased"] is (transition == "hold")
        assert not executor.health()["active"]
        assert post(http, token, "claim").status_code == 409
        assert post(http, token, "continue").status_code == 409
        assert post(http, token, "execute", actions=[[0.1] * 14], **identity).status_code == 409
        assert http.post("/control", json={"action": "run"}).status_code == 409
    finally:
        allow_exit.set()

    deadline = time.monotonic() + 4
    while executor.health()["teaching"] and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not teaching and not executor.health()["teaching"]
    if transition != "hold":
        post(http, token, "claim", owner="next-owner").raise_for_status()
    next_episode = post(http, token, "continue", owner="local-owner" if transition == "hold" else "next-owner")
    next_episode.raise_for_status()
    assert next_episode.json()["control_generation"] > start["control_generation"]
    assert not robot.targets


def test_native_teaching_exit_needs_fresh_feedback_from_both_arms_without_cameras(monkeypatch):
    from enactive.runtime.simulator import arx_worker

    runtime = object.__new__(arx_worker.Ros2ArxRuntime)
    runtime.config = {"teaching_interface": "controller_services", "observation_timeout_s": 0}
    runtime.motion_enabled, runtime.enabled_arms, runtime.np = True, ("left", "right"), np
    runtime._teaching, runtime._trajectory_id, runtime._trajectory_target = True, None, None
    runtime._condition = threading.Condition()
    runtime._joint_positions = {"left": np.ones(7), "right": np.full(7, 2)}
    runtime._received_at = {"joint:left": 11.0, "joint:right": 9.0}
    calls = []
    monkeypatch.setattr(arx_worker, "time", SimpleNamespace(monotonic=lambda: 10.0))
    runtime._call_teaching_services = calls.append
    runtime._publish = lambda positions: calls.append(positions.tolist())

    with pytest.raises(RuntimeError, match="joint feedback"):
        runtime.set_teaching(False)
    assert runtime._teaching and not calls

    runtime._received_at["joint:right"] = 11.0
    assert runtime.set_teaching(False) == {"teaching": False}
    assert calls == ["remember_fold", [1.0] * 7 + [2.0] * 7]


@pytest.mark.parametrize("origin", ["https://127.0.0.1:9001", "http://example.com:9001", "http://127.0.0.1:9001/path"])
def test_remote_client_requires_loopback_origin(origin):
    with pytest.raises(ValueError, match="loopback"):
        validate_executor_url(origin)
