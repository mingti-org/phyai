"""SpaceSim HTTP contract tests use a local fixture, never physics or a checkpoint."""
from __future__ import annotations

import copy
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from types import SimpleNamespace
from uuid import UUID, uuid4

import numpy as np
import pytest

from enactive.core.common.wire_io import encode_image
from enactive.core.common.joint_action import joint_axis_unit
from enactive.core.config.visual_memory import normalize_visual_memory_config
from enactive.runtime.simulator import SIMULATOR_CLIENTS, create_simulator_client
from enactive.runtime.simulator.canonical import CanonicalAdapter
from enactive.runtime.simulator.continuous import joint_action_response_fields
from enactive.runtime.simulator.manipulation import ManipulationSimulatorClient
from enactive.runtime.simulator.spacesim import SpaceSimProtocolError, SpaceSimTransportError
from enactive.runtime.simulator.spacesim_profile import load_spacesim_config
from tools.ci.test_manipulation_request_scope import handler, policy_client  # noqa: F401 - shared pytest fixtures


SPACESIM_PERIOD_NS = 20_000_000
SPACESIM_PROPRIO_SCHEMA = tuple(f"joint_{index}_rad" for index in range(1, 7)) + ("gripper_opening_normalized",)
DUAL_AXES = tuple(f"{side}_{axis}" for side in ("left", "right") for axis in SPACESIM_PROPRIO_SCHEMA)
CAPTURE_AXES = (
    *(f"bottom_joint{index}_rad" for index in range(1, 7)), "axial_m", "capture_gripper_opening_normalized",
    *(f"joint{index}_rad" for index in range(1, 7)), "operating_gripper_opening_normalized",
)


@pytest.fixture
def platform(monkeypatch):
    username, password, cookie = (uuid4().hex for _ in range(3))
    monkeypatch.setenv("SPACESIM_USERNAME", username)
    monkeypatch.setenv("SPACESIM_PASSWORD", password)
    pixels = np.zeros((3, 4, 3), dtype=np.uint8)
    pixels[:] = [231, 17, 42]  # Detect BGR/RGB reversal.
    state = SimpleNamespace(
        calls=[], steps=0, frame=0, initial_time=100_000_000_000_000_001,
        available=False, success_after=None, max_steps=10000, instruction="",
        mutate=lambda path, response: response, create_status=200, step_status=200,
        wait_step=False, release_step=threading.Event(), delete_status=204, delete_body=None,
        username=username, password=password, cookie=cookie,
        robot_id="sarm_service", state_names=SPACESIM_PROPRIO_SCHEMA, action_names=SPACESIM_PROPRIO_SCHEMA,
        cameras={"base": "camera-base", "left_wrist": "camera-left_wrist"},
    )

    def snapshot(actions=None):
        success = state.available and state.success_after is not None and state.steps >= state.success_after
        identity = {"render_session_id": "render-1", "render_frame_id": str(state.frame),
                    "sim_time_ns": str(state.initial_time + state.steps * SPACESIM_PERIOD_NS)}
        response = {
            "session_id": "control-1", "success": success,
            "done": success or state.steps == state.max_steps,
            "action_steps": state.steps, "period_ns": SPACESIM_PERIOD_NS,
            "action_format": "joint_position", "action_semantics": "absolute_target", "action_dim": len(state.action_names),
            "joint_contract": {"version": 1, "robot_id": state.robot_id, "period_ns": SPACESIM_PERIOD_NS,
                               "state_axes": [{"name": name, "unit": joint_axis_unit(name)} for name in state.state_names],
                               "action_axes": [{"name": name, "unit": joint_axis_unit(name)} for name in state.action_names],
                               "cameras": dict(state.cameras)},
            "observation": {"state": [0.5 if joint_axis_unit(name) == "normalized" else 0.0
                                      for name in state.state_names], "instruction": state.instruction,
                            "task_success": success, "success_available": state.available,
                            **identity, "images": {}},
        }
        for view, camera_id in state.cameras.items():
            encoding = "png" if view == "base" else "jpeg"
            response["observation"]["images"][view] = {
                "camera_id": camera_id, "encoding": encoding,
                "data": encode_image(pixels, ext=".png" if encoding == "png" else ".jpg"),
                "width": 4, "height": 3,
            }
        if actions is not None:
            response["execution"] = {"executed_steps": len(actions), "applied_actions": copy.deepcopy(actions),
                                     "requested_actions": copy.deepcopy(actions), "action_limited": False}
        return response

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            state.calls.append(("POST", self.path, payload, self.headers.get("Cookie")))
            if self.headers.get("Origin") != state.base_url:
                self.send_error(403, "origin not allowed")
                return
            if self.path == "/api/auth/login":
                assert payload == {"username": username, "password": password}
                self.send_response(200)
                self.send_header("Set-Cookie", f"session={cookie}; HttpOnly; Path=/")
                self.end_headers()
                self.wfile.write(b'{"user":{}}')
                return
            if self.headers.get("Cookie") != f"session={cookie}":
                self.send_error(401)
                return
            if self.path == "/api/policy/sessions":
                if state.create_status != 200:
                    self.send_response(state.create_status)
                    self.end_headers()
                    self.wfile.write(password.encode())
                    return
                state.max_steps, state.instruction = payload["max_steps"], payload["instruction"]
                state.steps = 0
                response = snapshot()
            elif self.path.endswith("/reset"):
                assert payload == {}
                state.steps = 0
                state.frame += 1
                response = snapshot()
            elif self.path.endswith("/step"):
                previous = snapshot()["observation"]
                assert payload["expected_observation"] == {key: previous[key] for key in (
                    "render_session_id", "render_frame_id", "sim_time_ns")}
                assert UUID(payload["request_id"]).version == 4
                if state.step_status != 200:
                    self.send_response(state.step_status)
                    self.end_headers()
                    self.wfile.write(password.encode())  # Must not appear in the client exception.
                    return
                actions = payload["actions"]
                if state.success_after is not None:
                    actions = actions[:max(0, state.success_after - state.steps)]
                state.steps += len(actions)
                state.frame += 1
                response = snapshot(actions)
                response["execution"]["requested_actions"] = payload["actions"]
                if state.wait_step:
                    state.release_step.wait(2)
            else:
                self.send_error(404)
                return
            response = state.mutate(self.path, response)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            try:
                self.wfile.write(json.dumps(response).encode())
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def do_DELETE(self):
            state.calls.append(("DELETE", self.path, None, self.headers.get("Cookie")))
            if self.headers.get("Origin") != state.base_url:
                self.send_error(403, "origin not allowed")
                return
            assert self.headers.get("Cookie") == f"session={cookie}"
            self.send_response(state.delete_status)
            self.end_headers()
            if state.delete_body is not None:
                self.wfile.write(json.dumps(state.delete_body).encode())

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.01), daemon=True)
    thread.start()
    state.base_url = f"http://127.0.0.1:{server.server_port}"
    yield state
    state.release_step.set()
    server.shutdown()
    server.server_close()
    thread.join(timeout=2)


def make_client(platform, **options):
    config = {"base_url": platform.base_url, "instruction": "Cycle the drawer.",
              **options.pop("config", {})}
    return create_simulator_client("spacesim", env_config=json.dumps(config), num_episodes=options.pop("num_episodes", 2),
                                   trials_per_task=2, **options)


def policy_actions(actions):
    return {**joint_action_response_fields(actions, execute_horizon=len(actions), consumer="SpaceSim test"), "stop": False}


def reset_client(platform, **options):
    client = make_client(platform, **options)
    client.reset(client.episodes()[0])
    return client


def test_registry_cookie_login_canonical_rgb_and_same_session_reset(platform, tmp_path):
    client = reset_client(platform, env_seed=999, config={"record": True})
    try:
        assert "spacesim" in SIMULATOR_CLIENTS and type(client) is ManipulationSimulatorClient
        assert client.capabilities.temporal_action_chunks is False
        observation = client.prepare_observation_for_act(client.get_observation())
        assert observation["client_capabilities"]["execution_semantics"] == ["joint_action_v1"]
        assert observation["rgb"] is observation["rgb_views"]["base"]
        assert observation["rgb"][0, 0].tolist() == [231, 17, 42]
        for image in observation["rgb_views"].values():
            assert image.shape == (3, 4, 3) and image.dtype == np.uint8 and image.flags.c_contiguous
        assert observation["proprio_state"].dtype == np.float32
        assert observation["proprio_state"].shape == (7,)
        assert observation["proprio_schema"] == list(SPACESIM_PROPRIO_SCHEMA)
        assert observation["sim_time_ns"] == str(platform.initial_time)
        assert observation["completion_authority"] == "environment"
        canonical = CanonicalAdapter(debug_dir_fallback=tmp_path).parse_request({"observation": observation})
        np.testing.assert_array_equal(canonical.proprio_state, observation["proprio_state"])
        assert set(canonical.rgb_views) == {"base", "left_wrist"}
        client.reset(client.episodes()[1])
        assert platform.calls[1][2] == {"instruction": "Cycle the drawer.", "task_name": "drawer_cycle",
                                       "reset": True, "record": True, "max_steps": 10000, "idle_timeout_s": 180.0}
        assert platform.calls[2][1] == "/api/policy/sessions/control-1/reset"
        assert all("seed" not in item[2] for item in platform.calls)
        assert client.episodes()[0].extra["seed_randomization_supported"] is False
    finally:
        client.close()
    client.close()
    assert [item[0] for item in platform.calls] == ["POST", "POST", "POST", "DELETE"]
    assert platform.username not in repr(client.deployment_diagnostics())
    assert platform.password not in repr(client.deployment_diagnostics())


def test_real_step_budget_and_receipts_use_physical_rows(platform):
    client = reset_client(platform, env_max_steps=3)
    try:
        actions = [[0.1, -0.2, 0.3, 0.4, -0.5, 0.6, 0.7]] * 2
        client.apply_actions(policy_actions(actions))
        assert not client.is_done()
        assert client.drain_debug_execution_trace()["executed_steps"] == 2
        client.apply_actions(policy_actions(actions))
        assert client.is_done()
        assert len(platform.calls[-1][2]["actions"]) == 1
        info = client.termination_info()
        assert info["action_steps"] == 3 and info["reason"] == "max_steps"
        assert info["success"] is False and info["success_available"] is False
        assert client.get_observation()["sim_time_ns"] == str(platform.initial_time + 3 * SPACESIM_PERIOD_NS)
        trace = client.drain_debug_execution_trace()
        assert trace["executed_steps"] == 1 and len(trace["applied_actions"]) == 1
    finally:
        client.close()


def test_physical_history_consumes_simulation_time_not_request_latency(platform, handler, monkeypatch):  # noqa: F811
    memory = normalize_visual_memory_config({"type": "video_vit", "history": {
        "num_frames": 2, "interval_seconds": 0.02, "views": "all",
    }})
    handler._seed = 0
    handler._expected_action_shape = (2, 7)
    feature = {"shape": [7], "dimension_names": list(SPACESIM_PROPRIO_SCHEMA)}
    handler._joint_policy_modalities = {
        "state": {"joint_position": feature}, "action": {"joint_position": feature},
        "video": {view: {"fps": 50} for view in platform.cameras},
    }
    handler._visual_memory_history_config = memory["history"]
    handler.model_runtime_metadata.update(visual_memory=memory, policy_image_views=["base", "left_wrist"])
    handler.model.capabilities = replace(handler.model.capabilities, supports_observation_history=True)
    captured = []

    def build_inputs(**kwargs):
        captured.append(kwargs)
        return kwargs

    monkeypatch.setattr(handler.model, "build_policy_inputs", build_inputs)
    monkeypatch.setattr(handler.model, "decode_policy_actions", lambda *a, **k: np.zeros((2, 7), np.float32))
    # Inference latency is deliberately unrelated to the fixed 20 ms simulation cadence.
    ticks = iter(range(0, 10000, 100))
    monkeypatch.setattr("enactive.runtime.inference.manipulation.handler.time", SimpleNamespace(monotonic=lambda: next(ticks)))
    client = reset_client(platform)
    try:
        for sequence in range(2):
            observation = client.prepare_observation_for_act(client.get_observation())
            payload = {"observation": {**observation, "request_scope": "episode",
                       "client_session_id": "client", "assignment_id": "run", "env_id": "spacesim",
                       "request_id": f"frame-{sequence}", "request_sequence": sequence, "reset": sequence == 0}}
            result = handler.infer(payload)
            assert handler.infer(payload) == result
            if sequence == 0:
                client.apply_actions(policy_actions([[0.1] * 7]))
        assert len(captured) == 2
        assert handler._visual_history_clock == "timestamp_s"
        np.testing.assert_allclose(captured[-1]["visual_memory_frame_gaps"], [-1, 0], atol=1e-6)
        assert client.get_observation()["sim_time_ns"] == str(platform.initial_time + SPACESIM_PERIOD_NS)
        assert platform.calls[-1][2]["expected_observation"]["sim_time_ns"] == str(platform.initial_time)
    finally:
        client.close()


def test_early_physical_success_accepts_partial_prefix(platform):
    platform.available, platform.success_after = True, 1
    client = reset_client(platform)
    try:
        client.apply_actions(policy_actions([[0.0] * 7] * 3))
        assert client.is_done() and client.termination_info()["success"] is True
        assert client.termination_info()["action_steps"] == 1
        assert client.drain_debug_execution_trace()["executed_steps"] == 1
    finally:
        client.close()


def test_policy_stop_never_creates_success(platform):
    client = reset_client(platform)
    try:
        with pytest.raises(ValueError, match="environment success"):
            client.apply_actions({"stop": True})
        client.apply_actions({"stop": True, "high_policy_debug": {"completion_mode": "visual"}})
        assert client.is_done()
        assert client.termination_info()["success"] is False
        assert client.termination_info()["action_steps"] == 0
        assert not any(item[1].endswith("/step") for item in platform.calls)
    finally:
        client.close()

@pytest.mark.parametrize(("keys", "value"), [
    (("period_ns",), 10_000_000),
    (("period_ns",), "20000000"),
    (("session_id",), "other-session"),
    (("action_dim",), 15),
    (("action_semantics",), "relative_target"),
    (("action_steps",), 2),
    (("action_steps",), True),
    (("success",), True),
    (("done",), "false"),
    (("execution",), None),
    (("execution", "executed_steps"), 2),
    (("execution", "applied_actions"), [[0.1] * 7]),
    (("observation", "render_frame_id"), "0"),
    (("observation", "render_frame_id"), 1),
    (("observation", "render_frame_id"), "frame-1"),
    (("observation", "render_session_id"), "renderer-restarted"),
    (("observation", "sim_time_ns"), "100000000000000001"),
    (("observation", "sim_time_ns"), 20_000_000),
    (("observation", "success_available"), None),
    (("observation", "state"), [0] * 6 + [1.1]),
    (("observation", "state"), [0] * 6 + [float("nan")]),
    (("observation", "images", "left_wrist"), None),
    (("observation", "images", "base", "encoding"), "webp"),
    (("observation", "images", "base", "width"), 5),
    (("observation", "images", "base", "data"), "invalid-base64"),
    (("observation", "images", "base", "sim_time_ns"), "stale"),
])
def test_invalid_step_snapshot_fails_closed_without_retry(platform, keys, value):
    def corrupt(path, response):
        if path.endswith("/step"):
            target = response
            for key in keys[:-1]:
                target = target[key]
            target[keys[-1]] = value
        return response
    platform.mutate = corrupt
    client = reset_client(platform)
    with pytest.raises(SpaceSimProtocolError):
        client.apply_actions(policy_actions([[0.0] * 7]))
    assert platform.calls[-1][:2] == ("DELETE", "/api/policy/sessions/control-1")
    assert sum(item[1].endswith("/step") for item in platform.calls) == 1
    assert client.termination_info()["reason"] == "execution_error"
    client.close()


def test_malformed_create_snapshot_still_releases_known_session(platform):
    platform.mutate = lambda path, value: {**value, "period_ns": 1}
    client = make_client(platform)
    with pytest.raises(SpaceSimProtocolError, match="period"):
        client.reset(client.episodes()[0])
    assert platform.calls[-1][0] == "DELETE"


@pytest.mark.parametrize("status", [401, 409, 503])
def test_http_step_failure_never_refreshes_or_retries(platform, status):
    client = reset_client(platform)
    platform.step_status = status
    with pytest.raises(SpaceSimTransportError, match=f"HTTP {status}") as raised:
        client.apply_actions(policy_actions([[0.0] * 7]))
    assert platform.password not in str(raised.value)
    assert [item[1] for item in platform.calls] == [
        "/api/auth/login", "/api/policy/sessions", "/api/policy/sessions/control-1/step",
        "/api/policy/sessions/control-1",
    ]


def test_create_conflict_explains_platform_preconditions_without_echoing_body(platform):
    platform.create_status = 409
    client = make_client(platform)
    with pytest.raises(SpaceSimTransportError, match="HTTP 409.*default joint PD") as raised:
        client.reset(client.episodes()[0])
    assert platform.password not in str(raised.value)
    assert [item[1] for item in platform.calls] == ["/api/auth/login", "/api/policy/sessions"]


def test_timeout_after_execution_releases_without_replaying(platform):
    client = reset_client(platform, config={"timeout_s": 0.1})
    platform.wait_step = True
    with pytest.raises(SpaceSimTransportError, match="outcome uncertain"):
        client.apply_actions(policy_actions([[0.0] * 7]))
    platform.release_step.set()
    assert platform.steps == 1
    assert platform.calls[-1][0] == "DELETE"
    assert sum(item[1].endswith("/step") for item in platform.calls) == 1
    with pytest.raises(SpaceSimProtocolError, match="active reset"):
        client._profile.step([[0.0] * 7])


def test_release_failure_is_visible_and_close_can_be_repeated(platform):
    client = reset_client(platform)
    platform.delete_status = 503
    with pytest.raises(SpaceSimTransportError, match="HTTP 503"):
        client.close()
    platform.delete_status = 204
    client.close()
    assert sum(item[0] == "DELETE" for item in platform.calls) == 2


def test_step_and_release_failures_preserve_both_causes_without_replay(platform):
    client = reset_client(platform)
    platform.step_status, platform.delete_status = 409, 503
    with pytest.raises(SpaceSimTransportError, match="HTTP 409") as failed:
        client.apply_actions(policy_actions([[0.0] * 7]))
    assert isinstance(failed.value.__cause__, SpaceSimTransportError)
    assert "HTTP 503" in str(failed.value.__cause__)
    assert sum(item[1].endswith("/step") for item in platform.calls) == 1
    platform.delete_status = 204
    client.close()
    assert sum(item[0] == "DELETE" for item in platform.calls) == 2


@pytest.mark.parametrize("actions", [[], [[0] * 6], [[0] * 8], [[True] * 7], [["0"] * 7],
                                     [[float("inf")] * 7]])
def test_profile_rejects_invalid_actions_before_http(platform, actions):
    client = reset_client(platform)
    with pytest.raises(SpaceSimProtocolError):
        client._profile.step(actions)
    assert not any(item[1].endswith("/step") for item in platform.calls)
    assert platform.calls[-1][0] == "DELETE"


def test_shared_client_rejects_non_joint_policy_schema(platform):
    client = reset_client(platform)
    try:
        response = policy_actions([[0.0] * 7])
        response["execution_semantics"] = "canonical_relative_v1"
        with pytest.raises(ValueError, match="execution_semantics"):
            client.apply_actions(response)
        response = policy_actions([[0.0] * 7])
        response["action_reference_frame"] = "world"
        with pytest.raises(ValueError, match="action_reference_frame"):
            client.apply_actions(response)
        assert not any(item[1].endswith("/step") for item in platform.calls)
    finally:
        client.close()


def test_spacesim_bounds_are_checked_before_submitting_actions(platform):
    with pytest.raises(ValueError, match="action_execute_horizon.*100"):
        make_client(platform, action_execute_horizon=101)
    with pytest.raises(ValueError, match="env-max-steps.*100000"):
        make_client(platform, env_max_steps=100001)
    assert platform.calls == []
    client = reset_client(platform)
    client.apply_actions(policy_actions([[0.0] * 7] * 100))
    with pytest.raises(SpaceSimProtocolError, match="at most 100 actions"):
        client.apply_actions(policy_actions([[0.0] * 7] * 101))
    assert platform.steps == 100
    assert [len(item[2]["actions"]) for item in platform.calls if item[1].endswith("/step")] == [100]
    assert platform.calls[-1][0] == "DELETE"


def test_spacesim_limits_both_normalized_channels_and_keeps_policy_values(platform):
    platform.robot_id = "capture26_service"
    platform.state_names = platform.action_names = CAPTURE_AXES
    platform.cameras["right_wrist"] = "camera-right_wrist"
    client = reset_client(platform)
    try:
        action = [0.] * 15
        action[6], action[7], action[14] = 0.125, -0.125, 1.125
        client.apply_actions(policy_actions([action]))
        execution = client.drain_debug_execution_trace()
        assert execution["policy_requested_actions"] == [action]
        assert execution["requested_actions"][0][6:8] == [0.125, 0.0]
        assert execution["applied_actions"][0][14] == 1.0
    finally:
        client.close()


def test_platform_task_identifier_is_passed_through(platform):
    task_name = "benchmark/aviation_bolt_insert"
    client = reset_client(platform, config={"task_name": task_name})
    try:
        assert platform.calls[1][2]["task_name"] == task_name
        assert client.termination_info()["success_available"] is False
    finally:
        client.close()


def test_config_json_yaml_and_named_credentials(platform, tmp_path, monkeypatch):
    payload = {"base_url": platform.base_url, "instruction": "Current task", "task_name": "",
               "username_env": "CUSTOM_SPACESIM_USER", "password_env": "CUSTOM_SPACESIM_PASSWORD"}
    import yaml
    configs = [json.dumps(payload)]
    for suffix, text in ((".json", json.dumps(payload)), (".yaml", yaml.safe_dump(payload))):
        path = tmp_path / ("spacesim" + suffix)
        path.write_text(text, encoding="utf-8")
        configs.append(str(path))
    assert all(load_spacesim_config(value).task_name == "" for value in configs)
    monkeypatch.setenv("CUSTOM_SPACESIM_USER", platform.username)
    monkeypatch.setenv("CUSTOM_SPACESIM_PASSWORD", platform.password)
    client = create_simulator_client("spacesim", env_config=configs[-1], num_episodes=1)
    client.reset(client.episodes()[0])
    client.close()


@pytest.mark.parametrize("field,value", [("record", "false"), ("max_steps", 0), ("max_steps", True),
                                        ("max_steps", 100001),
                                        ("timeout_s", 0), ("timeout_s", float("nan")),
                                        ("finalization_timeout_s", 0), ("finalization_timeout_s", True),
                                        ("idle_timeout_s", 9), ("idle_timeout_s", 3601),
                                        ("instruction", ""), ("instruction", "a" * 4097),
                                        ("task_name", " drawer_cycle"), ("task_name", "a" * 129),
                                        ("username", "must-not-be-in-config")])
def test_config_rejects_ambiguous_or_unsafe_values(platform, field, value):
    payload = {"base_url": platform.base_url, "instruction": "Current task", field: value}
    with pytest.raises(ValueError):
        load_spacesim_config(json.dumps(payload))


def test_missing_auth_fails_without_creating_session(platform, monkeypatch):
    monkeypatch.delenv("SPACESIM_PASSWORD")
    client = make_client(platform)
    with pytest.raises(ValueError, match="credential environment"):
        client.reset(client.episodes()[0])
    assert platform.calls == []


def test_snapshot_identity_cannot_be_overwritten_via_canonical_observation(platform):
    client = reset_client(platform)
    try:
        observation = client.get_observation()
        observation["render_frame_id"] = "other-frame"
        client.apply_actions(policy_actions([[0.0] * 7]))
        assert platform.calls[-1][2]["expected_observation"]["render_frame_id"] == "0"
    finally:
        client.close()


def test_shared_episode_loop_uses_physical_success_and_releases(platform, tmp_path):
    from enactive.runtime.client.deploy import run_episodes

    platform.available, platform.success_after = True, 1
    client = make_client(platform)

    class RecordedPolicyFixture:
        url = "http://fixture.invalid/act"

        def act(self, observation):
            assert observation["client_capabilities"]["execution_semantics"] == ["joint_action_v1"]
            assert observation["environment_success_available"] is True
            return policy_actions([[0.0] * 7])

        def end_episode(self, **kwargs):
            return None

    summary = run_episodes(client, RecordedPolicyFixture(), tmp_path / "artifacts", save_snapshots=False)
    assert summary["backend"] == "spacesim" and summary["num_episodes"] == 2
    assert summary["num_successes"] == 2
    assert all(item["termination_info"]["action_steps"] == 1 for item in summary["episodes"])
    for episode in summary["episodes"]:
        saved = json.loads((tmp_path / "artifacts" / episode["folder"] / "client_result.json").read_text())
        receipt = saved["termination_info"]["execution"][0]
        assert receipt["requested_actions"] == [[0.0] * 7]
        assert receipt["applied_actions"] == [[0.0] * 7]
        assert receipt["action_limited"] is False
    assert platform.calls[-1][0] == "DELETE"


@pytest.mark.parametrize(("robot_id", "axis_names"), [
    ("sarm_service", SPACESIM_PROPRIO_SCHEMA), ("dual_service", DUAL_AXES), ("capture26_service", CAPTURE_AXES),
])
def test_shared_http_policy_session_runs_spacesim_without_injected_identity(
    platform, handler, policy_client, monkeypatch, tmp_path, robot_id, axis_names,  # noqa: F811
):
    from enactive.runtime.client.deploy import run_episodes

    platform.robot_id = robot_id
    platform.state_names = platform.action_names = axis_names
    if robot_id != "sarm_service":
        platform.cameras["right_wrist"] = "camera-right_wrist"
    width = len(axis_names)
    handler._expected_action_shape = (2, width)
    feature = {"dimension_names": list(axis_names), "shape": [width]}
    handler._joint_policy_modalities = {
        "state": {"joint_position": feature}, "action": {"joint_position": feature},
        "video": {view: {"fps": 50} for view in platform.cameras},
    }
    monkeypatch.setattr(handler.model, "decode_policy_actions", lambda *a, **k: np.zeros((2, width), np.float32))
    backend = make_client(platform, env_max_steps=2, config={"robot_id": robot_id})
    client, posted = policy_client
    summary = run_episodes(backend, client, tmp_path / "shared-http", save_snapshots=False)
    assert [episode["end_reason"] for episode in summary["episodes"]] == ["max_steps", "max_steps"]
    assert handler.model.calls == 4
    assert len([url for url, _ in posted if url.endswith("/episode_end")]) == 2


def test_policy_rejects_same_width_wrong_axis_order_before_physics(platform, handler, policy_client, tmp_path):  # noqa: F811
    from enactive.runtime.client.deploy import run_episodes

    platform.robot_id = "capture26_service"
    platform.state_names = platform.action_names = CAPTURE_AXES
    handler._expected_action_shape = (2, len(CAPTURE_AXES))
    handler._joint_policy_modalities = {
        "state": {"joint_position": {"shape": [15], "dimension_names": list(CAPTURE_AXES)}},
        "action": {"joint_position": {"shape": [15], "dimension_names": list(reversed(CAPTURE_AXES))}},
        "video": {"base": {"fps": 50}},
    }
    backend = make_client(platform, num_episodes=1, env_max_steps=2)
    client, _posted = policy_client
    run_episodes(backend, client, tmp_path / "axis-order", save_snapshots=False)
    assert handler.model.calls == 0
    assert not any(path.endswith("/step") for _method, path, *_rest in platform.calls)
    assert platform.calls[-1][0] == "DELETE"


@pytest.mark.parametrize("failure", ["server_error", "execution_error", "max_calls"])
def test_shared_loop_keeps_acknowledged_receipts_when_interrupted(platform, tmp_path, failure):
    from enactive.runtime.client.deploy import run_episodes

    backend = make_client(platform, num_episodes=1, env_max_steps=5)
    if failure == "max_calls":
        backend.episodes()[0].extra["max_act_calls"] = 1

    class Policy:
        url = "http://fixture.invalid/act"
        calls = 0

        def act(self, observation):
            self.calls += 1
            if self.calls == 2:
                if failure == "server_error":
                    raise RuntimeError("policy unavailable")
                platform.step_status = 503
            return policy_actions([[0.2] * 7])

        def end_episode(self, **kwargs):
            return {"status": "success"}

    output = tmp_path / "interrupted"
    summary = run_episodes(backend, Policy(), output, save_snapshots=False)
    episode = summary["episodes"][0]
    saved = json.loads((output / episode["folder"] / "client_result.json").read_text())
    assert saved["end_reason"] == failure and saved["success"] is False
    assert saved["termination_info"] == episode["termination_info"]
    assert saved["termination_info"]["action_steps"] == 1
    receipts = saved["termination_info"]["execution"]
    assert len(receipts) == 1 and receipts[0]["executed_steps"] == 1
    np.testing.assert_allclose(receipts[0]["applied_actions"], [[0.2] * 7])


@pytest.mark.parametrize("instruction_reset", [False, True])
def test_single_trial_dashboard_reset_reaches_remote_current_scene(platform, instruction_reset):
    client = reset_client(platform, num_episodes=1, env_max_steps=1)
    try:
        assert client.capabilities.episode_reset
        for revision in (1, 2):
            client.apply_actions(policy_actions([[0.0] * 7]))
            assert client.is_done()
            if instruction_reset:
                client.set_instruction_provider(lambda revision=revision: ("Run again", revision))
                observation = client.get_observation()
                assert observation["instruction"] == "Run again"
            else:
                assert client.reset_episode(client.episodes()[0])["ok"]
                observation = client.get_observation()
            assert not client.is_done() and observation["step_id"] == 0
            assert observation["simulator_episode_id"] == "control-1"
            assert observation["timestamp_s"] == platform.initial_time / 1_000_000_000
        assert sum(call[1].endswith("/reset") for call in platform.calls) == 2
    finally:
        client.close()


def test_dashboard_instruction_does_not_commit_identity_when_reset_rejected(platform, monkeypatch):
    client = reset_client(platform, num_episodes=1, env_max_steps=1)
    try:
        client.apply_actions(policy_actions([[0.0] * 7]))
        before = client.get_observation()["episode_id"]
        original_reset = client.reset_episode
        monkeypatch.setattr(client, "reset_episode", lambda spec: {"ok": False, "message": "Reset rejected"})
        client.set_instruction_provider(lambda: ("Run again", 1))
        with pytest.raises(RuntimeError, match="Reset rejected"):
            client.get_observation()
        assert client._instruction_revision == 0 and client._interactive_episode_id == ""
        assert client._observation["episode_id"] == before and client.is_done()
        monkeypatch.setattr(client, "reset_episode", original_reset)
        assert client.get_observation()["episode_id"] != before
        assert not client.is_done()
    finally:
        client.close()


def test_recorded_target_replay_uses_shared_client_and_reset(platform):
    from tools.smoke.replay_spacesim import replay_targets

    client = make_client(platform, env_max_steps=3)
    report = replay_targets(client, np.zeros((3, 7), dtype=np.float32), action_names=SPACESIM_PROPRIO_SCHEMA, chunk_size=2)
    assert report["mode"] == "recorded_target_replay"
    assert len(report["episodes"]) == 2
    assert all(item["action_steps"] == 3 and item["success"] is False for item in report["episodes"])
    assert all(item["requested_steps"] == item["executed_steps"] == 3 and item["all_targets_applied"]
               for item in report["episodes"])
    assert all(item["success_available"] is False for item in report["episodes"])
    assert sum(item[1].endswith("/reset") for item in platform.calls) == 1
    assert platform.calls[-1][0] == "DELETE"


@pytest.mark.parametrize("early_success", [False, True])
def test_replay_reports_unapplied_targets_after_normal_early_termination(platform, early_success):
    from tools.smoke.replay_spacesim import replay_targets

    if early_success:
        platform.available, platform.success_after = True, 1
    client = make_client(platform, env_max_steps=3 if early_success else 1)
    report = replay_targets(client, np.zeros((3, 7), dtype=np.float32), action_names=SPACESIM_PROPRIO_SCHEMA, chunk_size=2)
    assert report["execution_complete"] and report["close_complete"]
    for episode in report["episodes"]:
        assert episode["reason"] == ("success" if early_success else "max_steps")
        assert episode["requested_steps"] == 3 and episode["executed_steps"] == 1
        assert episode["all_targets_applied"] is False


@pytest.mark.parametrize("names", [list(SPACESIM_PROPRIO_SCHEMA), [list(SPACESIM_PROPRIO_SCHEMA)],
                                   {"axes": list(SPACESIM_PROPRIO_SCHEMA)}])
def test_lerobot_target_reader_keeps_order_and_rejects_wrong_cadence(tmp_path, names):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from tools.smoke.replay_spacesim import load_episode_targets

    (tmp_path / "meta").mkdir()
    (tmp_path / "data").mkdir()
    info = {"fps": 50, "features": {"action": {"shape": [7], "names": names}}}
    info_path = tmp_path / "meta" / "info.json"
    info_path.write_text(json.dumps(info), encoding="utf-8")
    pq.write_table(pa.table({"episode_index": [2, 2, 2, 3], "frame_index": [2, 0, 1, 0],
                            "timestamp": [0.04, 0.0, 0.02, 0.0],
                            "action": [[0.2] * 7, [0.0] * 7, [0.1] * 7, [0.8] * 7]}),
                   tmp_path / "data" / "episode.parquet")
    actions, action_names = load_episode_targets(tmp_path, 2)
    assert action_names == SPACESIM_PROPRIO_SCHEMA
    np.testing.assert_allclose(actions[:, 0], [0.0, 0.1, 0.2])
    info["fps"] = 30
    info_path.write_text(json.dumps(info), encoding="utf-8")
    with pytest.raises(ValueError, match="50 Hz"):
        load_episode_targets(tmp_path, 2)


def test_cli_help_and_dry_run_accept_registry_spacesim_config(tmp_path):
    import os
    import subprocess
    import sys

    repo = Path(__file__).resolve().parents[2]
    environment = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    help_result = subprocess.run([sys.executable, "-m", "cli", "online", "client", "--help"],
                                 cwd=repo, env=environment, capture_output=True, encoding="utf-8", check=True)
    assert "spacesim" in help_result.stdout and "--env-config" in help_result.stdout
    result = subprocess.run([sys.executable, "-m", "cli", "online", "client", "--backend", "spacesim",
                             "--env-config", "scripts/configs/simulators/spacesim__remote.yaml", "--episodes", "1",
                             "--action-chunking", "sync", "--env-max-steps", "4", "--dry-run", "--print-cmd"],
                            cwd=repo, env=environment, capture_output=True, encoding="utf-8", check=True)
    assert "--backend spacesim" in result.stdout
    assert "--env-config scripts/configs/simulators/spacesim__remote.yaml" in result.stdout
    assert "--env-max-steps 4" in result.stdout


def test_declared_limiting_preserves_actual_targets_and_requested_prefix(platform):
    def limit(path, response):
        if path.endswith("/step"):
            response["execution"]["applied_actions"] = [[0.1] * 6 + [0.4]]
            response["execution"]["action_limited"] = True
            response["observation"]["applied_action"] = [0.1] * 6 + [0.4]
        return response
    platform.mutate = limit
    client = reset_client(platform)
    try:
        client.apply_actions(policy_actions([[0.5] * 7]))
        trace = client.drain_debug_execution_trace()
        assert trace["action_limited"] is True
        np.testing.assert_allclose(trace["requested_actions"], [[0.5] * 7])
        np.testing.assert_allclose(trace["applied_actions"], [[0.1] * 6 + [0.4]])
        observation = client.prepare_observation_for_act(client.get_observation())
        np.testing.assert_allclose(observation["applied_action"], [0.1] * 6 + [0.4])
        assert observation["proprio_state"][0] == 0  # Measured joints are distinct from servo targets.
        assert observation["execution"]["applied_actions"] == trace["applied_actions"]
        assert client.termination_info()["execution"][0] == trace
    finally:
        client.close()


@pytest.mark.parametrize("field,value", [("requested_actions", [[0.7] * 7]), ("action_limited", "true"),
                                        ("requested_actions", None)])
def test_limiting_cannot_hide_wrong_requested_prefix(platform, field, value):
    def invalid(path, response):
        if path.endswith("/step"):
            response["execution"]["action_limited"] = True
            response["execution"][field] = value
        return response
    platform.mutate = invalid
    client = reset_client(platform)
    with pytest.raises(SpaceSimProtocolError):
        client.apply_actions(policy_actions([[0.0] * 7]))
    assert platform.calls[-1][0] == "DELETE"


def test_observed_servo_target_must_match_receipt(platform):
    def invalid(path, response):
        if path.endswith("/step"):
            response["observation"]["applied_action"] = [0.3] * 7
        return response
    platform.mutate = invalid
    client = reset_client(platform)
    with pytest.raises(SpaceSimProtocolError, match="disagrees"):
        client.apply_actions(policy_actions([[0.0] * 7]))
    assert platform.calls[-1][0] == "DELETE"


def test_failed_recording_finalization_is_visible_after_control_release(platform):
    client = reset_client(platform, config={"record": True})
    platform.delete_status = 200
    platform.delete_body = {"status": "closed", "recording": {"dataset_status": "failed"}}
    with pytest.raises(SpaceSimProtocolError, match="recorded dataset failed"):
        client.close()
    # Control was released even though the dataset failed. A later cleanup must
    # not repeat DELETE against an already-closed session.
    client.close()
    assert sum(item[0] == "DELETE" for item in platform.calls) == 1


def test_recorded_replay_preserves_execution_report_if_finalization_fails(platform):
    from tools.smoke.replay_spacesim import SpaceSimReplayError, replay_targets

    client = make_client(platform, env_max_steps=3, config={"record": True})
    platform.delete_status = 200
    platform.delete_body = {"status": "closed", "recording": {"dataset_status": "failed"}}
    with pytest.raises(SpaceSimReplayError) as failed:
        replay_targets(client, np.zeros((3, 7), dtype=np.float32), action_names=SPACESIM_PROPRIO_SCHEMA, chunk_size=2)
    report = failed.value.report
    assert report["execution_complete"] is True
    assert report["close_complete"] is False
    assert report["close_error"]["type"] == "SpaceSimProtocolError"
    assert len(report["episodes"]) == 2
    assert all(episode["action_steps"] == 3 for episode in report["episodes"])
    assert all(sum(item["executed_steps"] for item in episode["execution"]) == 3
               for episode in report["episodes"])


def test_recording_reset_and_close_have_separate_wait_budget(platform, monkeypatch):
    from enactive.runtime.simulator.spacesim import SpaceSimSessionClient

    remote = SpaceSimSessionClient(base_url=platform.base_url, timeout_s=7, finalization_timeout_s=19)
    calls = []
    original = remote._opener.open

    def capture_timeout(request, *, timeout):
        calls.append((request.method, request.full_url, timeout))
        return original(request, timeout=timeout)

    monkeypatch.setattr(remote._opener, "open", capture_timeout)
    remote.create({"instruction": "Test the drawer", "max_steps": 3})
    remote.reset()
    remote.close()
    assert [call[2] for call in calls] == [7, 7, 26, 19]
    assert calls[-2][1].endswith("/reset")
    assert calls[-1][0] == "DELETE"
