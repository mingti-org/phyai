"""ARX transport and closed-loop contracts; no ROS installation or robot required."""

from __future__ import annotations

from dataclasses import replace
import io
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
import yaml

from enactive.runtime.simulator import SIMULATOR_CLIENTS, create_simulator_client
from enactive.runtime.simulator.arx import (
    ARX_DEFAULT_CONFIG,
    ArxSimulatorClient,
    _ArxWorkerProcess,
    build_arx_reset_path,
    load_arx_config,
    validate_arx_action_response,
    validate_arx_driver_wiring,
)
from enactive.core.common.framed_pickle import read_framed_pickle, write_framed_pickle
from enactive.runtime.simulator.arx_worker import (
    Ros2ArxRuntime,
    build_joint_control_message,
    build_robot_status_command,
    decode_compressed_image,
    ordered_joint_positions,
)
from enactive.runtime.simulator.continuous import CONTINUOUS_SCHEMA_VERSION, JOINT_ACTION_FORMAT, JOINT_EXECUTION_SEMANTICS

ROOT = Path(__file__).resolve().parents[2]
AC_ONE_CONFIG = ROOT / "scripts/configs/robots/arx__ac_one.yaml"


class FakeWorker:
    def __init__(self, *, python, config, motion_enabled):
        self.motion_enabled = motion_enabled
        self.requests = []
        self.closed = False
        self.state = np.full(14, 0.2, dtype=np.float32)
        self.state[[6, 13]] = 1.0 if config.robot_model == "x5_2023" else -1.0

    def request(self, command):
        self.requests.append(command)
        if command["command"] == "observe":
            result = {
                "images": {
                    key: np.full((8, 10, 3), i, dtype=np.uint8)
                    for i, key in enumerate(("base", "left_wrist", "right_wrist"))
                },
                "joint_positions": self.state.copy(),
                "sensor_timestamps": {"left": 1.0, "right": 1.0},
            }
            if command.get("fresh"):
                result.update(
                    observation_requested_at=2.0,
                    observation_captured_at=4.0,
                    sensor_timestamps={
                        key: 3.0
                        for key in ("image:base", "image:left_wrist", "image:right_wrist", "joint:left", "joint:right")
                    },
                )
            return result
        if command["command"] == "execute":
            assert self.motion_enabled
            values = np.asarray(command["joint_targets"])
            self.state = values[-1].copy()
            result = {
                "executed_steps": len(values),
                "feedback_trace": [
                    {
                        "target_index": len(values),
                        "positions": self.state.tolist(),
                        "timestamps": {"left": 1.0, "right": 1.0},
                    }
                ],
            }
            if command.get("trajectory_id"):
                result.update(last_joint_target=self.state.tolist(), started_at=2.0, completed_at=3.0)
            return result
        if command["command"] == "quiesce":
            return {"quiescent": True}
        if command["command"] == "hold":
            return {"held": self.motion_enabled}
        raise AssertionError(command)

    def close(self):
        self.closed = True


def response(state, *, horizon=10, execute=5):
    actions = np.tile(state, (horizon, 1)).astype(np.float32)
    actions += np.arange(1, horizon + 1, dtype=np.float32)[:, None] * 0.01
    return {
        "schema_version": CONTINUOUS_SCHEMA_VERSION,
        "control_mode": "continuous",
        "stop": False,
        "action_horizon": horizon,
        "valid_action_dim": 14,
        "execution_semantics": JOINT_EXECUTION_SEMANTICS,
        "action_format": JOINT_ACTION_FORMAT,
        "action_unit": {},
        "continuous_action": actions.tolist(),
        "chunk_execute_horizon": execute,
    }


@pytest.fixture
def client():
    value = ArxSimulatorClient(
        instruction="Pick up the block.",
        config_path=ARX_DEFAULT_CONFIG,
        motion_enabled=True,
        worker_factory=FakeWorker,
        max_act_calls=2,
    )
    value.reset(value.episodes()[0])
    yield value
    value.close()


@pytest.mark.parametrize("version", ["2023", "2025"])
def test_profiles_match_official_ros_contract(version):
    cfg = load_arx_config(ROOT / f"scripts/configs/robots/arx__x5_{version}_bimanual.yaml")
    assert cfg.robot_model == f"x5_{version}"
    validate_arx_driver_wiring(cfg, ROOT / f"scripts/configs/robots/arx_driver__x5_{version}_bimanual.yaml")


def test_driver_wiring_resolves_node_namespace(tmp_path):
    config = load_arx_config(ARX_DEFAULT_CONFIG)
    path = tmp_path / "driver.yaml"
    driver = yaml.safe_load(ARX_DEFAULT_CONFIG.with_name("arx_driver__x5_2023_bimanual.yaml").read_text())
    namespaced = {f"/cell{node}": settings for node, settings in driver.items()}
    path.write_text(yaml.safe_dump(namespaced))
    with pytest.raises(ValueError, match="arm_pub_topic_name resolves to '/cell/joint_information'"):
        validate_arx_driver_wiring(config, path)
    namespaced_config = replace(
        config,
        joint_state_topics={arm: f"/cell{topic}" for arm, topic in config.joint_state_topics.items()},
        joint_command_topics={arm: f"/cell{topic}" for arm, topic in config.joint_command_topics.items()},
    )
    validate_arx_driver_wiring(namespaced_config, path)


@pytest.mark.parametrize("field,value", [
    ("arm_sub_topic_name", "joint_control2"),
    ("arm_control_type", "remote_slave"),
    ("arm_end_type", 2),
])
def test_driver_wiring_checks_both_arms(tmp_path, field, value):
    path = tmp_path / "driver.yaml"
    driver = yaml.safe_load(ARX_DEFAULT_CONFIG.with_name("arx_driver__x5_2023_bimanual.yaml").read_text())
    driver["/arm_l"]["ros__parameters"][field] = value
    path.write_text(yaml.safe_dump(driver))
    with pytest.raises(ValueError, match=field):
        validate_arx_driver_wiring(load_arx_config(ARX_DEFAULT_CONFIG), path)


@pytest.mark.parametrize("profile", [ARX_DEFAULT_CONFIG, AC_ONE_CONFIG])
def test_fixed_joint_order_keeps_legacy_profile_and_worker_payload_compatible(tmp_path, profile):
    payload = yaml.safe_load(profile.read_text())
    order = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "gripper"]
    payload["ros"]["joint_names"] = order
    path = tmp_path / "legacy.yaml"
    path.write_text(yaml.safe_dump(payload))
    resolved = load_arx_config(profile).worker_payload()
    assert resolved["joint_names"] == order
    assert load_arx_config(path).worker_payload() == resolved


@pytest.mark.parametrize(
    "mutation",
    [
        lambda p: p.update(schema="enactive_agx_cobot_v1"),
        lambda p: p.update(robot_model="r5"),
        lambda p: p.update(bringup={"joint_command": ["ros2", "launch"]}),
        lambda p: p["ros"].update(joint_names=["joint0"] * 7),
        lambda p: p["ros"]["joint_command_topics"].update(right="/joint_control"),
        lambda p: p["ros"]["joint_command_topics"].update(left="relative_topic"),
        lambda p: p["ros"]["joint_command_topics"].update(left=p["ros"]["joint_state_topics"]["right"]),
    ],
)
def test_config_rejects_wrong_hardware_contract(tmp_path, mutation):
    payload = yaml.safe_load(ARX_DEFAULT_CONFIG.read_text())
    mutation(payload)
    path = tmp_path / "robot.yaml"
    path.write_text(yaml.safe_dump(payload))
    with pytest.raises(ValueError):
        load_arx_config(path)


def test_registered_factory_is_lazy_and_accepts_explicit_observe_only():
    assert SIMULATOR_CLIENTS.count("arx") == 1
    assert "agx_cobot" in SIMULATOR_CLIENTS
    value = create_simulator_client("arx", instruction="Pick up the block.", robot_motion_enabled=False)
    assert isinstance(value, ArxSimulatorClient)
    assert not value.motion_enabled and value._worker is None
    value.close()


@pytest.mark.parametrize("gripper", [4.2, -2.8])
def test_official_message_mapping_preserves_raw_gripper_and_eighth_slot(gripper):
    values = [0.1, 0.2, 0.3, -0.4, -0.5, 0.6, gripper]
    status = SimpleNamespace(joint_pos=values)
    feedback = ordered_joint_positions(status, np)
    msg = build_joint_control_message(feedback, SimpleNamespace, np)
    assert msg.joint_pos == values + [0.0]
    assert msg.joint_vel == msg.joint_cur == [0.0] * 8
    assert msg.mode == 5
    np.testing.assert_array_equal(feedback, values)


@pytest.mark.parametrize("values", [[0.0] * 6, [0.0] * 8, [float("nan")] * 7, [[0.0] * 7]])
def test_bad_status_or_commands_are_rejected(values):
    with pytest.raises(ValueError):
        ordered_joint_positions(SimpleNamespace(joint_pos=values), np)
    with pytest.raises(ValueError):
        build_joint_control_message(values, SimpleNamespace, np)


def test_observation_has_training_views_without_piper_geometry(client):
    obs = client.get_observation()
    assert obs["backend"] == "arx" and obs["env_id"] == "x5_2023"
    assert obs["wire_protocol"] == "enactive_canonical_observation_v1"
    assert obs["proprio_state"].shape == (14,)
    assert set(obs["rgb_views"]) == {"base", "left_wrist", "right_wrist"}
    assert "manipulation_scene" not in obs
    dimensions = client.deployment_diagnostics()["action_dimensions"]
    assert len(dimensions) == 14
    assert dimensions[13]["unit"] == "rad"
    assert dimensions[0]["feedback_timestamp_key"] == "left"
    assert dimensions[13]["feedback_timestamp_key"] == "right"


def test_only_declared_prefix_executes_and_reset_returns_to_start(client):
    start = client._last_state.copy()
    result = response(start)
    client.apply_actions(result)
    executed = [r for r in client._worker.requests if r["command"] == "execute"]
    assert len(executed) == 1
    np.testing.assert_allclose(executed[0]["joint_targets"], np.asarray(result["continuous_action"])[:5])
    client.reset_episode(client.episodes()[0])
    np.testing.assert_allclose(client._worker.state, start, atol=1e-6)


def test_observe_only_never_executes_even_stop_or_rtc(client):
    client.motion_enabled = False
    client._worker.motion_enabled = False
    client.apply_actions(response(client._last_state))
    client.apply_action_slice(
        response(client._last_state), start=0, count=3, policy_call_complete=True,
    )
    client.apply_actions({"stop": True})
    assert not any(r["command"] == "execute" for r in client._worker.requests)


def test_rtc_slices_and_feedback_are_preserved(client):
    result = response(client._last_state)
    committed, prefix = client.commit_action_slice(
        result, start=2, count=3, policy_call_complete=True,
    )
    client.execute_committed_action_slice(committed)
    execution = [r for r in client._worker.requests if r["command"] == "execute"][-1]
    np.testing.assert_array_equal(execution["joint_targets"], prefix)
    np.testing.assert_array_equal(prefix, np.asarray(result["continuous_action"], dtype=np.float32)[2:5])
    assert execution["record_feedback"] is True
    assert client.rtc_feedback_trace()[0]["action_step"] == 3


def test_rtc_commits_disabled_arm_once_and_counts_only_completed_calls(client):
    client.config = replace(client.config, enabled_arms=("left",))
    result = response(client._last_state)
    committed, prefix = client.commit_action_slice(
        result, start=5, count=2, policy_call_complete=False,
    )
    np.testing.assert_array_equal(prefix[:, 7:], np.tile(client._last_state[7:], (2, 1)))
    client._last_state[7:] += 1  # New feedback must not rewrite an already committed model prefix.
    client.execute_committed_action_slice(committed)
    np.testing.assert_array_equal(client._worker.requests[-1]["joint_targets"], prefix)
    assert client.termination_info()["act_calls"] == 0
    assert client.termination_info()["action_steps"] == 2
    client.apply_action_slice(result, start=2, count=3, policy_call_complete=True)
    assert client.termination_info()["act_calls"] == 1
    assert client.termination_info()["action_steps"] == 5


def test_rlt_fresh_observation_is_explicit_and_requires_all_receive_times(client, monkeypatch):
    cached = client.get_observation()
    assert client._worker.requests[-1] == {"command": "observe"}
    assert "observation_requested_at" not in cached

    fresh = client.get_observation(fresh=True)
    assert client._worker.requests[-1] == {"command": "observe", "fresh": True}
    assert fresh["observation_requested_at"] == 2.0
    assert fresh["observation_captured_at"] == 4.0
    assert len(fresh["sensor_timestamps"]) == 5

    request = client._worker.request

    def stale_observation(command):
        result = request(command)
        result["sensor_timestamps"]["joint:right"] = result["observation_requested_at"]
        return result

    monkeypatch.setattr(client._worker, "request", stale_observation)
    with pytest.raises(RuntimeError, match="joint:right"):
        client.get_observation(fresh=True)


def test_rlt_uses_existing_enable_and_robot_frame_arm_commitment():
    backend = ArxSimulatorClient(instruction="test", config_path=AC_ONE_CONFIG, worker_factory=FakeWorker)
    backend.config = replace(backend.config, enabled_arms=("left",))
    target = np.linspace(-2.0, 2.0, 14, dtype=np.float32)
    try:
        assert not backend.rlt_continuation_ready()
        assert backend.quiesce_rlt()["quiescent"]
        with pytest.raises(RuntimeError, match="enabled robot"):
            backend.execute_rlt_step(target, trajectory_id="lease")
        assert backend._worker is None

        assert backend.enable_robot()["ok"]
        assert backend.rlt_continuation_ready()
        assert not backend._startup_prepared
        expected = np.concatenate([target[:7], backend._worker.state[7:]])
        source = target.copy()
        with pytest.raises(ValueError, match="14 finite"):
            backend.execute_rlt_step(target[:13], trajectory_id="lease")
        with pytest.raises(ValueError, match="trajectory_id"):
            backend.execute_rlt_step(target, trajectory_id="")

        report = backend.execute_rlt_step(target, trajectory_id="lease")
        assert report["executed_steps"] == 1
        assert report["started_at"] < report["completed_at"]
        assert report["feedback_trace"]
        assert "measured_joint_positions" not in report
        np.testing.assert_array_equal(report["last_joint_target"], expected)
        np.testing.assert_array_equal(target, source)
        assert backend._worker.requests[-1]["trajectory_id"] == "lease"
        assert backend.termination_info()["act_calls"] == 0
        assert backend.quiesce_rlt()["quiescent"]
        assert backend._worker.requests[-1] == {"command": "quiesce"}
        assert backend.rlt_continuation_ready()
    finally:
        backend.close()
    assert not backend.rlt_continuation_ready()


def test_rlt_factory_passes_the_arx_client_to_its_executor(monkeypatch, tmp_path):
    backend = ArxSimulatorClient(instruction="test", config_path=AC_ONE_CONFIG, worker_factory=FakeWorker)
    monkeypatch.setitem(
        sys.modules,
        "enactive.runtime.simulator.arx_rlt",
        SimpleNamespace(ArxRLTExecutor=lambda client, **kwargs: (client, kwargs)),
    )

    def idle():
        return True

    def on_claim():
        pass

    token_file = tmp_path / "token"
    assert backend.create_rlt_executor(idle=idle, on_claim=on_claim, token_file=token_file) == (
        backend,
        {"idle": idle, "on_claim": on_claim, "token_file": token_file},
    )
    assert backend._worker is None


def test_worker_transport_uses_shared_frames_and_plain_joint_targets():
    output = io.BytesIO()
    write_framed_pickle(output, {"ok": True, "executed_steps": 2})
    output.seek(0)
    worker = object.__new__(_ArxWorkerProcess)
    worker._process = SimpleNamespace(stdin=io.BytesIO(), stdout=output)
    worker._request_lock = threading.Lock()
    assert worker.request({"command": "execute", "joint_targets": np.zeros((2, 14))})["executed_steps"] == 2
    worker._process.stdin.seek(0)
    request = read_framed_pickle(worker._process.stdin)
    assert request == {"command": "execute", "joint_targets": [[0.] * 14, [0.] * 14]}


@pytest.mark.parametrize("worker_name", ["arx_worker.py", "agx_cobot/worker.py"])
def test_native_worker_protocol_bootstraps_without_site_packages(worker_name):
    command = io.BytesIO()
    write_framed_pickle(command, {"command": "invalid_start"})
    completed = subprocess.run(
        [sys.executable, "-S", str(ROOT / "enactive/runtime/simulator" / worker_name)],
        input=command.getvalue(), capture_output=True, check=True, timeout=10,
    )
    result = read_framed_pickle(io.BytesIO(completed.stdout))
    assert not result["ok"]
    assert "first command must be start" in result["error"]


@pytest.mark.parametrize("held", [True, False])
def test_shared_error_path_records_real_arx_hold_result(client, tmp_path, held):
    from enactive.runtime.client.deploy import _run_one_episode

    original_request = client._worker.request

    def request(command):
        result = original_request(command)
        return {"held": held} if command["command"] == "hold" else result

    client._worker.request = request

    class Policy:
        def act(self, observation):
            result = response(observation["proprio_state"])
            result["valid_action_dim"] = 7
            return result

    report = _run_one_episode(
        client, Policy(), tmp_path, spec=client.episodes()[0], episode_index=0,
        max_act_calls=1, save_snapshots=False,
    )
    assert report["end_reason"] == "execution_error"
    assert client._worker.requests[-1]["command"] == "hold"
    assert not any(command["command"] == "execute" for command in client._worker.requests)
    assert ("hold_error" in report["steps"][0]) is not held
    assert "valid_action_dim" in report["steps"][0]["error"]


def test_incomplete_execution_does_not_count_as_a_completed_policy_call(client):
    original_request = client._worker.request

    def request(command):
        result = original_request(command)
        if command["command"] == "execute":
            result["executed_steps"] -= 1
        return result

    client._worker.request = request
    with pytest.raises(RuntimeError, match="worker executed 4"):
        client.apply_actions(response(client._last_state))
    assert client.termination_info()["act_calls"] == 0


def test_reset_preserves_execution_error_when_its_hold_also_fails(client):
    original_request = client._worker.request
    client._worker.state += 0.1
    holds = 0

    def request(command):
        nonlocal holds
        if command["command"] == "execute":
            raise ValueError("reset motion rejected")
        if command["command"] == "hold":
            holds += 1
            if holds > 1:
                raise RuntimeError("hold unavailable")
        return original_request(command)

    client._worker.request = request
    with pytest.raises(ValueError, match="reset motion rejected") as caught:
        client.reset_episode(client.episodes()[0])
    assert str(caught.value.__cause__) == "hold unavailable"


def test_invalid_response_is_rejected_and_disabled_arm_is_selected(client):
    invalid = response(client._last_state)
    invalid["valid_action_dim"] = 7
    with pytest.raises(ValueError):
        client.apply_actions(invalid)
    assert not any(r["command"] == "execute" for r in client._worker.requests)
    config = replace(client.config, enabled_arms=("left",))
    target = validate_arx_action_response(
        response(client._last_state), current_state=client._last_state, config=config, expected_execute_horizon=5
    )
    np.testing.assert_allclose(target[:, 7:], np.tile(client._last_state[7:], (5, 1)))


class Publisher:
    def __init__(self):
        self.messages = []
        self.subscribers = 1

    def publish(self, message):
        self.messages.append(message)

    def get_subscription_count(self):
        return self.subscribers


def runtime_without_ros(*, version="2023", motion=True):
    obj = object.__new__(Ros2ArxRuntime)
    config = load_arx_config(ROOT / f"scripts/configs/robots/arx__x5_{version}_bimanual.yaml")
    obj.config = config.worker_payload()
    obj.command_interface = config.command_interface
    obj.motion_enabled = motion
    obj.enabled_arms = ("left", "right")
    obj.np = np
    obj.JointControl = SimpleNamespace
    obj._publishers = {side: Publisher() for side in obj.enabled_arms}
    obj._condition = threading.Condition()
    obj._trajectory_id = obj._trajectory_target = None
    obj._quiesced_trajectory_ids = set()
    obj._joint_positions = {side: np.full(7, 0.2) for side in obj.enabled_arms}
    for values in obj._joint_positions.values():
        values[6] = 1.0 if version == "2023" else -1.0
    obj._received_at = {"joint:" + side: time.monotonic() for side in obj.enabled_arms}
    return obj


def test_worker_publishes_separate_official_messages_and_hold_uses_feedback():
    obj = runtime_without_ros(version="2025")
    state = np.concatenate([obj._joint_positions[side] for side in obj.enabled_arms])
    state[0], state[7] = 0.15, -0.25
    obj._publish(state)
    assert obj._publishers["left"].messages[0].joint_pos == list(state[:7]) + [0.0]
    assert obj._publishers["right"].messages[0].joint_pos == list(state[7:]) + [0.0]
    obj.hold()
    assert obj._publishers["left"].messages[-1].joint_pos[6] == -1.0


@pytest.mark.parametrize("model_hz", [15, 30])
def test_execution_preserves_model_timestep_and_feedback(monkeypatch, tmp_path, model_hz):
    import enactive.runtime.simulator.arx_worker as worker_module

    obj = runtime_without_ros()
    payload = yaml.safe_load(AC_ONE_CONFIG.read_text())
    payload["control"]["model_hz"] = model_hz
    path = tmp_path / "robot.yaml"
    path.write_text(yaml.safe_dump(payload))
    obj.config = load_arx_config(path).worker_payload()
    initial = np.concatenate(list(obj._joint_positions.values()))
    now = [1.0]
    sent = []
    monkeypatch.setattr(worker_module.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(worker_module.time, "sleep", lambda seconds: now.__setitem__(0, now[0] + seconds))
    obj._joint_feedback_snapshot = lambda **kwargs: (initial.copy(), {"left": now[0], "right": now[0]})
    obj._publish = lambda values: sent.append(values.copy())
    targets = np.stack([initial + 0.01, initial + 0.02])
    result = obj.execute(targets, record_feedback=True)
    assert result["executed_steps"] == 2
    assert len(sent) == 2 * (200 // model_hz)
    assert now[0] - 1.0 == pytest.approx(2 / model_hz)
    np.testing.assert_allclose(sent[-1], targets[-1])
    assert len(result["feedback_trace"]) == 3


def test_rlt_worker_keeps_command_anchor_and_fences_the_quiesced_trajectory(monkeypatch):
    import enactive.runtime.simulator.arx_worker as worker_module

    runtime = runtime_without_ros()
    runtime.config.update(model_hz=2.0, publish_hz=4.0)
    runtime._received_at = {"joint:left": 0.0, "joint:right": 0.0}
    current = np.concatenate(list(runtime._joint_positions.values()))
    first, second, third = (current + delta for delta in (1.0, 2.0, 3.0))
    published = []
    monkeypatch.setattr(runtime, "_publish", lambda values: published.append(values.copy()))
    monkeypatch.setattr(runtime, "close", lambda: None)
    monkeypatch.setattr(worker_module, "Ros2ArxRuntime", lambda *args: runtime)
    monkeypatch.setattr(worker_module, "time", SimpleNamespace(monotonic=lambda: 1.0, sleep=lambda _: None))

    def execute(target, trajectory):
        return {
            "command": "execute", "joint_targets": [target.tolist()],
            "trajectory_id": trajectory, "record_feedback": True,
        }

    requests = io.BytesIO()
    for command in (
        {"command": "start"},
        execute(first, "lease-1"),
        execute(second, "lease-1"),
        {"command": "quiesce"},
        execute(third, "lease-1"),
        execute(third, "lease-2"),
        execute(third, "lease-1"),
        {"command": "close"},
    ):
        write_framed_pickle(requests, command)
    requests.seek(0)
    replies = io.BytesIO()
    monkeypatch.setattr(worker_module, "sys", SimpleNamespace(stdin=SimpleNamespace(buffer=requests)))
    monkeypatch.setattr(worker_module, "_PROTOCOL_OUT", replies)
    worker_module._run()
    replies.seek(0)
    ready, one, two, quiesced, rejected, three, rejected_again, closed = (
        read_framed_pickle(replies) for _ in range(8)
    )

    assert ready["ok"] and closed["ok"]
    assert quiesced == {"ok": True, "quiescent": True}
    assert all(not result["ok"] and "quiesced" in result["error"] for result in (rejected, rejected_again))
    assert [result["executed_steps"] for result in (one, two, three)] == [1, 1, 1]
    np.testing.assert_array_equal(two["last_joint_target"], second)
    np.testing.assert_allclose(
        published, [(current + first) / 2, first, (first + second) / 2, second, (current + third) / 2, third],
    )


@pytest.mark.parametrize("fresh_arms", [(), ("left",), ("left", "right")])
def test_rlt_worker_only_reports_measured_positions_with_both_post_publish_samples(monkeypatch, fresh_arms):
    import enactive.runtime.simulator.arx_worker as worker_module

    runtime = runtime_without_ros()
    runtime.config.update(model_hz=2.0, publish_hz=4.0)
    runtime._received_at = {"joint:left": 1.0, "joint:right": 1.0}
    now = 2.0

    def sleep(seconds):
        nonlocal now
        now += seconds
        for arm in fresh_arms:
            runtime._on_joint_state(arm, SimpleNamespace(joint_pos=[0.3] * 7))

    monkeypatch.setattr(worker_module, "time", SimpleNamespace(monotonic=lambda: now, sleep=sleep))
    target = np.full(14, -1.25)
    report = runtime.execute([target], record_feedback=True, trajectory_id="lease")
    assert report["completed_at"] - report["started_at"] == pytest.approx(0.5)
    assert report["started_at"] < report["last_publish_at"] < report["completed_at"]
    np.testing.assert_array_equal(report["last_joint_target"], target)
    assert len(report["feedback_trace"]) == 2
    if len(fresh_arms) == 2:
        assert report["measured_joint_positions"] == [0.3] * 14
        assert report["measured_joint_timestamps"] == report["feedback_trace"][-1]["timestamps"]
        assert all(stamp > report["last_publish_at"] for stamp in report["measured_joint_timestamps"].values())
    else:
        assert "measured_joint_positions" not in report
        assert "measured_joint_timestamps" not in report


def test_unified_client_loop_with_fake_policy(client, tmp_path):
    from enactive.runtime.client.deploy import run_episodes

    client.max_act_calls = 1

    class Policy:
        url = "http://fake-policy/act"

        def act(self, observation, **kwargs):
            return response(observation["proprio_state"])

        def end_episode(self, **kwargs):
            pass

    summary = run_episodes(
        client, Policy(), tmp_path / "artifacts", max_act_calls=1, save_snapshots=False
    )
    assert summary["backend"] == "arx"
    assert summary["episodes"][0]["termination_info"]["action_steps"] == 5


def test_cli_switch_passes_arx_config_and_shared_motion_switch():
    args = [
        sys.executable,
        "-m",
        "cli",
        "online",
        "client",
        "--backend",
        "arx",
        "--env-config",
        "scripts/configs/robots/arx__x5_2025_bimanual.yaml",
        "--instruction",
        "Pick up the block.",
        "--dry-run",
        "--print-cmd",
    ]
    result = subprocess.run(args, cwd=ROOT, check=True, text=True, capture_output=True).stdout
    assert "--backend arx" in result
    assert "arx__x5_2025_bimanual.yaml" in result
    assert "--disable-motion" not in result and "--action-chunking rtc" not in result
    observer = subprocess.run(
        args + ["--disable-motion", "--action-chunking", "rtc"], cwd=ROOT, check=True, text=True, capture_output=True
    ).stdout
    assert "--disable-motion" in observer and "--action-chunking rtc" in observer


@pytest.fixture
def fake_ros(monkeypatch, tmp_path):
    """Exercise actual runtime construction without replacing its transport code."""
    from types import ModuleType
    class Image:
        pass

    class CompressedImage:
        pass

    class RobotStatus:
        pass

    class JointControl:
        pass

    class Node:
        def __init__(self):
            self.subscriptions = []
            self.publishers = []

        def create_subscription(self, message_type, topic, callback, qos):
            self.subscriptions.append((message_type, topic, callback))
            return self.subscriptions[-1]

        def create_publisher(self, message_type, topic, qos):
            pub = Publisher()
            self.publishers.append((message_type, topic, pub))
            return pub

        def destroy_node(self):
            pass

    class Executor:
        def __init__(self, **kwargs):
            pass

        def add_node(self, node):
            pass

        def spin(self):
            pass

        def shutdown(self, **kwargs):
            pass

    modules = {
        "rclpy": {
            "init": lambda **kwargs: None,
            "create_node": lambda name: Node(),
            "ok": lambda: True,
            "shutdown": lambda: None,
        },
        "rclpy.executors": {"MultiThreadedExecutor": Executor},
        "rclpy.qos": {"qos_profile_sensor_data": object()},
        "sensor_msgs": {},
        "sensor_msgs.msg": {"Image": Image, "CompressedImage": CompressedImage},
        "arx5_arm_msg": {},
        "arx5_arm_msg.msg": {"RobotStatus": RobotStatus},
        "arm_control": {},
        "arm_control.msg": {"JointControl": JointControl},
    }
    for name, attributes in modules.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    return SimpleNamespace(Image=Image, CompressedImage=CompressedImage, RobotStatus=RobotStatus, JointControl=JointControl)


def seed_runtime(runtime):
    image = SimpleNamespace(encoding="rgb8", height=2, width=3, step=9, data=bytes(18))
    for view in ("base", "left_wrist", "right_wrist"):
        runtime._on_image(view, image)
    for arm in ("left", "right"):
        runtime._on_joint_state(arm, SimpleNamespace(joint_pos=[0.2] * 6 + [1.0]))


def test_ros_runtime_uses_official_types_and_observer_has_no_publishers(fake_ros):
    runtime = Ros2ArxRuntime(load_arx_config(ARX_DEFAULT_CONFIG).worker_payload(), False, np)
    try:
        seed_runtime(runtime)
        result = runtime.observe()
        assert result["joint_positions"].shape == (14,)
        subscriptions = {topic: kind for kind, topic, _ in runtime.node.subscriptions}
        assert subscriptions["/joint_information"] is fake_ros.RobotStatus
        assert subscriptions["/joint_information2"] is fake_ros.RobotStatus
        assert subscriptions["/camera_f/color/image_raw"] is fake_ros.Image
        assert runtime.node.publishers == []
    finally:
        runtime.close()


def test_arx_observation_is_accepted_by_existing_server_adapter(client, tmp_path):
    from enactive.runtime.simulator.canonical import CanonicalAdapter

    observation = client.prepare_observation_for_act(client.get_observation())
    parsed = CanonicalAdapter(debug_dir_fallback=tmp_path).parse_request({"observation": observation})
    np.testing.assert_array_equal(parsed.proprio_state, observation["proprio_state"])
    assert set(parsed.rgb_views) == {"base", "left_wrist", "right_wrist"}
    assert parsed.raw["backend"] == "arx"


def test_ac_one_official_transport_and_no_observer_commands(fake_ros):
    config = load_arx_config(AC_ONE_CONFIG)
    assert config.model_hz == 30
    assert config.command_interface == 'remote_slave'
    assert config.image_transport == 'compressed'
    runtime = Ros2ArxRuntime(config.worker_payload(), False, np)
    try:
        assert [s[0] for s in runtime.node.subscriptions[:3]] == [fake_ros.CompressedImage] * 3
        assert runtime.node.publishers == []
        assert config.joint_command_topics['left'] == '/arm_master_l_status'
    finally:
        runtime.close()


def test_ac_one_robot_status_message_preserves_raw_gripper():
    message = build_robot_status_command([0, .948, .858, -.573, 0, 0, -2.8], SimpleNamespace, np)
    assert len(message.joint_pos) == 7
    assert message.joint_pos[-1] == -2.8
    assert message.joint_cur == [0.] * 7


def test_ac_one_motion_runtime_uses_robot_status_publishers(fake_ros):
    runtime = Ros2ArxRuntime(load_arx_config(AC_ONE_CONFIG).worker_payload(), True, np)
    try:
        assert [p[0] for p in runtime.node.publishers] == [fake_ros.RobotStatus] * 2
    finally:
        runtime.motion_enabled = False  # no fake feedback available for shutdown hold
        runtime.close()


def test_ac_one_rejects_2023_gripper_scaling_and_invalid_startup():
    config = load_arx_config(AC_ONE_CONFIG)
    with pytest.raises(ValueError, match='2025'):
        replace(config, robot_model='x5_2023')
    assert replace(config, startup_ready_position=(100.,) * 14).startup_ready_position == (100.,) * 14
    with pytest.raises(ValueError, match="finite 14D"):
        replace(config, startup_ready_position=(0.,) * 13)
    with pytest.raises(ValueError, match='both'):
        replace(config, startup_policy_position=None)


def test_ac_one_publishes_without_competing_publisher_gate():
    runtime = runtime_without_ros(version='2025')
    runtime.config['command_interface'] = 'remote_slave'
    runtime.node = SimpleNamespace(count_publishers=lambda topic: 2)
    state = np.concatenate(list(runtime._joint_positions.values()))
    runtime.node.get_clock = lambda: SimpleNamespace(now=lambda: SimpleNamespace(to_msg=lambda: 123))
    runtime.RobotStatus = lambda: SimpleNamespace(header=SimpleNamespace())
    runtime._publish(state)
    assert runtime._publishers['left'].messages[0].header.stamp == 123
    assert runtime._publishers['right'].messages[0].joint_pos == state[7:].tolist()


def test_ac_one_compressed_images_are_rgb():
    import cv2
    bgr = np.full((8, 10, 3), [10, 40, 220], dtype=np.uint8)
    ok, data = cv2.imencode('.png', bgr)
    assert ok
    rgb = decode_compressed_image(SimpleNamespace(data=data.tobytes()), np)
    np.testing.assert_array_equal(rgb, bgr[:, :, ::-1])
    with pytest.raises(ValueError, match='could not be decoded'):
        decode_compressed_image(SimpleNamespace(data=b'not an image'), np)


def test_ac_one_prepares_after_run_and_only_once_without_terminal_input(monkeypatch):
    monkeypatch.setattr('builtins.input', lambda prompt: pytest.fail('ARX must use dashboard RUN'))
    obj = ArxSimulatorClient(instruction='test', config_path=AC_ONE_CONFIG, motion_enabled=True, worker_factory=FakeWorker)
    try:
        obj.reset(obj.episodes()[0])
        assert not obj._startup_prepared
        assert all(command['command'] == 'observe' for command in obj._worker.requests)
        assert obj.prepare_episode() is True
        assert obj._startup_prepared
        np.testing.assert_allclose(obj._startup_state, obj.config.startup_policy_position)
        commands = [r for r in obj._worker.requests if r['command'] == 'execute']
        path = np.concatenate([np.asarray(r['joint_targets']) for r in commands])
        np.testing.assert_allclose(path[-1], obj.config.startup_policy_position, atol=1e-6)
        assert any(np.allclose(row, obj.config.startup_ready_position) for row in path)
        obj.reset(obj.episodes()[0])
        assert obj.prepare_episode() is False
        assert len([r for r in obj._worker.requests if r['command'] == 'execute']) == len(commands)
    finally:
        obj.close()


def test_ac_one_observation_mode_never_prepares(monkeypatch):
    monkeypatch.setattr('builtins.input', lambda prompt: pytest.fail('observer must not prepare'))
    obj = ArxSimulatorClient(instruction='test', config_path=AC_ONE_CONFIG, motion_enabled=False, worker_factory=FakeWorker)
    try:
        obj.reset(obj.episodes()[0])
        assert not obj._startup_prepared
        assert not obj.capabilities.robot_enable
        assert obj.enable_robot()["ok"] is False
        assert obj.prepare_episode() is False
        assert all(r['command'] == 'observe' for r in obj._worker.requests)
    finally:
        obj.close()


def test_arx_enable_sends_ready_pose_and_run_sends_only_policy_pose(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda prompt: pytest.fail("no terminal prompt"))
    obj = ArxSimulatorClient(
        instruction="test", config_path=AC_ONE_CONFIG, motion_enabled=True, worker_factory=FakeWorker,
    )
    try:
        obj.reset(obj.episodes()[0])
        for _ in range(2):
            before = len(obj._worker.requests)
            assert obj.enable_robot()["robot_enabled"] is True
            assert not obj._startup_prepared
            ready_commands = [r for r in obj._worker.requests[before:] if r["command"] == "execute"]
            assert ready_commands
            np.testing.assert_allclose(ready_commands[-1]["joint_targets"][-1], obj.config.startup_ready_position)
            np.testing.assert_allclose(obj._worker.state, obj.config.startup_ready_position)

            before = len(obj._worker.requests)
            assert obj.prepare_episode() is True
            policy_commands = [r for r in obj._worker.requests[before:] if r["command"] == "execute"]
            np.testing.assert_allclose(policy_commands[-1]["joint_targets"][-1], obj.config.startup_policy_position)
            # RUN starts from the ready pose; it does not repeat the ready transition.
            assert sum(len(r["joint_targets"]) for r in policy_commands) == int(
                obj.config.model_hz * obj.config.startup_transition_s
            )
            assert obj.prepare_episode() is False
    finally:
        obj.close()


def test_dashboard_arx_enable_then_instruction_drives_shared_client_loop(monkeypatch, tmp_path):
    from enactive.runtime.client.dashboard import Dashboard
    from enactive.runtime.client.deploy import run_episodes

    class StopLoop(RuntimeError):
        pass

    events = []
    monkeypatch.setattr("builtins.input", lambda prompt: pytest.fail("no terminal prompt"))
    backend = ArxSimulatorClient(
        instruction="old prompt", config_path=AC_ONE_CONFIG, motion_enabled=True, worker_factory=FakeWorker,
    )

    class LiveDashboard(Dashboard):
        def __init__(self):
            super().__init__(autostart=False, instruction="old prompt")
            self.waits = 0
            self.set_scene_controls([], robot_enable_supported=backend.capabilities.robot_enable)

        def wait_until_running(self):
            self.waits += 1
            assert not backend._startup_prepared
            if self.waits == 1:
                self.worker = backend._worker
                assert not any(r["command"] == "execute" for r in backend._worker.requests)
                events.append("enable")
                self.request_control("robot_enable")
            elif self.waits == 2:
                assert self._state["robot_enabled"] is True
                assert self._state["control_pending"] is False
                assert self.is_running() is False
                assert self.get_instruction()[0] == "old prompt"
                np.testing.assert_allclose(backend._worker.state, backend.config.startup_ready_position)
                assert events == ["enable"]  # No policy request during enable.
                events.append("RUN")
                self.set_instruction("Unscrew the screw.")
            else:
                pytest.fail("unexpected dashboard wait")

        def mark_finished(self, **kwargs):
            super().mark_finished(**kwargs)
            raise StopLoop("completed")

    class Policy:
        url = "http://fake/act"

        def health_status(self):
            return True, "ok"

        def runtime_status(self):
            return {}

        def reset(self):
            pass

        def reset_action_overlap(self):
            pass

        def end_episode(self, **kwargs):
            pass

        def act(self, obs):
            assert backend._startup_prepared
            assert obs["instruction"] == "Unscrew the screw."
            np.testing.assert_allclose(obs["proprio_state"], backend.config.startup_policy_position)
            events.append("act")
            return {"stop": True}

    dashboard = LiveDashboard()
    backend.set_instruction_provider(dashboard.get_instruction)
    with pytest.raises(StopLoop, match="completed"):
        run_episodes(
            backend, Policy(), tmp_path, max_act_calls=1,
            save_snapshots=False, dashboard=dashboard,
        )
    assert events == ["enable", "RUN", "act"]
    assert dashboard.worker.closed


def test_policy_values_and_large_deltas_pass_through_unchanged(client):
    state = np.linspace(-20., 20., 14)
    result = response(state)
    result["continuous_action"] = np.arange(140, dtype=np.float32).reshape(10, 14).tolist()
    prefix = validate_arx_action_response(
        result, current_state=state, config=client.config, expected_execute_horizon=5,
    )
    np.testing.assert_array_equal(prefix, np.asarray(result["continuous_action"])[:5])
    client._last_state = state
    client.apply_actions(result)
    np.testing.assert_array_equal(client._worker.requests[-1]["joint_targets"], prefix)


def test_startup_path_accepts_negative_zero_feedback_and_unbounded_target():
    config = load_arx_config(AC_ONE_CONFIG)
    current = np.zeros(14)
    current[1] = -0.001335
    current[8] = -0.2
    target = np.full(14, 10.)
    path = build_arx_reset_path(current_state=current, startup_state=target, config=config)
    assert len(path) == int(config.model_hz * config.startup_transition_s)
    np.testing.assert_allclose(path[-1], target)
    assert np.max(np.abs(np.diff(path, axis=0))) > 0.03


@pytest.mark.parametrize("section,key", [(None, "safety"), ("ros", "max_sensor_age_s"), ("ros", "max_sensor_skew_s")])
def test_retired_control_fields_are_rejected(tmp_path, section, key):
    payload = yaml.safe_load(AC_ONE_CONFIG.read_text())
    (payload if section is None else payload[section])[key] = {}
    path = tmp_path / "arx_local.yaml"
    path.write_text(yaml.safe_dump(payload))
    with pytest.raises(ValueError, match=key):
        load_arx_config(path)


def test_config_rejects_a_publish_limit_below_the_model_timestep(tmp_path):
    payload = yaml.safe_load(AC_ONE_CONFIG.read_text())
    payload["control"].update(model_hz=30, publish_hz=10)
    path = tmp_path / "robot.yaml"
    path.write_text(yaml.safe_dump(payload))
    with pytest.raises(ValueError, match="publish_hz must be at least"):
        load_arx_config(path)



def test_worker_sends_unmodified_targets_without_subscriber_or_feedback_age_gates(monkeypatch):
    import enactive.runtime.simulator.arx_worker as worker_module

    obj = runtime_without_ros(version="2025")
    for publisher in obj._publishers.values():
        publisher.subscribers = 0
    obj._joint_positions["left"][1] = -0.001335
    obj._received_at = {key: 0.0 for key in obj._received_at}
    initial = np.concatenate(list(obj._joint_positions.values()))
    target = np.linspace(-10., 10., 14)
    values = obj._validate_targets(target[None, :])
    np.testing.assert_array_equal(values[0], target)
    monkeypatch.setattr(worker_module.time, "sleep", lambda seconds: None)
    result = obj.execute(values, record_feedback=True)
    assert result["executed_steps"] == 1
    np.testing.assert_array_equal(obj._publishers["left"].messages[-1].joint_pos[:7], target[:7])
    np.testing.assert_array_equal(obj._publishers["right"].messages[-1].joint_pos[:7], target[7:])
    obj.hold()
    np.testing.assert_array_equal(obj._publishers["left"].messages[-1].joint_pos[:7], initial[:7])
    with pytest.raises(ValueError, match="shape"):
        obj._validate_targets([[0.] * 13])


def test_runtime_uses_latest_sensors_without_age_or_skew_thresholds(fake_ros):
    config = load_arx_config(ARX_DEFAULT_CONFIG).worker_payload()
    first = Ros2ArxRuntime(config, True, np)
    second = Ros2ArxRuntime(config, True, np)
    try:
        for runtime in (first, second):
            seed_runtime(runtime)
            runtime._received_at = {key: float(index) for index, key in enumerate(runtime._received_at)}
            assert runtime.observe()["joint_positions"].shape == (14,)
    finally:
        first.close()
        second.close()


@pytest.mark.parametrize("last_stream", ["image:right_wrist", "joint:right"])
def test_rlt_fresh_worker_snapshot_waits_for_every_stream(fake_ros, monkeypatch, last_stream):
    import enactive.runtime.simulator.arx_worker as worker_module

    runtime = Ros2ArxRuntime(load_arx_config(ARX_DEFAULT_CONFIG).worker_payload(), False, np)
    runtime.config["observation_timeout_s"] = 0.5
    now = 1.0
    monkeypatch.setattr(worker_module, "time", SimpleNamespace(monotonic=lambda: now))
    seed_runtime(runtime)
    now = 2.0
    waits = 0

    def advance_streams(timeout):
        nonlocal now, waits
        now += timeout
        waits += 1
        seed_runtime(runtime)
        if waits == 1:
            runtime._received_at[last_stream] = 2.0

    monkeypatch.setattr(runtime._condition, "wait", advance_streams)
    try:
        cached = runtime.observe()
        assert set(cached["sensor_timestamps"].values()) == {1.0}
        assert "observation_requested_at" not in cached
        fresh = runtime.observe(fresh=True)
        assert waits == 2
        assert fresh["observation_requested_at"] == 2.0
        assert len(fresh["sensor_timestamps"]) == 5
        assert all(2.0 < stamp <= fresh["observation_captured_at"] for stamp in fresh["sensor_timestamps"].values())

        def advance_without_samples(timeout):
            nonlocal now
            now += timeout

        monkeypatch.setattr(runtime._condition, "wait", advance_without_samples)
        with pytest.raises(RuntimeError, match="timed out waiting for fresh ARX sensors"):
            runtime.observe(fresh=True)
    finally:
        runtime.close()


def test_preparation_does_not_gate_on_tracking_error_or_tty(monkeypatch):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr("builtins.input", lambda prompt: "")

    class StuckWorker(FakeWorker):
        def request(self, command):
            if command["command"] == "execute":
                self.requests.append(command)
                return {
                    "executed_steps": len(command["joint_targets"]),
                    "feedback_trace": [{
                        "target_index": len(command["joint_targets"]),
                        "positions": self.state.tolist(),
                        "timestamps": {"left": 1.0, "right": 1.0},
                    }],
                }
            return super().request(command)

    obj = ArxSimulatorClient(
        instruction="test", config_path=AC_ONE_CONFIG, motion_enabled=True, worker_factory=StuckWorker,
    )
    try:
        obj.reset(obj.episodes()[0])
        assert not obj._startup_prepared
        assert obj.prepare_episode() is True
        assert obj._startup_prepared
        obj.apply_actions(response(obj._last_state))
    finally:
        obj.close()


def test_dashboard_run_precedes_arx_preparation_and_model_request(monkeypatch, tmp_path):
    from enactive.runtime.client.deploy import _run_one_episode
    from tools.ci.test_realworld_deploy_lifecycle import _RecordingDashboard

    events = []
    monkeypatch.setattr('builtins.input', lambda prompt: pytest.fail('no terminal prompt'))
    backend = ArxSimulatorClient(
        instruction='old prompt', config_path=AC_ONE_CONFIG, motion_enabled=True, worker_factory=FakeWorker,
    )
    spec = backend.episodes()[0]
    backend.reset(spec)
    assert not any(r['command'] == 'execute' for r in backend._worker.requests)
    original_prepare = backend.prepare_episode

    def prepare():
        assert dashboard.running
        events.append('prepare')
        return original_prepare()

    backend.prepare_episode = prepare

    class Dashboard(_RecordingDashboard):
        def __init__(self):
            super().__init__()
            self.running = False

        def is_running(self):
            return self.running

        def wait_until_running(self):
            assert not backend._startup_prepared
            assert all(r['command'] == 'observe' for r in backend._worker.requests)
            events.append('RUN')
            self.running = True

        def get_instruction(self):
            return ('Unscrew the screw.' if self.running else 'old prompt', int(self.running))

    class Policy:
        url = 'http://fake/act'

        def health_status(self):
            return True, 'ok'

        def runtime_status(self):
            return {}

        def act(self, obs):
            assert backend._startup_prepared
            assert obs['instruction'] == 'Unscrew the screw.'
            np.testing.assert_allclose(obs['proprio_state'], backend.config.startup_policy_position)
            events.append('act')
            return {'stop': True}

    dashboard = Dashboard()
    backend.set_instruction_provider(dashboard.get_instruction)
    try:
        _run_one_episode(
            backend, Policy(), tmp_path, spec=spec, episode_index=0,
            max_act_calls=1, save_snapshots=False, dashboard=dashboard,
        )
        assert events == ['RUN', 'prepare', 'act']
    finally:
        backend.close()
