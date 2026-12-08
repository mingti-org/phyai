"""EVTBench client registration, coordinates, and action conversion contracts."""

from __future__ import annotations

import math
import os
from pathlib import Path
import pickle
import random
import signal
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest
import yaml

from enactive.core.common.framed_pickle import read_exact
from enactive.runtime.simulator import SIMULATOR_CLIENTS
from enactive.runtime.simulator.base import EpisodeSpec, NAVIGATION_RGB_VIEWS
from enactive.runtime.simulator.continuous import canonical_continuous_response_fields
from enactive.runtime.simulator.canonical import CanonicalAdapter
from enactive.runtime.simulator.evtbench import (
    EVTBenchSimulatorClient,
    _EVTBenchWorkerProcess,
    build_simulator_client,
    canonical_trajectory_to_evt_command,
)
from enactive.runtime.simulator.evtbench_camera import load_evtbench_camera_profile
from enactive.runtime.simulator.evtbench_worker import (
    _CAMERA_PANOPTIC_PARAM_KEY,
    _CAMERA_PARAM_KEYS,
    _camera_local_height_from_ground_height,
    _capture_random_state,
    _reset_episode_position,
    _restore_random_state,
    _validate_loaded_episode_assets,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
CAMERA_PROFILE = (
    REPO_ROOT
    / "scripts/configs/simulators/evtbench__habitat_camera_aligned_current4view.yaml"
)


def test_native_rng_continuation_uses_only_python_primitives_and_reproduces_draws():
    original = _capture_random_state()
    try:
        random.seed(100)
        np.random.seed(100)
        random.gauss(0., 1.)
        np.random.normal()
        state = _capture_random_state()

        def check(value):
            if type(value) in (tuple, list):
                for item in value:
                    check(item)
            else:
                assert value is None or type(value) in (str, int, float)

        check(state)
        expected = [random.random(), random.gauss(0., 1.), np.random.random(), np.random.normal()]
        _restore_random_state(pickle.loads(pickle.dumps(state)))
        actual = [random.random(), random.gauss(0., 1.), np.random.random(), np.random.normal()]
        np.testing.assert_array_equal(actual, expected)
    finally:
        _restore_random_state(original)


@pytest.mark.parametrize("scheduled", [False, True])
def test_native_resets_use_explicit_identity_after_worker_recreation(scheduled):
    episodes = [{"dataset_index": index, "scene_id": f"scene{index}", "official_episode_id": "duplicate",
                 "instruction": f"Follow {index}.", "avatar_names": ["male_46", "male_56"],
                 "main_human_semantic_id": 1074}
                for index in (2, 8, 13)]
    positions = {row["dataset_index"]: pos for pos, row in enumerate(episodes)}
    for position in (2, 0, 2, 1):
        command = dict(episodes[position])
        if scheduled:
            command["seed"] = 42
        assert _reset_episode_position(command, episodes, positions) == position
    with pytest.raises(ValueError, match="identity"):
        _reset_episode_position({**command, "official_episode_id": "wrong"}, episodes, positions)
    with pytest.raises(ValueError, match="identity"):
        _reset_episode_position({**command, "scene_id": "wrong"}, episodes, positions)
    with pytest.raises(KeyError):
        _reset_episode_position({**command, "dataset_index": 99}, episodes, positions)
    for key, value in {"avatar_names": ["male_12"], "main_human_semantic_id": 1000,
                       "instruction": "Wrong target."}.items():
        with pytest.raises(ValueError, match="identity"):
            _reset_episode_position({**command, key: value}, episodes, positions)


@pytest.mark.parametrize("scheduled", [False, True])
def test_native_read_times_out_and_does_not_drop_buffered_bytes(monkeypatch, scheduled):
    if scheduled:
        monkeypatch.setenv("ENACTIVE_SCHEDULER_ADDRESS", "127.0.0.1:1")
    else:
        monkeypatch.delenv("ENACTIVE_SCHEDULER_ADDRESS", raising=False)
    read_fd, write_fd = os.pipe()
    stream = os.fdopen(read_fd, "rb")
    worker = object.__new__(_EVTBenchWorkerProcess)
    worker._process = Mock(stdout=stream)
    worker._process.poll.return_value = None
    worker._request_timeout_s = .02
    try:
        os.write(write_fd, b"abcdefgh")
        assert read_exact(stream, 3, timeout_s=worker._request_timeout_s) == b"abc"
        assert read_exact(stream, 5, timeout_s=worker._request_timeout_s) == b"defgh"
        with pytest.raises(TimeoutError, match="timed out"):
            worker._receive()
    finally:
        os.close(write_fd)
        stream.close()


def test_evtbench_client_is_registered_without_server_adapter() -> None:
    assert "evtbench" in SIMULATOR_CLIENTS


def test_evtbench_camera_profile_matches_four_view_habitat_camera_contract() -> None:
    profile = load_evtbench_camera_profile(CAMERA_PROFILE)

    assert profile.views == NAVIGATION_RGB_VIEWS
    assert profile.mount_height_m == 1.5
    assert profile.hfov_deg == 120
    assert _camera_local_height_from_ground_height(1.5, -0.48) == pytest.approx(1.02)
    assert tuple(_CAMERA_PARAM_KEYS.values()) == (
        "agent_1_articulated_agent_jaw_rgb",
        "agent_1_articulated_agent_left_rgb",
        "agent_1_articulated_agent_right_rgb",
        "agent_1_articulated_agent_back_rgb",
    )
    assert _CAMERA_PANOPTIC_PARAM_KEY == "agent_1_articulated_agent_jaw_panoptic"


def test_evtbench_accepts_matching_legacy_views_and_rejects_reordered_views(tmp_path: Path) -> None:
    profile = yaml.safe_load(CAMERA_PROFILE.read_text())
    path = tmp_path / "legacy.yaml"
    profile["camera"]["views"] = [" Front ", "LEFT", "right", "rear"]
    path.write_text(yaml.safe_dump(profile))
    assert load_evtbench_camera_profile(path).as_dict() == load_evtbench_camera_profile(CAMERA_PROFILE).as_dict()

    profile["camera"]["views"] = ["front", "right", "left", "rear"]
    path.write_text(yaml.safe_dump(profile))
    with pytest.raises(ValueError, match=r"camera\.views must be"):
        load_evtbench_camera_profile(path)


@pytest.mark.parametrize("height", [math.nan, math.inf])
def test_evtbench_rejects_nonfinite_camera_height(tmp_path: Path, height: float) -> None:
    profile = yaml.safe_load(CAMERA_PROFILE.read_text())
    profile["camera"]["mount_height_m"] = height
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(profile))
    with pytest.raises(ValueError, match=r"camera\.mount_height_m must be finite"):
        load_evtbench_camera_profile(path)


def test_evtbench_worker_defaults_to_client_interpreter(tmp_path: Path) -> None:
    client = build_simulator_client(env_root=tmp_path)
    assert client.env_python == Path(sys.executable).absolute()


def test_evtbench_camera_profile_drives_policy_state_height(tmp_path: Path) -> None:
    client = EVTBenchSimulatorClient(
        env_config="stt",
        env_root=tmp_path,
        env_python=tmp_path / "venv/bin/python",
        camera_profile=CAMERA_PROFILE,
    )

    assert client.camera_height == 1.5
    assert client.deployment_diagnostics()["camera_views"] == list(NAVIGATION_RGB_VIEWS)
    assert client.deployment_diagnostics()["camera_hfov_deg"] == 120


def test_evtbench_builder_does_not_treat_env_profile_as_camera_profile(tmp_path: Path) -> None:
    client = build_simulator_client(
        env_config="stt",
        env_root=tmp_path,
        env_python=tmp_path / "venv/bin/python",
        env_profile="tracking",
    )

    assert client.camera_profile is None
    assert client.deployment_diagnostics()["camera_profile"] == ""


def test_evtbench_client_passes_camera_profile_to_isolated_worker(tmp_path: Path, monkeypatch) -> None:
    captured = {}

    class Worker:
        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)
            self.hello = {
                "ctrl_freq": 40.0,
                "longitudinal_speed": 15.0,
                "lateral_speed": 10.0,
                "angular_speed": 2.0 * math.pi,
                "episodes": [
                    {
                        "dataset_index": 0,
                        "official_episode_id": "0",
                        "instruction": "Follow the person.",
                        "scene_id": "scene",
                        "max_steps": 300,
                        "avatar_names": ["male_46", "male_56"],
                        "main_human_semantic_id": 1074,
                    }
                ],
            }

    monkeypatch.setattr("enactive.runtime.simulator.evtbench._EVTBenchWorkerProcess", Worker)
    client = EVTBenchSimulatorClient(
        env_config="stt",
        env_root=tmp_path,
        env_python=tmp_path / "venv/bin/python",
        camera_profile=CAMERA_PROFILE,
    )

    client._ensure_worker()

    assert captured["camera_profile"].views == NAVIGATION_RGB_VIEWS
    assert captured["camera_profile"].mount_height_m == 1.5
    assert captured["camera_profile"].hfov_deg == 120


@pytest.mark.parametrize("scheduled", [False, True])
@pytest.mark.parametrize("change", [
    {"scene_id": "B"},
    {"avatar_names": ["female_31", "male_56", "male_12"]},
    {"avatar_names": ["male_46", "female_31", "male_12"]},
    {"avatar_names": ["male_46", "male_12", "male_56"]},
    {"avatar_names": ["male_46", "male_56"]},
    {"main_human_semantic_id": 1092},
])
def test_asset_recycling_preserves_episode_order_and_collection_rng(tmp_path, monkeypatch, scheduled, change):
    events = []
    workers = []
    catalog = [
        {"dataset_index": index, "scene_id": scene, "official_episode_id": str(index),
         "instruction": f"Follow {index}.", "max_steps": 300,
         "avatar_names": ["male_46", "male_56", "male_12"], "main_human_semantic_id": 1074}
        for index, scene in [(2, "A"), (8, "A"), (13, "A"), (21, "A")]
    ]
    catalog[2].update(change)

    class Worker:
        def __init__(self, **kwargs):
            self.number = len(workers)
            self.closed = False
            self.hello = {"episodes": catalog, "ctrl_freq": 40., "longitudinal_speed": 15.,
                          "lateral_speed": 10., "angular_speed": 2. * math.pi}
            workers.append(self)
            events.append((self.number, "start"))

        def request(self, command):
            assert not self.closed
            events.append((self.number, command))
            if command["command"] == "random_state":
                return {"random_state": ("python-state", "numpy-state")}
            return {"pose_world": [0., 0., 0., 0.]}

        def close(self):
            self.closed = True
            events.append((self.number, "exit"))

    monkeypatch.setattr("enactive.runtime.simulator.evtbench._EVTBenchWorkerProcess", Worker)
    client = EVTBenchSimulatorClient(env_config="stt", env_root=tmp_path, env_python=tmp_path / "python")
    monkeypatch.setattr(client, "_update_observation", Mock())
    specs = client.episodes()
    for spec in specs:
        if scheduled:
            spec.extra["scheduler_seed"] = 42
        client.reset(spec)
    assert len(workers) == 3
    assert events.index((0, "exit")) < events.index((1, "start"))
    assert events.index((1, "exit")) < events.index((2, "start"))
    commands = [entry for _, entry in events if isinstance(entry, dict) and entry["command"] == "reset"]
    assert [c["dataset_index"] for c in commands] == [2, 8, 13, 21]
    assert [c["scene_id"] for c in commands] == [row["scene_id"] for row in catalog]
    assert [c["instruction"] for c in commands] == [row["instruction"] for row in catalog]
    assert [c["avatar_names"] for c in commands] == [row["avatar_names"] for row in catalog]
    assert client._current_spec.instruction == "Follow 21."
    for index, command in enumerate(commands):
        assert ("seed" in command) is scheduled
        if not scheduled and index >= 2:
            assert command["random_state"] == ("python-state", "numpy-state")
        else:
            assert "random_state" not in command
    client.close()
    assert all(worker.closed for worker in workers)
    assert client._worker_asset_identity is None


@pytest.mark.parametrize("detector", [False, True])
@pytest.mark.parametrize("mismatch", [None, "main_urdf", "extra_urdf", "semantic", "detector", "metadata"])
def test_native_reset_checks_rendered_assets_even_when_episode_metadata_matches(detector, mismatch):
    episode = SimpleNamespace(scene_id="A", info={
        "main_humanoid_name": "male_46", "extra_humanoid_names": ["male_56"],
        "main_human_semantic_id": 1074,
    })
    agents = {}
    for index, name in [(0, "male_46"), (2, "male_56")]:
        agents[index] = SimpleNamespace(articulated_agent=SimpleNamespace(
            urdf_path=f"data/humanoids/humanoid_data/{name}/{name}.urdf",
            sim_obj=SimpleNamespace(root_scene_node=SimpleNamespace(semantic_id=1074)),
        ))
    sensor = SimpleNamespace(_human_id=1074)
    env = SimpleNamespace(current_episode=episode, sim=SimpleNamespace(agents_mgr=agents),
                          task=SimpleNamespace(sensor_suite=SimpleNamespace(sensors={
                              "agent_1_main_humanoid_detector_sensor": sensor} if detector else {})))
    if mismatch in {"main_urdf", "extra_urdf"}:
        agents[0 if mismatch == "main_urdf" else 2].articulated_agent.urdf_path = "stale.urdf"
    elif mismatch == "semantic":
        agents[0].articulated_agent.sim_obj.root_scene_node.semantic_id = 1000
    elif mismatch == "detector":
        sensor._human_id = 1000
    elif mismatch == "metadata":
        episode.info["main_humanoid_name"] = "female_31"
    identity = ("A", ("male_46", "male_56"), 1074)
    if mismatch and (detector or mismatch != "detector"):
        with pytest.raises(RuntimeError, match="mismatch"):
            _validate_loaded_episode_assets(env, identity, detector=detector)
    else:
        _validate_loaded_episode_assets(env, identity, detector=detector)


def test_scene_recycling_does_not_start_replacement_when_old_worker_will_not_exit(tmp_path, monkeypatch):
    client = EVTBenchSimulatorClient(env_config="stt", env_root=tmp_path, env_python=tmp_path / "python")
    worker = Mock()
    worker.close.side_effect = RuntimeError("worker still alive")
    client._worker = worker
    client._current_spec = EpisodeSpec("old", "Follow.", "A", {})
    client._worker_asset_identity = ("A", ("male_46", "male_56"), 1074)
    start = Mock()
    monkeypatch.setattr(client, "_ensure_worker", start)
    with pytest.raises(RuntimeError, match="still alive"):
        client.reset(EpisodeSpec("next", "Follow.", "B", {"scheduler_seed": 42,
                     "avatar_names": ["male_46", "male_56"], "main_human_semantic_id": 1074}))
    start.assert_not_called()
    assert client._worker is worker


def test_evtbench_worker_close_refuses_to_leave_a_live_worker(monkeypatch) -> None:
    monkeypatch.delenv("ENACTIVE_SCHEDULER_ADDRESS", raising=False)
    process = Mock()
    process.pid = 4321
    process.poll.return_value = None
    process.wait.side_effect = [
        subprocess.TimeoutExpired("evtbench-worker", 10),
        subprocess.TimeoutExpired("evtbench-worker", 5),
        subprocess.TimeoutExpired("evtbench-worker", 5),
    ]
    worker = object.__new__(_EVTBenchWorkerProcess)
    worker._process = process
    worker.request = Mock(return_value={"ok": True})
    killpg = Mock()
    monkeypatch.setattr("enactive.runtime.simulator.evtbench.os.killpg", killpg)

    with pytest.raises(RuntimeError, match="did not exit after kill"):
        worker.close()

    worker.request.assert_called_once_with({"command": "close"})
    assert killpg.call_args_list == [call(4321, signal.SIGTERM), call(4321, signal.SIGKILL)]
    assert process.wait.call_args_list == [call(timeout=10), call(timeout=5), call(timeout=5)]


@pytest.mark.parametrize(
    ("returncode", "process_state"),
    [(None, "running"), (-signal.SIGABRT, "terminated_by=SIGABRT")],
)
def test_evtbench_worker_protocol_failure_reports_episode_context(returncode, process_state) -> None:
    process = Mock()
    process.pid = 2468
    process.poll.return_value = returncode
    read_fd, write_fd = os.pipe()
    os.close(write_fd)
    process.stdout = os.fdopen(read_fd, "rb")
    worker = object.__new__(_EVTBenchWorkerProcess)
    worker._process = process
    worker._last_command = "step"
    worker._dataset_index = 605
    worker._native_step = 17

    with pytest.raises(RuntimeError) as exc_info:
        worker._receive()
    process.stdout.close()

    message = str(exc_info.value)
    assert "protocol closed before replying" in message
    assert "command=step" in message
    assert "dataset_index=605" in message
    assert "native_step=17" in message
    assert "pid=2468" in message
    assert process_state in message


def test_evtbench_worker_broken_request_pipe_reports_episode_context() -> None:
    process = Mock()
    process.pid = 1357
    process.poll.return_value = None
    process.stdin.write.side_effect = BrokenPipeError
    worker = object.__new__(_EVTBenchWorkerProcess)
    worker._process = process
    worker._last_command = "reset"
    worker._dataset_index = 12
    worker._native_step = 3

    with pytest.raises(RuntimeError) as exc_info:
        worker.request({"command": "step", "velocity": [0.0, 0.0, 0.0]})

    message = str(exc_info.value)
    assert "request pipe failed" in message
    assert "command=step" in message
    assert "dataset_index=12" in message
    assert "native_step=3" in message


def test_canonical_spatial_h8_retimes_to_one_native_tick() -> None:
    trajectory = np.zeros((8, 4), dtype=np.float32)
    trajectory[:, 0] = np.arange(1, 9, dtype=np.float32) * 0.09375

    command = canonical_trajectory_to_evt_command(
        trajectory,
        ctrl_freq=40.0,
        longitudinal_speed=15.0,
        lateral_speed=10.0,
        angular_speed=2.0 * math.pi,
    )

    np.testing.assert_allclose(command.velocity, [1.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(command.target_pose, [0.375, 0.0, 0.0, 0.0], atol=1e-6)
    assert command.selected_row == 4.0
    assert command.held is False


def test_evtbench_controller_interpolates_lateral_prefix() -> None:
    trajectory = np.zeros((8, 4), dtype=np.float32)
    trajectory[:, 1] = np.arange(1, 9, dtype=np.float32) * 0.09375

    command = canonical_trajectory_to_evt_command(
        trajectory,
        ctrl_freq=40.0,
        longitudinal_speed=15.0,
        lateral_speed=10.0,
        angular_speed=2.0 * math.pi,
    )

    np.testing.assert_allclose(command.velocity, [0.0, 1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(command.target_pose[:2], [0.0, 0.25], atol=1e-6)
    assert 2.0 < command.selected_row < 3.0


def test_evtbench_controller_uses_native_euler_body_translation() -> None:
    normalized = np.asarray([0.8, 0.8, 0.8], dtype=np.float64)
    tick_delta = np.asarray([0.375, 0.25, 2.0 * math.pi / 40.0], dtype=np.float64)
    poses = [
        [normalized[0] * tick_delta[0] * fraction,
         normalized[1] * tick_delta[1] * fraction,
         0.0, math.degrees(normalized[2] * tick_delta[2] * fraction)]
        for fraction in np.linspace(0.25, 1.0, 4)
    ]

    command = canonical_trajectory_to_evt_command(
        np.asarray(poses, dtype=np.float32),
        ctrl_freq=40.0,
        longitudinal_speed=15.0,
        lateral_speed=10.0,
        angular_speed=2.0 * math.pi,
    )

    np.testing.assert_allclose(command.velocity, normalized, atol=1e-5)
    assert command.selected_row == 4.0


def test_evtbench_controller_limits_yaw_without_shrinking_reachable_translation() -> None:
    trajectory = np.zeros((8, 4), dtype=np.float32)
    trajectory[:, 1] = np.arange(1, 9, dtype=np.float32) * 0.04
    trajectory[:, 3] = np.arange(1, 9, dtype=np.float32) * 6.0

    command = canonical_trajectory_to_evt_command(
        trajectory,
        ctrl_freq=40.0,
        longitudinal_speed=15.0,
        lateral_speed=10.0,
        angular_speed=2.0 * math.pi,
    )

    assert command.velocity[2] == pytest.approx(1.0)
    assert command.target_pose[3] == pytest.approx(9.0)
    assert command.target_pose[1] > 0.2
    assert np.max(np.abs(command.velocity[:2])) <= 1.0

    native_delta = command.velocity.astype(np.float64) * np.asarray(
        [15.0 / 40.0, 10.0 / 40.0, 2.0 * math.pi / 40.0], dtype=np.float64,
    )
    np.testing.assert_allclose(native_delta[:2], command.target_pose[:2], atol=1e-6)
    assert math.degrees(native_delta[2]) == pytest.approx(command.target_pose[3])



def test_evtbench_controller_holds_sub_025m_spatial_adjustment() -> None:
    trajectory = np.zeros((8, 4), dtype=np.float32)
    trajectory[:, 0] = np.arange(1, 9, dtype=np.float32) * 0.03

    command = canonical_trajectory_to_evt_command(
        trajectory,
        ctrl_freq=40.0,
        longitudinal_speed=15.0,
        lateral_speed=10.0,
        angular_speed=2.0 * math.pi,
    )

    np.testing.assert_array_equal(command.velocity, np.zeros(3, dtype=np.float32))
    assert command.held is True


def test_evtbench_world_pose_uses_forward_left_positive_yaw() -> None:
    client = object.__new__(EVTBenchSimulatorClient)
    client._initial_world_pose = np.array([10.0, 2.0, 20.0, math.pi / 2.0])

    forward = client._relative_pose([10.0, 2.0, 19.0, math.pi / 2.0])
    left = client._relative_pose([9.0, 2.0, 20.0, math.pi / 2.0])
    turned_left = client._relative_pose([10.0, 2.0, 20.0, math.pi])

    np.testing.assert_allclose(forward, [1.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(left, [0.0, 1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(turned_left, [0.0, 0.0, 90.0], atol=1e-6)


def test_evtbench_executes_one_velocity_and_one_native_tick_per_act(tmp_path) -> None:
    class Worker:
        def __init__(self) -> None:
            self.command = None

        def request(self, command):
            self.command = command
            return {
                "done": False,
                "metrics": {},
                "pose_world": [0.0, 0.0, 0.0, 0.0],
                "rgb_views": {view: np.zeros((4, 6, 3), dtype=np.uint8) for view in ("front", "left", "right", "rear")},
                "step": 1,
            }

    client = EVTBenchSimulatorClient(
        env_config="stt",
        env_root=tmp_path,
        env_python=tmp_path / "venv/bin/python",
        action_execute_horizon=8,
    )
    worker = Worker()
    client._worker = worker
    client._current_spec = EpisodeSpec(
        "stt_000000",
        "Follow.",
        "scene",
        {"artifact_id": "stt_000000", "dataset_index": 0, "official_episode_id": "0"},
    )
    client._initial_world_pose = np.zeros(4, dtype=np.float64)
    client._trajectory = [[0.0, 0.0, 0.0]]
    client._control = {
        "ctrl_freq": 40.0,
        "longitudinal_speed": 15.0,
        "lateral_speed": 10.0,
        "angular_speed": 2.0 * math.pi,
    }
    chunk = np.zeros((16, 4), dtype=np.float32)
    chunk[:, 0] = 0.09375
    response = {
        **canonical_continuous_response_fields(
            chunk,
            trajectory_representation="step_delta",
            execute_horizon=8,
            consumer="test",
        ),
        "stop": False,
    }

    client.apply_actions(response)

    assert set(worker.command) == {"command", "velocity"}
    np.testing.assert_allclose(worker.command["velocity"], [1.0, 0.0, 0.0], atol=1e-6)
    assert client._planned_action_rows == 8
    assert client._executed_native_ticks == 1
    assert client._selected_spatial_rows == [4.0]


def test_evtbench_terminal_response_does_not_require_replay_label(tmp_path) -> None:
    class Worker:
        def request(self, command):
            return {
                "done": True,
                "metrics": {"reason": "episode_over", "success": False},
                "pose_world": [0.0, 0.0, 0.0, 0.0],
                "rgb_views": {
                    view: np.zeros((4, 6, 3), dtype=np.uint8)
                    for view in NAVIGATION_RGB_VIEWS
                },
                "step": 1,
                "dagger_teacher_rollout": None,
                "dagger_teacher_failure": None,
            }

    client = EVTBenchSimulatorClient(
        env_config="stt",
        env_root=tmp_path,
        env_python=tmp_path / "venv/bin/python",
        action_execute_horizon=8,
        replay_teacher_mode="evtbench_pose_replay",
        replay_teacher_config=(
            REPO_ROOT / "scripts/configs/dagger/evtbench_pose_replay_teacher.yaml"
        ),
        replay_teacher_config_sha256=(
            "1ae9cfbd46cbdc21957a055632399e91090d1fcb2295bb22cac553c0e87934cd"
        ),
    )
    client._worker = Worker()
    client._current_spec = EpisodeSpec(
        "stt_000000",
        "Follow.",
        "scene",
        {
            "artifact_id": "stt_000000",
            "dataset_index": 0,
            "official_episode_id": "0",
        },
    )
    client._initial_world_pose = np.zeros(4, dtype=np.float64)
    client._trajectory = [[0.0, 0.0, 0.0]]
    client._control = {
        "ctrl_freq": 40.0,
        "longitudinal_speed": 15.0,
        "lateral_speed": 10.0,
        "angular_speed": 2.0 * math.pi,
    }
    chunk = np.zeros((16, 4), dtype=np.float32)
    chunk[:, 0] = 0.09375
    response = {
        **canonical_continuous_response_fields(
            chunk,
            trajectory_representation="step_delta",
            execute_horizon=8,
            consumer="test",
        ),
        "stop": False,
    }

    client.apply_actions(response)

    assert client.is_done() is True
    assert client.get_observation()["dagger_teacher_rollout"] is None
    assert client.get_observation()["dagger_teacher_failure"] is None
    assert client.termination_info()["replay_teacher_failure"] is None


def test_evtbench_stop_executes_one_zero_velocity_tick(tmp_path) -> None:
    class Worker:
        def __init__(self) -> None:
            self.command = None

        def request(self, command):
            self.command = command
            return {
                "done": False,
                "metrics": {},
                "pose_world": [0.0, 0.0, 0.0, 0.0],
                "rgb_views": {
                    view: np.zeros((4, 6, 3), dtype=np.uint8) for view in ("front", "left", "right", "rear")
                },
                "step": 1,
            }

    client = EVTBenchSimulatorClient(
        env_config="stt",
        env_root=tmp_path,
        env_python=tmp_path / "venv/bin/python",
        action_execute_horizon=8,
    )
    worker = Worker()
    client._worker = worker
    client._current_spec = EpisodeSpec(
        "stt_000000",
        "Follow.",
        "scene",
        {"artifact_id": "stt_000000", "dataset_index": 0, "official_episode_id": "0"},
    )
    client._initial_world_pose = np.zeros(4, dtype=np.float64)
    client._trajectory = [[0.0, 0.0, 0.0]]
    client._control = {
        "ctrl_freq": 40.0,
        "longitudinal_speed": 15.0,
        "lateral_speed": 10.0,
        "angular_speed": 2.0 * math.pi,
    }

    client.apply_actions({"stop": True})

    np.testing.assert_array_equal(worker.command["velocity"], [0.0, 0.0, 0.0])
    assert client._executed_native_ticks == 1
    assert client._held_action_ticks == 1


def test_evtbench_dagger_abort_ends_episode_without_advancing_native_tick(tmp_path) -> None:
    client = EVTBenchSimulatorClient(
        env_config="stt",
        env_root=tmp_path,
        env_python=tmp_path / "venv/bin/python",
        action_execute_horizon=8,
    )
    worker = Mock()
    client._worker = worker
    client._current_spec = EpisodeSpec(
        "stt_train_000000",
        "Follow.",
        "scene",
        {"artifact_id": "stt_train_000000", "dataset_index": 0, "official_episode_id": "0"},
    )
    client._metrics = {"reason": "running", "success": False}

    client.apply_actions({"dagger_abort_episode": True, "stop": False})

    assert client.is_done() is True
    assert client.termination_info()["reason"] == "dagger_teacher_unavailable"
    assert client._executed_native_ticks == 0
    worker.request.assert_not_called()


@pytest.mark.parametrize("scheduled", [False, True])
def test_evtbench_observation_exposes_stable_episode_identity(tmp_path, scheduled) -> None:
    client = EVTBenchSimulatorClient(
        env_config="stt",
        env_root=tmp_path,
        env_python=tmp_path / "venv/bin/python",
    )
    response = {
        "pose_world": [10.0, 2.0, 20.0, math.pi / 2.0],
        "oracle_plan": {
            "recovery_path_candidates": [
                [[10.0, 2.0, 20.0], [9.0, 2.0, 20.0]],
                [[10.0, 2.0, 20.0], [10.0, 2.0, 19.0]],
            ],
            "leader_position": [9.0, 2.0, 19.0],
            "predicted_leader_position": [8.75, 2.0, 19.0],
            "leader_motion_source": "actual_displacement",
            "leader_planned_step_distance_m": 0.25,
        },
        "rgb_views": {view_name: np.zeros((4, 6, 3), dtype=np.uint8) for view_name in NAVIGATION_RGB_VIEWS},
        "step": 0,
    }

    client._act_step_id = 0
    client._current_spec = EpisodeSpec(
        "stt_000012",
        "Follow the person.",
        "scene-1",
        {
            "artifact_id": "stt_000012",
            "dataset_index": 12,
            "official_episode_id": "episode-1",
        },
    )
    client._initial_world_pose = np.asarray(response["pose_world"], dtype=np.float64)
    if scheduled:
        client._current_spec.extra["scheduler_lease_id"] = "first-lease"
    client._control = {
        "ctrl_freq": 40.0,
        "longitudinal_speed": 15.0,
        "lateral_speed": 10.0,
        "angular_speed": 2.0 * math.pi,
    }
    client._trajectory = [[0.0, 0.0, 0.0]]
    client._update_observation(response, reset=True)
    first = client.get_observation()

    client._act_step_id = 1
    client._update_observation({**response, "step": 1})
    same_episode = client.get_observation()

    client._act_step_id = 0
    client._current_spec = EpisodeSpec(
        "stt_000034",
        "Track the person.",
        "scene-2",
        {
            "artifact_id": "stt_000034",
            "dataset_index": 34,
            "official_episode_id": "episode-2",
        },
    )
    client._initial_world_pose = np.asarray(response["pose_world"], dtype=np.float64)
    if scheduled:
        client._current_spec.extra["scheduler_lease_id"] = "second-lease"
    client._trajectory = [[0.0, 0.0, 0.0]]
    client._update_observation(response, reset=True)
    second = client.get_observation()

    assert first["env_id"].startswith("evtbench-")
    assert second["env_id"] == first["env_id"]
    assert first["assignment_id"] == ("first-lease" if scheduled else f"{first['env_id']}:stt_000012")
    assert same_episode["assignment_id"] == first["assignment_id"]
    assert second["assignment_id"] == ("second-lease" if scheduled else f"{first['env_id']}:stt_000034")
    if scheduled:
        client._current_spec.extra["scheduler_lease_id"] = "retry-lease"
        client._update_observation(response, reset=True)
        retried = client.get_observation()
        assert retried["assignment_id"] != second["assignment_id"]
        assert (retried["episode_id"], retried["dataset_index"]) == (second["episode_id"], second["dataset_index"])
    assert first["artifact_id"] == "stt_000012"
    assert first["dataset_index"] == 12
    assert first["official_episode_id"] == "episode-1"
    assert first["step_id"] == 0
    assert first["native_step"] == 0
    assert tuple(first["rgb_views"]) == NAVIGATION_RGB_VIEWS
    assert first["rgb"] is first["rgb_views"]["front"]
    assert first["client_trajectory_xyyaw_m"] == [[0.0, 0.0, 0.0]]
    prepared = client.prepare_observation_for_act(first)
    assert "rgb" not in prepared
    assert "client_trajectory_xyyaw_m" not in prepared
    assert tuple(prepared["rgb_views"]) == NAVIGATION_RGB_VIEWS
    parsed = CanonicalAdapter(debug_dir_fallback=tmp_path).parse_request(
        {"observation": prepared}
    )
    np.testing.assert_array_equal(parsed.rgb, first["rgb_views"]["front"])
    np.testing.assert_allclose(
        first["dynamic_teacher_plan"]["recovery_path_candidates_xy_model"],
        [[[0.0, 0.0], [0.0, 1.0]], [[0.0, 0.0], [1.0, 0.0]]],
        atol=1e-6,
    )
    np.testing.assert_allclose(first["dynamic_teacher_plan"]["leader_xy_model"], [1.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(
        first["dynamic_teacher_plan"]["predicted_leader_xy_model"],
        [1.0, 1.25],
        atol=1e-6,
    )
    assert first["dynamic_teacher_plan"]["leader_motion_source"] == "actual_displacement"
    assert first["dynamic_teacher_plan"]["leader_planned_step_distance_m"] == 0.25
    assert first["dynamic_execution_control"] == client._control
    assert same_episode["step_id"] == 1
    assert same_episode["native_step"] == 1
