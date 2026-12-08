"""HM3D contracts, using tiny fake workers/envs; never open benchmark assets."""

import copy
import hashlib
import json
import logging
import math
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest

from enactive.runtime.client.deploy import _run_one_episode
from enactive.runtime.client.policy import EnactiveServerClient
from enactive.evaluation.online.hm3d_results import finalize_results
from enactive.runtime.simulator import hm3d, SIMULATOR_CLIENTS
from enactive.runtime.simulator.base import NAVIGATION_RGB_VIEWS, SimulatorActionPlan
from enactive.runtime.simulator.base import EpisodeSpec
from enactive.runtime.simulator.canonical import CanonicalAdapter
from enactive.runtime.simulator.continuous import canonical_response_to_trajectory
from enactive.runtime.simulator.hm3d_worker import (
    NativeRuntime,
    habitat_pose_to_se2,
    load_collection_shards,
    scene_path,
    verify_collection_shard,
)


ROOT = Path(__file__).resolve().parents[2]


def test_official_scene_and_scene_config_prefixes():
    root = Path("/flat/hm3d-v2")
    assert scene_path("/flat/hm3d-v2/hm3d_v0.2/minival/00800-scene/scene.basis.glb", root) == \
        "/flat/hm3d-v2/hm3d/val/00800-scene/scene.basis.glb"
    assert scene_path("./data/scene_datasets/hm3d_v0.2/hm3d_annotated_basis.scene_dataset_config.json", root) == \
        "/flat/hm3d-v2/hm3d/hm3d_annotated_basis.scene_dataset_config.json"


def test_collection_shard_is_verified_lazily_against_manifest(tmp_path):
    subset = tmp_path / "subset"
    shard = subset / "content" / "scene-a.json.gz"
    shard.parent.mkdir(parents=True)
    shard.write_bytes(b"original shard")
    (subset / "manifest.json").write_text(json.dumps({
        "schema": "hm3d_v2_train_subset_v1",
        "selection_identity": "subset-sha",
        "shards": [{
            "scene": "scene-a",
            "file": "content/scene-a.json.gz",
            "sha256": hashlib.sha256(shard.read_bytes()).hexdigest(),
        }],
    }))
    shards = load_collection_shards(subset, "subset-sha")
    assert verify_collection_shard(shards, "scene-a") == shard
    shard.write_bytes(b"changed after manifest")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        verify_collection_shard(shards, "scene-a")


def response(stop=False, chunk=None):
    return CanonicalAdapter(debug_dir_fallback=Path(".")).action_response(SimulatorActionPlan(
        wants_stop=stop, action_chunk=np.zeros((16, 4)) if chunk is None else chunk,
        trajectory_representation="step_delta", execute_horizon=8, extra={"replan_rounds": 0},
    ))


@pytest.mark.parametrize("command", ["initialize", "reset", "step"])
def test_worker_waits_for_native_response_without_a_wall_clock_cutoff(command):
    parent, child = multiprocessing.Pipe()
    def respond():
        assert child.recv() == {"command": command}
        time.sleep(.05)
        child.send({"native_complete": True})
        child.close()
    thread = threading.Thread(target=respond)
    thread.start()
    worker = hm3d.NativeWorkerProcess.__new__(hm3d.NativeWorkerProcess)
    # Compress the old 600s deadline while retaining an actual delayed IPC reply.
    worker._pipe = NS(send=parent.send, recv=parent.recv, poll=lambda _: parent.poll(.01))
    try:
        assert worker.request({"command": command}) == {"native_complete": True}
    finally:
        thread.join(timeout=2)
        parent.close()


def test_native_worker_initializes_in_isolated_environment_and_closes(tmp_path, monkeypatch):
    from enactive.runtime.simulator.native_worker import NativeWorkerProcess

    script = tmp_path / "worker.py"
    script.write_text(
        "import os, sys\n"
        "from multiprocessing.connection import Connection\n"
        "pipe = Connection(int(sys.argv[2]))\n"
        "request = pipe.recv()\n"
        "pipe.send({'command': request['command'], 'value': request['value'], "
        "'pythonpath': os.environ.get('PYTHONPATH')})\n"
        "try:\n"
        "    while True:\n"
        "        pipe.send(pipe.recv())\n"
        "except EOFError:\n"
        "    pipe.close()\n"
    )
    monkeypatch.setenv("PYTHONPATH", "/invalid/parent/runtime")
    worker = NativeWorkerProcess(Path(sys.executable), {"value": 7}, worker_script=script)
    try:
        assert worker.hello == {"command": "initialize", "value": 7, "pythonpath": None}
        assert worker.request({"command": "step", "action": 2}) == {"command": "step", "action": 2}
    finally:
        worker.close()
    assert worker._process.returncode == 0


@pytest.mark.parametrize("error", [EOFError, BrokenPipeError, OSError])
def test_worker_preserves_actual_transport_failure(error):
    failure = error("pipe unavailable")
    def recv():
        raise failure
    worker = hm3d.NativeWorkerProcess.__new__(hm3d.NativeWorkerProcess)
    worker._pipe = NS(send=lambda _: None, poll=lambda _: True, recv=recv)
    with pytest.raises(error) as caught:
        worker.request({"command": "step"})
    assert caught.value is failure


class Worker:
    def __init__(self, python, options, *, worker_script=None):
        self.commands = []
        self.views = options["rgb_view_names"]
        self.native_step = 0
        self.max_steps = options["max_episode_steps"] or 1000
        self.hello = {"velocity": {"lin_vel_range": [0.0, 0.3], "ang_vel_range": [-0.45, 0.45],
                                   "time_step": 0.1},
                      "max_episode_steps": self.max_steps,
                      "config": {}, "versions": {}, "episodes": [
                          {"dataset_index": i, "episode_id": "0", "scene_id": f"hm3d/scene{i}.glb",
                           "object_category": "chair"} for i in range(2)]}

    def request(self, command):
        self.commands.append(command)
        stopped = bool(command.get("stop"))
        self.native_step = self.native_step + 1 if command["command"] == "step" else 0
        at_limit = self.native_step >= self.max_steps
        return {"pose": [0.0, 0.0, 0.0], "rgb_views": {
            name: np.full((3, 4, 3), i, dtype=np.uint8) for i, name in enumerate(self.views)},
            "depth": np.ones((3, 4), dtype=np.float32), "camera_height": 1.5,
            "native_step": self.native_step, "done": stopped or at_limit,
            "termination_reason": "model_stop" if stopped else ("native_step_limit" if at_limit else ""),
            "metrics": {"success": 0.0, "spl": 0.0, "soft_spl": 0.25, "num_steps": 1},
            "execution": {"velocity_ticks": [[0, 0, 0.1]]} if command["command"] == "step" else {}}

    def close(self):
        pass


class CollectionWorker(Worker):
    def __init__(self, python, options, *, worker_script=None):
        super().__init__(python, options)
        self.selection_identity = options["selection_identity"]
        self.hello.update(
            collection=True,
            selection_identity=self.selection_identity,
            loaded_scene=None,
            episodes=[],
        )

    def request(self, command):
        self.commands.append(command)
        if command["command"] == "load_scene":
            self.scene = command["scene"]
            return {
                "loaded_scene": self.scene,
                "episode_count": 1,
                "selection_identity": self.selection_identity,
                "reused": False,
            }
        self.native_step = self.native_step + 1 if command["command"] == "step" else 0
        stopped = bool(command.get("stop"))
        plan = {
            "schema": "hm3d_teacher_plan_v2",
            "status": "ready",
            "selection_identity": self.selection_identity,
            "source_step": self.native_step,
            "episode_id": "source-episode",
            "dataset_index": 12,
            "scene": self.scene,
            "target_identity": ["chair", 0, 0],
            "current_pose": [0.0, 0.0, 0.0],
            "path_xy": [[0.0, 0.0], [1.0, 0.0]],
            "reference_path_xy": [[0.0, 0.0], [1.0, 0.0]],
            "distance_to_goal_m": 1.0,
        }
        return {
            "pose": [0.0, 0.0, 0.0],
            "rgb_views": {name: np.zeros((3, 4, 3), dtype=np.uint8) for name in self.views},
            "depth": np.ones((3, 4), dtype=np.float32),
            "camera_height": 1.5,
            "native_step": self.native_step,
            "done": stopped,
            "termination_reason": "model_stop" if stopped else "",
            "metrics": {"success": 0.0, "spl": 0.0, "soft_spl": 0.25, "distance_to_goal": 1.0},
            "execution": ({"execution_owner": command.get("execution_owner")} if command["command"] == "step" else {}),
            "hm3d_teacher_plan": plan,
        }


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(hm3d, "NativeWorkerProcess", Worker)
    value = hm3d.HM3DSimulatorClient(env_root="/not-opened", env_python=sys.executable, output=str(tmp_path),
                                   current_view_names=NAVIGATION_RGB_VIEWS)
    value.reset(value.episodes()[0])
    return value


def test_observation_registration_and_sequential_reset(client):
    assert "hm3d" in SIMULATOR_CLIENTS
    obs = client.prepare_observation_for_act(client.get_observation())
    parsed = CanonicalAdapter(debug_dir_fallback=client.output).parse_request({"observation": obs})
    assert parsed.instruction == "Find a chair."
    assert list(parsed.rgb_views) == list(NAVIGATION_RGB_VIEWS)
    np.testing.assert_array_equal(parsed.state_xyzyaw, [0, 0, 1.5, 0])
    assert obs["navigation_task"] == "objectnav" and "executed_actions" not in obs
    assert parsed.raw["stop_endpoint_threshold_m"] == 0.1
    assert parsed.raw["motion_yaw_tolerance_deg"] == 7.5
    assert obs["client_capabilities"]["chunk_execute_horizon"] == 8
    assert not client.capabilities.temporal_action_chunks
    client.apply_actions(response())
    assert client.get_observation()["previous_execution_control"]
    client.reset(client.episodes()[1])
    after = client.get_observation()
    assert after["assignment_id"] != obs["assignment_id"]
    assert after["env_id"] == obs["env_id"]
    assert after["step_id"] == 0 and not after["previous_execution_control"]
    assert after["client_trajectory_xyyaw_m"] == [[0, 0, 0]]


@pytest.mark.parametrize("category,display", [("plant", "plant"), ("tv_monitor", "TV monitor")])
def test_category_display_changes_policy_text_only(monkeypatch, tmp_path, category, display):
    class CategoryWorker(Worker):
        def __init__(self, python, options, *, worker_script=None):
            super().__init__(python, options)
            self.hello["episodes"][0]["object_category"] = category

    monkeypatch.setattr(hm3d, "NativeWorkerProcess", CategoryWorker)
    client = hm3d.HM3DSimulatorClient(
        env_root="/not-opened", env_python=sys.executable, output=str(tmp_path),
        current_view_names=("front",),
    )
    spec = client.episodes()[0]
    client.reset(spec)
    parsed = CanonicalAdapter(debug_dir_fallback=tmp_path).parse_request(
        {"observation": client.prepare_observation_for_act(client.get_observation())}
    )
    assert parsed.instruction == f"Find a {display}."
    assert spec.extra["object_category"] == category
    assert client._worker.hello["episodes"][0]["object_category"] == category
    client.close()


def test_collection_loads_only_leased_scene_and_carries_teacher_contract(monkeypatch, tmp_path):
    monkeypatch.setattr(hm3d, "NativeWorkerProcess", CollectionWorker)
    client = hm3d.HM3DSimulatorClient(
        env_root="/not-opened",
        env_python=sys.executable,
        output=str(tmp_path),
        eval_split="train",
        collection=True,
        subset_root=str(tmp_path / "subset"),
        selection_identity="subset-sha",
    )
    spec = EpisodeSpec(
        "source-episode",
        "Find a chair.",
        "hm3d_v0.2/train/scene/scene.basis.glb",
        {"dataset_index": 12, "artifact_id": "train_000012", "source_scene": "scene"},
    )
    with pytest.raises(RuntimeError, match="manifest"):
        client.episodes()
    client.reset(spec)
    assert [row["command"] for row in client._worker.commands[:2]] == ["load_scene", "reset"]
    observation = client.get_observation()
    assert observation["hm3d_teacher_plan"]["episode_id"] == spec.episode_id
    assert observation["reference_path_gps"] == [[0.0, 0.0], [1.0, 0.0]]
    assert spec.extra["max_act_calls"] == 1000
    teacher = response()
    teacher["dagger_execute_teacher"] = True
    client.apply_actions(teacher)
    assert client._worker.commands[-1]["execution_owner"] == "teacher"

    client.apply_actions({"dagger_abort_episode": True})
    terminal = client.termination_info()
    assert terminal["reason"] == "accepted_teacher_unavailable"
    assert not terminal["native_complete"]
    client.close()


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_optional_invalid_depth_does_not_abort_valid_rgb_inference(client, invalid):
    observation = client.get_observation()
    observation["depth"][0, 0] = invalid
    prepared = client.prepare_observation_for_act(observation)
    parsed = CanonicalAdapter(debug_dir_fallback=client.output).parse_request({"observation": prepared})
    assert parsed.depth is None
    assert list(parsed.rgb_views) == list(NAVIGATION_RGB_VIEWS)
    for name in NAVIGATION_RGB_VIEWS:
        np.testing.assert_array_equal(parsed.rgb_views[name], observation["rgb_views"][name])


def test_finite_depth_is_preserved(client):
    observation = client.get_observation()
    prepared = client.prepare_observation_for_act(observation)
    np.testing.assert_array_equal(prepared["depth"], observation["depth"])


def test_coordinates_cumulative_yaw_and_spatial_prefix():
    np.testing.assert_allclose(habitat_pose_to_se2([0, 0, -2], [0, 0, 0, 1]), [2, 0, 0])
    left = habitat_pose_to_se2([-2, 0, 0], [0, math.sqrt(0.5), 0, math.sqrt(0.5)])
    np.testing.assert_allclose(left, [0, 2, math.pi / 2], atol=1e-7)
    np.testing.assert_allclose(hm3d.episode_geometry.relative_pose([0, 2, math.pi], [0, 0, math.pi / 2]), [2, 0, 90], atol=1e-7)
    chunk = np.zeros((16, 4))
    chunk[0] = [0.2, 0, 0, 90]
    chunk[1] = [0.8, 0, 0, 0]
    trajectory = canonical_response_to_trajectory(response(chunk=chunk), consumer="test")
    path = hm3d.execution_path(trajectory)
    # The whole executed prefix survives: yaw in radians, forward/left in meters,
    # and no clipping to a bounded waypoint box.
    assert len(path) == 8
    assert path[0] == pytest.approx([0.2, 0.0, math.pi / 2])
    # The 0.8 m row used to be truncated to the 0.5 m waypoint box.
    assert path[-1] == pytest.approx([0.2, 0.8, math.pi / 2])
    malformed = response()
    malformed["continuous_action"] = [[0, 0, 0, 0]]
    with pytest.raises(ValueError, match="shape"):
        canonical_response_to_trajectory(malformed, consumer="test")


def test_motion_command_carries_the_spatial_prefix(client):
    chunk = np.zeros((16, 4), dtype=np.float32)
    chunk[:, 0] = 1.5 / 16
    result = response(chunk=chunk)
    client.apply_actions(result)
    command = client._worker.commands[-1]
    assert "waypoint" not in command and "selected_row" not in command
    assert command["path"] == hm3d.execution_path(
        canonical_response_to_trajectory(result, consumer="test"))
    assert len(command["path"]) == 8
    assert command["chunk_execute_horizon"] == 8


def test_native_command_contains_only_python_primitives(client):
    result = response()
    result["continuous_action"] = np.full((16, 4), [0.3, 0.1, 0, 10], dtype=np.float32)
    client.apply_actions(result)
    def check(value):
        if isinstance(value, dict):
            for key, item in value.items():
                assert type(key) is str
                check(item)
        elif isinstance(value, list):
            for item in value:
                check(item)
        else:
            assert type(value) in {str, float, int, bool}
    check(client._worker.commands[-1])


def test_canonical_stop_has_no_motion_chunk_and_reaches_worker(client, monkeypatch):
    result = response(stop=True)
    assert not {"continuous_action", "action_horizon", "chunk_execute_horizon"}.intersection(result)
    def reject_motion(*args, **kwargs):
        pytest.fail("STOP must not be parsed as a motion trajectory")
    monkeypatch.setattr(hm3d, "canonical_response_to_trajectory", reject_motion)
    client.apply_actions(result)
    assert client._worker.commands[-1] == {
        "command": "step", "stop": True, "path": [],
        "execution_owner": "student",
        "chunk_execute_horizon": 0, "planned_chunk": [],
    }
    assert client.is_done() and client.termination_info()["reason"] == "model_stop"


@pytest.mark.parametrize("finalize_error", [False, True])
def test_stop_delivered_and_protocol_failure_preserves_native_metrics(client, tmp_path, finalize_error):
    finals = []
    def end_episode(**kwargs):
        finals.append(kwargs)
        if finalize_error:
            raise RuntimeError("ACK unavailable")
        return {"ok": True}
    policy = NS(act=lambda _: response(stop=True), end_episode=end_episode)
    result = _run_one_episode(client, policy, tmp_path, spec=client.episodes()[0], episode_index=0)
    assert client._worker.commands[-1]["stop"] is True
    assert finals[0]["observation"]["native_step"] == 1
    assert result["termination_info"]["native_complete"] and result["success"] is False
    if finalize_error:
        assert "ACK unavailable" in result["server_episode_end_error"]
    # A single selected episode; no reading of any real dataset.
    config_path = tmp_path / "effective_benchmark_config.json"
    config = json.loads(config_path.read_text())
    config["episodes"] = config["episodes"][:1]
    config_path.write_text(json.dumps(config))
    assert finalize_results(tmp_path, {"episodes": [result]}) == int(finalize_error)
    summary = json.loads((tmp_path / "benchmark_summary.json").read_text())
    assert summary["native_finished_protocol_failed"] == int(finalize_error)
    assert summary["completed"] == int(not finalize_error)


def test_pure_control_ack_does_not_execute_native_step(client, monkeypatch):
    from enactive.runtime.client import policy as policy_transport
    requests = []
    replies = iter([
        {"replan_required": True, "control_event": {"type": "high_policy_replan", "token": "t1"}},
        response(stop=True),
    ])
    def post(url, payload, **kwargs):
        requests.append(copy.deepcopy(payload))
        return NS(text=json.dumps(next(replies)))
    monkeypatch.setattr(policy_transport, "_post_act", post)
    policy = EnactiveServerClient("http://localhost:1/act", action_chunking="sync")
    before = len(client._worker.commands)
    result = policy.act(client.prepare_observation_for_act(client.get_observation()))
    assert result["stop"] and len(client._worker.commands) == before
    assert requests[1]["observation"]["control_event"]["token"] == "t1"


def test_managed_server_start_failure_is_one_finite_attempt(tmp_path):
    # Real shell control flow, with a fake server executable that exits immediately.
    scripts = tmp_path / "scripts/entrypoints/eval"
    (scripts / "clients").mkdir(parents=True)
    script = scripts / "policy_server_eval.sh"
    script.write_text((ROOT / "scripts/entrypoints/eval/policy_server_eval.sh").read_text())
    (scripts / "clients/hm3d.sh").write_text("exit 0\n")
    python = tmp_path / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text("#!/bin/sh\nexit 1\n")
    python.chmod(0o755)
    output = tmp_path / "out"
    env = {**os.environ, "ENACTIVE_CLIENT_BACKEND": "hm3d", "OUT": str(output),
           "TARGET": "0", "PORT": "0", "GPU": "0", "MODEL": "unused", "PROMPT": "unused"}
    completed = subprocess.run(["bash", str(script)], env=env, capture_output=True, timeout=10)
    assert completed.returncode == 1
    assert (output / "status.txt").read_text().count("attempt=") == 1


def test_hm3d_launcher_does_not_add_an_inference_deadline(tmp_path):
    python = tmp_path / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$OUT/arguments"\n')
    python.chmod(0o755)
    env = {**os.environ, "REPO_ROOT": str(tmp_path), "OUT": str(tmp_path),
           "HM3D_ROOT": "unused", "HM3D_PYTHON": "unused", "GPU": "0", "PORT": "12345", "TARGET": "0"}
    subprocess.run(["bash", str(ROOT / "scripts/entrypoints/eval/clients/hm3d.sh")], env=env, check=True)
    arguments = (tmp_path / "arguments").read_text().splitlines()
    assert arguments[arguments.index("--timeout") + 1] == "0"


@pytest.mark.parametrize("ending", ["stop", "server_error", "step_limit"])
def test_direct_entrypoint_owns_results_and_exit_code(monkeypatch, tmp_path, ending):
    from scripts.entrypoints.realworld import deploy_client as entry
    def act(obs):
        if ending == "server_error":
            raise RuntimeError("policy unavailable")
        return response(stop=ending == "stop")
    policy = NS(url="http://fake/act", health_status=lambda: (True, "ready"),
                runtime_status=lambda: {"current_view_names": NAVIGATION_RGB_VIEWS},
                configure_action_chunking_backend=lambda **kw: "sync", resolved_rtc_strategy=lambda: None,
                act=act,
                end_episode=lambda **kw: {"ok": True})
    monkeypatch.setattr(entry, "EnactiveServerClient", lambda *a, **k: policy)
    monkeypatch.setattr(hm3d, "NativeWorkerProcess", Worker)
    monkeypatch.delenv("ENACTIVE_SCHEDULER_ADDRESS", raising=False)
    args = entry._build_parser().parse_args([
        "--backend", "hm3d", "--env-root", "/not-opened", "--env-python", sys.executable,
        "--output", str(tmp_path), "--env-max-steps", "1",
    ])
    assert entry._run_client(args, logging.getLogger(__name__)) == int(ending == "server_error")
    summary = json.loads((tmp_path / "benchmark_summary.json").read_text())
    assert summary["complete"] == (ending != "server_error")
    assert not summary["partial"]


def test_scheduled_hm3d_client_leaves_results_to_the_coordinator(monkeypatch, tmp_path):
    """A scheduled pool must not finalize per-worker results during shutdown."""

    from scripts.entrypoints.realworld import deploy_client as entry

    policy = NS(url="http://fake/act", health_status=lambda: (True, "ready"),
                runtime_status=lambda: {"current_view_names": NAVIGATION_RGB_VIEWS},
                configure_action_chunking_backend=lambda **kw: "sync", resolved_rtc_strategy=lambda: None,
                act=lambda _: response(stop=True), end_episode=lambda **kw: {"ok": True})
    monkeypatch.setattr(entry, "EnactiveServerClient", lambda *a, **k: policy)
    monkeypatch.setattr(hm3d, "NativeWorkerProcess", Worker)
    monkeypatch.setenv("ENACTIVE_SCHEDULER_ADDRESS", "http://127.0.0.1:1")
    monkeypatch.setattr(entry, "run_episodes",
                        lambda *a, **k: {"completed": 3, "scheduler_stop": "all_tasks_claimed"})
    args = entry._build_parser().parse_args([
        "--backend", "hm3d", "--env-root", "/not-opened", "--env-python", sys.executable,
        "--output", str(tmp_path), "--env-max-steps", "1",
    ])
    assert entry._run_client(args, logging.getLogger(__name__)) == 0
    assert not (tmp_path / "benchmark_summary.json").exists()


def test_objectnav_explicit_statistics_preserve_numeric_contract(tmp_path):
    import torch
    from enactive.core.common.navigation_normalization import NavigationNormalization, NavigationStats
    from enactive.runtime.inference.navigation.normalization import NavigationNormalizers
    stats = NavigationStats((0, 0, 1.5, -180), (10, 10, 1.5, 180), (-1, -2, 0, -30), (1, 2, 0, 30))
    path = tmp_path / "normalization.json"
    path.write_text(json.dumps(NavigationNormalization((("vln", stats),)).to_dict()))
    normalizer = NavigationNormalizers(tmp_path, normalization_path=path, normalization_task="vln").for_task("objectnav")
    assert normalizer.selection.navigation_task == "objectnav"
    assert normalizer.selection.normalization_task == "vln"
    np.testing.assert_array_equal(normalizer.denormalize_action_pred(torch.zeros((16, 4))).numpy(), np.zeros((16, 4)))


@pytest.mark.parametrize("ack_fails", [False, True])
def test_scheduled_hm3d_stop_reaches_native_step_before_ack_and_publication(client, tmp_path, monkeypatch, ack_fails):
    from enactive.core.common import episode_scheduler_protocol
    from enactive.evaluation.online import dynamic_evaluation
    from enactive.evaluation.online.dynamic_evaluation import make_tasks, run_scheduled_backend
    from enactive.evaluation.online.episode_scheduler import EpisodeScheduler, SchedulerServer
    from enactive.core.common.episode_scheduler_protocol import SchedulerClient
    from enactive.evaluation.online.hm3d_results import merge_scheduled_hm3d_results, validate_hm3d

    monkeypatch.delenv("ENACTIVE_DAGGER_COLLECT", raising=False)
    items = [{"dataset_index": spec.extra["dataset_index"], "scene_id": spec.scene_id,
              "episode_id": spec.episode_id} for spec in client.episodes()]
    tasks = make_tasks({"split": "val", "dataset_identity": "fake", "benchmark_seed": 7}, items, "hm3d")
    ledger = EpisodeScheduler(tmp_path / "scheduler", tasks, {}, validate_hm3d)
    server = SchedulerServer(ledger)
    ledger.state["processes"]["worker:0"] = {"generation": 1, "closed": False}
    control = SchedulerClient(server.address, ledger.token, "0", 1)
    worker, endings = client._worker, []
    result_writes = []
    atomic_json = episode_scheduler_protocol.atomic_json

    def record_write(path, payload):
        if Path(path).name == "result.json":
            result_writes.append(Path(path))
        atomic_json(path, payload)

    monkeypatch.setattr(episode_scheduler_protocol, "atomic_json", record_write)
    monkeypatch.setattr(dynamic_evaluation, "atomic_json", record_write)

    def end_episode(**kwargs):
        if kwargs["termination_kind"] == "client_close":
            return None
        # Covers native STOP -> native step -> session ACK ordering.
        assert worker.commands[-1]["stop"] is True and worker.native_step == 1
        endings.append(kwargs)
        if ack_fails:
            raise RuntimeError("episode_end unavailable")
        return {"ok": True}
    policy = NS(act=lambda _: response(stop=True), end_episode=end_episode)
    try:
        if ack_fails:
            with pytest.raises(RuntimeError, match="episode_end unavailable"):
                run_scheduled_backend(client, policy, tmp_path, control, run_one_episode=_run_one_episode)
            assert not ledger.result_paths()
            row = next(r for r in ledger.state["episodes"].values() if r["status"] == "running")
            path = Path(row["lease"]["result_path"])
            assert path.is_file() and not (path.parent / "completion.json").exists()
            assert result_writes == [path]
            ledger.state["status"] = "incomplete"
            merge_scheduled_hm3d_results([], ledger.output, items, scheduler_state=ledger.state)
            summary = json.loads((ledger.output / "benchmark_summary.json").read_text())
            assert summary["native_finished_protocol_failed"] == 1
            assert summary["missing_dataset_indices"] == [0, 1]
        else:
            result = run_scheduled_backend(client, policy, tmp_path, control, run_one_episode=_run_one_episode)
            assert result["completed"] == 2 and len(ledger.result_paths()) == 2
            assert result_writes == ledger.result_paths()
            assert len(endings) == len(tasks)
            identities = [r["session"] for r in ledger.state["episodes"].values()]
            assert identities[0]["assignment_id"] != identities[1]["assignment_id"]
            assert all(r["status"] == "completed" for r in ledger.state["episodes"].values())
            seeded_resets = [cmd for cmd in worker.commands if cmd["command"] == "reset" and cmd.get("seed") is not None]
            assert [cmd["seed"] for cmd in seeded_resets] == [task["seed"] for task in tasks]
        assert endings
    finally:
        server.close()
        ledger.close()


def test_native_scheduler_seed_is_reset_before_each_retry(monkeypatch):
    events = []
    worker = NativeRuntime.__new__(NativeRuntime)
    worker.env = NS(seed=lambda value: events.append(("seed", value)),
                    reset=lambda: events.append(("reset",)) or {})
    worker.by_index = {2: "episode"}
    worker.collection = False
    worker.control = {}
    worker.observation = lambda: {}
    monkeypatch.setitem(sys.modules, "habitat.utils.controller_wrapper",
                        NS(DiffDriveVelocityController=lambda *a, **k: None))
    worker.reset(2, seed=123)
    worker.reset(2, seed=123)
    assert events == [("seed", 123), ("reset",), ("seed", 123), ("reset",)]
