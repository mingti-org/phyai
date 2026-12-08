"""ARX Stage 2 contract tests with CPU fixtures and a fake loopback executor."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import asyncio
import json
import threading
import time
import uuid

import numpy as np
import pytest

from enactive.training.rl.backends import get_rl_env_backend
from enactive.training.rl.backends.arx import action_encoding
from enactive.runtime.simulator.arx_rlt import ARX_RLT_PROTOCOL
from enactive.training.rl.config import load_rl_config, validate_rl_config
from tools.ci.fixtures.rlt_model import tiny_rlt_model


_REPO = Path(__file__).resolve().parents[2]
_PRESET = _REPO / "scripts/configs/rl/arx_mock_rlt_ac_1arx_1slot.yaml"
_VIEWS = ("base", "left_wrist", "right_wrist")
_WARMUP = {
    "schema": "replay_chunks_critic_updates_v1",
    "min_replay_records": 4,
    "actor_enable_after_critic_updates": 8,
}


def _control(env, action):
    return env.control({"action": action, "episode_id": env.episode_id, "request_id": uuid.uuid4().hex})


def _checkpoint_fixture(path):
    from safetensors.numpy import save_file

    from enactive.core.checkpoint.schema import CHECKPOINT_MANIFEST_SCHEMA, CHECKPOINT_MANIFEST_VERSION
    from enactive.core.checkpoint.sidecars import write_checkpoint_prompt_resource
    from enactive.core.prompt.resources import PROMPT_RESOURCE_FILENAME
    from tools.ci.fixtures.checkpoint_config import action_flow_checkpoint_config

    path.mkdir()
    recipe = _REPO / "scripts/configs/prompts/openpi_pi05_instruction_3view.py"
    prompt = write_checkpoint_prompt_resource(path, recipe)
    config = {**action_flow_checkpoint_config(), "rlt": {"embed_dim": 8}, "prompt_path": prompt}
    manifest = {
        "schema": CHECKPOINT_MANIFEST_SCHEMA,
        "version": CHECKPOINT_MANIFEST_VERSION,
        "model_family": "layerwise",
        "metadata_file": "vla_metadata.json",
        "prompt_resource_file": PROMPT_RESOURCE_FILENAME,
        "runtime": {
            "artifact_stage": "converted_policy",
            "action_horizon": 50,
            "valid_action_dim": 14,
            "trajectory_representation": "chunk_anchor",
            "num_inference_steps": 5,
        },
    }
    action = {
        "shape": [14],
        "absolute": False,
        "representation": "chunk_anchor",
        "delta_mask": [True] * 6 + [False] + [True] * 6 + [False],
    }
    metadata = {
        "joint_position": {"robot_type": "ARX_X5", "modalities": {"action": {"joint_position": action}}},
    }
    for name, payload in (
        ("config.json", config), ("checkpoint_manifest.json", manifest), ("vla_metadata.json", metadata),
    ):
        (path / name).write_text(json.dumps(payload))
    save_file({"fixture": np.ones(1, dtype=np.float32)}, str(path / "model.safetensors"))
    return path


def test_mock_preset_through_ordinary_workers_ingests_executed_replay(tmp_path, monkeypatch):
    pytest.importorskip("rlinf")
    from omegaconf import OmegaConf
    import torch

    from enactive.training.rl.algorithms.rlt_config import RLTAlgorithm
    from enactive.training.rl.common.rlt_arx_replay import ARX_REPLAY_SEMANTICS, EXECUTED_CRITIC_ACTION
    from enactive.training.rl.rlinf.rlt_workers import EnactiveRLTActorWorker, EnactiveRLTEnvWorker

    checkpoint = _checkpoint_fixture(tmp_path / "feature")
    monkeypatch.setenv("ENACTIVE_RLT_FEATURE_CHECKPOINT", str(checkpoint))
    monkeypatch.delenv("ENACTIVE_SIM_PROMPT_PATH", raising=False)
    recipe = load_rl_config(_PRESET)
    recipe["model"]["config"] = tiny_rlt_model(rlt_head=recipe["model"]["config"]["model"]["rlt_head"])
    recipe["training"].update(journal_dir=str(tmp_path / "journal"), output_dir=str(tmp_path))
    recipe["rollout"]["chunk_size"] = 3
    recipe["env"]["arx"].update(mock_outcome="success", max_episode_steps=5, dashboard_port=0)

    backend = get_rl_env_backend("arx")
    assert backend.env_worker_class() is EnactiveRLTEnvWorker
    plan = RLTAlgorithm().build_config(
        recipe, config_path=_PRESET, rlinf_root=_REPO / "third_party/RLinf", evaluate=False,
    )
    assert plan["model"]["model_path"] == plan["env"]["train"]["checkpoint"] == str(checkpoint.resolve())
    assert plan["summary"]["num_inference_steps"] == 5
    assert plan["contract"]["replay_semantics"] == ARX_REPLAY_SEMANTICS
    assert plan["contract"]["critic_action"] == EXECUTED_CRITIC_ACTION
    assert plan["env"]["train"]["episode_contract"]["terminal_semantics"] == "paired_executor_receipt_v1"
    assert backend.check_workers(recipe)["ok"]

    worker = object.__new__(EnactiveRLTEnvWorker)
    worker.cfg = OmegaConf.create(plan)
    worker.init_worker()
    env = worker.environment
    assert env.client is None
    assert env.observe()["proprio_state"][[6, 13]].tolist() == pytest.approx([-1.35, -1.35])
    feature_observations = []

    async def infer(raw, kind, request_channel, response_channel, source="vla"):
        if kind == "features":
            feature_observations.append(raw)
        return {
            "obs": {
                "z_rl": torch.full((1, 8), float(len(feature_observations))),
                "proprio": torch.from_numpy(raw["proprio_state"])[None],
                "ref_chunk": torch.zeros(1, 3, 14),
            },
            "requested_normalized": torch.full((3, 14), 0.1),
            "requested_physical": torch.full((3, 14), 0.025),
            "policy_version": 0,
            "coverage": {},
        }

    worker._infer = infer
    channel = SimpleNamespace(put=lambda *args, **kwargs: None)
    try:
        worker.set_ready({"policy_version": 0})
        episode = asyncio.run(worker.collect(channel, channel))
        worker.complete_episode(episode["episode_id"])
        _, rows, label = worker.journal.read(episode["episode_id"])
        assert episode["chunks"] == 2
        assert label["outcome"] == "success"
        assert [row["valid_count"] for row in rows] == [3, 2]
        ending = env.end_result()
        assert ending["status"] == "observed" and ending["fixture"]
        assert ending["owner"] == "model" and ending["result_id"]
        assert ending["execution_authority"] == {"schema": "mock_arx_v1", "episode_id": 1, "generation": 1}
        np.testing.assert_allclose(ending["raw"]["proprio_state"], 0.025)

        learner = object.__new__(EnactiveRLTActorWorker)
        learner.cfg = worker.cfg
        learner.ingested = set()
        learner.pending_updates = False
        trajectories = []
        learner.replay_buffer = SimpleNamespace(add_trajectories=trajectories.extend)
        assert learner.ingest_episode(episode["episode_id"]) and learner.pending_updates
        assert not learner.ingest_episode(episode["episode_id"])
        trajectory, = trajectories
        assert trajectory.actions.shape == (2, 1, 3, 14)
        valid = trajectory.forward_inputs["valid_mask"]
        assert valid.tolist() == [[[True, True, True]], [[True, True, False]]]
        torch.testing.assert_close(trajectory.actions[valid][:, 0], torch.tensor([0.025 / 0.3] * 3 + [0.0, 0.0]))
        assert trajectory.actions[~valid].count_nonzero() == 0
        assert trajectory.terminations.flatten().tolist() == [False, True]
        assert trajectory.rewards.tolist() == [[[0.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]]]
        assert len(feature_observations) == 3
        torch.testing.assert_close(trajectory.next_obs["z_rl"][-1], torch.full((1, 8), 3.0))
        snapshot = env.snapshot_state()
        env.restore_state(snapshot)
        assert env.snapshot_state() == snapshot and not env.active
    finally:
        worker.stop()


class _RobotFixture:
    chunk_execute_horizon = 2
    config = SimpleNamespace(model_hz=30)

    def __init__(self, profile, *, motion_enabled):
        self.config_path = profile
        self.motion_enabled = motion_enabled
        self.state = np.zeros(14, dtype=np.float32)
        self.targets = []
        self.barriers = 0
        self.stale = False

    def get_observation(self, *, fresh):
        assert fresh
        requested = time.monotonic()
        stamp = requested - 1 if self.stale else requested + 0.001
        return {
            "proprio_state": self.state.copy(),
            "rgb_views": {name: np.zeros((2, 3, 3), dtype=np.uint8) for name in _VIEWS},
            "sensor_timestamps": {
                key: stamp
                for key in ("image:base", "image:left_wrist", "image:right_wrist", "joint:left", "joint:right")
            },
            "observation_requested_at": requested,
            "observation_captured_at": requested + 0.002,
        }

    def rlt_continuation_ready(self):
        return self.motion_enabled

    def quiesce_rlt(self):
        self.barriers += 1

    def execute_rlt_step(self, target, *, trajectory_id):
        assert self.motion_enabled and trajectory_id
        started = time.monotonic()
        actual = target + np.float32(0.01)
        self.targets.append(actual.copy())
        self.state = actual + np.float32(0.002)
        received = time.monotonic()
        return {
            "executed_steps": 1,
            "last_joint_target": actual.tolist(),
            "started_at": started,
            "completed_at": time.monotonic(),
            "feedback_trace": [{
                "target_index": 1,
                "positions": self.state.tolist(),
                "timestamps": {"left": received, "right": received},
            }],
        }


@contextmanager
def _loopback_executor(tmp_path, *, motion):
    import hashlib

    from enactive.runtime.client.dashboard import Dashboard
    from enactive.runtime.simulator.arx_rlt import ArxRLTExecutor

    profile = tmp_path / "arx.yaml"
    profile.write_bytes((_REPO / "scripts/configs/robots/arx__x5_2025_bimanual.yaml").read_bytes())
    token = tmp_path / "token"
    token.write_text("a" * 40)
    robot = _RobotFixture(profile, motion_enabled=motion)
    dashboard = Dashboard(host="127.0.0.1", port=0, autostart=False)
    claims = []
    executor = ArxRLTExecutor(
        robot, idle=dashboard.rlt_executor_idle, on_claim=lambda: claims.append(True), token_file=token,
    )
    dashboard.set_rlt_executor(executor)
    dashboard.start()
    waiter = threading.Thread(target=dashboard.wait_until_running, daemon=True)
    waiter.start()
    try:
        config = {
            "mode": "executor",
            "executor_url": f"http://127.0.0.1:{dashboard.port}",
            "executor_token_file": str(token),
            "robot_config": str(profile),
            "motion_enabled": motion,
            "rollout_mode": "vla" if motion else "observe",
            "chunk_size": 2,
            "instruction": "insert the screw",
            "contract_identity": {
                "protocol": ARX_RLT_PROTOCOL,
                "robot_config_sha256": hashlib.sha256(profile.read_bytes()).hexdigest(),
                "model_hz": 30.0,
            },
            "request_timeout": 5.0,
        }
        yield robot, executor, claims, config
    finally:
        dashboard.set_running(True)
        waiter.join(timeout=2.0)
        dashboard.stop()


def test_observe_does_not_claim_or_send_motion_through_authenticated_bridge(tmp_path):
    backend = get_rl_env_backend("arx")
    with _loopback_executor(tmp_path, motion=False) as (robot, executor, claims, config):
        source = {"env": {"arx": config}, "rollout": {"chunk_size": 2}}
        assert backend.ensure_ready(SimpleNamespace(config=source))["ok"]
        assert not backend.check_workers({**source, "rollout": {"chunk_size": 3}})["ok"]
        env = backend.build_environment(config)
        try:
            assert env.observe()["episode_id"] == 0
            with pytest.raises(ValueError, match="read-only"):
                _control(env, "start")
            with pytest.raises(RuntimeError, match="cannot execute"):
                env.execute(np.zeros((1, 14)), source="vla", policy_version=0)
        finally:
            env.close()
        assert not claims and not executor.health()["leased"]
        assert not robot.targets and not robot.barriers


def test_leased_operator_hold_pairs_fresh_receipt_and_requires_explicit_outcome(tmp_path):
    backend = get_rl_env_backend("arx")
    with _loopback_executor(tmp_path, motion=True) as (robot, executor, claims, config):
        env = backend.build_environment(config)
        try:
            env.set_ready(policy_version=3)
            assert not claims and not robot.targets
            _control(env, "start")
            raw = env.begin_episode()
            assert raw["episode_id"] == 1 and executor.health()["active"]
            assert claims == [True] and not robot.targets
            receipt = env.execute(np.full((2, 14), 0.1, dtype=np.float32), source="vla", policy_version=3)
            assert receipt["q_eligible"]
            np.testing.assert_allclose(receipt["actions"], 0.11)
            np.testing.assert_allclose(receipt["robot_targets"], robot.targets)
            np.testing.assert_allclose(receipt["measured_qpos_after_steps"], 0.112)
            _control(env, "stop")
            ending = env.end_result()
            assert not executor.health()["leased"] and env.label is None
            assert ending["reliable"] and ending["status"] == "observed" and ending["owner"] == "model"
            assert ending["event"]["kind"] == "stop"
            assert ending["result_id"] == receipt["result_id"]
            assert ending["execution_authority"] == receipt["execution_authority"]
            assert ending["raw"]["control_generation"] == raw["control_generation"]
            _control(env, "success")
            assert env.await_outcome() == "success"
            env.complete_label()
            assert not executor.health()["leased"]

            env.set_ready(policy_version=3)
            _control(env, "start")
            env.begin_episode()
            env.execute(np.zeros((1, 14)), source="vla", policy_version=3)
            robot.stale = True
            with pytest.raises(ValueError, match="terminal evidence"):
                _control(env, "failure")
            assert env.end_result()["status"] == "missing" and env.label is None
            _control(env, "discard")
            assert env.await_outcome() == "discard"
        finally:
            env.close()
        assert not executor.health()["leased"]


def test_end_preserves_the_confirmed_wire_prefix(tmp_path):
    backend = get_rl_env_backend("arx")
    with _loopback_executor(tmp_path, motion=True) as (robot, executor, _, config):
        env = backend.build_environment(config)
        entered, finish_step = threading.Event(), threading.Event()
        execute_step = robot.execute_rlt_step

        def commit(target, *, trajectory_id):
            entered.set()
            if not finish_step.wait(5.0):
                raise TimeoutError("The fixture step was left pending")
            return execute_step(target, trajectory_id=trajectory_id)

        robot.execute_rlt_step = commit
        try:
            env.set_ready()
            _control(env, "start")
            obs = env.begin_episode()
            with ThreadPoolExecutor(max_workers=2) as pool:
                execution = pool.submit(env.execute, np.zeros((2, 14)), source="vla", policy_version=0)
                try:
                    assert entered.wait(2.0)
                    stop = pool.submit(_control, env, "hold")
                    deadline = time.monotonic() + 2.0
                    while not executor._end_pending and time.monotonic() < deadline:
                        time.sleep(0.005)
                    assert executor._end_pending
                finally:
                    finish_step.set()
                receipt = execution.result(timeout=5.0)
                stop.result(timeout=5.0)
            assert receipt["truncated"] is True and receipt["q_eligible"] is True
            assert len(receipt["actions"]) == len(robot.targets) == 1
            assert receipt["execution_authority"]["generation"] == obs["control_generation"]
            assert env.end_result()["result_id"] == receipt["result_id"]
        finally:
            env.close()


def test_warmup_actor_control_requires_budget_sync_and_admission():
    backend = get_rl_env_backend("arx")
    env = backend.build_environment({
        "mode": "mock", "rollout_mode": "train", "instruction": "insert the screw",
        "chunk_size": 2, "action_encoding": {"center": [0.0] * 14}, "vla_warmup": _WARMUP,
    })
    status = []
    env.dashboard = SimpleNamespace(
        set_training_status=lambda panel: status.append(dict(panel)),
        update_live_views=lambda *args, **kwargs: None,
        stop=lambda: None,
    )
    try:
        env.set_ready(critic_updates=7, policy_synced=True, replay_seeded=True)
        _control(env, "start")
        env.begin_episode()
        assert status[-1]["actor_control"]["gate"] == {"allowed": False, "reason": "actor_not_eligible"}
        assert status[-1]["message"] == "Actor is waiting for the required Critic updates"
        with pytest.raises(ValueError, match="Critic updates"):
            _control(env, "actor")
        assert env.execute(np.zeros((1, 14)), source="vla", policy_version=0)["q_eligible"]

        env.update_status(critic_updates=8, replay_seeded=False)
        assert status[-1]["actor_control"]["gate"]["reason"] == "waiting_replay_seed"
        with pytest.raises(ValueError, match="replay warmup"):
            _control(env, "actor")
        env.update_status(replay_seeded=True, policy_synced=False)
        assert status[-1]["warmup_actor_ready"] and status[-1]["actor_control"]["gate"]["reason"] == "policy_unsynced"
        with pytest.raises(ValueError, match="synchronization"):
            _control(env, "actor")
        env.update_status(policy_synced=True, training_paused=True)
        with pytest.raises(ValueError, match="paused"):
            _control(env, "actor")
        env.update_status(training_paused=False)
        assert env.source == "vla"
        _control(env, "actor")
        assert status[-1]["actor_control"]["gate"]["allowed"] and status[-1]["actor_control"]["active"]
        assert env.execute(np.zeros((1, 14)), source="actor", policy_version=0)["q_eligible"]
        _control(env, "discard")
        assert env.await_outcome() == "discard"
        env.complete_label()
        env.set_ready(critic_updates=8)
        assert status[-1]["actor_control"]["gate"]["reason"] == "policy_unsynced"
    finally:
        env.close()


def test_live_train_admits_explicit_validated_warmup_without_actor_init(tmp_path, monkeypatch):
    checkpoint = _checkpoint_fixture(tmp_path / "feature")
    monkeypatch.setenv("ENACTIVE_RLT_FEATURE_CHECKPOINT", str(checkpoint))
    recipe = load_rl_config(_PRESET)
    recipe["model"]["config"] = tiny_rlt_model(rlt_head=recipe["model"]["config"]["model"]["rlt_head"])
    token = tmp_path / "token"
    token.write_text("a" * 40)
    recipe["env"]["arx"].update(
        mode="executor", motion_enabled=True, executor_url="http://127.0.0.1:18091",
        executor_token_file=str(token), robot_config=str(_REPO / "scripts/configs/robots/arx__x5_2025_bimanual.yaml"),
    )
    with pytest.raises(ValueError, match="actor_init_dir or explicit training.vla_warmup"):
        validate_rl_config(recipe)
    recipe["training"]["vla_warmup"] = _WARMUP
    summary = validate_rl_config(recipe)
    assert summary["environment_mode"] == "executor"
    assert summary["vla_warmup"]["actor_enable_after_critic_updates"] == 8


def test_human_recorder_is_the_single_opt_in_for_the_paired_targets(tmp_path, monkeypatch):
    from enactive.training.rl.common.rlt_arx_human import HUMAN_ACTION_SEMANTICS

    checkpoint = _checkpoint_fixture(tmp_path / "feature")
    monkeypatch.setenv("ENACTIVE_RLT_FEATURE_CHECKPOINT", str(checkpoint))
    recipe = load_rl_config(_PRESET)
    recipe["model"]["config"] = tiny_rlt_model(rlt_head=recipe["model"]["config"]["model"]["rlt_head"])
    training, arx = recipe["training"], recipe["env"]["arx"]
    training["vla_warmup"] = _WARMUP
    profile = tmp_path / "robot.yaml"
    base = (_REPO / "scripts/configs/robots/arx__x5_2025_bimanual.yaml").read_text()
    profile.write_text(base + "\nteaching:\n  interface: joy\n")
    credential, recorder_token = tmp_path / "executor.token", tmp_path / "recorder.token"
    credential.write_text("a" * 40)
    recorder_token.write_text("b" * 40)
    arx.update(mode="executor", motion_enabled=True, executor_url="http://127.0.0.1:18091",
               executor_token_file=str(credential), robot_config=str(profile))
    assert "human_critic" not in validate_rl_config(recipe)
    arx["human_recording"] = {"url": "http://127.0.0.1:10866", "token_file": str(recorder_token)}
    paired = validate_rl_config(recipe)["human_critic"]
    assert paired["action_semantics"] == HUMAN_ACTION_SEMANTICS
    training.update(human_critic={"action_semantics": HUMAN_ACTION_SEMANTICS}, human_bc={"enabled": True})
    assert validate_rl_config(recipe)["human_critic"] == paired
    training["human_bc"]["enabled"] = False
    with pytest.raises(ValueError, match="human_bc.enabled"):
        validate_rl_config(recipe)
    del arx["human_recording"]
    with pytest.raises(ValueError, match="requires env.arx.human_recording"):
        validate_rl_config(recipe)
    profile.write_text(base + "\nteaching:\n  interface: joy\n  interface: controller_services\n")
    with pytest.raises(ValueError, match="duplicate key 'interface'"):
        validate_rl_config(recipe)


def test_arx_recipe_rejects_incompatible_action_encoding_and_robot_identity(tmp_path, monkeypatch):
    from enactive.training.rl.common.rlt_arx_replay import (
        ARX_REPLAY_SEMANTICS,
        EXECUTED_CRITIC_ACTION,
        MEASURED_CRITIC_ACTION,
    )

    checkpoint = _checkpoint_fixture(tmp_path / "feature")
    monkeypatch.setenv("ENACTIVE_RLT_FEATURE_CHECKPOINT", str(checkpoint))
    recipe = load_rl_config(_PRESET)
    recipe["model"]["config"] = tiny_rlt_model(rlt_head=recipe["model"]["config"]["model"]["rlt_head"])
    summary = validate_rl_config(recipe)
    assert summary["replay_semantics"] == ARX_REPLAY_SEMANTICS
    assert summary["critic_action"] == EXECUTED_CRITIC_ACTION
    recipe["training"]["critic_use_measured_positions"] = "true"
    with pytest.raises(ValueError, match="must be a YAML boolean"):
        validate_rl_config(recipe)
    recipe["training"]["critic_use_measured_positions"] = True
    assert validate_rl_config(recipe)["critic_action"] == MEASURED_CRITIC_ACTION
    settings = recipe["env"]["arx"]["action_encoding"]
    asymmetric = action_encoding({**settings, "gripper_ranges_rad": [[-0.2, 0], [-2.8, 0.1]]})
    assert [asymmetric["center"][dim] for dim in (6, 13)] == pytest.approx([-0.1, -1.35])
    assert summary["action_encoding"]["gripper_unit"] == "rad"
    assert summary["action_encoding"]["output_activation"] == "identity"
    settings["output_activation"] = "identity"
    with pytest.raises(ValueError, match=r"rlt_head\.actor\.output_activation"):
        validate_rl_config(recipe)
    del settings["output_activation"]
    actor = recipe["model"]["config"]["model"]["rlt_head"]["actor"]
    actor["output_activation"] = "relu"
    with pytest.raises(ValueError, match="output_activation"):
        validate_rl_config(recipe)
    actor["output_activation"] = "identity"
    metadata = checkpoint / "vla_metadata.json"
    changed = json.loads(metadata.read_text())
    changed["joint_position"]["robot_type"] = "COBOT_MAGIC"
    metadata.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="ARX_X5"):
        validate_rl_config(recipe)


def test_episode_job_binds_backend_coordinates_and_model_head_to_the_resume_contract(tmp_path, monkeypatch):
    from copy import deepcopy
    import yaml
    from enactive.training.rl.algorithms.rlt_config import RLTAlgorithm

    checkpoint = _checkpoint_fixture(tmp_path / "feature")
    monkeypatch.setenv("ENACTIVE_RLT_FEATURE_CHECKPOINT", str(checkpoint))
    paper = _REPO / "scripts/configs/rl/arx_paper_warmup_rlt_ac_1arx_1slot.yaml"
    current = load_rl_config(paper)
    current["model"]["config"] = tiny_rlt_model(rlt_head=current["model"]["config"]["model"]["rlt_head"])
    model_path = tmp_path / "model.yaml"
    model_path.write_text(yaml.safe_dump(current["model"]["config"]))
    by_path = deepcopy(current)
    by_path["model"]["config"] = str(model_path)
    arguments = dict(config_path=paper, rlinf_root=_REPO / "third_party/RLinf", evaluate=False)
    from_path, actual = [RLTAlgorithm().build_config(job, **arguments) for job in (by_path, current)]
    assert actual["contract_digest"] == from_path["contract_digest"]
    actor_model = actual["actor"]["model"]
    assert actor_model["native_actor"] == from_path["actor"]["model"]["native_actor"]
    assert actor_model["head_component"] == actual["contract"]["head_component"]
    assert actor_model["native_actor"]["action_encoding"] == actual["contract"]["actor"]["action_encoding"]
    assert "action_encoding" not in actual["contract"]["algorithm"]
    legacy = deepcopy(current)
    legacy["algorithm"]["action_encoding"] = legacy["env"]["arx"].pop("action_encoding")
    with pytest.raises(ValueError, match=r"algorithm\.action_encoding is retired"):
        validate_rl_config(legacy)
    data = yaml.safe_load((_REPO / "scripts/configs/data/joint_position__arx_x5_bimanual__h50.yaml").read_text())
    metadata_file = checkpoint / "vla_metadata.json"
    metadata = json.loads(metadata_file.read_text())
    metadata["joint_position"]["action_coordinates"] = data["joint_action_coordinates"]
    metadata_file.write_text(json.dumps(metadata))
    assert validate_rl_config(current)["action_encoding"] == actual["summary"]["action_encoding"]
    current["env"]["arx"]["action_encoding"]["gripper_ranges_rad"][0][0] = -2.5
    with pytest.raises(ValueError, match="differs from Stage 1"):
        validate_rl_config(current)
