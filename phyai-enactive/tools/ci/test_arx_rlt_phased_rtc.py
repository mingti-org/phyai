"""CPU contracts for phased RTC, authoritative receipts and insertion replay."""

from __future__ import annotations

import asyncio
import json
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from tools.ci.fixtures.rlt_model import tiny_rlt_model
from tools.ci.test_arx_rlt_backend import _PRESET, _REPO, _checkpoint_fixture, _control


def test_warmup_rtc_stride_is_ingested_and_sealed_before_a_tail_failure(tmp_path, monkeypatch):
    pytest.importorskip("rlinf")
    import torch
    from omegaconf import OmegaConf

    from enactive.training.rl.algorithms.rlt_config import RLTAlgorithm
    from enactive.training.rl.config import load_rl_config
    from enactive.training.rl.rlinf.rlt_workers import EnactiveRLTActorWorker, EnactiveRLTEnvWorker

    checkpoint = _checkpoint_fixture(tmp_path / "feature")
    path = checkpoint / "config.json"
    config = json.loads(path.read_text())
    config["dit_config"] = {"generator_cfg": {"rtc_training_max_delay_steps": 2, "action_horizon": 50}}
    path.write_text(json.dumps(config))
    monkeypatch.setenv("ENACTIVE_RLT_FEATURE_CHECKPOINT", str(checkpoint))
    monkeypatch.delenv("ENACTIVE_SIM_PROMPT_PATH", raising=False)
    recipe = load_rl_config(_PRESET)
    recipe["model"]["config"] = tiny_rlt_model()
    recipe["rollout"]["chunk_size"] = 4
    recipe["env"]["arx"].update(vla_rtc_mode="training_prefix", dashboard_port=0, max_episode_steps=20)
    recipe["training"].update(
        output_dir=str(tmp_path), journal_dir=str(tmp_path / "journal"),
        replay_scope="insertion_v1", replay_stride=2,
        vla_warmup={"schema": "replay_chunks_critic_updates_v1", "min_replay_records": 4,
                    "actor_enable_after_critic_updates": 8},
    )
    cfg = OmegaConf.create(RLTAlgorithm().build_config(
        recipe, config_path=_PRESET, rlinf_root=_REPO / "third_party/RLinf", evaluate=False,
    ))
    assert cfg.contract.phased_replay.rtc_delay == 2
    assert cfg.contract.phased_replay == cfg.env.train.phased_replay == cfg.env.eval.phased_replay

    collector = object.__new__(EnactiveRLTEnvWorker)
    collector.cfg = cfg
    collector.init_worker()
    env = collector.environment
    actual_execute = env.execute
    commands, model_prefixes = [], []

    def execute(actions, **kwargs):
        receipt = actual_execute(actions, **kwargs)
        commands.extend(np.rint(receipt["actions"][:, 0] * 100).astype(int).tolist())
        if env.steps == 4:
            _control(env, "stage2_start")
        if env.steps == 12:
            _control(env, "stage2_success")
        return receipt

    def plans_after(progress):
        return np.broadcast_to(np.arange(progress + 1, progress + 51, dtype=np.float32)[:, None] / 100, (50, 14)).copy()

    async def infer(raw, kind, requests, responses, source="vla"):
        step = round(float(raw["proprio_state"][0]) * 100)
        if kind == "rtc_vla":
            prefix = raw["rtc_action_prefix"]
            model_prefixes.append(None if prefix is None else np.rint(prefix[:, 0] * 100).astype(int).tolist())
            if step == 12:
                assert collector.journal.finalized(), "The insertion must be durable before VLA tail inference"
                raise RuntimeError("fixture tail inference failed")
            return {"full_physical": plans_after(step), "policy_version": 0}
        return {
            "policy_version": 0,
            "obs": {"z_rl": torch.full((1, 8), float(step)), "proprio": torch.from_numpy(raw["proprio_state"])[None],
                    "ref_chunk": torch.from_numpy(plans_after(step))[None]},
            "requested_physical": torch.zeros(4, 14),
            "requested_normalized": torch.zeros(4, 14),
            "coverage": {},
        }

    collector._infer = infer
    env.execute = execute
    channels = SimpleNamespace(put=lambda *args, **kwargs: None)
    try:
        collector.set_ready({"critic_updates": 0, "policy_synced": True, "replay_seeded": False})
        _control(env, "start")
        result = asyncio.run(collector.collect(channels, channels))
        identity = result["episode_id"]
        _, rows, label = collector.journal.read(identity)
        assert label == {"outcome": "success", "reliable": True}
        assert model_prefixes == [None, [5, 6], [9, 10], [13, 14]]
        assert commands == list(range(1, 15)), "An overlapped prefix must execute once and a failed suffix never"
        assert [row["start_step"] for row in rows] == [4, 8]
        assert rows[-1]["next_obs"]["z_rl"][0, 0].item() == 12
        assert rows[-1]["end_result"]["result_id"] == rows[-1]["result_id"]

        learner = object.__new__(EnactiveRLTActorWorker)
        learner.cfg, learner.ingested, learner.pending_updates = cfg, set(), False
        trajectories = []
        learner.replay_buffer = SimpleNamespace(add_trajectories=trajectories.extend)
        assert learner.ingest_episode(identity)
        trajectory, = trajectories
        assert trajectory.actions.shape == (4, 1, 4, 14)
        targets = trajectory.forward_inputs["robot_targets"][:, 0, :, 0]
        np.testing.assert_allclose(targets, np.array([[5, 6, 7, 8], [9, 10, 11, 12],
                                                     [7, 8, 9, 10], [11, 12, 0, 0]]) / 100)
        assert trajectory.curr_obs["z_rl"][:, 0, 0].tolist() == [4, 8, 6, 10]
        assert trajectory.terminations.flatten().tolist() == [False, True, False, True]
    finally:
        collector.stop()


def test_executor_rejects_changed_prefix_and_binds_stride_observations(tmp_path):
    from enactive.runtime.simulator.arx_rlt import ArxRLTExecutor, RLTControlSuperseded
    from tools.ci.test_arx_rlt_executor import FakeRobot

    class Robot(FakeRobot):
        chunk_execute_horizon = 4

        def commit_rlt_prefix(self, targets):
            return targets + np.float32(0.01)

        def execute_rlt_step(self, target, *, trajectory_id, committed=False):
            if committed:
                assert target[0] == pytest.approx(0.11)
            return super().execute_rlt_step(target, trajectory_id=trajectory_id)

    token = tmp_path / "token"
    token.write_text("a" * 40)
    robot = Robot(tmp_path)
    executor = ArxRLTExecutor(robot, idle=lambda: True, on_claim=lambda: None, token_file=token)
    stopped = threading.Event()

    def serve_queue():
        while not stopped.wait(0.001):
            executor.tick()

    thread = threading.Thread(target=serve_queue)
    thread.start()
    try:
        def submit(op, number, **body):
            return executor.submit(op, {"owner": "fixture-owner", "request_id": f"fixture-{number}", **body}, timeout=2)

        submit("claim", 0)
        start = submit("continue", 1)
        lease = {key: start[key] for key in ("episode_id", "control_generation")}
        commit = submit("commit_prefix", 2, actions=[[0.1] * 14] * 3, **lease)
        assert not robot.targets
        with pytest.raises(RLTControlSuperseded, match="committed RTC prefix"):
            submit("execute", 3, actions=[[0.1] * 14] * 3, commit_id=commit["commit_id"], **lease)
        assert not robot.targets
        receipt = submit("execute", 4, actions=commit["robot_targets"], commit_id=commit["commit_id"],
                         replay_stride=2, step_offset=0, **lease)
        assert receipt["robot_targets"] == commit["robot_targets"]
        snap, = receipt["stride_observations"]
        assert snap["step"] == 2 and snap["observation"]["control_generation"] == lease["control_generation"]
        segment = submit("segment_end", 5, event={"schema": "rlt_end_event_v1", "event_id": "insertion",
                                                  "episode_id": lease["episode_id"]})
        assert segment["result_id"] == receipt["result_id"] and executor.health()["active"]
        submit("release", 6)
    finally:
        stopped.set()
        thread.join(timeout=3)
        assert not thread.is_alive()


def test_handoff_drains_the_late_prediction_and_drops_its_suffix():
    from enactive.training.rl.common.rlt_phase_rtc import rtc_cycle

    async def exercise():
        started, returned = asyncio.Event(), asyncio.Event()
        actions = np.zeros((8, 14), dtype=np.float32)
        sent = []

        async def infer(raw, prefix):
            assert raw == "before prefix"
            np.testing.assert_array_equal(prefix, actions[4:6])
            started.set()
            await returned.wait()
            return actions + 1

        async def commit(prefix):
            return "fixture-commit", prefix

        async def execute(targets, commit_id):
            await started.wait()
            assert commit_id == "fixture-commit"
            sent.append(targets.copy())
            returned.set()
            return {"actions": targets, "robot_targets": targets, "q_eligible": True, "observation": "after prefix"}

        raw, previous, parts = await asyncio.wait_for(
            rtc_cycle(
                "before prefix", actions, chunk=4, delay=2, infer=infer, commit=commit, execute=execute,
                cancelled=returned.is_set,
            ),
            timeout=2,
        )
        assert raw == "after prefix" and previous is None
        assert len(sent) == len(parts) == 1

    asyncio.run(exercise())


@pytest.mark.parametrize("handback", [False, True])
def test_deferred_rtc_features_only_reuse_boundary_in_same_generation(tmp_path, handback):
    import torch

    from enactive.training.rl.common.rlt_stride_replay import DeferredInsertionFeatures

    inferred = []
    rows = []

    async def infer(raw):
        inferred.append(raw["pose"])
        return {"proprio": torch.tensor([[raw["pose"]]])}

    def raw(pose, generation):
        return {"pose": pose, "control_generation": generation}

    row = {"valid_count": 3, "requested_physical": np.zeros((3, 1), dtype=np.float32)}
    deferred = DeferredInsertionFeatures(tmp_path, stride=1)
    deferred.record(0, samples={}, cycle=({**row, "start_step": 0}, raw(0.0, 4), raw(1.0, 4)))
    generation = 6 if handback else 4
    deferred.record(1, samples={}, cycle=({**row, "start_step": 3}, raw(2.0, generation), raw(3.0, generation)))
    journal = SimpleNamespace(append=lambda identity, index, row: rows.append(row))
    encoding = SimpleNamespace(encode=lambda actions, proprio: actions - proprio[:, None])
    asyncio.run(deferred.materialize(journal, "episode", infer, encoding))

    assert inferred == ([0.0, 1.0, 2.0, 3.0] if handback else [0.0, 1.0, 3.0])
    assert rows[1]["requested_normalized"][0, 0] == (-2.0 if handback else -1.0)


def test_rollout_prediction_uses_the_h800_trained_prefix_hooks():
    pytest.importorskip("rlinf")
    import torch

    from enactive.runtime.inference.common.precision import InferencePrecision
    from enactive.training.rl.rlinf.rlt_workers import EnactiveRLTRolloutWorker

    calls = []

    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))

        def build_policy_inputs(self, **values):
            return values

        def encode_policy_action_prefix(self, prefix, *, proprio_state, device):
            np.testing.assert_array_equal(proprio_state, np.ones(14))
            return torch.as_tensor(prefix - proprio_state, device=device)[None]

        def infer_policy(self, inputs):
            calls.append(inputs)
            return {"full": np.zeros((8, 14), dtype=np.float32)}

        def decode_policy_actions(self, output, *, proprio_state):
            return output["full"] + proprio_state

    rollout = object.__new__(EnactiveRLTRolloutWorker)
    rollout.cfg = SimpleNamespace(summary=SimpleNamespace(num_action_chunks=8, action_dim=14))
    rollout.features, rollout.device, rollout.version = Policy(), torch.device("cpu"), 7
    rollout.feature_precision = InferencePrecision("fp32")
    raw = {"instruction": "fixture", "rgb_views": {}, "proprio_state": np.ones(14, dtype=np.float32)}
    first = rollout.phased_prediction({"kind": "rtc_vla", "raw": raw})
    assert first["policy_version"] == 7 and "action_prefix" not in calls[0]
    prefix = np.full((2, 14), 1.5, dtype=np.float32)
    reply = rollout.phased_prediction({"kind": "rtc_vla", "raw": {**raw, "rtc_action_prefix": prefix}})
    assert calls[1]["action_prefix_strategy"] == "trained_prefix" and calls[1]["action_prefix_length"] == 2
    torch.testing.assert_close(calls[1]["action_prefix"], torch.full((1, 2, 14), 0.5))
    np.testing.assert_array_equal(reply["full_physical"], np.ones((8, 14)))
