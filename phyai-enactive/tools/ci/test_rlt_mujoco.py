"""Native control receipts and episode recovery for the shared RLT runtime."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from enactive.training.rl.env_workers.mujoco import MuJoCoRLEnvironment
from enactive.runtime.simulator.mujoco import client as mujoco
from enactive.runtime.simulator.mujoco.libero_profile import LiberoEnvironmentProfile


def environment_config() -> dict:
    return {
        "env_profile": "libero",
        "env_config": "libero_spatial",
        "env_root": "/unused/sdk",
        "env_python": "/unused/python",
        "env_variant": "standard",
        "num_episodes": 2,
        "trials_per_task": 2,
        "seed": 17,
        "max_episode_steps": 3,
        "action_dim": 7,
        "proprio_dim": 8,
        "chunk_size": 2,
        "rollout_mode": "train",
    }


@pytest.fixture
def native_workers(monkeypatch):
    workers = []

    class NativeWorker:
        def __init__(self, **options):
            self.closed = False
            self.steps = 0
            self.success = False
            self.break_receipt = False
            self.requests = []
            self.hello = {
                "episodes": [
                    {
                        "episode_id": f"libero:task-00:trial-{trial:02d}",
                        "instruction": "move the bowl",
                        "scene_id": "kitchen",
                        "split": "spatial",
                        "task_id": 0,
                        "trial_index": trial,
                        "max_steps": 3,
                        "max_act_calls": 2,
                    }
                    for trial in range(options["num_episodes"])
                ]
            }
            workers.append(self)

        def observation(self):
            return {
                "episode_id": self.episode_id,
                "instruction": "move the bowl",
                "step_id": self.steps,
                "rgb_views": {"base": np.zeros((16, 16, 3), dtype=np.uint8)},
                "proprio_state": np.arange(8, dtype=np.float32),
                "task_success": self.success,
            }

        def request(self, command):
            self.requests.append(command)
            if command["command"] == "reset":
                self.episode_id, self.steps = command["episode_id"], 0
                return {"observation": self.observation()}
            actions = command["actions"][: 3 - self.steps]
            before = self.steps
            self.steps += len(actions)
            return {
                "observation": self.observation(),
                "done": self.steps == 3,
                "success": self.success,
                "action_steps": self.steps,
                "frames": [np.zeros((16, 16, 3), dtype=np.uint8)] * len(actions),
                "execution": {
                    "kind": "native_action_input_v1",
                    "episode_id": self.episode_id,
                    "done": self.steps == 3,
                    "success": self.success,
                    "action_semantics": "native_action_input",
                    "actions": actions,
                    "action_steps_before": before,
                    "action_steps_after": self.steps + int(self.break_receipt),
                },
            }

        def close(self):
            self.closed = True

    monkeypatch.setitem(
        mujoco._MUJOCO_ENV_PROFILE_BUILDERS,
        "libero",
        lambda **options: LiberoEnvironmentProfile(**options, worker_factory=NativeWorker),
    )
    return workers


def test_native_receipts_preserve_7d_commands_and_8d_feedback_in_partial_chunk(native_workers):
    environment = MuJoCoRLEnvironment(environment_config())
    try:
        raw = environment.begin_episode()
        assert raw["proprio_state"].shape == (8,)
        assert environment.source == "actor"
        actions = np.arange(28, dtype=np.float32).reshape(4, 7) / 100
        with patch.object(environment.client, "apply_actions", wraps=environment.client.apply_actions) as apply_actions:
            first = environment.execute(actions, source="actor", policy_version=0)
        response = apply_actions.call_args.args[0]
        assert (response["action_horizon"], response["valid_action_dim"], response["chunk_execute_horizon"]) == (4, 7, 2)
        np.testing.assert_array_equal(response["continuous_action"], actions)
        last = environment.execute(actions, source="actor", policy_version=0)
        np.testing.assert_array_equal(first["actions"], actions[:2])
        np.testing.assert_array_equal(last["actions"], actions[:1])
        assert last["truncated"] and not last["terminated"]
        assert environment.await_outcome() == "failure"
        assert environment.steps == 3 and not environment.active
        assert native_workers[0].requests[1]["actions"] == actions[:2].tolist()
    finally:
        environment.close()


def test_native_receipt_capability_is_required_before_launching_environment(native_workers, monkeypatch):
    monkeypatch.setattr(LiberoEnvironmentProfile, "native_action_receipts", False)
    with pytest.raises(ValueError, match="confirmed action receipts"):
        MuJoCoRLEnvironment(environment_config())
    assert native_workers == []


def test_native_success_is_the_only_success_label_and_bad_receipt_is_rejected(native_workers):
    environment = MuJoCoRLEnvironment(environment_config())
    try:
        environment.begin_episode()
        actions = np.zeros((2, 7), dtype=np.float32)
        environment.execute(actions, source="actor", policy_version=0)
        native_workers[0].success = True
        result = environment.execute(actions, source="actor", policy_version=0)
        assert result["terminated"] and not result["truncated"]
        assert environment.await_outcome() == "success"
        environment.complete_label()
        environment.begin_episode()
        native_workers[-1].break_receipt = True
        with pytest.raises(RuntimeError, match="confirm the executed action prefix"):
            environment.execute(actions, source="actor", policy_version=1)
        environment.finish_episode("execution_error")
        assert environment.await_outcome() == "discard"
    finally:
        environment.close()


@pytest.mark.parametrize("source", ["actor", "vla"])
def test_confirmed_model_receipts_flow_through_collection_ingestion_and_rlinf_replay(
    tmp_path,
    native_workers,
    source,
):
    pytest.importorskip("rlinf")
    import asyncio
    from types import SimpleNamespace

    import torch
    from omegaconf import OmegaConf
    from rlinf.data.storage.replay.buffer import TrajectoryReplayBuffer

    from enactive.modeling.models.common.rlt_actor import RLTActor
    from enactive.training.rl.common.rlt_journal import EpisodeJournal
    from enactive.training.rl.rlinf.rlt_workers import EnactiveRLTActorWorker, EnactiveRLTEnvWorker

    encoding = {
        "version": "direct_affine_v1",
        "scale": [2.0] * 7,
        "center": [0.1] * 7,
        "source_to_robot_scale": [1.0] * 7,
        "source_to_robot_offset": [0.0] * 7,
    }
    actor = RLTActor(action_encoding=encoding, z_dim=4, proprio_dim=8, action_dim=7, chunk_size=2)
    mode = "train" if source == "actor" else "vla"
    environment = MuJoCoRLEnvironment({**environment_config(), "rollout_mode": mode})
    original_execute = environment.execute

    def execute(actions, **kwargs):
        if environment.steps == 2:
            native_workers[0].success = True
        return original_execute(actions, **kwargs)

    environment.execute = execute
    journal = EpisodeJournal(tmp_path / "journal")
    config = OmegaConf.create(
        {
            "contract_digest": "fixture",
            "accepted_contracts": ["fixture"],
            "rollout": {"mode": mode},
            "training": {"save_video": False, "journal_dir": str(journal.root)},
            "runner": {"only_eval": False, "logger": {"log_path": str(tmp_path)}},
            "summary": {"chunk_size": 2, "action_dim": 7},
        }
    )
    env_worker = object.__new__(EnactiveRLTEnvWorker)
    env_worker.cfg, env_worker.environment, env_worker.journal = config, environment, journal
    env_worker.execution_versions = []

    async def infer(raw, kind, *args):
        obs = {
            "z_rl": torch.full((1, 4), float(raw["step_id"])),
            "proprio": torch.tensor(raw["proprio_state"])[None],
            "ref_chunk": torch.full((1, 2, 7), 0.2 + raw["step_id"] * 0.05),
        }
        normalized = actor.reference(obs)
        return {
            "obs": obs,
            "policy_version": 0,
            "coverage": {"outside_fraction": 0.0},
            "requested_normalized": normalized[0],
            "requested_physical": actor.encoding.decode(normalized, obs["proprio"])[0],
        }

    env_worker._infer = infer
    channel = SimpleNamespace(put=lambda *args, **kwargs: None)
    learner = object.__new__(EnactiveRLTActorWorker)
    learner.cfg, learner.ingested, learner.pending_updates = config, set(), False
    learner.replay_buffer = TrajectoryReplayBuffer(seed=12, enable_cache=True, cache_size=2, sample_window_size=2)
    try:
        collected = asyncio.run(env_worker.collect(channel, channel))
        _, rows, label = journal.read(collected["episode_id"])
        assert label == {"outcome": "success", "reliable": True}
        assert [row["valid_count"] for row in rows] == [2, 1]
        assert all(row["source"] == source and row["q_eligible"] is True for row in rows)
        for row in rows:
            np.testing.assert_array_equal(row["requested_physical"], row["executed_physical"])
            torch.testing.assert_close(
                actor.encoding.encode(row["requested_physical"][None], row["obs"]["proprio"])[0],
                row["requested_normalized"],
                rtol=0,
                atol=0,
            )
        assert learner.ingest_episode(collected["episode_id"])
        assert learner.pending_updates == (source == "actor")
        assert not learner.ingest_episode(collected["episode_id"])
        batch = learner.replay_buffer.sample(2)
        valid = batch["forward_inputs"]["valid_mask"]
        assert batch["actions"].shape == (2, 2, 7)
        assert batch["forward_inputs"]["source_actor"].eq(source == "actor").all()
        # A partial terminal chunk keeps its +1; the preceding full chunk stays reward-free.
        torch.testing.assert_close(batch["rewards"][:, 0], (~valid[:, 1]).float())
        assert batch["rewards"][:, 1].eq(0).all()
        expected = torch.where(valid[:, 1], 0.05, 0.1)
        torch.testing.assert_close(batch["actions"][:, 0, 0], expected)
        torch.testing.assert_close(batch["actions"][~valid], torch.full_like(batch["actions"][~valid], 0.1))
        assert torch.equal(batch["actions"], batch["forward_inputs"]["requested_chunk_normalized"])
        assert rows[-1]["rewards"].tolist() == [1.0]
        assert rows[0]["rewards"].tolist() == [0.0, 0.0]
    finally:
        learner.replay_buffer.close()
        environment.close()


def test_fresh_process_resume_selects_same_second_native_initial_state(native_workers):
    config = environment_config()
    continuous = MuJoCoRLEnvironment(config)
    resumed = None
    try:
        continuous.begin_episode()
        actions = np.zeros((2, 7), dtype=np.float32)
        for _ in range(2):
            continuous.execute(actions, source="actor", policy_version=0)
        continuous.complete_label()
        saved = continuous.snapshot_state()
        second = continuous.begin_episode()
        resumed = MuJoCoRLEnvironment(config)
        resumed.restore_state(saved)
        restored = resumed.begin_episode()
        assert second["episode_id"] == restored["episode_id"] == "libero:task-00:trial-01"
        assert second["step_id"] == restored["step_id"] == 0
        np.testing.assert_array_equal(second["proprio_state"], restored["proprio_state"])
        assert native_workers[0].closed  # No previous-episode SDK RNG is reused.
        assert resumed.begin_episode() is None
        with pytest.raises(ValueError, match="catalogue"):
            resumed.restore_state({**saved, "episode_ids": []})
    finally:
        continuous.close()
        if resumed is not None:
            resumed.close()


def test_repeated_training_states_keep_holdout_out_and_recover_across_wrap(native_workers):
    config = {**environment_config(), "repeat_episodes": True}
    environment = MuJoCoRLEnvironment(config)
    restored = None
    try:
        observed = [environment.begin_episode() for _ in range(3)]
        assert [row["episode_id"] for row in observed] == [
            "libero:task-00:trial-00",
            "libero:task-00:trial-01",
            "libero:task-00:trial-00",
        ]
        assert [row["training_episode_sequence"] for row in observed] == [0, 1, 2]
        snapshot = environment.snapshot_state()
        next_observation = environment.begin_episode()
        restored = MuJoCoRLEnvironment(config)
        restored.restore_state(snapshot)
        # A completed journal after the snapshot advances exactly one absolute
        # catalogue position, even though this task ID appeared in earlier cycles.
        restored.complete_episode(next_observation["episode_id"], sequence=3)
        assert restored.begin_episode()["training_episode_sequence"] == 4
        assert restored.snapshot_state()["next_episode"] == 5
        restored.complete_episode(observed[0]["episode_id"], sequence=0)
        assert restored.snapshot_state()["next_episode"] == 5
        with pytest.raises(ValueError, match="identity"):
            restored.complete_episode("libero:task-00:trial-01", sequence=4)
        with pytest.raises(ValueError, match="skips"):
            restored.complete_episode("libero:task-00:trial-00", sequence=8)
        with pytest.raises(ValueError, match="repeat contract"):
            restored.restore_state({**snapshot, "repeat_episodes": False})
    finally:
        environment.close()
        if restored is not None:
            restored.close()


def test_finalized_episode_newer_than_snapshot_advances_cursor_before_next_collection(
    tmp_path,
    monkeypatch,
    native_workers,
):
    pytest.importorskip("rlinf")
    from types import SimpleNamespace

    import torch
    from omegaconf import OmegaConf
    from rlinf.scheduler import Channel

    from enactive.training.rl.common.rlt_journal import EpisodeJournal
    from enactive.training.rl.rlinf.rlt_runtime import EnactiveRLTRunner
    from enactive.training.rl.rlinf.rlt_workers import EnactiveRLTEnvWorker
    from tools.ci.test_rlt_resume import _Group, _Handle, _JournalActor, _session_snapshot
    from tools.ci.test_rlt_session import row

    monkeypatch.setattr(Channel, "create", lambda name: SimpleNamespace(name=name))
    monkeypatch.setattr(EnactiveRLTRunner, "_wait_workers", lambda self, handle: handle.wait())
    journal = EpisodeJournal(tmp_path / "journal")
    config = OmegaConf.create(
        {
            "training": {"journal_dir": str(journal.root), "export_policy": False},
            "runner": {"logger": {"log_path": str(tmp_path / "run")}, "only_eval": False},
            "summary": {"chunk_size": 3, "action_dim": 2, "max_episodes": 3},
            "rollout": {"mode": "train"},
            "env": {"train": {"mode": "native"}},
            **_session_snapshot(),
        }
    )
    native_config = {**environment_config(), "num_episodes": 3, "trials_per_task": 3}
    worker = object.__new__(EnactiveRLTEnvWorker)
    worker.cfg, worker.journal, worker.execution_versions = config, journal, []
    worker.environment = MuJoCoRLEnvironment(native_config)
    actor = _JournalActor(config)
    rollout, env = (_Group(pid, digest=config.contract_digest) for pid in (102, 103))
    env.save_state = lambda path: _Handle(worker.save_state(path))
    env.load_state = lambda path: _Handle(worker.load_state(path))
    env.complete_episode = lambda identity: _Handle(worker.complete_episode(identity))
    env.set_ready = lambda state: _Handle(None)
    rollout.generate = lambda *args: _Handle({})
    collected = []

    def finalize(identity, version):
        observation = worker.environment.begin_episode()
        actions = np.zeros((2, 7), dtype=np.float32)
        for _ in range(2):
            worker.environment.execute(actions, source="actor", policy_version=version)
        journal.begin(
            identity,
            {"contract": config.contract_digest, "policy_version": version,
             "environment_episode_id": observation["episode_id"]},
        )
        journal.append(identity, 0, row(count=2))
        journal.finalize(identity, "failure")
        worker.environment.complete_label()

    def collect(*args):
        collected.append(worker.environment.begin_episode()["episode_id"])
        return _Handle({"closed": True})

    env.collect = collect
    try:
        finalize("previous", 0)
        actor.worker.ingested.add("previous")
        runner = EnactiveRLTRunner(config, actor, rollout, env)
        runner.rounds = 1
        config.training.resume_dir = runner._save_checkpoint()
        # The second native episode finishes durably, then the process dies
        # before its environment cursor or learner updates reach a snapshot.
        finalize("next", 4)
        worker.environment.close()
        worker.environment = MuJoCoRLEnvironment(native_config)
        result = runner.run()
        assert actor.worker.ingested == {"previous", "next"}
        assert result["episodes"] == 2 and result["critic_updates"] == 8
        assert collected == ["libero:task-00:trial-02"]
        saved = torch.load(Path(result["checkpoint"]) / "env.pt", weights_only=False)
        assert saved["environment"]["next_episode"] == 2
        # Replaying an already committed journal cannot rewind the catalogue.
        worker.complete_episode("previous")
        assert worker.environment.snapshot_state()["next_episode"] == 3
    finally:
        worker.environment.close()
        actor.worker.replay_buffer.close()


def _rl_config(tmp_path):
    pytest.importorskip("rlinf")
    from tools.ci.test_rlt_resume import _config
    import json

    config = _config(tmp_path)
    root = Path(config["model"]["model_path"])
    checkpoint = json.loads((root / "config.json").read_text())
    checkpoint["use_absolute_trajectory"] = False
    checkpoint["dit_config"]["generator_cfg"].update(action_dim=7, use_absolute_trajectory=False)
    (root / "config.json").write_text(json.dumps(checkpoint))
    (root / "vla_metadata.json").write_text("{}")
    manifest = json.loads((root / "checkpoint_manifest.json").read_text())
    manifest["runtime"].update(valid_action_dim=7, trajectory_representation="step_delta")
    (root / "checkpoint_manifest.json").write_text(json.dumps(manifest))
    executable = tmp_path / "native-python"
    executable.touch()
    cfg = environment_config()
    cfg.update(env_root=str(tmp_path), env_python=str(executable))
    for key in ("action_dim", "chunk_size", "rollout_mode"):
        cfg.pop(key)
    config["env"] = {"backend": "mujoco", "mujoco": cfg}
    config["rollout"].update(chunk_size=2, mode="train")
    config["model"]["config"]["model"]["rlt_head"]["actor"]["action_std"] = [0.002] * 7
    cfg["action_encoding"] = {
        "version": "direct_affine_v1",
        "scale": [1.0] * 7,
        "center": [0.0] * 7,
        "source_to_robot_scale": [1.0] * 7,
        "source_to_robot_offset": [0.0] * 7,
    }
    return config


def test_mujoco_native_config_keeps_proprio_action_and_actor_dimensions_independent(tmp_path):
    config = _rl_config(tmp_path)
    from enactive.training.rl.launcher import build_rlinf_config

    original = deepcopy(config)
    resolved = build_rlinf_config(
        config, config_path=tmp_path / "run.yaml", rlinf_root=Path("third_party/RLinf"), evaluate=False
    )
    assert config == original
    actor = resolved["actor"]["model"]["native_actor"]
    assert (actor["proprio_dim"], actor["action_dim"]) == (8, 7)
    assert actor["action_std"] == [0.002] * 7
    assert actor == resolved["contract"]["head_component"]["actor_config"]
    assert resolved["env"]["backend"] == "mujoco"
    assert resolved["env"]["train"]["rollout_mode"] == "train"
    assert resolved["env"]["train"]["chunk_size"] == 2
    assert resolved["contract"]["environment"]["seed"] == 17


@pytest.mark.parametrize(
    "field", ["candidate_guard", "actor_update_bound", "actor_execution_guard", "bc_group_weights"]
)
def test_joint_unit_options_are_not_silently_applied_to_native_control_inputs(tmp_path, field):
    config = _rl_config(tmp_path)
    from enactive.training.rl.config import validate_rl_config

    target = config["algorithm"] if field == "bc_group_weights" else config["training"]
    target[field] = {"joint": 1.0, "gripper": 1.0} if field == "bc_group_weights" else True
    with pytest.raises(ValueError, match="chunk_anchor_v1"):
        validate_rl_config(config)


@pytest.mark.parametrize("old_feature_identity", [False, True])
def test_direct_control_accepts_only_validated_matching_actor_initialization(tmp_path, old_feature_identity):
    import torch
    from enactive.modeling.models.common.rlt_actor import RLTActor
    from enactive.modeling.models.common.rlt_initialization import export_actor_initialization
    from enactive.training.rl.launcher import build_rlinf_config

    config = _rl_config(tmp_path)
    kwargs = {"config_path": tmp_path / "run.yaml", "rlinf_root": Path("third_party/RLinf"), "evaluate": False}
    initial = build_rlinf_config(config, **kwargs)
    actor_config = dict(initial["actor"]["model"]["native_actor"])
    component = tmp_path / "actor-init"
    report = {
        "episode_ids": ["heldout"],
        "passed": True,
        "checks": {"reference_representable": True, "action_mae": True},
        "scope": "component admission fixture, not physical validation",
    }
    with torch.random.fork_rng(devices=[]):
        actor = RLTActor(**actor_config)
    artifact = export_actor_initialization(
        actor,
        component,
        actor_config=actor_config,
        feature=initial["contract"]["feature"],
        training_episodes=["train"],
        validation_episodes=["heldout"],
        validation=report,
    )
    config["training"].update(actor_init_dir=str(component), require_actor_init=True)
    if old_feature_identity:
        import json
        from enactive.modeling.models.common.rlt_initialization import digest_payload

        # Only execution semantics changed: all checkpoint files, precision
        # labels and component checksums remain legitimate and identical.
        from enactive.training.rl.common.rlt_assets import FEATURE_IDENTITY_VERSION

        assert artifact["feature"]["version"] == FEATURE_IDENTITY_VERSION
        artifact["feature"]["version"] = 4
        artifact["feature"].pop("prompt_resource_sha256")
        artifact["digest"] = digest_payload({key: value for key, value in artifact.items() if key != "digest"})
        (component / "actor_init.json").write_text(json.dumps(artifact))
        with pytest.raises(ValueError, match="frozen Stage1 identity differs"):
            build_rlinf_config(config, **kwargs)
        return
    resolved = build_rlinf_config(config, **kwargs)
    assert resolved["training"]["actor_init_digest"] == artifact["digest"]
    assert resolved["contract"]["initialization"] == artifact["digest"]
    assert resolved["actor"]["model"]["native_actor"]["action_encoding"]["version"] == "direct_affine_v1"
    config["env"]["mujoco"]["action_encoding"]["scale"][0] = 2.0
    with pytest.raises(ValueError, match="action/architecture contract differs"):
        build_rlinf_config(config, **kwargs)
    config["env"]["mujoco"]["action_encoding"]["scale"][0] = 1.0
    del config["training"]["actor_init_dir"]
    with pytest.raises(ValueError, match="validated offline actor initialization is required"):
        build_rlinf_config(config, **kwargs)
