"""RLT launch defaults, replay idempotency and three-worker snapshot recovery."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from types import MethodType, SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from safetensors.torch import save_file

pytest.importorskip("rlinf")

from enactive.training.rl.config import validate_rl_config
from enactive.training.rl.launcher import build_rlinf_config
from enactive.training.rl.common.rlt_journal import EpisodeJournal, contract_digest
from enactive.core.common.joint_action import JointPositionActionContract
from enactive.modeling.models.common.model_catalog import model_operator_spec
from enactive.training.rl.rlinf.rlt_runtime import EnactiveRLTRunner
from enactive.training.rl.rlinf.rlt_workers import EnactiveRLTActorWorker
from rlinf.data.storage.replay.buffer import TrajectoryReplayBuffer
from tools.ci.fixtures.rlt_model import tiny_rlt_model
from tools.ci.test_rlt_session import row


def _config(tmp_path):
    root = tmp_path / "feature"
    root.mkdir()
    (root / "config.json").write_text(
        json.dumps(
            {
                "model_type": "layerwise",
                "generator_core": "action_flow",
                "operators": model_operator_spec("layerwise", "action_flow").default_selections(),
                "rlt": {"embed_dim": 8},
                "prompt_path": "prompt.py",
                "use_absolute_trajectory": True,
                "dit_config": {
                    "generator_cfg": {"action_dim": 14, "action_horizon": 4, "use_absolute_trajectory": True}
                },
            }
        )
    )
    (root / "prompt.py").write_text("MESSAGE_FORMAT = 'raw_text'\n")
    (root / "vla_metadata.json").write_text(
        json.dumps(
            {
                "joint_position": {
                    "modalities": {
                        "action": {
                            "joint_position": JointPositionActionContract(
                                14, "absolute_target", (False,) * 14, reference_frame="master"
                            ).action_metadata(),
                        }
                    }
                },
            }
        )
    )
    (root / "checkpoint_manifest.json").write_text(
        json.dumps(
            {
                "schema": "checkpoint_manifest",
                "version": 1,
                "model_family": "layerwise",
                "metadata_file": "vla_metadata.json",
                "runtime": {
                    "artifact_stage": "initialization",
                    "action_horizon": 4,
                    "valid_action_dim": 14,
                    "trajectory_representation": "absolute_target",
                },
            }
        )
    )
    save_file({"generator.weight": torch.zeros(2)}, str(root / "model.safetensors"))
    return {
        "model": {"model_path": str(root), "config": tiny_rlt_model()},
        "algorithm": {"name": "rlt_ac"},
        "rollout": {"chunk_size": 3},
        "training": {"output_dir": str(tmp_path / "run")},
        "cluster": {"component_placement": "2"},
        "env": {
            "backend": "agx_cobot",
            "agx_cobot": {
                "action_encoding": {
                    "version": "chunk_anchor_v1",
                    "joint_delta_scale": [0.2] * 12,
                    "gripper_range": [0, 0.1],
                },
                "mode": "mock",
                "max_episode_steps": 7,
                "instruction": "move the test object",
            },
        },
    }


def _session_snapshot():
    """Bind the two-axis replay row and rollout teacher used with the fake worker groups."""
    from enactive.modeling.components.rlt.config import normalize_rlt_policy_model
    from enactive.training.rl.common.rlt_model_config import bind_episode_model
    from tools.ci.test_rlt_native import encoding

    model = normalize_rlt_policy_model(tiny_rlt_model())
    inputs = {"z_dim": 8, "proprio_dim": 2, "action_dim": 2, "chunk_size": 3, "action_encoding": encoding()}
    head = bind_episode_model(model, inputs)
    contract = {"version": 5, "model": model, "head_component": head, "actor": head["actor_config"]}
    digest = contract_digest(contract)
    return {"contract": contract, "contract_digest": digest, "accepted_contracts": [digest]}


def test_launch_materializes_validated_defaults_and_preserves_placement(tmp_path):
    config = _config(tmp_path)
    result = build_rlinf_config(
        config, config_path=tmp_path / "run.yaml", rlinf_root=Path("third_party/RLinf"), evaluate=False
    )
    assert result["algorithm"]["gamma"] == 0.96
    assert result["algorithm"]["update_epoch"] == 32
    assert result["summary"]["updates_per_episode"] == 32
    assert result["algorithm"]["critic_actor_ratio"] == result["summary"]["critic_actor_ratio"] == 4
    assert result["model"]["compute_precision"] == result["model"]["parameter_precision"] == "bf16"
    assert result["rollout"]["mode"] == "observe"
    assert result["cluster"]["component_placement"] == {"actor,env,rollout": "2"}
    assert result["env"]["train"]["max_episode_steps"] == 7
    assert result["contract"]["environment"]["mode"] == "mock"
    assert result["actor"]["model"]["num_action_chunks"] == 3
    actor_model = result["actor"]["model"]
    assert result["contract"]["model"] == result["model"]["config"]["model"]
    assert result["contract"]["head_component"] == actor_model["head_component"]
    assert result["contract"]["actor"] == actor_model["head_component"]["actor_config"] == actor_model["native_actor"]
    assert actor_model["native_actor"]["action_std"] == [0.002] * 14
    assert result["summary"]["num_action_chunks"] == 4
    assert not Path(result["training"]["journal_dir"]).exists()
    # Validation/build never rewrites the user dictionary.
    assert "gamma" not in config["algorithm"]


@pytest.mark.parametrize(
    "overrides",
    [
        {"lr": 0.0},
        {"actor_lr": 0.0, "critic_lr": 0.0},
        {"q_weight": 0.0},
        {"bc_weight": 0.0},
    ],
)
def test_zero_learning_controls_reach_native_worker_unchanged(tmp_path, overrides):
    config = _config(tmp_path)
    config["algorithm"].update(overrides)
    result = build_rlinf_config(
        config, config_path=tmp_path / "control.yaml", rlinf_root=Path("third_party/RLinf"), evaluate=False
    )
    for key, value in overrides.items():
        assert result["algorithm"][key] == value
    for key, optimizer in (("actor_lr", "optim"), ("critic_lr", "critic_optim")):
        assert result["actor"][optimizer]["lr"] == overrides.get(key, overrides.get("lr", 3e-4))


@pytest.mark.parametrize("field", ["lr", "actor_lr", "critic_lr", "bc_weight", "q_weight"])
@pytest.mark.parametrize("value", [-1.0, float("inf"), float("nan")])
def test_learning_controls_reject_negative_or_nonfinite_values(tmp_path, field, value):
    config = _config(tmp_path)
    config["algorithm"][field] = value
    with pytest.raises(ValueError, match=f"algorithm.{field} must be nonnegative and finite"):
        validate_rl_config(config)


@pytest.mark.parametrize(
    "field", ["batch_size", "replay_episodes", "max_episodes", "updates_per_episode", "critic_actor_ratio"]
)
@pytest.mark.parametrize("value", [True, 4.9, "4"])
def test_training_counts_reject_silent_integer_coercion(tmp_path, field, value):
    config = _config(tmp_path)
    config["training"][field] = value
    with pytest.raises(ValueError, match=f"training.{field} must be an integer"):
        validate_rl_config(config)


def test_validated_training_counts_reach_native_worker_config(tmp_path):
    config = _config(tmp_path)
    counts = {
        "batch_size": 3,
        "replay_episodes": 5,
        "max_episodes": 7,
        "updates_per_episode": 8,
        "critic_actor_ratio": 4,
    }
    config["training"].update(counts)
    result = build_rlinf_config(
        config, config_path=tmp_path / "run.yaml", rlinf_root=Path("third_party/RLinf"), evaluate=False
    )
    assert {key: result["summary"][key] for key in counts} == counts
    assert result["actor"]["global_batch_size"] == result["actor"]["micro_batch_size"] == 3
    assert (
        result["algorithm"]["replay_buffer"]["cache_size"]
        == result["algorithm"]["replay_buffer"]["sample_window_size"]
        == 5
    )
    assert result["algorithm"]["update_epoch"] == 8


@pytest.mark.parametrize("compute,storage", [("bf16", "bf16"), ("bf16", "fp32"), ("fp32", "fp32")])
def test_rlt_feature_precision_reaches_worker_and_resume_contract(tmp_path, compute, storage):
    config = _config(tmp_path)
    config["model"].update(compute_precision=compute, parameter_precision=storage)
    result = build_rlinf_config(
        config,
        config_path=tmp_path / "run.yaml",
        rlinf_root=Path("third_party/RLinf"),
        evaluate=False,
    )
    assert result["model"]["compute_precision"] == result["contract"]["feature"]["compute_precision"] == compute
    assert result["model"]["parameter_precision"] == result["contract"]["feature"]["parameter_precision"] == storage
    assert result["actor"]["model"]["precision"] == "fp32"


@pytest.mark.parametrize(
    "fields",
    [
        {"precision": "fp32"},
        {"compute_precision": "fp32", "parameter_precision": "bf16"},
        {"compute_precision": "fp16", "parameter_precision": "fp16"},
        {"optimizer_precision": "bf16"},
    ],
)
def test_rlt_rejects_ignored_or_unsupported_precision_before_launch(tmp_path, fields):
    config = _config(tmp_path)
    config["model"].update(fields)
    with pytest.raises(ValueError, match="precision"):
        validate_rl_config(config)


@pytest.mark.parametrize("compute,storage", [("fp32", "fp32"), ("bf16", "fp32"), ("bf16", "bf16")])
def test_rollout_compute_preserves_teacher_storage_and_fp32_actor(tmp_path, monkeypatch, compute, storage):
    from enactive.training.rl.rlinf import rlt_workers

    gpu = os.environ.get("ENACTIVE_RUN_PRECISION_GPU") == "1"
    if gpu:
        assert torch.cuda.is_available(), "Requested GPU precision validation requires CUDA"
    device = torch.device("cuda:0" if gpu else "cpu")
    storage_dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[storage]
    compute_dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[compute]

    class Teacher(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = torch.nn.Linear(4, 8)
            self.stream_capabilities = SimpleNamespace(supports_stateful_policy=False)

        def configure_policy_input_runtime(self, **kwargs):
            assert kwargs["num_inference_steps"] == 4

        def extract_rl_observation(self, **kwargs):
            assert not self.training and not self.projection.weight.requires_grad and not torch.is_grad_enabled()
            value = self.projection(torch.ones(1, 4, device=device))
            assert value.dtype == compute_dtype
            return {
                "z_rl": value.float(),
                "proprio": torch.zeros(1, 2, device=device),
                "ref_chunk": torch.zeros(1, 3, 2, device=device),
            }

    teacher = Teacher().to(dtype=storage_dtype, device=device)
    before = {name: value.clone() for name, value in teacher.state_dict().items()}

    def load_model(path, *, torch_dtype):
        assert torch_dtype == storage_dtype
        return teacher

    monkeypatch.setattr(rlt_workers, "load_enactive_model", load_model)
    monkeypatch.setattr(rlt_workers, "validate_loadable_policy_checkpoint", lambda _: {})
    monkeypatch.setattr(rlt_workers.WeightSyncer, "create", lambda _: object())
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *_: 0)
    snapshot = _session_snapshot()
    contract = snapshot["contract"]
    cfg = OmegaConf.create(
        {
            **snapshot,
            "training": {"seed": 7},
            "runner": {"only_eval": True},
            "weight_syncer": {},
            "model": {"config": {"model": contract["model"]}, "model_path": str(tmp_path),
                      "compute_precision": compute, "parameter_precision": storage},
            "summary": {"num_inference_steps": 4},
            "actor": {"model": {"native_actor": contract["actor"], "head_component": contract["head_component"]}},
        }
    )
    worker = SimpleNamespace(cfg=cfg, device=device, version=0)
    rlt_workers.EnactiveRLTRolloutWorker.init_worker(worker)
    worker.features_for = MethodType(rlt_workers.EnactiveRLTRolloutWorker.features_for, worker)
    raw = {"instruction": "move", "rgb_views": {}, "proprio_state": [0.0, 0.0]}
    obs = worker.features_for(raw)
    with torch.no_grad():
        expected = worker.actor(obs, deterministic=True)[0]
    actor_dtypes = []
    handles = [
        module.register_forward_hook(lambda _m, _args, value: actor_dtypes.append(value.dtype))
        for module in worker.actor.modules()
        if isinstance(module, torch.nn.Linear)
    ]

    class Awaitable:
        def __init__(self, value):
            self.value = value

        async def async_wait(self):
            return self.value

    class Channel:
        def __init__(self, values=()):
            self.values, self.output = iter(values), []

        def get(self, **kwargs):
            return Awaitable(next(self.values))

        def put(self, value, **kwargs):
            self.output.append(value)

    sink = Channel()
    requests = Channel([{"kind": "act", "source": "actor", "raw": raw}, {"kind": "end"}])
    with torch.autocast(device.type, dtype=torch.bfloat16):
        asyncio.run(rlt_workers.EnactiveRLTRolloutWorker.generate(worker, requests, sink))
    for handle in handles:
        handle.remove()
    assert actor_dtypes and set(actor_dtypes) == {torch.float32}
    assert all(value.dtype == torch.float32 for value in worker.actor.parameters())
    torch.testing.assert_close(sink.output[0]["requested_normalized"], expected.cpu(), rtol=0, atol=0)
    for name, value in teacher.state_dict().items():
        assert value.dtype == storage_dtype
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


@pytest.mark.parametrize("instruction", [None, "", " "])
def test_rlt_requires_explicit_task_before_launch(tmp_path, instruction):
    config = _config(tmp_path)
    config["env"]["agx_cobot"]["instruction"] = instruction
    with pytest.raises(ValueError, match="instruction"):
        validate_rl_config(config)


def test_worker_config_uses_backend_owned_resume_identity(tmp_path, monkeypatch):
    from enactive.training.rl.backends.agx_cobot import AgxCobotBackend
    from enactive.training.rl.backends.base import EnvConfigPair

    contract = {"contract_identity": {"asset_sha256": "fixture"}, "episode_contract": {"scene": "unit"}}
    monkeypatch.setattr(
        AgxCobotBackend, "build_rlinf_envs", lambda *args, **kwargs: EnvConfigPair(contract, dict(contract))
    )
    result = build_rlinf_config(
        _config(tmp_path),
        config_path=tmp_path / "run.yaml",
        rlinf_root=Path("third_party/RLinf"),
        evaluate=False,
    )
    assert result["contract"]["robot"] == {"asset_sha256": "fixture"}
    assert result["contract"]["environment"] == {"scene": "unit"}


@pytest.mark.parametrize("source", ["recorded", "override"])
@pytest.mark.parametrize("condition", ["missing", "file", "unreadable", "unsearchable", "empty"])
def test_resume_plan_requires_accessible_existing_journal(tmp_path, source, condition):
    config = _config(tmp_path)
    build = {"config_path": tmp_path / "run.yaml", "rlinf_root": Path("third_party/RLinf"), "evaluate": False}
    original = build_rlinf_config(config, **build)
    recorded = tmp_path / "recorded-journal"
    journal = recorded if source == "recorded" else tmp_path / "relocated-journal"
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "complete").touch()
    torch.save({"contract": original["contract_digest"], "journal_dir": str(recorded)}, snapshot / "runner.pt")
    config["training"]["resume_dir"] = str(snapshot)
    if source == "override":
        config["training"]["journal_dir"] = str(journal)

    if condition == "file":
        journal.touch()
    elif condition != "missing":
        journal.mkdir()
        journal.chmod({"unreadable": 0o300, "unsearchable": 0o600, "empty": 0o500}[condition])
    try:
        if condition == "empty":
            resumed = build_rlinf_config(config, **build)
            assert resumed["training"]["journal_dir"] == str(journal)
            assert resumed["contract_digest"] == original["contract_digest"]
            assert list(journal.iterdir()) == []
        else:
            if condition in {"unreadable", "unsearchable"} and os.access(journal, os.R_OK | os.X_OK):
                pytest.skip("Effective permissions allow access despite chmod")
            with pytest.raises(ValueError, match=r"Cannot resume RLT: episode journal directory .*training\.journal_dir") as error:
                build_rlinf_config(config, **build)
            assert str(journal) in str(error.value)
            if condition == "missing":
                assert not journal.exists()
        if source == "override":
            assert not recorded.exists()
    finally:
        if journal.is_dir():
            journal.chmod(0o700)


@pytest.mark.parametrize("allow_schedule_change", [False, True])
@pytest.mark.parametrize("previous_version", [3, 4])
def test_model_owned_snapshot_contract_rejects_old_resume(tmp_path, allow_schedule_change, previous_version):
    config = _config(tmp_path)
    build = {"config_path": tmp_path / "run.yaml", "rlinf_root": Path("third_party/RLinf"), "evaluate": False}
    current = build_rlinf_config(config, **build)["contract"]
    assert current["version"] == 5
    previous = {key: value for key, value in current.items() if key not in {"model", "head_component"}}
    previous["version"] = previous_version
    snapshot = tmp_path / "previous"
    snapshot.mkdir()
    (snapshot / "complete").write_text("three-worker-rlt-v2\n")
    torch.save(
        {"contract": contract_digest(previous), "contract_payload": previous, "journal_dir": str(tmp_path / "journal")},
        snapshot / "runner.pt",
    )
    config["training"].update(resume_dir=str(snapshot), resume_allow_schedule_change=allow_schedule_change)
    message = "Only updates_per_episode may change" if allow_schedule_change else "Contract differs"
    with pytest.raises(ValueError, match=message):
        build_rlinf_config(config, **build)


@pytest.mark.parametrize("allow_schedule_change", [False, True])
@pytest.mark.parametrize("semantics", [None, "confirmed_actor_transitions", "confirmed_model_transitions"])
def test_changed_replay_semantics_reject_old_resume(tmp_path, allow_schedule_change, semantics):
    config = _config(tmp_path)
    build = {"config_path": tmp_path / "run.yaml", "rlinf_root": Path("third_party/RLinf"), "evaluate": False}
    previous = build_rlinf_config(config, **build)["contract"]
    if semantics is None:
        previous.pop("replay_semantics")
    else:
        previous["replay_semantics"] = semantics
    snapshot = tmp_path / "previous"
    snapshot.mkdir()
    (snapshot / "complete").write_text("complete\n")
    torch.save(
        {"contract": contract_digest(previous), "contract_payload": previous, "journal_dir": str(tmp_path / "journal")},
        snapshot / "runner.pt",
    )
    config["training"].update(resume_dir=str(snapshot), resume_allow_schedule_change=allow_schedule_change)
    message = "Only updates_per_episode may change" if allow_schedule_change else "Contract differs"
    with pytest.raises(ValueError, match=message):
        build_rlinf_config(config, **build)


def test_rlt_rejects_relative_feature_checkpoint_before_launch(tmp_path):
    config = _config(tmp_path)
    path = Path(config["model"]["model_path"]) / "checkpoint_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["runtime"]["trajectory_representation"] = "step_delta"
    path.write_text(json.dumps(manifest))
    model_config_path = path.parent / "config.json"
    model_config = json.loads(model_config_path.read_text())
    model_config["use_absolute_trajectory"] = False
    model_config["dit_config"]["generator_cfg"]["use_absolute_trajectory"] = False
    model_config_path.write_text(json.dumps(model_config))
    with pytest.raises(ValueError, match="absolute-target"):
        validate_rl_config(config)


@pytest.mark.parametrize("frame", [None, "robot"])
def test_rlt_gateway_rejects_missing_or_robot_source_frame_before_launch(tmp_path, frame):
    config = _config(tmp_path)
    metadata = {}
    if frame is not None:
        metadata = {
            "joint_position": {
                "modalities": {
                    "action": {
                        "joint_position": JointPositionActionContract(
                            14, "absolute_target", (False,) * 14, reference_frame=frame
                        ).action_metadata(),
                    }
                }
            }
        }
    path = Path(config["model"]["model_path"]) / "vla_metadata.json"
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="declared master-frame"):
        validate_rl_config(config)


@pytest.mark.parametrize("clip_grad", [-1.0, 0.0, float("nan"), float("inf")])
def test_rlt_rejects_invalid_gradient_clipping_before_launch(tmp_path, clip_grad):
    config = _config(tmp_path)
    config["algorithm"]["clip_grad"] = clip_grad
    with pytest.raises(ValueError, match="clip_grad must be positive and finite"):
        validate_rl_config(config)


@pytest.mark.parametrize("placement", ["0-1", {"actor": "0-1", "rollout": "0", "env": "0"}])
def test_rlt_rejects_multirank_before_worker_launch(tmp_path, placement):
    config = _config(tmp_path)
    config["cluster"]["component_placement"] = placement
    with pytest.raises(ValueError, match="exactly one"):
        validate_rl_config(config)


@pytest.mark.parametrize("missing", ["actor", "rollout", "env"])
def test_rlt_rejects_missing_placement_components_before_worker_launch(tmp_path, missing):
    config = _config(tmp_path)
    config["cluster"]["component_placement"] = {name: "0" for name in ("actor", "rollout", "env") if name != missing}
    with pytest.raises(ValueError, match=f"must assign the {missing} component"):
        validate_rl_config(config)


def test_episode_is_added_once_and_unfinished_updates_block_next_ingest(tmp_path):
    journal = EpisodeJournal(tmp_path)
    for name in ("one", "two"):
        journal.begin(name, {"contract": "same", "policy_version": 7})
        journal.append(name, 0, row(count=2))
        journal.finalize(name, "success")
    worker = object.__new__(EnactiveRLTActorWorker)
    worker.cfg = OmegaConf.create(
        {
            "training": {"journal_dir": str(tmp_path)},
            "accepted_contracts": ["same"],
            "summary": {"chunk_size": 3, "action_dim": 2},
            "rollout": {"mode": "train"},
            "runner": {"only_eval": False},
        }
    )
    worker.ingested = set()
    worker.pending_updates = False
    worker.replay_buffer = TrajectoryReplayBuffer(seed=12, enable_cache=True, cache_size=2, sample_window_size=2)
    try:
        assert worker.ingest_episode("one")
        assert worker.pending_updates
        assert not worker.ingest_episode("one")
        assert worker.replay_buffer.size == 1
        with pytest.raises(RuntimeError, match="pending episode updates"):
            worker.ingest_episode("two")
        worker.pending_updates = False
        assert worker.ingest_episode("two")
        assert worker.replay_buffer.size == 2
    finally:
        worker.replay_buffer.close()


class _Handle:
    def __init__(self, result):
        self.result = result

    def wait(self):
        return [self.result]


class _Group:
    worker_info_list = []

    def __init__(self, pid, *, completed=0, digest=None):
        self.pid = pid
        self.digest = digest
        self.loads = []
        self.completed = completed

    def init_worker(self):
        return _Handle({"pid": self.pid, "contract": self.digest})

    def load_state(self, directory):
        self.loads.append(directory)
        return _Handle(None)

    def complete_episode(self, identity):
        return _Handle(None)

    def status(self):
        return _Handle({"pid": self.pid, "episodes": self.completed})

    def sync_report(self):
        return _Handle({"version": 0, "state_sha256": "fixture", "probe_sha256": "fixture"})

    def sync_model_to_rollout(self):
        return _Handle(None)

    def sync_model_from_actor(self):
        return _Handle(None)

    def save_state(self, directory):
        Path(directory).mkdir(parents=True, exist_ok=True)
        torch.save({"pid": self.pid}, Path(directory) / f"worker-{self.pid}.pt")
        return _Handle(None)


@pytest.mark.parametrize("entrypoint", ["runner", "cluster", "worker", "replay"])
def test_resume_rejects_disappeared_journal_without_creating_it(tmp_path, monkeypatch, entrypoint):
    from enactive.training.rl.rlinf import rlt_runtime
    from enactive.training.rl.rlinf.rlt_workers import EnactiveRLTEnvWorker
    from enactive.training.rl.backends.agx_cobot import AgxCobotBackend
    from rlinf.scheduler import Channel

    journal = tmp_path / "journal"
    cfg = OmegaConf.create(
        {
            "training": {"resume_dir": str(tmp_path / "snapshot"), "journal_dir": str(journal), "seed": 0},
            "runner": {"logger": {"log_path": str(journal / "run")}},
            "summary": {"max_episodes": 1},
            "rollout": {"mode": "train"},
            "env": {"backend": "agx_cobot", "train": {"mode": "mock"}},
            "cluster": {},
        }
    )
    monkeypatch.setattr(Channel, "create", lambda name: SimpleNamespace(name=name))
    if entrypoint == "runner":
        def launch():
            return EnactiveRLTRunner(cfg, None, None, None).run()
    elif entrypoint == "cluster":
        monkeypatch.setattr(rlt_runtime, "Cluster", lambda **kwargs: pytest.fail("started Ray without a journal"))

        def launch():
            return rlt_runtime.run_rlt(cfg)
    elif entrypoint == "worker":
        monkeypatch.setattr(
            AgxCobotBackend, "build_environment", lambda *args: pytest.fail("opened the environment without a journal")
        )
        worker = object.__new__(EnactiveRLTEnvWorker)
        worker.cfg = cfg
        launch = worker.init_worker
    else:
        cfg.runner.logger.log_path = str(tmp_path / "run")
        journal.mkdir()
        runner = EnactiveRLTRunner(cfg, None, None, None)
        monkeypatch.setattr(runner, "init_workers", journal.rmdir)
        launch = runner.run

    with pytest.raises(ValueError, match="Cannot resume RLT: episode journal directory"):
        launch()
    assert not journal.exists()
    assert not (Path(cfg.runner.logger.log_path) / "checkpoints").exists()


@pytest.mark.parametrize(
    "rounds, completed", [(0, 0), (7, 7), (7, 6), (-1, 0), (True, 0), (1.5, 0), ("7", 0), (None, 0)]
)
def test_runner_restores_round_number_before_publishing_next_snapshot(tmp_path, monkeypatch, rounds, completed):
    from rlinf.scheduler import Channel

    source = tmp_path / "round-000007"
    source.mkdir()
    (source / "complete").write_text("three-worker-rlt-v2\n")
    snapshot = _session_snapshot()
    torch.save(
        {"contract": snapshot["contract_digest"], "contract_payload": snapshot["contract"], "rounds": rounds},
        source / "runner.pt",
    )
    (tmp_path / "journal").mkdir()
    config = OmegaConf.create(
        {
            "training": {"resume_dir": str(source), "journal_dir": str(tmp_path / "journal")},
            "runner": {"logger": {"log_path": str(tmp_path / "resumed")}},
            **snapshot,
        }
    )
    monkeypatch.setattr(Channel, "create", lambda name: SimpleNamespace(name=name))
    actor, rollout, env = [_Group(pid, digest=config.contract_digest) for pid in (101, 102, 103)]
    actor.completed = completed
    runner = EnactiveRLTRunner(config, actor, rollout, env)
    if type(rounds) is not int or rounds < 0:
        with pytest.raises(ValueError, match="rounds must be a nonnegative integer"):
            runner.init_workers()
        assert actor.loads == rollout.loads == env.loads == []
        return
    if completed != rounds:
        with pytest.raises(ValueError, match="processed episode count"):
            runner.init_workers()
        return
    runner.init_workers()
    assert runner.rounds == rounds
    assert actor.loads == [str(source / "actor")]
    assert rollout.loads == env.loads == [str(source)]
    runner.rounds += 1
    published = Path(runner._save_checkpoint())
    assert published.name == f"round-{rounds + 1:06d}"
    assert (published / "complete").is_file()
    assert torch.load(published / "runner.pt", weights_only=False)["rounds"] == rounds + 1
    assert not published.with_name(published.name + ".incomplete").exists()


def test_interrupted_snapshot_staging_does_not_block_recovery(tmp_path, monkeypatch):
    from rlinf.scheduler import Channel

    monkeypatch.setattr(Channel, "create", lambda name: SimpleNamespace(name=name))
    cfg = OmegaConf.create(
        {
            "training": {"journal_dir": str(tmp_path / "journal")},
            "runner": {"logger": {"log_path": str(tmp_path)}},
            **_session_snapshot(),
        }
    )
    actor, rollout, env = [_Group(pid) for pid in (101, 102, 103)]
    runner = EnactiveRLTRunner(cfg, actor, rollout, env)
    runner.rounds = 1
    save = rollout.save_state

    def interrupted(directory):
        raise OSError("interrupted after actor state was saved")

    rollout.save_state = interrupted
    with pytest.raises(OSError, match="interrupted"):
        runner._save_checkpoint()
    (incomplete,) = (tmp_path / "checkpoints").iterdir()
    assert not (incomplete / "complete").exists()
    rollout.save_state = save
    published = Path(runner._save_checkpoint())
    assert published.name == "round-000001" and (published / "complete").is_file()
    assert incomplete.is_dir() and incomplete != published
    assert torch.load(published / "runner.pt", weights_only=False)["rounds"] == 1


@pytest.mark.parametrize("mode, only_eval", [("train", False), ("train", True), ("vla", False), ("observe", False)])
def test_new_training_is_recoverable_before_first_episode(tmp_path, monkeypatch, mode, only_eval):
    from rlinf.scheduler import Channel

    monkeypatch.setattr(Channel, "create", lambda name: SimpleNamespace(name=name))
    monkeypatch.setattr(EnactiveRLTRunner, "_wait_workers", lambda self, handle: handle.wait())
    cfg = OmegaConf.create(
        {
            "training": {"journal_dir": str(tmp_path / "journal"), "export_policy": False},
            "runner": {"logger": {"log_path": str(tmp_path / "run")}, "only_eval": only_eval},
            "summary": {"max_episodes": 1},
            "rollout": {"mode": mode},
            "env": {"train": {"mode": "mock"}},
            **_session_snapshot(),
        }
    )
    actor, rollout, env = [_Group(pid, digest=cfg.contract_digest) for pid in (101, 102, 103)]
    actor.status = lambda: _Handle({"pid": 101, "episodes": 0, "critic_updates": 0})
    initial = tmp_path / "run/checkpoints/round-000000"
    should_save = mode == "train" and not only_eval

    def collect(*args):
        assert (initial / "complete").is_file() == should_save
        return _Handle({"closed": True})

    env.set_ready = lambda state: _Handle(None)
    env.collect = env.observe = collect
    rollout.generate = lambda *args: _Handle({})
    result = EnactiveRLTRunner(cfg, actor, rollout, env).run()
    assert initial.exists() == should_save
    if not should_save:
        return
    assert result["checkpoint"] == str(initial)
    assert torch.load(initial / "runner.pt", weights_only=False)["rounds"] == 0
    for path in ("actor/worker-101.pt", "worker-102.pt", "worker-103.pt", "complete"):
        assert (initial / path).is_file()

    cfg.training.resume_dir = str(initial)
    cfg.runner.logger.log_path = str(tmp_path / "resumed")
    resumed = EnactiveRLTRunner(cfg, actor, rollout, env).run()
    assert resumed["checkpoint"] == str(initial)
    assert resumed["episodes"] == resumed["critic_updates"] == 0
    assert actor.loads == [str(initial / "actor")]
    assert rollout.loads == env.loads == [str(initial)]
    assert not (tmp_path / "resumed/checkpoints").exists()


class _JournalActor(_Group):
    """Use the production journal ingestion with a CPU replay buffer."""

    def __init__(self, cfg):
        super().__init__(101, digest=cfg.contract_digest)
        self.worker = object.__new__(EnactiveRLTActorWorker)
        self.worker.cfg = cfg
        self.worker.ingested = set()
        self.worker.pending_updates = False
        self.worker.replay_buffer = TrajectoryReplayBuffer(
            seed=12, enable_cache=True, cache_size=2, sample_window_size=2
        )
        self.updates = 4

    def ingest_episode(self, identity):
        return _Handle(self.worker.ingest_episode(identity))

    def run_training(self):
        assert self.worker.pending_updates
        self.worker.pending_updates = False
        self.updates += 4
        return self.status()

    def status(self):
        return _Handle({"pid": self.pid, "episodes": len(self.worker.ingested), "critic_updates": self.updates})

    def record_episode(self, episode):
        return _Handle(None)

    def save_state(self, directory):
        Path(directory).mkdir(parents=True, exist_ok=True)
        torch.save({"ingested": self.worker.ingested, "updates": self.updates}, Path(directory) / "native_state.pt")
        return self.status()

    def load_state(self, directory):
        state = torch.load(Path(directory) / "native_state.pt", weights_only=False)
        self.worker.ingested = state["ingested"]
        self.updates = state["updates"]
        return self.status()


@pytest.mark.parametrize("allow_schedule_change", [False, True])
def test_resume_rejects_changed_batch_size_even_when_update_schedule_changes_are_allowed(
    tmp_path, monkeypatch, allow_schedule_change
):
    from rlinf.scheduler import Channel

    monkeypatch.setattr(Channel, "create", lambda name: SimpleNamespace(name=name))
    config = _config(tmp_path)
    config["training"]["batch_size"] = 2
    built = build_rlinf_config(
        config, config_path=tmp_path / "run.yaml", rlinf_root=Path("third_party/RLinf"), evaluate=False
    )
    assert built["contract"]["batch_size"] == built["summary"]["batch_size"] == 2
    cfg = OmegaConf.create(built)
    actor = _JournalActor(cfg)
    try:
        source = EnactiveRLTRunner(cfg, actor, _Group(102), _Group(103))._save_checkpoint()
        config["training"].update(resume_dir=source, batch_size=3, resume_allow_schedule_change=allow_schedule_change)
        expected = "Only updates_per_episode may change" if allow_schedule_change else "Contract differs"
        with pytest.raises(ValueError, match=expected):
            build_rlinf_config(
                config, config_path=tmp_path / "run.yaml", rlinf_root=Path("third_party/RLinf"), evaluate=False
            )
    finally:
        actor.worker.replay_buffer.close()


@pytest.mark.parametrize("source", ["journal", "live"])
@pytest.mark.parametrize("mode", ["train", "vla"])
@pytest.mark.parametrize("outcome", ["success", "discard", "empty"])
def test_recovery_and_live_share_episode_budget_and_durable_checkpoint(tmp_path, monkeypatch, source, mode, outcome):
    from rlinf.scheduler import Channel

    monkeypatch.setattr(Channel, "create", lambda name: SimpleNamespace(name=name))
    monkeypatch.setattr(EnactiveRLTRunner, "_wait_workers", lambda self, handle: handle.wait())
    journal = EpisodeJournal(tmp_path / "journal")
    snapshot = _session_snapshot()

    def finalize(identity):
        journal.begin(identity, {"contract": snapshot["contract_digest"], "policy_version": 4})
        if outcome != "empty":
            journal.append(identity, 0, row(count=2))
        journal.finalize(identity, "success" if outcome == "empty" else outcome)

    finalize("previous")
    if source == "journal":
        finalize("next")
    cfg = OmegaConf.create(
        {
            "training": {"journal_dir": str(journal.root), "max_episodes": 2, "export_policy": False},
            "runner": {"logger": {"log_path": str(tmp_path / "run")}, "only_eval": False},
            "summary": {"chunk_size": 3, "action_dim": 2, "max_episodes": 2},
            "rollout": {"mode": mode},
            "env": {"train": {"mode": "mock"}},
            **snapshot,
        }
    )
    actor = _JournalActor(cfg)
    actor.worker.ingested.add("previous")
    rollout, env = _Group(102, digest=cfg.contract_digest), _Group(103, digest=cfg.contract_digest)
    collected = []

    def collect(*args):
        assert not collected, "The episode budget must prevent another collection"
        collected.append("next")
        finalize("next")
        return _Handle({"episode_id": "next"})

    env.set_ready = lambda state: _Handle(None)
    env.collect = collect
    rollout.generate = lambda *args: _Handle({})
    runner = EnactiveRLTRunner(cfg, actor, rollout, env)
    runner.rounds = 1
    cfg.training.resume_dir = runner._save_checkpoint()
    try:
        result = runner.run()
        assert collected == (["next"] if source == "live" else [])
        assert actor.worker.ingested == {"previous", "next"}
        assert runner.rounds == result["episodes"] == 2
        assert result["critic_updates"] == (8 if mode == "train" and outcome == "success" else 4)
        destination = Path(result["checkpoint"])
        assert destination.name == "round-000002"
        assert (destination / "complete").is_file()
        assert torch.load(destination / "runner.pt", weights_only=False)["rounds"] == 2
        state = torch.load(destination / "actor/native_state.pt", weights_only=False)
        assert state["ingested"] == actor.worker.ingested
        assert state["updates"] == result["critic_updates"]
        # Resuming an already complete budget neither collects nor reapplies updates.
        cfg.training.resume_dir = str(destination)
        second = EnactiveRLTRunner(cfg, actor, rollout, env).run()
        assert second["checkpoint"] == str(destination)
        assert second["critic_updates"] == result["critic_updates"]
        assert collected == (["next"] if source == "live" else [])
    finally:
        actor.worker.replay_buffer.close()


def test_rlt_feature_identity_hashes_checkpoint_prompt_basename(tmp_path, monkeypatch):
    import hashlib
    import shutil

    from enactive.training.rl.common.rlt_assets import feature_identity

    config = _config(tmp_path)
    checkpoint = Path(config["model"]["model_path"])
    config_path = checkpoint / "config.json"
    payload = json.loads(config_path.read_text())
    payload["prompt_path"] = "recipe.py"
    config_path.write_text(json.dumps(payload))
    recipe = checkpoint / "recipe.py"
    recipe.write_text("MESSAGE_FORMAT = 'raw_text'\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ENACTIVE_SIM_PROMPT_PATH", raising=False)
    identity = feature_identity(checkpoint, compute_precision="bf16", parameter_precision="bf16")
    assert identity["prompt_recipe_sha256"] == hashlib.sha256(recipe.read_bytes()).hexdigest()
    copied = tmp_path / "copied-feature"
    shutil.copytree(checkpoint, copied)
    assert feature_identity(copied, compute_precision="bf16", parameter_precision="bf16") == identity
    (copied / "recipe.py").write_text("MESSAGE_FORMAT = 'different'\n")
    changed = feature_identity(copied, compute_precision="bf16", parameter_precision="bf16")
    assert changed["files"] == identity["files"]
    assert changed["prompt_recipe_sha256"] != identity["prompt_recipe_sha256"]


@pytest.mark.parametrize("source", ["bundled", "environment", "environment_symlink"])
def test_transitive_prompt_change_rejects_validated_actor_init_and_snapshot(tmp_path, monkeypatch, source):
    from enactive.core.checkpoint.sidecars import write_checkpoint_prompt_resource
    from enactive.core.prompt.config import load_prompt_module
    from enactive.core.prompt.resources import PROMPT_RESOURCE_FILENAME
    from enactive.modeling.models.common.rlt_actor import RLTActor
    from enactive.modeling.models.common.rlt_initialization import export_actor_initialization
    from enactive.training.rl.rlinf.rlt_config import resume_contracts

    config = _config(tmp_path)
    build = {"config_path": tmp_path / "run.yaml", "rlinf_root": Path("third_party/RLinf"), "evaluate": False}
    checkpoint = Path(config["model"]["model_path"])
    recipes = tmp_path / "recipes"
    recipes.mkdir()
    entry = recipes / "prompt.py"
    entry.write_text("from .template import format_user_text\n")
    (recipes / "template.py").write_text("from .words import prefix\ndef format_user_text(text): return prefix + text\n")
    words = recipes / "words.py"
    words.write_text("prefix = 'LEFT '\n")
    if source == "bundled":
        monkeypatch.delenv("ENACTIVE_SIM_PROMPT_PATH", raising=False)
        write_checkpoint_prompt_resource(checkpoint, entry)
        selected = checkpoint / entry.name
    else:
        selected = entry
        if source == "environment_symlink":
            selected = tmp_path / "linked.py"
            selected.symlink_to(entry)
        monkeypatch.setenv("ENACTIVE_SIM_PROMPT_PATH", str(selected))
    original = build_rlinf_config(config, **build)["contract"]
    assert load_prompt_module(str(selected)).format_user_text("turn") == "LEFT turn"
    if source == "bundled":
        resource = json.loads((checkpoint / PROMPT_RESOURCE_FILENAME).read_text())
        assert original["feature"]["prompt_resource_sha256"] == resource["sha256"]
    component = tmp_path / "validated"
    artifact = export_actor_initialization(
        RLTActor(**original["actor"]), component, actor_config=original["actor"], feature=original["feature"],
        training_episodes=["train"], validation_episodes=["test"],
        validation={"episode_ids": ["test"], "passed": True, "checks": {"holdout": True}},
    )
    config["training"]["actor_init_dir"] = str(component)
    assert build_rlinf_config(config, **build)["training"]["actor_init_digest"] == artifact["digest"]
    words.write_text("prefix = 'RIGHT '\n")
    if source == "bundled":
        write_checkpoint_prompt_resource(checkpoint, entry)
    load_prompt_module.cache_clear()
    assert load_prompt_module(str(selected)).format_user_text("turn") == "RIGHT turn"
    with pytest.raises(ValueError, match="frozen Stage1 identity differs"):
        build_rlinf_config(config, **build)
    del config["training"]["actor_init_dir"]
    changed = build_rlinf_config(config, **build)["contract"]
    assert changed["feature"]["prompt_resource_sha256"] != original["feature"]["prompt_resource_sha256"]
    assert {**changed["feature"], "prompt_resource_sha256": original["feature"]["prompt_resource_sha256"]} == original["feature"]

    (tmp_path / "complete").write_text("three-worker-rlt-v2\n")
    torch.save({"contract": contract_digest(original), "contract_payload": original}, tmp_path / "runner.pt")
    with pytest.raises(ValueError, match="assets/actions/algorithm must match"):
        resume_contracts(changed, {"resume_dir": str(tmp_path), "resume_allow_schedule_change": True})


@pytest.mark.parametrize("allow_schedule_change", [False, True])
def test_resume_rejects_v4_feature_with_valid_snapshot_digest(tmp_path, allow_schedule_change):
    from enactive.training.rl.rlinf.rlt_config import resume_contracts

    current = build_rlinf_config(_config(tmp_path), config_path=tmp_path / "run.yaml",
                                 rlinf_root=Path("third_party/RLinf"), evaluate=False)["contract"]
    previous_feature = dict(current["feature"], version=4)
    previous_feature.pop("prompt_resource_sha256")
    previous = {**current, "feature": previous_feature}
    (tmp_path / "complete").write_text("three-worker-rlt-v2\n")
    torch.save({"contract": contract_digest(previous), "contract_payload": previous}, tmp_path / "runner.pt")
    with pytest.raises(ValueError, match="Contract differs|assets/actions/algorithm must match"):
        resume_contracts(current, {"resume_dir": str(tmp_path), "resume_allow_schedule_change": allow_schedule_change})


@pytest.mark.parametrize("source", ["environment", "tokenizer"])
def test_rlt_feature_identity_tracks_shared_prompt_resolution_without_model_declaration(tmp_path, monkeypatch, source):
    from enactive.training.rl.common.rlt_assets import feature_identity

    checkpoint = Path(_config(tmp_path)["model"]["model_path"])
    model_config = checkpoint / "config.json"
    config = json.loads(model_config.read_text())
    config.pop("prompt_path")
    model_config.write_text(json.dumps(config))
    recipe = checkpoint / "prompt.py"
    monkeypatch.delenv("ENACTIVE_SIM_PROMPT_PATH", raising=False)
    if source == "environment":
        monkeypatch.setenv("ENACTIVE_SIM_PROMPT_PATH", str(recipe))
    else:
        (checkpoint / "action_tokenizer_config.json").write_text(json.dumps({"prompt_recipe": "prompt.py"}))
    before = feature_identity(checkpoint, compute_precision="bf16", parameter_precision="bf16")
    recipe.write_text("MESSAGE_FORMAT = 'changed'\n")
    after = feature_identity(checkpoint, compute_precision="bf16", parameter_precision="bf16")
    assert before["files"] == after["files"]
    assert before["prompt_recipe_sha256"] != after["prompt_recipe_sha256"]
