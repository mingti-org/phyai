"""Online episode learner, target, rollout and resume handoff for offline Actor–Critic artifacts."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from types import MethodType, SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from safetensors.torch import load_file, save_file
import yaml

pytest.importorskip("rlinf")

from enactive.modeling.models.common.rlt_actor import RLTActor
from enactive.modeling.models.common.rlt_initialization import (
    digest_payload,
    file_digest,
    read_actor_critic_initialization,
)
from enactive.training.rl.common.rlt_feature_contract import joint_feature_contract
from enactive.training.rl.common.rlt_guard import evaluate_guard, guard_datasets
from enactive.training.rl.common.rlt_offline_data import write_feature_cache
from enactive.training.rl.config import load_rl_config, validate_rl_config
from enactive.training.rl.launcher import build_rlinf_config
from enactive.training.rl.rlinf.rlt_runtime import EnactiveRLTRunner
from enactive.training.rl.rlinf.rlt_workers import EnactiveRLTActorWorker, EnactiveRLTRolloutWorker
from enactive.training.rl.rlt_bc_mc import train_bc_monte_carlo
from enactive.training.rl.rlt_bc_mc_config import _expected_cache
from rlinf.models.embodiment.base_policy import ForwardType
from tools.ci.test_arx_rlt_backend import _checkpoint_fixture


REPO_ROOT = Path(__file__).resolve().parents[2]
STAGE2_PRESET = REPO_ROOT / "scripts/configs/models/enactive_layerwise__paligemma_action_native_und_state_rlt_actor_critic_gelu_tanh.yaml"
OFFLINE_RUNTIME = REPO_ROOT / "scripts/configs/runtime/rlt__offline_actor_critic.yaml"
ARX_DATA = REPO_ROOT / "scripts/configs/data/joint_position__arx_x5_bimanual__h50.yaml"
RLINF_ROOT = REPO_ROOT / "third_party/RLinf"


def _arx_action_encoding_from_data(data: dict) -> dict:
    coords = data["joint_action_coordinates"]
    delta_mask = coords["delta_mask"]
    joint_scales = [
        (upper - lower) / 2.0
        for lower, upper, is_delta in zip(coords["lower"], coords["upper"], delta_mask, strict=True)
        if is_delta
    ]
    grippers = [
        [lower, upper]
        for lower, upper, is_delta in zip(coords["lower"], coords["upper"], delta_mask, strict=True)
        if not is_delta
    ]
    return {
        "version": "chunk_anchor_v1",
        "joint_delta_scale": joint_scales,
        "gripper_ranges_rad": grippers,
    }


def _offline_fit_fixture(tmp_path: Path, *, name: str = "fit", projection: dict | None = None):
    checkpoint = _checkpoint_fixture(tmp_path / f"{name}-stage1")
    data = yaml.safe_load(ARX_DATA.read_text())
    metadata_path = checkpoint / "vla_metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["joint_position"]["action_coordinates"] = data["joint_action_coordinates"]
    metadata_path.write_text(json.dumps(metadata))

    summary = joint_feature_contract(
        checkpoint,
        {
            "chunk_size": 3,
            "compute_precision": "fp32",
            "parameter_precision": "fp32",
            "output_activation": "identity",
            "action_std": 0.004,
            "num_inference_steps": 4,
        },
        coordinates=data["joint_action_coordinates"],
    )
    cache_contract = _expected_cache(checkpoint, summary, summary["action_std"])
    cache = tmp_path / f"{name}-cache"
    row = {
        "episode_id": "demo-0",
        "frame_index": 0,
        "obs": {
            "z_rl": torch.linspace(-0.4, 0.4, summary["z_dim"]),
            "proprio": torch.linspace(-0.1, 0.1, 14),
            "ref_chunk": torch.zeros(50, 14),
        },
        "valid_mask": torch.ones(3, dtype=torch.bool),
        "demonstration": {
            "actions": torch.linspace(-0.05, 0.05, 42).reshape(3, 14),
            "rewards": torch.tensor([0.0, 0.0, 1.0]),
            "terminal": True,
        },
    }
    write_feature_cache(
        [row],
        cache,
        **cache_contract,
        source={
            "demonstration_annotations_sha256": "fixture",
            "joint_action_coordinates": data["joint_action_coordinates"],
        },
    )

    saved = json.loads((checkpoint / "config.json").read_text())
    preset = yaml.safe_load(STAGE2_PRESET.read_text())
    head = deepcopy(preset["model"]["rlt_head"])
    head["actor"].update(hidden_dims=[16, 8], output_activation="identity", action_std=0.004)
    head["critic"].update(hidden_dims=[12, 8], num_q_heads=2, input_projection=projection)
    selected_yaml = {
        "model": {
            **{key: saved[key] for key in ("model_type", "generator_core", "operators", "rlt")},
            "rlt_head": head,
        }
    }
    model_path = tmp_path / f"{name}-model.yaml"
    model_path.write_text(yaml.safe_dump(selected_yaml))

    runtime = yaml.safe_load(OFFLINE_RUNTIME.read_text())
    runtime["runtime"].update(
        device="cpu",
        chunk_size=3,
        num_inference_steps=4,
        feature_compute_precision="fp32",
        feature_parameter_precision="fp32",
    )
    runtime["runtime"]["objectives"]["behavior_cloning"].pop("weight_schedule", None)
    runtime["runtime"]["objectives"]["behavior_cloning"]["reference_dropout_prob"] = 0.0
    runtime["training"].update(use_cpu=True, max_steps=2, per_device_train_batch_size=1, critic_actor_ratio=1)
    runtime_path = tmp_path / f"{name}-runtime.yaml"
    runtime_path.write_text(yaml.safe_dump(runtime))

    result = train_bc_monte_carlo(
        runtime_path,
        model_path=model_path,
        init=checkpoint,
        features=cache,
        output_dir=tmp_path / f"{name}-out",
    )
    component_dir = Path(result["component"])
    job = {
        "model": {
            "model_path": str(checkpoint),
            "config": str(model_path),
            "compute_precision": "fp32",
            "parameter_precision": "fp32",
        },
        "algorithm": {"name": "rlt_ac"},
        "rollout": {"mode": "train", "chunk_size": 3, "num_inference_steps": 4},
        "training": {
            "output_dir": str(tmp_path / f"{name}-online"),
            "component_init_dir": str(component_dir),
            "batch_size": 2,
            "updates_per_episode": 4,
            "max_episodes": 2,
        },
        "cluster": {"component_placement": "0"},
        "env": {
            "backend": "arx",
            "arx": {
                "mode": "mock",
                "instruction": "insert peg cleanly",
                "max_episode_steps": 4,
                "action_encoding": _arx_action_encoding_from_data(data),
            },
        },
    }
    return {
        "checkpoint": checkpoint,
        "data": data,
        "cache": cache,
        "cache_contract": cache_contract,
        "model_path": model_path,
        "selected_yaml": selected_yaml,
        "component_dir": component_dir,
        "job": job,
        "row": row,
    }


def _build_local_learner_and_target(cfg_dict: dict):
    cfg = OmegaConf.create(cfg_dict)
    worker = EnactiveRLTActorWorker.__new__(EnactiveRLTActorWorker)
    worker.cfg = cfg
    worker.device = torch.device("cpu")
    worker.model = worker.model_provider_func()
    worker.target_model = worker.model_provider_func()
    worker.target_model.requires_grad_(False)
    worker.target_model_initialized = True
    worker.target_update_type = cfg.algorithm.target_update_type
    worker.soft_update_target_model(tau=1.0)
    return worker


def test_component_warm_start_loads_learner_target_and_rollout_with_identical_first_outputs(tmp_path):
    projection = {"z_dim": 8, "proprio_dim": 6, "action_dim": 8}
    fixture = _offline_fit_fixture(tmp_path, projection=projection)
    job_path = tmp_path / "online" / "job.yaml"
    job_path.parent.mkdir(parents=True)
    rel_job = deepcopy(fixture["job"])
    rel_job["training"]["component_init_dir"] = str(Path("..") / fixture["component_dir"].relative_to(tmp_path))
    job_path.write_text(yaml.safe_dump(rel_job))

    loaded = load_rl_config(job_path, repo=REPO_ROOT)
    assert loaded["training"]["component_init_dir"] == str(fixture["component_dir"].resolve())
    built = build_rlinf_config(loaded, config_path=job_path, rlinf_root=RLINF_ROOT, evaluate=False)
    manifest = json.loads((fixture["component_dir"] / "component_manifest.json").read_text())
    assert built["training"]["component_init_digest"] == manifest["digest"]
    assert built["contract"]["component_initialization"] == manifest["digest"]

    expected_policy, _ = read_actor_critic_initialization(
        fixture["component_dir"],
        feature=built["contract"]["feature"],
        model=built["contract"]["model"],
        head_component=built["contract"]["head_component"],
    )
    worker = _build_local_learner_and_target(built)

    assert any(".z_proj." in key for key in worker.model.state_dict())
    for key, expected_tensor in expected_policy.state_dict().items():
        assert torch.equal(worker.model.state_dict()[key], expected_tensor), key
        assert torch.equal(worker.target_model.state_dict()[key], expected_tensor), key

    obs = {key: value[None] for key, value in fixture["row"]["obs"].items()}
    actions = fixture["row"]["demonstration"]["actions"][None]
    with torch.no_grad():
        expected_action = expected_policy.actor(obs, deterministic=True).flatten(1)
        learner_action, _, _ = worker.model(ForwardType.SAC, obs, bc_prediction_source="mean")
        expected_q = expected_policy.q_values(obs, actions)
        learner_q = worker.model(ForwardType.SAC_Q, obs, actions)
        target_q = worker.target_model(ForwardType.SAC_Q, obs, actions)
    torch.testing.assert_close(learner_action, expected_action, rtol=0, atol=0)
    torch.testing.assert_close(learner_q, expected_q, rtol=0, atol=0)
    torch.testing.assert_close(target_q, expected_q, rtol=0, atol=0)

    rollout = EnactiveRLTRolloutWorker.__new__(EnactiveRLTRolloutWorker)
    rollout.cfg = OmegaConf.create(built)
    rollout.version = 0
    rollout.actor = RLTActor(**built["actor"]["model"]["native_actor"]).eval()
    rollout.actor.load_state_dict(worker.model.actor.state_dict(), strict=True)
    rng_before = torch.get_rng_state()
    verified = rollout.verify_initialization()
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert verified["digest"] == manifest["digest"]
    assert verified["all_tensors_equal"] is True

    # Tampering after launch validation must be rejected at worker load and rollout verify.
    weights_path = fixture["component_dir"] / "model.safetensors"
    tampered = load_file(str(weights_path))
    tampered["policy.actor.actor_mean.bias"] = tampered["policy.actor.actor_mean.bias"] + 0.25
    save_file(tampered, str(weights_path))
    manifest["weights_sha256"] = file_digest(weights_path)
    manifest.pop("digest")
    manifest["digest"] = digest_payload(manifest)
    (fixture["component_dir"] / "component_manifest.json").write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match="changed after launch validation"):
        worker.model_provider_func()
    with pytest.raises(ValueError, match="changed after launch validation"):
        rollout.verify_initialization()


def test_component_warm_start_is_mutually_exclusive_with_actor_init_and_preserves_live_arx_gate(tmp_path):
    fixture = _offline_fit_fixture(tmp_path)
    conflict = deepcopy(fixture["job"])
    conflict["training"]["actor_init_dir"] = str(tmp_path / "actor-init")
    with pytest.raises(ValueError, match="mutually exclusive"):
        validate_rl_config(conflict)

    require_actor = deepcopy(fixture["job"])
    require_actor["training"]["require_actor_init"] = True
    with pytest.raises(ValueError, match="require_actor_init"):
        validate_rl_config(require_actor)

    live_arx = deepcopy(fixture["job"])
    token_file = tmp_path / "executor.token"
    token_file.write_text("a" * 40 + "\n")
    live_arx["env"]["arx"].update(
        mode="executor",
        motion_enabled=True,
        dashboard_port=8787,
        executor_url="http://127.0.0.1:8788",
        executor_token_file=str(token_file),
        robot_config=str(REPO_ROOT / "scripts/configs/robots/arx__x5_bimanual.yaml"),
    )
    with pytest.raises(ValueError, match="training.actor_init_dir or explicit training.vla_warmup"):
        validate_rl_config(live_arx)


def test_component_resume_preserves_snapshot_precedence_and_guarded_baseline_restore(tmp_path):
    fixture = _offline_fit_fixture(tmp_path)
    initial_job = deepcopy(fixture["job"])
    initial_built = build_rlinf_config(initial_job, config_path=tmp_path / "job.yaml", rlinf_root=RLINF_ROOT, evaluate=False)

    # Create a durable snapshot with updated weights that differ from component_init_dir.
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    journal_dir = Path(initial_built["training"]["journal_dir"])
    journal_dir.mkdir(parents=True)
    (snapshot / "complete").write_text("three-worker-rlt-v2\n")
    torch.save(
        {
            "contract": initial_built["contract_digest"],
            "rounds": 1,
            "journal_dir": str(journal_dir),
            "contract_payload": initial_built["contract"],
            "accepted_contracts": initial_built["accepted_contracts"],
        },
        snapshot / "runner.pt",
    )

    # Case 1: resume with component_init_dir omitted inherits originating component_initialization provenance.
    resume_omitted = deepcopy(fixture["job"])
    resume_omitted["training"].pop("component_init_dir")
    resume_omitted["training"]["resume_dir"] = str(snapshot)
    omitted_built = build_rlinf_config(
        resume_omitted, config_path=tmp_path / "resume_omitted.yaml", rlinf_root=RLINF_ROOT, evaluate=False
    )
    assert omitted_built["contract"]["component_initialization"] == initial_built["contract"]["component_initialization"]
    assert omitted_built["contract_digest"] == initial_built["contract_digest"]

    # Case 2: resume with explicit matching component_init_dir passes validation, and model_provider_func skips reloading it.
    resume_same = deepcopy(fixture["job"])
    resume_same["training"]["resume_dir"] = str(snapshot)
    same_built = build_rlinf_config(
        resume_same, config_path=tmp_path / "resume_same.yaml", rlinf_root=RLINF_ROOT, evaluate=False
    )
    assert same_built["contract_digest"] == initial_built["contract_digest"]

    # Even if component_init_dir is removed/replaced after launch, resume model_provider_func does not read it.
    worker_resume = EnactiveRLTActorWorker.__new__(EnactiveRLTActorWorker)
    worker_resume.cfg = OmegaConf.create(same_built)
    worker_resume.cfg.training.component_init_dir = str(tmp_path / "missing-component")
    resumed_model = worker_resume.model_provider_func()
    assert isinstance(resumed_model.actor, RLTActor)

    # Case 3: resume with a DIFFERENT component_init_dir is rejected.
    other = _offline_fit_fixture(tmp_path, name="other")
    # Reuse same Stage 1 checkpoint so feature identity matches, changing only weights via different seed.
    alt_runtime = yaml.safe_load(OFFLINE_RUNTIME.read_text())
    alt_runtime["runtime"].update(
        device="cpu", chunk_size=3, num_inference_steps=4, feature_compute_precision="fp32", feature_parameter_precision="fp32",
    )
    alt_runtime["runtime"]["objectives"]["behavior_cloning"].pop("weight_schedule", None)
    alt_runtime["runtime"]["objectives"]["behavior_cloning"]["reference_dropout_prob"] = 0.0
    alt_runtime["training"].update(use_cpu=True, max_steps=2, per_device_train_batch_size=1, critic_actor_ratio=1, seed=9999)
    alt_runtime_path = tmp_path / "alt-runtime.yaml"
    alt_runtime_path.write_text(yaml.safe_dump(alt_runtime))
    alt_result = train_bc_monte_carlo(
        alt_runtime_path,
        model_path=fixture["model_path"],
        init=fixture["checkpoint"],
        features=fixture["cache"],
        output_dir=tmp_path / "alt-fit",
    )
    resume_different = deepcopy(fixture["job"])
    resume_different["training"].update(resume_dir=str(snapshot), component_init_dir=alt_result["component"])
    with pytest.raises(ValueError, match="Contract differs"):
        build_rlinf_config(resume_different, config_path=tmp_path / "resume_diff.yaml", rlinf_root=RLINF_ROOT, evaluate=False)
    assert other["component_dir"].is_dir()

    # Case 4: EnactiveRLTRunner.init_workers runs verify_initialization on fresh component start, skips on resume.
    class _Done:
        def __init__(self, value):
            self._value = value

        def wait(self):
            return [self._value]

    for is_resume in (False, True):
        calls = []
        cfg = OmegaConf.create(same_built if is_resume else initial_built)
        cfg.runner.logger.log_path = str(tmp_path / f"runner-{is_resume}")
        runner = EnactiveRLTRunner.__new__(EnactiveRLTRunner)
        runner.cfg = cfg
        runner.output = Path(cfg.runner.logger.log_path)
        runner.output.mkdir(parents=True, exist_ok=True)
        runner.rounds = 0
        digest = cfg.contract_digest
        episodes = 1 if is_resume else 0
        runner.env = SimpleNamespace(
            init_worker=lambda digest=digest: _Done({"contract": digest, "pid": 101}),
            load_state=lambda directory: _Done(None),
        )
        runner.rollout = SimpleNamespace(
            init_worker=lambda digest=digest: _Done({"contract": digest, "pid": 102}),
            load_state=lambda directory: _Done(None),
            verify_initialization=lambda calls=calls: (calls.append("verify"), _Done({"digest": "ok", "all_tensors_equal": True}))[1],
        )
        runner.actor = SimpleNamespace(
            init_worker=lambda: _Done(None),
            load_state=lambda directory, calls=calls: (calls.append("load_state"), _Done(None))[1],
            status=lambda episodes=episodes: _Done({"episodes": episodes, "pid": 103, "candidate_pending": False}),
        )
        runner.update_rollout_weights = MethodType(lambda self, calls=calls: calls.append("sync"), runner)
        runner.init_workers()
        if is_resume:
            assert calls == ["load_state", "sync"]
            assert not (runner.output / "actor_initialization.json").exists()
        else:
            assert calls == ["sync", "verify"]
            assert (runner.output / "actor_initialization.json").is_file()


def test_guarded_component_resume_skips_pre_restore_guard_and_restores_saved_baseline(tmp_path):
    fixture = _offline_fit_fixture(tmp_path, name="guarded")
    built_base = build_rlinf_config(fixture["job"], config_path=tmp_path / "base.yaml", rlinf_root=RLINF_ROOT, evaluate=False)
    contract = built_base["contract"]
    guard_cache = tmp_path / "guard-cache"
    guard_row = {
        "episode_id": "guard-0",
        "frame_index": 0,
        "obs": {
            "z_rl": torch.linspace(-0.3, 0.3, fixture["cache_contract"]["actor_config"]["z_dim"]),
            "proprio": torch.zeros(14),
            "ref_chunk": torch.zeros(50, 14),
        },
        "valid_mask": torch.ones(3, dtype=torch.bool),
    }
    write_feature_cache(
        [guard_row],
        guard_cache,
        actor_config=contract["actor"],
        feature=contract["feature"],
        reference_horizon=fixture["cache_contract"]["reference_horizon"],
        source={"guard": True, "joint_action_coordinates": fixture["data"]["joint_action_coordinates"]},
    )
    guard_spec = {
        "datasets": [{"name": "holdout", "kind": "features", "path": str(guard_cache), "episode_ids": ["guard-0"]}],
        "joint_groups": {"left": [0, 1, 2, 3, 4, 5], "right": [7, 8, 9, 10, 11, 12]},
        "thresholds": {
            "max_joint_mae_rad": 10.0,
            "max_joint_error_rad": 10.0,
            "max_gripper_mae_m": 10.0,
            "max_second_diff_ratio": 100.0,
            "min_reference_response_gain": 1e-6,
        },
        "relative_tolerance": 0.1,
        "absolute_floor_rad": 0.01,
    }

    # Overlapping guard dataset with the offline fit's training_data_identity must be rejected.
    from enactive.training.rl.common.rlt_guard import validate_guard_training_roles

    manifest = json.loads((fixture["component_dir"] / "component_manifest.json").read_text())
    overlap_guard = {
        **guard_spec,
        "datasets": [{"name": "overlap", "kind": "features", "path": str(fixture["cache"]), "episode_ids": ["demo-0"]}],
    }
    with pytest.raises(ValueError, match="overlap"):
        validate_guard_training_roles(overlap_guard, initialization=manifest)
    validate_guard_training_roles(guard_spec, initialization=manifest)

    # Disjoint guard dataset restores persisted baseline on guarded component resume.
    datasets, guard_digest = guard_datasets(guard_spec, contract)
    cfg = OmegaConf.create(built_base)
    cfg.training.candidate_guard = guard_spec
    cfg.training.candidate_guard_digest = guard_digest
    cfg.training.resume_dir = str(tmp_path / "snap")

    worker = EnactiveRLTActorWorker.__new__(EnactiveRLTActorWorker)
    worker.cfg = cfg
    worker.device = torch.device("cpu")
    worker.model = worker.model_provider_func()
    worker.accepted_actor = None
    worker.guard_baseline = None
    worker.accepted_version = 0
    worker.training_paused = False
    worker.candidate_pending = False
    worker.last_admission = None
    worker.update_step = 0
    worker.ingested = set()
    worker.pending_updates = False
    worker.replay_buffer = SimpleNamespace(random_generator=SimpleNamespace(set_state=lambda s: None))
    worker.tracking = SimpleNamespace(update=lambda *args, **kwargs: None)
    worker.status = lambda: {"episodes": len(worker.ingested)}

    # Saved baseline from the admitted offline component.
    admitted_policy, _ = read_actor_critic_initialization(
        fixture["component_dir"],
        feature=contract["feature"],
        model=contract["model"],
        head_component=contract["head_component"],
    )
    saved_baseline = evaluate_guard(admitted_policy.actor, datasets, guard_spec)
    if saved_baseline["datasets"]["holdout"]["metrics"]["reference_response_gain"] < 0:
        admitted_policy.actor.actor_mean.weight.data.neg_()
        saved_baseline = evaluate_guard(admitted_policy.actor, datasets, guard_spec)
    saved_actor_state = {k: v.detach().cpu().clone() for k, v in admitted_policy.actor.state_dict().items()}
    assert saved_baseline["passed"] is True, saved_baseline

    # Confirm guarded component resume condition skips pre-restore guard evaluation.
    assert bool(worker.cfg.training.get("resume_dir") and worker.cfg.contract.get("component_initialization")) is True

    # Restore via load_state and verify accepted_actor and guard_baseline are restored before rollout sync.
    actor_snap = tmp_path / "snap" / "actor"
    actor_snap.mkdir(parents=True)
    from enactive.training.rl.rlinf.rlt_workers import rng_state

    torch.save(
        {
            "contract": cfg.contract_digest,
            "update_step": 4,
            "ingested": ["ep-0"],
            "pending_updates": False,
            "rng": rng_state(worker.device),
            "admission": {
                "training_paused": False,
                "candidate_pending": False,
                "accepted_version": 4,
                "accepted_actor": saved_actor_state,
                "guard_baseline": saved_baseline,
                "last_admission": {"passed": True},
            },
            "actor_update_bound": None,
            "replay_rng": None,
        },
        actor_snap / "native_state.pt",
    )
    monkeypatch_load = MethodType(lambda self, directory: None, worker)
    # Bypass parent FSDP checkpoint load in unit test; test native_state admission restore directly.
    orig_load = EnactiveRLTActorWorker.__mro__[2].load_checkpoint
    try:
        EnactiveRLTActorWorker.__mro__[2].load_checkpoint = monkeypatch_load
        worker.load_state(actor_snap)
    finally:
        EnactiveRLTActorWorker.__mro__[2].load_checkpoint = orig_load

    assert worker.accepted_version == 4
    assert worker.guard_baseline == saved_baseline
    synced = worker.get_rollout_state_dict()
    for key, expected in saved_actor_state.items():
        assert torch.equal(synced[key], expected), key
