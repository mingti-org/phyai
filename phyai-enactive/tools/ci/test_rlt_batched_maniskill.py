"""Native batched RLT boundaries, with real policies/replay and no simulator."""

from copy import deepcopy
from datetime import timedelta
import json
from pathlib import Path
import re
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

pytest.importorskip("rlinf")
from rlinf.algorithms.rlt.rollout import predict_rlt_actions
from rlinf.algorithms.rlt.route import build_rlt_route
from rlinf.data.schema.embodied_types import Trajectory
from rlinf.data.storage.replay.buffer import TrajectoryReplayBuffer
from rlinf.workers.actor.fsdp_rlt_ac_policy_worker import RLTACFSDPPolicy
from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker
from enactive.training.rl.rlinf.rlt_batched_runtime import BatchedRLTActorWorker, BatchedRLTRolloutWorker
from tools.ci.pi05_maniskill_stage2_parity import make_pair, run, synthetic_batch, worker


@pytest.fixture
def cfg(monkeypatch):
    from hydra import compose, initialize_config_dir

    root = Path(__file__).resolve().parents[2] / "third_party/RLinf/examples/embodiment"
    monkeypatch.setenv("EMBODIED_PATH", str(root))
    with initialize_config_dir(config_dir=str(root / "config"), version_base="1.1"):
        value = compose(
            config_name="maniskill_rlt_stage2_ac_mlp",
            overrides=["env.train.rlt_policy_switch.expert_takeover.enable=false", "rollout.expert_model=null"],
        )
    value = OmegaConf.create(OmegaConf.to_container(value, resolve=True))
    value.actor.model.z_dim = value.rollout.model.z_dim = 8
    value.actor.global_batch_size, value.actor.micro_batch_size = 8, 4
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield value
    torch.set_num_threads(previous)


def test_actual_native_update_gradients_adam_target_and_rng(cfg):
    report, _ = run(cfg, updates=cfg.algorithm.critic_actor_ratio + 1)
    assert report["passed"]


def _compare_native_fsdp_groups(rank, cfg, rendezvous):
    from rlinf.hybrid_engines.fsdp.utils import get_fsdp_wrap_policy, get_sharding_strategy
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    from enactive.training.rl.policies.rlt_batched import register_batched_rlt_models

    torch.set_num_threads(1)
    register_batched_rlt_models()
    native, batched = make_pair(cfg)
    actor = [param.detach().flatten() for name, param in native.named_parameters() if not name.startswith("q_head.")]
    critic = [param.detach().flatten() for param in native.q_head.parameters()]
    expected_groups = (torch.cat(actor), torch.cat(critic))
    fsdp_config = cfg.actor.fsdp_config
    torch.distributed.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=60),
    )
    try:
        for policy, model_type in ((native, cfg.actor.model.model_type), (batched, "enactive_rlt_actor_critic")):
            wrapped = FSDP(
                policy, device_id=torch.device("cpu"),
                auto_wrap_policy=get_fsdp_wrap_policy(
                    policy, fsdp_config, is_lora=cfg.actor.model.is_lora, model_type=model_type,
                ),
                sharding_strategy=get_sharding_strategy(fsdp_config.sharding_strategy),
                use_orig_params=fsdp_config.use_orig_params,
            )
            assert set(FSDP.fsdp_modules(wrapped)) == {wrapped, wrapped.module.q_head}, model_type
            worker = object.__new__(RLTACFSDPPolicy)
            optimizers = worker.build_optimizers(
                wrapped, cfg.actor.optim, {"critic": ["encoders", "encoder", "q_head", "state_proj"]},
                {"critic": cfg.actor.critic_optim},
            )
            for optimizer, expected in zip(optimizers, expected_groups, strict=True):
                (group,) = optimizer.param_groups
                (flat,) = group["params"]
                torch.testing.assert_close(flat, expected, rtol=0, atol=0)
    finally:
        torch.distributed.destroy_process_group()


def test_native_fsdp_auto_wrap_and_optimizer_groups(cfg, tmp_path):
    torch.multiprocessing.spawn(_compare_native_fsdp_groups, args=(cfg, (tmp_path / "gloo").as_uri()), nprocs=2)


@pytest.mark.parametrize("damage", ["short_reward", "partial_mask", "short_action", "terminal_shape"])
def test_dense_mask_never_silently_reinterprets_partial_receipts(cfg, damage):
    _, model = make_pair(cfg)
    batch = synthetic_batch(cfg)
    obj = worker(cfg, model, batch, enactive=True)
    if damage == "short_reward":
        batch["rewards"] = batch["rewards"][:, :-1]
    elif damage == "partial_mask":
        batch["forward_inputs"]["valid_mask"] = torch.ones_like(batch["rewards"], dtype=torch.bool)
        batch["forward_inputs"]["valid_mask"][0, -1] = False
    elif damage == "short_action":
        batch["actions"] = batch["actions"][:, :-1]
    else:
        batch["dones"] = batch["dones"][:, -1:]
    with pytest.raises(ValueError, match="dense|prefix"):
        obj.forward_critic(batch)


def test_64_routes_gate_actor_but_admit_critical_reference_and_final_observations(cfg):
    _, policy = make_pair(cfg)
    batch = synthetic_batch(cfg, 64)
    obs = batch["curr_obs"]
    final = batch["next_obs"]
    feature = SimpleNamespace(extract_rlt_obs=lambda value: value)
    critical = torch.arange(64) % 2 == 0
    route = build_rlt_route(cfg)
    for version in (29999, 30000):
        torch.manual_seed(81)
        actions, result = predict_rlt_actions(
            policy_model=policy,
            feature_model=feature,
            rlt_route=route,
            env_obs=obs,
            final_obs=final,
            mode="train",
            version=version,
            rlt_switch_flags=critical,
        )
        inputs = result["forward_inputs"]
        assert torch.equal(inputs["record_transition"].flatten(), critical)
        assert torch.equal(inputs["actor_switch"].flatten(), critical & (version >= 30000))
        for key in obs:
            assert torch.equal(inputs["rlt_transition_" + key], final[key])
        if version < 30000:
            assert torch.equal(actions, obs["ref_chunk"])
        else:
            assert torch.equal(actions[~critical], obs["ref_chunk"][~critical])
            assert not torch.equal(actions[critical], obs["ref_chunk"][critical])


def test_original_critical_transition_replay_counts_chunks_and_stops_done_rows(cfg):
    batch = synthetic_batch(cfg, 64)
    trajectory = Trajectory(max_episode_length=2, model_weights_id="fixture-version-29999")
    trajectory.actions = torch.stack([batch["actions"]] * 2)
    trajectory.rewards = torch.zeros(2, 64, 10)
    # Native builder carries initial empty done slot, then action-aligned dones.
    trajectory.dones = torch.zeros(3, 64, 10, dtype=torch.bool)
    trajectory.dones[1:, ::4, -1] = True
    trajectory.terminations = trajectory.dones.clone()
    trajectory.truncations = torch.zeros_like(trajectory.dones)
    trajectory.curr_obs = {key: torch.stack([value, value + 1]) for key, value in batch["curr_obs"].items()}
    trajectory.next_obs = {key: value + 0.5 for key, value in trajectory.curr_obs.items()}
    trajectory.forward_inputs = {"record_transition": (torch.arange(64) % 2 == 0)[None, :, None].expand(2, -1, -1)}
    replay = TrajectoryReplayBuffer(seed=1, enable_cache=True, cache_size=200, sample_window_size=200)
    obj = object.__new__(BatchedRLTActorWorker)
    obj.cfg, obj.replay_buffer = cfg, replay
    try:
        rows, complete = obj._transition_replay_trajectories(trajectory)
        assert len(rows) == 48 and complete == 16
        replay.add_trajectories(rows)
        actual = replay.sample(8)
        _, policy = make_pair(cfg)
        context = worker(cfg, policy, actual, enactive=True)
        assert context._dense_batch(actual)["forward_inputs"]["valid_mask"].all()
        assert torch.isfinite(context.forward_critic(actual)[0])
    finally:
        replay.close()


def test_native_collection_schedule_and_update_owners_are_inherited():
    assert BatchedRLTActorWorker.recv_rollout_trajectories is RLTACFSDPPolicy.recv_rollout_trajectories
    assert BatchedRLTActorWorker.update_one_epoch is RLTACFSDPPolicy.update_one_epoch
    assert BatchedRLTActorWorker._rlt_updates_to_run is RLTACFSDPPolicy._rlt_updates_to_run
    assert BatchedRLTRolloutWorker.generate is MultiStepRolloutWorker.generate


def public_config(tmp_path, cfg):
    from tools.ci.test_rlt_resume import _config

    feature = Path(_config(tmp_path)["model"]["model_path"])
    manifest = json.loads((feature / "checkpoint_manifest.json").read_text())
    manifest["runtime"].update(action_horizon=10, valid_action_dim=8, trajectory_representation="step_delta")
    (feature / "checkpoint_manifest.json").write_text(json.dumps(manifest))
    checkpoint = json.loads((feature / "config.json").read_text())
    checkpoint["use_absolute_trajectory"] = False
    checkpoint["dit_config"]["generator_cfg"].update(action_dim=8, action_horizon=10, use_absolute_trajectory=False)
    (feature / "config.json").write_text(json.dumps(checkpoint))
    (feature / "vla_metadata.json").write_text("{}")
    value = OmegaConf.to_container(cfg, resolve=True)
    value["env"]["backend"] = "maniskill"
    value["algorithm"]["name"] = "rlt_ac"
    value["model"] = {"model_path": str(feature), "compute_precision": "fp32", "parameter_precision": "fp32"}
    value["rollout"]["rlt_feature_model"].pop("model_path")
    return value


def test_public_build_preserves_native_recipe_except_registered_models(tmp_path, cfg):
    from enactive.training.rl.launcher import build_rlinf_config

    config = public_config(tmp_path, cfg)
    original = deepcopy(config)
    result = build_rlinf_config(
        config, config_path=tmp_path / "run.yaml", rlinf_root=Path("third_party/RLinf"), evaluate=False
    )
    assert config == original
    for key in ("algorithm", "env", "cluster", "weight_syncer", "runner"):
        assert result[key] == original[key]
    for section in ("actor", "rollout"):
        for key, value in original[section].items():
            if key not in {"model", "rlt_feature_model"}:
                assert result[section][key] == value
    assert result["env"]["train"]["total_num_envs"] == 64
    assert result["actor"]["model"]["model_type"] == "enactive_rlt_actor_critic"
    assert result["contract"]["execution"] == "native_batched"
    assert result["contract"]["native_recipe"]["actor"] == original["actor"]
    assert result["rollout"]["rlt_feature_model"]["model_path"] == original["model"]["model_path"]
    assert "model_path" not in result["contract"]["native_recipe"]["rollout"]["rlt_feature_model"]


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("unequal_chunks", r"num_action_chunks and ref_num_action_chunks"),
        ("missing_actor_weights", r"runner\.ckpt_path"),
        ("second_feature_path", r"Remove rollout\.rlt_feature_model\.model_path"),
    ],
)
def test_public_preflight_rejects_invalid_worker_inputs(tmp_path, cfg, problem, message, capsys):
    from cli.app import run

    config = public_config(tmp_path, cfg)
    if problem == "unequal_chunks":
        config["actor"]["model"]["ref_num_action_chunks"] = 5
        config["rollout"]["model"]["ref_num_action_chunks"] = 5
    elif problem == "missing_actor_weights":
        config["runner"]["ckpt_path"] = str(tmp_path / "missing.pt")
    else:
        config["rollout"]["rlt_feature_model"]["model_path"] = str(tmp_path / "ignored")
    config_path = tmp_path / "input.yaml"
    OmegaConf.save(OmegaConf.create(config), config_path)
    generated = tmp_path / "generated"
    for command in (
        ["validate", str(config_path)],
        ["plan", str(config_path), "--generated-dir", str(generated)],
    ):
        assert run(["rl", *command]) != 0
        assert re.search(message, capsys.readouterr().err)
    assert not generated.exists()


def test_explicit_feature_compute_reaches_runtime_and_checkpoint_identity(tmp_path, cfg):
    from enactive.training.rl.launcher import build_rlinf_config
    from enactive.training.rl.rlinf.rlt_batched_checkpoint import evaluation_contract

    config = public_config(tmp_path, cfg)
    config["model"].update(
        compute_contract="checkpoint_selective_no_autocast", compute_precision="checkpoint", parameter_precision="auto"
    )
    baseline = build_rlinf_config(
        config, config_path=tmp_path / "run.yaml", rlinf_root=Path("third_party/RLinf"), evaluate=False
    )
    settings = {"float32_matmul_precision": "high", "mha_fastpath_enabled": True}
    config["model"].update(settings)
    original = deepcopy(config)
    result = build_rlinf_config(
        config, config_path=tmp_path / "run.yaml", rlinf_root=Path("third_party/RLinf"), evaluate=False
    )
    assert config == original
    for key, value in settings.items():
        assert result["rollout"]["rlt_feature_model"][key] == value
        assert result["contract"]["feature"][key] == value
        assert result["summary"][key] == value
        assert evaluation_contract(result)["feature_inference"][key] == value
        assert key not in baseline["rollout"]["rlt_feature_model"]
    assert result["contract_digest"] != baseline["contract_digest"]


def _configured_feature(tmp_path, cfg):
    from tools.ci.test_pi05_alignment_preset import _source_config
    from enactive.modeling.components.representation_tokens import normalize_rlt_config

    value = public_config(tmp_path, cfg)
    source = _source_config()
    source.apply_action_horizon_override(10)
    source.rlt = normalize_rlt_config({**source.rlt, "embed_dim": 8, "num_heads": 2})
    source.dit_config["generator_cfg"].update(action_dim=32, state_input_mode="und", use_absolute_trajectory=False)
    source.use_absolute_trajectory = False
    source.prompt_path = str(Path(value["model"]["model_path"]) / "prompt.py")
    source.save_pretrained(value["model"]["model_path"])
    return value


def test_model_preset_reaches_feature_loader_and_evaluation_binding(tmp_path, cfg):
    from enactive.training.rl.launcher import build_rlinf_config
    from enactive.training.rl.rlinf.rlt_batched_checkpoint import evaluation_contract
    from tools.ci.test_pi05_alignment_preset import PRESET

    config = _configured_feature(tmp_path, cfg)
    checkpoint = Path(config["model"]["model_path"]) / "config.json"
    before = checkpoint.read_bytes()
    config["model"]["config"] = PRESET
    result = build_rlinf_config(config, config_path=tmp_path / "run.yaml", rlinf_root=tmp_path, evaluate=False)
    selected = result["rollout"]["rlt_feature_model"]["model_config"]
    assert selected["operators"]["vision_attention"] == {
        "numerics": "packed_qkv",
        "backend": "torch_mha",
    }
    assert selected["operators"]["mot_attention"] == {"numerics": "qk_softmax_fp32", "backend": "torch_eager"}
    assert selected["rlt"]["embed_dim"] == 8
    assert selected["action_horizon"] == 10
    assert result["contract"]["feature"]["model_config"] == selected
    assert evaluation_contract(result)["feature_inference"]["model_config"] == selected
    assert isinstance(result["model"]["config"], dict)
    assert checkpoint.read_bytes() == before
    weights, _, _ = _evaluation_asset(tmp_path, result)
    config["runner"]["ckpt_path"] = str(weights)
    build_rlinf_config(config, config_path=tmp_path / "run.yaml", rlinf_root=tmp_path, evaluate=True)
    config["model"]["config"] = deepcopy(result["model"]["config"])
    config["model"]["config"]["operators"]["mot_attention"] = {
        "numerics": "scaled_dot_product",
        "backend": "torch_sdpa",
    }
    with pytest.raises(ValueError, match="contract differs"):
        build_rlinf_config(config, config_path=tmp_path / "run.yaml", rlinf_root=tmp_path, evaluate=True)


def test_feature_value_initialization_is_an_independent_bound_contract(tmp_path, cfg):
    from enactive.training.rl.launcher import build_rlinf_config
    from enactive.training.rl.rlinf.rlt_batched_checkpoint import evaluation_contract

    config = public_config(tmp_path, cfg)
    arguments = {"config_path": tmp_path / "run.yaml", "rlinf_root": tmp_path, "evaluate": False}
    baseline = build_rlinf_config(config, **arguments)
    assert "initialization" not in baseline["contract"]["feature"]
    config["model"]["initialization"] = {"version": 1, "parameter_value_precision_overrides": {"generator": "bfloat16"}}
    result = build_rlinf_config(config, **arguments)
    expected = {"version": 1, "parameter_value_precision_overrides": {"generator": "bf16"}}
    assert result["model"]["initialization"] == expected
    assert result["summary"]["initialization"] == expected
    assert result["rollout"]["rlt_feature_model"]["initialization"] == expected
    assert result["contract"]["feature"]["initialization"] == expected
    assert evaluation_contract(result)["feature_inference"]["initialization"] == expected
    assert result["contract_digest"] != baseline["contract_digest"]
    assert result["model"]["compute_precision"] == baseline["model"]["compute_precision"]
    weights, _, _ = _evaluation_asset(tmp_path, result)
    config["runner"]["ckpt_path"] = str(weights)
    build_rlinf_config(config, **{**arguments, "evaluate": True})
    config["model"]["initialization"]["parameter_value_precision_overrides"]["generator"] = "fp32"
    with pytest.raises(ValueError, match="contract differs"):
        build_rlinf_config(config, **{**arguments, "evaluate": True})


def test_relative_model_yaml_is_materialized_for_reloading_without_source_file(tmp_path, cfg):
    from enactive.training.rl.launcher import build_rlinf_config
    from enactive.training.rl.config import load_rl_config, validate_rl_config

    config = _configured_feature(tmp_path, cfg)
    directory = tmp_path / "recipe"
    directory.mkdir()
    selection = directory / "operators.yaml"
    selection.write_text(
        "model:\n  operators:\n    mot_attention: {numerics: qk_softmax_fp32, backend: torch_eager}\n",
        encoding="utf-8",
    )
    config["model"]["config"] = "operators.yaml"
    input_path = directory / "run.yaml"
    OmegaConf.save(OmegaConf.create(config), input_path)
    config = load_rl_config(input_path)
    assert config["model"]["config"] == {"model": {"operators": {
        "mot_attention": {"numerics": "qk_softmax_fp32", "backend": "torch_eager"},
    }}}
    validate_rl_config(config)
    arguments = {"config_path": input_path, "rlinf_root": tmp_path, "evaluate": False}
    first = build_rlinf_config(config, **arguments)
    effective = first["rollout"]["rlt_feature_model"]["model_config"]
    checkpoint = json.loads((Path(config["model"]["model_path"]) / "config.json").read_text())
    expected = {"numerics": "qk_softmax_fp32", "backend": "torch_eager"}
    assert effective["operators"] == {**checkpoint["operators"], "mot_attention": expected}
    selection.unlink()
    config["model"]["config"] = first["model"]["config"]
    restored = build_rlinf_config(config, **arguments)
    assert restored["contract_digest"] == first["contract_digest"]
    assert restored["rollout"]["rlt_feature_model"]["model_config"] == effective


@pytest.mark.parametrize("field", ["rlt", "visual_memory", "generator_memory", "dit_config"])
def test_identical_checkpoint_structure_can_be_asserted_as_json(tmp_path, cfg, field):
    from enactive.training.rl.rlinf.rlt_batched_config import resolve_feature_model_config

    config = _configured_feature(tmp_path, cfg)
    source = json.loads((Path(config["model"]["model_path"]) / "config.json").read_text())
    requested = deepcopy(source[field])
    if field == "rlt":
        requested.pop("input_dim")
    config["model"]["config"] = {field: json.dumps(requested)}
    restored = resolve_feature_model_config(config["model"])
    assert restored[field] == source[field]


def test_deferred_head_shorthand_and_expanded_model_are_equivalent(tmp_path, cfg):
    from enactive.modeling.components.rlt.config import normalize_rlt_head
    from enactive.training.rl.rlinf.rlt_batched_config import resolve_feature_model_config

    config = _configured_feature(tmp_path, cfg)
    path = Path(config["model"]["model_path"]) / "config.json"
    source = json.loads(path.read_text())
    source["rlt"]["sdpa_backend"] = "math"
    shorthand = {"component_type": "rlt_actor_critic", "component_version": 1}
    source["rlt_head"] = normalize_rlt_head(shorthand, rlt=source["rlt"])
    path.write_text(json.dumps(source))
    representation = {key: value for key, value in source["rlt"].items() if key not in {"sdpa_backend", "input_dim"}}
    config["model"]["config"] = {"model": {"model_type": "layerwise", "generator_core": "action_flow",
                                           "rlt": representation, "rlt_head": shorthand}}
    compact = resolve_feature_model_config(config["model"])
    config["model"]["config"]["model"]["rlt_head"] = source["rlt_head"]
    expanded = resolve_feature_model_config(config["model"])
    assert compact == expanded
    assert compact["rlt"]["sdpa_backend"] == "math"
    assert compact["rlt_head"] == source["rlt_head"]


@pytest.mark.parametrize(
    "selection",
    [
        {"model_type": "conditioned"},
        {"generator_core": "video_action_flow"},
        {"action_dim": 7},
        {"state_input_mode": "gen"},
        {"generator_hidden_size": 512},
        {"rlt": {"embed_dim": 16}},
        {"visual_memory": {"type": "video_vit"}},
        {"vlm_config": {"vl_config": {"text_config": {"hidden_size": 512}}}},
    ],
)
def test_model_selection_rejects_checkpoint_structure_changes(tmp_path, cfg, selection):
    from enactive.training.rl.rlinf.rlt_batched_config import resolve_feature_model_config

    config = _configured_feature(tmp_path, cfg)
    config["model"]["config"] = selection
    with pytest.raises(ValueError, match="checkpoint|generator_core|Model config"):
        resolve_feature_model_config(config["model"])


@pytest.mark.parametrize("field,value", [("float32_matmul_precision", "invalid"), ("mha_fastpath_enabled", 1)])
def test_public_compute_settings_reject_invalid_values(tmp_path, cfg, field, value):
    from enactive.training.rl.rlinf.rlt_batched_config import validate_batched_config

    config = public_config(tmp_path, cfg)
    config["model"].update(
        compute_contract="checkpoint_selective_no_autocast", compute_precision="checkpoint", parameter_precision="auto"
    )
    config["model"][field] = value
    with pytest.raises(ValueError, match=field):
        validate_batched_config(config)


def test_workflow_recipe_reaches_the_public_batched_launch_owner(tmp_path, cfg):
    from tools.ci.rlt_upstream_control import PIN, sha256
    from tools.ci.rlt_upstream_workflow import TASK, prepare_stage2
    from enactive.training.rl.launcher import build_launch_spec

    public = public_config(tmp_path, cfg)
    reference = tmp_path / "reference"
    reference.mkdir()
    config_path = reference / "resolved.yaml"
    OmegaConf.save(cfg, config_path, resolve=True)
    receipt = reference / "receipt.json"
    receipt.write_text(
        json.dumps(
            {
                "stage": "stage2",
                "task": TASK,
                "config_resolved": True,
                "source": {"commit": PIN, "clean": True},
                "resolved_sha256": sha256(config_path),
            }
        )
    )
    output = tmp_path / "candidate"
    prepare_stage2(
        {
            "enactive": {
                "stage2_control_receipt": str(receipt),
                "feature_checkpoint": public["model"]["model_path"],
                "compute_precision": "checkpoint",
                "parameter_precision": "auto",
            }
        },
        output,
    )
    prepared = OmegaConf.to_container(OmegaConf.load(output / "stage2.yaml"), resolve=True)
    assert "model_path" not in prepared["rollout"]["rlt_feature_model"]
    assert "model_path" in OmegaConf.load(config_path).rollout.rlt_feature_model
    launch = build_launch_spec(
        prepared,
        config_path=output / "stage2.yaml",
        repo_root=Path(__file__).resolve().parents[2],
        evaluate=False,
        generated_dir=output / "generated",
        python_executable="fixture-python",
    )
    assert launch.command[:3] == ["fixture-python", "-m", "enactive.training.rl.entrypoint"]
    assert launch.config["contract"]["execution"] == "native_batched"
    assert launch.config["runner"]["logger"]["log_path"] == str(output / "results")
    assert launch.config["actor"]["optim"] == prepared["actor"]["optim"]
    assert launch.config["algorithm"]["rlt_schedule"] == prepared["algorithm"]["rlt_schedule"]
    assert launch.config["env"]["train"]["total_num_envs"] == 64
    assert launch.config["contract"]["feature"]["compute_contract"] == "checkpoint_selective_no_autocast"
    assert launch.config["rollout"]["rlt_feature_model"]["parameter_precision"] == "auto"


@pytest.mark.parametrize(
    "field,value", [("compute_precision", "bf16"), ("parameter_precision", "fp32"), ("compute_contract", "unknown")]
)
def test_selective_batched_contract_rejects_conflicting_precision(tmp_path, cfg, field, value):
    from enactive.training.rl.rlinf.rlt_batched_config import validate_batched_config

    config = public_config(tmp_path, cfg)
    config["model"].update(
        compute_contract="checkpoint_selective_no_autocast", compute_precision="checkpoint", parameter_precision="auto"
    )
    config["model"][field] = value
    with pytest.raises(ValueError, match="precision|compute_contract"):
        validate_batched_config(config)


def _evaluation_asset(tmp_path, resolved, *, update_step=0):
    from enactive.training.rl.rlinf.rlt_batched_checkpoint import checkpoint_evaluation_metadata
    from enactive.training.rl.common.rlt_journal import atomic_torch_save
    from enactive.training.rl.policies.rlt_batched import BatchedRLTPolicy

    weights = tmp_path / "actor/model_state_dict/full_weights.pt"
    weights.parent.mkdir(parents=True, exist_ok=True)
    policy = BatchedRLTPolicy(OmegaConf.create(resolved["actor"]["model"]))
    torch.save(policy.state_dict(), weights)
    schedule = {
        "version": 1,
        "transitions_since_train": 0,
        "episodes_since_train": 0,
        "total_transitions_added": 0,
        "total_episodes_added": 0,
        "pending_update_budget": 0,
        "_warmup_ready_total_transitions": 0 if update_step else None,
        "_warmup_ready_total_episodes": 0 if update_step else None,
        "last_replay_metrics": {},
        "last_schedule_metrics": {},
    }
    payload = {
        "version": 1,
        "update_step": update_step,
        "schedule": schedule,
        "evaluation": checkpoint_evaluation_metadata(resolved, weights),
    }
    sidecar = weights.parent.parent / "enactive-schedule-rank-0.pt"
    atomic_torch_save(payload, sidecar)
    return weights, sidecar, payload


def test_public_evaluation_requires_bound_checkpoint_and_preserves_training_recipe(tmp_path, cfg):
    from enactive.training.rl.launcher import build_rlinf_config

    def build(config, evaluate):
        return build_rlinf_config(
            config, config_path=tmp_path / "run.yaml", rlinf_root=Path("third_party/RLinf"), evaluate=evaluate
        )

    config = public_config(tmp_path, cfg)
    resolved = build(config, False)
    with pytest.raises(ValueError, match="runner.ckpt_path"):
        build(config, True)
    weights, _, _ = _evaluation_asset(tmp_path, resolved, update_step=30000)
    config["runner"]["ckpt_path"] = str(weights)
    original = deepcopy(config)
    evaluated = build(config, True)
    assert evaluated["runner"]["only_eval"] and evaluated["runner"]["task_type"] == "embodied_eval"
    assert evaluated["evaluation_checkpoint"]["update_step"] == 30000
    assert evaluated["evaluation_checkpoint"]["ready_for_online"]
    assert evaluated["summary"]["mode"] == "eval"
    assert config == original
    assert evaluated["algorithm"] == resolved["algorithm"]
    assert evaluated["env"] == resolved["env"]


@pytest.mark.parametrize(
    "damage", ["weights", "feature", "inference_steps", "actor", "schedule", "route", "legacy", "counter"]
)
def test_evaluation_rejects_unbound_or_incompatible_checkpoint(tmp_path, cfg, damage):
    from enactive.training.rl.launcher import build_rlinf_config
    from enactive.training.rl.rlinf.rlt_batched_checkpoint import validate_evaluation_checkpoint
    from enactive.training.rl.common.rlt_journal import atomic_torch_save

    config = public_config(tmp_path, cfg)
    resolved = build_rlinf_config(config, config_path=tmp_path / "run.yaml", rlinf_root=tmp_path, evaluate=False)
    weights, sidecar, payload = _evaluation_asset(tmp_path, resolved)
    resolved["runner"]["ckpt_path"] = str(weights)
    if damage == "weights":
        with weights.open("ab") as stream:
            stream.write(b"corruption")
    elif damage in {"feature", "actor"}:
        resolved["contract"][damage]["wrong"] = True
    elif damage == "inference_steps":
        resolved["rollout"]["rlt_feature_model"]["num_steps"] += 1
    elif damage == "schedule":
        resolved["algorithm"]["rlt_schedule"]["warmup_post_collect_updates"] += 1
    elif damage == "route":
        resolved["env"]["eval"]["rlt_policy_switch"]["auto_gate"]["require_grasp"] = False
    elif damage == "legacy":
        payload.pop("evaluation")
        atomic_torch_save(payload, sidecar)
    else:
        payload["update_step"] = -1
        atomic_torch_save(payload, sidecar)
    with pytest.raises(ValueError):
        validate_evaluation_checkpoint(resolved)


def test_evaluation_rollout_restores_saved_gate_and_uses_real_actor_route(tmp_path, cfg, monkeypatch):
    from enactive.training.rl.launcher import build_rlinf_config

    config = public_config(tmp_path, cfg)
    resolved = build_rlinf_config(config, config_path=tmp_path / "run.yaml", rlinf_root=tmp_path, evaluate=False)
    weights, _, _ = _evaluation_asset(tmp_path, resolved, update_step=30000)
    resolved["runner"].update(only_eval=True, ckpt_path=str(weights))
    resolved["runner"]["logger"]["log_path"] = str(tmp_path / "evaluation")
    obj = object.__new__(BatchedRLTRolloutWorker)
    obj.cfg, obj._rank = OmegaConf.create(resolved), 0
    _, policy = make_pair(cfg)

    def initialize(worker):
        worker.hf_model = policy
        worker.hf_model.load_state_dict(torch.load(weights, weights_only=True))
        worker.version = 0
        worker.rlt_route = build_rlt_route(cfg)
        worker.rlt_feature_model = SimpleNamespace(extract_rlt_obs=lambda value: value)
        worker.expert_model = None

    monkeypatch.setattr(MultiStepRolloutWorker, "init_worker", initialize)
    obj.init_worker()
    assert obj.version == 30000 and not obj.hf_model.training
    assert not any(p.requires_grad for p in obj.hf_model.parameters())
    observation = synthetic_batch(cfg, 4)["curr_obs"]
    flags = torch.tensor([False, True, False, True])
    actions, result = obj._predict_rollout_actions(observation, mode="eval", rlt_switch_flags=flags)
    assert torch.equal(result["forward_inputs"]["actor_switch"].flatten(), flags)
    assert torch.equal(actions[~flags], observation["ref_chunk"][~flags])
    assert not torch.equal(actions[flags], observation["ref_chunk"][flags])
    assert (tmp_path / "evaluation/evaluation-route-rank-0.jsonl").is_file()


def test_native_save_adds_evaluation_binding_without_replacing_native_checkpoint(tmp_path, cfg, monkeypatch):
    from enactive.training.rl.launcher import build_rlinf_config
    from enactive.training.rl.rlinf.rlt_batched_checkpoint import validate_evaluation_checkpoint
    from enactive.training.rl.rlinf import rlt_batched_runtime

    config = public_config(tmp_path, cfg)
    resolved = build_rlinf_config(config, config_path=tmp_path / "run.yaml", rlinf_root=tmp_path, evaluate=False)
    weights, _, payload = _evaluation_asset(tmp_path, resolved, update_step=30000)
    obj = object.__new__(BatchedRLTActorWorker)
    obj.cfg, obj._rank, obj.update_step = OmegaConf.create(resolved), 0, 30000
    native_calls = []
    monkeypatch.setattr(RLTACFSDPPolicy, "save_checkpoint", lambda _, root, step: native_calls.append((root, step)))
    monkeypatch.setattr(rlt_batched_runtime, "schedule_state", lambda _: payload["schedule"])
    obj.save_checkpoint(weights.parent.parent, 17)
    assert native_calls == [(weights.parent.parent, 17)]
    obj.cfg.runner.ckpt_path = str(weights)
    admitted = validate_evaluation_checkpoint(obj.cfg)
    assert admitted["update_step"] == 30000  # Outer epoch17 is not the learner readiness counter.


def test_evaluation_runtime_launches_only_native_eval_environment_and_rollout(tmp_path, cfg, monkeypatch):
    import rlinf.config
    import rlinf.scheduler
    import rlinf.utils.placement
    import rlinf.runners.embodied_eval_runner
    from enactive.training.rl import backends
    from enactive.training.rl.rlinf import rlt_batched_runtime

    cfg.runner.only_eval = True
    cfg.runner.per_worker_log_path = str(tmp_path)
    monkeypatch.setattr(rlt_batched_runtime, "validate_evaluation_checkpoint", lambda _: {})
    monkeypatch.setattr(rlt_batched_runtime, "register_batched_rlt_models", lambda: None)
    monkeypatch.setattr(rlinf.config, "validate_cfg", lambda value: value)
    monkeypatch.setattr(rlinf.scheduler, "Cluster", lambda **_: None)
    monkeypatch.setattr(
        rlinf.utils.placement, "HybridComponentPlacement", lambda *_: SimpleNamespace(get_strategy=lambda name: name)
    )
    launched = []
    group = SimpleNamespace(launch=lambda *_, **kw: launched.append(kw["placement_strategy"]))
    env = SimpleNamespace(create_group=lambda _: group)
    backend = SimpleNamespace(validate_rlinf_config=lambda _: None, env_worker_class=lambda: env)
    monkeypatch.setattr(backends, "get_backend_from_config", lambda _: backend)
    monkeypatch.setattr(BatchedRLTRolloutWorker, "create_group", lambda _: group)
    monkeypatch.setattr(
        BatchedRLTActorWorker, "create_group", lambda _: pytest.fail("Evaluation must not create an actor")
    )

    class EvalRunner:
        def __init__(self, **kwargs):
            assert set(kwargs) == {"cfg", "rollout", "env"}

        def init_workers(self):
            launched.append("init")

        def run(self):
            launched.append("evaluate")

    monkeypatch.setattr(rlinf.runners.embodied_eval_runner, "EmbodiedEvalRunner", EvalRunner)
    rlt_batched_runtime.run_batched_rlt(cfg)
    assert launched == ["rollout", "env", "init", "evaluate"]


@pytest.mark.parametrize("damage", ["resume", "journal", "expert", "short_window"])
def test_batched_config_rejects_unadmitted_semantic_changes(tmp_path, cfg, damage):
    from enactive.training.rl.config import validate_rl_config

    config = public_config(tmp_path, cfg)
    if damage == "resume":
        config["runner"]["resume_dir"] = "prior-checkpoint"
    elif damage == "journal":
        config["training"] = {"max_episodes": 100}
    elif damage == "expert":
        config["rollout"]["expert_model"] = {"model_path": "other"}
    else:
        config["env"]["train"]["max_steps_per_rollout_epoch"] = 499
    with pytest.raises(ValueError):
        validate_rl_config(config)
