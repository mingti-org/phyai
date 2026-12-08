from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from enactive.training.rl.config import load_rl_config, validate_rl_config
from enactive.training.rl.launcher import build_rlinf_config
from tools.ci.fixtures.rl_policy_checkpoint import write_rl_policy_checkpoint


RECIPE_ROOT = Path(__file__).resolve().parents[2] / "scripts/configs/rl"


@pytest.fixture
def habitat_recipe(tmp_path, monkeypatch):
    checkpoint = write_rl_policy_checkpoint(tmp_path / "policy", width=5)
    monkeypatch.setenv("ENACTIVE_RL_MODEL_PATH", str(checkpoint))
    monkeypatch.setenv("ENACTIVE_RL_EXCLUDE_EPISODE_IDS_PATH", "")
    path = RECIPE_ROOT / "habitat_validation_ppo_8habitat_1slot.yaml"
    config = load_rl_config(path)
    config["training"]["output_dir"] = str(tmp_path / "run")
    return path, config


def test_duplicate_yaml_keys_rejected_and_merge_defaults_kept(tmp_path):
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text("model:\n  compute_precision: bf16\n  compute_precision: fp32\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate key 'compute_precision'"):
        load_rl_config(recipe)
    recipe.write_text(
        "env:\n  video_cfg: &defaults {save_video: false, fps: 10}\n  eval_video_cfg: {<<: *defaults, save_video: true}\n",
        encoding="utf-8",
    )
    assert load_rl_config(recipe)["env"]["eval_video_cfg"] == {"save_video": True, "fps": 10}


def _write_runtime_job(tmp_path, config, runtime):
    recipe = tmp_path / "jobs" / "job.yaml"
    recipe.parent.mkdir(exist_ok=True)
    recipe.write_text(yaml.safe_dump({**config, "runtime": "../online.yaml"}), encoding="utf-8")
    (tmp_path / "online.yaml").write_text(yaml.safe_dump(runtime), encoding="utf-8")
    return recipe


def test_train_runs_a_renamed_online_job_with_a_job_relative_runtime(habitat_recipe, tmp_path, capsys):
    from cli.app import run

    _, config = habitat_recipe
    config["training"].pop("learning_rate")
    recipe = _write_runtime_job(tmp_path, config, {"training": {"learning_rate": 2e-4}})
    path = recipe.rename(recipe.with_name("rlt__offline_actor_critic.yaml"))
    assert run(["train", "--config", str(path), "--generated-dir", str(tmp_path / "generated"), "--dry-run", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["algorithm"] == "ppo" and result["backend"] == "habitat"
    generated = yaml.safe_load(Path(result["generated_config"]).read_text())
    assert generated["actor"]["optim"]["lr"] == 2e-4


def test_on_policy_training_runtime_reaches_worker_config(habitat_recipe, tmp_path):
    _, config = habitat_recipe
    runtime = {
        "runtime": {
            "compute_precision": "bf16", "parameter_precision": "bf16",
            "reduction_precision": "fp32", "optimizer_precision": "bf16",
        },
        "training": {"learning_rate": 0.0002, "weight_decay": 0.05},
    }
    for key in ("compute_precision", "parameter_precision", "fsdp_reduce_precision", "optimizer_precision"):
        config["model"].pop(key, None)
    for key in runtime["training"]:
        config["training"].pop(key, None)
    config["training"]["value_lr"] = 0.0003
    recipe = _write_runtime_job(tmp_path, config, runtime)
    resolved = load_rl_config(recipe)
    assert "runtime" not in resolved
    generated = build_rlinf_config(resolved, config_path=recipe, rlinf_root=tmp_path, evaluate=False)
    actor = generated["actor"]
    for key in ("compute_precision", "parameter_precision", "optimizer_precision"):
        assert actor["model"][key] == generated["rollout"]["model"][key] == "bf16"
    assert actor["fsdp_config"]["mixed_precision"]["reduce_dtype"] == "fp32"
    assert actor["optim"]["lr"] == 0.0002
    assert actor["optim"]["value_lr"] == 0.0003
    assert actor["optim"]["weight_decay"] == 0.05

    runtime["runtime"]["optimizer_precision"] = "fp32"
    recipe = _write_runtime_job(tmp_path, config, runtime)
    with pytest.raises(ValueError, match="no independent optimizer/master dtype"):
        validate_rl_config(load_rl_config(recipe))


@pytest.mark.parametrize(("algorithm", "job_fields", "runtime", "message"), [
    ("ppo", {"model": {"fsdp_reduce_precision": "fp32"}}, {"runtime": {"reduction_precision": "fp32"}},
     r"Duplicate field runtime\.reduction_precision.*job\.yaml:model\.fsdp_reduce_precision"),
    ("ppo", {"training": {"learning_rate": 0.001}}, {"training": {"learning_rate": 0.001}},
     r"Duplicate field training\.learning_rate.*job\.yaml:training\.learning_rate"),
    ("ppo", {}, {"runtime": {"objectives": {"action": 1}}}, r"Unsupported Training Runtime field runtime\.objectives"),
    ("ppo", {}, {"runtime": {"recipe": "offline_actor_critic"}}, r"runtime\.recipe"),
    ("ppo", {}, {"training": {"parameter_precision": "bf16"}}, r"training\.parameter_precision"),
    ("rlt_ac", {}, {"runtime": {"optimizer_precision": "fp32"}}, r"runtime\.optimizer_precision"),
    ("rlt_ac", {}, {"training": {"learning_rate": 0.001}}, r"training\.learning_rate"),
])
def test_online_training_runtime_rejects_duplicate_or_unconsumed_fields(tmp_path, algorithm, job_fields, runtime, message):
    recipe = _write_runtime_job(tmp_path, {"algorithm": {"name": algorithm}, **job_fields}, runtime)
    with pytest.raises(ValueError, match=message):
        load_rl_config(recipe)


def test_training_runtime_uses_duplicate_safe_yaml_loader(tmp_path):
    recipe = _write_runtime_job(tmp_path, {"algorithm": {"name": "ppo"}}, {})
    (tmp_path / "online.yaml").write_text(
        "runtime:\n  compute_precision: bf16\n  compute_precision: fp32\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match=r"Training Runtime .*online\.yaml:[\s\S]*duplicate key 'compute_precision'"):
        load_rl_config(recipe)


def test_episode_rlt_training_runtime_only_changes_frozen_feature_precision(tmp_path):
    pytest.importorskip("rlinf")
    from tools.ci.test_rlt_resume import _config

    config = _config(tmp_path)
    config["algorithm"].update(actor_lr=0.0002, critic_lr=0.0004)
    recipe = _write_runtime_job(
        tmp_path, config, {"runtime": {"compute_precision": "bf16", "parameter_precision": "fp32"}},
    )
    kwargs = {"config_path": recipe, "rlinf_root": RECIPE_ROOT.parents[2] / "third_party/RLinf", "evaluate": False}
    generated = build_rlinf_config(load_rl_config(recipe), **kwargs)
    legacy = build_rlinf_config(config, **kwargs)
    assert generated["contract"]["feature"]["compute_precision"] == "bf16"
    assert generated["contract"]["feature"]["parameter_precision"] == "fp32"
    assert generated["contract_digest"] != legacy["contract_digest"]
    assert generated["actor"] == legacy["actor"]


def test_native_batched_rlt_training_runtime_reaches_rollout(tmp_path, monkeypatch):
    pytest.importorskip("rlinf")
    from hydra import compose, initialize_config_dir
    from tools.ci.test_rlt_batched_maniskill import public_config

    rlinf_root = RECIPE_ROOT.parents[2] / "third_party/RLinf"
    embodied = rlinf_root / "examples/embodiment"
    monkeypatch.setenv("EMBODIED_PATH", str(embodied))
    with initialize_config_dir(config_dir=str(embodied / "config"), version_base="1.1"):
        native = compose(
            config_name="maniskill_rlt_stage2_ac_mlp",
            overrides=["env.train.rlt_policy_switch.expert_takeover.enable=false", "rollout.expert_model=null"],
        )
    native.actor.model.z_dim = native.rollout.model.z_dim = 8
    config = public_config(tmp_path, native)
    for key in ("compute_precision", "parameter_precision"):
        del config["model"][key]
    runtime = {"runtime": {"compute_precision": "bf16", "parameter_precision": "fp32"}}
    recipe = _write_runtime_job(tmp_path, config, runtime)
    resolved = load_rl_config(recipe)
    assert validate_rl_config(resolved)["schedule"] == "native_batched"
    generated = build_rlinf_config(resolved, config_path=recipe, rlinf_root=rlinf_root, evaluate=False)
    for key, value in runtime["runtime"].items():
        assert generated["rollout"]["rlt_feature_model"][key] == value
        assert generated["contract"]["feature"][key] == value
    assert generated["actor"]["optim"] == config["actor"]["optim"]
    assert generated["actor"]["model"]["precision"] == config["actor"]["model"]["precision"]

    config["model"]["compute_contract"] = "checkpoint_selective_no_autocast"
    recipe = _write_runtime_job(tmp_path, config, runtime)
    with pytest.raises(ValueError, match="Checkpoint-selective features require"):
        validate_rl_config(load_rl_config(recipe))


@pytest.mark.parametrize("key_path, value", [
    (("policy_typo",), True),
    (("algorithm", "update_epoc"), 1),
    (("model", "reward_type"), "chunk_level"),
    (("training", "fsdp_use_orig_param"), False),
    (("rollout", "inference_steps"), 3),
    (("cluster", "component_placement", "env", "rank"), 0),
    (("env", "habitat", "worker_supervisor", "start_service"), False),
    (("env", "stop_gate", "action_execute_horizon"), 11),
    (("env", "stop_gate", "mode"), "guared"),
    (("env", "habitat", "num_envs"), 8),
    (("env", "eval_video_cfg", "video_base_dir"), "ignored"),
])
def test_unknown_and_retired_on_policy_fields_fail_validation(habitat_recipe, key_path, value):
    _, config = habitat_recipe
    target = config
    for key in key_path[:-1]:
        target = target.setdefault(key, {})
    target[key_path[-1]] = value
    with pytest.raises(ValueError, match=r"\.".join(key_path)):
        validate_rl_config(config)


def test_checkpoint_contract_and_ppo_epoch_override_are_projected(habitat_recipe, tmp_path):
    path, config = habitat_recipe
    config["algorithm"].update(rollout_epoch=3, reward_type="action_level", normalize_advantages=False, gamma=0.91)
    config["data"]["rollout_batch_size"] = 3
    del config["rollout"]["num_inference_steps"]
    generated = build_rlinf_config(config, config_path=path, rlinf_root=tmp_path, evaluate=False)
    actor = generated["actor"]["model"]
    assert generated["algorithm"]["rollout_epoch"] == 3
    assert generated["algorithm"]["gamma"] == 0.91
    assert generated["algorithm"]["normalize_advantages"] is False
    assert (generated["algorithm"]["adv_type"], generated["algorithm"]["loss_type"]) == ("gae", "actor_critic")
    assert actor["value_type"] == "action_level"
    assert (actor["num_action_chunks"], actor["action_dim"], actor["rollout"]["valid_action_dim"]) == (16, 32, 5)
    assert actor["embodiment_id"] == 3
    assert actor["prompt_path"] == str(tmp_path / "policy/nav_prompt.py")
    assert actor["metadata_path"] == str(tmp_path / "policy/vla_metadata.json")
    assert actor["rollout"]["num_inference_steps"] == 6
    assert generated["env"]["train"]["valid_action_dim"] == 5
    assert generated["env"]["train"]["total_num_envs"] == 8


@pytest.mark.parametrize("section,key,value", [
    ("algorithm", "adv_type", "grpo"),
    ("model", "trajectory_representation", "chunk_anchor"),
    ("model", "action_dim", 4),
    ("model", "history_token_horizon", 10),
    ("rollout", "valid_action_dim", 4),
    ("rollout", "action_rollout_adapter", "pi_flow"),
    ("rollout", "noise_std_range", [0.1, 0.2]),
    ("rollout", "noise_params", [0.7, 0.3, 400]),
])
def test_source_cannot_replace_fixed_or_inactive_fields(habitat_recipe, section, key, value):
    _, config = habitat_recipe
    config[section][key] = value
    with pytest.raises(ValueError, match=rf"{section}\.{key}"):
        validate_rl_config(config)


def test_habitat_local_and_remote_apply_same_selection_and_execution(habitat_recipe, tmp_path, monkeypatch):
    from enactive.runtime.simulator.base import FORWARD
    from enactive.training.rl.env_workers import habitat as worker_module

    path, remote = habitat_recipe
    remote["training"]["output_dir"] = str(tmp_path / "run")
    remote["env"]["stop_gate"] = {"mode": "guarded"}
    remote["env"]["habitat"].update(
        task_limit=12,
        episode_pool_size=16,
        task_offset=2,
        max_act_calls=17,
        chunk_execute_horizon=7,
        tasks=[{"episode_id": str(number)} for number in range(16)],
    )
    remote["env"]["eval_video_cfg"] = {"save_video": True, "fps": 7}
    local = deepcopy(remote)
    local["env"]["habitat"]["mode"] = "local"
    local["env"]["habitat"].pop("timeout")
    local["env"]["habitat"].pop("worker_supervisor")
    local.pop("workers")
    actual_remote = build_rlinf_config(remote, config_path=path, rlinf_root=tmp_path, evaluate=True)
    actual_local = build_rlinf_config(local, config_path=path, rlinf_root=tmp_path, evaluate=True)
    eval_env = actual_local["env"]["eval"]
    assert eval_env["total_num_envs"] == actual_remote["env"]["eval"]["total_num_envs"] == 8
    assert eval_env["habitat"]["client"] == actual_remote["env"]["eval"]["habitat"]["client"]
    assert [task["episode_id"] for task in eval_env["tasks"]] == [str(number) for number in range(2, 14)]
    assert eval_env["rollout_target_per_process"] == 2
    assert "action_execute_horizon" not in eval_env["stop_gate"]
    monkeypatch.setattr(worker_module, "HabitatSimulatorClient", lambda **settings: settings)
    worker = worker_module.HabitatRLEnv(cfg=eval_env, num_envs=1, total_num_processes=8)
    assert worker.stop_gate_config.action_execute_horizon == worker.chunk_execute_horizon == 7
    assert worker.stop_gate_config.fallback_action == FORWARD
    client = worker._build_client()
    assert client["num_episodes"] == 16 and client["max_act_calls"] == 17
    assert client["save_video"] and client["video_fps"] == 7


@pytest.mark.parametrize("recipe, expected_epoch, slots", [
    ("habitat_validation_grpo_8habitat_1slot.yaml", 2, 8),
    ("ue_validation_grpo_2ue_8slot.yaml", 2, 16),
])
def test_grpo_epoch_is_derived_using_backend_slots(habitat_recipe, tmp_path, monkeypatch, recipe, expected_epoch, slots):
    from enactive.training.rl.backends import ue

    monkeypatch.setenv("ENACTIVE_UE_LINUX_HOST", "127.0.0.1")
    monkeypatch.setenv("ENACTIVE_UE_WINDOWS_HOST", "127.0.0.1")
    monkeypatch.setattr(ue, "_load_dataset", lambda _: SimpleNamespace(tasks=[{"task_id": "episode"}], follower={}, assignment={}))
    path = RECIPE_ROOT / recipe
    config = load_rl_config(path)
    config["training"]["output_dir"] = str(tmp_path / "run")
    if path.name.startswith("habitat"):
        config["data"]["rollout_batch_size"] = 2
    generated = build_rlinf_config(config, config_path=path, rlinf_root=tmp_path, evaluate=False)
    assert generated["env"]["train"]["total_num_envs"] == slots
    assert generated["algorithm"]["rollout_epoch"] == generated["env"]["train"]["rollout_epoch"] == expected_epoch
    config["algorithm"]["rollout_epoch"] = expected_epoch
    with pytest.raises(ValueError, match="rollout_epoch is derived for GRPO"):
        validate_rl_config(config)


def test_ue_slots_must_split_across_rollout_ranks(habitat_recipe, monkeypatch):
    monkeypatch.setenv("ENACTIVE_UE_LINUX_HOST", "127.0.0.1")
    monkeypatch.setenv("ENACTIVE_UE_WINDOWS_HOST", "127.0.0.1")
    config = load_rl_config(RECIPE_ROOT / "ue_validation_ppo_2ue_8slot.yaml")
    assert validate_rl_config(config)["logical_env_slots"] == 16
    config["cluster"]["component_placement"]["rollout"] = "4-6"

    with pytest.raises(ValueError, match="logical env slot count must be divisible by rollout_world_size"):
        validate_rl_config(config)


def test_rl_checkpoint_overrides_validate_files_and_stats(habitat_recipe, tmp_path):
    _, config = habitat_recipe
    checkpoint_dir = tmp_path / "policy"
    config["model"]["model_path"] = str(checkpoint_dir / "model.safetensors")
    resolved = validate_rl_config(config)
    assert resolved["model_path"] == str(checkpoint_dir)
    override = tmp_path / "override.py"
    (checkpoint_dir / "nav_prompt.py").replace(override)
    with pytest.raises(FileNotFoundError, match="Checkpoint prompt"):
        validate_rl_config(config)
    config["model"]["prompt_path"] = str(override)
    config["model"]["metadata_path"] = str(write_rl_policy_checkpoint(tmp_path / "mismatched", width=4) / "vla_metadata.json")
    with pytest.raises(ValueError, match="valid_action_dim=5"):
        validate_rl_config(config)
    config["model"]["metadata_path"] = str(checkpoint_dir / "vla_metadata.json")
    assert validate_rl_config(config)["prompt_path"] == str(override)


def test_task_normalization_is_selected_from_checkpoint(habitat_recipe, tmp_path):
    path, config = habitat_recipe
    checkpoint = write_rl_policy_checkpoint(tmp_path / "task_policy")
    manifest_path = checkpoint / "checkpoint_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["normalization_file"] = "normalization.json"
    (checkpoint / "vla_metadata.json").write_text("{}")
    manifest_path.write_text(json.dumps(manifest))
    stats = {"state": {"min": [0] * 4, "max": [1] * 4}, "action": {"q01": [-2] * 4, "q99": [2] * 4}}
    (checkpoint / "normalization.json").write_text(json.dumps({
        "schema": "navigation_normalization_v1", "tasks": {"vln": stats},
    }))
    config["model"]["model_path"] = str(checkpoint)
    generated = build_rlinf_config(config, config_path=path, rlinf_root=tmp_path, evaluate=True)
    rollout = generated["rollout"]["model"]
    assert rollout["navigation_normalization_task"] == "vln"
    assert rollout["metadata_path"] is None
    assert rollout["reduce_action_horizon_stats"] is True
    config["model"]["action_norm_mode"] = "min_max"
    with pytest.raises(ValueError, match="action_norm_mode=q99"):
        validate_rl_config(config)


def test_canary_validates_selected_checkpoint_and_reports_online_prefix(habitat_recipe, tmp_path):
    from enactive.training.rl.validation import build_habitat_canary_validation_plan

    _, config = habitat_recipe
    selected = write_rl_policy_checkpoint(tmp_path / "selected")
    config["model"]["model_path"] = str(tmp_path / "missing_original")
    config["env"]["habitat"]["chunk_execute_horizon"] = 7
    recipe = tmp_path / "canary.yaml"
    recipe.write_text(yaml.safe_dump(config))
    plan = build_habitat_canary_validation_plan(recipe, checkpoint=selected / "model.safetensors")
    assert plan.environment["MODEL"] == str(selected)
    assert plan.environment["PROMPT"] == str(selected / "nav_prompt.py")
    assert plan.environment["TARGET"] == plan.environment["MAX_EVAL_EPISODES"] == "64"
    assert plan.summary["chunk_execute_horizon"] == 8


@pytest.mark.parametrize("solver", ["flow_noise", "flow_sde"])
def test_eval_only_worker_builds_and_loads_the_resolved_policy(habitat_recipe, tmp_path, monkeypatch, solver):
    worker_module = pytest.importorskip("rlinf.workers.rollout.hf.huggingface_worker")
    import torch
    from omegaconf import OmegaConf
    from torch import nn
    from transformers import BatchFeature

    from enactive.modeling.models.common.flow_matching_config import FlowmatchingGeneratorConfig
    from enactive.modeling.models.layerwise.action_flow.flow_matching_generator import LayerwiseFlowMatchingGenerator
    from enactive.training.rl.entrypoint import validate_rlinf_config
    from enactive.training.rl.policies import enactive as policy

    path, config = habitat_recipe
    config["rollout"] = {"num_inference_steps": 9, "noise_method": solver, "joint_logprob": False}
    if solver == "flow_noise":
        config["rollout"]["noise_std_range"] = [0.21, 0.31]
    else:
        config["rollout"].update(noise_anneal=True, noise_params=[0.8, 0.4, 10])
    generated = OmegaConf.create(build_rlinf_config(config, config_path=path, rlinf_root=tmp_path, evaluate=True))
    validate_rlinf_config(generated)

    def deterministic_action(*, num_inference_steps, **kwargs):
        assert num_inference_steps == 9
        return {"action_pred": torch.zeros((1, 16, 32))}

    def fake_model(cfg, torch_dtype=None):
        model = nn.Module()
        model.config = SimpleNamespace()
        model._generator_hidden_size = 8
        model._und_hidden_size = 8
        model.generator = nn.Linear(1, 1)
        flow = LayerwiseFlowMatchingGenerator(FlowmatchingGeneratorConfig(action_dim=32, action_horizon=16))
        flow.generator_hidden_size = 8
        flow._ensure_bound = lambda: None
        model.generator.flow_model = flow
        model.generator.get_action = deterministic_action
        model.build_understander_condition = lambda **kwargs: {"understander_condition": torch.zeros(1)}
        return model

    def init_worker_base(worker):
        worker._rank = 0
        worker._world_size = 1
        worker.torch_platform = SimpleNamespace(current_device=lambda: torch.device("cpu"))

    monkeypatch.setattr(policy, "_load_policy_model_for_rl", fake_model)
    monkeypatch.setattr(policy.AutoProcessor, "from_pretrained", lambda *args, **kwargs: SimpleNamespace())
    monkeypatch.setattr(policy, "_prepare_history_action_tokens", lambda **kwargs: None)
    monkeypatch.setattr(policy.RolloutProcessor, "prepare", lambda self, obs: ({}, BatchFeature({"state": torch.zeros(1, 1, 64)})))
    monkeypatch.setattr(worker_module.Worker, "__init__", init_worker_base)
    monkeypatch.setattr(worker_module, "Cluster", lambda: None)
    monkeypatch.setattr(worker_module, "HybridComponentPlacement", lambda *args: SimpleNamespace(get_world_size=lambda _: 1))
    monkeypatch.setattr(worker_module, "get_model", policy.build_policy_model)

    actor_policy = policy.build_policy_model(generated.actor.model)
    weights = tmp_path / "actor.pt"
    torch.save(actor_policy.state_dict(), weights)
    generated.runner.ckpt_path = str(weights)
    worker = object.__new__(worker_module.MultiStepRolloutWorker)
    worker.__init__(generated)
    worker.init_worker()

    assert worker.model_cfg is generated.rollout.model
    assert worker.hf_model.noise_method == solver
    assert worker.hf_model.joint_logprob is False
    assert worker.hf_model.value_head is not None
    if solver == "flow_noise":
        head = worker.hf_model.action_rollout.noise_head
        assert (head.min_std, head.max_std) == (0.21, 0.31)
    else:
        worker.set_global_step(5)
        assert worker.hf_model.action_rollout._noise_level_tensor(torch.device("cpu"), torch.float32).item() == pytest.approx(0.6)
    actions, _ = worker.hf_model.predict_action_batch({}, mode="eval")
    assert actions.shape == (1, 16, 5)
