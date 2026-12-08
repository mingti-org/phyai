"""CPU evidence for the explicit ARX warmup Actor and Critic contracts."""

from copy import deepcopy
import math

import pytest
import torch
from omegaconf import OmegaConf

from enactive.modeling.models.common.rlt_actor import RLTActor
from enactive.modeling.models.common.rlt_initialization import (
    export_actor_initialization,
    load_actor_initialization,
    validate_actor_initialization,
)
from enactive.training.rl.algorithms.rlt_config import RLTAlgorithm
from enactive.training.rl.backends.arx import action_encoding
from enactive.training.rl.common.rlt_schedule import build_critic_lr_scheduler, critic_lr_optim_fields
from enactive.training.rl.config import load_rl_config, validate_rl_config
from enactive.training.rl.rlinf.rlt_config import resume_contracts
from tools.ci.fixtures.rlt_model import tiny_rlt_model
from tools.ci.test_arx_rlt_backend import _PRESET, _REPO, _checkpoint_fixture


PROJECTION = {"z_dim": 128, "action_dim": 128, "proprio_dim": 32}
WEIGHTS = {
    "enable": True,
    "update_unit": "critic_updates",
    "warmup_updates": 3000,
    "ramp_updates": 8000,
    "warmup_bc_weight": 30.6,
    "online_bc_weight": 12.25,
    "warmup_q_weight": 0.05,
    "online_q_weight": 0.5,
}
ENCODING = {"joint_delta_scale": [0.3] * 12, "gripper_ranges_rad": [[-2.8, 0.1]] * 2}


@pytest.fixture
def recipe(tmp_path, monkeypatch):
    checkpoint = _checkpoint_fixture(tmp_path / "feature")
    monkeypatch.setenv("ENACTIVE_RLT_FEATURE_CHECKPOINT", str(checkpoint))
    monkeypatch.delenv("ENACTIVE_SIM_PROMPT_PATH", raising=False)
    value = load_rl_config(_PRESET)
    value["model"]["config"] = tiny_rlt_model()
    value["training"].update(output_dir=str(tmp_path), journal_dir=str(tmp_path / "journal"))
    value["rollout"]["chunk_size"] = 3
    return value


def _build(recipe):
    pytest.importorskip("rlinf")
    return RLTAlgorithm().build_config(
        recipe, config_path=_PRESET, rlinf_root=_REPO / "third_party/RLinf", evaluate=False,
    )


def _warmup(recipe):
    head = recipe["model"]["config"]["model"]["rlt_head"]
    head["actor"]["output_activation"] = "identity"
    head["critic"]["input_projection"] = PROJECTION.copy()
    recipe["algorithm"].update(
        critic_lr_schedule={"type": "constant"},
        actor_weight_schedule=WEIGHTS,
    )
    return _build(recipe)


def _observations(actor):
    obs = {"z_rl": torch.randn(2, actor.z_dim), "proprio": torch.zeros(2, actor.proprio_dim)}
    obs["ref_chunk"] = actor.encoding.decode(
        torch.zeros(2, actor.chunk_size, actor.action_dim), obs["proprio"],
    )
    obs["valid_mask"] = torch.ones(2, actor.chunk_size, dtype=torch.bool)
    obs["valid_mask"][1, -1] = False
    return obs


def test_identity_actor_preserves_the_gaussian_and_validates_artifact_activation(tmp_path):
    legacy_config = dict(
        z_dim=8, proprio_dim=14, action_dim=14, chunk_size=3, hidden_dim=16, action_encoding=action_encoding(ENCODING),
    )
    identity_config = {
        **legacy_config, "action_encoding": {**legacy_config["action_encoding"], "output_activation": "identity"},
    }
    legacy, actor = RLTActor(**legacy_config), RLTActor(**identity_config)
    with torch.no_grad():
        actor.actor_mean.weight.zero_()
        actor.actor_mean.bias.fill_(-4.0)
    legacy.load_state_dict(actor.state_dict())
    obs = _observations(actor)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(733)
        bounded, legacy_mean, legacy_raw = legacy(obs, deterministic=False, return_distribution=True)
        torch.manual_seed(733)
        output, mean, raw = actor(obs, deterministic=False, return_distribution=True)
    torch.testing.assert_close(bounded, raw.tanh(), rtol=0, atol=0)
    torch.testing.assert_close(legacy_mean, mean, rtol=0, atol=0)
    torch.testing.assert_close(legacy_raw, output, rtol=0, atol=0)
    assert output.abs().min() > 1 and not torch.equal(mean, raw)
    torch.testing.assert_close(actor.physical_actions(obs)[..., 0], torch.full((2, 3), -1.2))
    actor(obs)[0, 1, 10].backward()
    assert actor.actor_mean.bias.grad[24] == 1

    validation = {"episode_ids": ["test"], "passed": True, "checks": {"fixture": True}}
    artifacts = dict(feature={}, training_episodes=["train"], validation_episodes=["test"], validation=validation)
    with pytest.raises(ValueError, match="output activation"):
        export_actor_initialization(actor, tmp_path / "wrong", actor_config=legacy_config, **artifacts)
    path = tmp_path / "component"
    export_actor_initialization(actor, path, actor_config=identity_config, **artifacts)
    with pytest.raises(ValueError, match="action/architecture"):
        validate_actor_initialization(path, actor_config=legacy_config)
    with pytest.raises(ValueError, match="output activation"):
        load_actor_initialization(legacy, path)
    restored = RLTActor(**validate_actor_initialization(path)["actor_config"])
    load_actor_initialization(restored, path)
    torch.testing.assert_close(actor(obs), restored(obs), rtol=0, atol=0)


def _attach_v1_actor(recipe, tmp_path, artifact_widths):
    contract = _build(recipe)["contract"]
    actor_config = dict(contract["actor"])
    del actor_config["hidden_dims"]
    actor_config.update(artifact_widths, input_normalization=True)
    actor = RLTActor(**actor_config)
    actor.fit_input_statistics(_observations(actor))
    with torch.no_grad():
        actor.actor_mean.bias.fill_(0.375)
    directory = tmp_path / "actor-init"
    export_actor_initialization(
        actor, directory, actor_config=actor_config, feature=contract["feature"],
        training_episodes=["train"], validation_episodes=["heldout"],
        validation={"passed": True, "episode_ids": ["heldout"], "checks": {"fixture": True}},
    )
    recipe["training"].update(actor_init_dir=str(directory), require_actor_init=True)
    return actor


@pytest.mark.parametrize(("artifact_widths", "model_widths"), [
    pytest.param({}, [256, 256, 256], id="omitted-default"),
    pytest.param({"hidden_dim": 256}, [256, 256, 256], id="scalar-default"),
    pytest.param({"hidden_dims": [256, 256, 256]}, [256, 256, 256], id="list-default"),
    pytest.param({"hidden_dim": 32}, [32, 32, 32], id="scalar-custom"),
])
def test_online_worker_loads_v1_actor_with_equivalent_widths(recipe, tmp_path, artifact_widths, model_widths):
    recipe["model"]["config"]["model"]["rlt_head"]["actor"]["hidden_dims"] = model_widths
    source = _attach_v1_actor(recipe, tmp_path, artifact_widths)
    cfg = _build(recipe)
    from enactive.training.rl.rlinf.rlt_workers import EnactiveRLTActorWorker

    actor_config = cfg["contract"]["actor"]
    assert actor_config["hidden_dims"] == model_widths and "hidden_dim" not in actor_config
    assert cfg["actor"]["model"]["native_actor"] == cfg["contract"]["head_component"]["actor_config"] == actor_config
    worker = object.__new__(EnactiveRLTActorWorker)
    worker.cfg = OmegaConf.create(cfg)
    restored = worker.model_provider_func().actor
    torch.testing.assert_close(restored.state_dict(), source.state_dict(), rtol=0, atol=0)
    obs = _observations(source)
    torch.testing.assert_close(restored.physical_actions(obs), source.physical_actions(obs), rtol=0, atol=0)


@pytest.mark.parametrize(("artifact_widths", "model_widths"), [
    pytest.param({}, [128, 256, 256], id="default-vs-custom"),
    pytest.param({"hidden_dim": 32}, [256, 256, 256], id="custom-vs-default"),
    pytest.param({"hidden_dim": 32}, [32, 32], id="different-depth"),
])
def test_online_model_rejects_v1_actor_with_conflicting_widths(recipe, tmp_path, artifact_widths, model_widths):
    recipe["model"]["config"]["model"]["rlt_head"]["actor"]["hidden_dims"] = model_widths
    _attach_v1_actor(recipe, tmp_path, artifact_widths)
    with pytest.raises(ValueError, match="action/architecture contract differs"):
        _build(recipe)


def test_projected_twin_critics_are_built_and_optimized_by_the_native_worker(recipe, tmp_path):
    cfg = _warmup(recipe)
    from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager
    from rlinf.models.embodiment.base_policy import ForwardType
    from transformers.trainer_pt_utils import get_module_class_from_name

    from enactive.training.rl.rlinf.rlt_workers import EnactiveRLTActorWorker

    worker = object.__new__(EnactiveRLTActorWorker)
    worker.cfg = OmegaConf.create(cfg)
    model = worker.model_provider_func()
    assert model.actor.output_activation == "identity"
    assert cfg["contract"]["actor"]["action_encoding"]["output_activation"] == "identity"
    assert cfg["contract"]["model"]["rlt_head"]["critic"]["input_projection"] == PROJECTION
    assert cfg["contract"]["head_component"] == cfg["actor"]["model"]["head_component"]
    assert cfg["actor"]["model"]["head_component"]["critic_input_projection"] == PROJECTION
    assert cfg["contract"]["algorithm"]["critic_lr_schedule"] == {"type": "constant"}
    assert cfg["contract"]["algorithm"]["actor_weight_schedule"] == WEIGHTS
    assert all(get_module_class_from_name(model, name) is not None for name in model._no_split_modules)
    for head in model.q_head.qs:
        assert head.net[0].in_features == 288
        assert head.z_proj[1].weight.shape == (128, 8)
        assert head.proprio_proj[1].weight.shape == (32, 14)
        assert head.action_proj[0].weight.shape == (128, 42)
    obs = _observations(model.actor)
    obs["proprio"] = torch.randn_like(obs["proprio"])
    actions = torch.randn(2, 3, 14, requires_grad=True)
    q = model(ForwardType.SAC_Q, obs, actions)
    assert q.shape == (2, 2)
    q.square().sum().backward()
    assert actions.grad[0].abs().sum() > 0
    assert actions.grad[1, -1].count_nonzero() == 0
    for head in model.q_head.qs:
        for layer in (head.z_proj[1], head.proprio_proj[1], head.action_proj[0]):
            assert layer.weight.grad is not None and layer.weight.grad.abs().sum() > 0

    actor_opt, critic_opt = FSDPModelManager.build_optimizers(
        None, model, worker.cfg.actor.optim, {"critic": ["encoders", "encoder", "q_head", "state_proj"]},
        {"critic": worker.cfg.actor.critic_optim},
    )
    assert set(actor_opt.param_groups[0]["params"]) == set(model.actor.parameters())
    assert set(critic_opt.param_groups[0]["params"]) == set(model.q_head.parameters())
    target = worker.model_provider_func()
    target.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(q, target(ForwardType.SAC_Q, obs, actions), rtol=0, atol=0)

    (tmp_path / "complete").touch()
    torch.save({"contract": cfg["contract_digest"], "contract_payload": cfg["contract"]}, tmp_path / "runner.pt")
    changed = deepcopy(recipe)
    changed["model"]["config"]["model"]["rlt_head"]["critic"]["input_projection"]["action_dim"] += 1
    with pytest.raises(ValueError, match="Only updates_per_episode"):
        resume_contracts(_build(changed)["contract"], {"resume_dir": str(tmp_path), "resume_allow_schedule_change": True})
    worker.cfg.actor.model.native_actor.action_encoding.output_activation = "tanh"
    with pytest.raises(ValueError, match="Actor model configuration differs"):
        worker.model_provider_func()
    worker.cfg.actor.model.native_actor.action_encoding.output_activation = "identity"
    worker.cfg.actor.model.head_component.critic_input_projection.action_dim += 1
    with pytest.raises(ValueError, match="rlt_head component differs"):
        worker.model_provider_func()


def test_explicit_actor_weights_drive_the_real_actor_loss_on_critic_update_boundaries(recipe, monkeypatch):
    cfg = _warmup(recipe)
    from enactive.training.rl.rlinf.rlt_workers import EnactiveRLTActorWorker
    from rlinf.workers.actor.fsdp_rlt_ac_policy_worker import RLTACLossMixin

    loss_method = RLTACLossMixin.forward_actor
    monkeypatch.setattr(RLTACLossMixin, "forward_actor", getattr(loss_method, "__wrapped__", loss_method))
    worker = object.__new__(EnactiveRLTActorWorker)
    worker.cfg = OmegaConf.create(cfg)
    worker.model = worker.model_provider_func()
    obs = _observations(worker.model.actor)
    batch = {"curr_obs": obs, "actions": torch.zeros(2, 42), "forward_inputs": {"valid_mask": obs["valid_mask"]}}
    for count, progress in ((0, 0), (2999, 0), (3000, 0), (3001, 1 / 8000), (7000, 0.5), (11000, 1), (12000, 1)):
        worker.update_step = count
        loss, _, metrics = worker.forward_actor(batch)
        expected_bc = (1 - progress) * 30.6 + progress * 12.25
        expected_q = (1 - progress) * 0.05 + progress * 0.5
        assert metrics["actor_weight_ramp_progress"] == pytest.approx(progress)
        assert metrics["actor_weight_in_warmup"] == float(count < 3000)
        assert metrics["bc_weight"] == pytest.approx(expected_bc)
        assert metrics["q_weight"] == pytest.approx(expected_q)
        assert float(loss.detach()) == pytest.approx(
            expected_bc * metrics["bc_loss"] - expected_q * metrics["q_pi"], abs=1e-6,
        )


@pytest.mark.parametrize("kind", ["constant", "warmup_cosine"])
def test_critic_lr_matches_online_and_offline_and_resumes_at_the_same_update(recipe, kind):
    lr = 2e-4
    spec = {"type": kind}
    if kind == "warmup_cosine":
        spec.update(total_steps=6, warmup_steps=2, min_lr=0.25 * lr)
    recipe["algorithm"].update(critic_lr=lr, critic_lr_schedule=spec)
    plan = _build(recipe)
    from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager

    def optimizer():
        return torch.optim.Adam([torch.nn.Parameter(torch.ones(1))], lr=lr)

    online, offline, restored = (optimizer() for _ in range(3))
    optim_config = OmegaConf.create(plan["actor"]["critic_optim"])
    assert {
        key: optim_config[key] for key in critic_lr_optim_fields(plan["algorithm"])
    } == critic_lr_optim_fields(plan["algorithm"])
    assert plan["actor"]["optim"]["lr_scheduler"] == "torch_constant"
    online_lr = FSDPModelManager.build_lr_scheduler(None, online, optim_config)
    offline_lr = build_critic_lr_scheduler(offline, recipe["algorithm"])
    restored_lr = build_critic_lr_scheduler(restored, plan["algorithm"])
    for step in range(9):
        if kind == "constant":
            multiplier = 1.0
        elif step <= 2:
            multiplier = (step + 1) / 3
        else:
            phase = min(step - 2, 4) / 4
            multiplier = 0.25 + 0.75 * (1 + math.cos(math.pi * phase)) / 2
        assert offline.param_groups[0]["lr"] == pytest.approx(multiplier * lr)
        assert offline.param_groups[0]["lr"] == online.param_groups[0]["lr"]
        if step == 3:
            restored.load_state_dict(offline.state_dict())
            restored_lr.load_state_dict(offline_lr.state_dict())
        if step >= 3:
            assert restored.param_groups[0]["lr"] == offline.param_groups[0]["lr"]
            restored.step()
            restored_lr.step()
        for optim, scheduler in ((online, online_lr), (offline, offline_lr)):
            optim.step()
            scheduler.step()


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("input_projection", {"z_dim": 128, "action_dim": 128}, "proprio_dim"),
        ("input_projection", {**PROJECTION, "z_dim": True}, "z_dim"),
        ("output_activation", "tanh", r"algorithm\.output_activation is retired"),
        ("critic_input_projection", None, r"algorithm\.critic_input_projection is retired"),
        ("action_std", [0.002] * 14, r"algorithm\.action_std is retired"),
        ("critic_lr_schedule", {"type": "constant", "warmup_steps": 10}, "warmup_steps"),
        ("critic_lr_schedule", {"type": "warmup_cosine", "total_steps": 1, "warmup_steps": 1}, "warmup_steps"),
        ("actor_weight_schedule", {**WEIGHTS, "update_unit": "actor_updates"}, "update_unit"),
        ("actor_weight_schedule", {**WEIGHTS, "ramp_updates": 0}, "ramp_updates"),
    ],
)
def test_warmup_source_validation_rejects_ambiguous_options(recipe, key, value, message):
    owner = recipe["model"]["config"]["model"]["rlt_head"]["critic"] if key == "input_projection" else recipe["algorithm"]
    owner[key] = value
    with pytest.raises(ValueError, match=message):
        validate_rl_config(recipe)


def test_model_projection_and_algorithm_schedule_conflicts_are_rejected(recipe):
    base = _build(recipe)
    assert base["actor"]["model"]["head_component"]["critic_input_projection"] is None
    assert base["actor"]["critic_optim"]["lr_scheduler"] == "torch_constant"
    del recipe["model"]["config"]["model"]["rlt_head"]["actor"]["action_std"]
    assert _build(recipe)["contract_digest"] == base["contract_digest"]

    recipe["algorithm"]["actor_weight_schedule"] = WEIGHTS
    recipe["training"]["online_ramp_updates"] = 10
    with pytest.raises(ValueError, match="conflicts with legacy"):
        validate_rl_config(recipe)
    del recipe["training"]["online_ramp_updates"]
    recipe["model"]["config"]["model"]["rlt_head"]["critic"]["input_projection"] = PROJECTION
    recipe["algorithm"]["critic_input_normalization"] = "actor_stats_v1"
    with pytest.raises(ValueError, match="cannot be combined"):
        validate_rl_config(recipe)
