"""Native critic coordinate contract; no task-success claims."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

pytest.importorskip("rlinf")
from enactive.training.rl.policies.rlt import RLTActorCritic
from enactive.training.rl.rlinf.rlt_workers import EnactiveRLTActorWorker
from enactive.training.rl.rlinf.rlt_config import resume_contracts
from enactive.training.rl.common.rlt_journal import contract_digest
from enactive.training.rl.config import validate_rl_config
from enactive.training.rl.launcher import build_rlinf_config
from rlinf.models.embodiment.base_policy import ForwardType
from tools.ci.test_rlt_resume import _config


def actor_config(normalized=True):
    return dict(
        z_dim=8,
        proprio_dim=2,
        action_dim=2,
        chunk_size=3,
        hidden_dim=16,
        input_normalization=normalized,
        action_std=[0.1, 0.1],
        action_encoding=dict(
            version="direct_affine_v1",
            scale=[1.0, 1.0],
            center=[0.0, 0.0],
            source_to_robot_scale=[1.0, 1.0],
            source_to_robot_offset=[0.0, 0.0],
        ),
    )


def calibrated():
    model = RLTActorCritic(actor_config())
    model.actor.z_mean.copy_(torch.linspace(-2, 2, 8))
    model.actor.z_std.copy_(torch.linspace(0.3, 0.8, 8))
    model.actor.proprio_mean.copy_(torch.tensor([1.0, -1.0]))
    model.actor.proprio_std.copy_(torch.tensor([0.3, 0.5]))
    return model


def observations():
    return dict(
        z_rl=torch.randn(23, 8),
        proprio=torch.randn(23, 2),
        ref_chunk=torch.randn(23, 3, 2),
        valid_mask=torch.tensor([[True, True, False]] * 23),
    )


def test_native_affine_forward_action_gradient_actor_export_and_rng():
    torch.manual_seed(113)
    raw = calibrated()
    normalized = deepcopy(raw)
    obs = observations()
    a = torch.randn(23, 3, 2, requires_grad=True)
    b = a.detach().clone().requires_grad_(True)
    rng = torch.get_rng_state().clone()
    actor_before = deepcopy(normalized.actor.state_dict())
    normalized.configure_critic_input_normalization("actor_stats_v1")
    assert torch.equal(rng, torch.get_rng_state())
    assert raw.state_dict().keys() == normalized.state_dict().keys()
    q = raw(ForwardType.SAC_Q, obs, a)
    qn = normalized(ForwardType.SAC_Q, obs, b)
    torch.testing.assert_close(q, qn, atol=1e-5, rtol=0)
    q.sum().backward()
    qn.sum().backward()
    torch.testing.assert_close(a.grad, b.grad, atol=2e-6, rtol=2e-5)
    assert torch.count_nonzero(b.grad[:, 2]) > 0  # Full request, not realized execution mask.
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in normalized.q_head.parameters())
    for key, value in actor_before.items():
        assert torch.equal(value, normalized.actor.state_dict()[key])
    # Rollout/export synchronizes the actor only, not critic coordinate metadata.
    worker = object.__new__(EnactiveRLTActorWorker)
    worker.model = normalized
    worker.device = torch.device("cpu")
    worker._strategy = SimpleNamespace(get_model_state_dict=lambda model, *args: model.state_dict())
    exported = worker.get_rollout_state_dict()
    assert set(exported) == set(actor_before)
    for key, value in exported.items():
        assert torch.equal(value, actor_before[key])
    torch.testing.assert_close(raw.actor(obs), normalized.actor(obs), atol=0, rtol=0)
    with pytest.raises(RuntimeError, match="already configured"):
        normalized.configure_critic_input_normalization("actor_stats_v1")


def test_none_is_bitwise_compatible_and_no_extra_state():
    torch.manual_seed(91)
    raw = calibrated()
    other = deepcopy(raw)
    rng = torch.get_rng_state().clone()
    other.configure_critic_input_normalization("none")
    assert torch.equal(rng, torch.get_rng_state())
    for key, value in raw.state_dict().items():
        assert torch.equal(value, other.state_dict()[key])
    obs = observations()
    a = torch.randn(23, 3, 2)
    torch.testing.assert_close(raw(ForwardType.SAC_Q, obs, a), other(ForwardType.SAC_Q, obs, a), rtol=0, atol=0)


def test_provider_initializes_both_native_models_and_resume_without_retransform(monkeypatch):
    from enactive.modeling.components.rlt.config import normalize_rlt_policy_model
    from enactive.training.rl.common.rlt_model_config import bind_episode_model
    from tools.ci.fixtures.rlt_model import tiny_rlt_model

    template = calibrated()
    state = deepcopy(template.actor.state_dict())
    init_actor = actor_config()
    model_yaml = tiny_rlt_model()
    model_yaml["model"]["rlt_head"]["actor"].update(hidden_dims=[16, 16, 16], action_std=init_actor["action_std"])
    selected_model = normalize_rlt_policy_model(model_yaml)
    head = bind_episode_model(selected_model, init_actor)
    bound_actor = head["actor_config"]
    bound_actor["input_normalization"] = init_actor["input_normalization"]

    def load(actor, path):
        actor.load_state_dict(state)
        return {"digest": "fixed"}

    monkeypatch.setattr("enactive.training.rl.rlinf.rlt_workers.load_actor_initialization", load)
    worker = object.__new__(EnactiveRLTActorWorker)
    worker.cfg = OmegaConf.create(
        dict(
            model=dict(config=dict(model=selected_model)),
            actor=dict(model=dict(native_actor=bound_actor, head_component=head)),
            contract=dict(model=selected_model, actor=bound_actor, head_component=head),
            algorithm=dict(critic_input_normalization="actor_stats_v1"),
            training=dict(actor_init_dir="component", actor_init_digest="fixed"),
        )
    )
    model = worker.model_provider_func()
    target = worker.model_provider_func()
    assert model.critic_initial_equivalence_max_abs_error < 1e-5
    assert target.critic_initial_equivalence_max_abs_error < 1e-5
    # Native init's tau=1 target copy then snapshot restore use unchanged state schema.
    target.load_state_dict(model.state_dict())
    obs = observations()
    a = torch.randn(23, 3, 2)
    torch.testing.assert_close(model(ForwardType.SAC_Q, obs, a), target(ForwardType.SAC_Q, obs, a), rtol=0, atol=0)
    saved = deepcopy(model.state_dict())
    worker.cfg.training.resume_dir = "snapshot"
    restored = worker.model_provider_func()
    assert not hasattr(restored, "critic_initial_equivalence_max_abs_error")
    restored.load_state_dict(saved)
    for key, value in saved.items():
        assert torch.equal(value, restored.state_dict()[key])
    torch.testing.assert_close(model(ForwardType.SAC_Q, obs, a), restored(ForwardType.SAC_Q, obs, a), rtol=0, atol=0)


@pytest.mark.parametrize("value", [True, False, None, 1, "bad"])
def test_public_validation_rejects_invalid_modes(tmp_path, value):
    cfg = _config(tmp_path)
    cfg["algorithm"]["critic_input_normalization"] = value
    with pytest.raises(ValueError, match="critic_input_normalization"):
        validate_rl_config(cfg)


def test_normalized_mode_requires_component(tmp_path):
    cfg = _config(tmp_path)
    cfg["algorithm"]["critic_input_normalization"] = "actor_stats_v1"
    with pytest.raises(ValueError, match="actor_init_dir"):
        validate_rl_config(cfg)
    with pytest.raises(ValueError, match="calibrated"):
        RLTActorCritic(actor_config(False)).configure_critic_input_normalization("actor_stats_v1")


def test_explicit_none_preserves_old_native_contract(tmp_path):
    cfg = _config(tmp_path)

    def build():
        return build_rlinf_config(
            cfg, config_path=tmp_path / "run.yaml", rlinf_root=Path("third_party/RLinf"), evaluate=False
        )

    old = build()
    cfg["algorithm"]["critic_input_normalization"] = "none"
    new = build()
    assert old["contract"] == new["contract"]
    assert "critic_input_normalization" not in new["contract"]["algorithm"]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("allow", [False, True])
def test_cross_mode_resume_rejected_even_schedule_override(tmp_path, reverse, allow):
    old = {"algorithm": {"update_epoch": 64}, "actor": {"same": True}}
    new = deepcopy(old)
    new["algorithm"]["critic_input_normalization"] = "actor_stats_v1"
    if reverse:
        old, new = new, old
    (tmp_path / "complete").touch()
    torch.save({"contract": contract_digest(old), "contract_payload": old}, tmp_path / "runner.pt")
    assert resume_contracts(old, {"resume_dir": str(tmp_path)}) == [contract_digest(old)]
    with pytest.raises(ValueError, match="Contract differs|Only updates_per_episode"):
        resume_contracts(new, {"resume_dir": str(tmp_path), "resume_allow_schedule_change": allow})


@pytest.mark.parametrize("normalized", [False, True])
def test_compose_requires_validated_normalized_actor_and_binds_mode(tmp_path, monkeypatch, normalized):
    cfg = _config(tmp_path)
    cfg["algorithm"]["critic_input_normalization"] = "actor_stats_v1"
    cfg["training"]["actor_init_dir"] = str(tmp_path / "component")

    def validate(path, *, feature=None, actor_config=None):
        return {"digest": "admitted", "actor_config": {**(actor_config or {}), "input_normalization": normalized}}

    monkeypatch.setattr("enactive.modeling.models.common.rlt_initialization.validate_actor_initialization", validate)

    def build():
        return build_rlinf_config(
            cfg, config_path=tmp_path / "run.yaml", rlinf_root=Path("third_party/RLinf"), evaluate=False
        )

    if normalized:
        result = build()
        assert result["contract"]["algorithm"]["critic_input_normalization"] == "actor_stats_v1"
        assert result["contract"]["initialization"] == "admitted"
    else:
        with pytest.raises(ValueError, match="validated calibrated"):
            build()


def test_bad_calibration_or_failed_equivalence_stops():
    model = calibrated()
    model.actor.z_std[0] = 0
    with pytest.raises(ValueError, match="positive scales"):
        model.configure_critic_input_normalization("actor_stats_v1")
    model = calibrated()
    model.q_head.qs[0].net[0].weight.data.fill_(float("nan"))
    with pytest.raises(RuntimeError, match="changed initial function"):
        model.configure_critic_input_normalization("actor_stats_v1")
