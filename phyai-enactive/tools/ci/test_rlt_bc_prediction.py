"""Mean BC prediction contracts and real CPU objectives; not FSDP certification."""

from copy import deepcopy
from pathlib import Path

import pytest
import torch

pytest.importorskip("rlinf")
from rlinf.models.embodiment.base_policy import ForwardType
from enactive.training.rl.common.rlt_journal import contract_digest
from enactive.training.rl.rlinf.rlt_config import resume_contracts
from tools.ci.test_rlt_bc_target import admitted_worker
from tools.ci.test_rlt_bc_rehearsal import worker


@pytest.mark.parametrize("value", [True, False, None, "", 1, "deterministic"])
def test_invalid_prediction(value):
    from enactive.training.rl.algorithms.rlt_config import validate_bc_prediction

    with pytest.raises(ValueError):
        validate_bc_prediction({"bc_prediction_source": value, "reference_dropout_prob": 0})


def test_prediction_validation_dropout_default():
    from enactive.training.rl.algorithms.rlt_config import validate_bc_prediction

    assert validate_bc_prediction({}) == "sampled"
    assert validate_bc_prediction({"bc_prediction_source": "sampled"}) == "sampled"
    assert validate_bc_prediction({"bc_prediction_source": "mean", "reference_dropout_prob": 0}) == "mean"
    for dropout in (None, 0.1, 0.5):
        cfg = {"bc_prediction_source": "mean"}
        if dropout is not None:
            cfg["reference_dropout_prob"] = dropout
        with pytest.raises(ValueError):
            validate_bc_prediction(cfg)


def test_real_policy_default_rng_mean_gradient_and_rejections():
    w, obs = worker(0)
    state = torch.get_rng_state().clone()
    old = w.model(forward_type=ForwardType.SAC, obs=obs)[0]
    after = torch.get_rng_state().clone()
    torch.set_rng_state(state)
    explicit = w.model(forward_type=ForwardType.SAC, obs=obs, bc_prediction_source="sampled")[0]
    assert torch.equal(old, explicit) and torch.equal(after, torch.get_rng_state())
    mean = w.model(forward_type=ForwardType.SAC, obs=obs, bc_prediction_source="mean")[0]
    assert torch.equal(mean, w.model.actor(obs, deterministic=True).flatten(1))
    assert torch.equal(after, torch.get_rng_state())
    mean.square().mean().backward()
    assert any(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
        for p in w.model.actor.parameters()
    )
    for kwargs in (
        {"bc_prediction_source": "wrong"},
        {"bc_prediction_source": True},
        {"bc_prediction_source": "mean", "apply_reference_dropout": True, "reference_dropout_prob": 0.2},
    ):
        with pytest.raises(ValueError):
            w.model(forward_type=ForwardType.SAC, obs=obs, **kwargs)
    with pytest.raises(ValueError):
        w.model(forward_type=ForwardType.SAC_Q, obs=obs, actions=old, bc_prediction_source="mean")


def objective_worker(tmp_path, monkeypatch, full_mask, fraction):
    from rlinf.workers.actor.fsdp_rlt_ac_policy_worker import RLTACLossMixin

    method = RLTACLossMixin.forward_actor
    monkeypatch.setattr(RLTACLossMixin, "forward_actor", getattr(method, "__wrapped__", method))
    w, obs = admitted_worker(tmp_path, fraction)
    w.cfg.algorithm.update(reference_dropout_prob=0.0, bc_weight=5.0, q_weight=0.03)
    w.cfg.actor.model.update(num_action_chunks=3, action_dim=2)
    if full_mask:
        obs["valid_mask"].fill_(True)
    batch = {
        "curr_obs": obs,
        "actions": torch.zeros(23, 6),
        "forward_inputs": {"valid_mask": obs["valid_mask"]},
        "rewards": torch.ones(23, 3),
    }
    return w, obs, batch


@pytest.mark.parametrize("full_mask", [False, True])
@pytest.mark.parametrize("fraction", [0.0, 0.5])
def test_actual_objective_q_rng_cache_masks_and_anchor_zero(tmp_path, monkeypatch, full_mask, fraction):
    w, obs, batch = objective_worker(tmp_path, monkeypatch, full_mask, fraction)
    cache = deepcopy(w.bc_rehearsal_data)
    before = torch.get_rng_state().clone()
    sampled_loss, sampled_entropy, sampled = w.forward_actor(batch)
    after = torch.get_rng_state().clone()
    w.cfg.algorithm.bc_prediction_source = "mean"
    torch.set_rng_state(before)
    loss, entropy, metrics = w.forward_actor(batch)
    assert torch.equal(after, torch.get_rng_state())
    assert torch.equal(entropy, sampled_entropy)
    assert metrics["q_pi"] == sampled["q_pi"] and metrics["weighted_q"] == sampled["weighted_q"]
    assert sampled["bc_loss"] > 0 and metrics["bc_loss"] == 0
    assert float(loss.detach()) == pytest.approx(-0.03 * metrics["q_pi"], abs=1e-7)
    assert float(sampled_loss.detach()) != float(loss.detach())
    if fraction:
        for key in ("bc_rehearsal_index_min", "bc_rehearsal_index_max", "bc_rehearsal_index_sum"):
            assert metrics[key] == sampled[key]
        assert metrics["bc_online_loss"] == metrics["bc_rehearsal_loss"] == 0
    assert all(torch.equal(v, cache["obs"][k]) for k, v in w.bc_rehearsal_data["obs"].items())
    assert torch.equal(cache["valid_mask"], w.bc_rehearsal_data["valid_mask"])
    assert w._rlt_actor_obs is None and w._rlt_valid_mask is None
    # BC-only has exactly zero gradient at the initial anchor, then restores a perturbation.
    w.cfg.algorithm.q_weight = 0.0
    w.model.zero_grad(set_to_none=True)
    zero, _, _ = w.forward_actor(batch)
    zero.backward()
    assert all(p.grad is None or torch.count_nonzero(p.grad) == 0 for p in w.model.actor.parameters())
    with torch.no_grad():
        w.model.actor.actor_mean.bias.add_(0.1)
    w.model.zero_grad(set_to_none=True)
    changed, _, m = w.forward_actor(batch)
    changed.backward()
    assert m["bc_loss"] > 0 and w.model.actor.actor_mean.bias.grad.sum() > 0
    assert all(p.grad is None for p in w.bc_target_actor.parameters())
    # Independent mask-aware online loss using the real deterministic actor.
    prediction = w.model.actor(obs, deterministic=True)
    target = w.bc_target_actor(obs, deterministic=True)
    valid = obs["valid_mask"][..., None]
    expected = ((prediction - target).square() * valid).sum() / (valid.sum() * prediction.shape[-1])
    assert m["bc_online_loss" if fraction else "bc_loss"] == pytest.approx(float(expected.detach()), rel=1e-6, abs=1e-8)


def test_cleanup_on_failed_mean_forward(tmp_path, monkeypatch):
    w, _, batch = objective_worker(tmp_path, monkeypatch, False, 0.5)
    w.cfg.algorithm.bc_prediction_source = "mean"
    original = w.model.forward

    def fail(*args, **kwargs):
        if kwargs.get("bc_prediction_source") == "mean":
            raise RuntimeError("mean failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(w.model, "forward", fail)
    with pytest.raises(RuntimeError, match="mean failure"):
        w.forward_actor(batch)
    assert w._rlt_actor_obs is None and w._rlt_valid_mask is None and w._bc_teacher_reference is None


def test_explicit_sampled_canonical_default_and_mean_contract(tmp_path):
    from tools.ci.test_rlt_resume import _config
    from enactive.training.rl.launcher import build_rlinf_config

    cfg = _config(tmp_path)

    def build():
        return build_rlinf_config(
            cfg, config_path=tmp_path / "run.yaml", rlinf_root=Path("third_party/RLinf"), evaluate=False
        )

    old = build()
    cfg["algorithm"]["bc_prediction_source"] = "sampled"
    new = build()
    assert old["contract"] == new["contract"] and old["contract_digest"] == new["contract_digest"]
    assert "bc_prediction_source" not in new["algorithm"]
    cfg["algorithm"].update(bc_prediction_source="mean", reference_dropout_prob=0.0)
    mean = build()
    assert mean["contract"]["algorithm"]["bc_prediction_source"] == "mean"
    assert mean["contract_digest"] != old["contract_digest"]


@pytest.mark.parametrize("allow", [False, True])
@pytest.mark.parametrize("source,target", [("sampled", "mean"), ("mean", "sampled")])
def test_resume_rejects_prediction_mode_change(tmp_path, allow, source, target):
    def contract(mode):
        return {
            "algorithm": {
                "reference_dropout_prob": 0.0,
                **({"bc_prediction_source": mode} if mode != "sampled" else {}),
            }
        }

    old = contract(source)
    (tmp_path / "complete").touch()
    torch.save({"contract": contract_digest(old), "contract_payload": old}, tmp_path / "runner.pt")
    assert resume_contracts(old, {"resume_dir": str(tmp_path)}) == [contract_digest(old)]
    with pytest.raises(ValueError, match="Contract differs|must match"):
        resume_contracts(contract(target), {"resume_dir": str(tmp_path), "resume_allow_schedule_change": allow})
