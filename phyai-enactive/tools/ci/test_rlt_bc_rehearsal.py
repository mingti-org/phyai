"""Actor-only rehearsal contracts; CPU tests do not certify FSDP behavior."""

from copy import deepcopy

import pytest
import torch
from omegaconf import OmegaConf

pytest.importorskip("rlinf")
from enactive.training.rl.algorithms.rlt_ac import NativeRLTMaskedLoss
from enactive.training.rl.algorithms.rlt_config import validate_bc_rehearsal
from enactive.training.rl.common.rlt_offline_data import (
    RLTFeatureDataset,
    feature_selection_identity,
    rehearsal_dataset,
    collate_features,
)
from enactive.training.rl.common.rlt_journal import contract_digest
from enactive.training.rl.rlinf.rlt_config import resume_contracts
from rlinf.models.embodiment.base_policy import ForwardType
from tools.ci.test_rlt_critic_normalization import calibrated, observations
from tools.ci.test_rlt_offline_initialization import actor_config, feature_cache  # noqa: F401


@pytest.mark.parametrize("value", [True, False, None, "0.5", -0.1, 1.1, float("nan"), float("inf")])
def test_invalid_fraction(value):
    with pytest.raises(ValueError):
        validate_bc_rehearsal({"bc_rehearsal_fraction": value}, {})


@pytest.mark.parametrize(
    "algorithm,training",
    [
        ({}, {"bc_rehearsal_cache": "x"}),
        ({"bc_rehearsal_fraction": 0.5}, {}),
        ({"bc_rehearsal_fraction": 0.5}, {"bc_rehearsal_cache": "x"}),
        ({"bc_rehearsal_fraction": 0.5}, {"bc_rehearsal_cache": True, "actor_init_dir": "x"}),
    ],
)
def test_partial_configuration(algorithm, training):
    with pytest.raises(ValueError):
        validate_bc_rehearsal(algorithm, training)


def artifact(root):
    data = RLTFeatureDataset(root, ["0", "1", "2"])
    return dict(
        training_episodes=data.episode_ids,
        validation_episodes=["3"],
        training_data_identity=feature_selection_identity(data),
        digest="admitted-fixture",
        feature_cache_digest=data.manifest["digest"],
        feature=data.manifest["feature"],
        actor_config=data.manifest["actor_config"],
    )


def test_exact_training_identity_and_immutable_loading(feature_cache):  # noqa: F811
    init = artifact(feature_cache)
    state = torch.get_rng_state().clone()
    data, identity = rehearsal_dataset(str(feature_cache), init)
    batch = collate_features([data[i] for i in range(len(data))])
    assert torch.equal(state, torch.get_rng_state())
    assert len(data) == 9 and identity["training"]["episodes"] == ["0", "1", "2"]
    assert batch["obs"]["z_rl"].shape == (9, 4)
    for key in ["feature_cache_digest", "feature", "actor_config", "training_data_identity"]:
        bad = deepcopy(init)
        bad[key] = "wrong"
        with pytest.raises((ValueError, AttributeError)):
            rehearsal_dataset(str(feature_cache), bad)
    bad = deepcopy(init)
    bad["training_episodes"] = ["0", "1", "2", "3"]
    with pytest.raises(ValueError):
        rehearsal_dataset(str(feature_cache), bad)
    row = feature_cache / data.entries[0]["file"]
    row.write_bytes(b"changed")
    with pytest.raises(ValueError, match="identity"):
        rehearsal_dataset(str(feature_cache), init)


def worker(fraction):
    w = NativeRLTMaskedLoss()
    w.model = calibrated()
    w.cfg = OmegaConf.create(
        {
            "algorithm": {"bc_rehearsal_fraction": fraction, "reference_dropout_prob": 0.25},
            "training": {"online_ramp_updates": 20},
            "actor": {"model": {"native_actor": w.model.actor.config if hasattr(w.model.actor, "config") else {}}},
        }
    )
    from tools.ci.test_rlt_critic_normalization import actor_config as config

    w.cfg.actor.model.native_actor = config()
    w.update_step = 4
    obs = observations()
    w.bc_rehearsal_data = {"obs": {k: v for k, v in obs.items() if k != "valid_mask"}, "valid_mask": obs["valid_mask"]}
    return w, obs


def online(w, obs):
    w._rlt_valid_mask = obs["valid_mask"]
    pi, _, _ = w.model(
        forward_type=ForwardType.SAC,
        obs=w._sampling_observation(obs),
        apply_reference_dropout=True,
        reference_dropout_prob=0.25,
    )
    return pi, w._ref_chunk(obs)


def test_disabled_exact_loss_gradients_rng():
    w, obs = worker(0)
    pi, ref = online(w, obs)
    state = torch.get_rng_state().clone()
    actual, metrics = w._bc_metrics(pi, ref, ref, None)
    expected, expected_metrics = w._reference_bc_metrics(pi, ref, ref, None)
    assert torch.equal(actual, expected) and metrics == expected_metrics
    assert torch.equal(state, torch.get_rng_state())
    assert all(
        torch.equal(a, b)
        for a, b in zip(
            torch.autograd.grad(actual, w.model.actor.parameters(), retain_graph=True),
            torch.autograd.grad(expected, w.model.actor.parameters()),
            strict=True,
        )
    )


def test_masked_mixture_gradient_rng_resume_actor_only_cache_unchanged():
    w, obs = worker(0.5)
    cache = deepcopy(w.bc_rehearsal_data)
    pi, ref = online(w, obs)
    state = torch.get_rng_state().clone()
    actual, metrics = w._bc_metrics(pi, ref, ref, None)
    after = torch.get_rng_state().clone()
    torch.set_rng_state(state)
    ids = torch.randint(len(cache["valid_mask"]), (len(pi),), device="cpu")
    robs = {k: v[ids] for k, v in cache["obs"].items()}
    valid = cache["valid_mask"][ids]
    robs = {**w._sampling_observation(robs), "valid_mask": valid}
    rp, _, _ = w.model(
        forward_type=ForwardType.SAC, obs=robs, apply_reference_dropout=True, reference_dropout_prob=0.25
    )
    target = w._ref_chunk(robs).reshape_as(rp)
    expected_offline = ((rp - target).square().reshape(len(pi), 3, 2) * valid[..., None]).sum() / (valid.sum() * 2)
    expected_online, _ = w._reference_bc_metrics(pi, ref, ref, None)
    expected = 0.5 * expected_online + 0.5 * expected_offline
    assert torch.equal(actual, expected) and torch.equal(after, torch.get_rng_state())
    ga = torch.autograd.grad(actual, list(w.model.parameters()), retain_graph=True, allow_unused=True)
    gb = torch.autograd.grad(expected, list(w.model.parameters()), allow_unused=True)
    for (name, _), a, b in zip(w.model.named_parameters(), ga, gb, strict=True):
        if name.startswith("actor."):
            assert torch.equal(a, b)
        else:
            assert a is None and b is None
    assert w._rlt_valid_mask is obs["valid_mask"]
    assert metrics["bc_rehearsal_rows"] == 23
    for k in cache["obs"]:
        assert torch.equal(cache["obs"][k], w.bc_rehearsal_data["obs"][k])
    assert torch.equal(cache["valid_mask"], w.bc_rehearsal_data["valid_mask"])


@pytest.mark.parametrize("change", ["fraction", "identity", "disable"])
def test_resume_rejects_rehearsal_changes_even_schedule_override(tmp_path, change):
    old = {"algorithm": {"bc_rehearsal_fraction": 0.5}, "bc_rehearsal": {"training": "fixed"}}
    (tmp_path / "complete").touch()
    torch.save({"contract": contract_digest(old), "contract_payload": old}, tmp_path / "runner.pt")
    new = deepcopy(old)
    if change == "fraction":
        new["algorithm"]["bc_rehearsal_fraction"] = 0.25
    elif change == "identity":
        new["bc_rehearsal"]["training"] = "other"
    else:
        new = {"algorithm": {}}
    with pytest.raises(ValueError, match="must match"):
        resume_contracts(new, {"resume_dir": str(tmp_path), "resume_allow_schedule_change": True})


def test_explicit_zero_preserves_composed_contract(tmp_path):
    from pathlib import Path
    from tools.ci.test_rlt_resume import _config
    from enactive.training.rl.launcher import build_rlinf_config

    cfg = _config(tmp_path)

    def build():
        return build_rlinf_config(
            cfg, config_path=tmp_path / "run.yaml", rlinf_root=Path("third_party/RLinf"), evaluate=False
        )

    old = build()
    cfg["algorithm"]["bc_rehearsal_fraction"] = 0
    new = build()
    assert old["contract"] == new["contract"]
    assert old["contract_digest"] == new["contract_digest"]
    assert "bc_rehearsal_fraction" not in new["algorithm"]


@pytest.mark.parametrize("full_mask", [False, True])
def test_complete_native_actor_objective_and_online_q_unchanged(full_mask, monkeypatch):
    from rlinf.workers.actor.fsdp_rlt_ac_policy_worker import RLTACLossMixin

    monkeypatch.setattr(RLTACLossMixin, "forward_actor", RLTACLossMixin.forward_actor.__wrapped__)
    w, obs = worker(0.5)
    w.cfg.algorithm.update({"bc_weight": 5.0, "q_weight": 0.03})
    w.cfg.actor.model.update({"num_action_chunks": 3, "action_dim": 2})
    if full_mask:
        obs["valid_mask"].fill_(True)
    batch = {
        "curr_obs": obs,
        "actions": torch.zeros(23, 6),
        "forward_inputs": {"valid_mask": obs["valid_mask"]},
        "rewards": torch.ones(23, 3),
    }
    reward_before = batch["rewards"].clone()
    state = torch.get_rng_state().clone()
    loss, entropy, metrics = w.forward_actor(batch)
    assert float(loss.detach()) == pytest.approx(
        -0.03 * metrics["q_pi"] + 5 * metrics["bc_mixture_loss"], rel=1e-6, abs=1e-7
    )
    assert metrics["bc_mixture_loss"] == pytest.approx(0.5 * (metrics["bc_online_loss"] + metrics["bc_rehearsal_loss"]))
    assert w._rlt_valid_mask is None and torch.equal(batch["rewards"], reward_before)
    torch.set_rng_state(state)
    w.cfg.algorithm.bc_rehearsal_fraction = 0
    _, entropy_old, baseline = w.forward_actor(batch)
    assert torch.equal(entropy, entropy_old)
    assert metrics["q_pi"] == baseline["q_pi"]
    assert metrics["bc_online_loss"] == baseline["bc_loss"]


def test_rehearsal_exception_restores_online_mask(monkeypatch):
    w, obs = worker(0.5)
    pi, ref = online(w, obs)
    original = w._reference_bc_metrics
    calls = 0

    def checked(*args):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("auxiliary BC failed")
        return original(*args)

    monkeypatch.setattr(w, "_reference_bc_metrics", checked)
    with pytest.raises(RuntimeError, match="auxiliary"):
        w._bc_metrics(pi, ref, ref, None)
    assert w._rlt_valid_mask is obs["valid_mask"]
