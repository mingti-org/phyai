"""Strict opt-in stationary BC control checks
no learning claim or GPU fixture."""

from copy import deepcopy

import pytest
import torch

from tools.ci import pi05_rlt_e2e_checks as checks
from enactive.training.rl.common.rlt_assets import tensor_digest


def contract():
    return {
        "initialization": "original",
        "algorithm": {
            "q_weight": 0.0,
            "bc_weight": 5.0,
            "bc_prediction_source": "mean",
            "bc_target_source": "initial_actor",
            "reference_dropout_prob": 0.0,
        },
        "bc_target": {"source": "initial_actor", "initialization": "original"},
    }


@pytest.mark.parametrize(
    "key,value",
    [
        ("q_weight", 0.03),
        ("bc_weight", 0),
        ("bc_weight", -1),
        ("bc_prediction_source", "sampled"),
        ("bc_target_source", "reference"),
        ("reference_dropout_prob", 0.1),
    ],
)
def test_stationary_contract_rejects_wrong_objective(key, value):
    cfg = contract()
    cfg["algorithm"][key] = value
    with pytest.raises((AssertionError, ValueError)):
        checks._validate_stationary_actor_contract(cfg, 0.0, 0)


def test_stationary_contract_fresh_explicit_only():
    checks._validate_stationary_actor_contract(contract(), 0.0, 0)
    for q, start in ((0.03, 0), (0.0, 1)):
        with pytest.raises((AssertionError, ValueError)):
            checks._validate_stationary_actor_contract(contract(), q, start)
    for anchor in (
        {},
        {"source": "reference", "initialization": "original"},
        {"source": "initial_actor", "initialization": ""},
    ):
        cfg = contract()
        cfg["bc_target"] = anchor
        with pytest.raises((AssertionError, ValueError)):
            checks._validate_stationary_actor_contract(cfg, 0.0, 0)


def zero_step():
    return {
        "actor/bc_prediction_mean": 1.0,
        "actor/bc_target_initial_actor": 1.0,
        "sac/actor_loss": 0.0,
        "actor/grad_norm": 0.0,
        "actor/weighted_bc": 0.0,
        "actor/bc_loss": 0.0,
        "actor/weighted_q": 0.0,
    }


@pytest.mark.parametrize("key", list(zero_step()))
def test_every_stationary_metric_must_be_exact(key):
    row = zero_step()
    row[key] = 0.0 if key.endswith(("prediction_mean", "target_initial_actor")) else 1e-12
    with pytest.raises((AssertionError, ValueError)):
        checks._verify_actor_step(row, True)


def test_default_training_gate_not_relaxed():
    checks._verify_actor_step(zero_step(), True)
    with pytest.raises((AssertionError, ValueError)):
        checks._verify_actor_step(zero_step(), False)
    trained = zero_step()
    trained.update({"sac/actor_loss": 0.1, "actor/grad_norm": 0.2})
    checks._verify_actor_step(trained, False)
    with pytest.raises((AssertionError, ValueError)):
        checks._verify_actor_step(trained, True)


@pytest.mark.parametrize("field", ["state_sha256", "probe_sha256"])
def test_sync_requires_both_state_and_action_invariant_or_changed(field):
    old = {"state_sha256": "weights", "probe_sha256": "actions"}
    checks._verify_actor_sync(old, deepcopy(old), True)
    with pytest.raises((AssertionError, ValueError)):
        checks._verify_actor_sync(old, deepcopy(old), False)
    new = deepcopy(old)
    new[field] += "-changed"
    with pytest.raises((AssertionError, ValueError)):
        checks._verify_actor_sync(old, new, True)
    with pytest.raises((AssertionError, ValueError)):
        checks._verify_actor_sync(old, new, False)
    checks._verify_actor_sync(old, {k: v + "-changed" for k, v in old.items()}, False)


def snapshots(tmp_path):
    initial = {"mean.weight": torch.tensor([[0.2, -0.3]])}
    anchor = {
        "source": "initial_actor",
        "initialization": "original",
        "frozen": True,
        "tensor_digest": tensor_digest(initial),
    }
    for i in range(3):
        root = tmp_path / f"checkpoints/round-{i:06d}"
        (root / "actor/model_state_dict").mkdir(parents=True)
        (root / "complete").write_text("three-worker-rlt-v2\n")
        torch.save(
            {**{"actor." + k: v for k, v in initial.items()}, "q_head.weight": torch.tensor([float(i)])},
            root / "actor/model_state_dict/full_weights.pt",
        )
        torch.save({"bc_target": anchor}, root / "actor/native_state.pt")
    return initial, anchor


@pytest.mark.parametrize("mutation", ["none", "middle_actor", "anchor", "missing_complete", "digest"])
def test_all_native_rounds_and_original_digest(tmp_path, mutation):
    initial, anchor = snapshots(tmp_path)
    middle = tmp_path / "checkpoints/round-000001"
    if mutation == "middle_actor":
        path = middle / "actor/model_state_dict/full_weights.pt"
        state = torch.load(path, weights_only=False)
        state["actor.mean.weight"].add_(1e-6)
        torch.save(state, path)
    elif mutation == "anchor":
        torch.save({"bc_target": {**anchor, "initialization": "resumed-student"}}, middle / "actor/native_state.pt")
    elif mutation == "missing_complete":
        (middle / "complete").unlink()
    elif mutation == "digest":
        anchor["tensor_digest"] = "wrong"
    if mutation == "none":
        checks._verify_stationary_actor_checkpoints(tmp_path, 2, initial, anchor)
    else:
        with pytest.raises((AssertionError, ValueError, FileNotFoundError)):
            checks._verify_stationary_actor_checkpoints(tmp_path, 2, initial, anchor)
