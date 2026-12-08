"""Immutable initial-actor BC targets; CPU contracts, not FSDP certification."""

from copy import deepcopy
from pathlib import Path
import random

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

pytest.importorskip("rlinf")
from enactive.modeling.models.common.rlt_initialization import export_actor_initialization
from enactive.training.rl.algorithms.rlt_config import validate_bc_target
from enactive.training.rl.common.rlt_journal import contract_digest
from enactive.training.rl.rlinf.rlt_config import resume_contracts
from tools.ci.test_rlt_bc_rehearsal import worker


def admitted_worker(tmp_path, fraction=0.5):
    w, obs = worker(fraction)
    cfg = OmegaConf.to_container(w.cfg.actor.model.native_actor, resolve=True)
    root = tmp_path / "original"
    artifact = export_actor_initialization(
        w.model.actor,
        root,
        actor_config=cfg,
        feature={"fixture": True},
        training_episodes=["train"],
        validation_episodes=["holdout"],
        validation={"episode_ids": ["holdout"], "passed": True, "checks": {"fixture": True}},
    )
    w.cfg.algorithm.bc_target_source = "initial_actor"
    w.cfg.training.update(actor_init_dir=str(root), actor_init_digest=artifact["digest"])
    w.initialize_bc_target("cpu")
    return w, obs


@pytest.mark.parametrize("source", [True, False, None, "", "mean", 1])
def test_invalid_source(source):
    with pytest.raises(ValueError, match="bc_target_source"):
        validate_bc_target({"bc_target_source": source}, {})


def test_missing_anchor_and_disabled_no_loading(monkeypatch):
    for value in (None, "", True):
        with pytest.raises(ValueError, match="actor_init_dir"):
            validate_bc_target({"bc_target_source": "initial_actor"}, {"actor_init_dir": value})
    w, _ = worker(0)

    def fail(*args, **kwargs):
        raise AssertionError("default must not load any anchor")

    monkeypatch.setattr("enactive.modeling.models.common.rlt_initialization.load_actor_initialization", fail)
    before = torch.get_rng_state().clone()
    w.initialize_bc_target("cpu")
    assert torch.equal(before, torch.get_rng_state()) and w.bc_target_receipt() is None


def test_original_reload_rng_frozen_and_model_export_unchanged(tmp_path):
    w, obs = admitted_worker(tmp_path)
    original = w._ref_chunk(obs).clone()
    receipt = w.bc_target_receipt()
    exported = deepcopy(w.model.state_dict())
    with torch.no_grad():
        w.model.actor.actor_mean.bias.add_(0.3)
    cpu = torch.get_rng_state().clone()
    py, npstate = random.getstate(), np.random.get_state()
    w.initialize_bc_target("cpu")  # Resume must reload ORIGINAL component, not learner.
    assert torch.equal(cpu, torch.get_rng_state()) and random.getstate() == py
    assert np.array_equal(np.random.get_state()[1], npstate[1])
    assert torch.equal(original, w._ref_chunk(obs)) and receipt == w.bc_target_receipt()
    assert not torch.equal(w.model.actor(obs, deterministic=True).flatten(1), original)
    assert set(w.model.state_dict()) == set(exported)
    assert not any("bc_target" in key for key in w.model.state_dict())
    assert not set(map(id, w.bc_target_actor.parameters())) & set(map(id, w.model.parameters()))
    assert all(not p.requires_grad and p.grad is None for p in w.bc_target_actor.parameters())
    with torch.no_grad():
        w.bc_target_actor.actor_mean.bias.add_(1)
    with pytest.raises(ValueError, match="tensors changed"):
        w.bc_target_receipt()


def test_tamper_and_mismatched_original_identity(tmp_path):
    w, _ = admitted_worker(tmp_path)
    w.cfg.training.actor_init_digest = "wrong"
    before = torch.get_rng_state().clone()
    with pytest.raises(ValueError, match="identity changed"):
        w.initialize_bc_target("cpu")
    assert torch.equal(before, torch.get_rng_state())
    (tmp_path / "original/actor.safetensors").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="digest differs"):
        w.initialize_bc_target("cpu")


@pytest.mark.parametrize("full_mask", [False, True])
def test_actual_stochastic_objective_mixture_mask_and_anchor_gradients(tmp_path, monkeypatch, full_mask):
    from rlinf.workers.actor.fsdp_rlt_ac_policy_worker import RLTACLossMixin

    monkeypatch.setattr(RLTACLossMixin, "forward_actor", RLTACLossMixin.forward_actor.__wrapped__)
    w, obs = admitted_worker(tmp_path)
    w.cfg.algorithm.update(bc_weight=5.0, q_weight=0.03)
    w.cfg.actor.model.update(num_action_chunks=3, action_dim=2)
    if full_mask:
        obs["valid_mask"].fill_(True)
    obs_before = deepcopy(obs)
    receipt = w.bc_target_receipt()
    teacher_target = w.model.actor.reference(obs).flatten(1)
    initial_target = w._ref_chunk(obs)
    assert torch.equal(initial_target, w.model.actor(obs, deterministic=True).flatten(1))
    assert not torch.equal(initial_target, teacher_target)
    batch = {
        "curr_obs": obs,
        "actions": torch.zeros(23, 6),
        "forward_inputs": {"valid_mask": obs["valid_mask"]},
        "rewards": torch.ones(23, 3),
    }
    before = torch.get_rng_state().clone()
    loss, _, metrics = w.forward_actor(batch)
    after = torch.get_rng_state().clone()
    assert metrics["bc_target_initial_actor"] == 1
    assert metrics["reference_normalized_mae"] == metrics["bc_teacher_normalized_mae"]
    assert metrics["bc_anchor_normalized_mae"] != metrics["bc_teacher_normalized_mae"]
    assert metrics["bc_online_loss"] > 0  # Student is still stochastic/dropout, not a mean-forward substitution.
    assert metrics["bc_mixture_loss"] == pytest.approx(0.5 * (metrics["bc_online_loss"] + metrics["bc_rehearsal_loss"]))
    assert float(loss.detach()) == pytest.approx(-0.03 * metrics["q_pi"] + 5 * metrics["bc_mixture_loss"], abs=1e-6)
    assert "rehearsal_bc_anchor_normalized_mae" in metrics and "rehearsal_bc_teacher_normalized_mae" in metrics
    loss.backward()
    assert any(p.grad is not None for p in w.model.actor.parameters())
    assert all(p.grad is None for p in w.bc_target_actor.parameters())
    assert w.bc_target_receipt() == receipt
    assert all(torch.equal(obs[key], obs_before[key]) for key in obs)
    assert torch.equal(batch["rewards"], torch.ones_like(batch["rewards"]))
    assert w._rlt_valid_mask is None and w._bc_teacher_reference is None
    # Same stochastic draws and Q; only BC target changes.
    torch.set_rng_state(before)
    w.cfg.algorithm.bc_target_source = "reference"
    _, _, teacher_metrics = w.forward_actor(batch)
    assert torch.equal(after, torch.get_rng_state())
    assert metrics["q_pi"] == teacher_metrics["q_pi"]
    assert metrics["bc_mixture_loss"] != teacher_metrics["bc_mixture_loss"]


def test_explicit_reference_preserves_composed_default(tmp_path):
    from tools.ci.test_rlt_resume import _config
    from enactive.training.rl.launcher import build_rlinf_config

    cfg = _config(tmp_path)

    def build():
        return build_rlinf_config(
            cfg, config_path=tmp_path / "run.yaml", rlinf_root=Path("third_party/RLinf"), evaluate=False
        )

    old = build()
    cfg["algorithm"]["bc_target_source"] = "reference"
    new = build()
    assert old["contract"] == new["contract"] and old["contract_digest"] == new["contract_digest"]
    assert "bc_target_source" not in new["algorithm"] and "bc_target" not in new["contract"]


@pytest.mark.parametrize("change", ["mode", "identity"])
@pytest.mark.parametrize("allow", [False, True])
def test_resume_rejects_target_or_identity_change(tmp_path, change, allow):
    old = {
        "algorithm": {"bc_target_source": "initial_actor"},
        "bc_target": {"source": "initial_actor", "initialization": "original"},
    }
    (tmp_path / "complete").touch()
    torch.save({"contract": contract_digest(old), "contract_payload": old}, tmp_path / "runner.pt")
    assert resume_contracts(old, {"resume_dir": str(tmp_path)}) == [contract_digest(old)]
    new = deepcopy(old)
    if change == "mode":
        new = {"algorithm": {}}
    else:
        new["bc_target"]["initialization"] = "other"
    with pytest.raises(ValueError, match="Contract differs|must match"):
        resume_contracts(new, {"resume_dir": str(tmp_path), "resume_allow_schedule_change": allow})


def test_native_receipt_missing_tampered_and_disabled_rejected(tmp_path):
    w, _ = admitted_worker(tmp_path)
    receipt = w.bc_target_receipt()
    w.validate_bc_target_receipt(deepcopy(receipt))
    for bad in (
        None,
        {**receipt, "initialization": "other"},
        {**receipt, "tensor_digest": "changed"},
        {**receipt, "frozen": False},
    ):
        with pytest.raises(ValueError, match="Snapshot BC target"):
            w.validate_bc_target_receipt(bad)
    w.cfg.algorithm.bc_target_source = "reference"
    w.validate_bc_target_receipt(None)
    with pytest.raises(ValueError, match="Snapshot BC target"):
        w.validate_bc_target_receipt(receipt)


def test_enabled_compose_binds_actual_anchor_identity(tmp_path, monkeypatch):
    from tools.ci.test_rlt_resume import _config
    from enactive.training.rl.launcher import build_rlinf_config

    cfg = _config(tmp_path)
    cfg["algorithm"]["bc_target_source"] = "initial_actor"
    cfg["training"]["actor_init_dir"] = str(tmp_path / "component")

    def admitted(path, *, feature=None, actor_config=None):
        return {"digest": "admitted-identity", "actor_config": dict(actor_config or {})}

    monkeypatch.setattr("enactive.modeling.models.common.rlt_initialization.validate_actor_initialization", admitted)
    value = build_rlinf_config(
        cfg, config_path=tmp_path / "run.yaml", rlinf_root=Path("third_party/RLinf"), evaluate=False
    )
    assert value["contract"]["bc_target"] == {"source": "initial_actor", "initialization": "admitted-identity"}
    assert value["training"]["actor_init_digest"] == "admitted-identity"


def test_actual_worker_restore_checks_receipt_before_checkpoint(tmp_path, monkeypatch):
    from enactive.training.rl.rlinf.rlt_workers import EnactiveRLTActorWorker, RLTACFSDPPolicy
    from enactive.training.rl.rlinf.rlt_workers import rng_state
    from types import SimpleNamespace

    source, _ = admitted_worker(tmp_path)
    w = object.__new__(EnactiveRLTActorWorker)
    w.cfg = source.cfg
    w.cfg.accepted_contracts = ["native"]
    w.bc_target_actor = source.bc_target_actor
    w._bc_target_digest = source._bc_target_digest
    w.device = "cpu"
    w.replay_buffer = SimpleNamespace(random_generator=np.random.RandomState(4))
    w.tracking = SimpleNamespace(update=lambda *a, **kw: None)
    monkeypatch.setattr(w, "status", lambda: {"restored": True})
    loaded = []
    monkeypatch.setattr(RLTACFSDPPolicy, "load_checkpoint", lambda self, directory: loaded.append(directory))
    state = {
        "contract": "native",
        "update_step": 4,
        "ingested": [],
        "pending_updates": False,
        "rng": rng_state("cpu"),
        "replay_rng": w.replay_buffer.random_generator.get_state(),
    }
    for receipt in (None, {**w.bc_target_receipt(), "initialization": "other"}):
        torch.save({**state, "bc_target": receipt}, tmp_path / "native_state.pt")
        with pytest.raises(ValueError, match="Snapshot BC target"):
            w.load_state(tmp_path)
        assert not loaded
    torch.save({**state, "bc_target": w.bc_target_receipt()}, tmp_path / "native_state.pt")
    assert w.load_state(tmp_path) == {"restored": True}
    assert len(loaded) == 1
    w.cfg.algorithm.bc_target_source = "reference"
    torch.save(state, tmp_path / "native_state.pt")
    assert w.load_state(tmp_path) == {"restored": True}  # Old native schema has no receipt.
    assert len(loaded) == 2
