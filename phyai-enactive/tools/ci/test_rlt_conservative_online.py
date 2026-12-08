"""Regression coverage for grouped BC, admission and explicit transition import."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

pytest.importorskip("rlinf")

from enactive.modeling.models.common.rlt_actor import RLTActor
from enactive.modeling.models.common.rlt_imitation import grouped_reference_mse
from enactive.training.rl.algorithms.rlt_ac import NativeRLTMaskedLoss
from enactive.training.rl.common.rlt_guard import evaluate_guard
from enactive.training.rl.common.rlt_import import imported_episodes, prepare_replay_import, source_identity
from enactive.training.rl.common.rlt_journal import EpisodeJournal, contract_digest
from enactive.training.rl.algorithms.rlt_config import exploration_scale
from enactive.training.rl.launcher import build_rlinf_config
from enactive.training.rl.rlinf.rlt_workers import EnactiveRLTActorWorker
from tools.ci.test_rlt_resume import _config


def actor_config():
    return {
        "z_dim": 4,
        "proprio_dim": 2,
        "action_dim": 2,
        "chunk_size": 5,
        "hidden_dim": 8,
        "action_encoding": {
            "version": "chunk_anchor_v1",
            "delta_mask": [True, False],
            "scale": [0.8, 0.05],
            "center": [0.0, 0.05],
            "source_to_robot_scale": [1.0, 1.0],
            "source_to_robot_offset": [0.0, 0.0],
        },
    }


def test_grouped_bc_preserves_ratio_and_has_no_padding_gradient():
    error = torch.tensor([[[0.1, 0.2], [0.3, 0.4], [900.0, 900.0]]], requires_grad=True)
    valid = torch.tensor([[True, True, False]])
    groups = grouped_reference_mse(error, valid, torch.tensor([True, False]))
    loss = (128 * groups["joint"] + groups["gripper"]) / 129
    torch.testing.assert_close(groups["joint"], torch.tensor(0.05))
    torch.testing.assert_close(groups["gripper"], torch.tensor(0.10))
    loss.backward()
    assert error.grad[0, 2].abs().sum() == 0
    torch.testing.assert_close(error.grad[0, 0, 0] / error.grad[0, 0, 1], torch.tensor(64.0))


@pytest.mark.parametrize("length", [2, 5])
def test_online_grouped_bc_matches_shared_math_for_partial_and_full_chunks(length):
    worker = NativeRLTMaskedLoss()
    worker.cfg = OmegaConf.create(
        {
            "algorithm": {"bc_group_weights": {"joint": 128, "gripper": 1}},
            "actor": {"model": {"native_actor": actor_config()}},
        }
    )
    worker._rlt_valid_mask = (torch.arange(5) < length)[None]
    pi = torch.arange(10).float()[None] / 100
    ref = torch.zeros_like(pi)
    loss, metrics = NativeRLTMaskedLoss._bc_metrics(worker, pi, pi, ref, None)
    groups = grouped_reference_mse(pi.reshape(1, 5, 2), worker._rlt_valid_mask, torch.tensor([True, False]))
    torch.testing.assert_close(loss, (128 * groups["joint"] + groups["gripper"]) / 129)
    assert metrics["bc_joint_loss"] == pytest.approx(float(groups["joint"]))


@pytest.mark.parametrize("step,expected", [(0, 0.0), (31, 0.0), (32, 0.25 / 128), (159, 0.25), (200, 0.25)])
def test_sampling_warmup_ramp_boundaries(step, expected):
    config = {
        "online_ramp_updates": 128,
        "online_q_warmup_updates": 32,
        "online_exploration_max_scale": 0.25,
        "min_replay_episodes": 3,
    }
    assert exploration_scale(config, step) == expected
    assert exploration_scale(config, step, only_eval=True) == 0


def test_learner_actor_and_target_share_sampling_schedule(monkeypatch):
    training = {"online_ramp_updates": 128, "online_q_warmup_updates": 32, "online_exploration_max_scale": 0.25}
    worker = object.__new__(NativeRLTMaskedLoss)
    worker.cfg = OmegaConf.create({"training": training})
    worker.update_step = 32
    obs = {"proprio": torch.zeros(1, 2)}
    adapted = NativeRLTMaskedLoss._sampling_observation(worker, obs)
    assert adapted["_rlt_sampling_scale"] == 0.25 / 128 and "_rlt_sampling_scale" not in obs
    from rlinf.workers.actor.fsdp_rlt_ac_policy_worker import RLTACLossMixin

    monkeypatch.setattr(RLTACLossMixin, "_next_actions_for_critic_target", lambda self, value: value)
    worker._sampling_observation = lambda value: NativeRLTMaskedLoss._sampling_observation(worker, value)
    target = NativeRLTMaskedLoss._next_actions_for_critic_target(worker, obs)
    assert target["_rlt_sampling_scale"] == adapted["_rlt_sampling_scale"]


def _build(config, tmp_path):
    return build_rlinf_config(
        config, config_path=tmp_path / "run.yaml", rlinf_root=Path("third_party/RLinf"), evaluate=False,
    )


def source_fixture(tmp_path, *, reliable=True, source="actor"):
    contract = _build(_config(tmp_path), tmp_path)["contract"]
    journal = EpisodeJournal(tmp_path / "journal")
    journal.begin("ep", {"contract": contract_digest(contract), "policy_version": 0})
    journal.append("ep", 0, {"valid_count": contract["actor"]["chunk_size"], "source": source, "q_eligible": True})
    journal.finalize("ep", "success", reliable=reliable)
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "complete").write_text("ok")
    torch.save(
        {"contract": contract_digest(contract), "contract_payload": contract, "journal_dir": str(journal.root)},
        snapshot / "runner.pt",
    )
    return contract, snapshot, journal


@pytest.mark.parametrize("source", ["actor", "vla"])
def test_transition_import_allows_algorithm_change_without_restoring_checkpoint(tmp_path, source):
    old, snapshot, journal = source_fixture(tmp_path, source=source)
    current = deepcopy(old)
    current["algorithm"]["reference_dropout_prob"] = 0
    current["initialization"] = "new-policy-same-action-contract"
    manifest = prepare_replay_import({"snapshot": str(snapshot), "episode_ids": ["ep"]}, current)
    originals = {p.name: p.read_bytes() for p in (journal.root / "ep").iterdir()}
    values = list(imported_episodes(manifest))
    assert len(values) == 1 and len(values[0][2]) == 1
    assert values[0][2][0]["rewards"][-1] == 1
    assert values[0][2][0]["source"] == source
    assert originals == {p.name: p.read_bytes() for p in (journal.root / "ep").iterdir()}
    current["actor"]["action_encoding"]["scale"][0] = 0.4
    with pytest.raises(ValueError, match="immutable actor"):
        source_identity(snapshot, current)


@pytest.mark.parametrize("semantics", [None, "confirmed_actor_transitions", "confirmed_model_transitions"])
def test_replay_import_rejects_old_semantics_with_valid_snapshot_digest(tmp_path, semantics):
    current, snapshot, _ = source_fixture(tmp_path)
    saved = torch.load(snapshot / "runner.pt", weights_only=False)
    old = saved["contract_payload"]
    if semantics is None:
        old.pop("replay_semantics")
    else:
        old["replay_semantics"] = semantics
    saved["contract"] = contract_digest(old)
    torch.save(saved, snapshot / "runner.pt")
    with pytest.raises(ValueError, match="immutable replay_semantics"):
        source_identity(snapshot, current)


def test_transition_import_refuses_unreliable_or_changed_data(tmp_path):
    contract, snapshot, journal = source_fixture(tmp_path, reliable=False)
    with pytest.raises(ValueError, match="reliable"):
        prepare_replay_import({"snapshot": str(snapshot), "episode_ids": ["ep"]}, contract)
    torch.save({"outcome": "success", "reliable": True}, journal.root / "ep/outcome.pt")
    manifest = prepare_replay_import({"snapshot": str(snapshot), "episode_ids": ["ep"]}, contract)
    (journal.root / "ep/extra.txt").write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        list(imported_episodes(manifest))


def test_guard_detects_group_regression_even_when_absolute_gates_pass(monkeypatch):
    import enactive.training.rl.common.rlt_guard as module

    result = {
        "passed": True,
        "metrics": {"per_dimension_mae": [0.003, 0.001], "per_dimension_second_diff_rad": [0.003, 0.001]},
    }
    monkeypatch.setattr(module, "evaluate_actor", lambda *a, **k: deepcopy(result))
    spec = {"thresholds": {}, "joint_groups": {"joint": [0]}, "relative_tolerance": 0.1, "absolute_floor_rad": 0.001}
    baseline = {"datasets": {"fixed": {"groups": {"joint": {"joint_mae_rad": 0.001, "second_diff_rad": 0.001}}}}}
    report = evaluate_guard(None, {"fixed": None}, spec, baseline)
    assert not report["passed"]
    assert not any(report["datasets"]["fixed"]["nonregression_checks"].values())


def test_failed_admission_keeps_accepted_weights_and_pauses_further_updates(tmp_path, monkeypatch):
    import enactive.training.rl.common.rlt_guard as module

    worker = object.__new__(EnactiveRLTActorWorker)
    worker.cfg = OmegaConf.create(
        {
            "training": {"candidate_guard": {}, "candidate_guard_digest": "fixed"},
            "runner": {"logger": {"log_path": str(tmp_path)}},
            "contract_digest": "current",
        }
    )
    worker.candidate_pending = True
    worker.update_step = 8
    worker.accepted_version = 0
    worker.accepted_actor = {"weight": torch.tensor([1.0])}
    worker.training_paused = False
    worker.guard_data = {}
    worker.guard_baseline = {}
    worker._cpu_candidate_actor = lambda: None
    worker._candidate_actor_state = lambda: {"weight": torch.tensor([2.0])}
    worker.status = lambda: {"training_paused": worker.training_paused}
    worker.tracking = SimpleNamespace(admission=lambda *args: None)
    monkeypatch.setattr(module, "evaluate_guard", lambda *args: {"passed": False, "datasets": {}})
    report = worker.admit_candidate()
    assert not report["passed"] and worker.training_paused and not worker.candidate_pending
    assert worker.accepted_version == 0 and torch.equal(worker.accepted_actor["weight"], torch.tensor([1.0]))
    worker.pending_updates = True
    worker.run_training()
    assert not worker.pending_updates


def test_cpu_guard_copy_does_not_consume_learner_rng():
    worker = object.__new__(EnactiveRLTActorWorker)
    worker.cfg = OmegaConf.create({"actor": {"model": {"native_actor": actor_config()}}})
    actor = RLTActor(**actor_config())
    worker._candidate_actor_state = actor.state_dict
    before = torch.get_rng_state().clone()
    worker._cpu_candidate_actor()
    assert torch.equal(before, torch.get_rng_state())


def test_config_has_independent_optimizers_and_bound_schedule(tmp_path):
    source = _config(tmp_path)
    source["algorithm"].update(actor_lr=3e-5, critic_lr=3e-4, bc_weight=5.0, q_weight=0.1, reference_dropout_prob=0.0)
    source["training"].update(
        updates_per_episode=8, online_q_warmup_updates=32, online_ramp_updates=128,
        online_exploration_max_scale=0.25, min_replay_episodes=3,
    )
    config = _build(source, tmp_path)
    assert config["actor"]["optim"]["lr"] == 3e-5 and config["actor"]["critic_optim"]["lr"] == 3e-4
    assert config["actor"]["optim"] is not config["actor"]["critic_optim"]
    assert config["algorithm"]["actor_weight_schedule"]["warmup_updates"] == 32
    assert config["contract"]["online_schedule"] == {"warmup": 32, "ramp": 128, "cap": 0.25, "minimum": 3}


def test_candidate_is_saved_before_admission_and_not_synced_by_training(tmp_path):
    from enactive.training.rl.rlinf.rlt_runtime import EnactiveRLTRunner

    events = []

    class Handle:
        def __init__(self, value=None):
            self.value = value

        def wait(self):
            return [self.value]

    class Actor:
        pending = False

        def run_training(self):
            events.append("update")
            self.pending = True
            return Handle()

        def status(self):
            return Handle({"candidate_pending": self.pending})

        def save_state(self, path):
            events.append("save_actor")
            from pathlib import Path

            Path(path).mkdir(parents=True)
            (Path(path) / "native_state.pt").write_text("candidate")
            return Handle()

        def admit_candidate(self):
            events.append("admit")
            assert list(tmp_path.glob("checkpoints/*/complete"))
            self.pending = False
            return Handle({"passed": False})

    class Other:
        def save_state(self, path):
            events.append("save_other")
            return Handle()

    runner = object.__new__(EnactiveRLTRunner)
    runner.output = tmp_path
    runner.rounds = 1
    runner.actor = Actor()
    runner.rollout = Other()
    runner.env = Other()
    runner.cfg = OmegaConf.create(
        {
            "training": {"journal_dir": "fixture"},
            "contract_digest": "fixture",
            "contract": {"fixture": True},
            "accepted_contracts": ["fixture"],
        }
    )
    runner._wait_workers = lambda h: h.wait()
    runner.update_rollout_weights = lambda: events.append("sync")
    runner._train_and_admit("fixture")
    assert events == ["update", "save_actor", "save_other", "save_other", "admit"]


def test_warmup_without_ramp_has_one_meaning_for_learner_and_rollout():
    from rlinf.workers.actor.fsdp_rlt_ac_policy_worker import RLTACLossMixin

    training = {"online_q_warmup_updates": 2, "online_exploration_max_scale": 0.25}
    worker = SimpleNamespace(
        cfg=OmegaConf.create(
            {
                "algorithm": {
                    "bc_weight": 5.0,
                    "q_weight": 0.1,
                    "actor_weight_schedule": {
                        "enable": True,
                        "warmup_updates": 2,
                        "ramp_updates": 0,
                        "warmup_q_weight": 0.0,
                        "online_q_weight": 0.1,
                    },
                }
            }
        )
    )
    for step, expected in ((0, 0.0), (1, 0.0), (2, 0.25), (8, 0.25)):
        worker.update_step = step
        assert exploration_scale(training, step) == expected
        _, q_weight, _ = RLTACLossMixin._actor_objective_weights(worker)
        assert q_weight == pytest.approx(expected / 0.25 * 0.1)


def test_sync_verifies_buffers_and_preserves_sampling_rng():
    from enactive.training.rl.common.rlt_assets import actor_sync_report, verify_actor_sync

    config = {**actor_config(), "input_normalization": True}
    actor = RLTActor(**config)
    before = torch.get_rng_state().clone()
    expected = actor_sync_report(config, actor.state_dict(), 7)
    assert torch.equal(before, torch.get_rng_state())
    verify_actor_sync(expected, actor_sync_report(config, actor.state_dict(), 7))
    actor.z_mean.add_(1)
    with pytest.raises(RuntimeError, match="synchronization"):
        verify_actor_sync(expected, actor_sync_report(config, actor.state_dict(), 7))


def test_candidate_checkpoint_uses_the_ingested_episode_round(tmp_path):
    from enactive.training.rl.rlinf.rlt_runtime import EnactiveRLTRunner

    class Handle:
        def __init__(self, value):
            self.value = value

        def wait(self):
            return [self.value]

    runner = object.__new__(EnactiveRLTRunner)
    runner.rounds = 3
    runner.cfg = OmegaConf.create({"rollout": {"mode": "train"}, "runner": {"only_eval": False}})
    runner.actor = SimpleNamespace(ingest_episode=lambda identity: Handle(True), status=lambda: Handle({"episodes": 4}))
    runner.env = SimpleNamespace(complete_episode=lambda identity: Handle(None))
    observed = []
    runner._train_and_admit = lambda identity: observed.append((identity, runner.rounds))
    runner.update_rollout_weights = lambda: None
    runner._save_checkpoint = lambda: "saved"
    assert runner._ingest_episode("ep4") == "saved"
    assert observed == [("ep4", 4)]


def test_projection_validation_requires_restore_and_a_real_applied_update():
    from enactive.training.rl.rlinf.rlt_validation import replay_validation_checks

    reports = [
        {"admission": {"passed": True}, "status": {"critic_updates": 8, "actor_applied_updates": 2}},
        {"admission": {"passed": True}, "status": {"critic_updates": 16, "actor_applied_updates": 4}},
    ]
    checks = replay_validation_checks(reports, 2, projection_required=True, projected_restore_round=None)
    assert not checks["projection_restore_then_update"]
    assert all(replay_validation_checks(reports, 2, projection_required=True, projected_restore_round=1).values())
    reports[1]["status"]["actor_applied_updates"] = 2
    assert not replay_validation_checks(reports, 2, projection_required=True, projected_restore_round=1)[
        "projection_restore_then_update"
    ]
