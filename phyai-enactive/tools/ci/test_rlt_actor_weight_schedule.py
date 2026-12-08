"""CPU corruption tests for scheduled native evidence; no GPU or learning claim."""

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from enactive.training.rl.common.rlt_assets import tensor_digest
from enactive.training.rl.common.rlt_journal import contract_digest
from rlinf.workers.actor.fsdp_rlt_ac_policy_worker import RLTACLossMixin
from tools.ci import pi05_rlt_e2e_checks as c


def schedule(warmup=64, ramp=0):
    return {
        "enable": True,
        "warmup_updates": warmup,
        "ramp_updates": ramp,
        "warmup_bc_weight": 5.0,
        "online_bc_weight": 5.0,
        "warmup_q_weight": 0.0,
        "online_q_weight": 0.03,
    }


def contract(value):
    return {
        "initialization": "original",
        "algorithm": {
            "actor_weight_schedule": deepcopy(value),
            "q_weight": 0.03,
            "bc_weight": 5.0,
            "bc_prediction_source": "mean",
            "bc_target_source": "initial_actor",
            "reference_dropout_prob": 0.0,
            "update_epoch": 64,
        },
        "bc_target": {"source": "initial_actor", "initialization": "original"},
    }


def actual_metrics(value, step):
    worker = SimpleNamespace(cfg=OmegaConf.create({"algorithm": {"actor_weight_schedule": value}}), update_step=step)
    return RLTACLossMixin._actor_objective_weights(worker)[2]


def actor_row(value, step):
    metrics = actual_metrics(value, step)
    active = metrics["q_weight"] > 0
    bc_loss, q_pi = (0.01 if active else 0.0), 2.0
    weighted_bc, weighted_q = metrics["bc_weight"] * bc_loss, metrics["q_weight"] * q_pi
    return {
        "train/critic_updates": float(step + 1),
        **{"actor/" + k: v for k, v in metrics.items()},
        "actor/bc_prediction_mean": 1.0,
        "actor/bc_target_initial_actor": 1.0,
        "actor/bc_loss": bc_loss,
        "actor/q_pi": q_pi,
        "actor/weighted_bc": weighted_bc,
        "actor/weighted_q": weighted_q,
        "actor/grad_norm": 0.2 if active else 0.0,
        "sac/actor_loss": weighted_bc - weighted_q,
    }


def test_native_gpu_float_metric_counter_regression():
    # Relevant fields copied from actual job 7872, full-rl_215210, first three
    # training_updates.jsonl records (2026-10-23). No external artifact dependency.
    rows = [
        {
            "train/critic_updates": 1.0,
            "train/actor_updates": 1.0,
            "sac/critic_loss": 0.021259738132357597,
            "critic/grad_norm": 0.44126951694488525,
            "sac/actor_loss": 0.0,
            "actor/grad_norm": 0.0,
            "actor/q_pi": 0.31905293464660645,
            "actor/bc_loss": 0.0,
            "actor/bc_weight": 5.0,
            "actor/q_weight": 0.0,
            "actor/weighted_q": 0.0,
            "actor/weighted_bc": 0.0,
            "actor/bc_prediction_mean": 1.0,
            "actor/bc_target_initial_actor": 1.0,
            "actor/actor_weight_schedule_enabled": 1.0,
            "actor/actor_weight_in_warmup": 1.0,
            "actor/actor_weight_ramp_progress": 0.0,
        },
        {
            "train/critic_updates": 2.0,
            "train/actor_updates": 1.0,
            "sac/critic_loss": 0.06752759218215942,
            "critic/grad_norm": 3.679924726486206,
        },
        {
            "train/critic_updates": 3.0,
            "train/actor_updates": 1.0,
            "sac/critic_loss": 0.010870341211557388,
            "critic/grad_norm": 0.9467272758483887,
        },
    ]
    original = deepcopy(rows)
    assert [c._scheduled_critic_count(row) for row in rows] == [1, 2, 3]
    c._verify_scheduled_actor_step(rows[0], schedule())
    assert rows == original  # Validation must not rewrite exact-resume evidence.


@pytest.mark.parametrize("count", [1, 1.0, 65, 65.0, 69, 69.0])
def test_integer_valued_native_counter_preserves_absolute_boundaries(count):
    value = schedule(65, 8)
    row = actor_row(value, int(count) - 1)
    row["train/critic_updates"] = count
    assert type(c._scheduled_critic_count(row)) is int
    c._verify_scheduled_actor_step(row, value)


@pytest.mark.parametrize("count", [True, False, None, "1", 0, -1, 1.5, float("nan"), float("inf"), -float("inf")])
def test_invalid_counter_never_coerced_or_truncated(count):
    row = actor_row(schedule(), 0)
    row["train/critic_updates"] = count
    with pytest.raises(AssertionError, match="finite positive integer"):
        c._verify_scheduled_actor_step(row, schedule())


@pytest.mark.parametrize(
    "warmup,ramp,step,q,progress",
    [
        (0, 0, 0, 0.03, 1.0),
        (0, 3, 0, 0.01, 1 / 3),
        (5, 3, 4, 0.0, 0.0),
        (5, 3, 5, 0.01, 1 / 3),
        (5, 3, 7, 0.03, 1.0),
        (5, 3, 8, 0.03, 1.0),
        (64, 0, 60, 0.0, 0.0),
        (64, 0, 64, 0.03, 1.0),
        (65, 8, 64, 0.0, 0.0),
        (65, 8, 68, 0.015, 0.5),
        (65, 8, 72, 0.03, 1.0),
        (960, 0, 956, 0.0, 0.0),
        (960, 0, 960, 0.03, 1.0),
        (960, 0, 1916, 0.03, 1.0),
    ],
)
def test_absolute_schedule_matches_pinned_runtime_and_independent_boundary(warmup, ramp, step, q, progress):
    value = schedule(warmup, ramp)
    expected = c._actor_schedule_metrics(value, step)
    assert expected == actual_metrics(value, step)
    assert expected["q_weight"] == pytest.approx(q)
    assert expected["bc_weight"] == 5
    assert expected["actor_weight_ramp_progress"] == progress
    if step % 4 == 0:
        c._verify_scheduled_actor_step(actor_row(value, step), value)


@pytest.mark.parametrize(
    "key,value",
    [
        ("enable", 1),
        ("enable", False),
        ("warmup_updates", True),
        ("warmup_updates", 1.5),
        ("warmup_updates", -1),
        ("ramp_updates", -1),
        ("ramp_updates", "8"),
        ("warmup_q_weight", 0.01),
        ("online_q_weight", 0),
        ("online_q_weight", float("nan")),
        ("warmup_bc_weight", 0),
        ("online_bc_weight", 4),
        ("online_bc_weight", True),
    ],
)
def test_schedule_rejects_implicit_coercions_and_non_delay_objectives(key, value):
    item = schedule()
    item[key] = value
    with pytest.raises(ValueError):
        c._validate_actor_weight_schedule(item)


@pytest.mark.parametrize(
    "mutation",
    ["missing", "extra", "different", "public_noise", "mean", "anchor", "dropout", "q", "bc", "initialization"],
)
def test_schedule_must_match_complete_native_contract(mutation):
    value = schedule()
    cfg = contract(value)
    c._validate_scheduled_actor_contract(cfg, value, 0.03)
    if mutation == "missing":
        del cfg["algorithm"]["actor_weight_schedule"]["ramp_updates"]
    elif mutation == "extra":
        cfg["algorithm"]["actor_weight_schedule"]["unreviewed"] = 0
    elif mutation == "different":
        cfg["algorithm"]["actor_weight_schedule"]["warmup_updates"] += 1
    elif mutation == "public_noise":
        cfg["online_schedule"] = {"warmup": 0, "ramp": 0, "cap": 1.0, "minimum": 1}
    elif mutation == "initialization":
        cfg["bc_target"]["initialization"] = "resumed-student"
    else:
        key, new = {
            "mean": ("bc_prediction_source", "sampled"),
            "anchor": ("bc_target_source", "reference"),
            "dropout": ("reference_dropout_prob", 0.01),
            "q": ("q_weight", 0.02),
            "bc": ("bc_weight", 4.0),
        }[mutation]
        cfg["algorithm"][key] = new
    with pytest.raises((AssertionError, ValueError)):
        c._validate_scheduled_actor_contract(cfg, value, 0.03)


@pytest.mark.parametrize(
    "key",
    [
        "q_weight",
        "bc_weight",
        "actor_weight_schedule_enabled",
        "actor_weight_in_warmup",
        "actor_weight_ramp_progress",
        "bc_prediction_mean",
        "bc_target_initial_actor",
    ],
)
def test_every_actual_schedule_metric_is_checked(key):
    value = schedule(65, 8)
    row = actor_row(value, 68)
    row["actor/" + key] += 0.001
    with pytest.raises(AssertionError):
        c._verify_scheduled_actor_step(row, value)


@pytest.mark.parametrize("step", [0, 60, 64, 68])
@pytest.mark.parametrize("key", ["sac/actor_loss", "actor/grad_norm", "actor/weighted_bc", "actor/weighted_q"])
def test_zero_prefix_and_active_requirements_are_not_interchangeable(step, key):
    value = schedule()
    row = actor_row(value, step)
    row[key] = 1e-9 if step < 64 else 0.0
    with pytest.raises(AssertionError):
        c._verify_scheduled_actor_step(row, value)


def test_off_grid_actor_step_and_restart_local_counter_rejected():
    value = schedule(65, 8)
    with pytest.raises(AssertionError):
        c._verify_scheduled_actor_step(actor_row(value, 65), value)
    row = actor_row(value, 68)
    row["train/critic_updates"] = 1
    with pytest.raises(AssertionError):
        c._verify_scheduled_actor_step(row, value)
    # A Q=0 receipt after activation cannot be treated as a fresh stationary prefix.
    row = actor_row(value, 0)
    row["train/critic_updates"] = 73
    with pytest.raises(AssertionError):
        c._verify_scheduled_actor_step(row, value)


def write_json(path, value):
    path.write_text(json.dumps(value) + "\n")


def synthetic_run(root, value, *, end=2, start=0, resume=None, pid=10):
    """Small on-disk receipts for checker corruption tests, never a native GPU run."""
    root.mkdir()
    payload = contract(value)
    digest = contract_digest(payload)
    initial = {"mean.weight": torch.tensor([0.25]), "z_mean": torch.tensor([0.5])}
    anchor = {
        "source": "initial_actor",
        "initialization": "original",
        "frozen": True,
        "tensor_digest": tensor_digest(initial),
    }
    write_json(
        root / "workers.json",
        {"actor": {"pid": pid, "episodes": start}, "env": {"pid": pid + 1}, "rollout": {"pid": pid + 2}},
    )
    write_json(root / "tracking.json", {"resume_source": str(resume) if resume is not None else None})
    first_active = 4 * ((value["warmup_updates"] + 3) // 4)

    def weights(number):
        moved = max(0, number * 64 - first_active) * 0.001
        actor = {k: v + (moved if k == "mean.weight" else 0.0) for k, v in initial.items()}
        return {**{"actor." + k: v for k, v in actor.items()}, "q_head.weight": torch.tensor([float(number)])}

    sync = []
    for number in range(start, end + 1):
        actor = {k.removeprefix("actor."): v for k, v in weights(number).items() if k.startswith("actor.")}
        sync.append(
            {
                "version": number * 64,
                "state_sha256": tensor_digest(actor),
                "probe_sha256": "probe-" + tensor_digest(actor),
                "verified": True,
            }
        )
        if resume is not None and number == start:
            continue
        cp = root / f"checkpoints/round-{number:06d}"
        (cp / "actor/model_state_dict").mkdir(parents=True)
        (cp / "complete").write_text("three-worker-rlt-v2")
        torch.save(weights(number), cp / "actor/model_state_dict/full_weights.pt")
        (cp / "actor/local_shard_checkpoint").mkdir()
        torch.save(
            {
                "model": weights(number),
                "optimizers": {"step": number * 64},
                "lr_schedulers": [{}, {}],
                "fsdp_version": 1,
                "rng": {"torch": torch.tensor([number])},
            },
            cp / "actor/local_shard_checkpoint/checkpoint_rank_0.pt",
        )
        torch.save(
            {"rounds": number, "contract_payload": payload, "contract": digest, "journal_dir": str(root / "journal")},
            cp / "runner.pt",
        )
        torch.save(
            {
                "update_step": number * 64,
                "pending_updates": [],
                "bc_target": anchor,
                "contract": digest,
                "ingested": [],
            },
            cp / "actor/native_state.pt",
        )
        for name in ("env.pt", "rollout.pt"):
            torch.save({"contract": digest}, cp / name)
    (root / "actor_sync.jsonl").write_text("".join(json.dumps(row) + "\n" for row in sync))
    rows = []
    for step in range(start * 64, end * 64):
        row = {"train/critic_updates": float(step + 1), "sac/critic_loss": 1.0, "critic/grad_norm": 1.0}
        if step % 4 == 0:
            row.update(actor_row(value, step))
        rows.append(row)
    (root / "training_updates.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    write_json(
        root / "result.json",
        {
            "fixture": False,
            "episodes": end,
            "critic_updates": end * 64,
            "actor_updates": end * 16,
            "policy_version": end * 64,
            "replay_episodes": end,
            "gpu_peak_allocated_bytes": 1,
            "training_paused": False,
            "candidate_pending": False,
        },
    )
    return root


def native_decode_seam(monkeypatch):
    """Only native learner/replay decoding is stubbed; real checker gates read actual test files."""

    def snapshot(path):
        path = Path(path)
        runner = c._load(path / "runner.pt")
        number = runner["rounds"]
        return {
            "runner": runner,
            "native": c._load(path / "actor/native_state.pt"),
            "learner": {
                "model": c._load(path / "actor/model_state_dict/full_weights.pt"),
                "optimizers": {"step": number * 64},
                "rng": torch.tensor([number]),
            },
            "target": {"q_head.weight": torch.tensor([number * 0.5])},
            "rollout": {"version": number * 64},
            "trajectories": [],
        }

    monkeypatch.setattr(c, "_snapshot", snapshot)
    monkeypatch.setattr(c, "_replay_episodes", lambda *args: [])


def verify(root, value, end=2, **kwargs):
    return c.verify_online_run(
        root, end, updates_per_episode=64, expected_q_weight=0.03, expected_actor_weight_schedule=value, **kwargs
    )


@pytest.mark.parametrize("warmup,ramp,active", [(0, 0, 32), (64, 0, 16), (65, 8, 15), (128, 0, 0), (960, 0, 0)])
def test_real_update_receipts_and_all_prefix_snapshots(tmp_path, monkeypatch, warmup, ramp, active):
    native_decode_seam(monkeypatch)
    value = schedule(warmup, ramp)
    root = synthetic_run(tmp_path / "full", value)
    result = verify(root, value)
    assert result["active_q_actor_updates"] == active
    assert result["zero_q_actor_updates"] == 32 - active
    assert result["actor_update_expectation"] == ("scheduled_active" if active else "scheduled_stationary_prefix")
    assert ("actor" in result["changed_components"]) is bool(active)
    with pytest.raises((AssertionError, ValueError)):
        verify(root, value, expect_stationary_actor=True)


@pytest.mark.parametrize("warmup", [64, 128, 192])
def test_prefix_resume_and_complete_exact_comparison(tmp_path, monkeypatch, warmup):
    native_decode_seam(monkeypatch)
    value = schedule(warmup)
    full = synthetic_run(tmp_path / "full", value, pid=10)
    prefix = synthetic_run(tmp_path / "prefix", value, end=1, pid=20)
    resumed = synthetic_run(tmp_path / "resumed", value, start=1, resume=prefix / "checkpoints/round-000001", pid=30)
    report = c.compare_online_runs(
        full,
        prefix,
        resumed,
        episodes=2,
        split_episode=1,
        updates_per_episode=64,
        expected_q_weight=0.03,
        expected_actor_weight_schedule=value,
    )
    assert report["matched_rounds"] == [0, 1, 2]
    assert report["runs"][1]["actor_update_expectation"] == "scheduled_stationary_prefix"
    assert report["runs"][2]["segment_critic_step_start"] == 64
    assert report["runs"][2]["active_q_actor_updates"] == (16 if warmup == 64 else 0)
    assert ("actor" in report["changed_components"]) is (warmup == 64)


@pytest.mark.parametrize("count", [True, 1.5, float("nan"), float("inf")])
@pytest.mark.parametrize("where", ["current", "history"])
def test_invalid_native_counter_rejected_in_current_and_consumed_prefix(tmp_path, monkeypatch, count, where):
    native_decode_seam(monkeypatch)
    value = schedule(192)
    prefix = synthetic_run(tmp_path / "prefix", value, end=1)
    resumed = synthetic_run(tmp_path / "resumed", value, start=1, resume=prefix / "checkpoints/round-000001")
    root = prefix if where == "history" else resumed
    rows = c._updates(root)
    rows[0]["train/critic_updates"] = count
    (root / "training_updates.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(AssertionError):
        verify(resumed, value)


@pytest.mark.parametrize(
    "mutation",
    [
        "buffer",
        "anchor",
        "missing",
        "counter",
        "contract",
        "worker_contract",
        "sync",
        "loss",
        "critic",
        "fractional_count",
        "resume_path",
        "resume_count",
    ],
)
def test_resumed_stationary_prefix_rechecks_actual_ancestry(tmp_path, monkeypatch, mutation):
    native_decode_seam(monkeypatch)
    value = schedule(192)
    prefix = synthetic_run(tmp_path / "prefix", value, end=1)
    resumed = synthetic_run(tmp_path / "resumed", value, start=1, resume=prefix / "checkpoints/round-000001")
    cp = prefix / "checkpoints/round-000001"
    if mutation == "buffer":
        path = cp / "actor/model_state_dict/full_weights.pt"
        state = c._load(path)
        state["actor.z_mean"] += 1e-6
        torch.save(state, path)
    elif mutation in {"anchor", "counter"}:
        path = cp / "actor/native_state.pt"
        state = c._load(path)
        if mutation == "anchor":
            state["bc_target"]["initialization"] = "replacement"
        else:
            state["update_step"] -= 1
        torch.save(state, path)
    elif mutation == "missing":
        (cp / "complete").unlink()
    elif mutation == "contract":
        path = cp / "runner.pt"
        state = c._load(path)
        state["contract_payload"]["algorithm"]["actor_weight_schedule"]["warmup_updates"] += 1
        torch.save(state, path)
    elif mutation == "worker_contract":
        torch.save({"contract": "wrong"}, cp / "env.pt")
    elif mutation in {"sync", "loss", "critic", "fractional_count"}:
        path = prefix / ("actor_sync.jsonl" if mutation == "sync" else "training_updates.jsonl")
        rows = c._rows(path)
        if mutation == "sync":
            rows[-1]["probe_sha256"] = "wrong"
        elif mutation == "loss":
            rows[0]["sac/actor_loss"] = 1e-12
        elif mutation == "critic":
            rows[1]["critic/grad_norm"] = 0.0
        else:
            rows[1]["train/critic_updates"] = 2.5
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    elif mutation == "resume_path":
        write_json(resumed / "tracking.json", {"resume_source": str(prefix / "checkpoints/round-000000")})
    else:
        workers = c._json(resumed / "workers.json")
        workers["actor"]["episodes"] = 0
        write_json(resumed / "workers.json", workers)
    with pytest.raises((AssertionError, ValueError, FileNotFoundError)):
        verify(resumed, value)


def test_q_zero_after_earlier_active_updates_cannot_be_reclassified(tmp_path, monkeypatch):
    native_decode_seam(monkeypatch)
    value = schedule(64)
    prefix = synthetic_run(tmp_path / "prefix", value)
    resumed = synthetic_run(tmp_path / "resumed", value, start=2, end=3, resume=prefix / "checkpoints/round-000002")
    assert verify(resumed, value, end=3)["active_q_actor_updates"] == 16
    rows = c._updates(resumed)
    for row in rows:
        if "sac/actor_loss" in row:
            wrong = actor_row(value, 0)
            wrong["train/critic_updates"] = row["train/critic_updates"]
            row.update(wrong)
    (resumed / "training_updates.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(AssertionError):
        verify(resumed, value, end=3)


@pytest.mark.parametrize("mutation", ["events", "optimizer"])
def test_schedule_does_not_weaken_exact_resume_comparison(tmp_path, monkeypatch, mutation):
    native_decode_seam(monkeypatch)
    value = schedule()
    full = synthetic_run(tmp_path / "full", value, pid=10)
    prefix = synthetic_run(tmp_path / "prefix", value, end=1, pid=20)
    resumed = synthetic_run(tmp_path / "resumed", value, start=1, resume=prefix / "checkpoints/round-000001", pid=30)
    if mutation == "events":
        path = resumed / "training_updates.jsonl"
        rows = c._rows(path)
        rows[0]["sac/critic_loss"] = 2.0
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    else:
        snapshot = c._snapshot

        def altered(path):
            state = snapshot(path)
            if Path(path).is_relative_to(resumed):
                state["learner"]["optimizers"]["step"] += 1
            return state

        monkeypatch.setattr(c, "_snapshot", altered)
    with pytest.raises(AssertionError, match="continuous/resume_training_trace|complete_native_state"):
        c.compare_online_runs(
            full,
            prefix,
            resumed,
            episodes=2,
            split_episode=1,
            updates_per_episode=64,
            expected_q_weight=0.03,
            expected_actor_weight_schedule=value,
        )


def test_defaults_and_terminal_result_gate_are_unchanged(tmp_path, monkeypatch):
    native_decode_seam(monkeypatch)
    value = schedule()
    root = synthetic_run(tmp_path / "full", value)
    with pytest.raises(AssertionError, match="nonzero"):
        c.verify_online_run(root, 2, updates_per_episode=64, expected_q_weight=0.03)
    (root / "result.json").unlink()
    with pytest.raises(FileNotFoundError):
        verify(root, value)
    assert not (root / "result.json").exists()


def test_checkpoint_only_scope_forwards_schedule_without_run_success(tmp_path, monkeypatch):
    native_decode_seam(monkeypatch)
    value = schedule()
    root = synthetic_run(tmp_path / "full", value)
    final = c._json(root / "result.json")
    (root / "result.json").unlink()
    monkeypatch.setattr(c, "_checkpoint_metrics", lambda *args: final)
    result = c.verify_online_checkpoint(
        root, 2, updates_per_episode=64, expected_q_weight=0.03, expected_actor_weight_schedule=value
    )
    assert result["active_q_actor_updates"] == 16
    assert result["native_training_verified"] is True
    assert result["export_verified"] is False and result["original_run_success_verified"] is False
    assert "passed" not in result and not (root / "result.json").exists()


@pytest.mark.parametrize("key", ["actor.mean.weight", "actor.z_mean"])
@pytest.mark.parametrize("resumed", [False, True])
def test_intermediate_native_actor_must_match_published_weights(tmp_path, monkeypatch, key, resumed):
    """Decode real local-shard bytes: published weights cannot hide native parameter/buffer drift."""
    native_decode_seam(monkeypatch)
    value = schedule(128)
    if resumed:
        prefix = synthetic_run(tmp_path / "prefix", value, end=1)
        root = synthetic_run(tmp_path / "resumed", value, start=1, resume=prefix / "checkpoints/round-000001")
        owner = prefix
    else:
        root = synthetic_run(tmp_path / "full", value)
        owner = root
    verify(root, value)
    path = owner / "checkpoints/round-000001/actor/local_shard_checkpoint/checkpoint_rank_0.pt"
    native = c._load(path)
    native["model"][key] += 0.01
    torch.save(native, path)
    # Existing published state, sync digest and all optimizer/metric receipts are untouched.
    with pytest.raises(AssertionError, match="scheduled_native/published_learner_weights/round-000001"):
        verify(root, value)
