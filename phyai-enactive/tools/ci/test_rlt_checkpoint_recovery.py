"""Checkpoint recovery never substitutes a successful terminal run receipt."""

import json
from copy import deepcopy

import pytest
import torch

from enactive.training.rl.common.rlt_assets import FEATURE_IDENTITY_VERSION
from tools.ci import pi05_rlt_e2e_checks as c


def fixture(tmp_path):
    from enactive.training.rl.common.rlt_journal import contract_digest

    payload = {"environment": {"env_profile": "libero"}}
    digest = contract_digest(payload)
    workers = {"actor": {"episodes": 0, "pid": 123}, "env": {"contract": digest}, "rollout": {"contract": digest}}
    (tmp_path / "workers.json").write_text(json.dumps(workers))
    (tmp_path / "tracking.json").write_text(json.dumps({"resume_source": None}))
    journal = tmp_path / "journal/e1"
    journal.mkdir(parents=True)
    torch.save({"outcome": "success"}, journal / "outcome.pt")
    torch.save({}, journal / "chunk-000000.pt")
    ckpt = tmp_path / "checkpoints/round-000001"
    (ckpt / "actor").mkdir(parents=True)
    (ckpt / "complete").write_text("three-worker-rlt-v2")
    torch.save(
        {"rounds": 1, "contract": digest, "journal_dir": str(journal.parent), "contract_payload": payload},
        ckpt / "runner.pt",
    )
    torch.save(
        {"update_step": 64, "pending_updates": [], "contract": digest, "ingested": ["e1"]},
        ckpt / "actor/native_state.pt",
    )
    torch.save({"version": 64, "contract": digest}, ckpt / "rollout.pt")
    torch.save({"contract": digest}, ckpt / "env.pt")
    row = {
        "checkpoint": str(ckpt),
        "episodes": 1,
        "critic_updates": 64,
        "actor_updates": 16,
        "policy_version": 64,
        "candidate_policy_version": 64,
        "accepted_policy_version": 64,
        "replay_episodes": 6,
        "pid": 123,
        "training_paused": False,
        "candidate_pending": False,
        "gpu_peak_allocated_bytes": 100,
        "rollout": {"policy_version": 0},
        "episode": {"episode_id": "e1", "reliable": True, "outcome": "success", "chunks": 1},
    }
    return row


@pytest.mark.parametrize(
    "key,value",
    [
        ("episodes", 2),
        ("critic_updates", 63),
        ("actor_updates", 15),
        ("pid", 999),
        ("gpu_peak_allocated_bytes", 0),
        ("gpu_peak_allocated_bytes", float("nan")),
        ("training_paused", True),
        ("candidate_pending", True),
        ("checkpoint", "/wrong"),
        ("replay_episodes", 5),
    ],
)
def test_status_cross_bound_to_native(tmp_path, key, value):
    row = fixture(tmp_path)
    (tmp_path / "metrics.jsonl").write_text(json.dumps(row) + "\n")
    assert c._checkpoint_metrics(tmp_path, 1, 64, 5) == row
    wrong = deepcopy(row)
    wrong[key] = value
    (tmp_path / "metrics.jsonl").write_text(json.dumps(wrong) + "\n")
    with pytest.raises((AssertionError, FileNotFoundError)):
        c._checkpoint_metrics(tmp_path, 1, 64, 5)


@pytest.mark.parametrize("mutation", ["duplicate", "resume", "journal", "native", "mock"])
def test_missing_or_inconsistent_durable_evidence(tmp_path, mutation):
    row = fixture(tmp_path)
    rows = [row]
    if mutation == "duplicate":
        rows.append(row)
    elif mutation == "resume":
        (tmp_path / "tracking.json").write_text(json.dumps({"resume_source": "/old"}))
    elif mutation == "journal":
        torch.save({"outcome": "failure"}, tmp_path / "journal/e1/outcome.pt")
    elif mutation == "native":
        path = tmp_path / "checkpoints/round-000001/actor/native_state.pt"
        state = torch.load(path, weights_only=False)
        state["update_step"] = 63
        torch.save(state, path)
    else:
        path = tmp_path / "checkpoints/round-000001/runner.pt"
        state = torch.load(path, weights_only=False)
        state["contract_payload"]["environment"]["env_profile"] = "mock"
        torch.save(state, path)
    (tmp_path / "metrics.jsonl").write_text("\n".join(json.dumps(x) for x in rows) + "\n")
    with pytest.raises(AssertionError):
        c._checkpoint_metrics(tmp_path, 1, 64, 5)


def test_original_run_still_requires_real_result(tmp_path):
    with pytest.raises(FileNotFoundError):
        c.verify_online_run(tmp_path, 1)
    assert not (tmp_path / "result.json").exists()


def test_recovery_shared_native_gate_and_limited_claim(tmp_path, monkeypatch):
    row = fixture(tmp_path)
    (tmp_path / "metrics.jsonl").write_text(json.dumps(row) + "\n")
    calls = []

    def native(*args, **kwargs):
        calls.append(kwargs)
        return {"passed": True, "episodes": 1}

    monkeypatch.setattr(c, "_verify_online_evidence", native)
    value = c.verify_online_checkpoint(tmp_path, 1, updates_per_episode=64, replay_import={"episodes": [0] * 5})
    assert calls and value["native_training_verified"] is True
    assert value["export_verified"] is False and value["original_run_success_verified"] is False
    assert "passed" not in value and not (tmp_path / "result.json").exists()

    def fail(*args, **kwargs):
        raise AssertionError("native mismatch")

    monkeypatch.setattr(c, "_verify_online_evidence", fail)
    with pytest.raises(AssertionError, match="native mismatch"):
        c.verify_online_checkpoint(tmp_path, 1, updates_per_episode=64, replay_import={"episodes": [0] * 5})


def test_export_rejects_wrong_reference_before_model_loading(tmp_path, monkeypatch):
    from enactive.modeling.models.common import registry

    trained, snapshot = tmp_path / "reference", tmp_path / "snapshot"
    trained.mkdir()
    snapshot.mkdir()
    (trained / "config.json").write_text(json.dumps({"rlt_actor": {"chunk_size": 10}}))
    torch.save({"contract_payload": {"actor": {"chunk_size": 5}}}, snapshot / "runner.pt")

    def no_load(*args, **kwargs):
        raise RuntimeError("must not load model")

    monkeypatch.setattr(registry, "load_enactive_model", no_load)
    with pytest.raises(AssertionError, match="export_reference_actor_config"):
        c.export_initial_actor(tmp_path / "feature", trained, snapshot, tmp_path / "newexport")
    assert not (tmp_path / "newexport").exists()


@pytest.mark.parametrize("feature, message", [
    ({"version": 4, "num_inference_steps": 3}, "complete frozen Stage1 prompt identity"),
    ({"version": FEATURE_IDENTITY_VERSION}, "snapshot's positive integer num_inference_steps"),
    ({"version": FEATURE_IDENTITY_VERSION, "num_inference_steps": True}, "snapshot's positive integer num_inference_steps"),
])
def test_raw_export_rejects_unbound_snapshot_before_loading(tmp_path, feature, message):
    from enactive.training.rl.common.rlt_journal import contract_digest

    actor = {"chunk_size": 2}
    contract = {"feature": feature, "actor": actor}
    (tmp_path / "config.json").write_text(json.dumps({"rlt_actor": actor}))
    (tmp_path / "complete").write_text("three-worker-rlt-v2\n")
    torch.save({"contract": contract_digest(contract), "contract_payload": contract}, tmp_path / "runner.pt")
    with pytest.raises(ValueError, match=message):
        c.export_initial_actor(tmp_path / "stage1", tmp_path, tmp_path, tmp_path / "export")
    assert not (tmp_path / "export").exists()
