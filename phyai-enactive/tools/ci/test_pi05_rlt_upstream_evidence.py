"""Reject incomplete update evidence and unbound original-control receipts."""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import torch

from enactive.training.rl.common.rlt_journal import EpisodeJournal
from tools.ci import pi05_rlt_upstream as workflow
from tools.ci import rlt_upstream_control as control
from tools.ci.test_rlt_upstream_control import options, recipe as recipe


def _row(step, bc_only=False):
    row = {
        "sac/critic_loss": 0.1,
        "critic/grad_norm": 0.2,
        "train/critic_updates": step,
        "train/actor_updates": (step + 3) // 4,
        "critic/sampled_positive_reward_fraction": 0.25,
        "critic/sampled_zero_reward_fraction": 0.75,
    }
    if (step - 1) % 4 == 0:
        progress = max(0.0, min((step - 20000) / 50000, 1.0))
        row.update(
            {
                "sac/actor_loss": 0.1,
                "actor/grad_norm": 0.1,
                "actor/actor_weight_schedule_enabled": 1.0,
                "actor/actor_weight_ramp_progress": progress,
                "actor/bc_weight": 7.0 - 4.5 * progress,
                "actor/q_weight": 0.0 if bc_only else 0.05 + 0.4 * progress,
            }
        )
    return row


def _write_training(root, count=8, bc_only=False):
    """Small durable journal plus synthetic metric rows; no learning claim."""
    root.mkdir(exist_ok=True)
    checkpoint = root / "checkpoints/final"
    (checkpoint / "actor").mkdir(parents=True, exist_ok=True)
    (checkpoint / "complete").write_text("three-worker-rlt-v2\n")
    journal = EpisodeJournal(root / "journal")
    for i, version in enumerate((0, 30000 if count >= 30000 else 4)):
        journal.begin(str(i), {"environment_episode_id": f"train-{i}", "policy_version": version})
        journal.append(str(i), 0, {"valid_count": 2, "source": "actor" if version >= 30000 else "vla"})
        journal.finalize(str(i), "success" if i == 0 else "failure")
    torch.save({"journal_dir": str(journal.root), "rounds": 2}, checkpoint / "runner.pt")
    torch.save(
        {
            "update_step": count,
            "pending_updates": False,
            "ingested": ["0", "1"],
            "rlinf_schedule": {
                "version": 1,
                "transitions_since_train": 0,
                "episodes_since_train": 0,
                "total_transitions_added": 20000,
                "total_episodes_added": 2,
                "pending_update_budget": 0,
                "_warmup_ready_total_transitions": 10000,
                "_warmup_ready_total_episodes": 1,
                "last_replay_metrics": {},
                "last_schedule_metrics": {},
            },
        },
        checkpoint / "actor/native_state.pt",
    )
    (root / "result.json").write_text(
        json.dumps(
            {
                "fixture": False,
                "checkpoint": str(checkpoint),
                "episodes": 2,
                "critic_updates": count,
                "actor_updates": (count + 3) // 4,
            }
        )
    )
    with (root / "training_updates.jsonl").open("w") as stream:
        for step in range(1, count + 1):
            stream.write(json.dumps(_row(step, bc_only)) + "\n")
    return checkpoint


@pytest.mark.parametrize(
    "mutation",
    [
        "missing",
        "duplicate",
        "missing_actor",
        "extra_actor",
        "lost_nan_gradient",
        "bad_weights",
        "wrong_counter",
        "checkpoint_counter",
    ],
)
def test_partial_or_inconsistent_optimizer_history_is_rejected(tmp_path, mutation):
    checkpoint = _write_training(tmp_path)
    path = tmp_path / "training_updates.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert workflow.training_evidence(tmp_path, bc_only=False)["complete_learner_rows"] == 8
    if mutation == "missing":
        rows.pop(3)
    elif mutation == "duplicate":
        rows.insert(3, deepcopy(rows[2]))
    elif mutation == "missing_actor":
        rows[4] = {
            key: value for key, value in rows[4].items() if not key.startswith("actor/") and key != "sac/actor_loss"
        }
    elif mutation == "extra_actor":
        rows[1]["sac/actor_loss"] = 0.0
    elif mutation == "lost_nan_gradient":
        rows[4].pop("actor/grad_norm")  # scalar_metrics omits a nonfinite scalar.
    elif mutation == "bad_weights":
        rows[4]["actor/q_weight"] = 0.45
    elif mutation == "wrong_counter":
        rows[3]["train/actor_updates"] = 2
    else:
        path_state = checkpoint / "actor/native_state.pt"
        state = torch.load(path_state, weights_only=False)
        state["update_step"] = 9
        torch.save(state, path_state)
    path.write_text("\n".join(json.dumps(row) for row in rows))
    with pytest.raises(AssertionError):
        workflow.training_evidence(tmp_path, bc_only=False)


def test_complete_ramp_requires_an_actual_actor_update_at_full_weight(tmp_path):
    checkpoint = _write_training(tmp_path, count=70001)
    evidence = workflow.training_evidence(tmp_path, bc_only=False)
    assert evidence["schedule_complete"] and evidence["complete_actor_rows"] == 17501
    result_path = tmp_path / "result.json"
    result = json.loads(result_path.read_text())
    result.update(critic_updates=70000, actor_updates=17500)
    result_path.write_text(json.dumps(result))
    state_path = checkpoint / "actor/native_state.pt"
    state = torch.load(state_path, weights_only=False)
    state["update_step"] = 70000
    torch.save(state, state_path)
    log = tmp_path / "training_updates.jsonl"
    lines = log.read_text().splitlines()
    log.write_text("\n".join(lines[:-1]))
    assert not workflow.training_evidence(tmp_path, bc_only=False)["schedule_complete"]


def test_bc_only_actual_rows_must_keep_q_disabled(tmp_path):
    _write_training(tmp_path, bc_only=True)
    assert workflow.training_evidence(tmp_path, bc_only=True)["actual_weight_schedule_checked"]
    with pytest.raises(AssertionError, match="weights"):
        workflow.training_evidence(tmp_path, bc_only=False)


@pytest.fixture
def native_control(tmp_path, monkeypatch, recipe):
    """Exercise receipt binding with a fake process; never a native-run receipt."""
    args = options(tmp_path)
    args.upstream_root = tmp_path / "source"
    args.upstream_root.mkdir()
    marker = args.upstream_root / "source.py"
    marker.write_text("# unit-test source fixture\n")
    args.python = Path(sys.executable)
    args.dry_run, args.run, args.min_free_gib = False, True, 0
    del args.dataset
    args.model.mkdir()
    (args.model / "weights.pt").write_bytes(b"unit-test-only")
    args.norm_stats.write_text("{}")

    def source(*unused):
        return {
            "root": str(args.upstream_root),
            "commit": control.PIN,
            "clean": True,
            "files_sha256": {"source.py": control.sha256(marker)},
        }

    monkeypatch.setattr(control, "source_provenance", source)
    monkeypatch.setattr(
        control.subprocess,
        "check_output",
        lambda *a, **kw: json.dumps(
            {
                "config": recipe,
                "rlinf_origin": str(args.upstream_root / "rlinf/__init__.py"),
                "python": sys.executable,
                "python_version": sys.version,
            }
        ),
    )

    def process(command, **kwargs):
        if "--cfg" in command:
            kwargs["stdout"].write((args.output / "control.yaml").read_text())
        else:
            kwargs["stdout"].write("UNIT TEST PROCESS; NO NATIVE TRAINING\n")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(control.subprocess, "run", process)
    assert control.execute(args) == 0
    return args.output / "receipt.json", marker


def test_original_process_admission_never_claims_original_learning(native_control):
    path, _ = native_control
    admitted = workflow.admit_control(path)
    assert admitted["admission"]["source_and_artifacts_verified"]
    assert admitted["runtime_admitted"] and not admitted["original_learning_proven"]


@pytest.mark.parametrize("mutation", ["dry_run", "nonzero_exit", "artifact", "source", "async_entry", "recipe"])
def test_control_booleans_cannot_hide_changed_source_or_execution(native_control, mutation):
    path, marker = native_control
    receipt = json.loads(path.read_text())
    if mutation == "dry_run":
        receipt["dry_run"] = True
    elif mutation == "nonzero_exit":
        receipt["returncode"] = 1
    elif mutation == "artifact":
        (path.parent / "run.log").write_text("replaced")
    elif mutation == "source":
        marker.write_text("changed original source")
    elif mutation == "async_entry":
        receipt["command"][2] = receipt["command"][2].replace("train_embodied_agent.py", "train_async.py")
    else:
        for name in ("control.yaml", "resolved.yaml"):
            artifact = path.parent / name
            config = json.loads(artifact.read_text())
            config["algorithm"]["rlt_schedule"]["enable"] = False
            artifact.write_text(json.dumps(config))
            receipt["artifacts_sha256"][name] = control.sha256(artifact)
        receipt["config_sha256"] = receipt["artifacts_sha256"]["control.yaml"]
        receipt["resolved_sha256"] = receipt["artifacts_sha256"]["resolved.yaml"]
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError):
        workflow.admit_control(path)


def _write_initial(root, config_digest):
    """Small real checkpoint format, including the portable/native weight pair."""
    base = root / "checkpoints/round-000000"
    model = {"actor.weight": torch.ones(2), "critic.weight": torch.zeros(2)}
    files = {
        "runner.pt": {"rounds": 0},
        "env.pt": {},
        "rollout.pt": {"rng": {"torch": torch.tensor([1, 2], dtype=torch.uint8)}, "digest": config_digest},
        "actor/native_state.pt": {
            "update_step": 0,
            "rng": {"torch": torch.tensor([5, 6])},
            "replay_rng": torch.tensor([7, 8]),
            "rlinf_schedule": {"transitions_since_train": 0},
        },
        "actor/local_shard_checkpoint/checkpoint_rank_0.pt": {
            "model": model,
            "optimizers": {"actor": {"state": {0: {"step": 0}}}},
            "lr_schedulers": [{"last_epoch": 0}, {"last_epoch": 0}],
            "fsdp_version": 2,
            "rng": {"torch": torch.tensor([3, 4], dtype=torch.uint8)},
        },
        "actor/model_state_dict/full_weights.pt": model,
        "actor/sac_components/target_model/checkpoint_rank_0.pt": model,
    }
    for name, value in files.items():
        path = base / name
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(value, path)
    replay = base / "actor/sac_components/replay_buffer/rank_0"
    replay.mkdir(parents=True)
    (replay / "metadata.json").write_text(json.dumps({"total_transitions": 0}))
    (replay / "trajectory_index.json").write_text(json.dumps({"trajectory_id_list": [], "trajectory_index": {}}))
    (base / "complete").write_text("three-worker-rlt-v2\n")
    return base


@pytest.mark.parametrize("changed", ["learner", "target", "rollout_rng", "replay", "portable_model", "replay_rng"])
def test_initial_native_pair_detects_state_differences_despite_same_seeds(tmp_path, changed):
    trained, bc = tmp_path / "trained", tmp_path / "bc"
    _write_initial(trained, "q-on")
    control_root = _write_initial(bc, "q-off")
    assert workflow.initial_state_evidence(trained, bc)["same_initial_state"]
    names = {
        "learner": "actor/local_shard_checkpoint/checkpoint_rank_0.pt",
        "target": "actor/sac_components/target_model/checkpoint_rank_0.pt",
        "rollout_rng": "rollout.pt",
        "portable_model": "actor/model_state_dict/full_weights.pt",
        "replay_rng": "actor/native_state.pt",
    }
    if changed == "replay":
        (control_root / "actor/sac_components/replay_buffer/rank_0/metadata.json").write_text(
            json.dumps({"total_transitions": 1})
        )
    else:
        path = control_root / names[changed]
        state = torch.load(path, weights_only=False)
        if changed == "learner":
            state["optimizers"]["actor"]["state"][0]["step"] = 1
        elif changed == "rollout_rng":
            state["rng"]["torch"][0] += 1
        elif changed == "replay_rng":
            state["replay_rng"][0] += 1
        else:
            state["actor.weight"][0] += 1
        torch.save(state, path)
    with pytest.raises(AssertionError):
        workflow.initial_state_evidence(trained, bc)
