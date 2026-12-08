"""Reject false learning claims despite reproducible native execution."""

from copy import deepcopy
import json

import pytest
import torch

from enactive.modeling.models.common.rlt_action import RLTActionEncoding
from tools.ci import pi05_rlt_e2e_behavior as behavior
from tools.ci import pi05_rlt_e2e_checks as checks
from tools.ci.test_pi05_rlt_e2e_checks import _native_episode


def _evaluation(prediction, successes=(False, False)):
    return {
        "settings": {"seed": 7, "execute_horizon": 5},
        "open_loop": {
            "sample_ids": ["heldout-frame"],
            "source_files_sha256": {"heldout.parquet": "fixed"},
            "quantile_ranges": [2.0] * 7,
            "repeat_exact": True,
            "samples": [{"sample_id": "heldout-frame", "prediction": [[prediction] * 7], "target": [[1.0] * 7]}],
        },
        "closed_loop": {
            "episodes": [
                {"episode_id": f"heldout-{index}", "success": success} for index, success in enumerate(successes)
            ]
        },
    }


def _native_run(tmp_path, monkeypatch, outcomes=(True, False), *, updates_per_episode=4):
    (tmp_path / "result.json").write_text(json.dumps({"fixture": False, "episodes": len(outcomes)}))
    updates = []
    for step in range(1, len(outcomes) * updates_per_episode + 1):
        positive = 0.25 if step == 1 and any(outcomes) else 0.0
        updates.append(
            {
                "sac/critic_loss": 1.0,
                "train/critic_updates": step,
                "critic/sampled_positive_reward_fraction": positive,
                "critic/sampled_zero_reward_fraction": 1 - positive,
                **({"sac/actor_loss": 1.0, "actor/q_weight": 0.1} if step % 4 == 1 else {}),
            }
        )
    (tmp_path / "training_updates.jsonl").write_text("\n".join(json.dumps(row) for row in updates))
    episodes, trajectories = [], []
    for ordinal, success in enumerate(outcomes):
        episode, trajectory = deepcopy(_native_episode())
        episode["metadata"].update(
            policy_version=ordinal * updates_per_episode, environment_episode_id=f"training-{ordinal}"
        )
        episode["outcome"]["outcome"] = "success" if success else "failure"
        for intent in episode["intents"]:
            intent["policy_version"] = ordinal * updates_per_episode
        for chunk in episode["chunks"]:
            chunk["forward_evidence"][0]["episode_id"] = f"training-{ordinal}"
        episode["chunks"][-1]["forward_evidence"][0]["success"] = success
        episode["chunks"][-1]["truncated"] = not success
        trajectory["model_weights_id"] = str(ordinal * updates_per_episode)
        trajectory["rewards"][-1, 0, 0] = int(success)
        trajectory["truncations"][-1] = not success
        episodes.append(episode)
        trajectories.append(trajectory)
    config = {
        "version": "direct_affine_v1",
        "scale": [1.0] * 7,
        "center": [0.0] * 7,
        "source_to_robot_scale": [1.0] * 7,
        "source_to_robot_offset": [0.0] * 7,
    }
    actor = {"action_dim": 7, "chunk_size": 3, "action_encoding": config}
    weights = {"actor.encoding." + name: value for name, value in RLTActionEncoding(7, config).state_dict().items()}
    state = {
        "runner": {
            "rounds": len(outcomes),
            "contract_payload": {"actor": actor, "algorithm": {"update_epoch": updates_per_episode}},
        },
        "learner": {"model": weights},
        "trajectories": trajectories,
    }
    monkeypatch.setattr(behavior, "_snapshot", lambda path: state)
    monkeypatch.setattr(checks, "_journals", lambda snapshot: episodes)
    return episodes, state


def _vla_import(tmp_path, state):
    from enactive.training.rl.common.rlt_import import prepare_replay_import
    from enactive.training.rl.common.rlt_journal import EpisodeJournal, contract_digest

    contract = deepcopy(state["runner"]["contract_payload"])
    episode, trajectory = deepcopy(_native_episode())
    episode["metadata"].update(contract=contract_digest(contract))
    for chunk in episode["chunks"]:
        chunk["source"] = "vla"
    trajectory["forward_inputs"]["source_actor"].zero_()
    journal = EpisodeJournal(tmp_path / "warmup-journal")
    journal.begin("warmup", episode["metadata"])
    for index, (chunk, intent) in enumerate(zip(episode["chunks"], episode["intents"], strict=True)):
        journal.record_intent("warmup", index, intent)
        journal.append("warmup", index, chunk)
    journal.finalize("warmup", "success")
    snapshot = tmp_path / "warmup-snapshot"
    snapshot.mkdir()
    (snapshot / "complete").write_text("three-worker-rlt-v2\n")
    torch.save(
        {"contract_payload": contract, "contract": contract_digest(contract), "journal_dir": str(journal.root)},
        snapshot / "runner.pt",
    )
    manifest = prepare_replay_import({"snapshot": str(snapshot), "episode_ids": ["warmup"]}, contract)
    state["runner"]["contract_payload"]["replay_import_digest"] = manifest["digest"]
    state["trajectories"].insert(0, trajectory)
    return manifest


def test_imported_vla_reward_is_verified_and_must_reach_the_learner(tmp_path, monkeypatch):
    _episodes, state = _native_run(tmp_path, monkeypatch, (False, False))
    manifest = _vla_import(tmp_path, state)
    arguments = (
        _evaluation(1.0, (True, False)),
        _evaluation(0.2),
        _evaluation(0.9, (True, True)),
        _evaluation(0.3),
        tmp_path,
    )
    report = behavior.assess_rlt_behavior(*arguments, replay_import=manifest)
    assert report["native"]["rewards"]["positive_steps"] == 1
    assert report["native"]["rewards"]["zero_steps"] == 11
    assert report["native"]["imported_episodes"] == 1
    assert "trial-0" in report["native"]["training_episode_ids"]
    assert not report["task_learning"]["proven"]
    assert not report["task_learning"]["checks"]["positive_reward_consumed_before_actor"]
    path = tmp_path / "training_updates.jsonl"
    updates = [json.loads(line) for line in path.read_text().splitlines()]
    updates[0].update({"critic/sampled_positive_reward_fraction": 0.25, "critic/sampled_zero_reward_fraction": 0.75})
    path.write_text("\n".join(json.dumps(row) for row in updates))
    report = behavior.assess_rlt_behavior(*arguments, replay_import=manifest)
    assert report["task_learning"]["proven"]
    for evaluation in arguments[:4]:
        evaluation["closed_loop"]["episodes"][0]["episode_id"] = "trial-0"
    report = behavior.assess_rlt_behavior(*arguments, replay_import=manifest)
    assert not report["task_learning"]["checks"]["closed_loop_is_heldout"]


@pytest.mark.parametrize(
    "mutation", ["omitted_manifest", "omitted_trajectory", "source_actor", "reward", "journal", "contract"]
)
def test_imported_warmup_cannot_hide_missing_or_changed_evidence(tmp_path, monkeypatch, mutation):
    _episodes, state = _native_run(tmp_path, monkeypatch)
    manifest = _vla_import(tmp_path, state)
    if mutation == "omitted_manifest":
        manifest = None
    elif mutation == "omitted_trajectory":
        state["trajectories"].pop(0)
    elif mutation == "source_actor":
        state["trajectories"][0]["forward_inputs"]["source_actor"].fill_(True)
    elif mutation == "reward":
        state["trajectories"][0]["rewards"].zero_()
    elif mutation == "journal":
        (tmp_path / "warmup-journal/warmup/changed").write_text("changed")
    else:
        state["runner"]["contract_payload"]["actor"]["action_dim"] += 1
    with pytest.raises((AssertionError, ValueError)):
        behavior._native_evidence(tmp_path, manifest)


@pytest.mark.parametrize("updates_per_episode", [4, 8])
def test_learning_requires_reward_coverage_and_paired_heldout_improvement(tmp_path, monkeypatch, updates_per_episode):
    _native_run(tmp_path, monkeypatch, updates_per_episode=updates_per_episode)
    report = behavior.assess_rlt_behavior(
        _evaluation(1.0, (True, False)), _evaluation(0.2), _evaluation(0.9, (True, True)), _evaluation(0.3), tmp_path
    )
    assert report["task_learning"]["proven"]
    assert report["native"]["rewards"]["positive_steps"] == 1
    assert report["native"]["rewards"]["zero_steps"] == 7  # Excludes two padded steps per episode.
    assert report["open_loop"]["zero_command"]["normalized_mae"] == 1.0
    assert report["takeover_gap"]["lost_teacher_successes"] == ["heldout-0"]
    assert report["closed_loop"]["gained_over_teacher"] == ["heldout-1"]
    assert report["native"]["learner_rewards"]["critic_updates"] == updates_per_episode * 2


def test_old_all_zero_reward_all_failure_canary_cannot_prove_learning(tmp_path, monkeypatch):
    _native_run(tmp_path, monkeypatch, (False, False))
    report = behavior.assess_rlt_behavior(
        _evaluation(1.0), _evaluation(0.2), _evaluation(0.9), _evaluation(0.3), tmp_path
    )
    assert not report["task_learning"]["proven"]
    assert not report["task_learning"]["checks"]["positive_native_reward"]
    assert not report["task_learning"]["checks"]["improves_initial_closed_loop"]
    assert not report["native"]["rewards"]["both_present"]


def test_open_loop_improvement_alone_cannot_be_evidence_of_learning(tmp_path, monkeypatch):
    _native_run(tmp_path, monkeypatch)
    report = behavior.assess_rlt_behavior(
        _evaluation(1.0), _evaluation(-1.0), _evaluation(0.0), _evaluation(0.3), tmp_path
    )
    assert report["open_loop_diagnostics"]["beats_initial_open_loop"]
    assert not report["open_loop_diagnostics"]["beats_zero_command_open_loop"]
    assert not report["task_learning"]["checks"]["improves_teacher_closed_loop"]
    assert not report["task_learning"]["proven"]


@pytest.mark.parametrize(
    "teacher_successes,trained_successes",
    [
        ((True, False), (True, False)),  # Matching SFT is not an improvement.
        ((True, True), (True, True)),  # A perfect SFT baseline leaves no gain to prove.
        ((True, False), (False, True)),  # A different success cannot hide a lost one.
    ],
)
def test_preservation_or_exchanged_successes_do_not_beat_sft(
    tmp_path, monkeypatch, teacher_successes, trained_successes
):
    _native_run(tmp_path, monkeypatch)
    report = behavior.assess_rlt_behavior(
        _evaluation(1.0, teacher_successes),
        _evaluation(0.2),
        _evaluation(0.9, trained_successes),
        _evaluation(0.3),
        tmp_path,
    )
    assert report["task_learning"]["checks"]["improves_initial_closed_loop"]
    assert report["task_learning"]["checks"]["improves_bc_only_closed_loop"]
    assert not report["task_learning"]["proven"]
    assert (
        not report["task_learning"]["checks"]["improves_teacher_closed_loop"]
        or not report["task_learning"]["checks"]["preserves_teacher_successes"]
    )


def test_reward_learning_can_depart_from_demonstration_actions(tmp_path, monkeypatch):
    _native_run(tmp_path, monkeypatch)
    report = behavior.assess_rlt_behavior(
        _evaluation(1.0, (True, False)),
        _evaluation(0.8),
        _evaluation(-0.8, (True, True)),
        _evaluation(0.9, (True, False)),
        tmp_path,
    )
    assert report["task_learning"]["proven"]
    assert not report["open_loop_diagnostics"]["beats_initial_open_loop"]
    assert not report["open_loop_diagnostics"]["beats_zero_command_open_loop"]
    assert report["trained_comparisons"]["teacher"]["normalized_mae"]["improvement"] < 0
    assert report["trained_comparisons"]["bc_only"]["normalized_rmse"]["improvement"] < 0


@pytest.mark.parametrize("mutation", ["settings", "ids", "files", "target", "scale", "episode", "empty", "nan"])
def test_mismatched_or_invalid_evidence_is_rejected(tmp_path, mutation):
    teacher, initial, trained = _evaluation(1.0), _evaluation(0.2), _evaluation(0.9)
    data = trained["open_loop"]
    if mutation == "settings":
        trained["settings"]["seed"] += 1
    elif mutation == "ids":
        data["sample_ids"] = ["other"]
    elif mutation == "files":
        data["source_files_sha256"]["heldout.parquet"] = "changed"
    elif mutation == "target":
        data["samples"][0]["target"][0][0] = 0.0
    elif mutation == "scale":
        data["quantile_ranges"][0] = 3.0
    elif mutation == "episode":
        trained["closed_loop"]["episodes"][0]["episode_id"] = "other"
    else:
        data["samples"][0]["prediction"] = [] if mutation == "empty" else [[float("nan")] * 7]
    with pytest.raises(ValueError):
        behavior.assess_rlt_behavior(teacher, initial, trained, _evaluation(0.3), tmp_path)


def test_range_diagnostic_uses_raw_reference_not_clipped_actor_actions(tmp_path, monkeypatch):
    episodes, state = _native_run(tmp_path, monkeypatch)
    for episode, trajectory in zip(episodes, state["trajectories"], strict=True):
        for chunk in episode["chunks"]:
            for side in ("obs", "next_obs"):
                chunk[side]["ref_chunk"] = torch.full_like(chunk[side]["ref_chunk"], 2.0)
        for side in ("curr_obs", "next_obs"):
            trajectory[side]["ref_chunk"].fill_(2.0)
    report = behavior.assess_rlt_behavior(
        _evaluation(1.0), _evaluation(0.2), _evaluation(0.9), _evaluation(0.3), tmp_path
    )
    assert report["native"]["raw_reference_range"]["outside_fraction"] == 1.0
    assert report["native"]["raw_reference_range"]["max_abs_normalized"] == 2.0


def test_heldout_overlap_lost_success_and_unrepeatable_outputs_are_not_learning(tmp_path, monkeypatch):
    episodes, _state = _native_run(tmp_path, monkeypatch)
    episodes[0]["metadata"]["environment_episode_id"] = "heldout-0"
    for chunk in episodes[0]["chunks"]:
        chunk["forward_evidence"][0]["episode_id"] = "heldout-0"
    teacher, initial, trained = _evaluation(1.0, (True, True)), _evaluation(0.2), _evaluation(0.9, (True, False))
    trained["open_loop"]["repeat_exact"] = False
    report = behavior.assess_rlt_behavior(teacher, initial, trained, _evaluation(0.3), tmp_path)
    assert not report["task_learning"]["proven"]
    for key in ("closed_loop_is_heldout", "preserves_teacher_successes", "seeded_open_loop_repeat"):
        assert not report["task_learning"]["checks"][key]


def test_reward_without_actual_native_success_is_rejected(tmp_path, monkeypatch):
    _episodes, state = _native_run(tmp_path, monkeypatch, (False, False))
    state["trajectories"][0]["rewards"][-1, 0, 0] = torch.tensor(1.0)
    with pytest.raises(AssertionError, match="replay/rewards"):
        behavior.assess_rlt_behavior(_evaluation(1.0), _evaluation(0.2), _evaluation(0.9), _evaluation(0.3), tmp_path)


def test_bc_only_explaining_same_improvement_is_not_rl_gain(tmp_path, monkeypatch):
    _native_run(tmp_path, monkeypatch)
    learned = _evaluation(0.9, (True, True))
    report = behavior.assess_rlt_behavior(_evaluation(1.0), _evaluation(0.2), learned, deepcopy(learned), tmp_path)
    assert report["task_learning"]["checks"]["improves_initial_closed_loop"]
    assert not report["task_learning"]["checks"]["improves_bc_only_closed_loop"]
    assert not report["task_learning"]["proven"]


@pytest.mark.parametrize("positive_step", [None, 6])
def test_positive_replay_reward_must_be_consumed_before_a_q_actor_update(tmp_path, monkeypatch, positive_step):
    _native_run(tmp_path, monkeypatch)
    path = tmp_path / "training_updates.jsonl"
    updates = [json.loads(line) for line in path.read_text().splitlines()]
    for row in updates:
        positive = 0.25 if row["train/critic_updates"] == positive_step else 0.0
        row.update(
            {"critic/sampled_positive_reward_fraction": positive, "critic/sampled_zero_reward_fraction": 1 - positive}
        )
    path.write_text("\n".join(json.dumps(row) for row in updates))
    report = behavior.assess_rlt_behavior(
        _evaluation(1.0), _evaluation(0.2), _evaluation(0.9, (True, True)), _evaluation(0.3), tmp_path
    )
    assert report["task_learning"]["checks"]["positive_native_reward"]
    assert not report["task_learning"]["checks"]["positive_reward_consumed_before_actor"]
    assert not report["task_learning"]["proven"]
