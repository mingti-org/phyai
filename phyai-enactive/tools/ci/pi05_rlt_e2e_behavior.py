"""Paired finite-smoke evidence; numerical reproducibility alone is not learning."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from enactive.modeling.models.common.rlt_action import RLTActionEncoding
from tools.ci.pi05_e2e_evaluation import action_metrics
from tools.ci.pi05_rlt_e2e_checks import _replay_episodes, _snapshot, _updates, _verify_trajectory


def _paired_evaluations(evaluations: dict[str, dict]) -> tuple[dict, dict, list[str]]:
    teacher = evaluations["teacher"]
    reference = teacher["open_loop"]
    ids = reference["sample_ids"]
    files = reference["source_files_sha256"]
    scale = np.asarray(reference["quantile_ranges"], dtype=np.float64)
    if not ids or len(set(ids)) != len(ids) or not files:
        raise ValueError("Paired evaluation needs nonempty unique sample IDs and source files")
    episode_ids = [item["episode_id"] for item in teacher["closed_loop"]["episodes"]]
    if not episode_ids or len(set(episode_ids)) != len(episode_ids):
        raise ValueError("Paired evaluation needs nonempty unique closed-loop episode IDs")
    metrics, successes = {}, {}
    for name, evaluation in evaluations.items():
        data = evaluation["open_loop"]
        if (
            evaluation["settings"] != teacher["settings"]
            or data["sample_ids"] != ids
            or data["source_files_sha256"] != files
            or not np.array_equal(np.asarray(data["quantile_ranges"]), scale)
        ):
            raise ValueError(f"Paired evaluation settings, samples, files or action scales differ: {name}")
        if len(data["samples"]) != len(ids) or len(reference["samples"]) != len(ids):
            raise ValueError("Paired evaluation sample count differs from its IDs")
        predicted, targets = [], []
        for identity, sample, expected in zip(ids, data["samples"], reference["samples"], strict=True):
            if (
                sample["sample_id"] != identity
                or expected["sample_id"] != identity
                or sample["target"] != expected["target"]
            ):
                raise ValueError(f"Paired evaluation sample identity or targets differ: {name}")
            # Validate each sample before concatenation; aggregate shape equality
            # must not hide two samples with different prediction lengths.
            action_metrics(sample["prediction"], sample["target"], scale)
            predicted.append(np.asarray(sample["prediction"], dtype=np.float64))
            targets.append(np.asarray(sample["target"], dtype=np.float64))
        target = np.concatenate(targets)
        metrics[name] = action_metrics(np.concatenate(predicted), target, scale)
        episodes = evaluation["closed_loop"]["episodes"]
        if [item["episode_id"] for item in episodes] != episode_ids:
            raise ValueError(f"Paired closed-loop episode IDs differ: {name}")
        if any(type(item["success"]) is not bool for item in episodes):
            raise ValueError("Native success evidence must contain boolean outcomes")
        successes[name] = {item["episode_id"] for item in episodes if item["success"]}
    metrics["zero_command"] = action_metrics(np.zeros_like(target), target, scale)
    return metrics, successes, episode_ids


def _native_evidence(root: Path, replay_import: dict | None = None) -> dict:
    result = json.loads((root / "result.json").read_text())
    count = result["episodes"]
    if result.get("fixture") is not False or type(count) is not int or count <= 0:
        raise ValueError("Behavior evidence requires completed nonempty native episodes")
    state = _snapshot(root / "checkpoints" / f"round-{count:06d}")
    episodes = _replay_episodes(state, replay_import)
    imported_count = len(replay_import["episodes"]) if replay_import else 0
    if len(episodes) != count + imported_count:
        raise ValueError("Native replay and journal episode counts differ")
    contract = state["runner"]["contract_payload"]
    actor = contract["actor"]
    updates_per_episode = contract["algorithm"]["update_epoch"]
    if type(updates_per_episode) is not int or updates_per_episode <= 0 or updates_per_episode % 4:
        raise ValueError("Native learning evidence needs a positive multiple of four critic updates per episode")
    encoding = RLTActionEncoding(actor["action_dim"], actor["action_encoding"])
    encoding.load_state_dict(
        {
            key.removeprefix("actor.encoding."): value
            for key, value in state["learner"]["model"].items()
            if key.startswith("actor.encoding.")
        },
        strict=True,
    )
    positive = zero = outside = elements = 0
    max_abs = 0.0
    outcomes, training_ids = [], []
    updates = _updates(root)
    sampled = np.asarray(
        [
            [row["critic/sampled_positive_reward_fraction"], row["critic/sampled_zero_reward_fraction"]]
            for row in updates
        ]
    )
    if (
        not len(updates)
        or not np.isfinite(sampled).all()
        or not ((sampled >= 0) & (sampled <= 1)).all()
        or not np.allclose(sampled.sum(axis=1), 1.0, rtol=0, atol=1e-6)
    ):
        raise ValueError("Native learner must report actual binary reward sampling coverage")
    positive_updates = [
        int(row["train/critic_updates"]) for row, values in zip(updates, sampled, strict=True) if values[0] > 0
    ]
    actor_updates = [
        int(row["train/critic_updates"]) for row in updates if "sac/actor_loss" in row and row["actor/q_weight"] > 0
    ]
    consumed_before_actor = bool(positive_updates and actor_updates and min(positive_updates) <= max(actor_updates))
    for ordinal, (episode, trajectory) in enumerate(zip(episodes, state["trajectories"], strict=True)):
        _verify_trajectory(
            episode,
            trajectory,
            max(0, ordinal - imported_count),
            updates_per_episode=updates_per_episode,
            source="vla" if ordinal < imported_count else "actor",
        )
        rewards = trajectory["rewards"][trajectory["forward_inputs"]["valid_mask"]]
        positive += int((rewards > 0).sum())
        zero += int((rewards == 0).sum())
        outcomes.append(episode["outcome"]["outcome"])
        training_ids.append(episode["metadata"]["environment_episode_id"])
        for chunk in episode["chunks"]:
            obs = chunk["obs"]
            normalized = encoding.encode(obs["ref_chunk"][:, : actor["chunk_size"]].float(), obs["proprio"].float())
            normalized = normalized[:, : chunk["valid_count"]]
            if not normalized.numel() or not torch.isfinite(normalized).all():
                raise ValueError("Native raw reference actions must be nonempty and finite")
            outside += int((normalized.abs() > 1).sum())
            elements += normalized.numel()
            max_abs = max(max_abs, float(normalized.abs().max()))
    return {
        "training_episode_ids": training_ids,
        "imported_episodes": imported_count,
        "learner_rewards": {
            "critic_updates": len(updates),
            "positive_reward_updates": positive_updates,
            "actor_update_steps": actor_updates,
            "positive_consumed_before_actor_update": consumed_before_actor,
            "zero_consumed": bool((sampled[:, 1] > 0).any()),
            "scope": "Measured valid minibatches in real critic forwards; actor must update after positive-reward consumption",
        },
        "rewards": {
            "positive_steps": positive,
            "zero_steps": zero,
            "success_episodes": outcomes.count("success"),
            "failure_episodes": outcomes.count("failure"),
            "positive_present": positive > 0,
            "zero_present": zero > 0,
            "both_present": positive > 0 and zero > 0,
            "scope": "Actual confirmed replay steps; padding excluded; native failure reward is zero",
        },
        "raw_reference_range": {
            "encoding_version": actor["action_encoding"]["version"],
            "encoding_buffers": {name: value.tolist() for name, value in encoding.state_dict().items()},
            "elements": elements,
            "outside_elements": outside,
            "outside_fraction": outside / elements,
            "max_abs_normalized": max_abs,
            "scope": "Reference at confirmed control steps, before clipping, using saved actor encoding",
        },
    }


def assess_rlt_behavior(
    teacher: dict, initial: dict, trained: dict, bc_only: dict, native_run: Path, *, replay_import: dict | None = None
) -> dict:
    """Require strict held-out gains over the SFT teacher and real reward consumption.

    The caller must evaluate the original SFT policy as ``teacher``; a feature
    checkpoint qualifies only when its SFT action policy was preserved exactly.
    """
    evaluations = {"teacher": teacher, "initial": initial, "trained": trained, "bc_only": bc_only}
    metrics, successes, ids = _paired_evaluations(evaluations)
    native = _native_evidence(Path(native_run), replay_import)
    comparisons = {}
    for baseline in ("teacher", "initial", "bc_only", "zero_command"):
        comparisons[baseline] = {
            name: {
                "before": metrics[baseline][name],
                "after": metrics["trained"][name],
                "improvement": metrics[baseline][name] - metrics["trained"][name],
            }
            for name in ("normalized_mae", "normalized_rmse")
        }
    # Demonstration distance is diagnostic: successful reward-driven control
    # need not imitate the particular recorded trajectory more closely.
    margin = 1e-6
    lost_teacher = sorted(successes["teacher"] - successes["trained"])
    gained_teacher = sorted(successes["trained"] - successes["teacher"])
    lost_initial = sorted(successes["initial"] - successes["trained"])
    gained = sorted(successes["trained"] - successes["initial"])
    overlap = sorted(set(ids) & set(native["training_episode_ids"]))
    checks = {
        "positive_native_reward": native["rewards"]["positive_present"],
        "zero_native_reward": native["rewards"]["zero_present"],
        "positive_reward_consumed_before_actor": native["learner_rewards"]["positive_consumed_before_actor_update"],
        "zero_reward_consumed": native["learner_rewards"]["zero_consumed"],
        "preserves_teacher_successes": not lost_teacher,
        "improves_teacher_closed_loop": bool(gained_teacher),
        "preserves_initial_successes": not lost_initial,
        "improves_initial_closed_loop": bool(gained),
        "improves_bc_only_closed_loop": (
            not (successes["bc_only"] - successes["trained"]) and bool(successes["trained"] - successes["bc_only"])
        ),
        "closed_loop_is_heldout": not overlap,
        "seeded_open_loop_repeat": all(item["open_loop"]["repeat_exact"] is True for item in evaluations.values()),
    }
    return {
        "scope": "Paired finite LIBERO smoke; no full-suite success-rate or universal learning claim",
        "open_loop": metrics,
        "trained_comparisons": comparisons,
        "native": native,
        "open_loop_diagnostics": {
            "scope": "Demonstration imitation only; lower error is neither necessary nor sufficient for reward-driven task learning",
            "minimum_improvement": margin,
            "beats_initial_open_loop": all(item["improvement"] > margin for item in comparisons["initial"].values()),
            "beats_zero_command_open_loop": all(
                item["improvement"] > margin for item in comparisons["zero_command"].values()
            ),
        },
        "takeover_gap": {
            "initial_minus_teacher": {
                name: metrics["initial"][name] - metrics["teacher"][name]
                for name in ("normalized_mae", "normalized_rmse")
            },
            "lost_teacher_successes": sorted(successes["teacher"] - successes["initial"]),
        },
        "closed_loop": {
            "episodes": [
                {"episode_id": identity, **{name: identity in values for name, values in successes.items()}}
                for identity in ids
            ],
            "successes": {name: len(values) for name, values in successes.items()},
            "lost_teacher_successes": lost_teacher,
            "lost_initial_successes": lost_initial,
            "gained_over_teacher": gained_teacher,
            "gained_over_initial": gained,
            "training_overlap": overlap,
        },
        "task_learning": {
            "proven": all(checks.values()),
            "checks": checks,
            "criterion": "Preserve paired SFT successes and complete at least one additional held-out episode, with reward consumption and BC-only controls",
            "unmet_conditions": [name for name, passed in checks.items() if not passed],
        },
    }
