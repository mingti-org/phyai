"""Reward calculators for online navigation RL outcomes."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
from typing import Any

import torch

from .metrics import (
    distance_to_reference_path_cm,
    per_action_progress_cm,
    valid_action_indices,
    xy_path_from_cm_payload,
)


class RewardCalculator(ABC):
    """Compute action-level rewards from navigation episode outcomes."""

    @abstractmethod
    def compute(
        self,
        *,
        outcomes: list[dict[str, Any]],
        action_valid_mask: list[list[bool]],
        terminal_rewards: list[list[float]],
        terminations: list[list[bool]],
        truncations: list[list[bool]],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Return rewards shaped as [batch, action_horizon] and debug components."""


@dataclass(frozen=True)
class NavigationOutcomeReward(RewardCalculator):
    """Place the terminal navigation outcome score on the last valid action."""

    def compute(
        self,
        *,
        outcomes: list[dict[str, Any]],
        action_valid_mask: list[list[bool]],
        terminal_rewards: list[list[float]],
        terminations: list[list[bool]],
        truncations: list[list[bool]],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del outcomes
        action_count = len(action_valid_mask[0]) if action_valid_mask else 1
        rewards = torch.zeros((len(terminal_rewards), action_count), dtype=torch.float32)
        terminal = torch.zeros_like(rewards)
        for index, mask in enumerate(action_valid_mask):
            valid_indices = valid_action_indices(mask)
            has_boundary = bool(terminations[index][0] or truncations[index][0])
            has_reward = bool(terminal_rewards[index][0])
            if not valid_indices and not has_boundary and not has_reward:
                continue
            last_valid = valid_indices[-1] if valid_indices else action_count - 1
            value = float(terminal_rewards[index][0])
            rewards[index, last_valid] = value
            terminal[index, last_valid] = value
        return rewards, {"terminal": terminal}


@dataclass(frozen=True)
class NavigationProgressReward(RewardCalculator):
    """Reward navigation progress from reference paths or distance deltas.

    Reference-path distances are centimeters. Habitat-style ``distance_to_goal``
    metrics are meters. Progress reward is emitted in meters, so a 100 cm
    improvement contributes 1.0 before scaling.
    """

    progress_scale: float = 1.0
    success_bonus: float = 1.0
    collision_penalty: float = 0.05
    negative_progress_penalty: float = 0.0
    step_penalty: float = 0.0
    truncation_penalty: float = 0.0
    terminal_failure_penalty: float = 0.0
    off_path_penalty: float = 0.0
    off_path_margin_m: float = 1.0
    final_distance_penalty: float = 0.0
    final_distance_margin_m: float = 0.0
    wide_goal_bonus: float = 0.0
    wide_goal_radius_m: float = 3.0
    max_progress_reward: float = 0.0
    near_goal_stop_bonus: float = 0.0
    near_goal_no_stop_penalty: float = 0.0
    near_goal_overshoot_penalty: float = 0.0
    near_goal_radius_m: float = 1.0
    false_stop_penalty: float = 0.0
    false_stop_distance_scale: float = 0.0
    false_stop_radius_m: float = 1.0

    def compute(
        self,
        *,
        outcomes: list[dict[str, Any]],
        action_valid_mask: list[list[bool]],
        terminal_rewards: list[list[float]],
        terminations: list[list[bool]],
        truncations: list[list[bool]],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del terminal_rewards
        action_count = len(action_valid_mask[0]) if action_valid_mask else 1
        rewards = torch.zeros((len(outcomes), action_count), dtype=torch.float32)
        progress = torch.zeros_like(rewards)
        distance_progress = torch.zeros_like(rewards)
        terminal = torch.zeros_like(rewards)
        collision = torch.zeros_like(rewards)
        negative_progress = torch.zeros_like(rewards)
        step_cost = torch.zeros_like(rewards)
        truncation = torch.zeros_like(rewards)
        terminal_failure = torch.zeros_like(rewards)
        off_path = torch.zeros_like(rewards)
        final_distance_cost = torch.zeros_like(rewards)
        wide_goal = torch.zeros_like(rewards)
        near_goal_stop = torch.zeros_like(rewards)
        near_goal_no_stop = torch.zeros_like(rewards)
        near_goal_overshoot = torch.zeros_like(rewards)
        false_stop = torch.zeros_like(rewards)
        for index, (outcome, mask) in enumerate(zip(outcomes, action_valid_mask, strict=True)):
            valid_indices = valid_action_indices(mask)
            if not valid_indices:
                continue
            explicit_progress = _outcome_float(
                outcome,
                "path_progress_raw_delta_m",
                "path_progress_delta_m",
            )
            signed_distance_progress = _signed_distance_progress_m(outcome)
            if explicit_progress is not None:
                path_delta = max(0.0, explicit_progress)
                distance_delta = max(0.0, signed_distance_progress)
                best_delta = max(path_delta, distance_delta)
                if best_delta > 0.0:
                    value = self._clip_progress(best_delta * self.progress_scale)
                    action_index = valid_indices[-1]
                    rewards[index, action_index] += value
                    progress[index, action_index] = value
                    if distance_delta >= path_delta and distance_delta > 0.0:
                        distance_progress[index, action_index] = value
            else:
                per_action_progress = per_action_progress_cm(
                    actual_path=xy_path_from_cm_payload(
                        outcome.get("actual_pose_trajectory_xyzyaw_cm_deg", []),
                        min_len=2,
                    ),
                    reference_path=xy_path_from_cm_payload(
                        outcome.get("ground_truth_path_xyz_cm", []),
                        min_len=2,
                    ),
                    action_count=len(valid_indices),
                )
                if any(value > 0.0 for value in per_action_progress):
                    for offset, action_index in enumerate(valid_indices):
                        value = self._clip_progress(
                            (per_action_progress[offset] / 100.0) * self.progress_scale
                        )
                        rewards[index, action_index] += value
                        progress[index, action_index] = value
                else:
                    value = self._clip_progress(
                        _distance_progress_m(outcome) * self.progress_scale
                    )
                    if value > 0.0:
                        action_index = valid_indices[-1]
                        rewards[index, action_index] += value
                        progress[index, action_index] = value
                        distance_progress[index, action_index] = value

            last_valid = valid_indices[-1]
            penalty_candidates = [
                value
                for value in (explicit_progress, signed_distance_progress)
                if value is not None
            ]
            penalty_base_delta = min(penalty_candidates) if penalty_candidates else None
            if self.negative_progress_penalty and penalty_base_delta is not None and penalty_base_delta < 0.0:
                penalty = self.negative_progress_penalty * abs(penalty_base_delta)
                rewards[index, last_valid] -= penalty
                negative_progress[index, last_valid] -= penalty
            if self.step_penalty:
                executed = _outcome_float(outcome, "chunk_executed_action_count")
                step_count = int(executed) if executed is not None else len(valid_indices)
                penalty = self.step_penalty * float(max(1, step_count))
                rewards[index, last_valid] -= penalty
                step_cost[index, last_valid] -= penalty
            if bool(terminations[index][0]) and bool(outcome.get("success", False)):
                rewards[index, last_valid] += self.success_bonus
                terminal[index, last_valid] += self.success_bonus
            if bool(truncations[index][0]) and self.truncation_penalty:
                rewards[index, last_valid] -= self.truncation_penalty
                truncation[index, last_valid] -= self.truncation_penalty
            if (
                bool(terminations[index][0])
                and not bool(outcome.get("success", False))
                and self.terminal_failure_penalty
            ):
                rewards[index, last_valid] -= self.terminal_failure_penalty
                terminal_failure[index, last_valid] -= self.terminal_failure_penalty
            if self.collision_penalty:
                penalty = self.collision_penalty * float(outcome.get("collision_count", 0.0))
                rewards[index, last_valid] -= penalty
                collision[index, last_valid] -= penalty
            if self.off_path_penalty:
                excess_m = _off_path_excess_m(outcome, margin_m=self.off_path_margin_m)
                if excess_m > 0.0:
                    penalty = self.off_path_penalty * excess_m
                    rewards[index, last_valid] -= penalty
                    off_path[index, last_valid] -= penalty
            near_goal_seen = _near_goal_seen(outcome, radius_m=self.near_goal_radius_m)
            executed_stop = _executed_stop(outcome)
            predicted_stop = _predicted_stop(outcome, executed_stop=executed_stop)
            final_distance = _final_distance_m(outcome)
            has_terminal_boundary = bool(terminations[index][0] or truncations[index][0])
            if (
                self.wide_goal_bonus
                and self.wide_goal_radius_m > 0.0
                and has_terminal_boundary
                and final_distance is not None
                and final_distance <= self.wide_goal_radius_m
            ):
                rewards[index, last_valid] += self.wide_goal_bonus
                wide_goal[index, last_valid] += self.wide_goal_bonus
            if self.final_distance_penalty and final_distance is not None and has_terminal_boundary:
                excess_m = max(0.0, final_distance - max(0.0, self.final_distance_margin_m))
                if excess_m > 0.0:
                    penalty = self.final_distance_penalty * excess_m
                    rewards[index, last_valid] -= penalty
                    final_distance_cost[index, last_valid] -= penalty
            if self.near_goal_stop_bonus and executed_stop and near_goal_seen:
                rewards[index, last_valid] += self.near_goal_stop_bonus
                near_goal_stop[index, last_valid] += self.near_goal_stop_bonus
            if (
                predicted_stop
                and not bool(outcome.get("success", False))
                and final_distance is not None
                and final_distance > self.false_stop_radius_m
            ):
                excess_m = max(0.0, final_distance - max(0.0, self.false_stop_radius_m))
                penalty = self.false_stop_penalty + self.false_stop_distance_scale * excess_m
                if penalty > 0.0:
                    rewards[index, last_valid] -= penalty
                    false_stop[index, last_valid] -= penalty
            if self.near_goal_no_stop_penalty and near_goal_seen and not predicted_stop:
                rewards[index, last_valid] -= self.near_goal_no_stop_penalty
                near_goal_no_stop[index, last_valid] -= self.near_goal_no_stop_penalty
            if (
                self.near_goal_overshoot_penalty
                and near_goal_seen
                and final_distance is not None
                and final_distance > self.near_goal_radius_m
            ):
                overshoot = max(0.0, final_distance - self.near_goal_radius_m)
                penalty = self.near_goal_overshoot_penalty * max(1.0, overshoot)
                rewards[index, last_valid] -= penalty
                near_goal_overshoot[index, last_valid] -= penalty
        components = {
            "progress": progress,
            "distance_progress": distance_progress,
            "terminal": terminal,
            "collision": collision,
            "negative_progress": negative_progress,
            "step_cost": step_cost,
            "truncation": truncation,
            "terminal_failure": terminal_failure,
            "off_path": off_path,
            "final_distance": final_distance_cost,
            "wide_goal": wide_goal,
            "near_goal_stop": near_goal_stop,
            "near_goal_no_stop": near_goal_no_stop,
            "near_goal_overshoot": near_goal_overshoot,
            "false_stop": false_stop,
        }
        return rewards, components

    def _clip_progress(self, value: float) -> float:
        if self.max_progress_reward <= 0.0:
            return value
        return min(float(value), float(self.max_progress_reward))


def build_reward_calculator(config: dict[str, Any] | None) -> RewardCalculator:
    reward = dict(config or {})
    if "name" in reward:
        raise ValueError("reward.name is no longer supported; use reward.type")
    reward_name = str(reward.get("type", "navigation_outcome")).lower()
    if reward_name == "navigation_outcome":
        return NavigationOutcomeReward()
    if reward_name == "navigation_progress":
        return NavigationProgressReward(
            progress_scale=float(reward.get("progress_scale", 1.0)),
            success_bonus=float(reward.get("success_bonus", 1.0)),
            collision_penalty=float(reward.get("collision_penalty", 0.05)),
            negative_progress_penalty=float(reward.get("negative_progress_penalty", 0.0)),
            step_penalty=float(reward.get("step_penalty", 0.0)),
            truncation_penalty=float(reward.get("truncation_penalty", 0.0)),
            terminal_failure_penalty=float(reward.get("terminal_failure_penalty", 0.0)),
            off_path_penalty=float(reward.get("off_path_penalty", 0.0)),
            off_path_margin_m=float(reward.get("off_path_margin_m", 1.0)),
            final_distance_penalty=float(reward.get("final_distance_penalty", 0.0)),
            final_distance_margin_m=float(reward.get("final_distance_margin_m", 0.0)),
            wide_goal_bonus=float(reward.get("wide_goal_bonus", 0.0)),
            wide_goal_radius_m=float(reward.get("wide_goal_radius_m", 3.0)),
            max_progress_reward=float(reward.get("max_progress_reward", 0.0)),
            near_goal_stop_bonus=float(reward.get("near_goal_stop_bonus", 0.0)),
            near_goal_no_stop_penalty=float(reward.get("near_goal_no_stop_penalty", 0.0)),
            near_goal_overshoot_penalty=float(reward.get("near_goal_overshoot_penalty", 0.0)),
            near_goal_radius_m=float(reward.get("near_goal_radius_m", 1.0)),
            false_stop_penalty=float(reward.get("false_stop_penalty", 0.0)),
            false_stop_distance_scale=float(reward.get("false_stop_distance_scale", 0.0)),
            false_stop_radius_m=float(reward.get("false_stop_radius_m", 1.0)),
        )
    raise ValueError(f"unsupported reward.type={reward_name!r}")


def _distance_progress_m(outcome: dict[str, Any]) -> float:
    return max(0.0, _signed_distance_progress_m(outcome))


def _signed_distance_progress_m(outcome: dict[str, Any]) -> float:
    raw_delta = _outcome_float(outcome, "distance_progress_raw_delta_m")
    if raw_delta is not None:
        return raw_delta
    previous_m = _outcome_float(
        outcome,
        "previous_distance_to_goal",
        "previous_distance_to_goal_m",
    )
    current_m = _outcome_float(outcome, "distance_to_goal", "distance_to_goal_m")
    if previous_m is not None and current_m is not None:
        return previous_m - current_m

    previous_cm = _outcome_float(outcome, "previous_distance_cm")
    current_cm = _outcome_float(outcome, "final_distance_cm", "current_distance_cm")
    if previous_cm is not None and current_cm is not None:
        return (previous_cm - current_cm) / 100.0
    return 0.0


def _off_path_excess_m(outcome: dict[str, Any], *, margin_m: float) -> float:
    actual = xy_path_from_cm_payload(
        outcome.get("actual_pose_trajectory_xyzyaw_cm_deg", []),
        min_len=1,
    )
    reference = xy_path_from_cm_payload(
        outcome.get("ground_truth_path_xyz_cm", []),
        min_len=2,
    )
    if not actual or not reference:
        return 0.0
    distance_cm = distance_to_reference_path_cm(actual[-1], reference)
    if distance_cm is None:
        return 0.0
    return max(0.0, distance_cm / 100.0 - max(0.0, float(margin_m)))


def _near_goal_seen(outcome: dict[str, Any], *, radius_m: float) -> bool:
    values = [
        _outcome_float(outcome, "chunk_min_distance_to_goal"),
        _outcome_float(outcome, "min_distance_to_goal"),
        _outcome_float(outcome, "distance_to_goal", "distance_to_goal_m"),
    ]
    final_cm = _outcome_float(outcome, "final_distance_cm")
    if final_cm is not None:
        values.append(final_cm / 100.0)
    return any(value is not None and value <= radius_m for value in values)


def _final_distance_m(outcome: dict[str, Any]) -> float | None:
    final_distance = _outcome_float(outcome, "distance_to_goal", "distance_to_goal_m")
    final_cm = _outcome_float(outcome, "final_distance_cm")
    if final_distance is None and final_cm is not None:
        final_distance = final_cm / 100.0
    return final_distance


def _executed_stop(outcome: dict[str, Any]) -> bool:
    return bool(
        outcome.get("chunk_contains_stop", outcome.get("stopped", False))
        or outcome.get("stop_allowed", False)
    )


def _predicted_stop(outcome: dict[str, Any], *, executed_stop: bool) -> bool:
    if "stop_predicted" in outcome:
        return bool(outcome.get("stop_predicted")) or executed_stop
    return executed_stop


def _outcome_float(outcome: dict[str, Any], *keys: str) -> float | None:
    for key in keys:
        value = _finite_float(outcome.get(key))
        if value is not None:
            return value
    metrics = outcome.get("metrics")
    if isinstance(metrics, dict):
        for key in keys:
            value = _finite_float(metrics.get(key))
            if value is not None:
                return value
    return None


def _finite_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


__all__ = [
    "NavigationOutcomeReward",
    "NavigationProgressReward",
    "RewardCalculator",
    "build_reward_calculator",
]
