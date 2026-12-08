"""RLinf vector-env adapter for local or remote Enactive simulator clients.

This layer owns online-RL rollout bookkeeping. Simulator-specific payload
parsing, coordinate conversion, and action discretization stay in
``enactive.runtime.simulator``.
"""

from __future__ import annotations

import math
import random
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from enactive.core.geometry.action import relative_action_to_trajectory
from enactive.runtime.inference.navigation.stop_gate import StopGateConfig, apply_stop_gate, fallback_non_stop_actions
from enactive.runtime.simulator.base import FORWARD
from enactive.training.rl.common.stop_gate import resolve_stop_gate_mode
from enactive.training.rl.common.metrics import project_progress
from enactive.training.rl.common.outcomes import OutcomeRecorder
from enactive.training.rl.common.rewards import build_reward_calculator
from enactive.training.rl.common.scheduling import (
    GroupIntegrityValidator,
    ResetStateSceneIndex,
    SceneBalancedSampler,
    UpdateAdmissionController,
)
from enactive.training.rl.common.status import post_json_status
from enactive.runtime.simulator import EpisodeSpec, SimulatorAdapter, SimulatorClient, create_simulator_adapter
from enactive.core.common.artifacts import safe_path_part as _safe_path_part


@dataclass
class _NoProgressTruncationConfig:
    enabled: bool = False
    min_steps: int = 64
    patience_chunks: int = 6
    min_delta_m: float = 0.02


@dataclass
class _SlotState:
    assignment: dict[str, Any]
    client: SimulatorClient
    done: bool = False
    emitted: bool = False
    submitted_action_count: int = 0
    executed_action_count: int = 0
    last_distance_to_goal: float | None = None
    last_path_progress_m: float | None = None
    min_distance_to_goal: float | None = None
    pose_trajectory_xyzyaw: list[list[float]] | None = None
    outcome: dict[str, Any] | None = None
    consecutive_stop_predictions: int = 0
    consecutive_small_movement_count: int = 0
    consecutive_state_stagnation_count: int = 0
    last_non_stop_actions: list[int] | None = None
    last_stop_blocked_reason: str = ""
    consecutive_no_progress_chunks: int = 0
    truncation_reason: str = ""


class SimulatorRLEnv:
    """Batch local or remote simulator clients as one RLinf chunked env."""

    simulator_name = "local"

    def __init__(
        self,
        *,
        cfg: Any | None = None,
        num_envs: int | None = None,
        seed_offset: int = 0,
        total_num_processes: int = 1,
        worker_info: Any | None = None,
    ) -> None:
        del worker_info
        self.cfg = _config_to_dict(cfg)
        self.num_envs = int(num_envs or self.cfg.get("total_num_envs", 1) or 1)
        self.seed = int(seed_offset)
        self.total_num_processes = int(total_num_processes)
        self.random = random.Random(int(self.cfg.get("seed", 0)) + self.seed)
        self.auto_reset = bool(self.cfg.get("auto_reset", True))
        self.is_eval = bool(self.cfg.get("is_eval", False))
        self.num_action_chunks = int(self.cfg.get("num_action_chunks", 16))
        self.valid_action_dim = int(self.cfg.get("valid_action_dim", 4))
        self.max_episode_steps = int(self.cfg.get("max_episode_steps", 512))
        self.max_steps_per_rollout_epoch = int(
            self.cfg.get("max_steps_per_rollout_epoch", self.max_episode_steps)
        )
        self.chunk_execute_horizon = int(
            self.cfg.get("chunk_execute_horizon", self.num_action_chunks)
        )
        if not 0 < self.chunk_execute_horizon <= self.num_action_chunks:
            raise ValueError("chunk_execute_horizon must be in [1, num_action_chunks]")
        self.algorithm_group_size = int(self.cfg.get("algorithm_group_size", 1))
        self.group_size = int(self.cfg.get("group_size", self.algorithm_group_size))
        if self.algorithm_group_size > 1 and self.num_envs % self.group_size:
            raise ValueError(
                f"{self.simulator_name} GRPO requires num_envs to be divisible "
                f"by group_size: num_envs={self.num_envs}, group_size={self.group_size}"
            )
        default_rollout_target = int(self.cfg.get("rollouts_per_update", 1)) * self.num_envs
        self.rollout_target_per_process = int(
            self.cfg.get("rollout_target_per_process", default_rollout_target)
        )
        self.run_metadata = dict(self.cfg.get("run_metadata") or {})
        self.task_type = str(self.cfg.get("task_type", self.simulator_name))
        self.policy_version = int(self.cfg.get("policy_version", 0))
        self.camera_height = float(self.cfg.get("camera_height", 0.88))
        self.max_act_calls = int(self.cfg.get("max_act_calls", self.max_episode_steps))
        self.trajectory_representation = str(
            self.cfg.get("trajectory_representation", "step_delta")
        ).lower()
        if self.trajectory_representation not in {"step_delta", "chunk_anchor"}:
            raise ValueError(
                "trajectory_representation must be step_delta or chunk_anchor"
            )
        self.reset_state_table = [dict(item) for item in self.cfg.get("tasks") or []]
        if not self.reset_state_table:
            self.reset_state_table = self._default_reset_state_table()
        if not self.reset_state_table:
            raise ValueError(f"{self.simulator_name} RL tasks must not be empty")
        for index, task in enumerate(self.reset_state_table):
            task.setdefault("task_id", task.get("episode_id", f"{self.simulator_name}_{index}"))
            task.setdefault("scene_id", "")
        if self.is_eval:
            self.rollout_target_per_process = self._eval_rollout_target_per_process()
        if self.rollout_target_per_process <= 0:
            raise ValueError("rollout_target_per_process must be positive")
        self._scene_index = ResetStateSceneIndex(self.reset_state_table)
        self._scene_sampler = SceneBalancedSampler(
            self._scene_index,
            ordered=bool(self.cfg.get("use_ordered_reset_state_ids", True)),
            seed=int(self.cfg.get("seed", 0)),
            specific_reset_id=self._parse_specific_reset_id(
                self.cfg.get("specific_reset_id")
            ),
        )
        target_rollouts = (
            self.rollout_target_per_process
            if self.is_eval
            else max(self.num_envs, self.rollout_target_per_process)
        )
        target_groups = max(1, target_rollouts // max(1, self.algorithm_group_size))
        self._admission = UpdateAdmissionController(
            algorithm="grpo" if self.algorithm_group_size > 1 else "ppo",
            target_groups=target_groups,
            group_size=max(1, self.algorithm_group_size),
            target_rollouts=target_rollouts,
        )
        self.reward_calculator = build_reward_calculator(
            self.cfg.get("reward") or {"type": "navigation_outcome"}
        )
        stop_gate_raw = dict(self.cfg.get("stop_gate") or {})
        self.stop_gate_config = _stop_gate_config(stop_gate_raw, chunk_execute_horizon=self.chunk_execute_horizon)
        self.stop_gate_require_near_goal = _as_bool(
            stop_gate_raw.get("require_near_goal", False)
        )
        self.stop_gate_near_goal_distance_m = float(
            stop_gate_raw.get("near_goal_distance_m", 1.0)
        )
        self.no_progress_truncation = _no_progress_truncation_config(
            self.cfg.get("no_progress_truncation") or {}
        )
        self.outcome_recorder = self._build_outcome_recorder()
        self.outcome_log_scope = str(self.cfg.get("outcome_log_scope", "terminal")).strip().lower()
        if self.outcome_log_scope not in {"terminal", "all"}:
            raise ValueError("outcome_log_scope must be terminal or all")
        self.outcome_log_detail = str(self.cfg.get("outcome_log_detail", "full")).strip().lower()
        if self.outcome_log_detail not in {"full", "compact"}:
            raise ValueError("outcome_log_detail must be full or compact")
        self.adapter = self._build_adapter()
        self._next_rollout_ordinal = 0
        self._assignment_generation = 0
        self._reset_state_ids_by_group: dict[int, int] = {}
        self._emitted_assignment_groups: set[tuple[str, ...]] = set()
        self._has_reset = False
        self._slots: list[_SlotState] = []

    def _backend_config(self) -> dict[str, Any]:
        return dict(self.cfg.get(self.simulator_name) or {})

    def _build_adapter(self) -> SimulatorAdapter:
        return create_simulator_adapter(
            self.simulator_name,
            debug_dir_fallback=Path(str(self.run_metadata.get("run_output_dir", "."))),
        )

    def _build_client(self) -> SimulatorClient:
        raise NotImplementedError

    def _build_client_for_slot(
        self,
        slot_index: int,
        assignment: dict[str, Any],
    ) -> SimulatorClient:
        del slot_index, assignment
        return self._build_client()

    def _default_reset_state_table(self) -> list[dict[str, Any]]:
        return []

    def _build_outcome_recorder(self) -> OutcomeRecorder | None:
        path = str(self.cfg.get("outcome_log_path", "")).strip()
        if not path:
            return None
        if _as_bool(self.cfg.get("outcome_log_shard_by_rank", False)):
            path = str(Path(path) / f"rank_{self.seed:03d}")
        return OutcomeRecorder(
            path,
            layout=str(self.cfg.get("outcome_log_layout", "task_jsonl")),
        )

    def reset(self) -> tuple[dict[str, Any], dict[str, Any]]:
        self._admission.reset()
        self._emitted_assignment_groups.clear()
        self._slots = [
            self._new_slot(slot_index)
            for slot_index in range(self.num_envs)
        ]
        if self.algorithm_group_size > 1:
            GroupIntegrityValidator.validate_assignment_dicts(
                [slot.assignment for slot in self._slots],
                group_size=self.group_size,
            )
        self._has_reset = True
        return self._observation_batch(), {
            "assignment_ids": [slot.assignment["assignment_id"] for slot in self._slots]
        }

    def begin_rollout_update(self) -> dict[str, Any] | None:
        if not self.auto_reset or not self._has_reset:
            return None
        if not self.rollout_window_complete():
            return None
        for slot in self._slots:
            slot.client.close()
        self._assignment_generation += 1
        return self.reset()[0]

    def chunk_step(self, chunk_actions: list[Any]):
        if len(chunk_actions) != len(self._slots):
            raise ValueError("one action chunk is required per simulator slot")
        action_valid_mask = self._action_valid_mask(chunk_actions)
        step_outcomes = [{} for _ in self._slots]
        for index, (slot, actions, mask) in enumerate(
            zip(self._slots, chunk_actions, action_valid_mask)
        ):
            if slot.done:
                continue
            previous_distance = (
                slot.last_distance_to_goal
                if slot.last_distance_to_goal is not None
                else self._slot_distance_to_goal(slot)
            )
            previous_path_progress = slot.last_path_progress_m
            trajectory = self._continuous_chunk_to_trajectory(actions)
            planner_actions = self.adapter.trajectory_to_actions(
                trajectory,
                max_actions=self.chunk_execute_horizon,
            )
            discrete_actions, stop_gate_debug = self._gate_planner_actions(
                slot=slot,
                planner_actions=planner_actions,
                trajectory=trajectory,
            )
            remaining_steps = self.max_episode_steps - slot.executed_action_count
            discrete_actions = discrete_actions[:remaining_steps]
            slot.submitted_action_count += sum(bool(value) for value in mask)
            slot.client.apply_actions({"actions": discrete_actions})
            self._append_slot_pose(slot)
            metrics = self._slot_metrics(slot)
            executed_count = self._executed_chunk_action_count(
                metrics, submitted=len(discrete_actions),
            )
            action_valid_mask[index] = [
                valid and offset < executed_count for offset, valid in enumerate(mask)
            ]
            slot.executed_action_count += executed_count
            current_distance = _distance_to_goal_from_metrics(metrics)
            if current_distance is not None:
                slot.last_distance_to_goal = current_distance
            current_path_progress = self._slot_path_progress(slot, metrics)
            if current_path_progress is not None:
                slot.last_path_progress_m = current_path_progress
            progress_delta_for_truncation = _best_progress_delta_m(
                previous_distance_to_goal=previous_distance,
                current_distance_to_goal=current_distance,
                previous_path_progress_m=previous_path_progress,
                current_path_progress_m=current_path_progress,
            )
            self._update_no_progress_truncation(
                slot,
                progress_delta_m=progress_delta_for_truncation,
                executed_count=executed_count,
            )
            step_outcomes[index] = self._slot_outcome_from_metrics(
                slot,
                metrics,
                previous_distance_to_goal=previous_distance,
                previous_path_progress_m=previous_path_progress,
                current_path_progress_m=current_path_progress,
                chunk_executed_action_count=executed_count,
                chunk_discrete_actions=discrete_actions,
                stop_gate_debug=stop_gate_debug,
                terminal=False,
            )
            truncation_reason = self._no_progress_truncation_reason(slot)
            if truncation_reason:
                slot.truncation_reason = truncation_reason
            if slot.client.is_done() or slot.executed_action_count >= self.max_episode_steps or truncation_reason:
                slot.done = True
                slot.outcome = self._slot_outcome_from_metrics(
                    slot,
                    metrics,
                    previous_distance_to_goal=previous_distance,
                    previous_path_progress_m=previous_path_progress,
                    current_path_progress_m=current_path_progress,
                    chunk_executed_action_count=executed_count,
                    chunk_discrete_actions=discrete_actions,
                    stop_gate_debug=stop_gate_debug,
                    terminal=True,
                )
                step_outcomes[index] = dict(slot.outcome)

        completed_indices = self._completed_indices_ready_to_emit()
        completed_outcomes = {}
        for index in completed_indices:
            slot = self._slots[index]
            completed_outcomes[index] = slot.outcome or {}
            slot.emitted = True
            self._admission.mark_rollout_completed()

        final_observation = None
        if self.auto_reset:
            reset_indices = self._reset_indices_to_refill(completed_indices)
            if reset_indices:
                final_observation = self._observation_batch()
                if self.algorithm_group_size > 1:
                    self._reset_slots(reset_indices)
                else:
                    for index in reset_indices:
                        self._reset_slot(index)

        chunk_rewards, chunk_terminations, chunk_truncations, info = self._format_rlinf_step(
            step_outcomes,
            action_valid_mask,
            completed_outcomes,
        )
        if final_observation is not None:
            done_mask = torch.logical_or(chunk_terminations, chunk_truncations)
            info["final_observation"] = final_observation
            info["_final_observation"] = done_mask
        return (
            [self._observation_batch()],
            chunk_rewards,
            chunk_terminations,
            chunk_truncations,
            [info],
        )

    def rollout_window_complete(self) -> bool:
        if not self._slots:
            return False
        return self._admission.rollout_update_complete()

    def rollout_update_complete(self) -> bool:
        return self.rollout_window_complete()

    def rollout_update_status(self) -> dict[str, int]:
        return {
            "target_rollouts": int(self._admission.target_rollouts),
            "admitted_rollouts": int(self._admission.admitted_rollouts),
            "emitted_rollouts": int(self._admission.completed_rollouts),
            "remaining_rollout_admissions": int(
                self._admission.remaining_rollout_admissions
            ),
            "completed_count": sum(int(slot.done) for slot in self._slots),
        }

    def post_runtime_status(self, phase: str, message: str = "", **extra: Any) -> None:
        payload = {
            "phase": str(phase),
            "message": str(message),
            "backend": self.simulator_name,
            "seed_offset": int(self.seed),
            **extra,
        }
        for endpoint in list(self.cfg.get("status_endpoints") or []):
            if not isinstance(endpoint, dict):
                continue
            url = str(endpoint.get("url", "")).strip()
            if not url:
                continue
            try:
                post_json_status(
                    url,
                    payload,
                    timeout=float(endpoint.get("timeout", 2.0)),
                )
            except Exception:
                continue

    def update_reset_state_ids(self) -> None:
        """Advance reset-state sampling at the RLinf rollout boundary."""
        self._reset_state_ids_by_group.clear()
        self._emitted_assignment_groups.clear()

    def close(self) -> None:
        for slot in self._slots:
            slot.client.close()

    def _new_slot(self, slot_index: int) -> _SlotState:
        if not self._admission.can_admit_rollout():
            raise RuntimeError("rollout admission budget is exhausted")
        assignment = self._next_assignment(slot_index)
        client = self._build_client_for_slot(slot_index, assignment)
        client.reset(_episode_spec_from_assignment(assignment))
        self._admission.admit_rollout()
        slot = _SlotState(assignment=assignment, client=client)
        slot.last_distance_to_goal = self._slot_distance_to_goal(slot)
        slot.min_distance_to_goal = slot.last_distance_to_goal
        self._append_slot_pose(slot)
        slot.last_path_progress_m = self._slot_path_progress(slot, self._slot_metrics(slot))
        return slot

    def _reset_slot(self, slot_index: int) -> None:
        if not self._admission.can_admit_rollout():
            raise RuntimeError("rollout admission budget is exhausted")
        current = self._slots[int(slot_index)]
        assignment = self._next_assignment(int(slot_index))
        current.client.reset(_episode_spec_from_assignment(assignment))
        self._admission.admit_rollout()
        slot = _SlotState(
            assignment=assignment,
            client=current.client,
        )
        slot.last_distance_to_goal = self._slot_distance_to_goal(slot)
        slot.min_distance_to_goal = slot.last_distance_to_goal
        self._append_slot_pose(slot)
        slot.last_path_progress_m = self._slot_path_progress(slot, self._slot_metrics(slot))
        self._slots[int(slot_index)] = slot
    def _reset_slots(self, slot_indices: list[int]) -> None:
        if not slot_indices:
            return
        if self.algorithm_group_size <= 1:
            for slot_index in slot_indices:
                self._reset_slot(slot_index)
            return
        if len(slot_indices) % self.group_size:
            raise ValueError(
                "GRPO reset slot count must be divisible by group_size: "
                f"{len(slot_indices)} vs {self.group_size}"
            )
        for slot_index in sorted(slot_indices):
            self._reset_slot(slot_index)
        GroupIntegrityValidator.validate_assignment_dicts(
            [self._slots[index].assignment for index in sorted(slot_indices)],
            group_size=self.group_size,
        )

    def _completed_indices_ready_to_emit(self) -> list[int]:
        if self.algorithm_group_size <= 1:
            return [
                index
                for index, slot in enumerate(self._slots)
                if slot.done and not slot.emitted
            ]
        ready: list[int] = []
        for group_start in range(0, len(self._slots), self.group_size):
            group_indices = list(
                range(group_start, min(group_start + self.group_size, len(self._slots)))
            )
            group_key = self._assignment_group_key(group_indices)
            if group_key in self._emitted_assignment_groups:
                continue
            if len(group_indices) != self.group_size:
                continue
            if not all(self._slots[index].done for index in group_indices):
                continue
            ready.extend(group_indices)
            self._emitted_assignment_groups.add(group_key)
        return ready

    def _assignment_group_key(self, group_indices: list[int]) -> tuple[str, ...]:
        return tuple(
            str(self._slots[index].assignment.get("assignment_id", ""))
            for index in group_indices
        )

    def _reset_indices_to_refill(self, completed_indices: list[int]) -> list[int]:
        if self.algorithm_group_size <= 1:
            reset_indices = []
            remaining_admissions = self._admission.remaining_rollout_admissions
            for index in completed_indices:
                if remaining_admissions <= 0:
                    break
                reset_indices.append(index)
                remaining_admissions -= 1
            return reset_indices
        if not completed_indices:
            return []
        reset_indices = []
        remaining_admissions = self._admission.remaining_rollout_admissions
        for group_start in range(0, len(self._slots), self.group_size):
            group_indices = list(range(group_start, group_start + self.group_size))
            if not all(index in completed_indices for index in group_indices):
                continue
            if remaining_admissions < self.group_size:
                break
            reset_indices.extend(group_indices)
            remaining_admissions -= self.group_size
        return reset_indices

    def _next_assignment(self, slot_index: int) -> dict[str, Any]:
        local_rollout = self._next_rollout_ordinal
        self._next_rollout_ordinal += 1
        group_id = (local_rollout // max(1, self.algorithm_group_size)) * self.total_num_processes + self.seed
        group_rollout_index = local_rollout % max(1, self.algorithm_group_size)
        reset_state_id = self._reset_state_id(group_id)
        task = dict(self.reset_state_table[reset_state_id])
        group_key = SceneBalancedSampler.group_key(
            policy_version=self.policy_version,
            update_id=self._assignment_generation,
            task_id=str(task["task_id"]),
            reset_state_id=reset_state_id,
            scene_key=_scene_key(task),
            group_id=group_id,
        )
        assignment_id = f"{_safe_path_part(str(task['task_id']))}-{uuid.uuid4().hex[:8]}"
        run_metadata = dict(self.run_metadata)
        run_metadata.update(
            {
                "rollout_index": local_rollout,
                "reset_generation": self._assignment_generation,
                "group_id": group_id,
                "group_key": group_key,
                "group_rollout_index": group_rollout_index,
                "reset_state_id": reset_state_id,
                "slot_index": int(slot_index),
                "scene_key": _scene_key(task),
                "task_id": str(task["task_id"]),
            }
        )
        return {
            "assignment_id": assignment_id,
            "task_type": self.task_type,
            "task_id": str(task["task_id"]),
            "episode_id": str(task.get("episode_id", task["task_id"])),
            "instruction": str(task.get("instruction", "Move forward.")),
            "scene_id": str(task.get("scene_id", "")),
            "group_id": group_id,
            "group_key": group_key,
            "group_rollout_index": group_rollout_index,
            "reset_state_id": reset_state_id,
            "rollout_index": local_rollout,
            "reset_generation": self._assignment_generation,
            "slot_index": int(slot_index),
            "scene_key": _scene_key(task),
            "run_metadata": run_metadata,
        }

    def _reset_state_id(self, group_id: int) -> int:
        if group_id in self._reset_state_ids_by_group:
            return self._reset_state_ids_by_group[group_id]
        if self.is_eval:
            reset_state_id = int(group_id)
            if not 0 <= reset_state_id < len(self.reset_state_table):
                raise RuntimeError(
                    "eval reset-state id exceeded task table: "
                    f"group_id={group_id}, task_count={len(self.reset_state_table)}"
                )
            self._reset_state_ids_by_group[group_id] = reset_state_id
            return reset_state_id
        if self.algorithm_group_size > 1:
            reset_state_id = self._scene_sampler.next_grpo_group(
                update_id=self._assignment_generation,
                policy_version=self.policy_version,
                group_id=group_id,
                group_size=self.algorithm_group_size,
            ).reset_state_id
        else:
            reset_state_id = self._scene_sampler.next_ppo_rollout(
                update_id=self._assignment_generation,
                policy_version=self.policy_version,
                rollout_id=group_id,
            ).reset_state_id
        self._reset_state_ids_by_group[group_id] = int(reset_state_id)
        return int(reset_state_id)

    def _eval_rollout_target_per_process(self) -> int:
        task_count = len(self.reset_state_table)
        if self.seed >= task_count:
            return 0
        return ((task_count - 1 - self.seed) // max(1, self.total_num_processes)) + 1

    def _continuous_chunk_to_trajectory(self, actions: Any) -> np.ndarray:
        rows = np.asarray(actions, dtype=np.float32)
        if rows.ndim != 2:
            raise ValueError("continuous action chunk must have shape [horizon, dim]")
        rows = rows[: self.chunk_execute_horizon, : self.valid_action_dim]
        padded = np.zeros((rows.shape[0], max(4, rows.shape[1])), dtype=np.float32)
        padded[:, : rows.shape[1]] = rows
        actions_4d = padded[:, :4]
        start = np.zeros((1, 4), dtype=np.float32)
        if self.trajectory_representation == "chunk_anchor":
            trajectory = actions_4d
        else:
            trajectory = relative_action_to_trajectory(start[0], actions_4d, degree=True)
        return np.concatenate([start, np.asarray(trajectory, dtype=np.float32)], axis=0)

    def _gate_planner_actions(
        self,
        *,
        slot: _SlotState,
        planner_actions: list[int],
        trajectory: np.ndarray,
    ) -> tuple[list[int], dict[str, Any]]:
        raw_actions = [int(action) for action in planner_actions]
        if not raw_actions:
            raw_actions = [0]
            stop_reason = "planner_empty_or_short_trajectory"
        elif raw_actions == [0]:
            stop_reason = "planner_stop"
        else:
            stop_reason = "planner_actions"
        pred_endpoint_dist_m = _trajectory_endpoint_dist_m(trajectory)
        final_actions, debug = apply_stop_gate(
            raw_actions,
            state=slot,
            config=self.stop_gate_config,
            stop_reason=stop_reason,
            step_id=slot.executed_action_count,
            pred_endpoint_dist_m=pred_endpoint_dist_m,
            summary_used="",
            summary_active_after_step="",
        )
        final_actions = [int(action) for action in final_actions]
        if final_actions == [0] and self.stop_gate_require_near_goal:
            distance = slot.last_distance_to_goal
            if distance is None or float(distance) > self.stop_gate_near_goal_distance_m:
                reason = (
                    "goal_too_far"
                    if distance is None
                    else f"goal_too_far:{float(distance):.3f}>{self.stop_gate_near_goal_distance_m:.3f}"
                )
                prior_reason = str(debug.get("stop_blocked_reason", "")).strip()
                debug = {
                    **debug,
                    "stop_allowed": False,
                    "stop_blocked": True,
                    "stop_blocked_reason": ",".join(
                        item for item in (prior_reason, reason) if item
                    ),
                    "planner_final_actions": fallback_non_stop_actions(
                        slot,
                        self.stop_gate_config,
                    ),
                    "rl_stop_guard_distance_to_goal_m": None
                    if distance is None
                    else float(distance),
                    "rl_stop_guard_near_goal_distance_m": float(
                        self.stop_gate_near_goal_distance_m
                    ),
                }
                final_actions = [int(action) for action in debug["planner_final_actions"]]
        return [int(action) for action in final_actions], {
            **debug,
            "stop_reason": stop_reason,
            "pred_endpoint_dist_m": pred_endpoint_dist_m,
        }

    def _action_valid_mask(self, chunk_actions: list[Any]) -> list[list[bool]]:
        masks: list[list[bool]] = []
        for slot, actions in zip(self._slots, chunk_actions):
            count = len(actions)
            masks.append(
                [
                    bool(not slot.done and index < self.chunk_execute_horizon)
                    for index in range(count)
                ]
            )
        return masks

    def _slot_metrics(self, slot: _SlotState) -> dict[str, Any]:
        if not hasattr(slot.client, "metrics"):
            return {}
        metrics = slot.client.metrics()
        return dict(metrics) if isinstance(metrics, dict) else {}

    @staticmethod
    def _executed_chunk_action_count(metrics: dict[str, Any], *, submitted: int) -> int:
        return submitted

    def _slot_distance_to_goal(self, slot: _SlotState) -> float | None:
        return _distance_to_goal_from_metrics(self._slot_metrics(slot))

    def _append_slot_pose(self, slot: _SlotState) -> None:
        pose_getter = getattr(slot.client, "pose_xyyaw", None)
        if pose_getter is None:
            return
        try:
            x, y, yaw = pose_getter()
        except Exception:
            return
        pose = [float(x), float(y), 0.0, float(yaw)]
        if slot.pose_trajectory_xyzyaw is None:
            slot.pose_trajectory_xyzyaw = [pose]
            return
        previous = slot.pose_trajectory_xyzyaw[-1]
        if any(abs(float(a) - float(b)) > 1.0e-6 for a, b in zip(previous, pose, strict=True)):
            slot.pose_trajectory_xyzyaw.append(pose)

    def _slot_path_progress(
        self,
        slot: _SlotState,
        metrics: dict[str, Any],
    ) -> float | None:
        reference_path = _xy_path_m(metrics.get("reference_path_gps"))
        if len(reference_path) < 2:
            return None
        pose_getter = getattr(slot.client, "pose_xyyaw", None)
        if pose_getter is None:
            return None
        try:
            x, y, _yaw = pose_getter()
        except Exception:
            return None
        return project_progress((float(x), float(y)), reference_path)

    def _update_no_progress_truncation(
        self,
        slot: _SlotState,
        *,
        progress_delta_m: float | None,
        executed_count: int,
    ) -> None:
        config = self.no_progress_truncation
        if not config.enabled:
            return
        if executed_count <= 0:
            return
        if progress_delta_m is not None and progress_delta_m > config.min_delta_m:
            slot.consecutive_no_progress_chunks = 0
            return
        slot.consecutive_no_progress_chunks += 1

    def _no_progress_truncation_reason(self, slot: _SlotState) -> str:
        config = self.no_progress_truncation
        if not config.enabled:
            return ""
        if slot.executed_action_count < config.min_steps:
            return ""
        if slot.consecutive_no_progress_chunks < config.patience_chunks:
            return ""
        return (
            "no_progress:"
            f"{slot.consecutive_no_progress_chunks}>={config.patience_chunks}"
        )

    def _slot_outcome_from_metrics(
        self,
        slot: _SlotState,
        metrics: dict[str, Any],
        *,
        previous_distance_to_goal: float | None,
        previous_path_progress_m: float | None,
        current_path_progress_m: float | None,
        chunk_executed_action_count: int,
        chunk_discrete_actions: list[int],
        stop_gate_debug: dict[str, Any],
        terminal: bool,
    ) -> dict[str, Any]:
        success = bool(float(metrics.get("success", 0.0) or 0.0) > 0.0)
        done_by_limit = slot.executed_action_count >= self.max_episode_steps
        forced_truncation = bool(slot.truncation_reason)
        distance_to_goal = _distance_to_goal_from_metrics(metrics)
        chunk_min_distance = _chunk_min_distance_to_goal(
            metrics,
            previous_distance_to_goal=previous_distance_to_goal,
            current_distance_to_goal=distance_to_goal,
        )
        if chunk_min_distance is not None:
            if slot.min_distance_to_goal is None:
                slot.min_distance_to_goal = chunk_min_distance
            else:
                slot.min_distance_to_goal = min(slot.min_distance_to_goal, chunk_min_distance)
        final_distance_cm = (
            distance_to_goal * 100.0
            if distance_to_goal is not None
            else float(metrics.get("distance_to_goal", 0.0) or 0.0) * 100.0
        )
        discrete_actions = [int(action) for action in chunk_discrete_actions]
        stop_index = next(
            (index for index, action in enumerate(discrete_actions) if action == 0),
            -1,
        )
        outcome = {
            **slot.assignment,
            "success": success,
            "spl": float(metrics.get("spl", 0.0) or 0.0),
            "soft_spl": float(metrics.get("soft_spl", 0.0) or 0.0),
            "distance_to_goal": float(distance_to_goal or 0.0),
            "final_distance_cm": final_distance_cm,
            "steps": float(slot.executed_action_count),
            "executed_action_count": int(slot.executed_action_count),
            "chunk_executed_action_count": int(chunk_executed_action_count),
            "chunk_discrete_actions": discrete_actions,
            "chunk_contains_stop": stop_index >= 0,
            "chunk_stop_action_index": int(stop_index),
            "chunk_last_action": int(discrete_actions[-1]) if discrete_actions else -1,
            "stop_gate": dict(stop_gate_debug),
            "stop_reason": str(stop_gate_debug.get("stop_reason", "")),
            "stop_predicted": bool(stop_gate_debug.get("stop_predicted", stop_index >= 0)),
            "stop_allowed": bool(stop_gate_debug.get("stop_allowed", discrete_actions == [0])),
            "stop_blocked": bool(stop_gate_debug.get("stop_blocked", False)),
            "stop_blocked_reason": str(stop_gate_debug.get("stop_blocked_reason", "")),
            "planner_raw_actions": list(stop_gate_debug.get("planner_raw_actions", discrete_actions)),
            "planner_final_actions": list(stop_gate_debug.get("planner_final_actions", discrete_actions)),
            "consecutive_no_progress_chunks": int(slot.consecutive_no_progress_chunks),
            "stopped": bool(terminal and stop_index >= 0),
            "min_distance_to_goal": float(slot.min_distance_to_goal)
            if slot.min_distance_to_goal is not None
            else final_distance_cm / 100.0,
            "chunk_min_distance_to_goal": float(chunk_min_distance)
            if chunk_min_distance is not None
            else final_distance_cm / 100.0,
            "path_length_cm": float(metrics.get("path_length", 0.0) or 0.0) * 100.0,
            "optimal_path_cm": float(metrics.get("optimal_path_length", 0.0) or 0.0) * 100.0,
            "metrics": metrics,
            "is_terminal": bool(terminal),
            "_truncated": bool(terminal and (done_by_limit or forced_truncation) and not success),
            "termination_reason": (
                "running"
                if not terminal
                else (
                    "success"
                    if success
                    else (
                        slot.truncation_reason
                        if forced_truncation
                        else ("timeout" if done_by_limit else "episode_done")
                    )
                )
            ),
        }
        actual_path_cm = _xyzyaw_path_m_to_cm(slot.pose_trajectory_xyzyaw)
        if actual_path_cm:
            outcome["actual_pose_trajectory_xyzyaw_cm_deg"] = actual_path_cm
        reference_path_cm = _xy_path_m_to_xyz_cm(metrics.get("reference_path_gps"))
        if reference_path_cm:
            outcome["ground_truth_path_xyz_cm"] = reference_path_cm
            outcome["reference_path_gps"] = metrics.get("reference_path_gps")
        if previous_distance_to_goal is not None:
            outcome["previous_distance_to_goal"] = float(previous_distance_to_goal)
            outcome["previous_distance_cm"] = float(previous_distance_to_goal) * 100.0
        if (
            previous_distance_to_goal is not None
            and distance_to_goal is not None
        ):
            outcome["distance_progress_m"] = max(
                0.0,
                float(previous_distance_to_goal) - float(distance_to_goal),
            )
            outcome["distance_progress_raw_delta_m"] = (
                float(previous_distance_to_goal) - float(distance_to_goal)
            )
        if previous_path_progress_m is not None and current_path_progress_m is not None:
            outcome["previous_path_progress_m"] = float(previous_path_progress_m)
            outcome["current_path_progress_m"] = float(current_path_progress_m)
            outcome["path_progress_delta_m"] = max(
                0.0,
                float(current_path_progress_m) - float(previous_path_progress_m),
            )
            outcome["path_progress_raw_delta_m"] = (
                float(current_path_progress_m) - float(previous_path_progress_m)
            )
        return outcome

    @staticmethod
    def _step_results(
        outcomes: list[dict[str, Any]],
    ) -> tuple[list[list[float]], list[list[bool]], list[list[bool]]]:
        batch_size = len(outcomes)
        rewards = [[0.0] for _ in range(batch_size)]
        terminations = [[False] for _ in range(batch_size)]
        truncations = [[False] for _ in range(batch_size)]
        for index, outcome in enumerate(outcomes):
            if not outcome.get("is_terminal", False):
                continue
            success = bool(outcome.get("success", False))
            truncated = bool(outcome.get("_truncated", False))
            rewards[index] = [1.0 if success and not truncated else 0.0]
            terminations[index] = [not truncated]
            truncations[index] = [truncated]
        return rewards, terminations, truncations

    def _format_rlinf_step(
        self,
        outcomes: list[dict[str, Any]],
        action_valid_mask: list[list[bool]],
        completed_outcomes: dict[int, dict[str, Any]],
    ):
        rewards, terminations, truncations = self._step_results(outcomes)
        action_count = len(action_valid_mask[0]) if action_valid_mask else 1
        action_terminations = torch.zeros((len(rewards), action_count), dtype=torch.bool)
        action_truncations = torch.zeros((len(rewards), action_count), dtype=torch.bool)
        for index, mask in enumerate(action_valid_mask):
            valid_indices = [offset for offset, valid in enumerate(mask) if valid]
            has_boundary = bool(terminations[index][0] or truncations[index][0])
            if not valid_indices and not has_boundary:
                continue
            last_valid = valid_indices[-1] if valid_indices else action_count - 1
            action_terminations[index, last_valid] = bool(terminations[index][0])
            action_truncations[index, last_valid] = bool(truncations[index][0])
        recorder = self.outcome_recorder
        if recorder is not None:
            recorder.write_many(self._outcome_rows_for_logging(outcomes))
        reward_tensor, reward_components = self.reward_calculator.compute(
            outcomes=outcomes,
            action_valid_mask=action_valid_mask,
            terminal_rewards=rewards,
            terminations=terminations,
            truncations=truncations,
        )
        episode_outcomes = list(outcomes)
        completion_mask = torch.zeros((len(outcomes), 1), dtype=torch.bool)
        successes = [False] * len(outcomes)
        for index, outcome in completed_outcomes.items():
            episode_outcomes[index] = outcome
            completion_mask[index] = True
            successes[index] = bool(outcome.get("success", False))
        step_episode = _episode_tensors(episode_outcomes, successes=successes)
        info = {
            "success": torch.tensor(successes, dtype=torch.bool),
            "outcomes": episode_outcomes,
            "action_valid_mask": torch.tensor(action_valid_mask, dtype=torch.bool),
            "episode": step_episode,
            "final_info": {"episode": step_episode},
            "_final_info": completion_mask,
        }
        if reward_components:
            info["reward_components"] = reward_components
        return reward_tensor, action_terminations, action_truncations, info

    def _outcome_rows_for_logging(self, outcomes: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if self.outcome_log_scope == "all":
            rows = [outcome for outcome in outcomes if outcome]
        else:
            rows = [
                outcome
                for outcome in outcomes
                if outcome and bool(outcome.get("is_terminal", False))
            ]
        if self.outcome_log_detail == "compact":
            return [_compact_outcome_for_log(row) for row in rows]
        return rows

    def _observation_batch(self) -> dict[str, Any]:
        parsed = [
            self.adapter.parse_request({"observation": slot.client.get_observation()})
            for slot in self._slots
        ]
        return {
            "main_images": torch.stack([torch.as_tensor(observation.rgb) for observation in parsed]),
            "states": torch.stack([torch.as_tensor(observation.state_xyzyaw) for observation in parsed]),
            "task_descriptions": [observation.instruction for observation in parsed],
            "assignment_ids": [slot.assignment["assignment_id"] for slot in self._slots],
            "action_slot_active": torch.as_tensor([not slot.done for slot in self._slots]),
        }

    def _parse_specific_reset_id(self, value: Any) -> int | None:
        if value is None or str(value).strip() == "":
            return None
        reset_state_id = int(value)
        if not 0 <= reset_state_id < len(self.reset_state_table):
            raise ValueError("specific_reset_id must be a valid reset-state index")
        return reset_state_id


def _episode_spec_from_assignment(assignment: dict[str, Any]) -> EpisodeSpec:
    return EpisodeSpec(
        episode_id=str(assignment.get("episode_id", assignment.get("task_id", ""))),
        instruction=str(assignment.get("instruction", "Move forward.")),
        scene_id=str(assignment.get("scene_id", "")),
        extra=dict(assignment),
    )


def _distance_to_goal_from_metrics(metrics: dict[str, Any]) -> float | None:
    value = _finite_float(metrics.get("distance_to_goal"))
    return value if value is not None and value >= 0.0 else None


def _chunk_min_distance_to_goal(
    metrics: dict[str, Any],
    *,
    previous_distance_to_goal: float | None,
    current_distance_to_goal: float | None,
) -> float | None:
    candidates: list[float] = []
    for value in (previous_distance_to_goal, current_distance_to_goal):
        if value is not None and math.isfinite(float(value)) and float(value) >= 0.0:
            candidates.append(float(value))
    for row in metrics.get("last_action_trace") or []:
        if not isinstance(row, dict):
            continue
        value = _finite_float(row.get("distance_to_goal"))
        if value is not None and value >= 0.0:
            candidates.append(value)
    return min(candidates) if candidates else None


def _best_progress_delta_m(
    *,
    previous_distance_to_goal: float | None,
    current_distance_to_goal: float | None,
    previous_path_progress_m: float | None,
    current_path_progress_m: float | None,
) -> float | None:
    candidates: list[float] = []
    if previous_distance_to_goal is not None and current_distance_to_goal is not None:
        candidates.append(float(previous_distance_to_goal) - float(current_distance_to_goal))
    if previous_path_progress_m is not None and current_path_progress_m is not None:
        candidates.append(float(current_path_progress_m) - float(previous_path_progress_m))
    return max(candidates) if candidates else None


def _xyzyaw_path_m_to_cm(path: list[list[float]] | None) -> list[list[float]]:
    if not path or len(path) < 2:
        return []
    rows = []
    for pose in path:
        if len(pose) < 4:
            return []
        rows.append(
            [
                float(pose[0]) * 100.0,
                float(pose[1]) * 100.0,
                float(pose[2]) * 100.0,
                float(pose[3]),
            ]
        )
    return rows


def _xy_path_m_to_xyz_cm(path: Any) -> list[list[float]]:
    rows_m = _xy_path_m(path)
    if not rows_m:
        return []
    return [[float(row[0]) * 100.0, float(row[1]) * 100.0, 0.0] for row in rows_m]


def _xy_path_m(path: Any) -> list[tuple[float, float]]:
    try:
        arr = np.asarray(path, dtype=np.float64)
    except (TypeError, ValueError):
        return []
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
        return []
    return [(float(row[0]), float(row[1])) for row in arr[:, :2]]


def _finite_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _trajectory_endpoint_dist_m(trajectory: np.ndarray) -> float | None:
    try:
        arr = np.asarray(trajectory, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 2:
        return None
    endpoint = arr[-1, :2]
    if not np.isfinite(endpoint).all():
        return None
    return float(np.linalg.norm(endpoint))


def _stop_gate_config(config: dict[str, Any], *, chunk_execute_horizon: int) -> StopGateConfig:
    raw = dict(config or {})
    return StopGateConfig(
        mode=resolve_stop_gate_mode(raw.get("mode", "raw")),
        min_step=int(raw.get("min_step", 12)),
        confirm_steps=int(raw.get("confirm_steps", 2)),
        max_endpoint_dist_m=float(raw.get("max_endpoint_dist_m", 0.25)),
        fallback_action=FORWARD,
        action_execute_horizon=chunk_execute_horizon,
        progress_stop_gate=_as_bool(raw.get("progress_stop_gate", True)),
        progress_force_stop=_as_bool(raw.get("progress_force_stop", True)),
        progress_force_max_endpoint_dist_m=float(
            raw.get("progress_force_max_endpoint_dist_m", 0.15)
        ),
        progress_force_small_movement_steps=int(
            raw.get("progress_force_small_movement_steps", 1)
        ),
        progress_force_stagnation_steps=int(
            raw.get("progress_force_stagnation_steps", 1)
        ),
    )


def _no_progress_truncation_config(config: dict[str, Any]) -> _NoProgressTruncationConfig:
    raw = dict(config or {})
    return _NoProgressTruncationConfig(
        enabled=_as_bool(raw.get("enabled", False)),
        min_steps=int(raw.get("min_steps", 64)),
        patience_chunks=int(raw.get("patience_chunks", 6)),
        min_delta_m=float(raw.get("min_delta_m", 0.02)),
    )


_COMPACT_OUTCOME_KEYS = (
    "task_type",
    "task_id",
    "episode_id",
    "scene_id",
    "assignment_id",
    "group_id",
    "group_key",
    "group_rollout_index",
    "reset_state_id",
    "rollout_index",
    "reset_generation",
    "slot_index",
    "scene_key",
    "policy_version",
    "success",
    "spl",
    "soft_spl",
    "distance_to_goal",
    "final_distance_cm",
    "previous_distance_to_goal",
    "previous_distance_cm",
    "min_distance_to_goal",
    "chunk_min_distance_to_goal",
    "distance_progress_m",
    "distance_progress_raw_delta_m",
    "previous_path_progress_m",
    "current_path_progress_m",
    "path_progress_delta_m",
    "path_progress_raw_delta_m",
    "path_length_cm",
    "optimal_path_cm",
    "steps",
    "executed_action_count",
    "chunk_executed_action_count",
    "chunk_discrete_actions",
    "chunk_contains_stop",
    "chunk_stop_action_index",
    "chunk_last_action",
    "stop_reason",
    "stop_predicted",
    "stop_allowed",
    "stop_blocked",
    "stop_blocked_reason",
    "planner_raw_actions",
    "planner_final_actions",
    "consecutive_no_progress_chunks",
    "stopped",
    "is_terminal",
    "_truncated",
    "termination_reason",
)


_COMPACT_METRIC_KEYS = (
    "success",
    "spl",
    "soft_spl",
    "distance_to_goal",
    "path_length",
    "optimal_path_length",
    "collisions",
    "collision_count",
)


def _compact_outcome_for_log(outcome: dict[str, Any]) -> dict[str, Any]:
    row = {
        key: outcome[key]
        for key in _COMPACT_OUTCOME_KEYS
        if key in outcome
    }
    stop_gate = outcome.get("stop_gate")
    if isinstance(stop_gate, dict):
        row["stop_gate"] = {
            key: value
            for key, value in stop_gate.items()
            if key
            in {
                "stop_predicted",
                "stop_allowed",
                "stop_blocked",
                "stop_blocked_reason",
                "planner_raw_actions",
                "planner_final_actions",
                "pred_endpoint_dist_m",
                "rl_stop_guard_distance_to_goal_m",
                "rl_stop_guard_near_goal_distance_m",
            }
        }
    metrics = outcome.get("metrics")
    if isinstance(metrics, dict):
        row["metrics"] = {
            key: metrics[key]
            for key in _COMPACT_METRIC_KEYS
            if key in metrics
        }
    return row


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() not in {"0", "false", "no", "off"}
    return bool(value)


def _episode_tensors(
    outcomes: list[dict[str, Any]],
    *,
    successes: list[bool] | None = None,
) -> dict[str, Any]:
    success_values = [
        float(successes[index])
        if successes is not None and index < len(successes)
        else float(bool(outcome.get("success", False)))
        for index, outcome in enumerate(outcomes)
    ]
    return {
        "success": torch.tensor(success_values, dtype=torch.float32),
        "spl": torch.tensor([float(outcome.get("spl", 0.0)) for outcome in outcomes], dtype=torch.float32),
        "path_length_cm": torch.tensor([float(outcome.get("path_length_cm", 0.0)) for outcome in outcomes], dtype=torch.float32),
        "optimal_path_cm": torch.tensor([float(outcome.get("optimal_path_cm", 0.0)) for outcome in outcomes], dtype=torch.float32),
        "steps": torch.tensor([float(outcome.get("steps", 0.0)) for outcome in outcomes], dtype=torch.float32),
        "executed_action_count": torch.tensor([float(outcome.get("executed_action_count", 0.0)) for outcome in outcomes], dtype=torch.float32),
        "invalid_rollout": torch.tensor([float(bool(outcome.get("invalid_rollout", False))) for outcome in outcomes], dtype=torch.float32),
        "group_id": torch.tensor([float(outcome.get("group_id", -1.0)) for outcome in outcomes], dtype=torch.float32),
        "group_rollout_index": torch.tensor([float(outcome.get("group_rollout_index", -1.0)) for outcome in outcomes], dtype=torch.float32),
        "rollout_index": torch.tensor([float(outcome.get("rollout_index", -1.0)) for outcome in outcomes], dtype=torch.float32),
        "reset_state_id": torch.tensor([float(outcome.get("reset_state_id", -1.0)) for outcome in outcomes], dtype=torch.float32),
        "collision_count": torch.tensor([float(outcome.get("collision_count", 0.0)) for outcome in outcomes], dtype=torch.float32),
        "final_distance_cm": torch.tensor([float(outcome.get("final_distance_cm", 0.0)) for outcome in outcomes], dtype=torch.float32),
    }


def _scene_key(task: dict[str, Any]) -> str:
    scene_id = str(task.get("scene_id", "")).strip()
    return scene_id or "default_scene"



def _config_to_dict(cfg: Any) -> dict[str, Any]:
    if isinstance(cfg, dict):
        return dict(cfg)
    try:
        from omegaconf import OmegaConf

        value = OmegaConf.to_container(cfg, resolve=True)
    except ImportError:
        value = dict(cfg)
    if not isinstance(value, dict):
        raise ValueError("simulator RL env config must be a mapping")
    return value


__all__ = ["SimulatorRLEnv"]
