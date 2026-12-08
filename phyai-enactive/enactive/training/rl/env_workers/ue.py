"""Minimal vector environment backed by remote UE workers."""

from __future__ import annotations

import logging
import random
import threading
from collections.abc import Callable
from typing import Any

from enactive.training.rl.common.audit import RLAuditLogger
from enactive.training.rl.common.outcomes import OutcomeRecorder
from enactive.training.rl.common.rewards import build_reward_calculator
from enactive.training.rl.common.scheduling import (
    ResetStateSceneIndex,
    SceneBalancedSampler,
    UpdateAdmissionController,
)
from enactive.runtime.simulator.remote.http import post_worker_control
from enactive.runtime.simulator.remote.ue.gateway import GatewayEvent, UEEnvGateway, create_gateway_server
from enactive.runtime.simulator.remote.ue.worker_client import (
    post_assignment_batch,
    refill_worker_slots,
    wait_for_worker_refill_target,
)
from enactive.runtime.simulator.continuous import CONTINUOUS_EXECUTION_SEMANTICS
from enactive.training.rl.env_workers.ue_support import (  # noqa: F401
    _AssignmentVideoRecorder,
    _LogicalSlot,
    _SampleUnit,
    _chunk_step_limit,
    _config_to_dict,
    _dedupe_physical_workers,
    _dispatch_assignment,
    _episode_tensor_count,
    _expand_logical_slots,
    _extract_rgb_frames,
    _frame_to_numpy,
    _required_text,
    _scene_key,
    _wire_assignment,
)
from enactive.training.rl.env_workers.ue_dispatch import _UEDispatchMixin
from enactive.training.rl.env_workers.ue_outcomes import _UEOutcomeAndBatchMixin

logger = logging.getLogger(__name__)




class UEEnv(_UEDispatchMixin, _UEOutcomeAndBatchMixin):
    """Execute one assigned UE episode per logical environment slot."""

    def __init__(
        self,
        *,
        gateway: UEEnvGateway | None = None,
        assignments: list[dict[str, Any]] | None = None,
        assign_batch: Callable[[dict[str, Any]], Any] | None = None,
        timeout: float = 120.0,
        cfg: Any | None = None,
        num_envs: int | None = None,
        seed_offset: int = 0,
        total_num_processes: int = 1,
        worker_info: Any | None = None,
    ) -> None:
        del worker_info
        self.gateway = gateway or UEEnvGateway()
        self._rlinf_mode = cfg is not None
        self.timeout = float(timeout)
        self._server = None
        self._server_thread = None
        self._random = random.Random(seed_offset)
        self.seed = int(seed_offset)
        self.num_envs = int(num_envs or len(assignments or []) or 1)
        self.metadata = {"render_fps": 30}
        self.is_start = True
        self._assignment_generation = 0
        self._next_sample_ordinal = 0
        self._rollout_window_generation_start = 0
        self.total_num_processes = int(total_num_processes)
        self.global_env_offset = 0
        self.workers: list[dict[str, Any]] = []
        self.logical_slots: list[_LogicalSlot] = []
        self.reset_state_table: list[dict[str, Any]] = []
        self.group_size = 1
        self.algorithm_group_size = 1
        self.task_type = ""
        self.follower: dict[str, Any] = {}
        self.policy_version = 0
        self.max_episode_steps = 0
        self.max_steps_per_rollout_epoch = 0
        self.model_max_chunks = 0
        self.num_action_chunks = 0
        self.chunk_execute_horizon = 0
        self.valid_action_dim = 0
        self.gateway_url = ""
        self.auto_reset = False
        self.is_eval = False
        self.rollouts_per_update = 0
        self.use_fixed_reset_state_ids = True
        self.use_ordered_reset_state_ids = True
        self.specific_reset_id: int | None = None
        self.reset_state_seed = 0
        self._has_reset = False
        self.reward_calculator = build_reward_calculator({"type": "navigation_outcome"})
        self.outcome_recorder: OutcomeRecorder | None = None
        self.audit_logger: RLAuditLogger | None = None
        self._tasks_by_id: dict[str, dict[str, Any]] = {}
        self.run_metadata: dict[str, Any] = {}
        self.worker_obs_cfg: dict[str, Any] = {}
        self.worker_supervisor: dict[str, Any] = {}
        self._video_recorder = _AssignmentVideoRecorder.from_config({})
        self._reset_state_ids_by_group: dict[int, int] = {}
        self._active_scene_by_worker_url: dict[str, str] = {}
        self._active_batch_id_by_worker_url: dict[str, str] = {}
        self._active_batch_id = ""
        self._scene_index: ResetStateSceneIndex | None = None
        self._scene_sampler: SceneBalancedSampler | None = None
        self._admission: UpdateAdmissionController | None = None
        self._group_keys_by_group: dict[int, str] = {}
        self._emitted_completed_assignment_ids: set[str] = set()

        if cfg is not None:
            config = _config_to_dict(cfg)
            video_cfg = dict(config.get("video_cfg") or {})
            if video_cfg.get("fps") is not None:
                self.metadata["render_fps"] = int(video_cfg["fps"])
            self._video_recorder = _AssignmentVideoRecorder.from_config(video_cfg)
            self.timeout = float(config.get("timeout", timeout))
            configured_group_size = int(config.get("group_size", 0))
            if configured_group_size < 1:
                raise ValueError("UE parallel group_size must be at least 1")
            all_workers = list(config.get("workers") or [])
            if num_envs is None or num_envs <= 0:
                raise ValueError("num_envs must be positive")
            self.num_envs = int(num_envs)
            all_slots = _expand_logical_slots(all_workers)
            if len(all_slots) != num_envs * total_num_processes:
                raise ValueError("configured Windows logical slot count must equal num_envs * total_num_processes")
            start = seed_offset * num_envs
            self.logical_slots = all_slots[start : start + num_envs]
            if len(self.logical_slots) != num_envs:
                raise ValueError("not enough Windows logical slots for this logical process")
            self.workers = _dedupe_physical_workers(slot.worker for slot in self.logical_slots)
            self.global_env_offset = int(seed_offset) * self.num_envs
            if configured_group_size <= 0:
                raise ValueError("UE group_size must be positive")
            configured_algorithm_group_size = int(config.get("algorithm_group_size", configured_group_size))
            self.group_size = min(configured_group_size, num_envs)
            if num_envs % self.group_size:
                raise ValueError("num_envs must be divisible by UE group_size")
            self.algorithm_group_size = configured_algorithm_group_size
            if self.algorithm_group_size < self.group_size:
                raise ValueError("algorithm_group_size must be at least env group_size")
            self.use_fixed_reset_state_ids = bool(config.get("use_fixed_reset_state_ids", True))
            self.use_ordered_reset_state_ids = bool(config.get("use_ordered_reset_state_ids", True))
            self.reset_state_seed = int(config.get("seed", 0))
            self.reset_state_table = [dict(task) for task in config.get("tasks") or []]
            self.follower = dict(config.get("follower") or {})
            self._tasks_by_id = {
                str(task["task_id"]): task for task in self.reset_state_table
            }
            if not self.reset_state_table:
                raise ValueError("UE reset_state_table must contain at least one task")
            if any(not str(task.get("task_id", "")).strip() for task in self.reset_state_table):
                raise ValueError("each UE reset state requires task_id")
            self.specific_reset_id = self._parse_specific_reset_id(config.get("specific_reset_id"))
            self._scene_index = ResetStateSceneIndex(self.reset_state_table)
            self._scene_sampler = SceneBalancedSampler(
                self._scene_index,
                ordered=bool(config.get("use_ordered_reset_state_ids", True)),
                seed=int(config.get("seed", 0)),
                specific_reset_id=self.specific_reset_id,
            )
            self.num_action_chunks = int(config.get("num_action_chunks", 16))
            self.policy_version = int(config.get("policy_version", 0))
            self.max_episode_steps = int(
                config.get("max_episode_steps", config.get("max_steps_per_rollout_epoch", 128))
            )
            self.max_steps_per_rollout_epoch = int(
                config.get("max_steps_per_rollout_epoch", self.max_episode_steps)
            )
            self.valid_action_dim = int(config.get("valid_action_dim", 4))
            self.chunk_execute_horizon = int(
                config.get("chunk_execute_horizon", self.num_action_chunks)
            )
            if not 0 < self.chunk_execute_horizon <= self.num_action_chunks:
                raise ValueError("chunk_execute_horizon must be in [1, num_action_chunks]")
            self.model_max_chunks = _chunk_step_limit(
                self.max_episode_steps,
                self.chunk_execute_horizon,
            )
            self.auto_reset = bool(config.get("auto_reset", False))
            self.is_eval = bool(config.get("is_eval", False))
            self.rollouts_per_update = int(config.get("rollouts_per_update", 0))
            if self.rollouts_per_update > 0:
                target_rollouts = max(
                    self.num_envs,
                    self.rollouts_per_update * self.num_envs,
                )
            else:
                target_rollouts = max(
                    self.num_envs,
                    self.model_max_chunks * self.num_envs,
                )
            target_groups = max(1, target_rollouts // max(1, self.algorithm_group_size))
            self._admission = UpdateAdmissionController(
                algorithm="grpo" if self.algorithm_group_size > 1 else "ppo",
                target_groups=target_groups,
                group_size=self.algorithm_group_size,
                target_rollouts=target_rollouts,
            )
            self.run_metadata = dict(config.get("run_metadata") or {})
            self.audit_logger = RLAuditLogger.from_run_metadata(
                self.run_metadata,
                component="env",
                rank=seed_offset,
            )
            self.worker_obs_cfg = dict(config.get("worker_obs_cfg") or {})
            self.worker_supervisor = dict(config.get("worker_supervisor") or {})
            self.task_type = str(
                config.get(
                    "task_type",
                    self.reset_state_table[0].get("task_type", "pointnav"),
                )
            ).strip()
            base_port = int(config.get("gateway_port", 5810))
            port = base_port + seed_offset
            gateway_url = str(config.get("gateway_url", f"http://127.0.0.1:{port}"))
            self.gateway_url = gateway_url.format(port=port, seed_offset=seed_offset).rstrip("/")
            if bool(config.get("start_gateway_server", True)):
                self._server = create_gateway_server(
                    self.gateway,
                    host=str(config.get("gateway_host", "0.0.0.0")),
                    port=port,
                    timeout=self.timeout,
                    model_max_chunks=self.model_max_chunks,
                )
                self._server_thread = threading.Thread(target=self._server.serve_forever, daemon=True)
                self._server_thread.start()
            self.reward_calculator = build_reward_calculator(
                config.get("reward") or {"type": "navigation_outcome"}
            )
            outcome_log_path = str(config.get("outcome_log_path", "")).strip()
            if outcome_log_path:
                self.outcome_recorder = OutcomeRecorder(
                    outcome_log_path,
                    layout=str(config.get("outcome_log_layout", "task_jsonl")),
                )
            assignments = self._next_assignments()
            assign_batch = self._dispatch_assignments

        if not assignments:
            raise ValueError("assignments must not be empty")
        if assign_batch is None:
            raise ValueError("assign_batch must be provided")
        self.assignments = assignments
        self.assignment_ids = [str(item["assignment_id"]) for item in assignments]
        self._assignment_by_id: dict[str, dict[str, Any]] = {
            str(item["assignment_id"]): dict(item) for item in assignments
        }
        self.assign_batch = assign_batch
        self._pending_observations: dict[str, GatewayEvent] = {}
        self._completed_outcomes: dict[str, dict[str, Any]] = {}
        self._emitted_completed_group_starts: set[int] = set()
        self._episode_metric_outcomes: list[dict[str, Any]] = []
        self._episode_metric_outcome_ids: set[str] = set()
        self._last_worker_debug_status: tuple[str, str, str, str, int] | None = None
        self._fixed_window_padding_logged = False
        self._rlinf_step_index = 0
        self._recorded_outcome_ids: set[str] = set()
        self._submitted_action_counts: dict[str, int] = {
            assignment_id: 0 for assignment_id in self.assignment_ids
        }
        self._last_observations: list[dict[str, Any]] = [{} for _ in assignments]
        self._last_rgb_frame_lists: list[list[Any]] = [[] for _ in assignments]
        self._ue_adapters: list[Any] | None = None
        self._start_workers_on_first_reset = bool(self.workers)

    def reset(self) -> tuple[dict[str, Any], dict[str, Any]]:
        if self.workers and self._has_reset:
            self.assignments = self._next_assignments()
            self.assignment_ids = [str(item["assignment_id"]) for item in self.assignments]
            self._assignment_by_id = {
                str(item["assignment_id"]): dict(item) for item in self.assignments
            }
        if self.assignments:
            self._rollout_window_generation_start = int(
                self.assignments[0].get("reset_generation", self._assignment_generation)
            )
        if self._start_workers_on_first_reset and not self._has_reset:
            self._start_worker_services()
            self._start_workers()
            self._wait_for_ue_workers_ready()
            self._post_worker_debug_status("ue_ready", "workers ready")
        self._has_reset = True
        try:
            self.gateway.register_assignments(self.assignments)
            self._active_batch_id = ",".join(self.assignment_ids)
            self._post_worker_debug_status(
                "assignment_dispatch_start",
                f"dispatching {len(self.assignments)} assignments",
            )
            self.assign_batch(
                {
                    "batch_id": self._active_batch_id,
                    "assignments": self.assignments,
                }
            )
            self._post_worker_debug_status(
                "assignment_dispatch_end",
                f"dispatched {len(self.assignments)} assignments",
            )
            self._post_worker_debug_status(
                "waiting_first_observation",
                "waiting for initial observations",
            )
            self._pending_observations = {
                assignment_id: self._expect_observation(assignment_id)
                for assignment_id in self.assignment_ids
            }
            self._completed_outcomes.clear()
            self._emitted_completed_group_starts.clear()
            self._emitted_completed_assignment_ids.clear()
            self._episode_metric_outcomes = []
            self._episode_metric_outcome_ids = set()
            self._fixed_window_padding_logged = False
            self._rlinf_step_index = 0
            self._submitted_action_counts = {
                assignment_id: 0 for assignment_id in self.assignment_ids
            }
            self._last_observations = [
                self._pending_observations[assignment_id].payload
                for assignment_id in self.assignment_ids
            ]
            self._last_rgb_frame_lists = [
                _extract_rgb_frames(observation)
                for observation in self._last_observations
            ]
            self._record_assignment_frames_for_current_assignments()
            self._start_rollout_update_admission(initial_admitted=len(self.assignment_ids))
            self._post_worker_debug_status("rollout_ready", "initial observations ready")
        except Exception:
            if self.workers:
                self.close()
            raise
        return self._observation_batch(), {"assignment_ids": self.assignment_ids}

    def chunk_step(self, chunk_actions):
        if len(chunk_actions) != len(self.assignment_ids):
            raise ValueError("one action chunk is required per assignment")
        action_valid_mask = self._action_valid_mask(chunk_actions)
        if self._is_fixed_window_padding_active():
            return self._fixed_window_padding_step(action_valid_mask)
        rollout_group_keys = self._rollout_group_keys()
        pre_chunk_observations = [dict(observation) for observation in self._last_observations]
        for assignment_id, actions in zip(self.assignment_ids, chunk_actions, strict=True):
            event = self._pending_observations.get(assignment_id)
            if event is not None:
                action_rows = [
                    [float(value) for value in row]
                    for row in actions
                ]
                action_horizon = self.num_action_chunks or len(action_rows)
                valid_action_dim = self.valid_action_dim or (
                    len(action_rows[0]) if action_rows else 0
                )
                if len(action_rows) != action_horizon:
                    raise ValueError(
                        f"continuous action horizon must be {action_horizon}, "
                        f"got {len(action_rows)}"
                    )
                if any(
                    len(row) != valid_action_dim
                    for row in action_rows
                ):
                    raise ValueError(
                        "continuous action rows must match valid_action_dim="
                        f"{valid_action_dim}"
                    )
                self.gateway.submit_action(
                    event.token,
                    {
                        "schema_version": 2,
                        "assignment_id": assignment_id,
                        "policy_version": int(
                            self.assignments[
                                self.assignment_ids.index(assignment_id)
                            ].get("policy_version", 0)
                        ),
                        "control_mode": "continuous",
                        "action_horizon": action_horizon,
                        "chunk_execute_horizon": int(
                            getattr(self, "chunk_execute_horizon", action_horizon)
                        ),
                        "valid_action_dim": valid_action_dim,
                        "execution_semantics": CONTINUOUS_EXECUTION_SEMANTICS,
                        "continuous_action": action_rows,
                    },
                )

        batch_size = len(self.assignment_ids)
        rewards = [[0.0] for _ in range(batch_size)]
        terminations = [[False] for _ in range(batch_size)]
        truncations = [[False] for _ in range(batch_size)]
        step_outcomes = [{} for _ in range(batch_size)]
        episode_outcomes = [{} for _ in range(batch_size)]
        execution_payloads = [{} for _ in range(batch_size)]
        rgb_frame_lists = [[] for _ in range(batch_size)]
        next_pending = {}
        timed_out_groups = set()
        for index, assignment_id in enumerate(self.assignment_ids):
            group_start = index - index % self.group_size
            if group_start in timed_out_groups:
                continue
            if assignment_id in self._completed_outcomes:
                continue
            if assignment_id not in self._pending_observations:
                continue
            try:
                event = self.gateway.wait_event(assignment_id, timeout=self.timeout)
            except TimeoutError:
                timed_out_groups.add(group_start)
                continue
            if event.kind == "observation":
                self._last_observations[index] = event.payload
                execution_payloads[index] = self._execution_payload(event.payload)
                rgb_frame_lists[index] = _extract_rgb_frames(event.payload)
                self._last_rgb_frame_lists[index] = rgb_frame_lists[index]
                self._record_assignment_frames(index, rgb_frame_lists[index])
                next_pending[assignment_id] = event
            else:
                outcome = dict(event.payload)
                self._completed_outcomes[assignment_id] = outcome
                step_outcomes[index] = execution_payloads[index] = outcome
                rgb_frame_lists[index] = _extract_rgb_frames(event.payload)
                self._last_rgb_frame_lists[index] = rgb_frame_lists[index]
                self._record_assignment_frames(index, rgb_frame_lists[index])
        for group_start in sorted(timed_out_groups):
            for index in range(group_start, group_start + self.group_size):
                if not execution_payloads[index]:
                    action_valid_mask[index] = [False] * len(action_valid_mask[index])
        step_action_valid_mask = self._mask_executed_chunk_actions(
            action_valid_mask,
            execution_payloads,
        )
        for assignment_id, mask in zip(
            self.assignment_ids,
            step_action_valid_mask,
            strict=True,
        ):
            self._submitted_action_counts[assignment_id] = (
                self._submitted_action_counts.get(assignment_id, 0)
                + sum(bool(value) for value in mask)
            )

        invalid_rollout_group_keys = set()
        for group_start in sorted(timed_out_groups):
            self._mark_group_timeout(group_start)
            for index in range(group_start, group_start + self.group_size):
                assignment_id = self.assignment_ids[index]
                invalid_rollout_group_keys.add(rollout_group_keys[index])
                next_pending.pop(assignment_id, None)
                if assignment_id in self._pending_observations:
                    step_outcomes[index] = self._completed_outcomes[assignment_id]
                step_action_valid_mask[index] = [False] * len(step_action_valid_mask[index])
        self._pending_observations = next_pending

        for index, outcome in enumerate(step_outcomes):
            if not outcome:
                continue
            truncated = bool(outcome.get("_truncated", False))
            rewards[index] = [float(bool(outcome.get("success", False)) and not truncated)]
            terminations[index] = [not truncated]
            truncations[index] = [truncated]

        completed_group_starts = []
        completed_slot_indices = []
        completion_group_size = 1 if self._is_ppo_auto_reset() else self.group_size
        for group_start in range(0, batch_size, completion_group_size):
            group_ids = self.assignment_ids[group_start : group_start + completion_group_size]
            if not all(
                assignment_id in self._completed_outcomes
                and assignment_id not in self._emitted_completed_assignment_ids
                for assignment_id in group_ids
            ):
                continue
            completed_group_starts.append(group_start)
            for index, assignment_id in enumerate(group_ids, start=group_start):
                episode_outcomes[index] = self._completed_outcomes[assignment_id]
                completed_slot_indices.append(index)
            self._emitted_completed_assignment_ids.update(group_ids)
            self._mark_rollouts_emitted(len(group_ids))
        self._emitted_completed_group_starts.update(completed_group_starts)

        refilled_slots = []
        final_observation = None
        group_starts_to_refill = self._group_starts_to_refill(completed_group_starts)
        if group_starts_to_refill:
            refilled_slots = [
                index
                for group_start in group_starts_to_refill
                for index in range(group_start, group_start + self.group_size)
            ]
            final_observation = self._observation_batch()
            self._reset_groups(group_starts_to_refill)
        else:
            refilled_slots = self._auto_reset_slots_to_refill(completed_slot_indices)
            if refilled_slots:
                final_observation = self._observation_batch()
                self._reset_slots(refilled_slots)

        if self._rlinf_mode:
            (
                chunk_rewards,
                chunk_terminations,
                chunk_truncations,
                info,
            ) = self._format_rlinf_step(
                rewards,
                terminations,
                truncations,
                step_outcomes,
                episode_outcomes,
                step_action_valid_mask,
            )
            info["rollout_group_keys"] = rollout_group_keys
            info["invalid_rollout_group_keys"] = invalid_rollout_group_keys
            if final_observation is not None:
                import torch

                refill_mask = torch.zeros(batch_size, 1, dtype=torch.bool)
                refill_mask[refilled_slots] = True
                info["final_observation"] = final_observation
                info["_final_observation"] = refill_mask
            if final_observation is not None:
                obs_list = [self._observation_batch()]
            else:
                obs_list = self._video_observation_batches(
                    rgb_frame_lists,
                    leading_observations=pre_chunk_observations,
                )
            return (
                obs_list or [self._observation_batch()],
                chunk_rewards,
                chunk_terminations,
                chunk_truncations,
                [info],
            )
        return (
            [self._observation_batch()],
            rewards,
            terminations,
            truncations,
            [
                {
                    "success": [bool(outcome.get("success", False)) for outcome in episode_outcomes],
                    "outcomes": episode_outcomes,
                    "action_valid_mask": step_action_valid_mask,
                }
            ],
        )

    def _is_fixed_window_padding_active(self) -> bool:
        if self.auto_reset or not self.assignment_ids:
            return False
        if self._pending_observations:
            return False
        if not all(
            assignment_id in self._completed_outcomes
            for assignment_id in self.assignment_ids
        ):
            return False
        expected_group_starts = set(range(0, len(self.assignment_ids), self.group_size))
        return expected_group_starts.issubset(self._emitted_completed_group_starts)

    def rollout_window_complete(self) -> bool:
        if not self.assignment_ids or self._pending_observations:
            return False
        if not all(
            assignment_id in self._completed_outcomes
            for assignment_id in self.assignment_ids
        ):
            return False
        if self.auto_reset:
            if self.algorithm_group_size > 1:
                expected_group_starts = set(
                    range(0, len(self.assignment_ids), self.group_size)
                )
                if not expected_group_starts.issubset(
                    self._emitted_completed_group_starts
                ):
                    return False
            else:
                if not set(self.assignment_ids).issubset(
                    self._emitted_completed_assignment_ids
                ):
                    return False
                admission = self._admission
                if admission is not None:
                    return admission.rollout_update_complete()
            return not self._has_remaining_auto_reset_budget_for_slots(
                list(range(len(self.assignment_ids)))
            )
        if not self._is_fixed_window_padding_active():
            return False
        admission = self._admission
        if admission is not None:
            return admission.rollout_update_complete()
        return True

    def rollout_update_complete(self) -> bool:
        return self.rollout_window_complete()

    def rollout_update_status(self) -> dict[str, int]:
        return self._rollout_update_status_fields()

    def _fixed_window_padding_step(self, action_valid_mask: list[list[bool]]):
        batch_size = len(self.assignment_ids)
        padding_mask = [[False] * len(mask) for mask in action_valid_mask]
        if not self._fixed_window_padding_logged:
            self._fixed_window_padding_logged = True
            self._post_worker_debug_status(
                "padding_window",
                "all slots done; padding fixed rollout window on Linux",
            )
            self._audit_record(
                "fixed_window_padding_start",
                completed_count=len(getattr(self, "_completed_outcomes", {})),
                emitted_group_count=len(getattr(self, "_emitted_completed_group_starts", set())),
                model_max_chunks=self.model_max_chunks,
                chunk_execute_horizon=self.chunk_execute_horizon,
            )
        rewards = [[0.0] for _ in range(batch_size)]
        terminations = [[False] for _ in range(batch_size)]
        truncations = [[False] for _ in range(batch_size)]
        outcomes = [{} for _ in range(batch_size)]
        if self._rlinf_mode:
            (
                chunk_rewards,
                chunk_terminations,
                chunk_truncations,
                info,
            ) = self._format_rlinf_step(
                rewards,
                terminations,
                truncations,
                outcomes,
                outcomes,
                padding_mask,
            )
            info["rollout_group_keys"] = self._rollout_group_keys()
            info["fixed_window_padding"] = True
            return (
                [self._observation_batch()],
                chunk_rewards,
                chunk_terminations,
                chunk_truncations,
                [info],
            )
        return (
            [self._observation_batch()],
            rewards,
            terminations,
            truncations,
            [
                {
                    "success": [False] * batch_size,
                    "outcomes": outcomes,
                    "action_valid_mask": padding_mask,
                    "fixed_window_padding": True,
                }
            ],
        )

    def _rollout_group_keys(self) -> list[str]:
        return [
            str(assignment.get("group_key") or assignment["assignment_id"])
            for assignment in self.assignments
        ]

    def _action_valid_mask(self, chunk_actions) -> list[list[bool]]:
        """Mark every continuous action in chunks sent to active UE requests."""
        masks = []
        for assignment_id, actions in zip(
            self.assignment_ids, chunk_actions, strict=True
        ):
            action_count = len(actions)
            if (
                assignment_id not in self._pending_observations
                or assignment_id in self._completed_outcomes
            ):
                masks.append([False] * action_count)
                continue
            masks.append([True] * action_count)
        return masks

    @staticmethod
    def _execution_payload(payload: dict[str, Any]) -> dict[str, Any]:
        event = payload.get("execution_event")
        if isinstance(event, dict):
            merged = dict(payload)
            merged.update(event)
            return merged
        return dict(payload)

    def _mark_group_timeout(self, group_start: int) -> None:
        for index in range(
            group_start,
            min(group_start + self.group_size, len(self.assignment_ids)),
        ):
            assignment_id = self.assignment_ids[index]
            self._completed_outcomes[assignment_id] = {
                "assignment_id": assignment_id,
                "task_id": self.assignments[index].get("task_id", ""),
                "success": False,
                "termination_reason": "worker_timeout",
                "executed_action_count": self._submitted_action_counts.get(
                    assignment_id,
                    0,
                ),
                "invalid_rollout": True,
                "_truncated": True,
            }
            worker_url = str(self.assignments[index].get("worker_url", "")).strip()
            if worker_url:
                try:
                    post_worker_control(worker_url, "restart")
                except Exception:
                    logger.exception(
                        "failed to restart UE worker %s after timeout",
                        worker_url,
                    )

    def _mask_executed_chunk_actions(
        self,
        action_valid_mask: list[list[bool]],
        payloads: list[dict[str, Any]],
    ) -> list[list[bool]]:
        """Trim chunk masks to the action boundaries UE actually completed."""
        result = [list(mask) for mask in action_valid_mask]
        for index, payload in enumerate(payloads):
            if not payload:
                continue
            explicit_mask = payload.get("executed_action_mask")
            if isinstance(explicit_mask, list):
                current_mask = [bool(value) for value in explicit_mask[: len(result[index])]]
                if len(current_mask) < len(result[index]):
                    current_mask.extend([False] * (len(result[index]) - len(current_mask)))
                result[index] = [
                    bool(original) and bool(executed)
                    for original, executed in zip(result[index], current_mask, strict=True)
                ]
                continue
            if "executed_action_count_in_chunk" in payload:
                current_count = int(payload["executed_action_count_in_chunk"])
            elif "executed_action_count" in payload:
                assignment_id = self.assignment_ids[index]
                previous_count = self._submitted_action_counts.get(
                    assignment_id,
                    0,
                )
                current_count = int(payload["executed_action_count"]) - previous_count
            else:
                continue
            current_count = max(0, min(len(result[index]), current_count))
            result[index] = [
                offset < current_count
                for offset in range(len(result[index]))
            ]
        return result

    def _is_ppo_auto_reset(self) -> bool:
        return bool(self.auto_reset and self.algorithm_group_size <= 1)

    def _start_rollout_update_admission(self, *, initial_admitted: int) -> None:
        admission = self._admission
        if admission is None:
            return
        admission.reset()
        if initial_admitted:
            admission.admit_rollouts(int(initial_admitted))
        self._audit_record(
            "rollout_update_admission_started",
            initial_admitted=int(initial_admitted),
            **self._rollout_update_status_fields(),
        )

    def _validate_rollout_admission(self, count: int) -> None:
        if self._admission is None:
            return
        count = int(count)
        if count > self._admission.remaining_rollout_admissions:
            raise ValueError(
                "UE rollout admission budget is exhausted: "
                f"requested={count} remaining={self._admission.remaining_rollout_admissions} "
                f"target={self._admission.target_rollouts}"
            )

    def _admit_rollouts(self, count: int) -> None:
        if self._admission is None:
            return
        self._admission.admit_rollouts(int(count))

    def _mark_rollouts_emitted(self, count: int) -> None:
        if self._admission is None:
            return
        self._admission.mark_rollouts_completed(int(count))

    def _group_starts_to_refill(self, completed_group_starts: list[int]) -> list[int]:
        if self.algorithm_group_size <= 1 or not completed_group_starts:
            return []
        admission = self._admission
        if admission is None:
            return []
        remaining = admission.remaining_rollout_admissions
        if remaining < self.group_size:
            return []
        max_groups = remaining // self.group_size
        return list(completed_group_starts[:max_groups])

    def _auto_reset_slots_to_refill(self, completed_slot_indices: list[int]) -> list[int]:
        if not self.auto_reset or not completed_slot_indices:
            return []
        if self._is_ppo_auto_reset() and self._admission is not None:
            remaining = self._admission.remaining_rollout_admissions
            if remaining <= 0:
                return []
            return list(completed_slot_indices[:remaining])
        return []

    def _rollout_update_status_fields(self) -> dict[str, int]:
        admission = self._admission
        if admission is None:
            return {}
        return {
            "target_rollouts": int(admission.target_rollouts),
            "admitted_rollouts": int(admission.admitted_rollouts),
            "emitted_rollouts": int(admission.completed_rollouts),
            "remaining_rollout_admissions": int(admission.remaining_rollout_admissions),
            "pending_count": len(getattr(self, "_pending_observations", {})),
            "completed_count": len(getattr(self, "_completed_outcomes", {})),
        }

    def _reset_groups(self, group_starts: list[int]) -> None:
        slot_indices = []
        for group_start in group_starts:
            slot_indices.extend(
                range(group_start, min(group_start + self.group_size, len(self.logical_slots)))
            )
        self._reset_slots(slot_indices)

    def _reset_slots(self, slot_indices: list[int]) -> None:
        if not self.logical_slots:
            raise RuntimeError("auto_reset requires configured Windows workers")
        slot_indices = sorted({int(index) for index in slot_indices})
        if not slot_indices:
            return
        self._validate_rollout_admission(len(slot_indices))
        generation = self._next_refill_generation(slot_indices)
        self._assignment_generation = max(self._assignment_generation, generation + 1)
        old_assignment_ids = [self.assignment_ids[index] for index in slot_indices]
        new_assignments = self._build_refill_assignments(
            slot_indices,
            generation=generation,
        )
        for index, assignment in zip(slot_indices, new_assignments, strict=True):
            self.assignments[index] = assignment
            self.assignment_ids[index] = str(assignment["assignment_id"])
            self._assignment_by_id[str(assignment["assignment_id"])] = dict(assignment)
            self._submitted_action_counts[str(assignment["assignment_id"])] = 0

        self.gateway.register_assignments(new_assignments)
        self._refill_assignments(new_assignments)
        self._admit_rollouts(len(new_assignments))
        self._audit_record(
            "assignment_refilled",
            reset_generation=generation,
            old_assignment_ids=old_assignment_ids,
            new_assignment_ids=[
                str(assignment.get("assignment_id", ""))
                for assignment in new_assignments
            ],
            slot_indices=slot_indices,
            **self._rollout_update_status_fields(),
        )
        for index in slot_indices:
            assignment_id = self.assignment_ids[index]
            event = self._expect_observation(assignment_id)
            self._pending_observations[assignment_id] = event
            self._last_observations[index] = event.payload
            self._last_rgb_frame_lists[index] = _extract_rgb_frames(event.payload)
            self._record_assignment_frames(index, self._last_rgb_frame_lists[index])
        for assignment_id in old_assignment_ids:
            self._completed_outcomes.pop(assignment_id, None)
            self._submitted_action_counts.pop(assignment_id, None)
            self._emitted_completed_assignment_ids.discard(assignment_id)
        for index in slot_indices:
            group_start = index - index % self.group_size
            self._emitted_completed_group_starts.discard(group_start)

    def _build_refill_assignments(
        self,
        slot_indices: list[int],
        *,
        generation: int,
    ) -> list[dict[str, Any]]:
        if not slot_indices:
            return []
        preferred_scene_by_slot: dict[int, str | None] = {}
        released_workers = self._workers_released_by_refill(slot_indices)
        for slot_index in slot_indices:
            logical_slot = self.logical_slots[slot_index]
            if logical_slot.worker_url in released_workers:
                preferred_scene_by_slot[slot_index] = None
            else:
                preferred_scene_by_slot[slot_index] = self._active_scene_by_worker_url.get(
                    logical_slot.worker_url
                )
        sample_units = self._build_sample_units_for_slots(
            slot_indices,
            generation=generation,
            preferred_scene_by_slot=preferred_scene_by_slot,
        )
        assignments = []
        for sample_unit, slot_index in zip(sample_units, slot_indices, strict=True):
            logical_slot = self.logical_slots[slot_index]
            active_scene = self._active_scene_by_worker_url.get(logical_slot.worker_url)
            if logical_slot.worker_url in released_workers:
                active_scene = None
            if active_scene is not None and sample_unit.scene_key != active_scene:
                raise ValueError(
                    "auto_reset refill cannot switch a live UE worker to a new scene: "
                    f"worker_url={logical_slot.worker_url} active_scene={active_scene} "
                    f"target_scene={sample_unit.scene_key}"
                )
            assignments.append(
                self._assignment_payload(
                    logical_slot=logical_slot,
                    sample_unit=sample_unit,
                    generation=generation,
                )
            )
        self._validate_worker_batches(assignments)
        for worker_url in sorted(released_workers):
            old_scene = self._active_scene_by_worker_url.pop(worker_url, None)
            self._audit_record(
                "worker_scene_released",
                worker_url=worker_url,
                old_scene=old_scene,
                slot_indices=[
                    index
                    for index in slot_indices
                    if self.logical_slots[index].worker_url == worker_url
                ],
            )
        return assignments

    def _workers_released_by_refill(self, slot_indices: list[int]) -> set[str]:
        refill_slots = {int(index) for index in slot_indices}
        released: set[str] = set()
        worker_urls = {
            self.logical_slots[index].worker_url
            for index in refill_slots
            if 0 <= index < len(self.logical_slots)
        }
        for worker_url in worker_urls:
            worker_slot_indices = {
                index
                for index, slot in enumerate(self.logical_slots)
                if slot.worker_url == worker_url
            }
            if not worker_slot_indices or not worker_slot_indices.issubset(refill_slots):
                continue
            if all(self._slot_result_emitted(index) for index in worker_slot_indices):
                released.add(worker_url)
        return released

    def _slot_result_emitted(self, slot_index: int) -> bool:
        assignment_id = self.assignment_ids[int(slot_index)]
        if assignment_id not in self._completed_outcomes:
            return False
        if self.algorithm_group_size > 1:
            group_start = int(slot_index) - int(slot_index) % self.group_size
            return group_start in self._emitted_completed_group_starts
        return assignment_id in self._emitted_completed_assignment_ids

    def _refill_assignments(self, assignments: list[dict[str, Any]]) -> None:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for assignment in assignments:
            worker_url = str(assignment["worker_url"])
            grouped.setdefault(worker_url, []).append(dict(assignment))
        for worker_url, worker_assignments in grouped.items():
            scenes = {str(assignment["scene_key"]) for assignment in worker_assignments}
            if len(scenes) != 1:
                raise ValueError("refill assignments for one worker must share a scene")
            scene_ref = next(iter(scenes))
            slot_indices = [int(assignment["slot_index"]) for assignment in worker_assignments]
            current_batch_id = self._active_batch_id_by_worker_url.get(
                worker_url,
                self._active_batch_id,
            )
            if hasattr(self, "worker_refill_target"):
                refill_target = self.worker_refill_target(
                    worker_url,
                    batch_id=current_batch_id,
                    slot_indices=slot_indices,
                    scene_ref=scene_ref,
                )
            else:
                refill_target = wait_for_worker_refill_target(
                    worker_url,
                    batch_id=current_batch_id,
                    slot_indices=slot_indices,
                    scene_ref=scene_ref,
                    timeout=min(max(float(self.timeout), 1.0), 60.0),
                )
            mode = str(refill_target.get("mode", "")).strip()
            wire_assignments = [
                _wire_assignment(assignment) for assignment in worker_assignments
            ]
            if mode == "assign":
                batch_id = self._worker_batch_id(worker_assignments)
                payload = {"batch_id": batch_id, "assignments": wire_assignments}
                if hasattr(self, "assign_worker_batch"):
                    self.assign_worker_batch(worker_url, payload)
                else:
                    post_assignment_batch(worker_url, payload)
                self._active_batch_id_by_worker_url[worker_url] = batch_id
            elif mode == "refill":
                batch_id = str(refill_target.get("batch_id", current_batch_id)).strip()
                if not batch_id:
                    raise RuntimeError("live slot refill requires a non-empty worker batch_id")
                payload = {
                    "batch_id": batch_id,
                    "scene_ref": scene_ref,
                    "assignments": wire_assignments,
                }
                if hasattr(self, "refill_slots"):
                    self.refill_slots(worker_url, payload)
                else:
                    refill_worker_slots(worker_url, payload)
                self._active_batch_id_by_worker_url[worker_url] = batch_id
            else:
                raise RuntimeError(f"unknown worker refill target mode: {mode!r}")
            self._audit_record(
                "assignment_worker_refill_dispatched",
                mode=mode,
                worker_url=worker_url,
                batch_id=batch_id,
                scene_ref=scene_ref,
                slot_indices=slot_indices,
                assignment_ids=[
                    str(assignment.get("assignment_id", ""))
                    for assignment in worker_assignments
                ],
            )
            self._active_scene_by_worker_url[worker_url] = scene_ref

    def _next_refill_generation(self, slot_indices: list[int]) -> int:
        current_generations = [
            int(
                self.assignments[index].get(
                    "reset_generation",
                    getattr(self, "_rollout_window_generation_start", 0),
                )
            )
            for index in slot_indices
        ]
        if not current_generations:
            return self._assignment_generation
        return max(current_generations) + 1

    def _has_remaining_auto_reset_budget_for_slots(self, slot_indices: list[int]) -> bool:
        limit = int(getattr(self, "rollouts_per_update", 0) or 0)
        if limit <= 0:
            return True
        window_start = int(
            getattr(self, "_rollout_window_generation_start", self._assignment_generation)
        )
        refill_limit = window_start + limit - 1
        return all(
            int(self.assignments[index].get("reset_generation", window_start))
            < refill_limit
            for index in slot_indices
        )
