"""Outcome enrichment, video capture, and RLinf step/batch formatting mixin for UEEnv."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from enactive.training.rl.common.audit import summarize_tensor
from enactive.training.rl.common.rewards import build_reward_calculator
from enactive.runtime.simulator.remote.ue.gateway import GatewayEvent
from enactive.training.rl.env_workers.ue_support import (
    _episode_tensor_count,
)

logger = logging.getLogger(__name__)




class _UEOutcomeAndBatchMixin:
    def _enrich_outcomes(self, outcomes: list[dict[str, Any]]) -> list[dict[str, Any]]:
        assignment_metadata = {
            str(assignment.get("assignment_id", "")): assignment
            for assignment in getattr(self, "assignments", [])
        }
        assignment_metadata.update(getattr(self, "_assignment_by_id", {}))
        enriched = []
        for outcome in outcomes:
            if not outcome:
                enriched.append({})
                continue
            row = dict(outcome)
            assignment = assignment_metadata.get(str(row.get("assignment_id", "")), {})
            run_metadata = self._outcome_run_metadata(row, assignment)
            if run_metadata:
                row["run_metadata"] = run_metadata
                for key in (
                    "run_stamp",
                    "config_name",
                    "experiment_name",
                    "run_started_at",
                    "rollout_index",
                    "reset_generation",
                    "group_id",
                    "group_key",
                    "group_rollout_index",
                    "reset_state_id",
                    "worker_id",
                    "worker_url",
                    "slot_index",
                    "env_id",
                    "scene_key",
                ):
                    if key in run_metadata:
                        row.setdefault(key, run_metadata[key])
            row.setdefault(
                "task_type",
                assignment.get("task_type", getattr(self, "task_type", "") or "unknown"),
            )
            row.setdefault("task_id", assignment.get("task_id", row.get("task_id", "unknown")))
            for key in (
                "group_id",
                "group_key",
                "group_rollout_index",
                "reset_state_id",
                "rollout_index",
                "reset_generation",
                "worker_id",
                "worker_url",
                "slot_index",
                "env_id",
                "scene_key",
            ):
                if key in assignment:
                    row.setdefault(key, assignment[key])
            task_id = str(row.get("task_id", "")).strip()
            task = self._tasks_by_id.get(task_id, {})
            evaluation = task.get("evaluation_context")
            reference = (
                evaluation.get("reference_path_cm")
                if isinstance(evaluation, dict)
                else None
            )
            if reference and not row.get("ground_truth_path_xyz_cm"):
                row["ground_truth_path_xyz_cm"] = [list(point) for point in reference]
            enriched.append(row)
        return enriched

    def _outcome_run_metadata(
        self,
        outcome: dict[str, Any],
        assignment: dict[str, Any],
    ) -> dict[str, Any]:
        metadata = dict(getattr(self, "run_metadata", {}))
        assignment_metadata = assignment.get("run_metadata")
        if isinstance(assignment_metadata, dict):
            metadata.update(assignment_metadata)
        outcome_metadata = outcome.get("run_metadata")
        if isinstance(outcome_metadata, dict):
            metadata.update(outcome_metadata)
        return metadata

    def _outcomes_for_logging(self, outcomes: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [outcome for outcome in self._enrich_outcomes(outcomes) if outcome]

    def _record_assignment_frames_for_current_assignments(self) -> None:
        for index, frames in enumerate(self._last_rgb_frame_lists):
            self._record_assignment_frames(index, frames)

    def _record_assignment_frames(self, index: int, frames: list[Any]) -> None:
        if not frames or not (0 <= index < len(self.assignments)):
            return
        self._video_recorder.append(self.assignments[index], frames)

    def _flush_assignment_video(self, outcome: dict[str, Any]) -> None:
        assignment_id = str(outcome.get("assignment_id", "")).strip()
        if not assignment_id:
            return
        assignment = getattr(self, "_assignment_by_id", {}).get(assignment_id, {})
        if not assignment:
            return
        path = self._video_recorder.flush(assignment)
        if path is not None:
            outcome["video_path"] = str(path)

    def _format_rlinf_step(
        self,
        rewards: list[list[float]],
        terminations: list[list[bool]],
        truncations: list[list[bool]],
        step_outcomes: list[dict[str, Any]],
        episode_outcomes: list[dict[str, Any]],
        action_valid_mask: list[list[bool]],
    ):
        import torch

        step_outcomes = self._enrich_outcomes(step_outcomes)
        episode_outcomes = self._enrich_outcomes(episode_outcomes)
        self._accumulate_episode_metric_outcomes(episode_outcomes)
        action_count = len(action_valid_mask[0])
        action_terminations = torch.zeros(
            (len(rewards), action_count), dtype=torch.bool
        )
        action_truncations = torch.zeros(
            (len(rewards), action_count), dtype=torch.bool
        )
        for index, mask in enumerate(action_valid_mask):
            valid_indices = [offset for offset, valid in enumerate(mask) if valid]
            has_boundary = bool(terminations[index][0] or truncations[index][0])
            if not valid_indices and not has_boundary:
                continue
            last_valid = valid_indices[-1] if valid_indices else action_count - 1
            action_terminations[index, last_valid] = bool(terminations[index][0])
            action_truncations[index, last_valid] = bool(truncations[index][0])
        for outcome in episode_outcomes:
            self._flush_assignment_video(outcome)
        recorder = getattr(self, "outcome_recorder", None)
        if recorder is not None:
            recorded_ids = getattr(self, "_recorded_outcome_ids", set())
            rows_to_write = []
            for outcome in episode_outcomes:
                assignment_id = str(outcome.get("assignment_id", "")).strip()
                if not assignment_id or assignment_id in recorded_ids:
                    continue
                rows_to_write.append(outcome)
                recorded_ids.add(assignment_id)
            self._recorded_outcome_ids = recorded_ids
            recorder.write_many(rows_to_write)
        calculator = getattr(self, "reward_calculator", None)
        if calculator is None:
            calculator = build_reward_calculator({"type": "navigation_outcome"})
        reward_tensor, reward_components = calculator.compute(
            outcomes=step_outcomes,
            action_valid_mask=action_valid_mask,
            terminal_rewards=rewards,
            terminations=terminations,
            truncations=truncations,
        )
        self._audit_reward_groups(
            episode_outcomes,
            reward_tensor=reward_tensor,
            action_valid_mask=action_valid_mask,
        )
        for index, outcome in enumerate(step_outcomes):
            if not outcome:
                continue
            assignment_id = str(outcome.get("assignment_id", "")).strip()
            reward_row = reward_tensor[index] if index < reward_tensor.shape[0] else []
            mask = action_valid_mask[index] if index < len(action_valid_mask) else []
            self._audit_record(
                "reward_computed",
                assignment_id=assignment_id,
                task_id=outcome.get("task_id", ""),
                group_id=outcome.get("group_id", -1),
                group_key=outcome.get("group_key", ""),
                group_rollout_index=outcome.get("group_rollout_index", -1),
                reset_state_id=outcome.get("reset_state_id", -1),
                rollout_index=outcome.get("rollout_index", -1),
                reset_generation=outcome.get("reset_generation", -1),
                worker_id=outcome.get("worker_id", ""),
                worker_url=outcome.get("worker_url", ""),
                slot_index=outcome.get("slot_index", -1),
                env_id=outcome.get("env_id", ""),
                scene_key=outcome.get("scene_key", ""),
                success=bool(outcome.get("success", False)),
                terminated=bool(terminations[index][0]) if index < len(terminations) else False,
                truncated=bool(truncations[index][0]) if index < len(truncations) else False,
                invalid_rollout=bool(outcome.get("invalid_rollout", False)),
                termination_reason=outcome.get("termination_reason", ""),
                collision_source=outcome.get("collision_source", ""),
                collision_hit_actor=outcome.get("collision_hit_actor", ""),
                collision_hit_actor_class=outcome.get("collision_hit_actor_class", ""),
                collision_hit_component=outcome.get("collision_hit_component", ""),
                collision_other_slot_index=outcome.get("collision_other_slot_index", -1),
                collision_waypoint_index=outcome.get("collision_waypoint_index", -1),
                collision_action_index=outcome.get("collision_action_index", -1),
                collision_start_penetrating=outcome.get(
                    "collision_start_penetrating",
                    False,
                ),
                executed_action_count=outcome.get("executed_action_count", 0),
                valid_action_count=sum(bool(value) for value in mask),
                terminal_reward=float(rewards[index][0]) if index < len(rewards) else 0.0,
                reward=summarize_tensor(reward_row),
                reward_components={
                    key: summarize_tensor(value[index])
                    for key, value in reward_components.items()
                    if hasattr(value, "shape") and index < value.shape[0]
                },
            )
        termination_tensor = action_terminations
        truncation_tensor = action_truncations
        successes = [bool(outcome.get("success", False)) for outcome in episode_outcomes]
        step_episode = self._episode_tensors(episode_outcomes)
        metrics_episode = (
            self._episode_tensors(self._episode_metric_outcomes)
            if not bool(getattr(self, "auto_reset", False))
            else step_episode
        )
        self._rlinf_step_index = int(getattr(self, "_rlinf_step_index", 0)) + 1
        episode_count = _episode_tensor_count(metrics_episode)
        if (
            any(episode_outcomes)
            or episode_count > 0
            or self._rlinf_step_index == 1
            or self._rlinf_step_index % 20 == 0
        ):
            self._audit_record(
                "env_step_info",
                step_index=self._rlinf_step_index,
                auto_reset=bool(getattr(self, "auto_reset", False)),
                episode_metric_count=len(self._episode_metric_outcomes),
                episode_tensor_count=episode_count,
                step_episode_count=_episode_tensor_count(step_episode),
                completed_count=len(getattr(self, "_completed_outcomes", {})),
                pending_count=len(getattr(self, "_pending_observations", {})),
                emitted_group_count=len(
                    getattr(self, "_emitted_completed_group_starts", set())
                ),
            )
        info = {
            "success": torch.tensor(successes, dtype=torch.bool),
            "outcomes": episode_outcomes,
            "action_valid_mask": torch.tensor(
                action_valid_mask, dtype=torch.bool
            ),
            "episode": metrics_episode,
            "final_info": {"episode": step_episode},
            "_final_info": torch.tensor([[bool(outcome)] for outcome in episode_outcomes], dtype=torch.bool),
        }
        if reward_components:
            info["reward_components"] = reward_components
        return reward_tensor, termination_tensor, truncation_tensor, info

    def _audit_reward_groups(
        self,
        outcomes: list[dict[str, Any]],
        *,
        reward_tensor: Any,
        action_valid_mask: list[list[bool]],
    ) -> None:
        group_size = int(getattr(self, "algorithm_group_size", 1))
        if group_size <= 1:
            return
        non_empty = [
            outcome
            for outcome in outcomes
            if str(outcome.get("assignment_id", "")).strip()
        ]
        if not non_empty:
            return
        for group_start in range(0, len(outcomes), group_size):
            group_outcomes = outcomes[group_start : group_start + group_size]
            active = [
                outcome
                for outcome in group_outcomes
                if str(outcome.get("assignment_id", "")).strip()
            ]
            if not active:
                continue
            fields = ("group_key", "task_id", "reset_state_id", "scene_key")
            field_values = {
                field: sorted({str(outcome.get(field, "")) for outcome in active})
                for field in fields
            }
            mismatched = {
                field: values
                for field, values in field_values.items()
                if len(values) > 1
            }
            reward_rows = []
            if hasattr(reward_tensor, "shape"):
                for index in range(group_start, min(group_start + group_size, reward_tensor.shape[0])):
                    reward_rows.append(summarize_tensor(reward_tensor[index]))
            valid_counts = [
                sum(bool(value) for value in action_valid_mask[index])
                for index in range(group_start, min(group_start + group_size, len(action_valid_mask)))
            ]
            payload = {
                "group_offset": group_start // group_size,
                "algorithm_group_size": group_size,
                "assignment_ids": [
                    str(outcome.get("assignment_id", ""))
                    for outcome in active
                ],
                "field_values": field_values,
                "reward_rows": reward_rows,
                "valid_action_counts": valid_counts,
                "active_rollout_count": len(active),
            }
            self._audit_record("reward_group_computed", **payload)
            if mismatched:
                self._audit_record(
                    "reward_group_mismatch",
                    **payload,
                    mismatched_fields=mismatched,
                )
                raise ValueError(
                    "GRPO reward group metadata mismatch: "
                    f"group_offset={payload['group_offset']} mismatched_fields={mismatched}"
                )

    def _accumulate_episode_metric_outcomes(self, outcomes: list[dict[str, Any]]) -> None:
        if not hasattr(self, "_episode_metric_outcome_ids"):
            self._episode_metric_outcome_ids = set()
        if not hasattr(self, "_episode_metric_outcomes"):
            self._episode_metric_outcomes = []
        for outcome in outcomes:
            assignment_id = str(outcome.get("assignment_id", "")).strip()
            if not assignment_id or assignment_id in self._episode_metric_outcome_ids:
                continue
            self._episode_metric_outcome_ids.add(assignment_id)
            self._episode_metric_outcomes.append(dict(outcome))

    @staticmethod
    def _episode_tensors(outcomes: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        return {
            "success": torch.tensor(
                [float(bool(outcome.get("success", False))) for outcome in outcomes],
                dtype=torch.float32,
            ),
            "spl": torch.tensor(
                [float(outcome.get("spl", 0.0)) for outcome in outcomes],
                dtype=torch.float32,
            ),
            "path_length_cm": torch.tensor(
                [float(outcome.get("path_length_cm", 0.0)) for outcome in outcomes],
                dtype=torch.float32,
            ),
            "optimal_path_cm": torch.tensor(
                [float(outcome.get("optimal_path_cm", 0.0)) for outcome in outcomes],
                dtype=torch.float32,
            ),
            "steps": torch.tensor(
                [float(outcome.get("steps", 0.0)) for outcome in outcomes],
                dtype=torch.float32,
            ),
            "executed_action_count": torch.tensor(
                [
                    float(outcome.get("executed_action_count", 0.0))
                    for outcome in outcomes
                ],
                dtype=torch.float32,
            ),
            "invalid_rollout": torch.tensor(
                [
                    float(bool(outcome.get("invalid_rollout", False)))
                    for outcome in outcomes
                ],
                dtype=torch.float32,
            ),
            "group_id": torch.tensor(
                [float(outcome.get("group_id", -1.0)) for outcome in outcomes],
                dtype=torch.float32,
            ),
            "group_rollout_index": torch.tensor(
                [
                    float(outcome.get("group_rollout_index", -1.0))
                    for outcome in outcomes
                ],
                dtype=torch.float32,
            ),
            "rollout_index": torch.tensor(
                [float(outcome.get("rollout_index", -1.0)) for outcome in outcomes],
                dtype=torch.float32,
            ),
            "reset_state_id": torch.tensor(
                [float(outcome.get("reset_state_id", -1.0)) for outcome in outcomes],
                dtype=torch.float32,
            ),
            "collision_count": torch.tensor(
                [
                    float(outcome.get("collision_count", 0.0))
                    for outcome in outcomes
                ],
                dtype=torch.float32,
            ),
            "final_distance_cm": torch.tensor(
                [
                    float(outcome.get("final_distance_cm", 0.0))
                    for outcome in outcomes
                ],
                dtype=torch.float32,
            ),
        }

    @property
    def pending_action_tokens(self) -> dict[str, str | None]:
        return {assignment_id: event.token for assignment_id, event in self._pending_observations.items()}

    def _expect_observation(self, assignment_id: str) -> GatewayEvent:
        event = self.gateway.wait_event(assignment_id, timeout=self.timeout)
        if event.kind != "observation":
            raise RuntimeError(f"assignment {assignment_id} ended before first observation")
        return event

    def _observation_batch(self) -> dict[str, Any]:
        if self._rlinf_mode:
            return self._rlinf_observation_batch()
        return {
            "observations": list(self._last_observations),
            "assignment_ids": list(self.assignment_ids),
        }

    def _rlinf_observation_batch(self) -> dict[str, Any]:
        import torch
        from enactive.runtime.simulator.ue import UEAdapter

        if self._ue_adapters is None:
            self._ue_adapters = [UEAdapter(debug_dir_fallback=Path(".")) for _ in self.assignment_ids]
        parsed = [
            adapter.parse_request({"observation": observation})
            for adapter, observation in zip(self._ue_adapters, self._last_observations, strict=True)
        ]
        return {
            "main_images": torch.stack([torch.as_tensor(observation.rgb) for observation in parsed]),
            "states": torch.stack([torch.as_tensor(observation.state_xyzyaw) for observation in parsed]),
            "task_descriptions": [observation.instruction for observation in parsed],
            "assignment_ids": list(self.assignment_ids),
            "action_slot_active": torch.as_tensor(
                [
                    assignment_id in self._pending_observations
                    and assignment_id not in self._completed_outcomes
                    for assignment_id in self.assignment_ids
                ]
            ),
        }

    def _video_observation_batches(
        self,
        rgb_frame_lists: list[list[Any]],
        *,
        leading_observations: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        if not self._rlinf_mode:
            return []
        observations = []
        if leading_observations:
            previous = self._last_observations
            try:
                self._last_observations = [dict(observation) for observation in leading_observations]
                observations.append(self._observation_batch())
            finally:
                self._last_observations = previous
        if not any(rgb_frame_lists):
            return observations
        max_frames = max(len(frames) for frames in rgb_frame_lists)
        if max_frames <= 0:
            return observations
        for frame_index in range(max_frames):
            frame_observations = []
            for base_observation, frames in zip(self._last_observations, rgb_frame_lists, strict=True):
                observation = dict(base_observation)
                if frames:
                    frame = frames[min(frame_index, len(frames) - 1)]
                    if isinstance(frame, dict):
                        observation.update(frame)
                    else:
                        observation["image"] = frame
                frame_observations.append(observation)
            previous = self._last_observations
            try:
                self._last_observations = frame_observations
                observations.append(self._observation_batch())
            finally:
                self._last_observations = previous
        return observations


