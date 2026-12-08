"""Scene-aware online RL scheduling helpers."""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class GroupPlan:
    group_key: str
    group_id: int
    task: dict[str, Any]
    task_id: str
    reset_state_id: int
    scene_key: str
    rollout_indices: tuple[int, ...]
    policy_version: int
    update_id: int


@dataclass(frozen=True)
class RolloutPlan:
    group_key: str
    group_id: int
    group_rollout_index: int
    task: dict[str, Any]
    task_id: str
    reset_state_id: int
    scene_key: str
    policy_version: int
    update_id: int


@dataclass(frozen=True)
class AssignmentPlan:
    assignment_id: str
    group_key: str
    group_id: int
    group_rollout_index: int
    task_id: str
    reset_state_id: int
    scene_key: str


def scene_key(task: dict[str, Any]) -> str:
    canonical = str(task.get("scene_ref", "")).strip()
    if canonical:
        return canonical
    return "|".join(
        [
            str(task.get("scene_id", "")),
            str(task.get("map", "")),
            str(task.get("lcc_scene_dir", "")),
        ]
    )


class ResetStateSceneIndex:
    """Index backend reset states by scene while preserving table ids."""

    def __init__(self, reset_state_table: list[dict[str, Any]]) -> None:
        if not reset_state_table:
            raise ValueError("reset_state_table must not be empty")
        self._tasks = [dict(task) for task in reset_state_table]
        self._ids_by_scene: dict[str, list[int]] = defaultdict(list)
        for reset_state_id, task in enumerate(self._tasks):
            key = scene_key(task)
            if not str(task.get("task_id", "")).strip():
                raise ValueError("each reset state requires task_id")
            self._ids_by_scene[key].append(reset_state_id)
        self.scene_keys = tuple(sorted(self._ids_by_scene))

    def task(self, reset_state_id: int) -> dict[str, Any]:
        return dict(self._tasks[int(reset_state_id)])

    def scene_for_reset_state(self, reset_state_id: int) -> str:
        return scene_key(self._tasks[int(reset_state_id)])

    def reset_state_ids_for_scene(self, key: str) -> tuple[int, ...]:
        return tuple(self._ids_by_scene[str(key)])

    def __len__(self) -> int:
        return len(self._tasks)


class SceneBalancedSampler:
    """Choose reset states with scene-balanced round-robin semantics."""

    def __init__(
        self,
        index: ResetStateSceneIndex,
        *,
        ordered: bool,
        seed: int,
        specific_reset_id: int | None = None,
    ) -> None:
        self.index = index
        self.ordered = bool(ordered)
        self.specific_reset_id = specific_reset_id
        self._random = random.Random(seed)
        self._scene_cursor = 0
        self._ids_by_scene = {
            key: list(index.reset_state_ids_for_scene(key))
            for key in index.scene_keys
        }
        self._cursor_by_scene = {key: 0 for key in index.scene_keys}
        if not self.ordered:
            for key in index.scene_keys:
                ids = self._ids_by_scene[key]
                self._random.shuffle(ids)
                self._cursor_by_scene[key] = 0

    def next_grpo_group(
        self,
        *,
        update_id: int,
        policy_version: int,
        group_id: int,
        group_size: int,
        preferred_scene_key: str | None = None,
    ) -> GroupPlan:
        reset_state_id = self._reset_state_id_for_sequence(
            int(group_id),
            preferred_scene_key,
        )
        task = self.index.task(reset_state_id)
        key = scene_key(task)
        task_id = str(task["task_id"])
        group_key = self.group_key(
            policy_version=policy_version,
            update_id=update_id,
            task_id=task_id,
            reset_state_id=reset_state_id,
            scene_key=key,
            group_id=group_id,
        )
        return GroupPlan(
            group_key=group_key,
            group_id=int(group_id),
            task=task,
            task_id=task_id,
            reset_state_id=reset_state_id,
            scene_key=key,
            rollout_indices=tuple(range(int(group_size))),
            policy_version=int(policy_version),
            update_id=int(update_id),
        )

    def next_ppo_rollout(
        self,
        *,
        update_id: int,
        policy_version: int,
        rollout_id: int,
        preferred_scene_key: str | None = None,
    ) -> RolloutPlan:
        reset_state_id = self._reset_state_id_for_sequence(
            int(rollout_id),
            preferred_scene_key,
        )
        task = self.index.task(reset_state_id)
        key = scene_key(task)
        task_id = str(task["task_id"])
        group_key = self.group_key(
            policy_version=policy_version,
            update_id=update_id,
            task_id=task_id,
            reset_state_id=reset_state_id,
            scene_key=key,
            group_id=rollout_id,
        )
        return RolloutPlan(
            group_key=group_key,
            group_id=int(rollout_id),
            group_rollout_index=0,
            task=task,
            task_id=task_id,
            reset_state_id=reset_state_id,
            scene_key=key,
            policy_version=int(policy_version),
            update_id=int(update_id),
        )

    @staticmethod
    def group_key(
        *,
        policy_version: int,
        update_id: int,
        task_id: str,
        reset_state_id: int,
        scene_key: str,
        group_id: int,
    ) -> str:
        return (
            f"pv{int(policy_version)}:"
            f"u{int(update_id)}:"
            f"g{int(group_id)}:"
            f"rs{int(reset_state_id)}:"
            f"{scene_key}:"
            f"{task_id}"
        )

    def _next_reset_state_id(self, preferred_scene_key: str | None) -> int:
        if self.specific_reset_id is not None:
            return int(self.specific_reset_id)
        if preferred_scene_key:
            return self._next_reset_state_id_in_scene(str(preferred_scene_key))
        if not self.index.scene_keys:
            raise ValueError("no scenes available")
        key = self.index.scene_keys[self._scene_cursor % len(self.index.scene_keys)]
        self._scene_cursor += 1
        return self._next_reset_state_id_in_scene(key)

    def _next_reset_state_id_in_scene(self, key: str) -> int:
        reset_state_ids = list(self._ids_by_scene[str(key)])
        if not reset_state_ids:
            raise ValueError(f"no reset state exists for scene_key={key}")
        cursor = self._cursor_by_scene[key]
        reset_state_id = reset_state_ids[cursor % len(reset_state_ids)]
        self._cursor_by_scene[key] = cursor + 1
        return reset_state_id

    def _reset_state_id_for_sequence(
        self,
        sequence_id: int,
        preferred_scene_key: str | None,
    ) -> int:
        if self.specific_reset_id is not None:
            return int(self.specific_reset_id)
        if preferred_scene_key:
            reset_state_ids = self._ids_by_scene[str(preferred_scene_key)]
            if not reset_state_ids:
                raise ValueError(f"no reset state exists for scene_key={preferred_scene_key}")
            return reset_state_ids[int(sequence_id) % len(reset_state_ids)]
        if not self.index.scene_keys:
            raise ValueError("no scenes available")
        sequence = max(0, int(sequence_id))
        scene_count = len(self.index.scene_keys)
        scene_key = self.index.scene_keys[sequence % scene_count]
        scene_round = sequence // scene_count
        reset_state_ids = self._ids_by_scene[scene_key]
        return reset_state_ids[scene_round % len(reset_state_ids)]


class UpdateAdmissionController:
    """Track per-update rollout/group admission without crossing policy updates."""

    def __init__(
        self,
        *,
        algorithm: str,
        target_groups: int,
        group_size: int,
        target_rollouts: int,
    ) -> None:
        self.algorithm = str(algorithm).lower()
        self.target_groups = int(target_groups)
        self.group_size = int(group_size)
        self.target_rollouts = int(target_rollouts)
        self._admitted_groups: set[str] = set()
        self._completed_groups: set[str] = set()
        self._admitted_rollouts = 0
        self._completed_rollouts = 0
        if self.algorithm == "grpo" and self.target_groups <= 0:
            raise ValueError("GRPO target_groups must be positive")
        if self.target_rollouts <= 0:
            raise ValueError("target_rollouts must be positive")

    def can_admit_group(self) -> bool:
        if self.algorithm != "grpo":
            return False
        return len(self._admitted_groups) < self.target_groups

    def admit_group(self, group_key: str) -> None:
        if not self.can_admit_group():
            raise ValueError("GRPO update admission budget is exhausted")
        self._admitted_groups.add(str(group_key))

    def is_group_admitted(self, group_key: str) -> bool:
        return str(group_key) in self._admitted_groups

    def mark_group_completed(self, group_key: str) -> None:
        key = str(group_key)
        if key not in self._admitted_groups:
            raise ValueError(f"group was not admitted: {key}")
        self._completed_groups.add(key)

    def can_admit_rollout(self) -> bool:
        return self._admitted_rollouts < self.target_rollouts

    def can_admit_rollouts(self, count: int) -> bool:
        return int(count) <= self.remaining_rollout_admissions

    def admit_rollout(self) -> None:
        if not self.can_admit_rollout():
            raise ValueError("rollout admission budget is exhausted")
        self._admitted_rollouts += 1

    def admit_rollouts(self, count: int) -> None:
        count = int(count)
        if count < 0:
            raise ValueError("rollout admission count must be non-negative")
        if count > self.remaining_rollout_admissions:
            raise ValueError("rollout admission budget is exhausted")
        self._admitted_rollouts += count

    def mark_rollout_completed(self) -> None:
        self.mark_rollouts_completed(1)

    def mark_rollouts_completed(self, count: int) -> None:
        count = int(count)
        if count < 0:
            raise ValueError("completed rollout count must be non-negative")
        self._completed_rollouts += count
        if self._completed_rollouts > self.target_rollouts:
            raise ValueError("completed rollout count exceeds update target")

    def reset(self) -> None:
        self._admitted_groups.clear()
        self._completed_groups.clear()
        self._admitted_rollouts = 0
        self._completed_rollouts = 0

    @property
    def admitted_rollouts(self) -> int:
        return self._admitted_rollouts

    @property
    def completed_rollouts(self) -> int:
        return self._completed_rollouts

    @property
    def remaining_rollout_admissions(self) -> int:
        return max(0, self.target_rollouts - self._admitted_rollouts)

    def rollout_update_complete(self) -> bool:
        return self._completed_rollouts >= self.target_rollouts


class GroupIntegrityValidator:
    """Validate that GRPO groups are contiguous and metadata-consistent."""

    GROUP_FIELDS = ("group_key", "task_id", "reset_state_id", "scene_key")

    @classmethod
    def validate_assignment_plans(
        cls,
        plans: list[AssignmentPlan],
        *,
        group_size: int,
    ) -> None:
        size = int(group_size)
        if size <= 1:
            return
        if len(plans) % size:
            raise ValueError(
                f"assignment plan count {len(plans)} is not divisible by group_size={size}"
            )
        for group_offset in range(0, len(plans), size):
            group = plans[group_offset : group_offset + size]
            for field_name in cls.GROUP_FIELDS:
                values = [getattr(plan, field_name) for plan in group]
                if len(set(values)) != 1:
                    raise ValueError(
                        "GRPO group metadata mismatch: "
                        f"group_offset={group_offset // size} field={field_name} values={values}"
                    )

    @classmethod
    def validate_assignment_dicts(
        cls,
        assignments: list[dict[str, Any]],
        *,
        group_size: int,
    ) -> None:
        plans = [
            AssignmentPlan(
                assignment_id=str(assignment.get("assignment_id", "")),
                group_key=str(assignment.get("group_key", "")),
                group_id=int(assignment.get("group_id", 0)),
                group_rollout_index=int(assignment.get("group_rollout_index", 0)),
                task_id=str(assignment.get("task_id", "")),
                reset_state_id=int(assignment.get("reset_state_id", -1)),
                scene_key=str(assignment.get("scene_key", "")),
            )
            for assignment in assignments
        ]
        cls.validate_assignment_plans(plans, group_size=group_size)
