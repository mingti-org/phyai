"""Worker lifecycle, rollout update, and slot/assignment dispatch mixin for UEEnv."""

from __future__ import annotations

import logging
import random
import uuid
from typing import Any

from enactive.training.rl.common.scheduling import (
    SceneBalancedSampler,
)
from enactive.runtime.simulator.remote.http import post_worker_control
from enactive.runtime.simulator.remote.ue.navbench_contract import to_navbench_assignment
from enactive.runtime.simulator.remote.ue.worker_client import (
    build_start_payload,
    build_supervisor_payload,
    dispatch_assignment_batches,
    wait_for_workers_ready,
)
from enactive.core.common.artifacts import safe_path_part as _safe_path_part
from enactive.training.rl.env_workers.ue_support import (
    _LogicalSlot,
    _SampleUnit,
    _dispatch_assignment,
    _scene_key,
)

logger = logging.getLogger(__name__)



class _UEDispatchMixin:
    def _audit_record(self, event: str, **payload: Any) -> None:
        audit_logger = getattr(self, "audit_logger", None)
        if audit_logger is None:
            return
        try:
            audit_logger.record(event, **payload)
        except Exception:
            logger.exception("failed to write UE RL audit event %s", event)

    def _post_worker_debug_status(self, phase: str, message: str = "") -> None:
        if not self.workers:
            return
        global_step = int(self._assignment_generation)
        payload = {
            "phase": str(phase),
            "message": str(message),
            "global_step": global_step,
        }
        if self._active_batch_id:
            payload["batch_id"] = self._active_batch_id
        scenes = sorted(
            {
                str(assignment.get("scene_key", ""))
                for assignment in getattr(self, "assignments", [])
                if str(assignment.get("scene_key", "")).strip()
            }
        )
        if len(scenes) == 1:
            payload["scene"] = scenes[0]
        status_key = (
            str(payload.get("phase", "")),
            str(payload.get("message", "")),
            str(payload.get("scene", "")),
            str(payload.get("batch_id", "")),
            global_step,
        )
        if status_key == self._last_worker_debug_status:
            return
        self._last_worker_debug_status = status_key
        for worker in self.workers:
            worker_url = str(worker.get("url", "")).strip()
            if not worker_url:
                continue
            try:
                post_worker_control(worker_url, "debug_status", payload, timeout=2.0)
            except Exception:
                logger.debug(
                    "failed to post UE debug status phase=%s worker=%s",
                    phase,
                    worker_url,
                    exc_info=True,
                )

    def post_runtime_status(self, phase: str, message: str = "") -> None:
        """Expose UE worker dashboard updates through the generic env hook."""
        self._post_worker_debug_status(phase, message)

    def _start_workers(self) -> None:
        for worker in self.workers:
            worker_url = str(worker.get("url", "")).strip()
            if not worker_url:
                continue
            post_worker_control(
                worker_url, "start",
                build_start_payload(worker, gateway_url=self.gateway_url, model_max_chunks=self.model_max_chunks),
            )

    def _start_worker_services(self) -> None:
        supervisor_url = str(self.worker_supervisor.get("url", "")).strip()
        if not supervisor_url or not bool(self.worker_supervisor.get("start_services", False)):
            return
        post_worker_control(
            supervisor_url, "start_services", build_supervisor_payload(self.workers, self.worker_supervisor),
        )
        wait_for_workers_ready(
            [
                str(worker.get("url", "")).strip()
                for worker in self.workers
                if str(worker.get("url", "")).strip()
            ],
            timeout=float(self.worker_supervisor.get("service_ready_timeout", 60.0)),
        )

    def _wait_for_ue_workers_ready(self) -> None:
        if not self.worker_supervisor:
            return
        wait_for_workers_ready(
            [
                str(worker.get("url", "")).strip()
                for worker in self.workers
                if str(worker.get("url", "")).strip()
            ],
            timeout=float(self.worker_supervisor.get("ue_ready_timeout", 180.0)),
            poll_interval=float(self.worker_supervisor.get("ready_poll_interval", 1.0)),
            require_ue_ready=True,
        )

    def _stop_workers(self) -> None:
        for worker_url in sorted(
            {
                str(worker.get("url", "")).strip()
                for worker in self.workers
                if str(worker.get("url", "")).strip()
            }
        ):
            post_worker_control(worker_url, "stop")

    def _stop_worker_services(self) -> None:
        supervisor_url = str(self.worker_supervisor.get("url", "")).strip()
        if not supervisor_url or not bool(self.worker_supervisor.get("stop_services_on_close", False)):
            return
        post_worker_control(
            supervisor_url, "stop_services", build_supervisor_payload(self.workers, self.worker_supervisor),
        )

    def close(self) -> None:
        if self.workers:
            self._post_worker_debug_status("env_stop_start", "closing env workers")
            if self.worker_supervisor and bool(
                self.worker_supervisor.get("stop_services_on_close", False)
            ):
                self._stop_worker_services()
            else:
                self._stop_workers()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None

    def update_reset_state_ids(self) -> None:
        """Advance the reset-state table window for the next RLinf rollout."""
        self._reset_state_ids_by_group.clear()

    def begin_rollout_update(self) -> dict[str, Any] | None:
        """Prepare fresh auto-reset assignments at an RLinf update boundary.

        RLinf's auto-reset env worker keeps `last_obs_list` across updates and
        only calls env.reset() during worker initialization. UE limits
        auto-reset refill to the current on-policy rollout window, so a new
        update needs an explicit Enactive-owned boundary hook once the previous
        window has fully completed.
        """
        if not self.auto_reset or not self._has_reset:
            return None
        if self._pending_observations:
            return None
        if not self.assignment_ids:
            return None
        if not all(
            assignment_id in self._completed_outcomes
            for assignment_id in self.assignment_ids
        ):
            return None

        slot_indices = list(range(len(self.assignment_ids)))
        next_generation = self._next_refill_generation(slot_indices)
        self._rollout_window_generation_start = next_generation
        self._post_worker_debug_status(
            "rollout_window_start",
            f"starting update window generation {next_generation}",
        )
        self._audit_record(
            "rollout_window_started",
            reset_generation=next_generation,
            previous_assignment_ids=list(self.assignment_ids),
            slot_indices=slot_indices,
        )
        self._restart_workers_for_rollout_update()
        self._start_rollout_update_admission(initial_admitted=0)
        self._reset_slots(slot_indices)
        self._episode_metric_outcomes = []
        self._episode_metric_outcome_ids = set()
        self._fixed_window_padding_logged = False
        self._rlinf_step_index = 0
        return self._observation_batch()

    def _restart_workers_for_rollout_update(self) -> None:
        if not self.workers:
            return
        self._post_worker_debug_status(
            "rollout_window_restart_workers",
            "restarting workers for new on-policy update",
        )
        self._stop_workers()
        self._active_scene_by_worker_url.clear()
        self._active_batch_id_by_worker_url.clear()
        self._start_workers()
        self._wait_for_ue_workers_ready()
        self._post_worker_debug_status(
            "rollout_window_workers_ready",
            "workers ready for new rollout window",
        )

    def _next_assignments(self) -> list[dict[str, Any]]:
        generation = self._assignment_generation
        self._assignment_generation += 1
        sample_units = self._build_sample_units_for_slots(
            list(range(len(self.logical_slots))),
            generation=generation,
        )
        slots = self._plan_slots_for_units(sample_units)
        return [
            self._assignment_payload(
                logical_slot=logical_slot,
                sample_unit=sample_unit,
                generation=generation,
            )
            for sample_unit, logical_slot in zip(sample_units, slots, strict=True)
        ]

    def _build_sample_units_for_slots(
        self,
        slot_indices: list[int],
        *,
        generation: int,
        preferred_scene_by_slot: dict[int, str | None] | None = None,
    ) -> list[_SampleUnit]:
        if not slot_indices:
            return []
        preferred_scene_by_slot = preferred_scene_by_slot or {}
        if self.algorithm_group_size <= 1:
            return [
                self._allocate_sample_unit(
                    generation=generation,
                    preferred_scene_key=preferred_scene_by_slot.get(int(slot_index)),
                )
                for slot_index in slot_indices
            ]
        if len(slot_indices) % self.group_size:
            raise ValueError(
                f"GRPO refill slot count {len(slot_indices)} must be divisible by "
                f"env group_size={self.group_size}"
            )
        sample_units: list[_SampleUnit] = []
        for offset in range(0, len(slot_indices), self.group_size):
            group_slots = slot_indices[offset : offset + self.group_size]
            preferred_scenes = {
                preferred_scene_by_slot.get(int(slot_index))
                for slot_index in group_slots
                if preferred_scene_by_slot.get(int(slot_index))
            }
            if len(preferred_scenes) > 1:
                raise ValueError(
                    "GRPO refill group cannot span multiple active scenes: "
                    f"slot_indices={group_slots} scene_keys={sorted(preferred_scenes)}"
                )
            preferred_scene_key = next(iter(preferred_scenes), None)
            for _slot_index in group_slots:
                sample_units.append(
                    self._allocate_sample_unit(
                        generation=generation,
                        preferred_scene_key=preferred_scene_key,
                    )
                )
        return sample_units

    def _allocate_sample_unit(
        self,
        *,
        generation: int,
        preferred_scene_key: str | None = None,
    ) -> _SampleUnit:
        local_sample = int(self._next_sample_ordinal)
        self._next_sample_ordinal += 1
        group_ordinal = local_sample // max(1, self.algorithm_group_size)
        group_id = group_ordinal * self.total_num_processes + self.seed
        group_rollout_index = local_sample % max(1, self.algorithm_group_size)
        return self._build_sample_unit_for_group(
            group_id=group_id,
            group_rollout_index=group_rollout_index,
            generation=generation,
            preferred_scene_key=preferred_scene_key,
        )

    def _build_sample_unit_for_group(
        self,
        *,
        group_id: int,
        group_rollout_index: int,
        generation: int,
        preferred_scene_key: str | None = None,
    ) -> _SampleUnit:
        group_rollout_index = int(group_rollout_index)
        sample_index = int(group_id) * max(1, self.algorithm_group_size) + group_rollout_index
        reset_state_id = self._reset_state_id_for_group(
            group_id,
            preferred_scene_key=preferred_scene_key,
        )
        task = self.reset_state_table[reset_state_id]
        scene_key = _scene_key(task)
        group_key = self._group_key_for_group(
            group_id=group_id,
            task=task,
            reset_state_id=reset_state_id,
            scene_key=scene_key,
        )
        return _SampleUnit(
            sample_index=sample_index,
            group_id=group_id,
            group_rollout_index=group_rollout_index,
            reset_state_id=reset_state_id,
            task=task,
            scene_key=scene_key,
            group_key=group_key,
        )

    def _plan_slots_for_units(self, sample_units: list[_SampleUnit]) -> list[_LogicalSlot]:
        available_by_worker: dict[int, list[_LogicalSlot]] = {}
        worker_scene: dict[int, str] = {}
        for slot in self.logical_slots:
            available_by_worker.setdefault(slot.physical_worker_index, []).append(slot)
        planned: list[_LogicalSlot] = []
        for unit in sample_units:
            selected_worker_index = None
            for worker_index, slots in available_by_worker.items():
                if slots and worker_scene.get(worker_index) == unit.scene_key:
                    selected_worker_index = worker_index
                    break
            if selected_worker_index is None:
                for worker_index, slots in available_by_worker.items():
                    if slots and worker_index not in worker_scene:
                        worker_scene[worker_index] = unit.scene_key
                        selected_worker_index = worker_index
                        break
            if selected_worker_index is None:
                raise ValueError(
                    "not enough same-scene logical slots for UE dispatch; "
                    f"scene_key={unit.scene_key}"
                )
            planned.append(available_by_worker[selected_worker_index].pop(0))
        return planned

    def _reset_state_id_for_group(
        self,
        group_id: int,
        *,
        preferred_scene_key: str | None = None,
    ) -> int:
        if group_id not in self._reset_state_ids_by_group:
            self._reset_state_ids_by_group[group_id] = self._sample_reset_state_id(
                group_id,
                preferred_scene_key=preferred_scene_key,
            )
        return self._reset_state_ids_by_group[group_id]

    def _sample_reset_state_id(
        self,
        group_id: int,
        *,
        preferred_scene_key: str | None = None,
    ) -> int:
        if self.specific_reset_id is not None:
            return self.specific_reset_id
        if self._scene_sampler is not None:
            plan = self._scene_sampler.next_grpo_group(
                update_id=self._assignment_generation,
                policy_version=self.policy_version,
                group_id=group_id,
                group_size=max(1, self.algorithm_group_size),
                preferred_scene_key=preferred_scene_key,
            )
            self._group_keys_by_group[group_id] = plan.group_key
            return plan.reset_state_id
        if self.is_eval or self.use_ordered_reset_state_ids:
            return int(group_id) % len(self.reset_state_table)
        generator = random.Random(self.reset_state_seed + int(group_id) * 1_000_003)
        return generator.randrange(len(self.reset_state_table))

    def _group_key_for_group(
        self,
        *,
        group_id: int,
        task: dict[str, Any],
        reset_state_id: int,
        scene_key: str,
    ) -> str:
        existing = self._group_keys_by_group.get(group_id)
        if existing:
            return existing
        group_key = SceneBalancedSampler.group_key(
            policy_version=self.policy_version,
            update_id=self._assignment_generation,
            task_id=str(task["task_id"]),
            reset_state_id=reset_state_id,
            scene_key=scene_key,
            group_id=group_id,
        )
        self._group_keys_by_group[group_id] = group_key
        return group_key

    def _parse_specific_reset_id(self, value: Any) -> int | None:
        if value is None or str(value).strip() == "":
            return None
        reset_state_id = int(value)
        if not 0 <= reset_state_id < len(self.reset_state_table):
            raise ValueError(
                "specific_reset_id must be a valid integer index into "
                "the UE reset_state_table"
            )
        return reset_state_id

    def _assignment_payload(
        self,
        *,
        logical_slot: _LogicalSlot,
        sample_unit: _SampleUnit,
        generation: int,
    ) -> dict[str, Any]:
        worker = logical_slot.worker
        env_id = logical_slot.env_id
        worker_url = logical_slot.worker_url
        task = sample_unit.task
        sample_index = sample_unit.sample_index
        group_id = sample_unit.group_id
        group_rollout_index = sample_unit.group_rollout_index
        reset_state_id = sample_unit.reset_state_id
        group_key = sample_unit.group_key
        task_id = _safe_path_part(str(task["task_id"]))
        artifact_id = uuid.uuid4().hex[:8]
        assignment_id = f"{task_id}-{artifact_id}"
        run_metadata = dict(self.run_metadata)
        run_metadata.setdefault("config_name", "unknown_config")
        run_metadata.setdefault("run_stamp", "unknown_run")
        run_metadata["rollout_index"] = sample_index
        run_metadata["reset_generation"] = generation
        run_metadata["group_id"] = group_id
        run_metadata["group_key"] = group_key
        run_metadata["group_rollout_index"] = group_rollout_index
        run_metadata["reset_state_id"] = reset_state_id
        run_metadata["worker_id"] = env_id
        run_metadata["physical_worker_id"] = str(worker.get("env_id", "")).strip()
        run_metadata["physical_worker_index"] = logical_slot.physical_worker_index
        run_metadata["worker_url"] = worker_url
        run_metadata["slot_index"] = logical_slot.slot_index
        run_metadata["scene_key"] = sample_unit.scene_key
        run_metadata["task_id"] = str(task["task_id"])
        run_metadata["artifact_id"] = artifact_id
        config_name = _safe_path_part(str(run_metadata["config_name"]))
        run_stamp = _safe_path_part(str(run_metadata["run_stamp"]))
        artifact_root = "/".join(
            [
                "outputs",
                self.task_type or "ue",
                "enactive",
                config_name,
                run_stamp,
                task_id,
                f"worker_{logical_slot.physical_worker_index:02d}",
                f"slot_{logical_slot.slot_index:02d}-{artifact_id}",
            ]
        )
        assignment = to_navbench_assignment(
            task,
            assignment_id=assignment_id,
            env_id=env_id,
            gateway_url=self.gateway_url,
            follower=self.follower,
            max_episode_steps=self.max_episode_steps,
            chunk_execute_horizon=self.chunk_execute_horizon,
            timeout_sec=self.timeout,
            seed=self._random.randrange(2**31),
            policy_version=self.policy_version,
            group_id=group_id,
            group_rollout_index=group_rollout_index,
            reset_state_id=reset_state_id,
            rollout_index=sample_index,
            reset_generation=generation,
            slot_index=logical_slot.slot_index,
            auto_reset=bool(self.auto_reset),
            run_metadata=run_metadata,
            worker_obs_cfg=self.worker_obs_cfg,
            artifact_root=artifact_root,
        )
        # Scheduler-only routing fields are stripped before the public wire.
        assignment["worker_url"] = worker_url
        assignment["scene_key"] = sample_unit.scene_key
        self._audit_record(
            "assignment_created",
            assignment_id=assignment_id,
            task_id=str(task["task_id"]),
            scene_key=sample_unit.scene_key,
            group_id=group_id,
            group_key=group_key,
            group_rollout_index=group_rollout_index,
            reset_state_id=reset_state_id,
            rollout_index=sample_index,
            reset_generation=generation,
            physical_worker_id=run_metadata.get("physical_worker_id"),
            worker_id=env_id,
            worker_url=worker_url,
            slot_index=logical_slot.slot_index,
            auto_reset=bool(self.auto_reset),
            model_max_chunks=self.model_max_chunks,
            chunk_execute_horizon=self.chunk_execute_horizon,
            artifact_root=artifact_root,
        )
        return assignment

    def _dispatch_assignments(self, payload: dict[str, Any]) -> list[object]:
        self._validate_worker_batches(list(payload["assignments"]))
        self._remember_worker_scenes(list(payload["assignments"]))
        self._remember_worker_batch_ids(
            list(payload["assignments"]),
            batch_id=str(payload["batch_id"]),
        )
        self._audit_record(
            "assignment_batch_dispatched",
            batch_id=str(payload["batch_id"]),
            assignment_count=len(list(payload["assignments"])),
            assignment_ids=[
                str(assignment.get("assignment_id", ""))
                for assignment in payload["assignments"]
            ],
            worker_urls=sorted(
                {
                    str(assignment.get("worker_url", ""))
                    for assignment in payload["assignments"]
                }
            ),
        )
        return dispatch_assignment_batches(
            [_dispatch_assignment(item) for item in payload["assignments"]],
            batch_id=str(payload["batch_id"]),
        )

    def _validate_worker_batches(self, assignments: list[dict[str, Any]]) -> None:
        scenes_by_worker: dict[str, set[str]] = {}
        for assignment in assignments:
            scenes_by_worker.setdefault(str(assignment["worker_url"]), set()).add(
                str(assignment["scene_key"])
            )
        mixed = {
            worker_url: scenes
            for worker_url, scenes in scenes_by_worker.items()
            if len(scenes) != 1
        }
        if mixed:
            raise ValueError(f"UE worker batch cannot mix scenes: {mixed}")

    def _remember_worker_scenes(self, assignments: list[dict[str, Any]]) -> None:
        for assignment in assignments:
            self._active_scene_by_worker_url[str(assignment["worker_url"])] = str(
                assignment["scene_key"]
            )

    def _remember_worker_batch_ids(
        self,
        assignments: list[dict[str, Any]],
        *,
        batch_id: str,
    ) -> None:
        batch_id = str(batch_id).strip()
        if not batch_id:
            return
        for assignment in assignments:
            self._active_batch_id_by_worker_url[str(assignment["worker_url"])] = batch_id

    def _worker_batch_id(self, assignments: list[dict[str, Any]]) -> str:
        return ",".join(str(assignment.get("assignment_id", "")) for assignment in assignments)

