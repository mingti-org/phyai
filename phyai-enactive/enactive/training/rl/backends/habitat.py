"""Habitat backend for Enactive online RL."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from enactive.training.rl.backends.base import EnvBuildContext, EnvConfigPair, build_video_cfg
from enactive.training.rl.common.source_config import (
    reject_retired_fields,
    resolve_rollout_epoch,
    source_mapping,
    validate_video_fields,
    validate_worker_fields,
)
from enactive.training.rl.common.stop_gate import resolve_stop_gate_mode
from enactive.training.rl.common.task_selection import slice_task_table
from enactive.runtime.simulator.remote.http import check_worker_health, post_worker_control, worker_status_endpoints
from enactive.runtime.simulator.remote.habitat.worker_client import wait_for_habitat_workers_ready


def _validate_source(config: dict[str, Any], env: dict[str, Any]) -> dict[str, Any]:
    reject_retired_fields(env, "env", {
        "eval_max_steps_per_rollout_epoch": "Use env.eval.max_steps_per_rollout_epoch.",
        **{key: f"Use env.habitat.{key}." for key in ("outcome_log_scope", "outcome_log_detail", "outcome_log_shard_by_rank")},
    })
    source_mapping(env, "env", keys="""
        backend habitat auto_reset max_steps_per_rollout_epoch max_episode_steps use_ordered_reset_state_ids
        specific_reset_id stop_gate no_progress_truncation video_cfg eval_video_cfg eval
    """.split())
    validate_video_fields(env)
    source_mapping(env.get("eval", {}), "env.eval", keys=("max_steps_per_rollout_epoch",))
    source_mapping(env.get("no_progress_truncation", {}), "env.no_progress_truncation",
                   keys=("enabled", "min_steps", "patience_chunks", "min_delta_m"))
    stop_gate = source_mapping(env.get("stop_gate", {}), "env.stop_gate")
    reject_retired_fields(stop_gate, "env.stop_gate", {
        "action_execute_horizon": "Set env.habitat.chunk_execute_horizon for both execution and STOP gating.",
        "fallback_action": "The Habitat worker uses the simulator's FORWARD action when no previous path is available.",
    })
    source_mapping(stop_gate, "env.stop_gate", keys="""
        mode min_step confirm_steps max_endpoint_dist_m progress_stop_gate progress_force_stop
        progress_force_max_endpoint_dist_m progress_force_small_movement_steps progress_force_stagnation_steps
        require_near_goal near_goal_distance_m
    """.split())
    resolve_stop_gate_mode(stop_gate.get("mode", "raw"))
    habitat = source_mapping(env.get("habitat", {}), "env.habitat")
    reject_retired_fields(habitat, "env.habitat", {
        "num_envs": "Capacity comes from workers[].slots_per_worker in remote mode and env placement in local mode.",
        "num_episodes": "Use episode_pool_size for enumeration and task_limit for selection.",
        "habitat_root": "Use env.habitat.root.",
        "habitat_config": "Use env.habitat.config_path.",
        "client": "Move client settings into env.habitat and use env.video_cfg or env.eval_video_cfg for recording.",
        "workers": "Use top-level workers.",
        "policy_version": "The runtime owns policy versions.",
        "task_type": "The Habitat worker assigns the task type.",
        "run_metadata": "Use training.experiment_name and training.output_dir. Run identity is generated.",
        "save_video": "Use env.video_cfg.save_video or env.eval_video_cfg.save_video.",
        "video_fps": "Use env.video_cfg.fps or env.eval_video_cfg.fps.",
        "video_base_dir": "Use training.output_dir to choose the output root.",
        "init_look_down_steps": "Use validation.canary.init_look_down_steps for the closed-loop canary.",
        "exclude_task_ids": "Use env.habitat.exclude_episode_ids for task or episode IDs.",
        "exclude_task_ids_path": "Use env.habitat.exclude_episode_ids_path for task or episode IDs.",
    })
    source_mapping(habitat, "env.habitat", keys="""
        mode chunk_execute_horizon episode_pool_size task_limit task_offset shuffle_tasks task_seed
        exclude_episode_ids exclude_episode_ids_path tasks root config_path eval_split success_distance max_act_calls
        timeout camera_height sim_gpu worker_supervisor outcome_log_path outcome_log_layout outcome_log_scope
        outcome_log_detail outcome_log_shard_by_rank
    """.split())
    mode = _mode(habitat)
    if mode == "local" and ("workers" in config or "worker_supervisor" in habitat or "timeout" in habitat):
        raise ValueError("workers, env.habitat.worker_supervisor and env.habitat.timeout require remote Habitat")
    source_mapping(habitat.get("worker_supervisor", {}), "env.habitat.worker_supervisor", keys="""
        url start_services stop_services_on_close service_ready_timeout worker_ready_timeout ready_poll_interval
        service_host launcher log_dir
    """.split())
    if "tasks" in habitat:
        if not isinstance(habitat["tasks"], list):
            raise ValueError("env.habitat.tasks must be a list of episode records")
        for index, task in enumerate(habitat["tasks"]):
            source_mapping(task, f"env.habitat.tasks[{index}]")
    for key, minimum in (("task_offset", 0), ("task_limit", 1), ("episode_pool_size", 1)):
        if key in habitat and (type(habitat[key]) is not int or habitat[key] < minimum):
            raise ValueError(f"env.habitat.{key} must be an integer >= {minimum}")
    for key, default, choices in (
        ("outcome_log_scope", "terminal", {"all", "terminal"}),
        ("outcome_log_detail", "full", {"full", "compact"}),
        ("outcome_log_layout", "task_jsonl", {"task_jsonl", "flat_jsonl"}),
    ):
        if habitat.get(key, default) not in choices:
            raise ValueError(f"env.habitat.{key} must be one of {sorted(choices)}")
    return dict(habitat)


class HabitatBackend:
    name = "habitat"
    navigation_task = "vln"

    def validate_config(
        self,
        config: dict[str, Any],
        *,
        common: dict[str, Any],
    ) -> dict[str, Any]:
        env = config.get("env") or {}
        habitat = _validate_source(config, env)
        mode = _mode(habitat)
        if env.get("auto_reset", True) is not True:
            raise ValueError("Habitat online RL currently requires env.auto_reset=true")
        reward_name = str((config.get("reward") or {}).get("type", "navigation_outcome")).lower()
        if reward_name not in {"navigation_outcome", "navigation_progress"}:
            raise ValueError(
                "Habitat online RL supports reward.type=navigation_outcome or navigation_progress"
            )
        env_world_size = int(common["env_world_size"])
        actor_world_size = int(common["actor_world_size"])
        rollout_world_size = int(common["rollout_world_size"])
        workers = _remote_workers(config) if mode == "remote" else []
        worker_slots = [_worker_slot_count(worker) for worker in workers]
        num_envs = sum(worker_slots) if mode == "remote" else env_world_size
        if num_envs % env_world_size:
            raise ValueError("Habitat logical slots must be divisible by the env world size")
        envs_per_rank = num_envs // env_world_size
        if rollout_world_size != env_world_size:
            raise ValueError(
                "Habitat online RL currently requires rollout world size to match env world size "
                "so early-stop rollout windows remain synchronized"
            )
        max_steps = int(env.get("max_steps_per_rollout_epoch", 0))
        max_episode_steps = int(env.get("max_episode_steps", 0))
        chunk_execute_horizon = int(habitat.get("chunk_execute_horizon", common["num_action_chunks"]))
        if not 0 < chunk_execute_horizon <= int(common["num_action_chunks"]):
            raise ValueError("env.habitat.chunk_execute_horizon must be in [1, action_horizon]")
        if max_steps <= 0 or max_steps % int(common["num_action_chunks"]):
            raise ValueError("env.max_steps_per_rollout_epoch must be positive and divisible by action_horizon")
        if max_episode_steps <= 0:
            raise ValueError("env.max_episode_steps must be positive")
        if not str(habitat.get("config_path", "")).strip():
            raise ValueError("env.habitat.config_path must be non-empty")
        tasks = _configured_tasks(habitat)
        task_limit = habitat.get("task_limit")
        task_offset = habitat.get("task_offset", 0)
        pool_size = _source_pool_size(habitat, num_envs)
        task_count = len(tasks) if tasks else min(task_limit or pool_size, pool_size - task_offset)
        if task_count <= 0:
            raise ValueError("Habitat task selection must leave at least one episode")
        if task_count < env_world_size:
            raise ValueError("Habitat evaluation needs at least one selected task per env rank")
        _eval_max_steps_per_rollout_epoch(
            env=env, target_per_process=_eval_rollout_target_per_process(task_count=task_count, env_world_size=env_world_size),
            max_episode_steps=max_episode_steps, num_action_chunks=int(common["num_action_chunks"]),
            chunk_execute_horizon=chunk_execute_horizon,
        )
        algorithm = str(common["algorithm"])
        rollout_batch_size = int(common["rollout_batch_size"])
        group_size = int(common["group_size"])
        if algorithm == "grpo" and rollout_batch_size % actor_world_size:
            raise ValueError("data.rollout_batch_size must be divisible by actor_world_size for GRPO")
        actor_split_num = math.lcm(actor_world_size, env_world_size) // env_world_size
        if algorithm == "grpo" and envs_per_rank % actor_split_num:
            raise ValueError(
                "Habitat GRPO requires each env rank's slots to split evenly "
                "across actor ranks"
            )
        envs_per_actor_chunk = envs_per_rank // actor_split_num
        if algorithm == "grpo" and envs_per_actor_chunk % group_size:
            raise ValueError(
                "Habitat GRPO requires every actor-bound env chunk to contain "
                "complete groups: (logical slots / env_world_size / "
                "actor_split_num) must be divisible by algorithm.group_size"
            )
        rollout_epoch = resolve_rollout_epoch(
            config["algorithm"], target_rollouts=group_size * rollout_batch_size, slots=num_envs,
            slot_source="the derived Habitat logical slot count",
        )
        env_group_size = min(group_size, envs_per_rank)
        rollout_train_size = (max_steps // int(common["num_action_chunks"])) * num_envs * rollout_epoch
        return {
            "env_backend": self.name,
            "habitat_mode": mode,
            "num_workers": num_envs,
            "logical_env_slots": num_envs,
            "physical_worker_count": len(workers) if mode == "remote" else 0,
            "worker_slots": worker_slots if mode == "remote" else [num_envs],
            "rollouts_per_update": rollout_epoch,
            "rollout_epoch": rollout_epoch,
            "env_group_size": env_group_size,
            "rollout_target_per_process": rollout_epoch * envs_per_rank,
            "rollout_train_size": rollout_train_size,
            "chunk_execute_horizon": chunk_execute_horizon,
            "max_steps_per_rollout_epoch": max_steps,
            "max_episode_steps": max_episode_steps,
            "habitat_task_count": task_count,
            "habitat_episode_pool_size": pool_size,
        }

    def build_rlinf_envs(
        self,
        config: dict[str, Any],
        *,
        context: EnvBuildContext,
    ) -> EnvConfigPair:
        env = config["env"]
        habitat = dict(env["habitat"])
        mode = _mode(habitat)
        summary = context.summary
        habitat["episode_pool_size"] = summary["habitat_episode_pool_size"]
        if mode == "remote":
            habitat["workers"] = _remote_workers(config)
        tasks = _configured_tasks(habitat)
        task_count = len(tasks) or int(summary["habitat_task_count"])
        run_output_dir = Path(context.run_output_dir)
        outcome_log_path = str(
            habitat.get(
                "outcome_log_path",
                str(run_output_dir / "habitat_outcomes"),
            )
        )
        train_video_cfg = build_video_cfg(
            env.get("video_cfg"),
            base_dir=str(run_output_dir / "video" / "train"),
        )
        eval_video_cfg = build_video_cfg(
            env.get("eval_video_cfg"),
            base_dir=str(run_output_dir / "video" / "eval"),
        )
        train_habitat = _habitat_with_video_client(habitat, train_video_cfg)
        eval_habitat = _habitat_with_video_client(habitat, eval_video_cfg)
        common_env = {
            "env_type": self.name,
            "total_num_envs": int(summary["num_workers"]),
            "auto_reset": bool(env.get("auto_reset", True)),
            "ignore_terminations": False,
            "max_steps_per_rollout_epoch": int(summary["max_steps_per_rollout_epoch"]),
            "max_episode_steps": int(summary["max_episode_steps"]),
            "group_size": int(summary["env_group_size"]),
            "algorithm_group_size": int(summary["group_size"]),
            "use_ordered_reset_state_ids": bool(env.get("use_ordered_reset_state_ids", True)),
            "specific_reset_id": env.get("specific_reset_id"),
            "seed": int((config.get("training") or {}).get("seed", 42)),
            "rollouts_per_update": int(summary["rollout_epoch"]),
            "rollout_target_per_process": int(summary["rollout_target_per_process"]),
            "tasks": tasks,
            "num_action_chunks": int(summary["num_action_chunks"]),
            "chunk_execute_horizon": int(summary["chunk_execute_horizon"]),
            "valid_action_dim": int(summary["valid_action_dim"]),
            "stop_gate": dict(env.get("stop_gate", {})),
            "no_progress_truncation": dict(env.get("no_progress_truncation") or {}),
            "trajectory_representation": summary["trajectory_representation"],
            "reward": dict(context.reward),
            "outcome_log_path": outcome_log_path,
            "outcome_log_layout": str(habitat.get("outcome_log_layout", "task_jsonl")),
            "outcome_log_scope": str(habitat.get("outcome_log_scope", "terminal")),
            "outcome_log_detail": str(habitat.get("outcome_log_detail", "full")),
            "outcome_log_shard_by_rank": bool(habitat.get("outcome_log_shard_by_rank", False)),
            "run_metadata": {
                **dict(context.run_metadata),
                "run_output_dir": str(run_output_dir),
                "metrics_log_path": str(run_output_dir / "metrics.log"),
                "outcome_log_path": outcome_log_path,
            },
            "status_endpoints": worker_status_endpoints(habitat.get("workers") or []),
            "enable_offload": False,
            "video_cfg": train_video_cfg,
            "habitat": train_habitat,
        }
        eval_rollout_epoch = _eval_rollout_epoch(config)
        eval_target_per_process = _eval_rollout_target_per_process(
            task_count=task_count,
            env_world_size=int(summary["env_world_size"]),
        )
        eval_max_steps = _eval_max_steps_per_rollout_epoch(
            env=env,
            target_per_process=eval_target_per_process,
            max_episode_steps=int(summary["max_episode_steps"]),
            num_action_chunks=int(summary["num_action_chunks"]),
            chunk_execute_horizon=int(summary["chunk_execute_horizon"]),
        )
        eval_env = {
            **common_env,
            "auto_reset": True,
            "group_size": 1,
            "algorithm_group_size": 1,
            "max_steps_per_rollout_epoch": eval_max_steps,
            "rollouts_per_update": eval_rollout_epoch,
            "rollout_target_per_process": eval_target_per_process,
            "is_eval": True,
            "video_cfg": eval_video_cfg,
            "habitat": eval_habitat,
        }
        return EnvConfigPair(train=common_env, eval=eval_env)

    def env_worker_class(self) -> Any:
        from enactive.training.rl.rlinf.runtime import EnactiveHabitatEnvWorker

        return EnactiveHabitatEnvWorker

    def validate_rlinf_config(self, cfg: Any) -> None:
        if cfg.env.train.env_type != self.name or cfg.env.eval.env_type != self.name:
            raise ValueError("Habitat backend requires habitat train/eval env_type")

    def plan_metadata(
        self,
        *,
        config: dict[str, Any],
        summary: dict[str, Any],
        generated_config: dict[str, Any],
    ) -> dict[str, Any]:
        train_env = ((generated_config.get("env") or {}).get("train") or {})
        habitat = train_env.get("habitat") or {}
        mode = _mode(habitat)
        workers = _remote_workers(config) if mode == "remote" else []
        worker_urls = _worker_urls(workers)
        video_cfg = train_env.get("video_cfg") or {}
        outcome_root = str(train_env.get("outcome_log_path", "")).strip()
        return {
            "supervisor_url": _supervisor_url(habitat) if mode == "remote" else None,
            "worker_urls": worker_urls,
            "worker_payload": self.worker_supervisor_payload(config) if mode == "remote" else {},
            "model_max_chunks": math.ceil(int(summary["max_episode_steps"]) / int(summary["chunk_execute_horizon"])),
            "video_base_dir": str(video_cfg.get("video_base_dir", "")).strip() or None,
            "outcome_log_path": Path(outcome_root) if outcome_root else None,
        }

    def describe_plan(self, plan: Any) -> dict[str, Any]:
        env = plan.config.get("env") or {}
        habitat = env.get("habitat") or {}
        mode = _mode(habitat)
        workers = _remote_workers(plan.config) if mode == "remote" else []
        return {
            "env": {
                "backend": self.name,
                "mode": mode,
                "auto_reset": env.get("auto_reset"),
                "rollout_batch_size": (plan.config.get("data") or {}).get("rollout_batch_size"),
                "num_envs": plan.summary["logical_env_slots"],
                "max_steps_per_rollout_epoch": env.get("max_steps_per_rollout_epoch"),
                "chunk_execute_horizon": plan.summary["chunk_execute_horizon"],
                "model_max_chunks": plan.model_max_chunks,
                "outcome_log_path": str(plan.outcome_log_path) if plan.outcome_log_path else None,
            },
            "supervisor": {
                "url": plan.supervisor_url,
                "payload": plan.worker_payload,
            } if mode == "remote" else None,
            "workers": [
                {
                    "env_id": worker.get("env_id"),
                    "url": worker.get("url"),
                    "slots_per_worker": _worker_slot_count(worker),
                    "service_port": _service_port(worker),
                }
                for worker in workers
            ],
        }

    def check_workers(self, config: dict[str, Any], *, timeout: float) -> dict[str, Any]:
        env = config.get("env") or {}
        habitat = env.get("habitat") or {}
        if _mode(habitat) == "remote":
            workers = _remote_workers(config)
            results = []
            for worker in workers:
                worker_url = str(worker.get("url", "")).strip().rstrip("/")
                try:
                    results.append(check_worker_health(worker_url, timeout=timeout))
                except Exception as exc:  # noqa: BLE001
                    results.append(
                        {
                            "env_id": worker.get("env_id"),
                            "url": worker_url,
                            "ok": False,
                            "error": str(exc),
                        }
                    )
            by_url = {str(result.get("url", "")).rstrip("/"): result for result in results}
            rows = []
            for worker in workers:
                worker_url = str(worker.get("url", "")).strip().rstrip("/")
                result = by_url.get(worker_url, {})
                rows.append(
                    [
                        worker.get("env_id"),
                        worker_url,
                        result.get("ok", False),
                        result.get("running", ""),
                        result.get("error", ""),
                    ]
                )
            return {
                "ok": all(result.get("ok", False) for result in results),
                "workers": results,
                "headers": ["ENV_ID", "URL", "OK", "RUNNING", "ERROR"],
                "rows": rows,
            }
        del timeout
        return {
            "ok": True,
            "workers": [],
            "headers": ["BACKEND", "OK", "DETAIL"],
            "rows": [[self.name, True, "local Habitat env workers are created by RLinf"]],
        }

    def ensure_ready(
        self,
        plan: Any,
        *,
        service_only: bool,
        shutdown_after_check: bool,
        timeout: float | None,
        service_timeout: float | None,
        request_timeout: float,
    ) -> dict[str, Any]:
        habitat = (plan.config.get("env") or {}).get("habitat") or {}
        mode = _mode(habitat)
        if mode == "remote":
            supervisor = habitat.get("worker_supervisor") or {}
            worker_urls = list(plan.worker_urls)
            started_services = False
            started_workers = False
            try:
                if bool(supervisor.get("start_services", False)):
                    supervisor_url = _require_supervisor_url(habitat)
                    post_worker_control(supervisor_url, "start_services", plan.worker_payload)
                    started_services = True
                wait_for_habitat_workers_ready(
                    worker_urls,
                    timeout=float(service_timeout or supervisor.get("service_ready_timeout", 60.0)),
                    poll_interval=float(supervisor.get("ready_poll_interval", 1.0)),
                    request_timeout=request_timeout,
                    require_running=False,
                )
                if not service_only:
                    for worker in _remote_workers(plan.config):
                        worker_url = str(worker.get("url", "")).strip().rstrip("/")
                        post_worker_control(
                            worker_url, "start",
                            self.worker_start_payload(plan, worker),
                        )
                    started_workers = True
                    wait_for_habitat_workers_ready(
                        worker_urls,
                        timeout=float(timeout or supervisor.get("worker_ready_timeout", 180.0)),
                        poll_interval=float(supervisor.get("ready_poll_interval", 1.0)),
                        request_timeout=request_timeout,
                        require_running=True,
                    )
                return {
                    "ok": True,
                    "config": str(plan.config_path),
                    "backend": self.name,
                    "mode": mode,
                    "supervisor_url": plan.supervisor_url,
                    "workers": worker_urls,
                    "service_started": started_services,
                    "workers_started": started_workers,
                    "shutdown_after_check": bool(shutdown_after_check),
                }
            finally:
                if shutdown_after_check:
                    self.stop_workers(
                        plan,
                        services=bool(supervisor.get("stop_services_on_close", False)),
                        raise_on_error=False,
                    )
        del service_only, shutdown_after_check, timeout, service_timeout, request_timeout
        return {
            "ok": True,
            "config": str(plan.config_path),
            "backend": self.name,
            "mode": mode,
            "workers": [],
            "detail": "local Habitat env workers are created inside RLinf",
        }

    def stop_workers(self, plan: Any, *, services: bool, raise_on_error: bool) -> dict[str, Any]:
        habitat = (plan.config.get("env") or {}).get("habitat") or {}
        if _mode(habitat) == "remote":
            errors: list[dict[str, Any]] = []
            stopped_workers = []
            for worker_url in sorted(set(plan.worker_urls)):
                try:
                    post_worker_control(worker_url, "stop")
                    stopped_workers.append(worker_url)
                except Exception as exc:  # noqa: BLE001
                    errors.append({"worker_url": worker_url, "error": str(exc)})
            stopped_services = False
            if services:
                if not plan.supervisor_url:
                    errors.append(
                        {
                            "supervisor_url": None,
                            "error": "missing env.habitat.worker_supervisor.url",
                        }
                    )
                else:
                    try:
                        post_worker_control(plan.supervisor_url, "stop_services", plan.worker_payload)
                        stopped_services = True
                    except Exception as exc:  # noqa: BLE001
                        errors.append({"supervisor_url": plan.supervisor_url, "error": str(exc)})
            if errors and raise_on_error:
                raise RuntimeError(f"failed to stop {self.name} workers: {errors}")
            return {
                "ok": not errors,
                "config": str(plan.config_path),
                "backend": self.name,
                "mode": "remote",
                "stopped_workers": stopped_workers,
                "stopped_services": stopped_services,
                "errors": errors,
            }
        del services, raise_on_error
        return {
            "ok": True,
            "config": str(plan.config_path),
            "backend": self.name,
            "mode": "local",
            "stopped_workers": [],
            "stopped_services": False,
            "errors": [],
        }

    def should_check_readiness(self, plan: Any) -> bool:
        habitat = (plan.config.get("env") or {}).get("habitat") or {}
        return _mode(habitat) == "remote" and bool(plan.worker_urls)

    def worker_supervisor_payload(self, config: dict[str, Any]) -> dict[str, Any]:
        habitat = (config.get("env") or {}).get("habitat") or {}
        workers = _remote_workers(config)
        payload_workers = []
        for worker in workers:
            worker_url = str(worker.get("url", "")).strip().rstrip("/")
            item = {
                "env_id": str(worker.get("env_id", "")).strip(),
                "url": worker_url,
                "port": _service_port(worker),
                "slots_per_worker": _worker_slot_count(worker),
            }
            for key in ("host", "launcher", "log_dir"):
                if worker.get(key):
                    item[key] = worker[key]
            payload_workers.append(item)
        supervisor = habitat.get("worker_supervisor") or {}
        payload: dict[str, Any] = {
            "backend": self.name,
            "workers": payload_workers,
            "client": _client_config(habitat, episode_pool_size=_source_pool_size(habitat, sum(map(_worker_slot_count, workers)))),
        }
        for key in ("service_host", "launcher", "log_dir"):
            if supervisor.get(key):
                payload[key] = supervisor[key]
        return payload

    def worker_start_payload(self, plan: Any, worker: dict[str, Any]) -> dict[str, Any]:
        habitat = (plan.config.get("env") or {}).get("habitat") or {}
        pool_size = plan.summary["habitat_episode_pool_size"]
        return {
            "client": _client_config(habitat, episode_pool_size=pool_size),
            "slots_per_worker": _worker_slot_count(worker),
            "num_episodes": pool_size,
            "worker": {
                "env_id": str(worker.get("env_id", "")).strip(),
                "url": str(worker.get("url", "")).strip().rstrip("/"),
            },
        }


def _mode(habitat: dict[str, Any]) -> str:
    mode = str(habitat.get("mode", "local")).strip().lower()
    if mode not in {"local", "remote"}:
        raise ValueError("env.habitat.mode must be local or remote")
    return mode


def _eval_rollout_epoch(config: dict[str, Any]) -> int:
    value = int((config.get("algorithm") or {}).get("eval_rollout_epoch", 1))
    if value <= 0:
        raise ValueError("algorithm.eval_rollout_epoch must be positive")
    return value


def _eval_rollout_target_per_process(*, task_count: int, env_world_size: int) -> int:
    count = int(task_count)
    world_size = int(env_world_size)
    if count <= 0:
        raise ValueError("Habitat eval requires at least one task")
    if world_size <= 0:
        raise ValueError("Habitat eval env_world_size must be positive")
    return max(1, math.ceil(count / world_size))


def _eval_max_steps_per_rollout_epoch(
    *,
    env: dict[str, Any],
    target_per_process: int,
    max_episode_steps: int,
    num_action_chunks: int,
    chunk_execute_horizon: int,
) -> int:
    configured = (env.get("eval") or {}).get("max_steps_per_rollout_epoch")
    if configured is not None:
        value = int(configured)
        if value <= 0 or value % int(num_action_chunks):
            raise ValueError("env.eval.max_steps_per_rollout_epoch must be positive and divisible by action_horizon")
        return value
    chunks_per_episode = math.ceil(int(max_episode_steps) / int(chunk_execute_horizon))
    return int(target_per_process) * chunks_per_episode * int(num_action_chunks)


def _remote_workers(config: dict[str, Any]) -> list[dict[str, Any]]:
    workers = config.get("workers")
    if not isinstance(workers, list) or not workers:
        raise ValueError("remote Habitat requires top-level workers")
    validate_worker_fields(workers, keys="env_id url slots_per_worker service_port host launcher log_dir".split())
    normalized = []
    seen_urls = set()
    seen_ids = set()
    for index, worker in enumerate(workers):
        if not isinstance(worker, dict):
            raise ValueError("each remote Habitat worker must be a mapping")
        row = dict(worker)
        row.setdefault("env_id", f"habitat_{index}")
        env_id = str(row["env_id"]).strip()
        if not env_id or env_id in seen_ids:
            raise ValueError("remote Habitat worker env_id values must be non-empty and unique")
        seen_ids.add(env_id)
        row["env_id"] = env_id
        url = str(row.get("url", "")).strip().rstrip("/")
        if not url:
            raise ValueError("each remote Habitat worker requires url")
        if url in seen_urls:
            raise ValueError(f"duplicate remote Habitat worker url: {url}")
        seen_urls.add(url)
        row["url"] = url
        _worker_slot_count(row)
        normalized.append(row)
    return normalized


def _worker_slot_count(worker: dict[str, Any]) -> int:
    return int(worker.get("slots_per_worker", 1))


def _service_port(worker: dict[str, Any]) -> int:
    url = urlsplit(worker["url"])
    return worker.get("service_port", url.port or (443 if url.scheme == "https" else 80))


def _worker_urls(workers: list[dict[str, Any]]) -> list[str]:
    return [
        str(worker.get("url", "")).strip().rstrip("/")
        for worker in workers
        if str(worker.get("url", "")).strip()
    ]


def _supervisor_url(habitat: dict[str, Any]) -> str | None:
    supervisor = habitat.get("worker_supervisor") or {}
    url = str(supervisor.get("url", "")).strip().rstrip("/")
    return url or None


def _require_supervisor_url(habitat: dict[str, Any]) -> str:
    url = _supervisor_url(habitat)
    if not url:
        raise ValueError("env.habitat.worker_supervisor.url is required")
    return url


def _source_pool_size(habitat: dict[str, Any], slots: int) -> int:
    return habitat.get("episode_pool_size", max(slots, habitat.get("task_limit", 0) + habitat.get("task_offset", 0)))


def _client_config(habitat: dict[str, Any], *, episode_pool_size: int) -> dict[str, Any]:
    return {
        **{key: habitat[key] for key in ("root", "config_path", "camera_height", "max_act_calls", "eval_split", "success_distance", "sim_gpu") if key in habitat},
        "num_episodes": episode_pool_size,
    }


def _habitat_with_video_client(
    habitat: dict[str, Any],
    video_cfg: dict[str, Any],
) -> dict[str, Any]:
    out = dict(habitat)
    client = _client_config(out, episode_pool_size=out["episode_pool_size"])
    client.update(save_video=video_cfg["save_video"], video_base_dir=video_cfg["video_base_dir"], video_fps=video_cfg["fps"])
    out["client"] = client
    return out


def _configured_tasks(habitat: dict[str, Any]) -> list[dict[str, Any]]:
    if "tasks" not in habitat:
        return []
    tasks = _slice_tasks(habitat["tasks"], habitat)
    if not tasks:
        raise ValueError("env.habitat.tasks contains no episodes after task selection")
    return tasks


def _slice_tasks(tasks: list[dict[str, Any]], habitat: dict[str, Any]) -> list[dict[str, Any]]:
    return slice_task_table(tasks, habitat, base_dir=_repo_root())


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[4]

__all__ = ["HabitatBackend"]
