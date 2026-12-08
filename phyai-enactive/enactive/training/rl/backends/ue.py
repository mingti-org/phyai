"""UE backend for Enactive RL."""

from __future__ import annotations

import json
from collections.abc import Mapping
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
from enactive.runtime.simulator.remote.http import check_worker_health, post_worker_control, worker_status_endpoints
from enactive.runtime.simulator.remote.ue.navbench_contract import decision_calls
from enactive.runtime.simulator.remote.ue.tasks import UETaskDataset
from enactive.runtime.simulator.remote.ue.worker_client import (
    build_start_payload,
    build_supervisor_payload,
    wait_for_workers_ready,
)

_TASK_TYPE = "pointnav"


class UEBackend:
    name = "ue"
    navigation_task = _TASK_TYPE

    def validate_config(
        self,
        config: dict[str, Any],
        *,
        common: dict[str, Any],
    ) -> dict[str, Any]:
        env = config.get("env") or {}
        ue = source_mapping(env.get("ue", {}), "env.ue")

        old_env_keys = {
            "task_type",
            "tasks",
            "tasks_file",
            "dataset_root",
            "reference",
            "groups_per_update",
            "chunk_execute_horizon",
            "gateway_host",
            "gateway_port",
            "gateway_url",
            "start_gateway_server",
            "timeout",
            "worker_obs_cfg",
            "worker_supervisor",
            "outcome_log_path",
            "outcome_log_layout",
            "run_metadata",
            "policy_version",
        }
        for key in sorted(old_env_keys):
            if key in env:
                raise ValueError(f"env.{key} moved to env.ue.{key}")
        if "save_eval_video" in env:
            raise ValueError(
                "env.save_eval_video is no longer supported; use "
                "env.eval_video_cfg.save_video"
            )
        if "artifact_cfg" in env:
            raise ValueError(
                "env.artifact_cfg is no longer supported; use "
                "env.ue.worker_obs_cfg"
            )

        removed_dataset_keys = {"tasks", "tasks_file", "dataset_root", "reference"}
        present_removed = sorted(removed_dataset_keys & set(ue))
        if present_removed:
            raise ValueError(
                "legacy env.ue dataset fields are not supported: "
                f"{present_removed}; use dataset_id and split"
            )
        reject_retired_fields(ue, "env.ue", {
            "policy_version": "The runtime owns policy versions.",
            "run_metadata": "Use training.experiment_name and training.output_dir. Run identity is generated.",
        })
        source_mapping(env, "env", keys="""
            backend ue auto_reset max_steps_per_rollout_epoch max_episode_steps use_fixed_reset_state_ids
            use_ordered_reset_state_ids specific_reset_id video_cfg eval_video_cfg
        """.split())
        validate_video_fields(env)
        for key in ("auto_reset", "use_fixed_reset_state_ids", "use_ordered_reset_state_ids"):
            if key in env and type(env[key]) is not bool:
                raise ValueError(f"env.{key} must be a boolean")
        source_mapping(ue, "env.ue", keys="""
            dataset_id task_type split chunk_execute_horizon gateway_host gateway_port gateway_url start_gateway_server
            timeout worker_obs_cfg worker_supervisor outcome_log_path outcome_log_layout
        """.split())
        source_mapping(ue.get("worker_obs_cfg", {}), "env.ue.worker_obs_cfg", keys="""
            save_windows_observations save_windows_rgb save_windows_depth windows_image_views image_save_interval
        """.split())
        source_mapping(ue.get("worker_supervisor", {}), "env.ue.worker_supervisor", keys="""
            url start_services stop_services_on_close service_ready_timeout ue_ready_timeout ready_poll_interval
            service_host launcher ue_log
        """.split())
        for key in ("dataset_id", "split"):
            if not str(ue.get(key, "")).strip():
                raise ValueError(f"env.ue.{key} must be non-empty")
        if str(ue.get("task_type", _TASK_TYPE)).strip().lower() != _TASK_TYPE:
            raise ValueError("UE RL derives task_type=pointnav. Remove env.ue.task_type.")
        if ue.get("outcome_log_layout", "task_jsonl") not in {"task_jsonl", "flat_jsonl"}:
            raise ValueError("env.ue.outcome_log_layout must be task_jsonl or flat_jsonl")
        specific_reset_id = env.get("specific_reset_id")
        if specific_reset_id is not None and str(specific_reset_id).strip():
            try:
                parsed_specific_reset_id = int(specific_reset_id)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "env.specific_reset_id must be an integer reset-state index"
                ) from exc
            if parsed_specific_reset_id < 0:
                raise ValueError("env.specific_reset_id must be non-negative")

        workers = config.get("workers") or []
        if not isinstance(workers, list) or not workers:
            raise ValueError("workers must contain at least one Windows worker")
        validate_worker_fields(workers, keys="env_id url slots_per_worker service_port ue_worker_url host launcher ue_log".split())
        env_ids = {str(worker.get("env_id", "")).strip() for worker in workers}
        urls = [str(worker.get("url", "")).strip() for worker in workers]
        if "" in env_ids or len(env_ids) != len(workers):
            raise ValueError("worker env_id values must be non-empty and unique")
        if len(set(urls)) != len(workers):
            raise ValueError("worker url values must be unique")
        worker_slots = [_worker_slot_count(worker) for worker in workers]
        logical_env_slots = sum(worker_slots)
        if logical_env_slots <= 0:
            raise ValueError("workers must expose at least one logical env slot")

        num_action_chunks = int(common["num_action_chunks"])
        if common.get("trajectory_representation", "step_delta") != "step_delta":
            raise ValueError("The UE/NavBench rollout protocol requires a step_delta checkpoint")
        max_steps_per_rollout_epoch = int(env.get("max_steps_per_rollout_epoch", 0))
        max_episode_steps = int(env.get("max_episode_steps", 0))
        chunk_execute_horizon = int(ue.get("chunk_execute_horizon", 0))
        if not 0 < chunk_execute_horizon <= num_action_chunks:
            raise ValueError(
                "env.ue.chunk_execute_horizon must be in "
                "[1, resolved checkpoint action_horizon]"
            )
        if max_steps_per_rollout_epoch <= 0 or (
            max_steps_per_rollout_epoch % num_action_chunks
        ):
            raise ValueError(
                "env.max_steps_per_rollout_epoch must be positive and divisible by "
                "the resolved checkpoint action_horizon"
            )
        if max_episode_steps <= 0:
            raise ValueError("env.max_episode_steps must be positive")
        if max_steps_per_rollout_epoch % chunk_execute_horizon:
            raise ValueError(
                "env.max_steps_per_rollout_epoch must be divisible by "
                "env.ue.chunk_execute_horizon"
            )
        actor_world_size = int(common["actor_world_size"])
        env_world_size = int(common["env_world_size"])
        rollout_world_size = int(common["rollout_world_size"])
        if logical_env_slots % env_world_size:
            raise ValueError("logical env slot count must be divisible by env_world_size")
        if logical_env_slots % rollout_world_size:
            raise ValueError("logical env slot count must be divisible by rollout_world_size")
        env_workers_per_rank = logical_env_slots // env_world_size
        if env_workers_per_rank % actor_world_size:
            raise ValueError(
                "workers per env rank must be divisible by actor_world_size because "
                "RLinf splits Env trajectories across actor ranks by env slot"
            )
        algorithm = str(common["algorithm"])
        rollout_batch_size = int(common["rollout_batch_size"])
        if algorithm == "grpo" and rollout_batch_size % actor_world_size:
            raise ValueError(
                "data.rollout_batch_size must be divisible by actor_world_size for "
                "GRPO so each actor rank receives complete advantage groups"
            )
        group_size = int(common["group_size"])
        rollout_epoch = resolve_rollout_epoch(
            config["algorithm"], target_rollouts=group_size * rollout_batch_size, slots=env_workers_per_rank,
            slot_source="the UE logical slots per env rank",
        )
        env_group_size = min(group_size, env_workers_per_rank)
        rollout_train_size = (
            max_steps_per_rollout_epoch // num_action_chunks
        ) * logical_env_slots * rollout_epoch

        return {
            "env_backend": self.name,
            "physical_worker_count": len(workers),
            "num_workers": logical_env_slots,
            "logical_env_slots": logical_env_slots,
            "worker_slots": worker_slots,
            "rollouts_per_update": rollout_epoch,
            "rollout_epoch": rollout_epoch,
            "env_group_size": env_group_size,
            "rollout_train_size": rollout_train_size,
            "chunk_execute_horizon": chunk_execute_horizon,
            "max_steps_per_rollout_epoch": max_steps_per_rollout_epoch,
            "max_episode_steps": max_episode_steps,
        }

    def build_rlinf_envs(
        self,
        config: dict[str, Any],
        *,
        context: EnvBuildContext,
    ) -> EnvConfigPair:
        env = config["env"]
        ue = env["ue"]
        training = config["training"]
        summary = context.summary
        dataset = _load_dataset(ue)
        tasks = [dict(task) for task in dataset.tasks]
        workers = [dict(worker) for worker in config["workers"]]
        run_metadata = dict(context.run_metadata)
        run_output_dir = str(context.run_output_dir)
        outcome_log_path = str(
            ue.get(
                "outcome_log_path",
                str(Path(run_output_dir) / "ue_outcomes"),
            )
        )
        outcome_log_layout = str(ue.get("outcome_log_layout", "task_jsonl"))
        run_metadata["run_output_dir"] = run_output_dir
        run_metadata["metrics_log_path"] = str(Path(run_output_dir) / "metrics.log")
        run_metadata["outcome_log_path"] = outcome_log_path
        assignment_path = context.run_output_dir / "runtime_assignment.json"
        assignment_path.parent.mkdir(parents=True, exist_ok=True)
        assignment_path.write_text(
            json.dumps(dataset.assignment, indent=2, sort_keys=True, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )
        run_metadata["runtime_assignment_path"] = str(assignment_path)

        common_env = {
            "env_type": self.name,
            "total_num_envs": int(summary["num_workers"]),
            "auto_reset": bool(env.get("auto_reset", False)),
            "ignore_terminations": False,
            "max_steps_per_rollout_epoch": int(
                summary["max_steps_per_rollout_epoch"]
            ),
            "max_episode_steps": int(summary["max_episode_steps"]),
            "group_size": int(summary["env_group_size"]),
            "algorithm_group_size": int(summary["group_size"]),
            "use_fixed_reset_state_ids": bool(
                env.get("use_fixed_reset_state_ids", True)
            ),
            "use_ordered_reset_state_ids": bool(
                env.get("use_ordered_reset_state_ids", True)
            ),
            "specific_reset_id": env.get("specific_reset_id"),
            "seed": int(training.get("seed", 42)),
            "rollouts_per_update": int(summary["rollout_epoch"]),
            "task_type": _TASK_TYPE,
            "tasks": tasks,
            "follower": dict(dataset.follower),
            "workers": workers,
            "gateway_host": str(ue.get("gateway_host", "0.0.0.0")),
            "gateway_port": int(ue.get("gateway_port", 5810)),
            "gateway_url": str(
                ue.get("gateway_url", "http://127.0.0.1:{port}")
            ),
            "start_gateway_server": bool(
                ue.get("start_gateway_server", True)
            ),
            "timeout": float(ue.get("timeout", 120)),
            "num_action_chunks": int(summary["num_action_chunks"]),
            "chunk_execute_horizon": int(summary["chunk_execute_horizon"]),
            "valid_action_dim": int(summary["valid_action_dim"]),
            "reward": dict(context.reward),
            "outcome_log_path": outcome_log_path,
            "outcome_log_layout": outcome_log_layout,
            "run_metadata": run_metadata,
            "worker_obs_cfg": _worker_obs_cfg(ue.get("worker_obs_cfg")),
            "worker_supervisor": dict(ue.get("worker_supervisor") or {}),
            "status_endpoints": worker_status_endpoints(workers),
            "enable_offload": False,
            "video_cfg": build_video_cfg(
                env.get("video_cfg"),
                base_dir=str(Path(run_output_dir) / "video" / "train"),
            ),
        }
        eval_env = {
            **common_env,
            "auto_reset": True,
            "group_size": 1,
            "algorithm_group_size": 1,
            "rollouts_per_update": _eval_rollout_epoch(config),
            "is_eval": True,
            "video_cfg": build_video_cfg(
                env.get("eval_video_cfg"),
                base_dir=str(Path(run_output_dir) / "video" / "eval"),
            ),
        }
        return EnvConfigPair(
            train=common_env,
            eval=eval_env,
        )

    def env_worker_class(self) -> Any:
        from enactive.training.rl.rlinf.runtime import EnactiveUEEnvWorker

        return EnactiveUEEnvWorker

    def validate_rlinf_config(self, cfg: Any) -> None:
        if cfg.env.train.env_type != self.name or cfg.env.eval.env_type != self.name:
            raise ValueError("UE backend requires ue train/eval env_type")

    def plan_metadata(
        self,
        *,
        config: dict[str, Any],
        summary: dict[str, Any],
        generated_config: dict[str, Any],
    ) -> dict[str, Any]:
        env_cfg = config.get("env") or {}
        ue_cfg = env_cfg.get("ue") or {}
        workers = [dict(worker) for worker in config.get("workers") or []]
        worker_urls = [
            str(worker.get("url", "")).strip().rstrip("/")
            for worker in workers
            if str(worker.get("url", "")).strip()
        ]
        model_max_chunks = decision_calls(
            int(summary["max_episode_steps"]),
            int(summary["chunk_execute_horizon"]),
        )
        train_env = ((generated_config.get("env") or {}).get("train") or {})
        video_cfg = train_env.get("video_cfg") or {}
        outcome_root = str(train_env.get("outcome_log_path", "")).strip()
        return {
            "supervisor_url": _supervisor_url(ue_cfg),
            "worker_urls": worker_urls,
            "worker_payload": self.worker_supervisor_payload(config),
            "model_max_chunks": model_max_chunks,
            "video_base_dir": str(video_cfg.get("video_base_dir", "")).strip()
            or None,
            "outcome_log_path": Path(outcome_root) if outcome_root else None,
        }

    def describe_plan(self, plan: Any) -> dict[str, Any]:
        env = plan.config.get("env") or {}
        ue = env.get("ue") or {}
        return {
            "env": {
                "backend": self.name,
                "auto_reset": env.get("auto_reset"),
                "rollout_batch_size": (plan.config.get("data") or {}).get(
                    "rollout_batch_size"
                ),
                "max_steps_per_rollout_epoch": env.get(
                    "max_steps_per_rollout_epoch"
                ),
                "chunk_execute_horizon": ue.get("chunk_execute_horizon"),
                "model_max_chunks": plan.model_max_chunks,
                "video_base_dir": plan.video_base_dir,
                "outcome_log_path": (
                    str(plan.outcome_log_path) if plan.outcome_log_path else None
                ),
            },
            "supervisor": {
                "url": plan.supervisor_url,
                "payload": plan.worker_payload,
            },
            "workers": [
                {
                    "env_id": worker.get("env_id"),
                    "url": worker.get("url"),
                    "service_port": worker.get("service_port", urlsplit(worker["url"]).port),
                    "ue_worker_url": worker.get("ue_worker_url"),
                }
                for worker in plan.config.get("workers") or []
            ],
        }

    def check_workers(
        self,
        config: dict[str, Any],
        *,
        timeout: float,
    ) -> dict[str, Any]:
        workers = [dict(worker) for worker in config.get("workers") or []]
        results = []
        for worker in workers:
            try:
                results.append(check_worker_health(worker["url"], timeout=timeout))
            except Exception as exc:  # noqa: BLE001
                results.append(
                    {
                        "env_id": worker.get("env_id"),
                        "url": worker.get("url"),
                        "ok": False,
                        "error": str(exc),
                    }
                )
        by_url = {result["url"]: result for result in results}
        rows = []
        for worker in workers:
            result = by_url[worker["url"]]
            rows.append(
                [
                    worker.get("env_id"),
                    worker.get("url"),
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
        env_cfg = plan.config.get("env") or {}
        supervisor = (env_cfg.get("ue") or {}).get("worker_supervisor") or {}
        if not plan.supervisor_url:
            raise ValueError(
                "env.ue.worker_supervisor.url is required for readiness "
                "orchestration"
            )

        started_services = False
        started_ue = False
        try:
            if bool(supervisor.get("start_services", False)):
                post_worker_control(plan.supervisor_url, "start_services", plan.worker_payload)
                started_services = True
            wait_for_workers_ready(
                plan.worker_urls,
                timeout=float(
                    service_timeout or supervisor.get("service_ready_timeout", 60.0)
                ),
                poll_interval=float(supervisor.get("ready_poll_interval", 1.0)),
                request_timeout=request_timeout,
                require_ue_ready=False,
            )
            if not service_only:
                for worker in plan.config.get("workers") or []:
                    worker_url = str(worker.get("url", "")).strip()
                    if worker_url:
                        post_worker_control(worker_url, "start", self.worker_start_payload(plan, worker))
                started_ue = True
                wait_for_workers_ready(
                    plan.worker_urls,
                    timeout=float(timeout or supervisor.get("ue_ready_timeout", 180.0)),
                    poll_interval=float(supervisor.get("ready_poll_interval", 1.0)),
                    request_timeout=request_timeout,
                    require_ue_ready=True,
                )
            return {
                "ok": True,
                "config": str(plan.config_path),
                "backend": self.name,
                "supervisor_url": plan.supervisor_url,
                "workers": plan.worker_urls,
                "service_started": started_services,
                "ue_started": started_ue,
                "shutdown_after_check": bool(shutdown_after_check),
            }
        finally:
            if shutdown_after_check:
                self.stop_workers(
                    plan,
                    services=bool(supervisor.get("stop_services_on_close", False)),
                    raise_on_error=False,
                )

    def stop_workers(
        self,
        plan: Any,
        *,
        services: bool,
        raise_on_error: bool,
    ) -> dict[str, Any]:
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
                        "error": "missing env.ue.worker_supervisor.url",
                    }
                )
            else:
                try:
                    post_worker_control(plan.supervisor_url, "stop_services", plan.worker_payload)
                    stopped_services = True
                except Exception as exc:  # noqa: BLE001
                    errors.append(
                        {"supervisor_url": plan.supervisor_url, "error": str(exc)}
                    )
        if errors and raise_on_error:
            raise RuntimeError(f"failed to stop {self.name} workers: {errors}")
        return {
            "ok": not errors,
            "config": str(plan.config_path),
            "backend": self.name,
            "stopped_workers": stopped_workers,
            "stopped_services": stopped_services,
            "errors": errors,
        }

    def should_check_readiness(self, plan: Any) -> bool:
        return bool(plan.worker_urls and plan.supervisor_url)

    def worker_supervisor_payload(self, config: dict[str, Any]) -> dict[str, Any]:
        supervisor = ((config.get("env") or {}).get("ue") or {}).get("worker_supervisor") or {}
        return build_supervisor_payload(config.get("workers") or [], supervisor)

    def worker_start_payload(self, plan: Any, worker: dict[str, Any]) -> dict[str, Any]:
        env_cfg = plan.config.get("env") or {}
        ue_cfg = env_cfg.get("ue") or {}
        gateway_port = int(ue_cfg.get("gateway_port", 5810))
        gateway_url = str(
            ue_cfg.get("gateway_url", f"http://127.0.0.1:{gateway_port}")
        )
        return build_start_payload(
            worker,
            gateway_url=gateway_url.format(port=gateway_port, seed_offset=0),
            model_max_chunks=plan.model_max_chunks,
        )


def _worker_slot_count(worker: Mapping[str, Any]) -> int:
    return int(worker.get("slots_per_worker", 1))


def _eval_rollout_epoch(config: dict[str, Any]) -> int:
    value = int((config.get("algorithm") or {}).get("eval_rollout_epoch", 1))
    if value <= 0:
        raise ValueError("algorithm.eval_rollout_epoch must be positive")
    return value


def _worker_obs_cfg(value: Any) -> dict[str, Any]:
    cfg = dict(value or {})
    cfg.setdefault("save_windows_observations", False)
    cfg.setdefault("save_windows_rgb", False)
    cfg.setdefault("save_windows_depth", False)
    cfg.setdefault("windows_image_views", ["front"])
    cfg.setdefault("image_save_interval", 1)
    return cfg


def _load_dataset(env: dict[str, Any]) -> UETaskDataset:
    enactive_root = Path(__file__).resolve().parents[4]
    navbench_root = enactive_root / "benchmarks" / "UE-Navigation-Benchmark"
    return UETaskDataset(
        navbench_root,
        enactive_root / "data" / "datasets" / "eval" / "navbench",
        dataset_id=str(env["dataset_id"]),
        task_type=_TASK_TYPE,
        split=str(env["split"]),
    )


def _supervisor_url(env_cfg: dict[str, Any]) -> str | None:
    supervisor = env_cfg.get("worker_supervisor") or {}
    url = str(supervisor.get("url", "")).strip().rstrip("/")
    return url or None
