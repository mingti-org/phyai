"""Original batched ManiSkill environment behind the RL backend registry."""

from copy import deepcopy
from typing import Any

from enactive.training.rl.backends.base import EnvBuildContext, EnvConfigPair


class ManiSkillBackend:
    name = "maniskill"
    rlt_execution = "native_batched"

    def validate_config(self, config: dict[str, Any], *, common: dict[str, Any]) -> dict[str, Any]:
        if common.get("algorithm") != "rlt_ac":
            raise ValueError("ManiSkill backend currently supports batched RLT")
        for side in ("train", "eval"):
            cfg = config["env"][side]
            if cfg.get("env_type") != "maniskill_rlt" or cfg.get("wrap_obs_mode") != "rlt_openpi_joint":
                raise ValueError("ManiSkill RLT requires its original joint observation wrapper")
            for key in ("total_num_envs", "max_episode_steps", "max_steps_per_rollout_epoch", "rollout_epoch"):
                if type(cfg.get(key)) is not int or cfg[key] <= 0:
                    raise ValueError(f"env.{side}.{key} must be a positive integer")
            if cfg.get("auto_reset") is not False or cfg.get("ignore_terminations") is not False:
                raise ValueError("The paired ManiSkill contract requires persistent terminal states")
            if cfg.get("reward_mode") != "only_success" or cfg.get("use_rel_reward", False):
                raise ValueError("The paired ManiSkill contract requires only-success rewards")
            if cfg["init_params"].get("control_mode") != "pd_joint_delta_pos":
                raise ValueError("ManiSkill RLT requires pd_joint_delta_pos controller commands")
            if cfg.get("action_dim") != 8 or cfg.get("num_action_chunks") != common["chunk_size"]:
                raise ValueError("ManiSkill physical action/chunk dimensions differ from the actor")
            switch = cfg.get("rlt_policy_switch", {})
            if not switch.get("enable") or switch.get("expert_takeover", {}).get("enable", False):
                raise ValueError("Batched ManiSkill requires the explicit no-expert critical-phase route")
            if (
                switch.get("task_mode") != "full_task"
                or switch.get("trigger_mode") != "auto"
                or not switch.get("latch_until_done")
            ):
                raise ValueError("Batched ManiSkill requires the original full-task automatic critical latch")
            if cfg["max_steps_per_rollout_epoch"] % common["chunk_size"]:
                raise ValueError("Native rollout window must contain complete command chunks")
        return {
            "backend": self.name,
            "environment_mode": "native",
            "proprio_dim": 9,
            "max_episode_steps": config["env"]["train"]["max_episode_steps"],
        }

    def build_rlinf_envs(self, config: dict[str, Any], *, context: EnvBuildContext) -> EnvConfigPair:
        return EnvConfigPair(train=deepcopy(config["env"]["train"]), eval=deepcopy(config["env"]["eval"]))

    def env_worker_class(self) -> Any:
        from rlinf.workers.env.env_worker import EnvWorker

        return EnvWorker

    def validate_rlinf_config(self, cfg: Any) -> None:
        self.validate_config(cfg, common={"algorithm": "rlt_ac", "chunk_size": int(cfg.actor.model.num_action_chunks)})

    def plan_metadata(
        self,
        *,
        config: dict[str, Any],
        summary: dict[str, Any],
        generated_config: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "worker_urls": [],
            "model_max_chunks": config["env"]["train"]["max_steps_per_rollout_epoch"] // summary["chunk_size"],
        }

    def describe_plan(self, plan: Any) -> dict[str, Any]:
        return {
            "task": plan.config["env"]["train"]["init_params"]["id"],
            "native_profile": "maniskill_rlt",
            "manual_reset": False,
        }

    def check_workers(self, config: dict[str, Any], *, timeout: float = 5.0) -> dict[str, Any]:
        del config, timeout
        return {
            "ok": False,
            "headers": ["WORKER", "OK"],
            "rows": [],
            "workers": [],
            "scope": "Native workers are constructed inside the requested RLinf job",
            "status": "unverified",
            "error": "ManiSkill workers are not externally probeable before RLinf starts; readiness is unverified",
        }

    def ensure_ready(self, plan: Any, **kwargs: Any) -> dict[str, Any]:
        return self.check_workers(plan.config)

    def should_check_readiness(self, plan: Any) -> bool:
        del plan
        return False

    def stop_workers(self, plan: Any, **kwargs: Any) -> dict[str, Any]:
        return {"ok": True, "errors": [], "stopped": []}
