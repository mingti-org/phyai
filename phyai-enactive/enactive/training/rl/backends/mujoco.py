"""MuJoCo RLT episodes through the registered native simulator profiles."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from enactive.training.rl.backends.base import EnvBuildContext, EnvConfigPair
from enactive.training.rl.common.source_config import source_mapping


class MuJoCoBackend:
    name = "mujoco"

    def rlt_feature_contract(self, config, *, root, manifest, action_dim):
        from enactive.modeling.models.common.rlt_action import RLTActionEncoding
        from enactive.training.rl.common.rlt_feature_contract import episode_action_encoding

        if manifest["runtime"].get("trajectory_representation") != "step_delta":
            raise ValueError("MuJoCo direct-control RLT requires a step-delta checkpoint")
        settings = source_mapping(episode_action_encoding(config, self.name), "MuJoCo action_encoding",
                                  keys=("version", "scale", "center", "source_to_robot_scale", "source_to_robot_offset"))
        encoding = {"version": "direct_affine_v1", **settings}
        if encoding["version"] != "direct_affine_v1":
            raise ValueError("MuJoCo native actions require direct_affine_v1 action_encoding")
        RLTActionEncoding(action_dim, encoding)
        proprio = config["env"][self.name].get("proprio_dim")
        if type(proprio) is not int or proprio < 1:
            raise ValueError("env.mujoco.proprio_dim must be a positive integer")
        return {"proprio_dim": proprio, "action_encoding": encoding}

    def validate_config(self, config: dict[str, Any], *, common: dict[str, Any]) -> dict[str, Any]:
        from enactive.core.checkpoint.policy_loader import validate_loadable_policy_checkpoint

        if common["algorithm"] != "rlt_ac":
            raise ValueError("MuJoCo RL currently supports rlt_ac")
        cfg = source_mapping(config["env"].get(self.name, {}), "env.mujoco", keys="""
            env_profile env_config env_root env_python env_variant proprio_dim num_episodes trials_per_task
            max_episode_steps seed repeat_episodes action_encoding
        """.split())
        for key in ("env_profile", "env_config", "env_root", "env_python"):
            if not isinstance(cfg.get(key), str) or not cfg[key].strip():
                raise ValueError(f"env.mujoco.{key} must be explicit and nonempty")
        if not Path(cfg["env_root"]).expanduser().is_dir():
            raise ValueError("env.mujoco.env_root must be an existing native SDK directory")
        if not Path(cfg["env_python"]).expanduser().is_file():
            raise ValueError("env.mujoco.env_python must be an existing interpreter")
        for key in ("proprio_dim", "num_episodes", "trials_per_task", "max_episode_steps"):
            if type(cfg.get(key)) is not int or cfg[key] <= 0:
                raise ValueError(f"env.mujoco.{key} must be a positive integer")
        if type(cfg.get("seed")) is not int or cfg["seed"] < 0:
            raise ValueError("env.mujoco.seed must be a nonnegative integer")
        if type(cfg.get("repeat_episodes", False)) is not bool:
            raise ValueError("env.mujoco.repeat_episodes must be a boolean")
        if cfg.get("repeat_episodes") and config.get("training", {}).get("max_episodes", -1) <= 0:
            raise ValueError("Repeated simulator episodes require a finite training.max_episodes")
        root = Path(config["model"]["model_path"]).expanduser()
        manifest = validate_loadable_policy_checkpoint(root)
        return {
            "backend": self.name,
            "environment_mode": "native",
            "max_episode_steps": cfg["max_episode_steps"],
            **self.rlt_feature_contract(config, root=root, manifest=manifest, action_dim=common["action_dim"]),
        }

    def build_rlinf_envs(self, config: dict[str, Any], *, context: EnvBuildContext) -> EnvConfigPair:
        cfg = dict(config["env"][self.name])
        cfg.pop("action_encoding", None)
        cfg.update(
            mode="native",
            action_dim=context.summary["action_dim"],
            chunk_size=context.summary["chunk_size"],
            run_metadata=context.run_metadata,
        )
        cfg["contract_identity"] = {
            "backend": self.name,
            "protocol": "native_action_input_v1",
            "env_root": str(Path(cfg["env_root"]).expanduser().resolve()),
            "env_python": str(Path(cfg["env_python"]).expanduser().absolute()),
        }
        cfg["episode_contract"] = {
            key: cfg[key]
            for key in (
                "env_profile",
                "env_config",
                "proprio_dim",
                "action_dim",
                "chunk_size",
                "num_episodes",
                "trials_per_task",
                "max_episode_steps",
                "seed",
            )
        }
        cfg["episode_contract"]["env_variant"] = cfg.get("env_variant", "")
        if cfg.get("repeat_episodes"):
            cfg["episode_contract"]["repeat_episodes"] = True
        return EnvConfigPair(train=cfg, eval=dict(cfg))

    def build_environment(self, config: dict[str, Any]) -> Any:
        from enactive.training.rl.env_workers.mujoco import MuJoCoRLEnvironment

        return MuJoCoRLEnvironment(config)

    def env_worker_class(self) -> Any:
        from enactive.training.rl.rlinf.rlt_workers import EnactiveRLTEnvWorker

        return EnactiveRLTEnvWorker

    def validate_rlinf_config(self, cfg: Any) -> None:
        if int(cfg.cluster.num_nodes) != 1:
            raise ValueError("MuJoCo RLT requires one local native environment worker")

    def plan_metadata(
        self, *, config: dict[str, Any], summary: dict[str, Any], generated_config: dict[str, Any]
    ) -> dict[str, Any]:
        return {
            "worker_urls": [],
            "model_max_chunks": (summary["max_episode_steps"] + summary["chunk_size"] - 1) // summary["chunk_size"],
        }

    def describe_plan(self, plan: Any) -> dict[str, Any]:
        cfg = plan.config["env"][self.name]
        return {"task": cfg["env_config"], "manual_reset": False, "native_profile": cfg["env_profile"]}

    def check_workers(self, config: dict[str, Any], *, timeout: float = 5.0) -> dict[str, Any]:
        del config, timeout
        return {
            "ok": False,
            "headers": ["WORKER", "OK"],
            "rows": [],
            "workers": [],
            "status": "unverified",
            "error": "MuJoCo workers are not externally probeable before RLinf starts; readiness is unverified",
        }

    def ensure_ready(self, plan: Any, **kwargs: Any) -> dict[str, Any]:
        # The environment worker owns its isolated native subprocess lifecycle.
        return self.check_workers(plan.config)

    def should_check_readiness(self, plan: Any) -> bool:
        del plan
        return False

    def stop_workers(self, plan: Any, *, services: bool = False, raise_on_error: bool = False) -> dict[str, Any]:
        return {"ok": True, "errors": [], "stopped": []}
