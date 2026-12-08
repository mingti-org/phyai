"""Cobot backend registration. Robot I/O and calibration remain in simulator."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import math
from pathlib import Path
from typing import Any

from enactive.training.rl.backends.base import EnvConfigPair
from enactive.training.rl.common.source_config import source_mapping


class AgxCobotBackend:
    name = "agx_cobot"

    def rlt_feature_contract(self, config, *, root, manifest, action_dim):
        from enactive.core.checkpoint.metadata import load_checkpoint_vla_metadata, load_joint_position_action_contract
        from enactive.runtime.simulator.agx_cobot.calibration import rlt_action_encoding
        from enactive.training.rl.common.rlt_feature_contract import check_joint_execution_coordinates, episode_action_encoding

        if action_dim != 14:
            raise ValueError("Cobot requires the complete 14-dimensional dual-arm action contract")
        contract = load_joint_position_action_contract(root, manifest)
        if manifest["runtime"].get("trajectory_representation") != "absolute_target":
            raise ValueError("Cobot RLT requires an absolute-target feature checkpoint")
        if contract is None or contract.reference_frame != "master":
            raise ValueError("RLT gateway requires a declared master-frame joint action contract")
        if contract.representation != "absolute_target":
            raise ValueError("RLT gateway requires absolute-target joint actions")
        cfg = config["env"][self.name]
        calibration = cfg.get("calibration")
        if cfg.get("mode", "gateway") != "mock" and (not calibration or not Path(calibration).is_file()):
            raise ValueError("Live RLT requires an existing master-to-puppet calibration")
        settings = source_mapping(episode_action_encoding(config, self.name), "Cobot action_encoding",
                                  keys=("version", "joint_delta_scale", "gripper_range"))
        encoding = rlt_action_encoding({"version": "chunk_anchor_v1", **settings}, calibration_path=calibration)
        units = ["rad" if relative else "m" for relative in encoding["delta_mask"]]
        joint = (load_checkpoint_vla_metadata(root, manifest) or {}).get("joint_position", {})
        check_joint_execution_coordinates(joint, contract, encoding, units)
        return {"action_encoding": encoding, "proprio_dim": 14, "actor_output_activations": ["tanh"],
                "action_units": units, "source_to_robot_calibrated": bool(calibration)}

    def validate_config(self, config, *, common):
        from enactive.core.checkpoint.policy_loader import validate_loadable_policy_checkpoint

        if common.get("algorithm") != "rlt_ac":
            raise ValueError("The Cobot RL backend currently supports rlt_ac")
        root = Path(config["model"]["model_path"]).expanduser()
        manifest = validate_loadable_policy_checkpoint(root)
        feature = self.rlt_feature_contract(config, root=root, manifest=manifest, action_dim=common["action_dim"])
        cfg = source_mapping(config["env"].get(self.name, {}), "env.agx_cobot", keys="""
            mode gateway_url motion_enabled instruction max_episode_steps dashboard_port request_timeout
            action_continuity_max_delta robot_config calibration handover_max_wait_s control_lost_max_s
            handover_snapshot_max_age_s accept_sync_notifications seed mock_outcome action_encoding
        """.split())
        if not isinstance(cfg.get("instruction"), str) or not cfg["instruction"].strip():
            raise ValueError("env.agx_cobot.instruction must be an explicit nonempty task")
        mode = cfg.get("mode", "gateway")
        if mode not in {"gateway", "mock"}:
            raise ValueError("env.agx_cobot.mode must be gateway or mock")
        if type(cfg.get("motion_enabled", False)) is not bool:
            raise ValueError("motion_enabled must be an explicit YAML boolean")
        if mode == "mock" and cfg.get("motion_enabled", False):
            raise ValueError("Mock environments cannot enable robot motion")
        if mode == "gateway" and not str(cfg.get("gateway_url", "")).startswith(("http://", "https://")):
            raise ValueError("Cobot requires an explicit gateway_url")
        limit = float(cfg.get("action_continuity_max_delta", 0.5))
        if not 0 < limit <= 0.5:
            raise ValueError("Cobot action continuity limit must be positive and must not exceed 0.5")
        maximum = int(cfg.get("max_episode_steps", 300))
        if maximum < 1:
            raise ValueError("max_episode_steps must be positive")
        for key, default in (("handover_max_wait_s", None), ("control_lost_max_s", 10.0),
                             ("handover_snapshot_max_age_s", 1.0)):
            value = cfg.get(key, default)
            if value is None and key == "handover_max_wait_s":
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"env.agx_cobot.{key} must be positive and finite")
        if type(cfg.get("accept_sync_notifications", False)) is not bool:
            raise ValueError("accept_sync_notifications must be a YAML boolean")
        if mode == "gateway" and not Path(str(cfg.get("robot_config", ""))).is_file():
            raise ValueError("Live RLT requires an existing robot_config")
        if mode == "gateway":
            from enactive.runtime.simulator.agx_cobot.client import load_agx_cobot_config
            robot = load_agx_cobot_config(cfg["robot_config"])
            if cfg.get("accept_sync_notifications", False) and not robot.controller:
                raise ValueError("sync notifications require an external controller")
        return {
            "backend": self.name,
            "environment_mode": mode,
            "max_episode_steps": maximum,
            **feature,
        }

    def validate_execution_guard(self, spec: Mapping[str, Any]) -> None:
        from enactive.training.rl.env_workers.agx_cobot import validate_execution_guard

        validate_execution_guard(spec)

    def build_environment(self, config: dict[str, Any]) -> Any:
        from enactive.training.rl.env_workers.agx_cobot import CobotRLEnvironment

        return CobotRLEnvironment(config)

    def build_rlinf_envs(self, config, *, context):
        cfg = dict(config["env"][self.name])
        cfg.pop("action_encoding", None)
        cfg.setdefault("mode", "gateway")
        cfg.setdefault("motion_enabled", False)
        cfg.setdefault("action_continuity_max_delta", 0.5)
        cfg["max_episode_steps"] = context.summary["max_episode_steps"]
        cfg["run_metadata"] = context.run_metadata
        identity = {"protocol_version": 3}
        if cfg["mode"] != "mock":
            for key in ("robot_config", "calibration"):
                identity[key + "_sha256"] = hashlib.sha256(Path(cfg[key]).expanduser().read_bytes()).hexdigest()
        cfg["contract_identity"] = identity
        cfg["episode_contract"] = {
            key: cfg[key] for key in ("mode", "instruction", "max_episode_steps", "action_continuity_max_delta")
        }
        cfg["episode_contract"].update({
            "handover_max_wait_s": cfg.get("handover_max_wait_s"),
            "control_lost_max_s": cfg.get("control_lost_max_s", 10.0),
            "handover_snapshot_max_age_s": cfg.get("handover_snapshot_max_age_s", 1.0),
        })
        return EnvConfigPair(train=cfg, eval=dict(cfg))

    def env_worker_class(self):
        from enactive.training.rl.rlinf.rlt_workers import EnactiveRLTEnvWorker

        return EnactiveRLTEnvWorker

    def validate_rlinf_config(self, cfg):
        if int(cfg.cluster.num_nodes) != 1:
            raise ValueError("Cobot requires one local robot worker")

    def plan_metadata(self, *, config, summary, generated_config):
        robot = config["env"][self.name]
        return {
            "worker_urls": [robot["gateway_url"]] if robot.get("mode", "gateway") == "gateway" else [],
            "model_max_chunks": (summary["max_episode_steps"] + summary["chunk_size"] - 1) // summary["chunk_size"],
        }

    def describe_plan(self, plan):
        robot = plan.config["env"][self.name]
        return {
            "task": robot["instruction"],
            "manual_reset": True,
            "motion_enabled": robot.get("motion_enabled", False),
        }

    def check_workers(self, config, *, timeout=5.0):
        cfg = config["env"][self.name]
        if cfg.get("mode", "gateway") == "mock":
            return {"ok": True, "headers": ["WORKER", "OK"], "rows": [["mock", True]], "workers": []}
        from enactive.runtime.simulator.agx_cobot.gateway_client import AgxCobotGatewayClient

        client = AgxCobotGatewayClient(cfg["gateway_url"], timeout=timeout)
        health = client.health()
        ok = bool(health.get("ok")) and int(health.get("protocol_version", 0)) == 3
        return {"ok": ok, "headers": ["WORKER", "OK"], "rows": [[cfg["gateway_url"], ok]], "workers": [health]}

    def should_check_readiness(self, plan):
        return True

    def ensure_ready(self, plan, **kwargs):
        result = self.check_workers(plan.config, timeout=kwargs.get("request_timeout", 5.0))
        if not result["ok"]:
            raise RuntimeError("Cobot requires gateway protocol v3 with execution receipts")
        return result

    def stop_workers(self, plan, *, services=False, raise_on_error=False):
        # The training session revokes only its own episode in its finally
        # block. CLI cleanup must not stop another process's ROS services.
        return {"ok": True, "errors": [], "stopped": []}
