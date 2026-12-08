"""ARX RLT registration and episode contracts for the resident executor."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np

from enactive.core.common.joint_action import openpi_bimanual_joint_delta_mask
from enactive.runtime.simulator.arx import load_arx_config
from enactive.runtime.simulator.arx_rlt import ARX_RLT_PROTOCOL, read_executor_token, validate_executor_url
from enactive.training.rl.backends.base import EnvConfigPair, MEASURED_CRITIC_ACTION
from enactive.training.rl.common.source_config import source_mapping


OUTCOMES = ("success", "failure", "discard")
_ENV_FIELDS = (
    "mode executor_url executor_token_file robot_config motion_enabled instruction max_episode_steps "
    "dashboard_port request_timeout mock_outcome vla_rtc_mode human_recording action_encoding"
).split()


def action_encoding(config):
    from enactive.modeling.models.common.rlt_action import validate_actor_output_activation

    settings = source_mapping(
        config, "ARX action_encoding",
        keys=("version", "joint_delta_scale", "gripper_ranges_rad", "output_activation"),
    )
    if settings.get("version", "chunk_anchor_v1") != "chunk_anchor_v1":
        raise ValueError("ARX requires chunk_anchor_v1 action encoding")
    output_activation = validate_actor_output_activation(settings)
    joints = np.asarray(settings.get("joint_delta_scale"), dtype=np.float64)
    grippers = np.asarray(settings.get("gripper_ranges_rad"), dtype=np.float64)
    if joints.shape != (12,) or not np.isfinite(joints).all() or (joints <= 0).any():
        raise ValueError("ARX requires 12 positive joint_delta_scale values in radians")
    if grippers.shape != (2, 2) or not np.isfinite(grippers).all() or (grippers[:, 1] <= grippers[:, 0]).any():
        raise ValueError("ARX requires independent increasing left/right gripper_ranges_rad")

    mask = list(openpi_bimanual_joint_delta_mask(14))
    scale, center = np.ones(14), np.zeros(14)
    scale[mask] = joints
    scale[[6, 13]] = grippers[:, 1] / 2 - grippers[:, 0] / 2
    center[[6, 13]] = grippers[:, 0] / 2 + grippers[:, 1] / 2
    if (scale > np.finfo(np.float32).max).any() or (np.abs(center) > np.finfo(np.float32).max).any():
        raise ValueError("ARX action encoding must fit float32")
    if (scale.astype(np.float32) == 0).any():
        raise ValueError("ARX action encoding scale must be positive in float32")
    return {
        "version": "chunk_anchor_v1",
        "delta_mask": mask,
        "scale": scale.tolist(),
        "center": center.tolist(),
        "source_to_robot_scale": [1.0] * 14,
        "source_to_robot_offset": [0.0] * 14,
        "gripper_unit": "rad",
        **({"output_activation": output_activation} if output_activation != "tanh" else {}),
    }


def _required_file(cfg, key):
    value = cfg.get(key)
    if not isinstance(value, (str, Path)) or not str(value).strip() or not Path(value).expanduser().is_file():
        raise ValueError(f"ARX requires an existing env.arx.{key} file")
    return Path(value).expanduser().resolve()


def _robot_identity(cfg):
    identity = {"protocol": ARX_RLT_PROTOCOL}
    if cfg.get("mode", "executor") == "executor":
        path = _required_file(cfg, "robot_config")
        contents = path.read_bytes()
        profile = load_arx_config(path)
        if path.read_bytes() != contents:
            raise ValueError("ARX robot_config changed during validation")
        identity.update(robot_config_sha256=hashlib.sha256(contents).hexdigest(), model_hz=profile.model_hz)
    return identity


def executor_health_error(health, identity, *, chunk_size, motion_enabled, leased=False):
    """Return the reason a health or claim response cannot authorize this run."""
    if not isinstance(health, dict):
        return "ARX executor health is missing"
    for key, expected in {**identity, "chunk_size": chunk_size}.items():
        if health.get(key) != expected or isinstance(health.get(key), bool):
            return f"ARX executor {key} differs from the training contract"
    if health.get("motion_enabled") is not motion_enabled:
        return "ARX executor motion_enabled differs from the training contract"
    for key, expected in (("leased", leased), ("active", False), ("teaching", False)):
        if health.get(key) is not expected:
            return f"ARX executor requires {key}={str(expected).lower()}"
    if motion_enabled and health.get("continuation_supported") is False:
        return "ARX executor must support current-pose continuation"
    return None


class ArxBackend:
    name = "arx"

    def rlt_feature_contract(self, config, *, root, manifest, action_dim):
        from enactive.core.checkpoint.metadata import load_checkpoint_vla_metadata
        from enactive.core.common.joint_action import joint_position_action_contract_from_metadata
        from enactive.training.rl.common.rlt_feature_contract import check_joint_execution_coordinates, episode_action_encoding

        encoding = action_encoding(episode_action_encoding(config, self.name))
        metadata = load_checkpoint_vla_metadata(root, manifest) or {}
        joint = source_mapping(metadata.get("joint_position") or {}, "checkpoint joint_position")
        contract = joint_position_action_contract_from_metadata(metadata)
        if (
            joint.get("robot_type") != "ARX_X5" or action_dim != 14
            or contract is None or contract.action_dim != 14 or contract.reference_frame != "robot"
            or contract.representation != manifest["runtime"].get("trajectory_representation")
            or (not contract.is_absolute_target and contract.delta_mask != tuple(encoding["delta_mask"]))
        ):
            raise ValueError("ARX requires the checkpoint's robot-frame ARX_X5 joint-position contract")
        units = ["rad"] * action_dim
        check_joint_execution_coordinates(joint, contract, encoding, units)
        return {"action_encoding": encoding, "proprio_dim": 14, "action_units": units}

    def validate_config(self, config, *, common):
        from enactive.core.checkpoint.policy_loader import validate_loadable_policy_checkpoint
        from enactive.training.rl.common.rlt_arx_replay import ARX_REPLAY_SEMANTICS, EXECUTED_CRITIC_ACTION
        from enactive.training.rl.common.rlt_schedule import validate_vla_warmup
        from enactive.training.rl.common.rlt_phase_rtc import phase_replay_options

        if common.get("algorithm") != "rlt_ac" or common.get("action_dim") != 14:
            raise ValueError("ARX requires rlt_ac with the 14-dimensional joint contract")
        cfg = source_mapping(config["env"].get(self.name), "env.arx", keys=_ENV_FIELDS)
        if not isinstance(cfg.get("instruction"), str) or not cfg["instruction"].strip():
            raise ValueError("env.arx.instruction must be an explicit nonempty task")
        mode = cfg.get("mode", "executor")
        if mode not in ("executor", "mock"):
            raise ValueError("env.arx.mode must be executor or mock")
        motion = cfg.get("motion_enabled", False)
        if type(motion) is not bool:
            raise ValueError("env.arx.motion_enabled must be a YAML boolean")
        limit = cfg.get("max_episode_steps", 1200)
        if type(limit) is not int or limit < 1:
            raise ValueError("env.arx.max_episode_steps must be a positive integer")
        port = cfg.get("dashboard_port", 0)
        if type(port) is not int or not 0 <= port <= 65535:
            raise ValueError("env.arx.dashboard_port must be in [0, 65535]")
        timeout = cfg.get("request_timeout", 30.0)
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("env.arx.request_timeout must be positive and finite")

        training = config.get("training") or {}
        measured_critic = training.get("critic_use_measured_positions", False)
        if type(measured_critic) is not bool:
            raise ValueError("training.critic_use_measured_positions must be a YAML boolean")
        rollout_mode = common.get("mode", "observe")
        if mode == "mock":
            if motion:
                raise ValueError("ARX mock cannot enable motion")
            if "mock_outcome" in cfg and cfg["mock_outcome"] not in OUTCOMES:
                raise ValueError("env.arx.mock_outcome must be success, failure or discard")
        else:
            if not isinstance(cfg.get("executor_url"), str):
                raise ValueError("ARX requires an explicit loopback executor_url")
            validate_executor_url(cfg["executor_url"])
            read_executor_token(_required_file(cfg, "executor_token_file"))
            if "mock_outcome" in cfg:
                raise ValueError("env.arx.mock_outcome requires mock mode")
            if motion != (rollout_mode != "observe"):
                raise ValueError("Set motion_enabled=false for live ARX observe and true for vla or train")
            if motion and not port:
                raise ValueError("Live ARX motion requires dashboard_port for explicit operator control")
            if (
                rollout_mode == "train"
                and not training.get("actor_init_dir")
                and validate_vla_warmup(training) is None
            ):
                raise ValueError("Live ARX training requires training.actor_init_dir or explicit training.vla_warmup")

        root = Path(config["model"]["model_path"]).expanduser()
        manifest = validate_loadable_policy_checkpoint(root)
        feature = self.rlt_feature_contract(config, root=root, manifest=manifest, action_dim=common["action_dim"])
        human = None
        robot = _robot_identity(cfg)
        if "human_recording" in cfg or "human_critic" in training or "human_bc" in training:
            from enactive.data.dagger.arx_recording import RECORDING_HZ, recording_settings
            from enactive.training.rl.common.rlt_arx_human import human_replay_contract

            if "human_recording" not in cfg:
                raise ValueError("ARX human replay requires env.arx.human_recording")
            human = human_replay_contract(training.get("human_critic", {}), training.get("human_bc", {}), feature["action_encoding"])
            if mode != "executor" or rollout_mode == "observe":
                raise ValueError("ARX independent corrections require a live collection recipe")
            recording = recording_settings(cfg.get("human_recording"))
            if Path(recording["token_file"]).read_text().strip() == read_executor_token(
                _required_file(cfg, "executor_token_file")
            ):
                raise ValueError("ARX human recorder and executor must use independent credentials")
            profile = load_arx_config(_required_file(cfg, "robot_config"))
            if robot["model_hz"] != RECORDING_HZ or not profile.teaching_interface or set(profile.enabled_arms) != {"left", "right"}:
                raise ValueError("ARX independent replay requires an explicit bimanual 30 Hz teaching profile")
            if config["algorithm"].get("bc_group_weights"):
                raise ValueError("Grouped reference BC does not support ARX human corrections")
        phases = phase_replay_options(
            training, cfg.get("vla_rtc_mode", "off"), checkpoint=root,
            chunk=common["chunk_size"], horizon=manifest["runtime"]["action_horizon"],
        )
        if phases is not None and rollout_mode == "observe":
            raise ValueError("ARX phased replay requires a collecting rollout mode")
        return {
            "backend": self.name,
            "environment_mode": mode,
            "max_episode_steps": limit,
            **feature,
            "arx_identity": robot,
            "replay_semantics": ARX_REPLAY_SEMANTICS,
            "critic_action": MEASURED_CRITIC_ACTION if measured_critic else EXECUTED_CRITIC_ACTION,
            **({"phased_replay": phases} if phases is not None else {}),
            **({"human_critic": human} if human is not None else {}),
        }

    def build_rlinf_envs(self, config, *, context):
        from enactive.training.rl.common.rlt_journal import PAIRED_TERMINAL_EVIDENCE

        cfg = dict(config["env"][self.name])
        cfg.setdefault("mode", "executor")
        cfg.setdefault("motion_enabled", False)
        if cfg["mode"] == "executor":
            cfg["executor_url"] = validate_executor_url(cfg["executor_url"])
            for key in ("robot_config", "executor_token_file"):
                cfg[key] = str(_required_file(cfg, key))
        if context.summary.get("human_critic"):
            from enactive.data.dagger.arx_recording import recording_settings

            cfg["human_recording"] = recording_settings(cfg["human_recording"])
            cfg["human_critic"] = context.summary["human_critic"]
        cfg.update(
            max_episode_steps=context.summary["max_episode_steps"],
            contract_identity=context.summary["arx_identity"],
            run_output_dir=str(context.run_output_dir),
            run_metadata=context.run_metadata,
            checkpoint=str(Path(config["model"]["model_path"]).expanduser().resolve()),
            chunk_size=context.summary["chunk_size"],
            action_encoding=context.summary["action_encoding"],
        )
        cfg["episode_contract"] = {
            "terminal_semantics": PAIRED_TERMINAL_EVIDENCE,
            **{key: cfg[key] for key in ("mode", "instruction", "max_episode_steps", "motion_enabled")},
        }
        if "mock_outcome" in cfg:
            cfg["episode_contract"]["mock_outcome"] = cfg["mock_outcome"]
        if phases := context.summary.get("phased_replay"):
            cfg["phased_replay"] = phases
            cfg["episode_contract"]["phased_replay"] = phases
        return EnvConfigPair(train=cfg, eval=dict(cfg))

    def build_environment(self, config):
        from enactive.training.rl.env_workers.arx import ArxRLEnvironment

        return ArxRLEnvironment(config)

    def env_worker_class(self):
        from enactive.training.rl.rlinf.rlt_workers import EnactiveRLTEnvWorker

        return EnactiveRLTEnvWorker

    def validate_rlinf_config(self, cfg):
        if int(cfg.cluster.num_nodes) != 1:
            raise ValueError("ARX requires a local single-node executor")

    def plan_metadata(self, *, config, summary, generated_config):
        cfg = config["env"][self.name]
        return {
            "worker_urls": [] if cfg.get("mode") == "mock" else [validate_executor_url(cfg["executor_url"])],
            "model_max_chunks": (summary["max_episode_steps"] + summary["chunk_size"] - 1) // summary["chunk_size"],
        }

    def describe_plan(self, plan):
        cfg = plan.config["env"][self.name]
        return {
            "task": cfg["instruction"],
            "manual_reset": True,
            "motion_enabled": cfg.get("motion_enabled", False),
        }

    def check_workers(self, config, *, timeout=5.0):
        cfg = config["env"][self.name]
        if cfg.get("mode") == "mock":
            return {"ok": True, "headers": ["WORKER", "OK", "DETAIL"], "rows": [["mock", True, ""]], "workers": []}
        from enactive.runtime.simulator.arx_rlt import ArxRLTClient
        from enactive.training.rl.common.rlt_phase_rtc import require_executor_phase_capabilities

        url = validate_executor_url(cfg["executor_url"])
        client = ArxRLTClient(url, token_file=_required_file(cfg, "executor_token_file"), timeout=timeout)
        health = client.health()
        error = executor_health_error(
            health,
            _robot_identity(cfg),
            chunk_size=int((config.get("rollout") or {}).get("chunk_size", 25)),
            motion_enabled=cfg.get("motion_enabled", False),
        )
        if error is None and (config.get("training") or {}).get("replay_scope") == "insertion_v1":
            try:
                require_executor_phase_capabilities(health, {
                    "rtc_delay": cfg.get("vla_rtc_mode") == "training_prefix",
                    "replay_stride": (config.get("training") or {}).get("replay_stride", 1),
                })
            except ValueError as exc:
                error = str(exc)
        if error is None and cfg.get("human_recording") and health.get("takeover_supported") is not True:
            error = "ARX human replay requires the executor teaching handoff capability"
        return {
            "ok": error is None,
            "headers": ["WORKER", "OK", "DETAIL"],
            "rows": [[url, error is None, error or ""]],
            "workers": [health],
        }

    def should_check_readiness(self, plan):
        return True

    def ensure_ready(self, plan, *, request_timeout=5.0, **kwargs):
        result = self.check_workers(plan.config, timeout=request_timeout)
        if not result["ok"]:
            raise RuntimeError(result["rows"][0][-1])
        return result

    def stop_workers(self, plan, *, services=False, raise_on_error=False):
        # The environment releases its own lease on close.
        return {"ok": True, "errors": [], "stopped": [], "stopped_workers": []}
