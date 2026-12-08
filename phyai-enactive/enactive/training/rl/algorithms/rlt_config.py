"""Validation and launch recipe for the single-GPU RLT actor-critic runtime."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import deepcopy
import math
from pathlib import Path
from typing import Any

from enactive.training.rl.common.rlt_feature_contract import frozen_feature_contract, positive_action_std
from enactive.training.rl.common.rlt_model_config import bind_episode_model, resolve_episode_model
from enactive.training.rl.backends.base import MEASURED_CRITIC_ACTION, RLTExecutionGuardBackend
from enactive.training.rl.common.rlt_schedule import (
    validate_actor_weight_schedule,
    validate_critic_lr_schedule,
    validate_utd_ratio,
    validate_vla_warmup,
)
from enactive.training.rl.common.source_config import reject_retired_fields, source_mapping


_ALGORITHM_DEFAULTS = {
    "gamma": 0.96,
    "tau": 0.005,
    "lr": 3e-4,
    "bc_weight": 5.0,
    "q_weight": 0.1,
    "reference_dropout_prob": 0.5,
    "clip_grad": 10.0,
}
_EPISODE_CRITIC_ACTOR_RATIO = 4
_EPISODE_SOURCE_FIELDS = {
    "model": "model_path config compute_precision parameter_precision",
    "rollout": "mode chunk_size num_inference_steps",
    "cluster": "num_nodes world_size component_placement",
    "algorithm": """
        name gamma tau lr bc_weight q_weight reference_dropout_prob clip_grad
        actor_lr critic_lr bc_prediction_source bc_target_source bc_rehearsal_fraction bc_group_weights
        critic_input_normalization critic_lr_schedule update_epoch rlt_schedule actor_weight_schedule
    """,
    "training": """
        output_dir experiment_name seed max_episodes observation_samples batch_size replay_episodes updates_per_episode
        critic_actor_ratio export_policy save_video wandb schedule replay_transitions checkpoint_keep_last min_replay_episodes
        online_q_warmup_updates online_ramp_updates online_exploration_max_scale actor_init_dir require_actor_init component_init_dir
        bc_rehearsal_cache journal_dir resume_dir resume_allow_schedule_change replay_import candidate_guard actor_update_bound
        actor_execution_guard vla_warmup utd_ratio critic_use_measured_positions replay_scope replay_stride
        human_critic human_bc
    """,
}


def _rlt_execution(config: Any) -> str:
    """Resolve the registered execution strategy without naming a backend in the runner."""

    contract = config.get("contract", {}) or {}
    declared = contract.get("execution") if hasattr(contract, "get") else None
    if declared:
        return str(declared)
    from enactive.training.rl.backends import get_backend_from_config

    return str(getattr(get_backend_from_config(config), "rlt_execution", "episode"))


def _source_execution(config: dict[str, Any]) -> str:
    source_mapping(config.get("contract", {}), "contract", keys=("execution",))
    source_mapping(config.get("env", {}), "env")
    strategy = _rlt_execution(config)
    if strategy not in _RLT_RUNNERS:
        raise ValueError(f"Unsupported RLT execution strategy: {strategy!r}")
    return strategy


def _validate_episode_source(config: dict[str, Any], backend: str) -> None:
    from enactive.training.rl.config import validate_component_placement_fields

    source_mapping(config, "", keys=(*_EPISODE_SOURCE_FIELDS, "env", "contract"))
    sections = {key: source_mapping(config.get(key, {}), key) for key in _EPISODE_SOURCE_FIELDS}
    training = sections["training"]
    algorithm = sections["algorithm"]
    reject_retired_fields(algorithm, "algorithm", {
        "gate": "RLT admission gates were removed.",
        "action_std": "Select model.config and set Model rlt_head.actor.action_std.",
        "output_activation": "Select model.config and set Model rlt_head.actor.output_activation.",
        "critic_input_projection": "Select model.config and set Model rlt_head.critic.input_projection.",
        "action_encoding": f"Use env.{backend}.action_encoding for physical coordinates and Model rlt_head.actor for structure.",
    })
    reject_retired_fields(training, "training", {
        key: "Use updates_per_episode. Offline actor initialization has its own training command."
        for key in ("warmup_updates_per_chunk", "recovery_updates_per_chunk", "updates_per_chunk")
    })
    for key, fields in _EPISODE_SOURCE_FIELDS.items():
        if key == "model" and set(sections[key]).difference(fields.split()):
            raise ValueError(f"Unsupported RLT model fields: {sorted(set(sections[key]).difference(fields.split()))}")
        source_mapping(sections[key], key, keys=fields.split())
    if "component_init_dir" in training:
        component_path = training["component_init_dir"]
        if not isinstance(component_path, str) or not component_path.strip():
            raise ValueError("training.component_init_dir requires the offline fit's component directory")
        if training.get("actor_init_dir"):
            raise ValueError("training.component_init_dir and training.actor_init_dir are mutually exclusive")
    if training.get("require_actor_init", False) and not training.get("actor_init_dir"):
        raise ValueError("A validated offline actor initialization is required by training.require_actor_init")
    if type(training.get("critic_use_measured_positions", False)) is not bool:
        raise ValueError("training.critic_use_measured_positions must be a YAML boolean")
    validate_component_placement_fields(sections["cluster"].get("component_placement", "0"))
    source_mapping(config.get("env", {}), "env", keys=("backend", backend))
    source_mapping(training.get("wandb", {}), "training.wandb", keys=("enabled", "project", "entity", "name"))
    source_mapping(algorithm.get("bc_group_weights", {}), "algorithm.bc_group_weights", keys=("joint", "gripper"))
    if "replay_import" in training:
        source_mapping(training["replay_import"], "training.replay_import", keys=("snapshot", "episode_ids"))
    if training.get("schedule", "episode") == "episode":
        for key in ("update_epoch", "rlt_schedule"):
            if key in algorithm:
                raise ValueError(f"algorithm.{key} is only a source option for training.schedule=rlinf")


def _validate_native_batched(config: dict[str, Any]) -> dict[str, Any]:
    from enactive.training.rl.rlinf.rlt_batched_config import validate_batched_config

    return validate_batched_config(config)


def _build_native_batched(config: dict[str, Any], *, config_path: Any, rlinf_root: Any, evaluate: bool) -> Any:
    from enactive.training.rl.rlinf.rlt_batched_config import build_batched_config

    return build_batched_config(config, config_path=config_path, rlinf_root=rlinf_root, evaluate=evaluate)


def _run_episode(cfg: Any) -> Any:
    from enactive.training.rl.rlinf.rlt_runtime import run_rlt

    return run_rlt(cfg)


def _run_native_batched(cfg: Any) -> Any:
    from enactive.training.rl.rlinf.rlt_batched_runtime import run_batched_rlt

    return run_batched_rlt(cfg)


_SPECIAL_RLT_VALIDATORS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "native_batched": _validate_native_batched,
}
_SPECIAL_RLT_BUILDERS: dict[str, Callable[..., Any]] = {
    "native_batched": _build_native_batched,
}
_RLT_RUNNERS: dict[str, Callable[[Any], Any]] = {
    "episode": _run_episode,
    "native_batched": _run_native_batched,
}


def validate_rlinf_schedule(training, algorithm):
    """Materialize the opt-in upstream schedule without changing episode defaults."""
    mode = training.get("schedule", "episode")
    if type(mode) is not str or mode not in {"episode", "rlinf"}:
        raise ValueError("training.schedule must be episode or rlinf")
    keep = training.get("checkpoint_keep_last", 0)
    if type(keep) is not int or keep < 0:
        raise ValueError("training.checkpoint_keep_last must be a nonnegative integer")
    if mode == "episode":
        schedule = algorithm.get("rlt_schedule", {})
        if not isinstance(schedule, Mapping):
            raise ValueError("algorithm.rlt_schedule must be a mapping")
        if "replay_transitions" in training or schedule.get("enable", False):
            raise ValueError("Transition replay/scheduling requires training.schedule=rlinf")
        return None
    conflicts = {
        "updates_per_episode",
        "replay_episodes",
        "min_replay_episodes",
        "online_q_warmup_updates",
        "online_ramp_updates",
        "online_exploration_max_scale",
        "vla_warmup",
        "utd_ratio",
    } & set(training)
    if conflicts:
        raise ValueError(f"training.schedule=rlinf conflicts with episode/online options: {sorted(conflicts)}")
    schedule = {
        "enable": True,
        "warmup_min_size": 10000,
        "warmup_post_collect_updates": 30000,
        "max_updates_per_train_step": 400,
        "train_every_transitions": 5,
        "train_every_episodes": 0,
    }
    weights = {
        "enable": True,
        "warmup_updates": 20000,
        "ramp_updates": 50000,
        "warmup_bc_weight": 7.0,
        "online_bc_weight": 2.5,
        "warmup_q_weight": 0.05,
        "online_q_weight": 0.45,
    }
    for name, defaults in (("rlt_schedule", schedule), ("actor_weight_schedule", weights)):
        override = algorithm.get(name, {})
        if not isinstance(override, Mapping) or set(override) - set(defaults):
            raise ValueError(f"algorithm.{name} contains unsupported fields")
        defaults.update(override)
        if type(defaults["enable"]) is not bool:
            raise ValueError(f"algorithm.{name}.enable must be boolean")
    if not schedule["enable"]:
        raise ValueError("training.schedule=rlinf requires algorithm.rlt_schedule.enable=true")
    for key in set(schedule) - {"enable"}:
        value = schedule[key]
        minimum = 1 if key in {"warmup_min_size", "max_updates_per_train_step"} else 0
        if type(value) is not int or value < minimum:
            raise ValueError(f"algorithm.rlt_schedule.{key} must be an integer >= {minimum}")
    for key in ("warmup_updates", "ramp_updates"):
        if type(weights[key]) is not int or weights[key] < 0:
            raise ValueError(f"algorithm.actor_weight_schedule.{key} must be a nonnegative integer")
    for key in set(weights) - {"enable", "warmup_updates", "ramp_updates"}:
        if type(weights[key]) not in (int, float) or not math.isfinite(weights[key]) or weights[key] < 0:
            raise ValueError(f"algorithm.actor_weight_schedule.{key} must be nonnegative and finite")
    capacity = training.get("replay_transitions", 50000)
    updates = algorithm.get("update_epoch", 5)
    for name, value in (("training.replay_transitions", capacity), ("algorithm.update_epoch", updates)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if capacity < schedule["warmup_min_size"]:
        raise ValueError("replay_transitions must cover rlt_schedule.warmup_min_size")
    return {"schedule": schedule, "weights": weights, "capacity": capacity, "update_epoch": updates}


def _validate_training_counts(
    training: Mapping[str, Any], vla_warmup: Mapping[str, Any] | None
) -> dict[str, int]:
    counts = {
        key: training.get(key, default)
        for key, default in {
            "batch_size": 256,
            "replay_episodes": 200,
            "max_episodes": -1,
            "updates_per_episode": 32,
            "critic_actor_ratio": _EPISODE_CRITIC_ACTOR_RATIO,
        }.items()
    }
    for key, value in counts.items():
        if type(value) is not int:
            raise ValueError(f"training.{key} must be an integer")
        if value < 1 and not (key == "max_episodes" and value == -1):
            raise ValueError(f"training.{key} must be positive, or -1 for an unbounded max_episodes")
    ratio = counts["critic_actor_ratio"]
    # The explicit 2:1 cadence is part of the saved algorithm contract.
    if vla_warmup is not None and ratio == 2:
        if counts["updates_per_episode"] % ratio:
            raise ValueError("training.updates_per_episode must be a positive multiple of critic_actor_ratio")
    else:
        if counts["updates_per_episode"] % _EPISODE_CRITIC_ACTOR_RATIO:
            raise ValueError("training.updates_per_episode must be a positive multiple of four")
        if ratio != _EPISODE_CRITIC_ACTOR_RATIO:
            raise ValueError(f"RLT derives critic_actor_ratio={_EPISODE_CRITIC_ACTOR_RATIO}. Omit it.")
    if vla_warmup is not None and vla_warmup["warmup_post_collect_updates"] % ratio:
        raise ValueError("training.vla_warmup.warmup_post_collect_updates must be a multiple of critic_actor_ratio")
    return counts


def validate_bc_prediction(algorithm: dict) -> str:
    """Select the BC prediction without changing stochastic Q actions."""
    source = algorithm.get("bc_prediction_source", "sampled")
    if type(source) is not str or source not in {"sampled", "mean"}:
        raise ValueError("algorithm.bc_prediction_source must be sampled or mean")
    if source == "mean" and algorithm.get("reference_dropout_prob", _ALGORITHM_DEFAULTS["reference_dropout_prob"]) != 0:
        raise ValueError("bc_prediction_source=mean requires reference_dropout_prob=0")
    return source


def validate_bc_target(algorithm: dict, training: dict) -> str:
    """Choose the BC target independently of the student's sampling policy."""
    source = algorithm.get("bc_target_source", "reference")
    if type(source) is not str or source not in {"reference", "initial_actor"}:
        raise ValueError("algorithm.bc_target_source must be reference or initial_actor")
    initialization = training.get("actor_init_dir")
    if source == "initial_actor" and (not isinstance(initialization, str) or not initialization.strip()):
        raise ValueError("bc_target_source=initial_actor requires an admitted actor_init_dir")
    return source


def validate_bc_rehearsal(algorithm: dict, training: dict) -> float:
    """Validate the opt-in actor-only mixture without changing disabled defaults."""
    fraction = algorithm.get("bc_rehearsal_fraction", 0.0)
    if type(fraction) not in (int, float) or not math.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError("algorithm.bc_rehearsal_fraction must be a number in [0, 1]")
    cache = training.get("bc_rehearsal_cache")
    if fraction == 0 and "bc_rehearsal_cache" in training:
        raise ValueError("bc_rehearsal_cache requires positive bc_rehearsal_fraction")
    if fraction and (not isinstance(cache, str) or not cache.strip() or not training.get("actor_init_dir")):
        raise ValueError("BC rehearsal requires bc_rehearsal_cache and admitted actor_init_dir")
    return float(fraction)


def normalize_critic_input_projection(value: Any) -> dict[str, int] | None:
    """Validate output widths for the three native Critic input modalities."""
    from enactive.modeling.components.rlt.config import normalize_critic_input_projection as normalize_projection

    try:
        return normalize_projection(value)
    except ValueError as error:
        raise ValueError(str(error).replace("critic.input_projection", "algorithm.critic_input_projection")) from error


class RLTAlgorithm:
    def validate(self, config):
        from enactive.training.rl.backends import get_backend_from_config
        from enactive.training.rl.config import _component_world_size_from_component_placement
        from enactive.training.rl.launcher import _component_placement

        special_validator = _SPECIAL_RLT_VALIDATORS.get(_source_execution(config))
        if special_validator is not None:
            for key in ("summary", "contract_digest"):
                if key in config:
                    raise ValueError(f"{key} is generated by Enactive and cannot be supplied in a source recipe")
            return special_validator(config)

        backend = get_backend_from_config(config)
        _validate_episode_source(config, backend.name)
        model = config.get("model") or {}
        root = Path(str(model.get("model_path", ""))).expanduser()
        rollout = config.get("rollout") or {}
        _, feature = frozen_feature_contract(root, model, rollout)
        selected_model = resolve_episode_model(model)
        if selected_model["rlt_head"]["critic"]["num_q_heads"] < 2:
            raise ValueError("The online rlt_ac objective requires Model rlt_head.critic.num_q_heads >= 2")
        mode = str(rollout.get("mode", "observe"))
        if mode not in {"observe", "vla", "train"}:
            raise ValueError("rollout.mode must be observe, vla or train")
        cluster = config.get("cluster") or {}
        if int(cluster.get("num_nodes", 1)) != 1 or int(cluster.get("world_size", 1)) != 1:
            raise ValueError("The current RLT recipe supports one GPU worker; multi-rank execution is not supported")
        placement = _component_placement(cluster.get("component_placement", "0"))
        if any(
            _component_world_size_from_component_placement(placement, name) != 1 for name in ("actor", "rollout", "env")
        ):
            raise ValueError("RLT requires exactly one actor, rollout and environment worker")
        training = config.get("training") or {}
        native_schedule = validate_rlinf_schedule(training, config["algorithm"])
        validate_online_schedule(training)
        vla_warmup = validate_vla_warmup(training)
        utd_ratio = validate_utd_ratio(training)
        counts = _validate_training_counts(training, vla_warmup)
        algorithm = {**_ALGORITHM_DEFAULTS, **config["algorithm"]}
        if native_schedule is None:
            validate_actor_weight_schedule(algorithm, training)
        validate_bc_prediction(algorithm)
        if validate_bc_target(algorithm, training) == "initial_actor":
            from enactive.modeling.models.common.rlt_initialization import validate_actor_initialization

            validate_actor_initialization(training["actor_init_dir"])
        rehearsal = validate_bc_rehearsal(algorithm, training)
        if rehearsal:
            from enactive.modeling.models.common.rlt_initialization import validate_actor_initialization
            from enactive.training.rl.common.rlt_offline_data import rehearsal_dataset

            rehearsal_dataset(training["bc_rehearsal_cache"], validate_actor_initialization(training["actor_init_dir"]))
        critic_normalization = algorithm.get("critic_input_normalization", "none")
        if type(critic_normalization) is not str or critic_normalization not in {"none", "actor_stats_v1"}:
            raise ValueError("algorithm.critic_input_normalization must be none or actor_stats_v1")
        if selected_model["rlt_head"]["critic"]["input_projection"] and critic_normalization != "none":
            raise ValueError("Model rlt_head.critic.input_projection cannot be combined with critic_input_normalization=actor_stats_v1")
        if critic_normalization == "actor_stats_v1" and not training.get("actor_init_dir"):
            raise ValueError("critic_input_normalization=actor_stats_v1 requires a calibrated actor_init_dir")
        if critic_normalization == "actor_stats_v1":
            from enactive.modeling.models.common.rlt_initialization import validate_actor_initialization

            admitted = validate_actor_initialization(training["actor_init_dir"])
            if not admitted["actor_config"].get("input_normalization", False):
                raise ValueError(
                    "critic_input_normalization=actor_stats_v1 requires a validated calibrated actor initialization"
                )
        for key in ("gamma", "tau", "reference_dropout_prob"):
            number = float(algorithm[key])
            if not math.isfinite(number) or not 0 <= number <= 1:
                raise ValueError(f"algorithm.{key} must be in [0, 1]")
        # Zero is an intentional ablation: frozen optimizers, BC-only or Q-only.
        # Preserve it through config materialization instead of replacing it
        # with a default or forcing a nonzero loss contribution.
        for key in ("lr", "bc_weight", "q_weight", "actor_lr", "critic_lr"):
            if key not in algorithm:
                continue
            number = float(algorithm[key])
            if not math.isfinite(number) or number < 0:
                raise ValueError(f"algorithm.{key} must be nonnegative and finite")
        validate_critic_lr_schedule(algorithm)
        if not math.isfinite(float(algorithm["clip_grad"])) or float(algorithm["clip_grad"]) <= 0:
            raise ValueError("algorithm.clip_grad must be positive and finite")
        groups = algorithm.get("bc_group_weights")
        if groups is not None and (
            set(groups) != {"joint", "gripper"}
            or any(not math.isfinite(float(v)) or float(v) <= 0 for v in groups.values())
        ):
            raise ValueError("bc_group_weights requires positive joint and gripper weights")
        if int(training.get("min_replay_episodes", 1)) > counts["replay_episodes"]:
            raise ValueError("min_replay_episodes cannot exceed replay_episodes")
        std = positive_action_std(selected_model["rlt_head"]["actor"]["action_std"], "model.rlt_head.actor.action_std",
                                  width=feature["action_dim"], allow_scalar=True)
        common = {
            "algorithm": "rlt_ac",
            **feature,
            "action_std": std,
            "mode": mode,
            **counts,
            "actor_world_size": 1,
            "env_world_size": 1,
            "rollout_world_size": 1,
            "component_placement": placement,
        }
        if native_schedule is not None:
            common.pop("replay_episodes")
            common.pop("updates_per_episode")
            common.update(schedule="rlinf", replay_transitions=native_schedule["capacity"])
        if vla_warmup is not None:
            common["vla_warmup"] = vla_warmup
        if utd_ratio is not None:
            common["utd_ratio"] = utd_ratio
        summary = {**common, **backend.validate_config(config, common=common)}
        head = bind_episode_model(selected_model, summary)
        summary.update(model_config=selected_model, head_component=head,
                       action_encoding=head["actor_config"]["action_encoding"])
        units = summary.get("action_units")
        if units is not None and (
            not isinstance(units, list) or len(units) != common["action_dim"]
            or not all(isinstance(unit, str) and unit.strip() for unit in units)
        ):
            raise ValueError(f"RL backend {backend.name!r} must declare a unit for each action dimension")
        if (
            (training.get("replay_scope", "episode") != "episode" or training.get("replay_stride", 1) != 1)
            and not summary.get("phased_replay")
        ):
            raise ValueError("Insertion scope and replay stride require a backend with phased replay")
        if {"human_critic", "human_bc"} & training.keys() and not summary.get("human_critic"):
            raise ValueError("Human correction replay requires explicit backend support")
        if training.get("critic_use_measured_positions") and summary.get("critic_action") != MEASURED_CRITIC_ACTION:
            raise ValueError(
                "training.critic_use_measured_positions requires the backend to activate measured Critic actions"
            )
        joint_options = [
            key
            for key in (
                "candidate_guard",
                "actor_update_bound",
                "actor_execution_guard",
            )
            if training.get(key)
        ]
        if algorithm.get("bc_group_weights"):
            joint_options.append("bc_group_weights")
        if joint_options and summary["action_encoding"]["version"] != "chunk_anchor_v1":
            raise ValueError(f"Joint-unit RLT options require chunk_anchor_v1 action encoding: {joint_options}")
        if training.get("actor_execution_guard") is not None:
            if not isinstance(backend, RLTExecutionGuardBackend):
                raise ValueError(f"training.actor_execution_guard is not supported by env.backend={backend.name}")
            backend.validate_execution_guard(training["actor_execution_guard"])
        if training.get("candidate_guard") or training.get("actor_update_bound"):
            required_units = ["rad" if relative else "m" for relative in summary["action_encoding"]["delta_mask"]]
            if units != required_units:
                raise ValueError(
                    "candidate_guard and actor_update_bound require joints in radians and grippers in metres"
                )
        if training.get("actor_update_bound"):
            from enactive.training.rl.common.rlt_update_bound import validate_update_bound

            validate_update_bound(training["actor_update_bound"])
            if not training.get("candidate_guard") or not training.get("actor_init_dir"):
                raise ValueError("Bounded updates require initialized actor and independent candidate guard")
        if initialization := training.get("component_init_dir"):
            from enactive.modeling.models.common.rlt_initialization import read_actor_critic_initialization
            from enactive.training.rl.common.rlt_assets import feature_execution_identity
            from enactive.training.rl.common.rlt_guard import validate_guard_training_roles

            identity = feature_execution_identity(root, summary)
            _, artifact = read_actor_critic_initialization(
                Path(initialization).expanduser(), feature=identity, model=selected_model, head_component=head,
            )
            if guard := training.get("candidate_guard"):
                validate_guard_training_roles(guard, initialization=artifact)
            summary.update(component_init_digest=artifact["digest"], feature_identity=identity)
        return summary

    def build_config(self, config, *, config_path, rlinf_root, evaluate):
        from enactive.training.rl.backends import get_backend_from_config, EnvBuildContext
        from enactive.training.rl.launcher import _run_metadata, _run_output_dir

        special_builder = _SPECIAL_RLT_BUILDERS.get(_source_execution(config))
        if special_builder is not None:
            for key in ("summary", "contract_digest"):
                if key in config:
                    raise ValueError(f"{key} is generated by Enactive and cannot be supplied in a source recipe")
            return special_builder(config, config_path=config_path, rlinf_root=rlinf_root, evaluate=evaluate)

        summary = self.validate(config)
        training = config.get("training") or {}
        backend = get_backend_from_config(config)
        name = training.get("experiment_name", "rlt_ac")
        output = training.get("output_dir", "outputs/rl")
        metadata = _run_metadata(config_path=Path(config_path), experiment_name=name, output_dir=output)
        run_root = _run_output_dir(
            output_dir=str(output), config_name=metadata["config_name"], run_stamp=metadata["run_stamp"]
        )
        pair = backend.build_rlinf_envs(
            config,
            context=EnvBuildContext(
                config_path=Path(config_path),
                run_output_dir=run_root,
                run_metadata=metadata,
                reward={"type": "operator_binary_success"},
                summary=summary,
                evaluate=evaluate,
            ),
        )
        result = deepcopy(config)
        result.setdefault("training", {})
        for key in ("vla_warmup", "utd_ratio"):
            if key in summary:
                result["training"][key] = summary[key]
        result["algorithm"] = {**_ALGORITHM_DEFAULTS, **result["algorithm"]}
        result["model"].update({key: summary[key] for key in ("compute_precision", "parameter_precision")})
        result["model"]["config"] = {"model": summary["model_config"]}
        result["cluster"] = {"num_nodes": 1, "component_placement": summary["component_placement"]}
        result["rollout"] = {
            **dict(result.get("rollout") or {}),
            "mode": summary["mode"],
            "chunk_size": summary["chunk_size"],
            "group_name": "RLTRollout",
            "pipeline_stage_num": 1,
        }
        result["env"] = {"backend": backend.name, "group_name": "RLTEnv", "train": pair.train, "eval": pair.eval}
        result["runner"] = {
            "only_eval": evaluate,
            "logger": {
                "log_path": str(run_root),
                "experiment_name": name,
                "project_name": "enactive-rlt",
                "logger_backends": [],
            },
        }
        result["summary"] = summary
        result["model"]["model_path"] = str(Path(config["model"]["model_path"]).expanduser().resolve())
        from enactive.training.rl.rlinf.rlt_config import complete_worker_config

        return complete_worker_config(result, rlinf_root=rlinf_root)

    def run(self, cfg):
        try:
            runner = _RLT_RUNNERS[_rlt_execution(cfg)]
        except KeyError as exc:
            raise ValueError(f"Unsupported RLT execution strategy: {_rlt_execution(cfg)!r}") from exc
        return runner(cfg)


def validate_online_schedule(training: dict) -> tuple[int, int, float, int]:
    ramp = training.get("online_ramp_updates", 0)
    warmup = training.get("online_q_warmup_updates", 0)
    cap = training.get("online_exploration_max_scale", 1.0)
    minimum = training.get("min_replay_episodes", 1)
    if any(type(v) is not int or v < 0 for v in (ramp, warmup)):
        raise ValueError("Online ramp/warmup updates must be nonnegative integers")
    if type(minimum) is not int or minimum < 1:
        raise ValueError("min_replay_episodes must be a positive integer")
    if not math.isfinite(float(cap)) or not 0 <= float(cap) <= 1:
        raise ValueError("online_exploration_max_scale must be in [0, 1]")
    return ramp, warmup, float(cap), minimum


def exploration_scale(training: dict, update_step: int, *, only_eval: bool = False) -> float:
    ramp, warmup, cap, _ = validate_online_schedule(training)
    if only_eval:
        return 0.0
    progress = (
        0.0 if int(update_step) < warmup else (min(max(int(update_step) - warmup + 1, 0) / ramp, 1.0) if ramp else 1.0)
    )
    return cap * progress
