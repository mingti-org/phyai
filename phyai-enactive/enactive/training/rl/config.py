"""Configuration validation for the first Enactive RL integration."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from yaml import YAMLError
from enactive.core.config.precision import (
    normalize_optimizer_precision,
    normalize_parameter_dtype,
    normalize_precision,
)
from enactive.core.config.yaml_io import read_yaml_mapping
from enactive.training.rl.backends.registry import get_backend_from_config
from enactive.training.rl.common.source_config import reject_retired_fields, source_mapping
from enactive.training.rl.policy_inputs import resolve_policy_inputs

if TYPE_CHECKING:
    from enactive.training.rl.algorithms.registry import OnPolicyAlgorithm


POLICY_ADVANTAGE_FILTER_MODES = {"none", "positive", "positive_absolute"}

_ON_POLICY_SECTIONS = {
    "algorithm": """
        name adv_type loss_type reward_type logprob_type entropy_type group_size rollout_epoch update_epoch
        eval_rollout_epoch gamma gae_lambda normalize_advantages policy_advantage_filter policy_advantage_min
        policy_skip_if_no_active_advantage advantage_clip calculate_entropy entropy_bonus kl_beta kl_penalty_type
        policy_skip_max_abs_kl policy_skip_max_clip_fraction policy_skip_max_ratio_abs clip_ratio_high clip_ratio_low
        clip_log_ratio_min clip_log_ratio_max value_clip huber_delta filter_rewards rewards_lower_bound rewards_upper_bound
    """,
    "model": """
        model_path model_type prompt_path metadata_path compute_precision parameter_precision fsdp_reduce_precision
        optimizer_precision history_buffer_len visual_memory_history_override disable_past_actions embodiment_id
        trajectory_representation action_norm_mode trainable_scope add_value_head value_type value_after_vlm value_pooling
        detach_critic_input value_head_hidden_sizes value_head_activation value_head_bias_last encoder_seq_length
        is_lora lora_rank lora_alpha lora_dropout lora_target_modules lora_bias lora_task_type num_action_chunks action_dim
    """,
    "rollout": """
        valid_action_dim action_rollout_adapter num_inference_steps noise_method noise_level noise_anneal noise_params
        noise_std_range joint_logprob
    """,
    "training": """
        output_dir experiment_name project_name logger_backends max_epochs max_steps val_check_interval save_interval
        resume_dir ckpt_path weight_sync_interval per_worker_log rollout_enable_offload actor_enable_offload
        micro_batch_size global_batch_size seed learning_rate value_lr critic_warmup_steps adam_beta1 adam_beta2
        adam_eps weight_decay clip_grad sharding_strategy fsdp_use_orig_params log_processor_lengths
    """,
    "data": "rollout_batch_size",
}
_PROGRESS_REWARDS = """
    progress_scale max_progress_reward negative_progress_penalty success_bonus collision_penalty step_penalty
    truncation_penalty terminal_failure_penalty off_path_penalty off_path_margin_m final_distance_penalty
    final_distance_margin_m wide_goal_radius_m wide_goal_bonus near_goal_radius_m near_goal_stop_bonus
    near_goal_no_stop_penalty near_goal_overshoot_penalty false_stop_radius_m false_stop_penalty false_stop_distance_scale
""".split()
_CANARY_FIELDS = "checkpoint prompt ids target max_eval_episodes output_dir port gpu init_look_down_steps habitat_python".split()
_FEATURE_RUNTIME_PRECISION = {
    "compute_precision": "compute_precision",
    "parameter_precision": "parameter_precision",
}
_ON_POLICY_RUNTIME_PRECISION = {
    **_FEATURE_RUNTIME_PRECISION,
    "reduction_precision": "fsdp_reduce_precision",
    "optimizer_precision": "optimizer_precision",
}
_ON_POLICY_RUNTIME_OPTIMIZATION = {
    "learning_rate": "learning_rate",
    "weight_decay": "weight_decay",
}


def _validate_on_policy_source(config: Mapping[str, Any]) -> None:
    source_mapping(config, "", keys=(*_ON_POLICY_SECTIONS, "reward", "env", "workers", "cluster", "validation", "rlinf"))
    sections = {name: source_mapping(config.get(name, {}), name) for name in _ON_POLICY_SECTIONS}
    model = sections["model"]
    history = resolve_rl_visual_memory_history_override(model)
    if history is not None:
        source_mapping(history, "model.visual_memory_history_override", keys=("num_frames", "views", "sampling", "interval_seconds"))
    reject_retired_fields(model, "model", {
        "precision": "Use model.compute_precision and model.parameter_precision.",
        "checkpoint": "Use model.model_path.",
        "expected_action_horizon": "The checkpoint owns action_horizon.",
        "action_horizon": "The checkpoint owns action_horizon.",
        "valid_action_dim": "The checkpoint owns the semantic action width.",
        "train_expert_only": "Use model.trainable_scope.",
        "rl_trainable_scope": "Use model.trainable_scope.",
        "initial_logstd": "Choose a supported rollout.noise_method and its noise settings.",
        "max_prompt_length": "Use model.encoder_seq_length for the Enactive token budget.",
        "history_action_key_horizon": "The checkpoint owns history-action key count.",
        "history_token_horizon": "The checkpoint owns history-action token horizon.",
        "canonical_history_target_path_length_m": "The checkpoint owns canonical history distance.",
        **{key: f"Use rollout.{key}." for key in ("num_inference_steps", "noise_method", "noise_level", "noise_anneal", "noise_params", "joint_logprob")},
        "noise_logvar_range": "Use rollout.noise_std_range with rollout.noise_method=flow_noise.",
    })
    reject_retired_fields(sections["rollout"], "rollout", {
        "noise_logvar_range": "Use rollout.noise_std_range with rollout.noise_method=flow_noise.",
        "train_expert_only": "Use model.trainable_scope.",
        "rl_trainable_scope": "Use model.trainable_scope.",
        "initial_logstd": "Choose a supported rollout.noise_method and its noise settings.",
    })
    reject_retired_fields(sections["training"], "training", {"trainable_modules": "Use model.trainable_scope."})
    reject_retired_fields(sections["algorithm"], "algorithm", {
        "n_minibatches": "Use training.micro_batch_size and training.global_batch_size.",
        "clip_ratio": "Use algorithm.clip_ratio_low and algorithm.clip_ratio_high.",
        "clip_ratio_c": "The Enactive actor does not use dual clipping.",
        "loss_agg_func": "The Enactive actor chooses reduction from the loss and valid mask.",
    })
    for name, keys in _ON_POLICY_SECTIONS.items():
        source_mapping(sections[name], name, keys=keys.split())
    reward = source_mapping(config.get("reward", {}), "reward")
    reject_retired_fields(reward, "reward", {
        "name": "Use reward.type.", "assignment": "Remove it.", "timing": "Remove it.",
    })
    reward_fields = _PROGRESS_REWARDS if str(reward.get("type", "")).lower() == "navigation_progress" else []
    source_mapping(reward, "reward", keys=("type", *reward_fields))
    source_mapping(config.get("env", {}), "env")
    cluster = source_mapping(config.get("cluster", {}), "cluster", keys=("num_nodes", "component_placement"))
    validate_component_placement_fields(cluster.get("component_placement", "0-0"))
    validation = source_mapping(config.get("validation", {}), "validation", keys=("canary",))
    source_mapping(validation.get("canary", {}), "validation.canary", keys=_CANARY_FIELDS)
    if "rlinf" in config:
        raise ValueError("rlinf.path is retired. Enactive always uses the pinned third_party/RLinf submodule.")


def validate_component_placement_fields(value: Any) -> None:
    if isinstance(value, str):
        return
    placement = source_mapping(value, "cluster.component_placement", keys=("actor", "rollout", "env", "actor,env,rollout"))
    if "actor,env,rollout" in placement and len(placement) != 1:
        raise ValueError("cluster.component_placement cannot mix combined and individual component placements")
    for name, item in placement.items():
        if not isinstance(item, str) and type(item) is not int:
            source_mapping(item, f"cluster.component_placement.{name}", keys=("node_group", "placement"))


def resolve_rl_visual_memory_history_override(model: Mapping[str, Any]) -> dict[str, Any] | None:
    """Validate the one experimental history entrypoint before launch or load."""
    keys = set(model)
    retired = {"online_history_sampling", "max_history_frames"}
    retired.update(key for key in keys if key.startswith("history_scheduler_"))
    present = sorted(keys & retired)
    if present:
        raise ValueError(
            f"Retired RL history fields {present}; use model.visual_memory_history_override "
            "with num_frames/views/sampling, or omit it to follow the checkpoint"
        )
    explicit = model.get("visual_memory_history_override")
    if isinstance(explicit, Mapping) and not isinstance(explicit, dict):
        from omegaconf import OmegaConf

        explicit = OmegaConf.to_container(explicit, resolve=True) if OmegaConf.is_config(explicit) else dict(explicit)
    if explicit is not None and not isinstance(explicit, dict):
        raise ValueError("model.visual_memory_history_override must be a mapping")
    return explicit


def resolve_rl_precision_axes(model: Mapping[str, Any]) -> dict[str, str]:
    """Resolve RLinf precision owners without allowing a silent alias.

    Enactive's current RLinf launcher wires one actor dtype into loading and
    FSDP, with autocast disabled and standard AdamW. This integration does not
    forward independent compute/parameter or optimizer master dtypes, even
    though RLinf exposes mixed-precision controls. Reject unforwarded splits.
    """

    if "precision" in model:
        raise ValueError("model.precision is retired; use model.compute_precision and model.parameter_precision")
    compute = normalize_precision(model.get("compute_precision", model.get("parameter_precision", "bf16")))
    parameter_raw = model.get("parameter_precision", compute)
    parameter = normalize_parameter_dtype(parameter_raw, field="model.parameter_precision")
    if parameter is None:
        raise ValueError("model.parameter_precision must be configured")
    reduce_raw = model.get("fsdp_reduce_precision", parameter)
    reduce = normalize_parameter_dtype(reduce_raw, field="model.fsdp_reduce_precision")
    if reduce is None:
        raise ValueError("model.fsdp_reduce_precision must be configured")
    optimizer_raw = model.get("optimizer_precision", parameter)
    optimizer = normalize_optimizer_precision(
        optimizer_raw,
        parameter_precision=parameter,
    )
    if compute != parameter:
        raise ValueError(
            "Enactive's RLinf integration currently requires model.compute_precision == model.parameter_precision; "
            f"got compute={compute!r}, parameter={parameter!r}"
        )
    if optimizer != parameter:
        raise ValueError(
            "Enactive's RLinf integration currently has no independent optimizer/master dtype; set "
            "model.optimizer_precision equal to model.parameter_precision or use the unified Trainer. "
            f"got optimizer={optimizer!r}, parameter={parameter!r}"
        )
    return {
        "compute_precision": compute,
        "parameter_precision": parameter,
        "fsdp_reduce_precision": reduce,
        "optimizer_precision": optimizer,
    }


def _compose_training_runtime(config: dict[str, Any], job_path: Path, reference: Any) -> None:
    from enactive.training.rl.algorithms.registry import OnPolicyAlgorithm, get_rl_algorithm
    from enactive.training.sft.cli_config import flatten_config_mapping

    if not isinstance(reference, str) or not reference.strip():
        raise ValueError(f"{job_path}: runtime must be a path to a Training Runtime YAML file")
    runtime_path = Path(job_path).expanduser().resolve().parent / Path(reference).expanduser()
    algorithm = source_mapping(config.get("algorithm", {}), "algorithm").get("name", "")
    on_policy = isinstance(get_rl_algorithm(algorithm), OnPolicyAlgorithm)
    projections = {
        "runtime": ("model", _ON_POLICY_RUNTIME_PRECISION if on_policy else _FEATURE_RUNTIME_PRECISION),
        "training": ("training", _ON_POLICY_RUNTIME_OPTIMIZATION if on_policy else {}),
    }
    try:
        source = source_mapping(read_yaml_mapping(runtime_path), "Training Runtime")
        for section, values in source.items():
            if section not in projections:
                raise ValueError(f"Unsupported Training Runtime section {section!r} for online RL ({algorithm})")
            for field in source_mapping(values, section):
                if field not in projections[section][1]:
                    raise ValueError(f"Unsupported Training Runtime field {section}.{field} for online RL ({algorithm})")
        fields = flatten_config_mapping(dict(source), scope="runtime")
        if not fields:
            raise ValueError("Training Runtime must declare at least one supported field")
        for section, (job_section, mapping) in projections.items():
            for field in source.get(section, {}):
                target = mapping[field]
                destination = source_mapping(config.setdefault(job_section, {}), job_section)
                if target in destination:
                    raise ValueError(f"Duplicate field {section}.{field} and {job_path}:{job_section}.{target}")
                value = fields[field]
                if section == "runtime":
                    value = normalize_precision(value)
                else:
                    try:
                        value = float(value) if type(value) in (int, float, str) else math.nan
                    except (ValueError, OverflowError):
                        value = math.nan
                    if not math.isfinite(value) or value < 0 or (field == "learning_rate" and value == 0):
                        bound = "positive" if field == "learning_rate" else "nonnegative"
                        raise ValueError(f"{section}.{field} must be finite and {bound}")
                config[job_section][target] = value
    except (ValueError, YAMLError) as exc:
        raise ValueError(f"Training Runtime {runtime_path}: {exc}") from exc


def load_rl_config(path: Path, *, repo: Path | None = None) -> dict[str, Any]:
    """Read an online job and resolve its Runtime and full Model selections."""
    try:
        config = read_yaml_mapping(path)
    except YAMLError as exc:
        raise ValueError(f"Invalid RL YAML {path}: {exc}") from exc
    if "runtime" in config:
        _compose_training_runtime(config, path, config.pop("runtime"))
    model = config.get("model")
    selected = model.get("config") if isinstance(model, dict) else None
    if isinstance(selected, str):
        from enactive.training.rl.common.rlt_model_config import read_rlt_model_selection

        model["config"] = read_rlt_model_selection(selected, config_path=path, repo=repo)
    training = config.get("training")
    if isinstance(training, dict) and isinstance(training.get("component_init_dir"), str):
        component_path = training["component_init_dir"]
        if component_path.strip():
            base = Path(path).expanduser().resolve().parent
            training["component_init_dir"] = str((base / Path(component_path).expanduser()).resolve())
    return config


def validate_rl_config(config: dict[str, Any]) -> dict[str, Any]:
    from enactive.training.rl.algorithms.registry import get_rl_algorithm

    source_mapping(config, "")
    if "runtime" in config:
        raise ValueError("Resolve the Training Runtime reference with load_rl_config before validating the job")
    algorithm = source_mapping(config.get("algorithm", {}), "algorithm")
    return get_rl_algorithm(algorithm.get("name", "")).validate(config)


def _validate_on_policy_config(config: dict[str, Any], spec: OnPolicyAlgorithm) -> dict[str, Any]:
    _validate_on_policy_source(config)
    algorithm = config["algorithm"]
    name = spec.name
    for key, expected in (("adv_type", spec.adv_type), ("loss_type", spec.loss_type)):
        if key in algorithm and str(algorithm[key]).lower() != expected:
            raise ValueError(f"algorithm.{key} is derived as {expected} for algorithm.name={name}. Omit it.")
    algorithm_reward_type = str(algorithm.get("reward_type", spec.reward_type)).lower()
    logprob_type = str(algorithm.get("logprob_type", algorithm_reward_type)).lower()
    entropy_type = str(algorithm.get("entropy_type", algorithm_reward_type)).lower()
    if algorithm_reward_type not in {"action_level", "chunk_level"}:
        raise ValueError("algorithm.reward_type must be action_level or chunk_level")
    for field, value in {
        "algorithm.logprob_type": logprob_type,
        "algorithm.entropy_type": entropy_type,
    }.items():
        if value not in {"token_level", "action_level", "chunk_level"}:
            raise ValueError(f"{field} must be token_level, action_level, or chunk_level")
    policy_advantage_filter = str(
        algorithm.get("policy_advantage_filter", "none")
    ).strip().lower()
    normalize_advantages = algorithm.get("normalize_advantages", True)
    if type(normalize_advantages) is not bool:
        raise ValueError("algorithm.normalize_advantages must be a boolean")
    if name == "grpo":
        for key, fixed in (("gamma", 1.0), ("gae_lambda", 1.0), ("normalize_advantages", True)):
            if key in algorithm and algorithm[key] != fixed:
                raise ValueError(f"algorithm.{key} is fixed for GRPO. Remove it from the source recipe.")
    for key in ("update_epoch", "eval_rollout_epoch"):
        if type(algorithm.get(key, 1)) is not int or algorithm.get(key, 1) <= 0:
            raise ValueError(f"algorithm.{key} must be a positive integer")
    if policy_advantage_filter not in POLICY_ADVANTAGE_FILTER_MODES:
        raise ValueError(
            "algorithm.policy_advantage_filter must be one of "
            f"{sorted(POLICY_ADVANTAGE_FILTER_MODES)}"
        )
    if policy_advantage_filter == "positive_absolute" and normalize_advantages:
        raise ValueError(
            "algorithm.policy_advantage_filter=positive_absolute requires "
            "algorithm.normalize_advantages=false"
        )
    policy_advantage_min = float(algorithm.get("policy_advantage_min", 0.0))
    if policy_advantage_min < 0.0:
        raise ValueError("algorithm.policy_advantage_min must be non-negative")
    if policy_advantage_min and policy_advantage_filter == "none":
        raise ValueError("algorithm.policy_advantage_min requires a positive policy_advantage_filter")

    group_size = int(algorithm.get("group_size", 0))
    min_group_size = 2 if name == "grpo" else 1
    if group_size < min_group_size:
        raise ValueError(f"algorithm.group_size must be at least {min_group_size}")

    reward = config.get("reward") or {}
    reward_name = str(reward.get("type", "")).lower()
    if reward_name not in {
        "navigation_outcome",
        "navigation_progress",
    }:
        raise ValueError(
            "Enactive RL supports reward.type=navigation_outcome or navigation_progress"
        )

    model = config.get("model", {})
    precision_axes = resolve_rl_precision_axes(model)
    rollout = config.get("rollout", {})
    env_backend = get_backend_from_config(config)
    navigation_task = getattr(env_backend, "navigation_task", None)
    if navigation_task is None:
        raise ValueError(f"env.backend={env_backend.name} does not support PPO/GRPO navigation")
    policy_inputs = resolve_policy_inputs(model, navigation_task=navigation_task)
    resolve_rl_visual_memory(model, policy_inputs["model_path"])
    for key in ("history_buffer_len", "encoder_seq_length"):
        if key in model and (type(model[key]) is not int or model[key] <= 0):
            raise ValueError(f"model.{key} must be a positive integer")
    if "disable_past_actions" in model and type(model["disable_past_actions"]) is not bool:
        raise ValueError("model.disable_past_actions must be a boolean")
    add_value_head = bool(model.get("add_value_head", name == "ppo"))
    if "value_type" in model and (not add_value_head or model["value_type"] != algorithm_reward_type):
        raise ValueError("model.value_type is derived from algorithm.reward_type when a value head is enabled. Omit it.")
    if name == "ppo" and not add_value_head:
        raise ValueError("PPO requires model.add_value_head=true")
    trainable_scope = str(model.get("trainable_scope", "")).lower()
    if trainable_scope not in {"expert", "all"}:
        raise ValueError("model.trainable_scope must be expert or all")
    rollout_contract = _resolve_rollout_contract(rollout, policy_inputs)
    value_pooling = str(
        model.get(
            "value_pooling",
            "masked_mean" if bool(model.get("value_after_vlm", False)) else "mean",
        )
    ).lower()
    if value_pooling not in {"mean", "masked_mean", "first_token", "last_token"}:
        raise ValueError("model.value_pooling must be mean, masked_mean, first_token, or last_token")
    if not bool(model.get("value_after_vlm", False)) and value_pooling == "masked_mean":
        raise ValueError(
            "model.value_pooling=masked_mean requires model.value_after_vlm=true"
        )
    is_lora = bool(model.get("is_lora", False))
    if is_lora and trainable_scope != "all":
        raise ValueError("model.is_lora=true requires model.trainable_scope=all")
    if is_lora:
        lora_rank = int(model.get("lora_rank", 32))
        lora_alpha = int(model.get("lora_alpha", 256))
        lora_dropout = float(model.get("lora_dropout", 0.05))
        if lora_rank <= 0 or lora_alpha <= 0:
            raise ValueError("model.lora_rank and model.lora_alpha must be positive")
        if lora_dropout < 0.0 or lora_dropout >= 1.0:
            raise ValueError("model.lora_dropout must be in [0, 1)")
    data = config.get("data") or {}
    rollout_batch_size = int(data.get("rollout_batch_size", 0))
    if rollout_batch_size <= 0:
        raise ValueError("data.rollout_batch_size must be positive")

    env = config.get("env") or {}
    if not isinstance(env, dict):
        raise ValueError("env must be a mapping")

    training = config.get("training") or {}
    learning_rate = float(training.get("learning_rate", 0.0))
    micro_batch_size = int(training.get("micro_batch_size", 0))
    global_batch_size = int(training.get("global_batch_size", 0))
    if learning_rate <= 0:
        raise ValueError("training.learning_rate must be positive")
    if micro_batch_size <= 0 or global_batch_size <= 0:
        raise ValueError("training batch sizes must be positive")
    if global_batch_size % micro_batch_size:
        raise ValueError("training.global_batch_size must be divisible by micro_batch_size")
    if name == "ppo" and normalize_advantages:
        if rollout_batch_size < 2:
            raise ValueError(
                "PPO with algorithm.normalize_advantages=true requires "
                "data.rollout_batch_size >= 2; a single rollout has undefined "
                "advantage standard deviation and can produce NaNs"
            )
        if global_batch_size < 2:
            raise ValueError(
                "PPO with algorithm.normalize_advantages=true requires "
                "training.global_batch_size >= 2; a single sample has undefined "
                "advantage standard deviation and can produce NaNs"
            )
    component_placement = (config.get("cluster") or {}).get("component_placement", "0-0")
    actor_world_size = _component_world_size_from_component_placement(
        component_placement,
        "actor",
    )
    rollout_world_size = _component_world_size_from_component_placement(
        component_placement,
        "rollout",
    )
    env_world_size = _component_world_size_from_component_placement(
        component_placement,
        "env",
    )
    if global_batch_size % (micro_batch_size * actor_world_size):
        raise ValueError(
            "training.global_batch_size must be divisible by "
            "training.micro_batch_size * actor_world_size"
        )
    env_summary = env_backend.validate_config(
        config,
        common={
            "algorithm": name,
            "group_size": group_size,
            "rollout_batch_size": rollout_batch_size,
            "num_action_chunks": policy_inputs["num_action_chunks"],
            "action_dim": policy_inputs["action_dim"],
            "valid_action_dim": policy_inputs["valid_action_dim"],
            "trajectory_representation": policy_inputs["trajectory_representation"],
            "actor_world_size": actor_world_size,
            "rollout_world_size": rollout_world_size,
            "env_world_size": env_world_size,
        },
    )

    return {
        "algorithm": name,
        "adv_type": spec.adv_type,
        "loss_type": spec.loss_type,
        "algorithm_reward_type": algorithm_reward_type,
        "logprob_type": logprob_type,
        "entropy_type": entropy_type,
        "policy_advantage_filter": policy_advantage_filter,
        "policy_advantage_min": policy_advantage_min,
        "group_size": group_size,
        "reward_name": reward_name,
        "value_type": algorithm_reward_type if add_value_head else None,
        "value_pooling": value_pooling if add_value_head else None,
        "add_value_head": add_value_head,
        "trainable_scope": trainable_scope,
        "is_lora": is_lora,
        **rollout_contract,
        **policy_inputs,
        "rollout_batch_size": rollout_batch_size,
        "actor_world_size": actor_world_size,
        "rollout_world_size": rollout_world_size,
        "env_world_size": env_world_size,
        **precision_axes,
        **env_summary,
    }


def _resolve_rollout_contract(rollout: Mapping[str, Any], policy: Mapping[str, Any]) -> dict[str, Any]:
    fixed = {key: policy[key] for key in ("action_rollout_adapter", "valid_action_dim")}
    for key, expected in fixed.items():
        if key in rollout and rollout[key] != expected:
            raise ValueError(f"rollout.{key} is derived from the checkpoint as {expected!r}. Omit it.")
    num_inference_steps = rollout.get("num_inference_steps", policy["checkpoint_num_inference_steps"])
    if type(num_inference_steps) is not int or num_inference_steps <= 0:
        raise ValueError("rollout.num_inference_steps must be a positive integer")
    noise_method = str(rollout.get("noise_method", "flow_sde")).lower()
    if noise_method not in {"flow_sde", "flow_noise", "flow_ode_noise"}:
        raise ValueError("rollout.noise_method must be flow_sde, flow_noise, or flow_ode_noise")
    noise_level = rollout.get("noise_level", 0.5)
    noise_anneal = rollout.get("noise_anneal", False)
    joint_logprob = rollout.get("joint_logprob", True)
    if type(noise_anneal) is not bool or type(joint_logprob) is not bool:
        raise ValueError("rollout.noise_anneal and rollout.joint_logprob must be booleans")
    if noise_method == "flow_ode_noise" and not joint_logprob:
        raise ValueError("rollout.joint_logprob does not apply to flow_ode_noise, which scores one transition. Omit it.")
    if type(noise_level) not in (int, float) or not math.isfinite(noise_level) or noise_level < 0:
        raise ValueError("rollout.noise_level must be finite and non-negative")
    if noise_anneal and noise_method != "flow_sde":
        raise ValueError("rollout.noise_anneal=true requires rollout.noise_method=flow_sde")
    if "noise_level" in rollout and (noise_method == "flow_noise" or noise_anneal):
        raise ValueError("rollout.noise_level applies to flow_ode_noise and flow_sde without annealing")
    if "noise_params" in rollout and not noise_anneal:
        raise ValueError("rollout.noise_params requires rollout.noise_anneal=true")
    if "noise_std_range" in rollout and noise_method != "flow_noise":
        raise ValueError("rollout.noise_std_range requires rollout.noise_method=flow_noise")
    noise_params = rollout.get("noise_params", [0.7, 0.3, 400])
    if (not isinstance(noise_params, list) or len(noise_params) != 3
            or any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in noise_params[:2])
            or type(noise_params[2]) is not int or noise_params[2] <= 0):
        raise ValueError("rollout.noise_params must be [non-negative noise_start, non-negative noise_end, positive anneal_steps]")
    noise_std_range = rollout.get("noise_std_range", [0.08, 0.16])
    if (not isinstance(noise_std_range, list) or len(noise_std_range) != 2
            or any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0 for value in noise_std_range)
            or noise_std_range[0] > noise_std_range[1]):
        raise ValueError("rollout.noise_std_range must be [min_std, max_std] with 0 < min_std <= max_std")
    resolved = {**fixed, "num_inference_steps": num_inference_steps, "noise_method": noise_method}
    if noise_method != "flow_ode_noise":
        resolved["joint_logprob"] = joint_logprob
    if noise_method == "flow_noise":
        resolved["noise_std_range"] = noise_std_range
    elif noise_anneal:
        resolved.update(noise_anneal=True, noise_params=noise_params)
    else:
        resolved["noise_level"] = float(noise_level)
    return resolved


def resolve_rl_visual_memory(
    model: Mapping[str, Any], model_path: str, *, diagnostics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from enactive.core.config.visual_memory import validate_visual_history_views
    from enactive.runtime.inference.common.checkpoint import resolve_visual_memory_config
    from enactive.runtime.inference.navigation.checkpoint_runtime import resolve_understander_sampling_config

    resolved = resolve_visual_memory_config(
        model_path,
        history_override=resolve_rl_visual_memory_history_override(model),
        diagnostics=diagnostics,
    )
    resolve_understander_sampling_config(visual_memory_config=resolved)
    validate_visual_history_views(resolved, current_views=("front",), history_views=("front",))
    return resolved


def _component_world_size_from_component_placement(
    value: Any,
    component_name: str,
) -> int:
    if isinstance(value, Mapping):
        if component_name not in value and "actor,env,rollout" not in value:
            raise ValueError(f"cluster.component_placement must assign the {component_name} component")
        placement = value.get(
            component_name,
            value.get("actor,env,rollout"),
        )
    else:
        placement = value
    if isinstance(placement, Mapping):
        placement = placement.get("placement", "")
    process_ranks: set[int] = set()
    for part in str(placement).split(","):
        part = part.strip()
        if not part:
            continue
        rank_part = part.split(":")
        if len(rank_part) > 2:
            raise ValueError("cluster.component_placement has invalid rank map syntax")
        ranks = rank_part[1] if len(rank_part) == 2 else rank_part[0]
        process_ranks.update(_parse_rank_list(ranks))
    if not process_ranks:
        raise ValueError("cluster.component_placement must assign at least one actor process")
    return len(process_ranks)


def _parse_rank_list(value: str) -> set[int]:
    text = str(value).strip()
    if not text:
        raise ValueError("cluster.component_placement contains an empty rank range")
    if text == "all":
        raise ValueError("cluster.component_placement=all is not supported by Enactive validation")
    ranks: set[int] = set()
    for item in text.split("|"):
        item = item.strip()
        if not item:
            continue
        if "-" in item:
            start_text, end_text = item.split("-", 1)
            start = int(start_text)
            end = int(end_text)
            if end < start:
                raise ValueError("cluster.component_placement rank ranges must be ascending")
            ranks.update(range(start, end + 1))
        else:
            ranks.add(int(item))
    if not ranks:
        raise ValueError("cluster.component_placement contains no ranks")
    return ranks
