"""Translate Enactive RL configuration into an executable RLinf launch."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
import subprocess
from typing import Any

import yaml

from .config import validate_rl_config
from .backends import EnvBuildContext, get_backend_from_config
from enactive.core.common.artifacts import safe_path_part as _safe_path_part


DEFAULT_ENCODER_SEQ_LENGTH = 256


@dataclass(frozen=True)
class RLinfLaunchSpec:
    """Materialized RLinf command, environment, and generated configuration."""

    command: list[str]
    environment: dict[str, str]
    config_path: Path
    config: dict[str, Any]


def resolve_rlinf_root(repo_root: Path, config: dict[str, Any] | None = None) -> Path:
    """Resolve the repository-pinned, read-only RLinf submodule."""
    configured = str(((config or {}).get("rlinf") or {}).get("path", "")).strip()
    root = Path(repo_root).expanduser().resolve() / "third_party/RLinf"
    if configured and (repo_root / Path(configured).expanduser()).resolve() != root:
        raise ValueError("RLinf must use the pinned third_party/RLinf submodule")
    base_policy = root / "rlinf/models/embodiment/base_policy.py"
    if not base_policy.is_file():
        raise ValueError(
            f"RLinf submodule is not initialized: {base_policy}. "
            "Run `git submodule update --init --recursive`."
        )
    _assert_rlinf_submodule_clean(Path(repo_root).expanduser().resolve(), root)
    return root


def _assert_rlinf_submodule_clean(repo_root: Path, rlinf_root: Path) -> None:
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=rlinf_root,
        text=True,
        capture_output=True,
        check=False,
    )
    if status.returncode != 0:
        raise ValueError(f"failed to inspect RLinf submodule: {status.stderr.strip()}")
    if status.stdout.strip():
        raise ValueError(
            "RLinf submodule must be clean; put Enactive-specific adapters in "
            "enactive/training/rl/rlinf instead of editing third_party/RLinf:\n"
            f"{status.stdout.strip()}"
        )
    expected = subprocess.run(
        ["git", "ls-tree", "HEAD", "third_party/RLinf"],
        cwd=repo_root,
        text=True,
        capture_output=True,
        check=False,
    ).stdout.split()
    actual = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=rlinf_root,
        text=True,
        capture_output=True,
        check=False,
    ).stdout.strip()
    expected_sha = expected[2] if len(expected) >= 3 else ""
    if expected_sha and actual and expected_sha != actual:
        raise ValueError(
            "RLinf submodule HEAD does not match the root gitlink: "
            f"expected={expected_sha} actual={actual}"
        )


def build_rlinf_config(config, **kwargs):
    from enactive.training.rl.algorithms.registry import get_rl_algorithm

    return get_rl_algorithm(config["algorithm"]["name"]).build_config(config, **kwargs)


def _build_on_policy_config(
    config: dict[str, Any],
    *,
    config_path: Path,
    rlinf_root: Path,
    evaluate: bool,
) -> dict[str, Any]:
    """Build the complete Hydra configuration consumed by RLinf."""
    summary = validate_rl_config(config)
    env_backend = get_backend_from_config(config)
    algorithm = config["algorithm"]
    model = config["model"]
    training = config["training"]

    group_size = summary["group_size"]
    rollout_batch_size = summary["rollout_batch_size"]
    rollout_epoch = summary["rollout_epoch"]
    precision = str(summary["parameter_precision"])
    compute_precision = str(summary["compute_precision"])
    reduce_precision = str(summary["fsdp_reduce_precision"])
    optimizer_precision = str(summary["optimizer_precision"])
    experiment_name = str(
        training.get(
            "experiment_name",
            f"policy_{env_backend.name}_{summary['algorithm']}",
        )
    )
    output_dir = str(training.get("output_dir", f"outputs/rl/{env_backend.name}"))
    run_metadata = _run_metadata(
        config_path=Path(config_path),
        experiment_name=experiment_name,
        output_dir=output_dir,
    )
    run_output_dir_path = _run_output_dir(
        output_dir=output_dir,
        config_name=str(run_metadata["config_name"]),
        run_stamp=str(run_metadata["run_stamp"]),
    )
    run_output_dir = str(run_output_dir_path)
    env_pair = env_backend.build_rlinf_envs(
        config,
        context=EnvBuildContext(
            config_path=Path(config_path),
            run_output_dir=run_output_dir_path,
            run_metadata=run_metadata,
            reward=dict(config.get("reward") or {"type": "navigation_outcome"}),
            summary=summary,
            evaluate=evaluate,
        ),
    )
    placement = _component_placement(
        (config.get("cluster") or {}).get("component_placement", "0-0")
    )
    algorithm_reward_type = summary["algorithm_reward_type"]
    logprob_type = summary["logprob_type"]
    entropy_type = summary["entropy_type"]
    add_value_head = bool(summary["add_value_head"])
    value_type = summary["value_type"] or algorithm_reward_type
    trainable_scope = summary["trainable_scope"]
    is_lora = bool(summary["is_lora"])
    lora_config = _build_lora_config(model) if is_lora else {}
    policy_input_contract = _policy_input_contract(
        model=model,
        training=training,
        summary=summary,
        precision=precision,
        run_output_dir=run_output_dir,
    )
    policy_model = {
        "model_type": "policy_model",
        "model_path": summary["model_path"],
        "compute_precision": compute_precision,
        "parameter_precision": precision,
        "optimizer_precision": optimizer_precision,
        **policy_input_contract,
        "rollout": {key: summary[key] for key in (
            "valid_action_dim", "num_inference_steps", "action_rollout_adapter", "noise_method", "noise_level",
            "noise_anneal", "noise_params", "noise_std_range", "joint_logprob",
        ) if key in summary},
        "trainable_scope": trainable_scope,
        "add_value_head": add_value_head,
        "value_type": value_type,
        "value_after_vlm": bool(model.get("value_after_vlm", False)),
        "value_pooling": summary["value_pooling"],
        "value_head_hidden_sizes": list(model.get("value_head_hidden_sizes", [512, 256, 128])),
        "value_head_activation": str(model.get("value_head_activation", "relu")),
        "value_head_bias_last": bool(model.get("value_head_bias_last", True)),
        "detach_critic_input": bool(model.get("detach_critic_input", True)),
        "is_lora": False,
        "lora_rank": int(model.get("lora_rank", 32)),
        "lora_alpha": int(model.get("lora_alpha", 256)),
        "lora_dropout": float(model.get("lora_dropout", 0.05)),
        "lora_target_modules": model.get("lora_target_modules", _DEFAULT_LORA_TARGET_MODULES),
        "lora_config": lora_config,
    }

    generated = {
        "cluster": {
            "num_nodes": int((config.get("cluster") or {}).get("num_nodes", 1)),
            "component_placement": placement,
        },
        "runner": {
            "task_type": "embodied",
            "logger": {
                "log_path": run_output_dir,
                "project_name": str(training.get("project_name", "enactive")),
                "experiment_name": experiment_name,
                "logger_backends": list(training.get("logger_backends", ["tensorboard"])),
            },
            "seq_length": int(
                model.get("encoder_seq_length", DEFAULT_ENCODER_SEQ_LENGTH)
            ),
            "max_epochs": int(training.get("max_epochs", 1000)),
            "max_steps": int(training.get("max_steps", -1)),
            "only_eval": bool(evaluate),
            "val_check_interval": 1 if evaluate else int(training.get("val_check_interval", -1)),
            "save_interval": int(training.get("save_interval", 40)),
            "resume_dir": training.get("resume_dir"),
            "ckpt_path": training.get("ckpt_path"),
            "weight_sync_interval": int(training.get("weight_sync_interval", 1)),
            "per_worker_log": bool(training.get("per_worker_log", False)),
            "per_worker_log_path": None,
            "use_training_pipeline": False,
        },
        "algorithm": {
            "name": summary["algorithm"],
            "normalize_advantages": bool(algorithm.get("normalize_advantages", True)),
            "group_size": group_size,
            "rollout_epoch": 1 if evaluate else rollout_epoch,
            "eval_rollout_epoch": int(algorithm.get("eval_rollout_epoch", 1)),
            "reward_type": algorithm_reward_type,
            "logprob_type": logprob_type,
            "entropy_type": entropy_type,
            "update_epoch": int(algorithm.get("update_epoch", 1)),
            "adv_type": summary["adv_type"],
            "loss_type": summary["loss_type"],
            "calculate_entropy": bool(algorithm.get("calculate_entropy", True)),
            "entropy_bonus": float(algorithm.get("entropy_bonus", 0.0)),
            "kl_beta": float(algorithm.get("kl_beta", 0.0)),
            "kl_penalty_type": str(algorithm.get("kl_penalty_type", "kl")),
            "policy_advantage_filter": summary["policy_advantage_filter"],
            "policy_advantage_min": summary["policy_advantage_min"],
            "advantage_clip": float(algorithm.get("advantage_clip", 0.0)),
            "policy_skip_if_no_active_advantage": bool(
                algorithm.get("policy_skip_if_no_active_advantage", False)
            ),
            "policy_skip_max_abs_kl": float(algorithm.get("policy_skip_max_abs_kl", 0.0)),
            "policy_skip_max_clip_fraction": float(
                algorithm.get("policy_skip_max_clip_fraction", 0.0)
            ),
            "policy_skip_max_ratio_abs": float(algorithm.get("policy_skip_max_ratio_abs", 0.0)),
            "clip_ratio_high": float(algorithm.get("clip_ratio_high", 0.2)),
            "clip_ratio_low": float(algorithm.get("clip_ratio_low", 0.2)),
            "clip_log_ratio_min": (
                float(algorithm["clip_log_ratio_min"])
                if algorithm.get("clip_log_ratio_min") is not None
                else None
            ),
            "clip_log_ratio_max": (
                float(algorithm["clip_log_ratio_max"])
                if algorithm.get("clip_log_ratio_max") is not None
                else None
            ),
            "gamma": float(algorithm.get("gamma", 1.0 if summary["algorithm"] == "grpo" else 0.99)),
            "gae_lambda": float(algorithm.get("gae_lambda", 1.0 if summary["algorithm"] == "grpo" else 0.95)),
            "value_clip": float(algorithm.get("value_clip", 0.2)),
            "huber_delta": float(algorithm.get("huber_delta", 10.0)),
            "filter_rewards": bool(algorithm.get("filter_rewards", False)),
            "rewards_lower_bound": float(algorithm.get("rewards_lower_bound", 0.0)),
            "rewards_upper_bound": float(algorithm.get("rewards_upper_bound", 1.0)),
            "sampling_params": {
                "do_sample": True,
                "temperature_train": 1.0,
                "temperature_eval": 0.0,
                "top_k": 0,
                "top_p": 1.0,
                "repetition_penalty": 1.0,
            },
            "length_params": {
                "max_new_token": None,
                "max_length": int(
                    model.get("encoder_seq_length", DEFAULT_ENCODER_SEQ_LENGTH)
                ),
                "min_length": 1,
            },
        },
        "data": {
            "rollout_batch_size": rollout_batch_size,
        },
        "env": {
            "backend": env_backend.name,
            "group_name": "EnvGroup",
            "train": {**env_pair.train, "rollout_epoch": 1 if evaluate else rollout_epoch},
            "eval": {**env_pair.eval, "rollout_epoch": int(algorithm.get("eval_rollout_epoch", 1))},
        },
        "rollout": {
            "group_name": "RolloutGroup",
            "generation_backend": "huggingface",
            "enable_offload": bool(training.get("rollout_enable_offload", False)),
            "pipeline_stage_num": 1,
            "collect_prev_infos": True,
            "collect_transitions": False,
            "model": policy_model,
        },
        "actor": {
            "group_name": "ActorGroup",
            "training_backend": "fsdp",
            "micro_batch_size": int(training["micro_batch_size"]),
            "global_batch_size": int(training["global_batch_size"]),
            "seed": int(training.get("seed", 42)),
            "enable_offload": bool(training.get("actor_enable_offload", False)),
            "predict_mode_argument": True,
            "model": {**deepcopy(policy_model), "load_to_device": True},
            "optim": {
                "lr": float(training["learning_rate"]),
                "value_lr": float(training.get("value_lr", training["learning_rate"] if add_value_head else 0.0)),
                "critic_warmup_steps": int(training.get("critic_warmup_steps", 0)),
                "adam_beta1": float(training.get("adam_beta1", 0.9)),
                "adam_beta2": float(training.get("adam_beta2", 0.95)),
                "adam_eps": float(training.get("adam_eps", 1.0e-8)),
                "weight_decay": float(training.get("weight_decay", 0.01)),
                "clip_grad": float(training.get("clip_grad", 1.0)),
            },
            "combine_reference_model": float(algorithm.get("kl_beta", 0.0)) > 0.0,
            "fsdp_config": {
                "strategy": "fsdp",
                "save_full_model_weights": True,
                "sharding_strategy": str(training.get("sharding_strategy", "no_shard")),
                "gradient_checkpointing": False,
                "cpu_offload": False,
                "offload_pin_memory": False,
                "reshard_after_forward": True,
                "enable_gradient_accumulation": True,
                "forward_prefetch": False,
                "limit_all_gathers": False,
                "backward_prefetch": None,
                "use_orig_params": bool(training.get("fsdp_use_orig_params", True)),
                "use_liger_kernel": False,
                "mixed_precision": {
                    "param_dtype": precision,
                    "reduce_dtype": reduce_precision,
                    "buffer_dtype": precision,
                },
                "amp_autocast": {"enabled": False, "precision": precision},
                "grad_scaler": {"enabled": False},
            },
        },
        "reward": {"use_reward_model": False},
        "critic": {"use_critic_model": False},
        "weight_syncer": {
            "type": "patch",
            "patch": {
                "snapshot_device": "cpu",
                "delta_encoding": True,
                "compression": "none",
                "init_sync": {
                    "enabled": True,
                    "prefixes": None,
                    "bucket_size": 134217728,
                },
            },
        },
    }
    return generated


def build_launch_spec(
    config: dict[str, Any],
    *,
    config_path: Path,
    repo_root: Path,
    evaluate: bool,
    generated_dir: Path,
    python_executable: str | None = None,
) -> RLinfLaunchSpec:
    """Write the generated config and return the subprocess launch contract."""
    rlinf_root = resolve_rlinf_root(repo_root, config)
    generated = build_rlinf_config(
        config,
        config_path=config_path,
        rlinf_root=rlinf_root,
        evaluate=evaluate,
    )
    output_dir = Path(generated_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    env_backend = get_backend_from_config(config)
    output_path = output_dir / f"policy_{env_backend.name}.yaml"
    output_path.write_text(
        yaml.safe_dump(generated, sort_keys=False),
        encoding="utf-8",
    )

    import os

    environment = dict(os.environ)
    pythonpath = [str(Path(repo_root).resolve()), str(rlinf_root)]
    existing = environment.get("PYTHONPATH")
    if existing:
        pythonpath.append(existing)
    environment["PYTHONPATH"] = os.pathsep.join(pythonpath)
    if python_executable:
        command = [python_executable, "-m", "enactive.training.rl.entrypoint", "--config", str(output_path)]
    else:
        command = [
            "uv",
            "run",
            "--group",
            "rl",
            "python",
            "-m",
            "enactive.training.rl.entrypoint",
            "--config",
            str(output_path),
        ]
    return RLinfLaunchSpec(command, environment, output_path, generated)


def _component_placement(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        placement = value.strip() or "0-0"
        return {"actor,env,rollout": placement}
    if not isinstance(value, Mapping):
        raise ValueError("cluster.component_placement must be a string or mapping")
    allowed = {"actor", "rollout", "env", "actor,env,rollout"}
    result: dict[str, Any] = {}
    for key, placement in value.items():
        name = str(key).strip()
        if name not in allowed:
            raise ValueError(f"unsupported component_placement key: {name}")
        if isinstance(placement, Mapping):
            nested = dict(placement)
            text = str(nested.get("placement", "")).strip()
            if not text:
                raise ValueError(f"component_placement.{name}.placement must be non-empty")
            nested["placement"] = text
            result[name] = nested
            continue
        text = str(placement).strip()
        if not text:
            raise ValueError(f"component_placement.{name} must be non-empty")
        result[name] = text
    return result or {"actor,env,rollout": "0-0"}


_DEFAULT_LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

_POLICY_INPUT_OPTIONAL_KEYS = (
    "history_buffer_len",
    "visual_memory_history_override",
    "disable_past_actions",
)


def _policy_input_contract(
    *,
    model: dict[str, Any],
    training: dict[str, Any],
    summary: dict[str, Any],
    precision: str,
    run_output_dir: str,
) -> dict[str, Any]:
    contract = {
        "enactive_model_type": summary["model_type"],
        "precision": precision,
        "encoder_seq_length": int(model.get("encoder_seq_length", DEFAULT_ENCODER_SEQ_LENGTH)),
        "log_processor_lengths": bool(training.get("log_processor_lengths", False)),
        "processor_length_log_dir": str(Path(run_output_dir) / "processor_lengths"),
        "num_action_chunks": summary["num_action_chunks"],
        "action_dim": summary["action_dim"],
        **{key: summary[key] for key in (
            "prompt_path", "metadata_path", "embodiment_id", "trajectory_representation", "action_norm_mode",
            "reduce_action_horizon_stats", "navigation_normalization_task",
        )},
    }
    for key in _POLICY_INPUT_OPTIONAL_KEYS:
        if key in model:
            contract[key] = model[key]
    return contract


def _run_output_dir(*, output_dir: str, config_name: str, run_stamp: str) -> Path:
    stamp = str(run_stamp).strip()
    if not stamp:
        raise ValueError("run_metadata.run_stamp must be non-empty")
    date_part, _, time_part = stamp.partition("_")
    if not date_part or not time_part:
        raise ValueError("run_metadata.run_stamp must use YYYYMMDD_HHMMSS")
    return (
        Path(output_dir)
        / _safe_path_part(date_part)
        / f"{_safe_path_part(config_name)}_{_safe_path_part(time_part)}"
    )



def _run_metadata(
    *,
    config_path: Path,
    experiment_name: str,
    output_dir: str,
) -> dict[str, Any]:
    cst = timezone(timedelta(hours=8))
    now = datetime.now(timezone.utc).astimezone(cst)
    return {
        "config_name": config_path.stem,
        "config_path": str(config_path),
        "experiment_name": str(experiment_name),
        "output_dir": str(output_dir),
        "run_started_at": now.isoformat(timespec="seconds"),
        "run_stamp": f"{now:%Y%m%d_%H%M%S}",
    }


def _build_lora_config(model: dict[str, Any]) -> dict[str, Any]:
    target_modules = model.get("lora_target_modules", _DEFAULT_LORA_TARGET_MODULES)
    if isinstance(target_modules, str):
        target_modules = [
            item.strip()
            for item in target_modules.split(",")
            if item.strip()
        ]
    return {
        "r": int(model.get("lora_rank", 32)),
        "lora_alpha": int(model.get("lora_alpha", 256)),
        "lora_dropout": float(model.get("lora_dropout", 0.05)),
        "bias": str(model.get("lora_bias", "none")),
        "task_type": str(model.get("lora_task_type", "CAUSAL_LM")),
        "target_modules": list(target_modules),
    }


__all__ = [
    "RLinfLaunchSpec",
    "build_launch_spec",
    "build_rlinf_config",
    "resolve_rlinf_root",
]
