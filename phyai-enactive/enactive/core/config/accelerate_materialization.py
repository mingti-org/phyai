from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from enactive.core.config.deepspeed import RUNTIME_FIELDS, validate_inline_deepspeed
from enactive.modeling.components.vlm.names import resolve_understander_backend_name


FSDP_AUTO_WRAP_POLICY = "TRANSFORMER_BASED_WRAP"
DEFAULT_ACCELERATE_BACKEND = "ds-zero2"
FSDP_LIMIT_ALL_GATHERS_BACKEND = "fsdp-limit-all-gathers"

FSDP_WRAP_CLASSES_BY_UNDERSTANDER_BACKEND: dict[str, tuple[str, ...]] = {
    "gemma3": ("Gemma3DecoderLayer", "SiglipEncoderLayer"),
    "paligemma": ("GemmaDecoderLayer", "SiglipEncoderLayer"),
    "paligemma2": ("Gemma2DecoderLayer", "SiglipEncoderLayer"),
    "qwen3_5": ("Qwen35DecoderLayer",),
    "qwen3_vl": ("Qwen3VLTextDecoderLayer",),
}

_SOURCE_SCALARS = {
    "distributed_type": str,
    "rdzv_backend": str,
    "same_network": bool,
    "debug": bool,
    "enable_cpu_affinity": bool,
}
_TOPOLOGY_COUNTS = {"num_machines", "num_processes"}
_SOURCE_OPTIONS = {
    "fsdp_config": {
        "fsdp_version", "fsdp_sharding_strategy", "fsdp_state_dict_type", "fsdp_backward_prefetch",
        "fsdp_forward_prefetch", "fsdp_offload_params", "fsdp_cpu_ram_efficient_loading",
        "fsdp_sync_module_states", "fsdp_use_orig_params", "fsdp_reshard_after_forward", "fsdp_ignored_modules",
    },
    "dynamo_config": {
        "dynamo_backend", "dynamo_mode", "dynamo_use_fullgraph", "dynamo_use_dynamic",
        "dynamo_use_regional_compilation",
    },
    "parallelism_config": {
        "parallelism_config_dp_replicate_size", "parallelism_config_dp_shard_size", "parallelism_config_tp_size",
        "parallelism_config_cp_size", "parallelism_config_cp_backend", "parallelism_config_cp_comm_strategy",
        "parallelism_config_sp_size", "parallelism_config_sp_backend", "parallelism_config_sp_seq_length",
        "parallelism_config_sp_seq_length_is_variable", "parallelism_config_sp_attn_implementation",
    },
}
_LAUNCH_DEFAULTS = {"compute_environment": "LOCAL_MACHINE", "mixed_precision": "no"}
_LEGACY_LAUNCH_DEFAULTS = {
    "downcast_bf16": "no", "machine_rank": 0, "main_training_function": "main", "tpu_env": [],
    "tpu_use_cluster": False, "tpu_use_sudo": False, "use_cpu": False,
}
_WRAP_OPTIONS = {"auto_wrap_policy", "transformer_layer_cls_to_wrap", "min_num_params"}
_PRECISION_MESSAGE = "Configure precision through runtime.compute_precision and the other Runtime precision fields."
_RESERVED_SOURCE_OPTIONS = {
    "compute_environment": "The unified GPU launcher selects LOCAL_MACHINE.",
    "mixed_precision": _PRECISION_MESSAGE,
    "fp16": _PRECISION_MESSAGE,
    "fp8_config": "Runtime selects FP8 with backend defaults. The launcher cannot forward this map.",
    "gpu_ids": "Select devices with --cuda or CUDA_VISIBLE_DEVICES.",
    "machine_rank": "Set --node-rank or NODE_RANK for this node.",
    "main_process_ip": "Set --main-ip or MAIN_NODE_IP on the launcher.",
    "main_process_port": "Set --master-port or MASTER_PORT on the launcher.",
    "dynamo_backend": "Use dynamo_config.dynamo_backend.",
    **dict.fromkeys(
        ("use_cpu", "main_training_function", "downcast_bf16", "tpu_env", "tpu_use_cluster", "tpu_use_sudo",
         "tpu_name", "tpu_zone", "tpu_vm", "command_file", "commands"),
        "The unified GPU launcher supplies the platform settings.",
    ),
}


@dataclass(frozen=True)
class AccelerateSourceIssue:
    code: str
    location: str
    message: str


def source_accelerate_issues(config: dict[str, Any]) -> tuple[AccelerateSourceIssue, ...]:
    """Check the editable topology before adding launcher and model values."""
    issues: list[AccelerateSourceIssue] = []

    def add(location: str, message: str, code: str = "accelerate.source_field") -> None:
        issues.append(AccelerateSourceIssue(code, location, message))

    if not isinstance(config, dict):
        add("accelerate", "Accelerate source must be a mapping.")
        return tuple(issues)

    backend = str(config.get("distributed_type", "")).strip().upper()
    if backend not in {"NO", "MULTI_GPU", "FSDP", "DEEPSPEED"}:
        add("accelerate.distributed_type", "Select NO, MULTI_GPU, FSDP, or DEEPSPEED for local GPU training.")

    for key, value in config.items():
        location = f"accelerate.{key}"
        if key in _RESERVED_SOURCE_OPTIONS:
            code = "accelerate.precision_source" if key in {"mixed_precision", "fp16"} else "accelerate.source_field"
            add(location, _RESERVED_SOURCE_OPTIONS[key], code)
        elif key in _TOPOLOGY_COUNTS:
            if type(value) is not int or value < 1:
                add(location, "must be a positive integer", location)
        elif key in _SOURCE_SCALARS:
            expected = _SOURCE_SCALARS[key]
            if type(value) is not expected:
                add(location, f"Expected {expected.__name__}.")
        elif key in _SOURCE_OPTIONS:
            if not isinstance(value, dict):
                add(location, "Expected a mapping.")
                continue
            for option in value:
                option_location = f"{location}.{option}"
                if key == "fsdp_config" and str(option).removeprefix("fsdp_") in _WRAP_OPTIONS:
                    add(option_location, "FSDP wrapping is derived from the Model.", "accelerate.fsdp_model_wrap_source")
                elif key == "fsdp_config" and option in {"fsdp_activation_checkpointing", "activation_checkpointing"}:
                    add(option_location, "Set runtime.use_gradient_checkpointing and the per-stream Runtime flags.")
                elif key == "fsdp_config" and option in {"fsdp_limit_all_gathers", "limit_all_gathers"}:
                    add(option_location, "Accelerate uses the FSDP plugin's default limit_all_gathers behavior.")
                elif option not in _SOURCE_OPTIONS[key]:
                    add(option_location, "Use a supported canonical Accelerate option in this mapping.")
            if key == "fsdp_config" and value and backend != "FSDP":
                add(location, "FSDP options require distributed_type: FSDP.")
        elif key == "deepspeed_config":
            if backend != "DEEPSPEED":
                add(location, "DeepSpeed options require distributed_type: DEEPSPEED.")
        else:
            add(location, "Unsupported source topology field.")

    processes = config.get("num_processes")
    machines = config.get("num_machines")
    if (
        type(processes) is int and processes > 0
        and type(machines) is int and machines > 0
        and processes % machines
    ):
        add("accelerate.num_processes", "must be divisible by accelerate.num_machines", "accelerate.topology")

    if backend == "DEEPSPEED":
        inline = config.get("deepspeed_config")
        if isinstance(inline, dict):
            for key in RUNTIME_FIELDS:
                if key in inline:
                    add(f"accelerate.deepspeed_config.{key}", f"training runtime owns {key}", "accelerate.deepspeed_schema")
            inline = {key: value for key, value in inline.items() if key not in RUNTIME_FIELDS}
        try:
            validate_inline_deepspeed(inline, source=True)
        except ValueError as exc:
            add("accelerate.deepspeed_config", str(exc), "accelerate.deepspeed_schema")
    return tuple(issues)


def validate_source_accelerate_config(config: dict[str, Any]) -> None:
    issues = source_accelerate_issues(config)
    if issues:
        raise ValueError("\n".join(f"{issue.location}: {issue.message}" for issue in issues))


def resolve_accelerate_launch_world_size(
    config: dict[str, Any],
    *,
    num_machines: int,
    num_processes: int | None,
) -> int:
    validate_source_accelerate_config(config)
    configured_machines = config.get("num_machines")
    configured_processes = config.get("num_processes")
    if configured_machines != num_machines:
        raise ValueError(
            "Accelerate topology does not match this launch. "
            f"accelerate.num_machines={configured_machines}, expected {num_machines}."
        )
    if configured_processes is None:
        raise ValueError("accelerate.num_processes is required for training launch")
    if num_processes is not None and num_processes != configured_processes:
        raise ValueError(
            "Accelerate topology does not match this launch. "
            f"accelerate.num_processes={configured_processes}, expected {num_processes}."
        )
    return configured_processes


def resolved_accelerate_configs_match(existing: dict[str, Any], requested: dict[str, Any]) -> bool:
    """Compare launch projections with legacy repository snapshots on resume."""
    previous = materialize_accelerate_config_for_model(existing, None)
    for key, default in _LEGACY_LAUNCH_DEFAULTS.items():
        if key in previous and type(previous[key]) is type(default) and previous[key] == default:
            previous.pop(key)
    fsdp = previous.get("fsdp_config")
    if isinstance(fsdp, dict):
        if type(fsdp.get("fsdp_limit_all_gathers")) is bool:
            fsdp.pop("fsdp_limit_all_gathers")
        if fsdp.get("fsdp_activation_checkpointing") is False:
            fsdp.pop("fsdp_activation_checkpointing")
    return previous == requested


def _resolve_understander_backend(model: dict[str, Any]) -> str:
    """Resolve the same canonical backend name used by model construction."""

    if "vlm_backend" in model:
        raise ValueError("model.vlm_backend is retired; use understander_backend")
    nested = model.get("vlm_config")
    return resolve_understander_backend_name(
        model.get("understander_backend"),
        nested.get("backend") if isinstance(nested, dict) else None,
    ) or ""


def model_fsdp_wrap_classes(model_config: dict[str, Any] | None) -> tuple[str, ...]:
    if not isinstance(model_config, dict):
        return ()
    model = model_config.get("model")
    if not isinstance(model, dict):
        model = model_config.get("model_args")
    if not isinstance(model, dict):
        model = model_config
    backend = _resolve_understander_backend(model)
    return FSDP_WRAP_CLASSES_BY_UNDERSTANDER_BACKEND.get(backend, ())


def runtime_prefers_fsdp_limit_all_gathers(runtime_config: dict[str, Any] | None) -> bool:
    if not isinstance(runtime_config, dict):
        return False
    runtime = runtime_config.get("runtime")
    if not isinstance(runtime, dict):
        runtime = runtime_config
    return runtime.get("parameter_ema_decay") is not None


def preferred_accelerate_backend_for_training(
    runtime_config: dict[str, Any] | None = None,
    *,
    model_preset_entry: dict[str, Any] | None = None,
) -> str:
    if isinstance(model_preset_entry, dict):
        preferred = str(model_preset_entry.get("accelerate_prefer_backend") or "").strip()
        if preferred:
            return preferred
    if runtime_prefers_fsdp_limit_all_gathers(runtime_config):
        return FSDP_LIMIT_ALL_GATHERS_BACKEND
    return DEFAULT_ACCELERATE_BACKEND


def materialize_accelerate_config_for_model(
    accelerate_config: dict[str, Any] | None,
    model_config: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Project source choices into the native launch YAML."""
    if accelerate_config is None:
        return None
    resolved = deepcopy(accelerate_config)
    distributed_type = str(resolved.get("distributed_type", "NO")).strip().upper()
    if "distributed_type" in resolved:
        resolved["distributed_type"] = distributed_type
    for key, value in _LAUNCH_DEFAULTS.items():
        resolved.setdefault(key, value)
    if distributed_type == "DEEPSPEED":
        inline = resolved.get("deepspeed_config")
        if isinstance(inline, dict):
            for key in RUNTIME_FIELDS:
                inline.setdefault(key, "auto")
    if distributed_type != "FSDP":
        return resolved

    classes = model_fsdp_wrap_classes(model_config)
    if not classes:
        return resolved

    fsdp_config = resolved.get("fsdp_config")
    if not isinstance(fsdp_config, dict):
        fsdp_config = {}
        resolved["fsdp_config"] = fsdp_config
    fsdp_config["fsdp_auto_wrap_policy"] = FSDP_AUTO_WRAP_POLICY
    fsdp_config["fsdp_transformer_layer_cls_to_wrap"] = ",".join(classes)
    return resolved
