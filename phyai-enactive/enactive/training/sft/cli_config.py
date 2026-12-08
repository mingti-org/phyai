from __future__ import annotations

import json
from copy import copy
from dataclasses import Field, fields
from functools import cache
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, get_args, get_origin, get_type_hints

from enactive.core.config.source_fields import CHECKPOINT_LAUNCH_FIELDS
from enactive.core.config.yaml_io import read_yaml_mapping
from enactive.modeling.models.common.operator_config import validate_operator_config


_MODEL_SECTIONS = {"model", "model_args"}
_EXECUTION_SECTIONS = {"training", "training_args"}
_RUNTIME_SECTIONS = {"runtime", "train_runtime", "artifact", "data", "data_args"} | _EXECUTION_SECTIONS
_SECTIONS = _MODEL_SECTIONS | _RUNTIME_SECTIONS
_DATA_OWNED_FIELDS = {"action_horizon", "vla_dataset_config_path"}

# Runtime owns the training data-reader options parsed by CoTrainDataArguments.
_RUNTIME_DATA_READER_FIELDS = {
    "goal_step", "group_by_vla_length", "memory_size", "memory_step", "prompt_path",
}
_LEGACY_TRAINING_READER_FIELDS = {"goal_step", "memory_step"}

_NON_SOURCE_ARGUMENTS = {
    "dataset_backend": "Data derives the reader kind from datasets[].adapter.",
    "understander_memory_size": "The reader count comes from the Prompt recipe and Model visual history.",
    "accelerate_config_path": "Select the topology with --accelerate or ACCELERATE_CONFIG.",
    "output_dir": "Select the run directory with --output or OUTPUT_DIR.",
    "ignore_data_skip": "The launcher owns resume data skipping through IGNORE_DATA_SKIP.",
    "remove_unused_columns": "The trainer retains the columns required by its input pipeline.",
    "local_rank": "Accelerate sets the rank for each process.",
    "_n_gpu": "Transformers derives the GPU count from the device state.",
    "use_legacy_prediction_loop": "Enactive evaluation uses the current Trainer prediction loop.",
    "disable_xformers": "The unified trainer ignores this component-only option.",
    "gradient_checkpointing": "Set runtime.use_gradient_checkpointing and the per-stream Runtime flags.",
    "gradient_checkpointing_kwargs": "Enactive's per-stream Runtime policy owns gradient checkpointing.",
    "per_gpu_train_batch_size": "Set training.per_device_train_batch_size.",
    "per_gpu_eval_batch_size": "Set training.per_device_eval_batch_size.",
    **dict.fromkeys(
        ("deepspeed", "fsdp", "fsdp_config", "fsdp_min_num_params", "fsdp_transformer_layer_cls_to_wrap",
         "parallelism_config", "accelerator_config"),
        "Configure the distributed backend through --accelerate.",
    ),
    **dict.fromkeys(
        ("bf16", "fp16", "bf16_full_eval", "fp16_full_eval", "fp16_opt_level", "half_precision_backend", "fp16_backend"),
        "Configure precision through runtime.compute_precision and the other Runtime precision fields.",
    ),
}


@cache
def _model_yaml_inventory(model_arguments: type) -> dict[str, Field]:
    """Expose YAML annotations on field views. HfArgumentParser forwards raw field metadata to argparse."""
    from enactive.core.config.validation import MODEL_FORBIDDEN_TRAINING_RUNTIME_FIELDS
    from enactive.training.sft.args import EnactiveTrainingArguments, TrainingRuntimeArguments

    excluded = CHECKPOINT_LAUNCH_FIELDS | _DATA_OWNED_FIELDS | MODEL_FORBIDDEN_TRAINING_RUNTIME_FIELDS
    excluded |= _NON_SOURCE_ARGUMENTS.keys()
    excluded |= _RUNTIME_DATA_READER_FIELDS | {
        item.name for schema in (TrainingRuntimeArguments, EnactiveTrainingArguments) for item in fields(schema)
    }
    hints = get_type_hints(model_arguments, include_extras=True)
    inventory = {}
    for item in fields(model_arguments):
        if not item.init or item.name in excluded:
            continue
        hint = hints[item.name]
        metadata = {"yaml_json": False, **item.metadata}
        if get_origin(hint) is Annotated:
            hint, *annotations = get_args(hint)
            for annotation in annotations:
                if isinstance(annotation, dict):
                    metadata.update(annotation)
        view = copy(item)
        view.type = hint
        view.metadata = MappingProxyType(metadata)
        inventory[item.name] = view
    return inventory


def model_yaml_fields(model_type: str | None = None, generator_core: str | None = None) -> dict[str, Field]:
    """Return accepted Model YAML roots, optionally projected for a family or generator core.

    An explicit empty ``yaml_scopes`` tuple marks a parser-only field in the unfiltered inventory.
    """
    from enactive.training.sft.args import ModelArguments

    inventory = _model_yaml_inventory(ModelArguments)
    if model_type is None and generator_core is None:
        return inventory.copy()

    from enactive.modeling.components.catalog import component_specs
    from enactive.modeling.models.common.model_catalog import model_execution_spec

    family = (model_type or "layerwise").strip().lower()
    cores = [
        spec.config_value for spec in component_specs(kind="generator", model_type=family, config_scope="model")
        if spec.config_key == "model.generator_core"
    ]
    if generator_core is not None:
        if not cores:
            raise ValueError(f"model_type={family!r} does not accept generator_core")
        cores = [generator_core.strip().lower()]

    scopes = {family}
    structural_fields = set()
    for core in cores or [None]:
        execution = model_execution_spec(family, {"generator_core": core} if core is not None else {})
        scopes.update(execution.capabilities.enabled_names())
        structural_fields.update(getattr(execution, "structural_fields", ()))
        if core is not None:
            scopes.add(f"{family}/{core}")
    return {
        name: item for name, item in inventory.items()
        if not scopes.isdisjoint(item.metadata.get("yaml_scopes", (family,)))
        and (not item.metadata.get("yaml_requires_structural_field") or name in structural_fields)
    }


def yaml_value_to_cli(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, bool):
        return ["true" if value else "false"]
    if isinstance(value, dict):
        return [",".join(f"{k}={v}" for k, v in value.items())]
    if isinstance(value, (list, tuple)):
        return [",".join(str(v) for v in value)]
    return [str(value)]


def yaml_config_value_to_cli(key: str, value) -> list[str]:
    model_field = model_yaml_fields().get(key)
    if model_field is not None and model_field.metadata["yaml_json"] and isinstance(value, (dict, bool, list)):
        return [json.dumps(value, ensure_ascii=False)]
    if key in {"objectives", "lr_scheduler_kwargs", "parameter_precision_overrides"} and isinstance(value, (bool, dict)):
        return [json.dumps(value, ensure_ascii=False)]
    return yaml_value_to_cli(value)


def _config_fields(data: dict, *, scope: str) -> dict[str, tuple[str, object]]:
    from enactive.core.config.composition import validate_model_source_ownership
    from enactive.core.config.validation import (
        MODEL_FORBIDDEN_TRAINING_RUNTIME_FIELDS,
        RUNTIME_FORBIDDEN_MODEL_FIELDS,
        misplaced_model_training_fields,
    )
    from enactive.training.sft.args import EnactiveTrainingArguments, TrainingRuntimeArguments

    if not isinstance(data, dict):
        raise ValueError("YAML config must contain a mapping at top level.")
    model_fields = model_yaml_fields().keys()
    runtime_arguments = {item.name for item in fields(TrainingRuntimeArguments)}
    runtime_fields = runtime_arguments | _RUNTIME_DATA_READER_FIELDS
    trainer_fields = {item.name for item in fields(EnactiveTrainingArguments)}
    forbidden_in_model = runtime_fields | trainer_fields | MODEL_FORBIDDEN_TRAINING_RUNTIME_FIELDS
    forbidden_in_runtime = model_fields - runtime_fields | RUNTIME_FORBIDDEN_MODEL_FIELDS - {"online_policy_contract"}
    sections = _MODEL_SECTIONS if scope == "model" else _RUNTIME_SECTIONS
    # Retain the legacy flat form for a single scoped file.
    sectioned = bool(_SECTIONS.intersection(data))
    entries = data.items() if sectioned else [(scope, data)]
    flat: dict[str, tuple[str, object]] = {}
    for section, mapping in entries:
        if section not in sections:
            if section in _RUNTIME_SECTIONS and isinstance(mapping, dict) and "operators" in mapping:
                raise ValueError(f"{section}.operators belongs at model scope")
            raise ValueError(f"Section or root field {section!r} does not belong in a {scope} config file")
        if not isinstance(mapping, dict):
            raise ValueError(f"{section} must be a mapping")
        validate_operator_config(mapping)
        if section in _MODEL_SECTIONS:
            for key, location in misplaced_model_training_fields(mapping, section=section):
                raise ValueError(f"{location} belongs in the Runtime config at runtime.{key}")
        for raw_key, value in mapping.items():
            if not isinstance(raw_key, str) or raw_key in _SECTIONS:
                raise ValueError(f"Invalid field {raw_key!r} in {section}")
            key = raw_key.replace("-", "_")
            location = f"{section}.{raw_key}"
            if key == "understander_state_prompt_dims":
                raise ValueError(
                    f"Remove {location}. Training derives the state prompt width from Data "
                    "and resume restores it from the checkpoint."
                )
            if key in CHECKPOINT_LAUNCH_FIELDS:
                raise ValueError(f"{location} belongs outside Model and Runtime YAML; select --init or --resume-from-checkpoint for training, or prepare sources with ckpt export-init")
            if key in _DATA_OWNED_FIELDS:
                raise ValueError(f"{location} belongs to the Data config or its explicit path flag")
            if key in _NON_SOURCE_ARGUMENTS:
                raise ValueError(f"Remove {location}. {_NON_SOURCE_ARGUMENTS[key]}")
            if key == "online_policy_contract" and section != "artifact":
                raise ValueError(f"{location} belongs in artifact.online_policy_contract")
            if section == "artifact" and key != "online_policy_contract":
                raise ValueError(f"Unknown artifact field {location}")
            if key in flat:
                raise ValueError(f"Duplicate field {key!r} at {flat[key][0]} and {location}")
            if section in _MODEL_SECTIONS and key in forbidden_in_model:
                raise ValueError(f"{location} belongs in the Runtime config")
            if section not in _MODEL_SECTIONS and key in forbidden_in_runtime:
                if key == "operators":
                    raise ValueError(f"{location} belongs at model scope")
                raise ValueError(f"{location} belongs in the Model config")
            if section in _EXECUTION_SECTIONS | {"data", "data_args"} and key in runtime_arguments:
                raise ValueError(f"{location} belongs at runtime.{key}")
            if scope == "runtime" and sectioned:
                if key in trainer_fields and section not in _EXECUTION_SECTIONS:
                    raise ValueError(f"{location} belongs at training.{key}")
                if section in _EXECUTION_SECTIONS and key in _RUNTIME_DATA_READER_FIELDS - _LEGACY_TRAINING_READER_FIELDS:
                    raise ValueError(f"{location} belongs at runtime.{key}")
            known = model_fields if scope == "model" else runtime_fields | trainer_fields
            if key not in known:
                raise ValueError(f"Unknown {scope} configuration field {location}")
            flat[key] = (location, value)
    if scope == "model":
        validate_model_source_ownership({key: value for key, (_, value) in flat.items()})
    return flat


def flatten_config_mapping(data: dict, *, scope: str = "model") -> dict:
    return {key: value for key, (_, value) in _config_fields(data, scope=scope).items()}


def training_runtime_sections(data: dict) -> dict:
    """Resolve validated SFT source fields to the sections consumed by launchers."""
    from enactive.training.sft.args import EnactiveTrainingArguments

    trainer_fields = {item.name for item in fields(EnactiveTrainingArguments)}
    resolved = {}
    for key, (location, value) in _config_fields(data, scope="runtime").items():
        section = location.split(".", 1)[0]
        if key in trainer_fields or section in _EXECUTION_SECTIONS:
            owner = "training"
        elif section == "artifact":
            owner = "artifact"
        else:
            owner = "runtime"
        resolved.setdefault(owner, {})[key] = value
    return resolved


def _to_cli_args(flat: dict[str, tuple[str, object]]) -> list[str]:
    args: list[str] = []
    for key, (_, value) in flat.items():
        if value is None:
            continue
        args.append(f"--{str(key).replace('_', '-')}")
        args.extend(yaml_config_value_to_cli(str(key), value))
    return args


def load_cli_args_from_yaml(path: str, *, scope: str = "model") -> list[str]:
    return _to_cli_args(_compose_fields([(scope, path, read_yaml_mapping(path))]))


def _compose_fields(configs: list[tuple[str, str | Path, dict]]) -> dict[str, tuple[str, object]]:
    combined: dict[str, tuple[str, object]] = {}
    for scope, path, data in configs:
        try:
            entries = _config_fields(data, scope=scope)
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc
        for key, (location, value) in entries.items():
            origin = f"{path}:{location}"
            if key in combined:
                raise ValueError(f"Duplicate field {key!r} at {combined[key][0]} and {origin}")
            combined[key] = (origin, value)
    return combined


def training_argument_parser(**kwargs):
    from transformers import HfArgumentParser

    from enactive.training.sft.args import (
        CoTrainDataArguments, EnactiveTrainingArguments, ModelArguments, TrainingRuntimeArguments,
    )

    return HfArgumentParser(
        (ModelArguments, CoTrainDataArguments, TrainingRuntimeArguments, EnactiveTrainingArguments),
        **kwargs,
    )


def validate_training_yaml_configs(configs: list[tuple[str, str | Path, dict]]) -> None:
    """Check the launcher's argument schema without initializing TrainingArguments or GPUs."""
    if configs:
        parse_training_options(_to_cli_args(_compose_fields(configs)))


def parse_training_options(argv: list[str]):
    """Parse training flags without activating the distributed or device runtime."""
    parser = training_argument_parser(add_help=False, exit_on_error=False)
    options, remaining = parser.parse_known_args(argv)
    if remaining:
        raise ValueError(f"Unexpected training configuration arguments: {remaining}")
    return options


def expand_yaml_config_args(argv: list[str]) -> list[str]:
    config_flags = {
        "--model_config_path": "model",
        "--model-config-path": "model",
        "--train_runtime_config_path": "runtime",
        "--train-runtime-config-path": "runtime",
    }
    configs: list[tuple[str, str | Path, dict]] = []
    seen_scopes: set[str] = set()
    passthrough: list[str] = []
    idx = 0
    while idx < len(argv):
        token = argv[idx]
        flag, separator, value = token.partition("=")
        if flag in config_flags:
            if not separator and (idx + 1 >= len(argv) or argv[idx + 1].startswith("--")):
                raise ValueError(f"{token} requires a YAML path")
            path = value if separator else argv[idx + 1]
            scope = config_flags[flag]
            if scope in seen_scopes:
                raise ValueError(f"Only one {scope} config file may be selected")
            seen_scopes.add(scope)
            configs.append((scope, path, read_yaml_mapping(path)))
            idx += 1 if separator else 2
            continue
        passthrough.append(token)
        idx += 1
    return _to_cli_args(_compose_fields(configs)) + passthrough


def explicit_model_options(model_args, argv: list[str]) -> dict:
    """Return requested checkpoint constraints without including parser defaults."""
    keys = {arg.split("=", 1)[0][2:].replace("-", "_") for arg in argv if arg.startswith("--")}
    return {item.name: getattr(model_args, item.name) for item in fields(model_args) if item.name in keys}
