from __future__ import annotations

import math
import re
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Mapping

from enactive.core.checkpoint.policy_contract import (
    ONLINE_POLICY_CONTRACT_MANIPULATION,
    normalize_online_policy_contract,
)
from enactive.core.common.json_utils import load_json_object as _load_json_object
from enactive.core.prompt.resources import PROMPT_RESOURCE_FILENAME


CHECKPOINT_MANIFEST_SCHEMA = "checkpoint_manifest"
CHECKPOINT_MANIFEST_VERSION = 1
CHECKPOINT_MANIFEST_FILENAME = "checkpoint_manifest.json"
DAGGER_REPLAY_IDENTITY_FIELD = "dagger_replay_identity"
DAGGER_REPLAY_IDENTITY_VERSION = 2
DAGGER_BATCH_OFFSET_RESET_FIELD = "batch_offset_reset"
COMPONENT_MANIFEST_FILENAME = "component_manifest.json"
NORMALIZATION_FILENAME = "normalization.json"
POLICY_TOKENIZER_FILENAME = "policy_tokenizer.model"
DEFAULT_NUM_INFERENCE_STEPS = 4
VLA_METADATA_FILENAME = "vla_metadata.json"
TRAINING_ARGUMENTS_FILENAME = "training_args.bin"
TRAINER_STATE_FILENAME = "trainer_state.json"
TRAINING_MODEL_STATE_FILENAME = "training_model.safetensors"
CHECKPOINT_CONSISTENCY_MARKER_FILENAME = ".ddp_consistent"
CHECKPOINT_CONSISTENCY_MARKER_SCHEMA = "checkpoint_consistency"
CHECKPOINT_CONSISTENCY_MARKER_VERSION = 1
POLICY_ARTIFACT_STAGES = frozenset(
    {"training", "initialization", "converted_policy", "reinforcement_learning"}
)
CHECKPOINT_RUNTIME_FIELDS = frozenset(
    {
        "action_horizon",
        "artifact_stage",
        "canonical_history_target_path_length_m",
        "canonical_sampling_rule",
        "embodiment_id",
        "goal_step",
        "key_action_horizon",
        "memory_size",
        "memory_step",
        "navigation_training_tasks",
        "num_inference_steps",
        "online_policy_contract",
        "optimizer_precision",
        "parameter_precision",
        "parameter_precision_overrides",
        "policy_tokenizer_file",
        "reduce_action_horizon_stats",
        "state_input_mode",
        "training_compute_precision",
        "training_model_state_required",
        "training_parameter_precision",
        "training_parameter_precision_overrides",
        "reduction_precision",
        "trajectory_representation",
        "understander_image_resolution",
        "understander_memory_size",
        "visual_memory",
        "valid_action_dim",
    }
)

# The retired project name must not leak into newly written checkpoint
# metadata. The current project name, Enactive, is allowed.
_MODEL_FAMILY_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")
_MANIFEST_SIDECAR_FILENAMES = {
    "metadata_file": VLA_METADATA_FILENAME,
    "normalization_file": NORMALIZATION_FILENAME,
    "prompt_resource_file": PROMPT_RESOURCE_FILENAME,
}
_ACTION_HORIZON_CONFIG_PATHS = (
    ("action_horizon",),
    ("dit_config", "action_horizon"),
    ("dit_config", "generator_cfg", "action_horizon"),
    ("generator_cfg", "action_horizon"),
)
_TRAJECTORY_REPRESENTATION_CONFIG_PATHS = (
    ("trajectory_representation",),
    ("dit_config", "trajectory_representation"),
    ("dit_config", "generator_cfg", "trajectory_representation"),
    ("generator_cfg", "trajectory_representation"),
)
_ABSOLUTE_TRAJECTORY_CONFIG_PATHS = (
    ("use_absolute_trajectory",),
    ("dit_config", "use_absolute_trajectory"),
    ("dit_config", "generator_cfg", "use_absolute_trajectory"),
    ("generator_cfg", "use_absolute_trajectory"),
)


from enactive.core.checkpoint.hygiene import (  # noqa: E402, F401
    _DIAGNOSTIC_MODEL_IDENTITIES,
    _FORBIDDEN_BRAND_FRAGMENTS,
    _INTERNAL_IDENTITY_FIELDS,
    _MAX_OPAQUE_METADATA_BYTES,
    _PYTORCH_ARCHIVE_SUFFIXES,
    _PYTORCH_METADATA_ENTRY_NAMES,
    _PYTORCH_STORAGE_ENTRY_PATTERN,
    _RETIRED_INTERNAL_CLASS_PATTERN,
    _RETIRED_INTERNAL_NAME_PATTERN,
    _RETIRED_MODEL_IDENTITIES,
    _SMALL_METADATA_FILENAMES,
    _SMALL_METADATA_SUFFIXES,
    _ArchiveSlice,
    _assert_brand_neutral_byte_stream,
    _assert_brand_neutral_dcp_shard,
    _assert_brand_neutral_pytorch_zip,
    _assert_brand_neutral_safetensors_header,
    _assert_brand_neutral_small_metadata,
    _assert_safe_archive_entry_name,
    _is_pytorch_metadata_entry,
    _is_pytorch_storage_entry,
    _linux_rename_no_replace,
    _load_json_object_or_value,
    _raise_forbidden_byte_fragments,
    assert_brand_neutral_checkpoint_directory,
    assert_brand_neutral_checkpoint_payload,
    forbidden_checkpoint_brand_fragments,
    publish_path_no_replace,
    remove_nonportable_checkpoint_artifacts,
)
from enactive.core.checkpoint.resume_validation import (  # noqa: E402, F401
    _DEEPSPEED_OPTIMIZER_PATTERN,
    _DEEPSPEED_TAG_PATTERN,
    _DEEPSPEED_ZERO2_MODEL_PATTERN,
    _DEEPSPEED_ZERO3_MODEL_PATTERN,
    _HF_OPTIMIZER_FILENAMES,
    _HF_RANKED_RNG_STATE_PATTERN,
    _HF_RNG_STATE_FILENAME,
    _HF_SCALER_FILENAME,
    _HF_SCHEDULER_FILENAME,
    _dcp_metadata_shard_names,
    _deepspeed_tag_dirs,
    _local_dcp_shard_filename,
    _pickle_has_non_none_value_after_key,
    _pickle_integer_after_key,
    _pickle_optional_integer_after_key,
    _pytorch_zip_pickle_operations,
    _validate_dcp_layout,
    _validate_deepspeed_resume_state,
    _validate_pytorch_state_archive,
    _validate_resume_state,
    _validate_scheduler_state_archive,
    active_training_world_size,
    ensure_deepspeed_latest_record,
    validate_deepspeed_resume_state,
)


def checkpoint_model_family(payload: dict[str, Any]) -> str:
    """Return the model dispatch family declared by ``config.json`` model_type."""

    if "model_mode" in payload:
        raise ValueError(
            "Checkpoint config contains retired model_mode metadata; "
            "run `enactive ckpt migrate-model-type <checkpoint>` before loading it."
        )
    model_type = str(payload.get("model_type", "")).strip().lower()
    if model_type in _RETIRED_MODEL_IDENTITIES:
        raise ValueError(
            f"Checkpoint config uses retired model_type={model_type!r}; "
            "use `enactive ckpt migrate-model-type` for supported identities or re-export the checkpoint."
        )
    if model_type in _DIAGNOSTIC_MODEL_IDENTITIES:
        if payload.get("generator_core") is not None:
            raise ValueError("Diagnostic tiny config does not accept generator_core")
    else:
        # The model catalog owns component selector validation. Checkpoint code
        # never imports an individual model family or maintains its core list.
        from enactive.modeling.models.common.model_catalog import model_execution_spec, model_target

        if model_target(model_type) is None:
            raise ValueError(
                "Checkpoint config does not identify an Enactive model_type: "
                f"model_type={model_type!r}"
            )
        # Resolve capabilities using only the components serialized with this policy.
        model_execution_spec(model_type, {
            "generator_core": payload.get("generator_core"),
            "generator_memory": payload.get("generator_memory"),
        })
    assert_brand_neutral_checkpoint_payload(payload, artifact_name="config.json")
    return model_type


def _validate_publishable_understander_vocab(checkpoint_dir: Path) -> None:
    config_path = checkpoint_dir / "config.json"
    config = _load_json_object(config_path, artifact_name="config.json")
    vlm_config = config.get("vlm_config")
    vl_config = vlm_config.get("vl_config") if isinstance(vlm_config, dict) else None
    text_config = vl_config.get("text_config") if isinstance(vl_config, dict) else None
    if not isinstance(text_config, dict) or "vocab_size" not in text_config:
        return
    vocab_size = text_config["vocab_size"]
    if (
        isinstance(vocab_size, bool)
        or not isinstance(vocab_size, int)
        or vocab_size <= 0
    ):
        raise ValueError(
            "Publishable policy checkpoint requires a positive understander "
            f"vocab_size, got {vocab_size!r} in {config_path}"
        )
    from enactive.core.checkpoint.policy_loader import resolve_understander_embedding_shape

    embedding_shape = resolve_understander_embedding_shape(checkpoint_dir)
    if embedding_shape is not None and int(vocab_size) != int(embedding_shape[0]):
        raise ValueError(
            "Publishable policy checkpoint understander vocab_size must match its embedding "
            f"tensor: config={vocab_size}, tensor={embedding_shape[0]} in {config_path}"
        )


def _manifest_integer(payload: Mapping[str, Any], key: str, *, expected: int | None = None) -> int:
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        expectation = f"{expected}" if expected is not None else "an integer"
        raise ValueError(f"Checkpoint manifest {key} must be {expectation}, got {value!r}")
    if expected is not None and value != expected:
        raise ValueError(
            f"Unsupported checkpoint manifest {key}={value}; expected {expected}"
        )
    return value


def _manifest_sidecar_filename(payload: Mapping[str, Any], key: str, *, required: bool) -> str | None:
    value = payload.get(key)
    if value is None:
        if required:
            raise ValueError(f"Checkpoint manifest requires {key!r}")
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Checkpoint manifest {key} must be a non-empty filename")

    filename = value.strip()
    expected = _MANIFEST_SIDECAR_FILENAMES[key]
    is_absolute = PurePosixPath(filename).is_absolute() or PureWindowsPath(filename).is_absolute()
    if is_absolute or PurePosixPath(filename).name != filename or PureWindowsPath(filename).name != filename:
        raise ValueError(
            f"Checkpoint manifest {key} must be a checkpoint-local filename, got {filename!r}"
        )
    if filename != expected:
        raise ValueError(
            f"Checkpoint manifest {key} must be {expected!r}, got {filename!r}"
        )
    return filename




def _config_path_value(
    payload: Mapping[str, Any],
    path: tuple[str, ...],
) -> Any:
    value: Any = payload
    for key in path:
        if not isinstance(value, Mapping) or key not in value:
            return None
        value = value[key]
    return value


def _non_null_config_values(
    payload: Mapping[str, Any],
    paths: tuple[tuple[str, ...], ...],
) -> list[tuple[str, Any]]:
    values: list[tuple[str, Any]] = []
    for path in paths:
        value = _config_path_value(payload, path)
        if value is not None:
            values.append(("config.json " + ".".join(path), value))
    return values


def config_state_input_mode_sources(config: Mapping[str, Any]) -> list[tuple[str, Any]]:
    """Return checkpoint-local state placements in resolution order."""
    return _non_null_config_values(
        config,
        (("state_input_mode",), ("dit_config", "generator_cfg", "state_input_mode")),
    )


def _positive_abi_integer(value: Any, *, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"Checkpoint ABI {field_name} must be a positive integer, got {value!r}")
    return value


def _trajectory_representation(value: Any, *, field_name: str) -> str:
    from enactive.core.common.action_representation import normalize_action_representation

    try:
        return normalize_action_representation(value)
    except ValueError as exc:
        raise ValueError(
            f"Checkpoint ABI {field_name} has invalid action representation {value!r}"
        ) from exc


TRAINING_PRECISION_FIELDS = (
    "training_compute_precision", "training_parameter_precision", "optimizer_precision", "reduction_precision",
)


def training_precision_contract(runtime: Mapping[str, Any]) -> dict[str, Any]:
    """Read explicit resume facts without inferring them from exported tensors."""
    from enactive.core.config.precision import normalize_parameter_precision_overrides, resolve_precision_contract

    missing = [field for field in TRAINING_PRECISION_FIELDS if runtime.get(field) is None]
    if missing:
        raise ValueError(f"Training checkpoint is missing precision fields: {missing}")
    overrides = normalize_parameter_precision_overrides(runtime.get("training_parameter_precision_overrides"))
    compute, parameter, optimizer, reduction, _ = resolve_precision_contract(
        runtime["training_compute_precision"],
        runtime["training_parameter_precision"],
        runtime["optimizer_precision"],
        parameter_precision_overrides=overrides,
        requested_reduction=runtime["reduction_precision"],
    )
    return {
        **dict(zip(TRAINING_PRECISION_FIELDS, (compute, parameter, optimizer, reduction))),
        "training_parameter_precision_overrides": overrides,
    }


def training_model_state_required(runtime: Mapping[str, Any]) -> bool:
    """Read the checkpoint writer's exact-state requirement; never infer buffer dtypes."""
    required = runtime.get("training_model_state_required")
    if not isinstance(required, bool):
        raise ValueError("Training checkpoint requires boolean training_model_state_required")
    return required


def checkpoint_manifest_with_training_state(
    payload: Mapping[str, Any], checkpoint_dir: str | Path,
) -> dict[str, Any]:
    """Publish the actual ordinary-state save result alongside training metadata."""
    result = dict(payload)
    runtime = result.get("runtime")
    if isinstance(runtime, Mapping) and set(runtime) & set(TRAINING_PRECISION_FIELDS):
        result["runtime"] = {
            **runtime,
            "training_model_state_required": (Path(checkpoint_dir) / TRAINING_MODEL_STATE_FILENAME).is_file(),
        }
    return result


def validate_checkpoint_runtime_abi(runtime: Mapping[str, Any]) -> None:
    """Reject invalid runtime fields before model weights are loaded."""

    unknown = sorted(set(runtime) - CHECKPOINT_RUNTIME_FIELDS)
    if unknown:
        raise ValueError(
            f"Checkpoint ABI runtime contains unsupported field(s): {unknown}"
        )

    if "training_model_state_required" in runtime:
        training_model_state_required(runtime)

    if "navigation_training_tasks" in runtime:
        from enactive.core.common.navigation_normalization import NAVIGATION_TASKS
        tasks = runtime["navigation_training_tasks"]
        if (not isinstance(tasks, list) or not tasks
                or any(not isinstance(task, str) or task not in NAVIGATION_TASKS for task in tasks)
                or len(set(tasks)) != len(tasks)):
            raise ValueError("Checkpoint ABI navigation_training_tasks requires distinct navigation tasks")

    if "artifact_stage" in runtime and runtime["artifact_stage"] is not None:
        artifact_stage = runtime["artifact_stage"]
        if not isinstance(artifact_stage, str) or artifact_stage not in POLICY_ARTIFACT_STAGES:
            raise ValueError(
                "Checkpoint ABI runtime.artifact_stage must be one of "
                f"{sorted(POLICY_ARTIFACT_STAGES)}, got {artifact_stage!r}"
            )

    if "training_compute_precision" in runtime and runtime["training_compute_precision"] is not None:
        from enactive.core.config.precision import normalize_precision

        try:
            normalize_precision(runtime["training_compute_precision"])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Checkpoint ABI runtime.training_compute_precision is invalid: "
                f"{runtime['training_compute_precision']!r}"
            ) from exc

    for field in ("parameter_precision", "training_parameter_precision", "reduction_precision"):
        if runtime.get(field) is not None:
            from enactive.core.config.precision import normalize_parameter_dtype

            try:
                normalize_parameter_dtype(runtime[field], field=f"checkpoint runtime.{field}")
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Checkpoint ABI runtime.{field} is invalid: {runtime[field]!r}") from exc

    if runtime.get("optimizer_precision") is not None:
        from enactive.core.config.precision import normalize_optimizer_precision, normalize_parameter_dtype

        try:
            optimizer = normalize_parameter_dtype(runtime["optimizer_precision"], field="optimizer_precision")
            training_parameter = normalize_parameter_dtype(
                runtime.get("training_parameter_precision"), field="training_parameter_precision",
            )
            if training_parameter is not None:
                normalize_optimizer_precision(optimizer, parameter_precision=training_parameter)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Checkpoint ABI runtime.optimizer_precision is invalid: "
                f"{runtime['optimizer_precision']!r}"
            ) from exc

    for field in ("parameter_precision_overrides", "training_parameter_precision_overrides"):
        if field in runtime:
            from enactive.core.config.precision import normalize_parameter_precision_overrides

            normalize_parameter_precision_overrides(runtime[field])

    if "state_input_mode" in runtime and runtime["state_input_mode"] is not None:
        from enactive.modeling.models.common.state_input import normalize_state_input_mode

        try:
            normalize_state_input_mode(runtime["state_input_mode"])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Checkpoint ABI runtime.state_input_mode is invalid: "
                f"{runtime['state_input_mode']!r}"
            ) from exc

    for field in (
        "action_horizon",
        "goal_step",
        "key_action_horizon",
        "memory_size",
        "memory_step",
        "num_inference_steps",
        "understander_memory_size",
        "valid_action_dim",
    ):
        if field in runtime and runtime[field] is not None:
            _positive_abi_integer(
                runtime[field],
                field_name=f"checkpoint runtime.{field}",
            )
    if "embodiment_id" in runtime:
        embodiment_id = runtime["embodiment_id"]
        if (
            isinstance(embodiment_id, bool)
            or not isinstance(embodiment_id, int)
            or embodiment_id < 0
        ):
            raise ValueError(
                "Checkpoint ABI runtime.embodiment_id must be a non-negative "
                f"integer, got {embodiment_id!r}"
            )
    if "reduce_action_horizon_stats" in runtime and not isinstance(
        runtime["reduce_action_horizon_stats"], bool
    ):
        raise ValueError(
            "Checkpoint ABI runtime.reduce_action_horizon_stats must be a boolean, got "
            f"{runtime['reduce_action_horizon_stats']!r}"
        )
    if "understander_image_resolution" in runtime:
        from enactive.core.common.understander_image_resolution import (
            resolve_understander_image_size,
        )

        try:
            resolve_understander_image_size(runtime["understander_image_resolution"])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Checkpoint ABI runtime.understander_image_resolution is invalid: "
                f"{runtime['understander_image_resolution']!r}"
            ) from exc
    if "visual_memory" in runtime:
        from enactive.core.config.visual_memory import normalize_visual_memory_config

        try:
            normalize_visual_memory_config(runtime["visual_memory"])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Checkpoint ABI runtime.visual_memory is invalid: "
                f"{runtime['visual_memory']!r}"
            ) from exc

    canonical_history_field = "canonical_history_target_path_length_m"
    if canonical_history_field in runtime and runtime[canonical_history_field] is not None:
        value = runtime[canonical_history_field]
        if isinstance(value, bool):
            raise ValueError(
                "Checkpoint manifest runtime.canonical_history_target_path_length_m "
                "must be null or a positive finite number"
            )
        try:
            target_path_length_m = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Checkpoint manifest runtime.canonical_history_target_path_length_m "
                "must be null or a positive finite number"
            ) from exc
        if not math.isfinite(target_path_length_m) or target_path_length_m <= 0.0:
            raise ValueError(
                "Checkpoint manifest runtime.canonical_history_target_path_length_m "
                f"must be positive and finite, got {value!r}"
            )
    if runtime.get("canonical_history_target_path_length_m") is not None:
        from enactive.core.common.spatial_sampling import resolve_sampling_rule
        if not isinstance(runtime.get("canonical_sampling_rule"), dict):
            raise ValueError("Checkpoint runtime.canonical_sampling_rule is required with a canonical history target")
        resolve_sampling_rule(runtime["canonical_sampling_rule"])
    elif runtime.get("canonical_sampling_rule") is not None:
        raise ValueError("Checkpoint canonical_sampling_rule requires a canonical history target")

def _cross_check_manifest_config_abi(
    runtime: Mapping[str, Any],
    config: Mapping[str, Any],
) -> None:
    """Reject contradictory ABI declarations without requiring duplicated fields."""

    from enactive.core.config.visual_memory import normalize_visual_memory_config
    from enactive.modeling.models.common.operator_config import validate_saved_operator_config
    from enactive.modeling.models.common.state_input import normalize_state_input_mode

    validate_saved_operator_config(config)
    if "visual_memory" in config:
        normalize_visual_memory_config(config["visual_memory"])
    if "visual_memory_include_proprio" in config:
        raise ValueError("visual_memory_include_proprio has been removed; historical state checkpoints are unsupported")
    model_memory = config.get("visual_memory")
    runtime_memory = runtime.get("visual_memory")
    if isinstance(model_memory, Mapping) and isinstance(runtime_memory, Mapping):
        if model_memory.get("history") is not None and runtime_memory.get("history") is not None:
            from enactive.core.config.visual_memory import normalize_visual_memory_history_config

            if (normalize_visual_memory_history_config(model_memory["history"])
                    != normalize_visual_memory_history_config(runtime_memory["history"])):
                raise ValueError("Checkpoint ABI visual_memory.history differs between config and runtime")

    state_sources = config_state_input_mode_sources(config)
    if runtime.get("state_input_mode") is not None:
        state_sources.append(("checkpoint_manifest.json runtime.state_input_mode", runtime["state_input_mode"]))
    if len({normalize_state_input_mode(value) for _, value in state_sources}) > 1:
        detail = ", ".join(f"{name}={value!r}" for name, value in state_sources)
        raise ValueError(f"Checkpoint manifest/config state_input_mode mismatch: {detail}")

    horizon_sources = [
        (name, _positive_abi_integer(value, field_name=name))
        for name, value in _non_null_config_values(config, _ACTION_HORIZON_CONFIG_PATHS)
    ]
    if "action_horizon" in runtime and runtime["action_horizon"] is not None:
        horizon_sources.insert(
            0,
            (
                "checkpoint_manifest.json runtime.action_horizon",
                _positive_abi_integer(
                    runtime["action_horizon"],
                    field_name="checkpoint_manifest.json runtime.action_horizon",
                ),
            ),
        )
    if len({value for _, value in horizon_sources}) > 1:
        detail = ", ".join(f"{name}={value!r}" for name, value in horizon_sources)
        raise ValueError(f"Checkpoint manifest/config action_horizon mismatch: {detail}")

    representation_sources = [
        (name, _trajectory_representation(value, field_name=name))
        for name, value in _non_null_config_values(
            config,
            _TRAJECTORY_REPRESENTATION_CONFIG_PATHS,
        )
    ]
    non_step_sources: list[tuple[str, bool]] = []
    for name, value in _non_null_config_values(config, _ABSOLUTE_TRAJECTORY_CONFIG_PATHS):
        if not isinstance(value, bool):
            raise ValueError(f"Checkpoint ABI {name} must be a boolean, got {value!r}")
        non_step_sources.append((name, value))
    if (
        "trajectory_representation" in runtime
        and runtime["trajectory_representation"] is not None
    ):
        representation_sources.insert(
            0,
            (
                "checkpoint_manifest.json runtime.trajectory_representation",
                _trajectory_representation(
                    runtime["trajectory_representation"],
                    field_name=(
                        "checkpoint_manifest.json runtime.trajectory_representation"
                    ),
                ),
            ),
        )
    if len({value for _, value in representation_sources}) > 1:
        detail = ", ".join(
            f"{name}={value!r}" for name, value in representation_sources
        )
        raise ValueError(
            "Checkpoint manifest/config trajectory_representation mismatch: " + detail
        )
    if len({value for _, value in non_step_sources}) > 1:
        detail = ", ".join(f"{name}={value!r}" for name, value in non_step_sources)
        raise ValueError(
            "Checkpoint manifest/config trajectory_representation mismatch: " + detail
        )
    if representation_sources:
        representation = representation_sources[0][1]
        for name, non_step in non_step_sources:
            if non_step != (representation != "step_delta"):
                raise ValueError(
                    "Checkpoint manifest/config trajectory_representation mismatch: "
                    f"{name}={non_step!r}, representation={representation!r}"
                )


def validate_checkpoint_manifest(
    payload: Mapping[str, Any],
    *,
    config_payload: Mapping[str, Any] | None = None,
    checkpoint_dir: str | Path | None = None,
    artifact_name: str = CHECKPOINT_MANIFEST_FILENAME,
) -> str:
    """Validate a versioned manifest and return its model dispatch family.

    When ``checkpoint_dir`` is supplied, every declared sidecar must already
    exist, contain a JSON object, and remain brand-neutral. An explicitly
    declared manipulation policy validates its normalization sidecar against
    the runtime range contract. ``config_payload`` enables the corresponding
    ``config.json`` identity to be cross-checked.
    """

    if not isinstance(payload, Mapping):
        raise ValueError(
            f"Checkpoint manifest must contain a JSON object, got {type(payload).__name__}"
        )
    assert_brand_neutral_checkpoint_payload(payload, artifact_name=artifact_name)

    unknown_sidecar_fields = sorted(
        key
        for key in payload
        if isinstance(key, str)
        and key.endswith("_file")
        and key not in _MANIFEST_SIDECAR_FILENAMES
    )
    if unknown_sidecar_fields:
        raise ValueError(
            "Checkpoint manifest contains unsupported sidecar reference field(s): "
            f"{unknown_sidecar_fields}"
        )

    schema = payload.get("schema")
    if schema != CHECKPOINT_MANIFEST_SCHEMA:
        raise ValueError(
            f"Unsupported checkpoint manifest schema={schema!r}; "
            f"expected {CHECKPOINT_MANIFEST_SCHEMA!r}"
        )
    _manifest_integer(payload, "version", expected=CHECKPOINT_MANIFEST_VERSION)
    if DAGGER_REPLAY_IDENTITY_FIELD in payload:
        identity = payload[DAGGER_REPLAY_IDENTITY_FIELD]
        if not isinstance(identity, dict):
            raise ValueError(f"Checkpoint manifest {DAGGER_REPLAY_IDENTITY_FIELD} must be an object")
        version = identity.get("version")
        if type(version) is not int or version not in {1, DAGGER_REPLAY_IDENTITY_VERSION}:
            raise ValueError(f"Unsupported checkpoint manifest {DAGGER_REPLAY_IDENTITY_FIELD}.version={version!r}")
        digest_fields = {"version", "sha256"}
        reset_fields = {"version", DAGGER_BATCH_OFFSET_RESET_FIELD}
        fields = identity.keys()
        if fields != digest_fields and not (
            version == DAGGER_REPLAY_IDENTITY_VERSION
            and fields in (reset_fields, digest_fields | reset_fields)
            and identity[DAGGER_BATCH_OFFSET_RESET_FIELD] is True
        ):
            raise ValueError(f"Invalid checkpoint manifest {DAGGER_REPLAY_IDENTITY_FIELD} fields")
        if "sha256" in identity:
            digest = identity["sha256"]
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError(f"Checkpoint manifest {DAGGER_REPLAY_IDENTITY_FIELD}.sha256 must be a SHA-256 hex digest")

    model_family = str(payload.get("model_family", "")).strip().lower()
    if not model_family or not _MODEL_FAMILY_PATTERN.fullmatch(model_family):
        raise ValueError(
            f"Checkpoint manifest has invalid model_family={payload.get('model_family')!r}"
        )
    if model_family in _RETIRED_MODEL_IDENTITIES:
        raise ValueError(
            f"Checkpoint manifest uses retired model_family={model_family!r}; "
            "use `enactive ckpt migrate-model-type` for supported identities or re-export the checkpoint."
        )
    if payload.get("model_family") != model_family:
        raise ValueError(
            "Checkpoint manifest model_family must use its canonical lowercase spelling, "
            f"got {payload.get('model_family')!r}"
        )

    metadata_file = _manifest_sidecar_filename(payload, "metadata_file", required=True)
    normalization_file = _manifest_sidecar_filename(
        payload, "normalization_file", required=False
    )
    prompt_resource_file = _manifest_sidecar_filename(payload, "prompt_resource_file", required=False)
    runtime = payload.get("runtime")
    if not isinstance(runtime, dict):
        raise ValueError(
            f"Checkpoint manifest runtime must be a JSON object, got {type(runtime).__name__}"
        )
    artifact_stage = runtime.get("artifact_stage")
    if artifact_stage is not None and artifact_stage not in POLICY_ARTIFACT_STAGES:
        raise ValueError(
            "Checkpoint manifest runtime.artifact_stage must be one of "
            f"{sorted(POLICY_ARTIFACT_STAGES)}, got {artifact_stage!r}"
        )
    online_policy_contract = runtime.get("online_policy_contract")
    if online_policy_contract is not None:
        normalized_contract = normalize_online_policy_contract(
            online_policy_contract,
            model_family=model_family,
        )
        if normalized_contract != online_policy_contract:
            raise ValueError(
                "Checkpoint manifest runtime.online_policy_contract must use its canonical "
                f"spelling, got {online_policy_contract!r}"
            )
    if "action_horizon" in runtime and runtime["action_horizon"] is not None:
        _positive_abi_integer(
            runtime["action_horizon"],
            field_name="checkpoint_manifest.json runtime.action_horizon",
        )
    validate_checkpoint_runtime_abi(runtime)
    if (
        "trajectory_representation" in runtime
        and runtime["trajectory_representation"] is not None
    ):
        _trajectory_representation(
            runtime["trajectory_representation"],
            field_name="checkpoint_manifest.json runtime.trajectory_representation",
        )
    canonical_history_field = "canonical_history_target_path_length_m"
    if (
        artifact_stage == "training"
        and runtime.get("online_policy_contract") == "navigation"
        and canonical_history_field not in runtime
    ):
        raise ValueError(
            "Navigation training checkpoints must explicitly record "
            "runtime.canonical_history_target_path_length_m; use null when "
            "canonical history alignment was disabled"
        )
    if "global_step" in payload:
        global_step = _manifest_integer(payload, "global_step")
        if global_step < 0:
            raise ValueError(
                f"Checkpoint manifest global_step must be non-negative, got {global_step}"
            )
    policy_tokenizer_file = runtime.get("policy_tokenizer_file")
    if policy_tokenizer_file is not None and policy_tokenizer_file != POLICY_TOKENIZER_FILENAME:
        raise ValueError(
            "Checkpoint manifest runtime.policy_tokenizer_file must be "
            f"{POLICY_TOKENIZER_FILENAME!r}, got {policy_tokenizer_file!r}"
        )

    if config_payload is not None:
        config_family = checkpoint_model_family(dict(config_payload))
        if model_family != config_family:
            raise ValueError(
                "Checkpoint manifest/config model_family mismatch: "
                f"manifest={model_family!r}, config={config_family!r}"
            )
        if (
            "generator_core" in payload
            and payload["generator_core"] != config_payload.get("generator_core")
        ):
            raise ValueError("Checkpoint manifest/config generator_core mismatch")
        _cross_check_manifest_config_abi(runtime, config_payload)

    if checkpoint_dir is not None:
        root = Path(checkpoint_dir)
        if prompt_resource_file is not None:
            from enactive.core.checkpoint.loading import resolve_checkpoint_prompt_resource

            resolve_checkpoint_prompt_resource(root, require_resource=True)
        for key, filename in (
            ("metadata_file", metadata_file),
            ("normalization_file", normalization_file),
        ):
            if filename is None:
                continue
            sidecar_path = root / filename
            if not sidecar_path.is_file():
                raise ValueError(
                    f"Checkpoint manifest declares missing {key}: {sidecar_path}"
                )
            sidecar_payload = _load_json_object(sidecar_path, artifact_name=filename)
            assert_brand_neutral_checkpoint_payload(
                sidecar_payload,
                artifact_name=filename,
            )
            if key == "normalization_file" and online_policy_contract == ONLINE_POLICY_CONTRACT_MANIPULATION:
                from enactive.core.checkpoint.policy_normalization import PolicyNormalizer

                try:
                    PolicyNormalizer.from_payload(sidecar_payload)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ValueError(f"Invalid checkpoint normalization sidecar {sidecar_path}: {exc}") from exc
        if policy_tokenizer_file is not None:
            tokenizer_path = root / policy_tokenizer_file
            if not tokenizer_path.is_file() or tokenizer_path.stat().st_size <= 0:
                raise ValueError(
                    "Checkpoint manifest declares a missing or empty policy tokenizer: "
                    f"{tokenizer_path}"
                )

    return model_family


def checkpoint_manifest_for_sidecars(
    payload: Mapping[str, Any],
    *,
    normalization_present: bool,
    policy_tokenizer_present: bool = False,
) -> dict[str, Any]:
    """Return a validated manifest whose references match the pending write."""

    manifest = dict(payload)
    manifest["metadata_file"] = VLA_METADATA_FILENAME
    if normalization_present:
        manifest["normalization_file"] = NORMALIZATION_FILENAME
    else:
        manifest.pop("normalization_file", None)
    runtime = dict(manifest.get("runtime") or {})
    if policy_tokenizer_present:
        runtime["policy_tokenizer_file"] = POLICY_TOKENIZER_FILENAME
    else:
        runtime.pop("policy_tokenizer_file", None)
    manifest["runtime"] = runtime
    validate_checkpoint_manifest(manifest)
    return manifest


def load_checkpoint_manifest(
    manifest_path: str | Path,
    *,
    config_path: str | Path | None = None,
    require_sidecars: bool = True,
) -> dict[str, Any]:
    """Load and strictly validate a checkpoint manifest from disk."""

    path = Path(manifest_path)
    manifest = _load_json_object(path, artifact_name=path.name)

    resolved_config_path = Path(config_path) if config_path is not None else path.parent / "config.json"
    config_payload = None
    if resolved_config_path.is_file():
        config_payload = _load_json_object(resolved_config_path, artifact_name="config.json")

    validate_checkpoint_manifest(
        manifest,
        config_payload=config_payload,
        checkpoint_dir=path.parent if require_sidecars else None,
        artifact_name=path.name,
    )
    return manifest


def _checkpoint_directory_global_step(checkpoint_dir: Path) -> int | None:
    match = re.fullmatch(r"checkpoint-(\d+)", checkpoint_dir.name)
    return int(match.group(1)) if match is not None else None


def validate_checkpoint_consistency_marker(
    checkpoint_dir: str | Path,
    *,
    expected_global_step: int,
    expected_world_size: int | None = None,
) -> dict[str, Any]:
    """Validate the rank-identical marker used for coordinated checkpoint sync."""

    root = Path(checkpoint_dir)
    marker_path = root / CHECKPOINT_CONSISTENCY_MARKER_FILENAME
    if not marker_path.is_file() or marker_path.is_symlink():
        raise ValueError(
            "Coordinated checkpoint marker must be a regular checkpoint-local file: "
            f"{marker_path}"
        )
    payload = _load_json_object(
        marker_path,
        artifact_name=CHECKPOINT_CONSISTENCY_MARKER_FILENAME,
    )
    required_fields = {"schema", "version", "global_step", "world_size"}
    if set(payload) != required_fields:
        raise ValueError(
            "Invalid coordinated checkpoint marker fields: "
            f"missing={sorted(required_fields - set(payload))}, "
            f"unknown={sorted(set(payload) - required_fields)}"
        )
    if payload["schema"] != CHECKPOINT_CONSISTENCY_MARKER_SCHEMA:
        raise ValueError(
            "Unsupported coordinated checkpoint marker schema: "
            f"{payload['schema']!r}"
        )
    if (
        isinstance(payload["version"], bool)
        or not isinstance(payload["version"], int)
        or payload["version"] != CHECKPOINT_CONSISTENCY_MARKER_VERSION
    ):
        raise ValueError(
            "Unsupported coordinated checkpoint marker version: "
            f"{payload['version']!r}"
        )
    marker_step = payload["global_step"]
    marker_world_size = payload["world_size"]
    if (
        isinstance(marker_step, bool)
        or not isinstance(marker_step, int)
        or marker_step < 0
    ):
        raise ValueError(
            f"Coordinated checkpoint marker global_step is invalid: {marker_step!r}"
        )
    if (
        isinstance(marker_world_size, bool)
        or not isinstance(marker_world_size, int)
        or marker_world_size <= 0
    ):
        raise ValueError(
            f"Coordinated checkpoint marker world_size is invalid: {marker_world_size!r}"
        )
    directory_step = _checkpoint_directory_global_step(root)
    if marker_step != expected_global_step or directory_step != expected_global_step:
        raise ValueError(
            "Coordinated checkpoint marker step mismatch: "
            f"marker={marker_step}, directory={directory_step}, "
            f"expected={expected_global_step}"
        )
    if expected_world_size is not None and marker_world_size != expected_world_size:
        raise ValueError(
            "Coordinated checkpoint marker world_size mismatch: "
            f"marker={marker_world_size}, expected={expected_world_size}"
        )
    assert_brand_neutral_checkpoint_payload(
        payload,
        artifact_name=CHECKPOINT_CONSISTENCY_MARKER_FILENAME,
    )
    return payload


def _load_trainer_state_global_step(checkpoint_dir: Path, *, required: bool) -> int | None:
    trainer_state_path = checkpoint_dir / TRAINER_STATE_FILENAME
    if not trainer_state_path.is_file():
        if required:
            raise FileNotFoundError(
                "Periodic policy checkpoint is missing trainer_state.json: "
                f"{trainer_state_path}"
            )
        return None

    trainer_state = _load_json_object(
        trainer_state_path,
        artifact_name=TRAINER_STATE_FILENAME,
    )
    value = trainer_state.get("global_step")
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(
            "trainer_state.json global_step must be a non-negative integer, "
            f"got {value!r}"
        )
    return value


from enactive.core.checkpoint.weight_layout import (  # noqa: E402, F401
    _SAFETENSORS_DTYPE_BITS,
    _load_safetensors_tensor_layout,
    _local_safetensors_shard_filename,
    _validate_policy_safetensors_layout,
    _validate_policy_weight_layout,
    validate_policy_safetensors_layout,
)


def _validate_policy_checkpoint_directory(
    checkpoint_dir: str | Path,
    *,
    expected_global_step: int | None = None,
    require_trainer_state: bool | None = None,
    recursive: bool = True,
    purpose: str = "any",
    coordinated_sync_candidate: bool = False,
    node_local_save_candidate: bool = False,
    expected_world_size: int | None = None,
    expected_local_world_size: int | None = None,
    deepspeed_local_ranks: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Validate one complete, loadable policy checkpoint.

    This contract is deliberately stricter than the generic artifact scanner:
    a complete policy, including an initialization policy, must publish
    ``checkpoint_manifest.json`` last and identify its artifact stage.
    Component checkpoints retain their independent ``component_manifest.json``
    contract and can never satisfy this validator.

    ``checkpoint-N`` directories are periodic Trainer checkpoints.  They must
    carry ``global_step`` in both the policy manifest and trainer state, and all
    step sources must agree.  Non-periodic exported policies may omit Trainer
    state unless the caller explicitly requires it; when a step source is
    present, it is still cross-checked.
    """

    root = Path(checkpoint_dir)
    if not root.is_dir():
        raise ValueError(f"Policy checkpoint directory does not exist: {root}")

    component_manifest_path = root / COMPONENT_MANIFEST_FILENAME
    policy_manifest_path = root / CHECKPOINT_MANIFEST_FILENAME
    config_path = root / "config.json"
    if component_manifest_path.exists() or component_manifest_path.is_symlink():
        raise ValueError(
            "Component artifact cannot be loaded or finalized as a full policy checkpoint: "
            f"found {component_manifest_path}. {COMPONENT_MANIFEST_FILENAME} cannot replace "
            f"{CHECKPOINT_MANIFEST_FILENAME}; use the component checkpoint validator instead."
        )
    if not policy_manifest_path.is_file():
        raise FileNotFoundError(
            "Complete policy checkpoint is missing its required self-contained "
            f"{CHECKPOINT_MANIFEST_FILENAME} completion record: {policy_manifest_path}. "
            "manifest-free checkpoint defaults are not permitted; legacy manifest-less "
            "policy artifacts must be migrated before use."
        )
    if not config_path.is_file():
        raise FileNotFoundError(
            f"Complete policy checkpoint is missing config.json: {config_path}"
        )

    directory_step = _checkpoint_directory_global_step(root)
    if (coordinated_sync_candidate or node_local_save_candidate) and directory_step is None:
        raise ValueError(
            "Coordinated sync candidates must use a canonical checkpoint-N directory"
        )
    if require_trainer_state is None:
        require_trainer_state = directory_step is not None
    if purpose == "resume":
        require_trainer_state = True
    if expected_global_step is not None:
        if (
            isinstance(expected_global_step, bool)
            or not isinstance(expected_global_step, int)
            or expected_global_step < 0
        ):
            raise ValueError(
                "expected_global_step must be a non-negative integer, "
                f"got {expected_global_step!r}"
            )

    manifest = load_checkpoint_manifest(policy_manifest_path)
    artifact_stage = manifest["runtime"].get("artifact_stage")
    if artifact_stage is None:
        raise ValueError(
            "Complete policy checkpoint manifest must declare "
            "runtime.artifact_stage; stage-less legacy artifacts must be migrated"
        )
    manifest_step = manifest.get("global_step")
    step_required = directory_step is not None or expected_global_step is not None
    if step_required and manifest_step is None:
        raise ValueError(
            "Complete policy checkpoint manifest must declare global_step when "
            "the checkpoint directory or caller identifies a training step"
        )

    trainer_step = _load_trainer_state_global_step(
        root,
        required=bool(require_trainer_state),
    )
    step_sources = {
        name: value
        for name, value in (
            ("checkpoint directory", directory_step),
            (CHECKPOINT_MANIFEST_FILENAME, manifest_step),
            (TRAINER_STATE_FILENAME, trainer_step),
            ("expected_global_step", expected_global_step),
        )
        if value is not None
    }
    if len(set(step_sources.values())) > 1:
        detail = ", ".join(f"{name}={value}" for name, value in step_sources.items())
        raise ValueError(
            f"Policy checkpoint has contradictory global_step sources: {detail}"
        )
    if directory_step is not None and artifact_stage != "training":
        raise ValueError(
            "Periodic checkpoint-N directories must use "
            f"runtime.artifact_stage='training', got {artifact_stage!r}"
        )
    if purpose == "resume" and artifact_stage != "training":
        raise ValueError(
            "Resumable policy checkpoints must use "
            f"runtime.artifact_stage='training', got {artifact_stage!r}"
        )

    model_layout = _validate_policy_weight_layout(
        root,
        purpose=purpose,
        allow_partial_dcp_shards=(
            coordinated_sync_candidate or node_local_save_candidate
        ),
        allow_missing_dcp_metadata=node_local_save_candidate,
    )
    if purpose == "resume":
        if not step_sources:
            raise ValueError("Resumable policy checkpoint has no global_step provenance")
        step = next(iter(step_sources.values()))
        if expected_world_size is None:
            expected_world_size = active_training_world_size()
        marker = root / CHECKPOINT_CONSISTENCY_MARKER_FILENAME
        if marker.exists() or marker.is_symlink():
            expected_world_size = validate_checkpoint_consistency_marker(
                root, expected_global_step=step, expected_world_size=expected_world_size,
            )["world_size"]
        _validate_resume_state(
            root,
            model_layout=model_layout,
            global_step=step,
            runtime=manifest["runtime"],
            expected_world_size=expected_world_size,
        )
    elif coordinated_sync_candidate or node_local_save_candidate:
        _validate_resume_state(
            root,
            model_layout=model_layout,
            global_step=next(iter(step_sources.values())),
            runtime=manifest["runtime"],
            allow_partial_dcp_shards=model_layout == "dcp",
            allow_missing_dcp_metadata=node_local_save_candidate,
            # DeepSpeed node-local saves are not gathered into a single global
            # checkpoint. They are only admitted for same-topology per-node
            # resume, where each process loads its own local ZeRO-2 shard.
            allow_partial_deepspeed_shards=node_local_save_candidate,
            require_deepspeed_latest=not node_local_save_candidate,
            allow_partial_ranked_rng=model_layout == "dcp",
            expected_world_size=expected_world_size,
            expected_local_world_size=expected_local_world_size,
            deepspeed_local_ranks=deepspeed_local_ranks,
        )
    assert_brand_neutral_checkpoint_directory(root, recursive=recursive)
    return manifest


def validate_policy_checkpoint_directory(
    checkpoint_dir: str | Path,
    *,
    expected_global_step: int | None = None,
    expected_world_size: int | None = None,
    require_trainer_state: bool | None = None,
    recursive: bool = True,
    purpose: str = "any",
) -> dict[str, Any]:
    """Validate a complete policy checkpoint for ordinary load or resume use."""

    return _validate_policy_checkpoint_directory(
        checkpoint_dir,
        expected_global_step=expected_global_step,
        expected_world_size=expected_world_size,
        require_trainer_state=require_trainer_state,
        recursive=recursive,
        purpose=purpose,
        coordinated_sync_candidate=False,
    )


def validate_policy_checkpoint_sync_candidate(
    checkpoint_dir: str | Path,
    *,
    expected_global_step: int,
    expected_world_size: int | None = None,
    expected_local_world_size: int | None = None,
) -> dict[str, Any]:
    """Validate a leader checkpoint that may lack only local DCP shards.

    This is a pre-synchronization admission gate, never a resume gate.  The
    gathered checkpoint must still pass ``purpose='resume'`` before use.
    DeepSpeed and plain Trainer candidates must already be locally resumable;
    DeepSpeed optimizer shards carry no reliable checkpoint-global step field,
    so partial DeepSpeed reconstruction is deliberately unsupported.
    """

    marker = validate_checkpoint_consistency_marker(
        checkpoint_dir,
        expected_global_step=expected_global_step,
        expected_world_size=expected_world_size,
    )
    manifest = _validate_policy_checkpoint_directory(
        checkpoint_dir,
        expected_global_step=expected_global_step,
        expected_world_size=marker["world_size"],
        expected_local_world_size=expected_local_world_size,
        require_trainer_state=True,
        recursive=True,
        purpose="any",
        coordinated_sync_candidate=True,
    )
    _validate_publishable_understander_vocab(Path(checkpoint_dir))
    return manifest


def validate_policy_checkpoint_node_local_save_candidate(
    checkpoint_dir: str | Path,
    *,
    expected_global_step: int,
    expected_world_size: int,
    expected_local_world_size: int | None = None,
    deepspeed_local_ranks: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Validate one node's completed rank-local distributed save.

    PyTorch DCP publishes ``.metadata`` only from global rank zero. Other nodes
    must still prove non-empty model/optimizer shards, rank-local RNG state,
    portable policy artifacts, Trainer step, and the rank-identical marker.

    DeepSpeed ZeRO-2 on node-local filesystems stores only this node's optimizer
    shards and may not get the upstream ``latest`` file on nonzero nodes. That
    layout is accepted only as a same-topology node-local resume candidate; it
    is still rejected by the strict single-directory resume validator.
    """

    root = Path(checkpoint_dir)
    has_deepspeed_tag = root.is_dir() and bool(_deepspeed_tag_dirs(root))
    marker = root / CHECKPOINT_CONSISTENCY_MARKER_FILENAME
    if not has_deepspeed_tag or marker.exists() or marker.is_symlink():
        validate_checkpoint_consistency_marker(
            checkpoint_dir,
            expected_global_step=expected_global_step,
            expected_world_size=expected_world_size,
        )
    manifest = _validate_policy_checkpoint_directory(
        checkpoint_dir,
        expected_global_step=expected_global_step,
        require_trainer_state=True,
        recursive=True,
        purpose="any",
        node_local_save_candidate=True,
        expected_world_size=expected_world_size,
        expected_local_world_size=expected_local_world_size,
        deepspeed_local_ranks=deepspeed_local_ranks,
    )
    _validate_publishable_understander_vocab(Path(checkpoint_dir))
    return manifest


def finalize_policy_checkpoint(
    checkpoint_dir: str | Path,
    *,
    expected_global_step: int | None = None,
    expected_world_size: int | None = None,
    require_trainer_state: bool | None = None,
    recursive: bool = True,
    purpose: str = "any",
) -> dict[str, Any]:
    """Apply the complete-policy completion gate after all writers finish."""

    manifest = validate_policy_checkpoint_directory(
        checkpoint_dir,
        expected_global_step=expected_global_step,
        expected_world_size=expected_world_size,
        require_trainer_state=require_trainer_state,
        recursive=recursive,
        purpose=purpose,
    )
    _validate_publishable_understander_vocab(Path(checkpoint_dir))
    if manifest["runtime"].get("artifact_stage") is None:
        raise ValueError(
            "Newly finalized policy checkpoints must declare "
            "runtime.artifact_stage; the missing-stage compatibility path is load-only"
        )
    return manifest
