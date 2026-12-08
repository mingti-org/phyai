"""Checkpoint schema for the Conditioned goal-conditioned generator component."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from enactive.core.checkpoint.schema import (
    CHECKPOINT_MANIFEST_FILENAME,
    NORMALIZATION_FILENAME,
    VLA_METADATA_FILENAME,
    assert_brand_neutral_checkpoint_directory,
    assert_brand_neutral_checkpoint_payload,
    validate_policy_safetensors_layout,
    TRAINING_PRECISION_FIELDS,
    checkpoint_manifest_with_training_state,
    validate_checkpoint_runtime_abi,
)
from enactive.core.checkpoint.publication import (
    write_checkpoint_json,
    revoke_checkpoint_completion_record,
)


COMPONENT_MANIFEST_FILENAME = "component_manifest.json"
COMPONENT_MANIFEST_SCHEMA = "embodied_component_checkpoint"
COMPONENT_MANIFEST_VERSION = 1
CONDITIONED_GENERATOR_COMPONENT_TYPE = "goal_conditioned_flow_generator"
CONDITIONED_GENERATOR_CONFIG_FILE = "config.json"
CONDITIONED_GENERATOR_MODEL_TYPE = "conditioned_flow_matching_generator"

_REQUIRED_MANIFEST_FIELDS = {
    "schema",
    "version",
    "component_type",
    "config_file",
    "runtime",
}
_OPTIONAL_MANIFEST_FIELDS = {"global_step"}
_REQUIRED_RUNTIME_FIELDS = {"trajectory_representation", "action_horizon"}
_POLICY_ONLY_ARTIFACTS = {
    CHECKPOINT_MANIFEST_FILENAME,
    VLA_METADATA_FILENAME,
    NORMALIZATION_FILENAME,
    "action_tokenizer_config.json",
    "vla_data_config.yaml",
    "vla_metadata_manifest.json",
}
_NON_PORTABLE_TRAINER_ARTIFACTS = {"training_args.bin"}


def _load_json_object(path: Path, *, artifact_name: str) -> dict[str, Any]:
    from enactive.core.common.json_utils import load_json_object

    return load_json_object(path, artifact_name=artifact_name)


def _strict_fields(
    payload: Mapping[str, Any],
    *,
    required: set[str],
    optional: set[str] | None = None,
    artifact_name: str,
) -> None:
    optional = optional or set()
    missing = sorted(required.difference(payload))
    unknown = sorted(
        (key for key in payload if key not in required and key not in optional),
        key=lambda key: str(key),
    )
    if missing:
        raise ValueError(f"{artifact_name} is missing required fields: {missing}")
    if unknown:
        raise ValueError(f"{artifact_name} contains unsupported fields: {unknown}")


def _positive_integer(value: Any, *, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer, got {value!r}")
    return value


def _non_negative_integer(value: Any, *, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer, got {value!r}")
    return value


def build_conditioned_generator_component_manifest(
    *,
    trajectory_representation: str,
    action_horizon: int,
    global_step: int | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema": COMPONENT_MANIFEST_SCHEMA,
        "version": COMPONENT_MANIFEST_VERSION,
        "component_type": CONDITIONED_GENERATOR_COMPONENT_TYPE,
        "config_file": CONDITIONED_GENERATOR_CONFIG_FILE,
        "runtime": {
            "trajectory_representation": trajectory_representation,
            "action_horizon": action_horizon,
        },
    }
    if global_step is not None:
        payload["global_step"] = global_step
    validate_conditioned_generator_component_manifest(payload)
    return payload


def _validate_component_config(
    config: Mapping[str, Any],
    *,
    runtime: Mapping[str, Any],
) -> None:
    assert_brand_neutral_checkpoint_payload(config, artifact_name=CONDITIONED_GENERATOR_CONFIG_FILE)

    model_type = config.get("model_type")
    if model_type != CONDITIONED_GENERATOR_MODEL_TYPE:
        raise ValueError(
            "Conditioned generator component config has an invalid model_type: "
            f"{model_type!r}; expected {CONDITIONED_GENERATOR_MODEL_TYPE!r}"
        )
    policy_identity_fields = sorted(
        field
        for field in ("architectures", "checkpoint_format", "checkpoint_version", "model_family")
        if field in config
    )
    if policy_identity_fields:
        raise ValueError(
            "Component config must not masquerade as a full policy checkpoint; "
            f"remove fields {policy_identity_fields}"
        )

    config_representation = config.get("trajectory_representation")
    if config_representation != runtime["trajectory_representation"]:
        raise ValueError(
            "Component manifest/config trajectory_representation mismatch: "
            f"manifest={runtime['trajectory_representation']!r}, "
            f"config={config_representation!r}"
        )

    top_level_horizon = config.get("action_horizon")
    _positive_integer(top_level_horizon, field_name="config.json action_horizon")
    generator_config = config.get("generator_cfg")
    if not isinstance(generator_config, Mapping):
        raise ValueError("config.json generator_cfg must be a JSON object")
    nested_horizon = generator_config.get("action_horizon")
    _positive_integer(
        nested_horizon,
        field_name="config.json generator_cfg.action_horizon",
    )
    if top_level_horizon != nested_horizon:
        raise ValueError(
            "config.json action_horizon disagrees with generator_cfg.action_horizon: "
            f"{top_level_horizon!r} != {nested_horizon!r}"
        )
    if top_level_horizon != runtime["action_horizon"]:
        raise ValueError(
            "Component manifest/config action_horizon mismatch: "
            f"manifest={runtime['action_horizon']!r}, config={top_level_horizon!r}"
        )


def validate_conditioned_generator_component_manifest(
    payload: Mapping[str, Any],
    *,
    checkpoint_dir: str | Path | None = None,
    config_payload: Mapping[str, Any] | None = None,
) -> None:
    if not isinstance(payload, Mapping):
        raise ValueError(
            "Component manifest must contain a JSON object, "
            f"got {type(payload).__name__}"
        )
    assert_brand_neutral_checkpoint_payload(payload, artifact_name=COMPONENT_MANIFEST_FILENAME)
    _strict_fields(
        payload,
        required=_REQUIRED_MANIFEST_FIELDS,
        optional=_OPTIONAL_MANIFEST_FIELDS,
        artifact_name=COMPONENT_MANIFEST_FILENAME,
    )
    if payload["schema"] != COMPONENT_MANIFEST_SCHEMA:
        raise ValueError(
            f"Unsupported component manifest schema={payload['schema']!r}; "
            f"expected {COMPONENT_MANIFEST_SCHEMA!r}"
        )
    if payload["version"] != COMPONENT_MANIFEST_VERSION or isinstance(payload["version"], bool):
        raise ValueError(
            f"Unsupported component manifest version={payload['version']!r}; "
            f"expected {COMPONENT_MANIFEST_VERSION}"
        )
    if payload["component_type"] != CONDITIONED_GENERATOR_COMPONENT_TYPE:
        raise ValueError(
            f"Unsupported component_type={payload['component_type']!r}; "
            f"expected {CONDITIONED_GENERATOR_COMPONENT_TYPE!r}"
        )
    if payload["config_file"] != CONDITIONED_GENERATOR_CONFIG_FILE:
        raise ValueError(f"Component manifest config_file must be {CONDITIONED_GENERATOR_CONFIG_FILE!r}")
    if "global_step" in payload:
        _non_negative_integer(
            payload["global_step"],
            field_name="component manifest global_step",
        )

    runtime = payload["runtime"]
    if not isinstance(runtime, Mapping):
        raise ValueError("Component manifest runtime must be a JSON object")
    _strict_fields(
        runtime,
        required=_REQUIRED_RUNTIME_FIELDS,
        optional={*TRAINING_PRECISION_FIELDS, "parameter_precision", "parameter_precision_overrides",
                  "training_parameter_precision_overrides", "training_model_state_required"},
        artifact_name="component manifest runtime",
    )
    validate_checkpoint_runtime_abi(runtime)
    representation = runtime["trajectory_representation"]
    if representation not in {
        "step_delta",
        "chunk_anchor",
        "absolute_target",
    }:
        raise ValueError(
            "Component manifest trajectory_representation must name an explicit reference frame, "
            f"got {representation!r}"
        )
    _positive_integer(
        runtime["action_horizon"],
        field_name="component manifest action_horizon",
    )

    root = Path(checkpoint_dir) if checkpoint_dir is not None else None
    if root is not None:
        if not root.is_dir():
            raise ValueError(f"Component checkpoint directory does not exist: {root}")
        assert_brand_neutral_checkpoint_payload(
            root.name,
            artifact_name="component checkpoint directory name",
        )
        policy_artifacts = sorted(name for name in _POLICY_ONLY_ARTIFACTS if (root / name).exists())
        if policy_artifacts:
            raise ValueError(
                "Component checkpoint contains full-policy-only artifacts: "
                f"{policy_artifacts}"
            )
        non_portable_artifacts = sorted(
            name for name in _NON_PORTABLE_TRAINER_ARTIFACTS if (root / name).exists()
        )
        if non_portable_artifacts:
            raise ValueError(
                "Component checkpoint contains non-portable serialized training arguments: "
                f"{non_portable_artifacts}"
            )
        if config_payload is None:
            config_payload = _load_json_object(
                root / CONDITIONED_GENERATOR_CONFIG_FILE,
                artifact_name=CONDITIONED_GENERATOR_CONFIG_FILE,
            )
        if not validate_policy_safetensors_layout(root):
            raise ValueError(
                "Component checkpoint must contain exactly model.safetensors, or an indexed "
                "model*.safetensors shard set"
            )
        index_path = root / "model.safetensors.index.json"
        if index_path.is_file():
            assert_brand_neutral_checkpoint_payload(
                _load_json_object(index_path, artifact_name=index_path.name),
                artifact_name=index_path.name,
            )

    if config_payload is not None:
        if not isinstance(config_payload, Mapping):
            raise ValueError("config.json must contain a JSON object")
        _validate_component_config(config_payload, runtime=runtime)


def load_conditioned_generator_component_manifest(
    checkpoint_dir: str | Path,
) -> dict[str, Any]:
    root = Path(checkpoint_dir)
    manifest_path = root / COMPONENT_MANIFEST_FILENAME
    manifest = _load_json_object(manifest_path, artifact_name=COMPONENT_MANIFEST_FILENAME)
    validate_conditioned_generator_component_manifest(manifest, checkpoint_dir=root)
    return manifest


def write_conditioned_generator_component_manifest(
    checkpoint_dir: str | Path,
    payload: Mapping[str, Any],
) -> None:
    root = Path(checkpoint_dir)
    payload = checkpoint_manifest_with_training_state(payload, root)
    begin_conditioned_generator_component_export(root)
    # Transformers stores the complete TrainingArguments object, including
    # machine-specific output/log paths, in this pickle. It is not used to
    # resume Trainer state and cannot satisfy the portable artifact contract.
    for filename in _NON_PORTABLE_TRAINER_ARTIFACTS:
        (root / filename).unlink(missing_ok=True)
    validate_conditioned_generator_component_manifest(payload, checkpoint_dir=root)
    manifest_path = root / COMPONENT_MANIFEST_FILENAME
    write_checkpoint_json(manifest_path, payload, sort_keys=True)
    load_conditioned_generator_component_manifest(root)


def begin_conditioned_generator_component_export(checkpoint_dir: str | Path) -> Path:
    """Revoke the component completion record before rewriting component artifacts."""

    root = Path(checkpoint_dir).expanduser()
    policy_manifest = root / CHECKPOINT_MANIFEST_FILENAME
    if policy_manifest.exists() or policy_manifest.is_symlink():
        raise ValueError(
            "Component checkpoint contains full-policy-only artifacts: "
            f"[{CHECKPOINT_MANIFEST_FILENAME!r}]"
        )
    return revoke_checkpoint_completion_record(
        root,
        manifest_filename=COMPONENT_MANIFEST_FILENAME,
    )


def finalize_conditioned_generator_component_checkpoint(
    checkpoint_dir: str | Path,
    *,
    recursive: bool = True,
) -> None:
    root = Path(checkpoint_dir)
    load_conditioned_generator_component_manifest(root)
    assert_brand_neutral_checkpoint_directory(root, recursive=recursive)


__all__ = [
    "COMPONENT_MANIFEST_FILENAME",
    "COMPONENT_MANIFEST_SCHEMA",
    "COMPONENT_MANIFEST_VERSION",
    "CONDITIONED_GENERATOR_COMPONENT_TYPE",
    "CONDITIONED_GENERATOR_CONFIG_FILE",
    "CONDITIONED_GENERATOR_MODEL_TYPE",
    "build_conditioned_generator_component_manifest",
    "begin_conditioned_generator_component_export",
    "finalize_conditioned_generator_component_checkpoint",
    "load_conditioned_generator_component_manifest",
    "validate_conditioned_generator_component_manifest",
    "write_conditioned_generator_component_manifest",
]
