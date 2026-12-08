"""Atomic publication of checkpoint-local metadata sidecars."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path, PureWindowsPath
from typing import Any

from enactive.core.checkpoint.publication import fsync_checkpoint_directory, write_checkpoint_json
from enactive.core.checkpoint.schema import (
    CHECKPOINT_MANIFEST_FILENAME,
    NORMALIZATION_FILENAME,
    POLICY_TOKENIZER_FILENAME,
    VLA_METADATA_FILENAME,
    assert_brand_neutral_checkpoint_payload,
    checkpoint_manifest_for_sidecars,
    checkpoint_manifest_with_training_state,
    remove_nonportable_checkpoint_artifacts,
    validate_checkpoint_manifest,
)
from enactive.core.common.json_utils import atomic_write_path
from enactive.core.prompt.resources import PROMPT_RESOURCE_FILENAME, prompt_resource_payload, read_prompt_sources


def _json_default(value: Any):
    if hasattr(value, "value"):
        return value.value
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    return str(value)


def _write_json(
    path: Path,
    payload: dict[str, Any],
    *,
    sync_directory: bool = True,
) -> None:
    assert_brand_neutral_checkpoint_payload(payload, artifact_name=path.name)
    write_checkpoint_json(path, payload, default=_json_default, sync_directory=sync_directory)


def save_checkpoint_prompt(output_dir: str | os.PathLike[str], config: Any) -> str | None:
    """Save the selected recipe and return its checkpoint-local filename."""

    from enactive.core.checkpoint.loading import (
        resolve_checkpoint_prompt_resource,
        resolve_declared_prompt_path,
        resolve_prompt_path,
        safe_load_json,
    )

    value = getattr(config, "prompt_path", None)
    output = Path(output_dir)
    source_root = getattr(config, "name_or_path", None)
    source_config = safe_load_json(Path(source_root).expanduser() / "config.json") if source_root else None
    if not value:
        if isinstance(source_config, dict) and source_config.get("prompt_path") in (None, ""):
            resource = resolve_checkpoint_prompt_resource(source_root)
            if resource is not None:
                return write_checkpoint_prompt_resource(output, resource[0])
        (output / PROMPT_RESOURCE_FILENAME).unlink(missing_ok=True)
        return None
    declared = Path(value).expanduser()
    basename = PureWindowsPath(str(value)).name if "\\" in str(value) else declared.name
    if Path(basename).suffix != ".py":
        raise ValueError(f"Checkpoint prompt must be a .py recipe: {value!r}")
    if declared.is_absolute() or (declared.parent != Path(".") and declared.is_file()):
        inherited = isinstance(source_config, dict) and source_config.get("prompt_path") == str(value)
        source = Path(resolve_prompt_path(
            source_root or ".", prompt_path=None if inherited else declared, env_var=None, require_checkpoint=False,
        )[0])
    elif isinstance(source_config, dict):
        source = Path(resolve_prompt_path(source_root, env_var=None, require_checkpoint=False)[0])
        if source.name != basename:
            raise ValueError(f"Use an explicit path to replace the checkpoint prompt with {value!r}")
    else:
        source = resolve_declared_prompt_path(source_root or ".", str(declared))
    return write_checkpoint_prompt_resource(output, source)


def write_checkpoint_prompt_resource(output_dir: str | os.PathLike[str], source: str | Path) -> str:
    """Materialize a resolved recipe and its transitive sibling sources."""
    source = Path(source)
    if source.suffix != ".py":
        raise ValueError(f"Checkpoint prompt must be a .py recipe: {source}")
    output = Path(output_dir)
    target = output / source.name
    sources = read_prompt_sources(source)
    recipe = sources[source.stem]
    if not target.is_file() or target.is_symlink() or target.read_bytes() != recipe:
        with atomic_write_path(target) as temporary:
            with temporary.open("wb") as stream:
                stream.write(recipe)
                stream.flush()
                os.fsync(stream.fileno())
        fsync_checkpoint_directory(target.parent)
    _write_json(output / PROMPT_RESOURCE_FILENAME, prompt_resource_payload(target, sources))
    return target.name


def save_vla_checkpoint_metadata(
    output_dir: str | os.PathLike[str],
    *,
    metadata_payload: dict[str, Any],
    manifest_payload: dict[str, Any],
    normalization_payload: dict[str, Any] | None = None,
    policy_tokenizer_path: str | os.PathLike[str] | None = None,
) -> None:
    """Publish VLA sidecars as one manifest-last checkpoint transaction."""

    output_path = Path(output_dir)
    assert_brand_neutral_checkpoint_payload(
        output_path.name,
        artifact_name="checkpoint directory name",
    )
    output_path.mkdir(parents=True, exist_ok=True)
    remove_nonportable_checkpoint_artifacts(output_path)

    effective_manifest = checkpoint_manifest_for_sidecars(
        checkpoint_manifest_with_training_state(manifest_payload, output_path),
        normalization_present=normalization_payload is not None,
        policy_tokenizer_present=policy_tokenizer_path is not None,
    )
    if (output_path / PROMPT_RESOURCE_FILENAME).exists():
        effective_manifest["prompt_resource_file"] = PROMPT_RESOURCE_FILENAME
    if "prompt_resource_file" in effective_manifest:
        from enactive.core.checkpoint.loading import resolve_checkpoint_prompt_resource

        resolve_checkpoint_prompt_resource(output_path, require_resource=True)
    config_path = output_path / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(
            "Cannot publish checkpoint_manifest.json before the checkpoint config: "
            f"{config_path}"
        )
    try:
        config_payload = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot validate checkpoint config at {config_path}") from exc
    if not isinstance(config_payload, dict):
        raise ValueError(f"Checkpoint config at {config_path} must contain a JSON object")

    assert_brand_neutral_checkpoint_payload(
        metadata_payload,
        artifact_name=VLA_METADATA_FILENAME,
    )
    if normalization_payload is not None:
        if normalization_payload.get("schema") == "navigation_normalization_v1":
            from enactive.core.common.navigation_normalization import NavigationNormalization
            normalization_payload = NavigationNormalization.from_dict(normalization_payload).to_dict()
        assert_brand_neutral_checkpoint_payload(
            normalization_payload,
            artifact_name=NORMALIZATION_FILENAME,
        )
    validate_checkpoint_manifest(effective_manifest, config_payload=config_payload)

    manifest_path = output_path / CHECKPOINT_MANIFEST_FILENAME
    manifest_existed = manifest_path.exists() or manifest_path.is_symlink()
    manifest_path.unlink(missing_ok=True)
    if manifest_existed:
        fsync_checkpoint_directory(output_path)

    normalization_path = output_path / NORMALIZATION_FILENAME
    if normalization_payload is None:
        normalization_path.unlink(missing_ok=True)

    tokenizer_output = output_path / POLICY_TOKENIZER_FILENAME
    if policy_tokenizer_path is None:
        tokenizer_output.unlink(missing_ok=True)
    else:
        tokenizer_source = Path(policy_tokenizer_path).expanduser().resolve()
        if not tokenizer_source.is_file():
            raise FileNotFoundError(
                f"Policy tokenizer source does not exist: {tokenizer_source}"
            )
        with atomic_write_path(tokenizer_output) as temporary:
            with temporary.open("wb") as stream:
                stream.write(tokenizer_source.read_bytes())
                stream.flush()
                os.fsync(stream.fileno())

    _write_json(
        output_path / VLA_METADATA_FILENAME,
        metadata_payload,
        sync_directory=False,
    )
    if normalization_payload is not None:
        _write_json(normalization_path, normalization_payload, sync_directory=False)
    validate_checkpoint_manifest(
        effective_manifest,
        config_payload=config_payload,
        checkpoint_dir=output_path,
    )
    _write_json(manifest_path, effective_manifest)


def backfill_canonical_history_target_path_length_m(
    checkpoint_dir: str | os.PathLike[str],
    *,
    target_path_length_m: float,
    sampling_rule: str,
) -> dict[str, Any]:
    """Repair the one missing navigation runtime fact in an older manifest.

    The caller must supply the confirmed training-time distance. This operation
    never infers a value and never changes weights or an existing conflicting
    contract.
    """

    if isinstance(target_path_length_m, bool):
        raise ValueError("target_path_length_m must be a positive finite number")
    target = float(target_path_length_m)
    if not math.isfinite(target) or target <= 0.0:
        raise ValueError("target_path_length_m must be a positive finite number")

    root = Path(checkpoint_dir).expanduser()
    if root.is_file():
        root = root.parent
    manifest_path = root / CHECKPOINT_MANIFEST_FILENAME
    config_path = root / "config.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        config_payload = json.loads(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"Cannot read checkpoint manifest/config under {root}"
        ) from exc
    if not isinstance(manifest, dict) or not isinstance(config_payload, dict):
        raise ValueError("Checkpoint manifest and config must contain JSON objects")

    runtime = manifest.get("runtime")
    if not isinstance(runtime, dict):
        raise ValueError("Checkpoint manifest runtime must contain a JSON object")
    if runtime.get("artifact_stage") != "training":
        raise ValueError(
            "Canonical-history backfill is only valid for training checkpoints"
        )
    if runtime.get("online_policy_contract") != "navigation":
        raise ValueError(
            "Canonical-history backfill requires online_policy_contract=navigation"
        )

    from enactive.core.common.spatial_sampling import resolve_sampling_rule
    rule = resolve_sampling_rule(sampling_rule)
    field = "canonical_history_target_path_length_m"
    if field in runtime and (isinstance(runtime[field], bool) or runtime[field] is None
            or not math.isclose(float(runtime[field]), target, rel_tol=0.0, abs_tol=1e-9)):
        raise ValueError(f"Refusing to overwrite existing canonical-history contract: {runtime[field]!r}")
    existing_rule = runtime.get("canonical_sampling_rule")
    if existing_rule is not None and existing_rule != rule:
        raise ValueError(f"Refusing to overwrite existing canonical sampling rule: {existing_rule!r}")
    runtime[field] = target
    runtime["canonical_sampling_rule"] = rule
    validate_checkpoint_manifest(
        manifest,
        config_payload=config_payload,
        checkpoint_dir=root,
    )
    _write_json(manifest_path, manifest)
    return manifest


__all__ = [
    "backfill_canonical_history_target_path_length_m",
    "save_checkpoint_prompt",
    "save_vla_checkpoint_metadata",
    "write_checkpoint_prompt_resource",
]
