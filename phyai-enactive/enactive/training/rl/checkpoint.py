"""Finalize RLinf checkpoints and export portable policy checkpoints."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import shutil
from pathlib import Path
from typing import Any, Mapping

import torch
from transformers import AutoProcessor

from enactive.core.checkpoint.schema import (
    CHECKPOINT_MANIFEST_FILENAME,
    NORMALIZATION_FILENAME,
    VLA_METADATA_FILENAME,
    assert_brand_neutral_checkpoint_directory,
    assert_brand_neutral_checkpoint_payload,
    finalize_policy_checkpoint,
    publish_path_no_replace,
    validate_checkpoint_manifest,
    validate_policy_checkpoint_directory,
)
from enactive.core.common.model_serialization import skip_deepspeed_unwrap_for_plain_model
from enactive.core.prompt.resources import (
    PROMPT_RESOURCE_FILENAME,
    prompt_resource_payload,
    read_bundled_prompt_sources,
    read_prompt_sources,
)
from enactive.modeling.models.common.registry import load_enactive_model
from enactive.modeling.models.common.flow_matching_state import FLOW_TRAINING_BUFFER_NAMES
from enactive.runtime.inference.common.checkpoint import resolve_visual_memory_config
from enactive.training.rl.policy_inputs import prepare_policy_action_tokenizer

_ACTION_TOKENIZER_CONFIG_FILENAME = "action_tokenizer_config.json"
_RESUMABLE_CHECKPOINT_FILENAME = "resumable_checkpoint.json"
_POLICY_EXPORT_FILENAME = "rl_export.json"
_POLICY_INPUTS_FILENAME = "policy_inputs.json"
_GLOBAL_STEP_PATTERN = re.compile(r"^global_step_(\d+)$")
_IGNORED_AUX_LOSS_TRAINING_KEYS = frozenset(
    f"generator.flow_model.{name}" for name in FLOW_TRAINING_BUFFER_NAMES
)


def capture_policy_inputs(cfg, wrapper) -> dict[str, Any]:
    """Snapshot the resources selected at actor construction, before their source paths can change."""
    from enactive.runtime.inference.navigation.normalization import ACTION_NORM_MODE_FIELD, load_legacy_navigation_sidecar

    prompt = Path(cfg.prompt_path)
    sources = read_prompt_sources(prompt)
    base = Path(cfg.model_path)
    model = wrapper.policy_model
    processor = wrapper.rollout_processor
    normalizer = processor.normalizer
    task = cfg.get("navigation_normalization_task")
    if task is not None:
        normalization = _load_json_object(base / NORMALIZATION_FILENAME)
        metadata = _load_json_object(base / VLA_METADATA_FILENAME)
    else:
        selected = Path(cfg.metadata_path)
        metadata = _load_json_object(selected)
        metadata[ACTION_NORM_MODE_FIELD] = normalizer.action_norm_mode
        companion = load_legacy_navigation_sidecar(selected)
        normalization = {"DRONE": companion} if companion is not None else None
    adapter = getattr(model.understander, "peft_config", {}).get("default")
    return {
        "version": 1,
        "prompt": prompt_resource_payload(prompt, sources),
        "entry_source": base64.b64encode(sources[prompt.stem]).decode("ascii"),
        "metadata": metadata,
        "normalization": normalization,
        "action_norm_mode": normalizer.action_norm_mode,
        "navigation_normalization_task": task,
        "reduce_action_horizon_stats": normalizer.reduce_action_horizon_stats,
        "history_action_tokenizer": _load_json_object(base / _ACTION_TOKENIZER_CONFIG_FILENAME) if processor.use_history_action_tokens else None,
        "peft_config": model.config._sanitize_config(adapter.to_dict()) if adapter is not None else None,
    }


def save_actor_policy_inputs(checkpoint: Path, inputs: dict) -> None:
    _write_json_atomic(checkpoint / _POLICY_INPUTS_FILENAME, inputs)


def attach_policy_lora(model, config) -> None:
    """Keep checkpoint-owned adapters, or add a new one to the strictly restored VLM."""
    if config and not getattr(model.config, "peft_config", None):
        model.understander = model.understander_backend.apply_lora(model.understander, peft_config=config)
        model.refresh_understander_binding(refresh_generator=False)


def _actor_policy_inputs(root: Path, provenance: dict, *, required: bool) -> tuple[dict | None, str | None]:
    path = root / _POLICY_INPUTS_FILENAME
    expected = provenance.get("policy_inputs_sha256")
    if not path.is_file():
        if required or expected is not None or provenance.get("version", 1) >= 2:
            raise FileNotFoundError(f"Missing recorded on-policy inputs: {path}")
        return None, None
    contents = path.read_bytes()
    digest = hashlib.sha256(contents).hexdigest()
    if (provenance.get("version", 1) >= 2 or expected is not None) and digest != expected:
        raise ValueError("Raw actor policy_inputs.json differs from its recorded digest")
    inputs = json.loads(contents)
    if not isinstance(inputs, dict) or inputs.get("version") != 1:
        raise ValueError(f"Unsupported raw actor input contract in {path}")
    return inputs, digest


def _materialize_prompt(staging: Path, inputs: dict) -> Path:
    resource = inputs["prompt"]
    basename = resource["entry"]
    if not isinstance(basename, str) or Path(basename).name != basename or "\\" in basename or not basename.endswith(".py"):
        raise ValueError("Recorded on-policy prompt must have a checkpoint-local .py filename")
    entry = staging / basename
    entry.write_bytes(base64.b64decode(inputs["entry_source"], validate=True))
    _write_json_atomic(staging / PROMPT_RESOURCE_FILENAME, resource)
    read_bundled_prompt_sources(entry, required=True)
    return entry


def extract_policy_model_state_dict(
    wrapper_state: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Remove the neutral RL policy wrapper prefix from a full actor state dict."""
    _validate_wrapper_state_dict_keys(wrapper_state)
    prefix = "policy_model."
    model_state = {}
    for key, value in wrapper_state.items():
        if not key.startswith(prefix):
            continue
        model_key = key.removeprefix(prefix)
        if model_key in _IGNORED_AUX_LOSS_TRAINING_KEYS:
            continue
        model_state[model_key] = value
    if not model_state:
        raise ValueError("checkpoint does not contain policy_model wrapper weights")
    assert_brand_neutral_checkpoint_payload(
        sorted(model_state),
        artifact_name="policy model state_dict keys",
    )
    return model_state


def _restore_base_flow_stats(
    model,
    model_state: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    if not hasattr(model, "state_dict"):
        return model_state
    base_state = model.state_dict()
    merged = dict(model_state)
    for key in _IGNORED_AUX_LOSS_TRAINING_KEYS:
        if key in base_state:
            merged[key] = base_state[key]
    return merged


def resolve_full_weights(checkpoint: Path) -> Path:
    """Resolve an RLinf global-step, actor, or full-weights path."""
    path = Path(checkpoint).expanduser().resolve()
    candidates = [
        path,
        path / "full_weights.pt",
        path / "model_state_dict/full_weights.pt",
        path / "actor/model_state_dict/full_weights.pt",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"RLinf full_weights.pt not found under {path}")


def resolve_rl_global_step(checkpoint: Path, global_step: int | None = None) -> int:
    """Return a real RL step, rejecting ambiguous or contradictory provenance."""
    path_steps = {
        int(match.group(1))
        for part in Path(checkpoint).expanduser().parts
        if (match := _GLOBAL_STEP_PATTERN.fullmatch(part)) is not None
    }
    if len(path_steps) > 1:
        raise ValueError(
            f"checkpoint path contains contradictory global_step components: {sorted(path_steps)}"
        )

    candidates: dict[str, int] = {}
    if path_steps:
        candidates["checkpoint path"] = next(iter(path_steps))

    if global_step is not None:
        if isinstance(global_step, bool) or not isinstance(global_step, int) or global_step < 0:
            raise ValueError(f"global_step must be a non-negative integer, got {global_step!r}")
        candidates["explicit global_step"] = global_step

    try:
        weights_path = resolve_full_weights(checkpoint)
    except FileNotFoundError:
        weights_path = None
    if weights_path is not None:
        provenance_path = _resumable_checkpoint_root(weights_path) / _RESUMABLE_CHECKPOINT_FILENAME
        if provenance_path.is_file():
            provenance = _load_json_object(provenance_path)
            provenance_step = provenance.get("global_step")
            if (
                isinstance(provenance_step, bool)
                or not isinstance(provenance_step, int)
                or provenance_step < 0
            ):
                raise ValueError(
                    f"{_RESUMABLE_CHECKPOINT_FILENAME} global_step must be a "
                    f"non-negative integer, got {provenance_step!r}"
                )
            candidates[_RESUMABLE_CHECKPOINT_FILENAME] = provenance_step

    distinct_steps = set(candidates.values())
    if not distinct_steps:
        raise ValueError(
            "RL checkpoint global_step is not inferable from its path or provenance; "
            "pass an explicit global_step"
        )
    if len(distinct_steps) > 1:
        detail = ", ".join(f"{name}={value}" for name, value in candidates.items())
        raise ValueError(
            f"RL checkpoint global_step source contradicts another source: {detail}"
        )
    return next(iter(distinct_steps))


def finalize_resumable_rl_checkpoint(
    checkpoint: Path,
    *,
    global_step: int | None = None,
    visual_memory: Mapping[str, Any] | None = None,
    visual_memory_history_resolution: Mapping[str, Any] | None = None,
    policy_inputs_sha256: str | None = None,
) -> dict[str, torch.Tensor]:
    """Validate controllable raw actor artifacts and write neutral provenance."""
    step = resolve_rl_global_step(checkpoint, global_step)
    weights_path = resolve_full_weights(checkpoint)
    wrapper_state = _load_wrapper_state(weights_path)
    extract_policy_model_state_dict(wrapper_state)

    root = _resumable_checkpoint_root(weights_path)
    prior_provenance_path = root / _RESUMABLE_CHECKPOINT_FILENAME
    prior_provenance = (
        _load_json_object(prior_provenance_path)
        if prior_provenance_path.is_file()
        else {}
    )
    provenance = {
        "schema": "resumable_rl_checkpoint",
        "version": 1,
        "source_format": "rlinf_actor",
        "global_step": step,
        "policy_wrapper": "policy_model",
    }
    if policy_inputs_sha256 is None:
        _, policy_inputs_sha256 = _actor_policy_inputs(root, prior_provenance, required=False)
    if policy_inputs_sha256 is not None:
        provenance.update(version=2, policy_inputs_sha256=policy_inputs_sha256)
    if visual_memory is not None and visual_memory.get("history") is not None:
        provenance["visual_memory"] = dict(visual_memory)
    elif isinstance(prior_provenance.get("visual_memory"), Mapping):
        provenance["visual_memory"] = dict(prior_provenance["visual_memory"])
    if visual_memory_history_resolution is not None:
        provenance["visual_memory_history_resolution"] = dict(visual_memory_history_resolution)
    elif isinstance(prior_provenance.get("visual_memory_history_resolution"), Mapping):
        provenance["visual_memory_history_resolution"] = dict(
            prior_provenance["visual_memory_history_resolution"]
        )
    _write_json_atomic(root / _RESUMABLE_CHECKPOINT_FILENAME, provenance)
    assert_brand_neutral_checkpoint_directory(root)
    return wrapper_state


def export_policy_checkpoint(
    *,
    base_model: str,
    checkpoint: Path,
    output_dir: Path,
    global_step: int | None = None,
    finalize_source: bool = False,
    torch_dtype: Any = None,
    visual_memory_history_override: Mapping[str, Any] | None = None,
    require_policy_inputs: bool = False,
) -> Path:
    """Export a full RLinf actor checkpoint for standard policy inference."""
    step = resolve_rl_global_step(checkpoint, global_step)
    base = Path(base_model).expanduser().resolve()
    base_manifest, sidecars = _load_local_base_contract(base)
    if isinstance(visual_memory_history_override, Mapping) and not isinstance(
        visual_memory_history_override, dict
    ):
        from omegaconf import OmegaConf

        if OmegaConf.is_config(visual_memory_history_override):
            visual_memory_history_override = OmegaConf.to_container(
                visual_memory_history_override,
                resolve=True,
            )
    weights_path = resolve_full_weights(checkpoint)
    source_provenance_path = _resumable_checkpoint_root(weights_path) / _RESUMABLE_CHECKPOINT_FILENAME
    source_provenance = (
        _load_json_object(source_provenance_path)
        if source_provenance_path.is_file()
        else {}
    )
    inputs, inputs_digest = _actor_policy_inputs(
        source_provenance_path.parent, source_provenance, required=require_policy_inputs,
    )
    source_visual_memory = source_provenance.get("visual_memory")
    if visual_memory_history_override is None and isinstance(source_visual_memory, Mapping):
        source_resolution = source_provenance.get("visual_memory_history_resolution")
        prior_override = source_resolution.get("history_override") if isinstance(source_resolution, Mapping) else None
        if isinstance(prior_override, Mapping) and prior_override:
            visual_memory_history_override = dict(prior_override)
        else:
            source_history = source_visual_memory.get("history")
            if isinstance(source_history, Mapping):
                visual_memory_history_override = dict(source_history)
    visual_memory_diagnostics: dict[str, Any] = {}
    visual_memory_config = resolve_visual_memory_config(
        base,
        history_override=visual_memory_history_override,
        diagnostics=visual_memory_diagnostics,
        use_environment=bool(finalize_source and not isinstance(source_visual_memory, Mapping)),
    )
    if isinstance(source_visual_memory, Mapping) and source_visual_memory.get("history") is not None:
        source_history = source_visual_memory["history"]
        if source_visual_memory.get("type") != visual_memory_config.get("type"):
            raise ValueError("RL actor provenance visual_memory.type differs from export history contract")
        if visual_memory_config.get("history") != source_history:
            raise ValueError("RL actor provenance visual_memory.history differs from export history contract")

    if finalize_source:
        wrapper_state = finalize_resumable_rl_checkpoint(
            checkpoint,
            global_step=step,
            visual_memory=visual_memory_config,
            visual_memory_history_resolution=visual_memory_diagnostics,
            policy_inputs_sha256=inputs_digest,
        )
    else:
        wrapper_state = _load_wrapper_state(resolve_full_weights(checkpoint))
    model_state = extract_policy_model_state_dict(wrapper_state)

    output = Path(output_dir).expanduser().resolve()
    assert_brand_neutral_checkpoint_payload(
        output.name,
        artifact_name="policy export directory name",
    )
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"policy export path already exists: {output}")
    staging = output.with_name(f".{output.name}.exporting-{os.getpid()}")
    if staging.exists() or staging.is_symlink():
        raise FileExistsError(f"policy export staging path already exists: {staging}")
    staging.mkdir(parents=True)

    try:
        model = load_enactive_model(
            str(base),
            model_type=str(base_manifest["model_family"]),
            torch_dtype=torch_dtype,
        )
        processor = AutoProcessor.from_pretrained(
            str(base),
            trust_remote_code=False,
            fix_mistral_regex=True,
        )
        if inputs is not None:
            attach_policy_lora(model, inputs["peft_config"])
            prompt = _materialize_prompt(staging, inputs)
            model.config.prompt_path = str(prompt)
            sidecars[VLA_METADATA_FILENAME] = inputs["metadata"]
            if inputs["normalization"] is None:
                sidecars.pop(NORMALIZATION_FILENAME, None)
            else:
                sidecars[NORMALIZATION_FILENAME] = inputs["normalization"]
            if inputs["history_action_tokenizer"] is not None:
                sidecars[_ACTION_TOKENIZER_CONFIG_FILENAME] = inputs["history_action_tokenizer"]
            tokenizer_config = sidecars.get(_ACTION_TOKENIZER_CONFIG_FILENAME, {})
            for field in ("prompt_path", "prompt_recipe"):
                if field in tokenizer_config:
                    tokenizer_config[field] = prompt.name
        else:
            logging.getLogger(__name__).warning(
                "Raw actor has no recorded policy inputs. Export uses the base checkpoint's prompt and "
                "normalization; training overrides cannot be recovered."
            )
        for name, payload in sidecars.items():
            _write_json_atomic(staging / name, payload)
        if inputs is not None and inputs["history_action_tokenizer"] is not None:
            prepare_policy_action_tokenizer(model, processor, staging / _ACTION_TOKENIZER_CONFIG_FILENAME)
        if visual_memory_config is not None:
            set_visual_memory_config = getattr(model, "set_visual_memory_config", None)
            if callable(set_visual_memory_config):
                set_visual_memory_config(visual_memory_config)
            elif hasattr(model, "config"):
                model.config.visual_memory = visual_memory_config
        model_state = _restore_base_flow_stats(model, model_state)
        model.load_state_dict(model_state, strict=True)
        with skip_deepspeed_unwrap_for_plain_model():
            model.save_pretrained(str(staging), safe_serialization=True)
        processor.save_pretrained(str(staging))

        export_provenance = {
            "schema": "portable_policy_export",
            "version": 1,
            "source_format": "rlinf_actor",
            "global_step": step,
            "visual_memory_history_resolution": visual_memory_diagnostics,
            "policy_inputs_source": "recorded_actor" if inputs is not None else "unverified_base",
        }
        if inputs is not None:
            export_provenance.update(
                policy_inputs_sha256=inputs_digest,
                action_norm_mode=inputs["action_norm_mode"],
                navigation_normalization_task=inputs["navigation_normalization_task"],
            )
        _write_json_atomic(staging / _POLICY_EXPORT_FILENAME, export_provenance)

        manifest = _rebuild_export_manifest(
            base_manifest,
            global_step=step,
            visual_memory=(
                visual_memory_config
                if visual_memory_config is not None and visual_memory_config.get("history") is not None
                else None
            ),
        )
        if inputs is not None:
            manifest["prompt_resource_file"] = PROMPT_RESOURCE_FILENAME
            manifest["runtime"]["reduce_action_horizon_stats"] = inputs["reduce_action_horizon_stats"]
            if NORMALIZATION_FILENAME in sidecars:
                manifest["normalization_file"] = NORMALIZATION_FILENAME
            else:
                manifest.pop("normalization_file", None)
        config_payload = _load_json_object(staging / "config.json")
        validate_checkpoint_manifest(
            manifest,
            config_payload=config_payload,
            checkpoint_dir=staging,
        )
        # The manifest is the final checkpoint write and therefore acts as the
        # completion record for the staged directory.
        _write_json_atomic(staging / CHECKPOINT_MANIFEST_FILENAME, manifest)
        finalize_policy_checkpoint(staging, purpose="load")
        publish_path_no_replace(staging, output)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return output


def _validate_wrapper_state_dict_keys(wrapper_state: Mapping[str, Any]) -> None:
    if not isinstance(wrapper_state, Mapping):
        raise ValueError(
            "RLinf full_weights.pt must contain a state_dict mapping, got "
            f"{type(wrapper_state).__name__}"
        )
    if not all(isinstance(key, str) for key in wrapper_state):
        raise ValueError("RLinf state_dict keys must all be strings")
    assert_brand_neutral_checkpoint_payload(
        sorted(wrapper_state),
        artifact_name="RL wrapper state_dict keys",
    )


def _load_wrapper_state(weights_path: Path) -> dict[str, torch.Tensor]:
    wrapper_state = torch.load(weights_path, map_location="cpu", weights_only=True)
    _validate_wrapper_state_dict_keys(wrapper_state)
    return dict(wrapper_state)


def _resumable_checkpoint_root(weights_path: Path) -> Path:
    if weights_path.parent.name == "model_state_dict":
        return weights_path.parent.parent
    return weights_path.parent


def _load_local_base_contract(
    base: Path,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    if not base.is_dir():
        raise ValueError(f"base_model must be a local checkpoint directory: {base}")
    manifest_path = base / CHECKPOINT_MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(
            "RL policy export requires a checkpoint-local manifest; "
            f"missing {manifest_path}"
        )
    if not (base / "config.json").is_file():
        raise FileNotFoundError(f"RL base checkpoint is missing config.json: {base}")

    manifest = validate_policy_checkpoint_directory(base, purpose="load")
    declared_normalization = manifest.get("normalization_file") == NORMALIZATION_FILENAME
    actual_normalization = (base / NORMALIZATION_FILENAME).is_file()
    if declared_normalization != actual_normalization:
        raise ValueError(
            "base checkpoint normalization sidecar does not match its manifest declaration"
        )

    sidecar_names = [VLA_METADATA_FILENAME]
    if declared_normalization:
        sidecar_names.append(NORMALIZATION_FILENAME)
    action_config = base / _ACTION_TOKENIZER_CONFIG_FILENAME
    if action_config.is_file():
        sidecar_names.append(_ACTION_TOKENIZER_CONFIG_FILENAME)
    sidecars = {name: _load_json_object(base / name) for name in sidecar_names}
    for name, payload in sidecars.items():
        assert_brand_neutral_checkpoint_payload(payload, artifact_name=name)
    return manifest, sidecars


def _rebuild_export_manifest(
    base_manifest: Mapping[str, Any],
    *,
    global_step: int,
    visual_memory: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    manifest = {
        "schema": base_manifest["schema"],
        "version": base_manifest["version"],
        "model_family": base_manifest["model_family"],
        "metadata_file": VLA_METADATA_FILENAME,
        "runtime": {
            **dict(base_manifest["runtime"]),
            "artifact_stage": "reinforcement_learning",
        },
        "global_step": global_step,
        "provenance": {
            "stage": "reinforcement_learning",
            "source_format": "rlinf_actor",
        },
    }
    if visual_memory is not None:
        # The actor retains the resolved model history as its single temporal contract.
        manifest["runtime"].pop("understander_memory_size", None)
        manifest["runtime"]["visual_memory"] = dict(visual_memory)
    if base_manifest.get("normalization_file") == NORMALIZATION_FILENAME:
        manifest["normalization_file"] = NORMALIZATION_FILENAME
    assert_brand_neutral_checkpoint_payload(
        manifest,
        artifact_name=CHECKPOINT_MANIFEST_FILENAME,
    )
    return manifest


def _load_json_object(path: Path) -> dict[str, Any]:
    from enactive.core.common.json_utils import load_json_object

    return load_json_object(path, artifact_name="checkpoint JSON artifact")


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    assert_brand_neutral_checkpoint_payload(payload, artifact_name=path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(dict(payload), ensure_ascii=True, indent=2) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


__all__ = [
    "export_policy_checkpoint",
    "extract_policy_model_state_dict",
    "finalize_resumable_rl_checkpoint",
    "resolve_full_weights",
    "resolve_rl_global_step",
]
