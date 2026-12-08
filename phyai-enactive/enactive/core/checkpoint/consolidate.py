# -*- coding: utf-8 -*-
"""Consolidate an FSDP `SHARDED_STATE_DICT` DCP checkpoint into a standard HF
directory that `eval_trained_data.py` / `LayerwiseModel.from_pretrained` can load.

The training entrypoint (`scripts/entrypoints/train/train_enactive.py`) builds the model
structure at runtime: it loads the init checkpoint, registers video_vit temporal
modules via `set_visual_memory_config`, and resizes token embeddings for the
action tokenizer. The raw `checkpoint-N/pytorch_model_fsdp_0/*.distcp` shards
have no `config.json`/`safetensors`, so they cannot be loaded directly.

This module rebuilds the *exact* training structure on CPU/float32, loads the
sharded weights into it with a single process via
`torch.distributed.checkpoint.load` (no process group needed), materializes the
manifest-declared parameter precision, then `save_pretrained`s a consolidated
HF directory. A strict `load_state_dict` plus explicit structure and dtype
checks guarantee the rebuilt model matches the checkpoint contract — if
anything diverges it errors out instead of emitting a silently-wrong model.

It does NOT import-and-mutate any training file; it only re-uses the same
library helpers train_enactive calls, plus the proven-safe arg dataclasses.
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
from pathlib import Path

import torch

from enactive.core.checkpoint.schema import (
    CHECKPOINT_MANIFEST_FILENAME,
    NORMALIZATION_FILENAME,
    VLA_METADATA_FILENAME,
    finalize_policy_checkpoint,
    load_checkpoint_manifest,
    publish_path_no_replace,
    validate_policy_checkpoint_directory,
    validate_policy_safetensors_layout,
)
from enactive.core.checkpoint.sidecars import save_vla_checkpoint_metadata
from enactive.core.config.precision import normalize_parameter_dtype, normalize_parameter_precision_overrides
from enactive.core.common.dtype import resolve_parameter_dtype

logger = logging.getLogger(__name__)

# A consolidated Pi policy must carry its complete runtime contract locally.
_REQUIRED_POLICY_SIDECARS = (
    VLA_METADATA_FILENAME,
    NORMALIZATION_FILENAME,
)
_OPTIONAL_POLICY_SIDECARS = ("action_tokenizer_config.json",)
_PROCESSOR_CONFIG_CANDIDATES = (
    "preprocessor_config.json",
    "processor_config.json",
)
_TOKENIZER_ASSET_CANDIDATES = (
    "tokenizer.json",
    "tokenizer.model",
    "spiece.model",
    "sentencepiece.bpe.model",
    "vocab.json",
)

def _parse_training_args(model_config: str, data_config: str, runtime_config: str):
    """Reuse train_enactive's exact arg parsing so model_args match training 1:1."""
    from transformers import HfArgumentParser

    from enactive.training.sft.cli_config import expand_yaml_config_args
    from enactive.training.sft.args import (
        CoTrainDataArguments,
        ModelArguments,
        TrainingRuntimeArguments,
    )

    # Rebuild with the same model and objective settings. Skip GPU validation
    # of execution-only TrainingArguments such as bf16 and distributed settings.
    argv = [
        "--model_config_path", str(model_config),
        "--train_runtime_config_path", str(runtime_config),
        "--vla_dataset_config_path", str(data_config),
    ]
    parser = HfArgumentParser((ModelArguments, CoTrainDataArguments, TrainingRuntimeArguments))
    model_args, data_args, runtime_args, _remaining = parser.parse_args_into_dataclasses(
        args=expand_yaml_config_args(argv),
        return_remaining_strings=True,
    )
    return model_args, data_args, runtime_args


def _build_model_and_processor(model_args, data_args, runtime_args, init_path: str | None):
    """Build the training-equivalent Pi model on CPU/float32.

    Order matters: visual-memory modules and action-token embeddings change the
    state_dict, so reuse trainer wiring before loading DCP weights.
    """
    from enactive.modeling.components.visual_memory import resolve_visual_memory_type
    from enactive.modeling.models.common.registry import resolve_enactive_model_class
    from enactive.core.prompt.config import load_prompt_adapter
    from enactive.core.prompt.context_mix import (
        context_mix_requires_future_tokens,
        context_mix_uses_only_none,
        parse_context_mix,
    )
    from enactive.training.sft.action_tokenizer_wiring import create_and_attach_action_tokenizer
    from enactive.training.sft.model_wiring import (
        apply_action_dataset_spec_to_args,
        configure_training_model,
        apply_model_action_contract,
        apply_shared_training_features,
        build_cognitive_map_config,
        build_generator_overrides,
        build_geometry_memory_config,
        build_visual_memory_config,
        load_enactive_checkpoint_model,
        normalize_adarms_layout_arg,
        resolve_action_dataset_spec,
        resolve_training_pose_injection,
        resolve_requested_action_dim,
        sync_prompt_image_slots,
        try_load_processor,
        validate_memory_feature_support,
    )

    torch_dtype = torch.float32  # consolidate + eval both run on CPU/float32

    sync_prompt_image_slots(data_args, logger=logger, is_main_process=True)
    requested_action_dim = resolve_requested_action_dim(model_args)
    action_spec = resolve_action_dataset_spec(data_args, model_action_dim=requested_action_dim)
    apply_action_dataset_spec_to_args(data_args, action_spec)
    normalize_adarms_layout_arg(model_args)

    visual_memory_config = build_visual_memory_config(model_args)
    from enactive.core.config.visual_memory import resolve_visual_history_num_frames
    geometry_memory_config = build_geometry_memory_config(model_args)
    cognitive_map_config = build_cognitive_map_config(model_args)
    generator_overrides = build_generator_overrides(
        model_args,
        runtime_args,
        action_dim=requested_action_dim,
        use_absolute_trajectory=action_spec.use_absolute_trajectory,
    )

    if not init_path:
        raise ValueError("Legacy FSDP reconstruction requires --init-path with a loadable policy checkpoint")
    from enactive.core.checkpoint.training_init import validate_training_init
    init_path = validate_training_init(init_path, {"model_type": model_args.model_type,
        "action_dim": requested_action_dim}, {"action_horizon": action_spec.action_horizon})
    resolved_model_type = model_args.model_type
    model_class = resolve_enactive_model_class(resolved_model_type)
    from enactive.modeling.models.common.model_catalog import model_execution_spec
    execution = model_execution_spec(resolved_model_type, model_args)
    if not execution.supports_legacy_fsdp_consolidation:
        raise ValueError(
            f"{model_class.__name__} does not support legacy FSDP reconstruction; "
            "use a finalized self-contained policy checkpoint"
        )

    logger.info("Loading Enactive init model from %s ...", init_path)
    model = load_enactive_checkpoint_model(
        init_path,
        model_type=resolved_model_type,
        torch_dtype=torch_dtype,
        model_args=model_args,
        action_horizon=action_spec.action_horizon,
    )
    processor = try_load_processor(
        init_path,
        logger=logger,
        is_main_process=True,
    )
    if processor is None:
        processor = getattr(model, "understander_processor", None)
    model.validate_training_action_dim(requested_action_dim)
    validate_memory_feature_support(
        model,
        visual_memory_config=visual_memory_config,
        geometry_memory_config=geometry_memory_config,
    )

    if processor is not None and hasattr(model, "prepare_understander_processor_for_visual_memory"):
        model.prepare_understander_processor_for_visual_memory(
            processor,
            visual_memory=visual_memory_config,
            num_frames=resolve_visual_history_num_frames(visual_memory_config, default=int(data_args.understander_memory_size)),
            logger=None,
        )

    resolved_inject_rel_pose_generator = resolve_training_pose_injection(model, model_args)
    context_mix = getattr(runtime_args, "context_mix", None)
    parsed_context_mix = parse_context_mix(context_mix or "")
    context_mix_needs_future_tokens = context_mix_requires_future_tokens(parsed_context_mix)
    prompt_adapter = load_prompt_adapter(data_args.prompt_path)
    context_mix_needs_action_tokenizer = bool(
        context_mix_needs_future_tokens
        or (
            prompt_adapter.uses_action_tokenizer
            and parsed_context_mix
            and not context_mix_uses_only_none(parsed_context_mix)
        )
    )
    configure_training_model(
        model,
        model_args,
        data_args,
        runtime_args,
        key_action_horizon=action_spec.key_action_horizon,
        visual_memory_config=visual_memory_config,
        geometry_memory_config=geometry_memory_config,
        cognitive_map_config=cognitive_map_config,
        resolved_inject_rel_pose_generator=resolved_inject_rel_pose_generator,
        runtime_context_mix=(
            context_mix
            if len(parsed_context_mix) == 1
            else ("none=1.0" if not parsed_context_mix else None)
        ),
        action_tokenizer_enabled=context_mix_needs_action_tokenizer,
        generator_overrides=generator_overrides,
    )
    apply_model_action_contract(model, model_args, data_args, action_spec)

    if context_mix_needs_action_tokenizer:
        create_and_attach_action_tokenizer(
            model=model,
            processor=processor,
            runtime_args=runtime_args,
            action_dim=requested_action_dim,
            action_horizon=action_spec.action_horizon,
            logger=logger,
            is_main_process=True,
            log_label="consolidate",
        )
    apply_shared_training_features(model, model_args, runtime_args, logger=logger, is_main_process=True)

    logger.info(
        "Built model: architecture=%s, visual_memory.type=%s, geometry_memory.type=%s, vocab=%d",
        type(model).__name__,
        resolve_visual_memory_type(visual_memory_config),
        geometry_memory_config["type"],
        len(processor.tokenizer) if processor is not None else 0,
    )
    model = model.float().cpu()
    model.eval()
    return model, processor


def _load_dcp_weights(model, dcp_dir: Path, via_torch_save: bool) -> tuple[int, list, list]:
    """Single-process load of a SHARDED_STATE_DICT DCP into a plain CPU model."""
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint import FileSystemReader

    import re

    reader = FileSystemReader(str(dcp_dir))
    meta = reader.read_metadata().state_dict_metadata
    meta_keys = set(meta.keys())
    model_sd = model.state_dict()
    model_keys = set(model_sd.keys())

    # FSDP saves the wrapped model under a top-level "model." namespace; detect it.
    checkpoint_key_base = ""
    if not (meta_keys & model_keys) and all(k.startswith("model.") for k in meta_keys):
        checkpoint_key_base = "model."
    norm_meta = {
        (k[len(checkpoint_key_base):] if checkpoint_key_base else k)
        for k in meta_keys
    }

    # The generator registers norm-stat buffers (action/traj/state min/max/...)
    # only after norm_stats are injected at train time. Their VALUES live in the
    # checkpoint, so we just register correctly-shaped placeholder buffers here
    # (from the checkpoint metadata) and let dcp.load fill them. Restricted to
    # norm-stat leaf buffers so a genuine structural mismatch still errors.
    _NORM_BUF = re.compile(r"\.(action|traj|state)_(min|max|q01|q99|mean|std)$")
    to_register = sorted(norm_meta - model_keys)
    for key in to_register:
        if not _NORM_BUF.search(key):
            continue
        md = meta[f"{checkpoint_key_base}{key}"]
        *mod_path, buf_name = key.split(".")
        submod = model
        for p in mod_path:
            submod = getattr(submod, p)
        submod.register_buffer(buf_name, torch.zeros(tuple(md.size), dtype=md.properties.dtype))

    model_sd = model.state_dict()
    model_keys = set(model_sd.keys())
    only_ckpt = sorted(norm_meta - model_keys)
    only_model = sorted(model_keys - norm_meta)
    if only_ckpt or only_model:
        raise RuntimeError(
            "Rebuilt model structure does not match checkpoint key set "
            f"(checkpoint_key_base={checkpoint_key_base!r}).\n"
            f"  checkpoint keys: {len(meta_keys)}, model keys: {len(model_keys)}\n"
            f"  in checkpoint only ({len(only_ckpt)}): {only_ckpt}\n"
            f"  in model only ({len(only_model)}): {only_model}"
        )

    if via_torch_save:
        import tempfile

        from torch.distributed.checkpoint.format_utils import dcp_to_torch_save

        tmp = Path(tempfile.mkdtemp()) / "consolidated.pth"
        dcp_to_torch_save(str(dcp_dir), str(tmp))
        raw = torch.load(str(tmp), map_location="cpu")
        if isinstance(raw, dict) and "model" in raw and isinstance(raw["model"], dict):
            raw = raw["model"]
        sd = {
            (k[len(checkpoint_key_base):] if checkpoint_key_base and k.startswith(checkpoint_key_base) else k): v
            for k, v in raw.items()
        }
        missing, unexpected = model.load_state_dict(sd, strict=True)
        shutil.rmtree(tmp.parent, ignore_errors=True)
    else:
        # Load into a checkpoint-key view of the live tensors so DCP keys match storage.
        target = {f"{checkpoint_key_base}{k}": v for k, v in model_sd.items()}
        dcp.load(state_dict=target, storage_reader=reader)
        sd = {
            (k[len(checkpoint_key_base):] if checkpoint_key_base else k): v
            for k, v in target.items()
        }
        missing, unexpected = model.load_state_dict(sd, strict=True)
    return len(meta_keys), list(missing), list(unexpected)


def _checkpoint_global_step(checkpoint_dir: Path) -> int:
    match = re.fullmatch(r"checkpoint-(\d+)", checkpoint_dir.name)
    if match is None:
        raise ValueError(
            "FSDP consolidate requires a checkpoint-N directory so global_step "
            f"is unambiguous, got {checkpoint_dir}"
        )
    return int(match.group(1))


def _load_source_policy_contract(checkpoint_dir: Path, *, global_step: int) -> dict:
    manifest = validate_policy_checkpoint_directory(
        checkpoint_dir,
        expected_global_step=global_step,
        require_trainer_state=True,
        purpose="resume",
    )
    if manifest.get("normalization_file") != NORMALIZATION_FILENAME:
        raise ValueError(
            "FSDP policy checkpoint manifest must declare checkpoint-local "
            f"{NORMALIZATION_FILENAME}"
        )
    for name in _REQUIRED_POLICY_SIDECARS:
        source = checkpoint_dir / name
        if not source.is_file():
            raise FileNotFoundError(
                f"FSDP policy checkpoint is missing required local sidecar: {source}"
            )
    runtime = {**manifest["runtime"], "artifact_stage": "converted_policy"}
    return {**manifest, "runtime": runtime, "global_step": global_step}


def _validate_rebuilt_shape_invariant_contract(checkpoint_dir: Path, model) -> None:
    """Reject a reconstruction whose model-owned shape-invariant contract differs."""

    config_path = checkpoint_dir / "config.json"
    try:
        checkpoint_config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"Cannot validate source model contract at {config_path}"
        ) from exc
    if not isinstance(checkpoint_config, dict):
        raise ValueError(f"Checkpoint config must be a JSON object: {config_path}")
    contract_hook = getattr(model, "shape_invariant_checkpoint_contract", None)
    if not callable(contract_hook):
        return
    checkpoint_contract = contract_hook(checkpoint_config)
    rebuilt_contract = contract_hook()
    if checkpoint_contract != rebuilt_contract:
        raise ValueError(
            "Checkpoint/rebuilt shape-invariant model contract mismatch: "
            f"checkpoint={checkpoint_contract!r}, rebuilt={rebuilt_contract!r}"
        )


def _apply_output_parameter_precision(model, manifest: dict) -> tuple[str, torch.dtype, dict]:
    from enactive.training.sft.precision import cast_parameter_state_dict

    runtime = manifest.get("runtime")
    if not isinstance(runtime, dict):
        raise ValueError("Checkpoint manifest requires a runtime mapping")
    parameter_precision = normalize_parameter_dtype(
        runtime.get("parameter_precision"),
        field="checkpoint_manifest.runtime.parameter_precision",
    )
    if parameter_precision is None:
        raise ValueError(
            "Checkpoint manifest requires runtime.parameter_precision for consolidation"
        )
    state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    cast_parameter_state_dict(
        model, state, parameter_precision=parameter_precision,
        parameter_precision_overrides=normalize_parameter_precision_overrides(runtime.get("parameter_precision_overrides")),
    )
    return parameter_precision, resolve_parameter_dtype(parameter_precision), state


def _save_policy_sidecars(checkpoint_dir: Path, output_dir: Path, manifest: dict) -> list[str]:
    """Publish source-owned resources through the shared manifest-last writer."""

    payloads = {
        name: json.loads((checkpoint_dir / name).read_text(encoding="utf-8"))
        for name in _REQUIRED_POLICY_SIDECARS
    }
    copied = list(_REQUIRED_POLICY_SIDECARS)
    for name in _OPTIONAL_POLICY_SIDECARS:
        source = checkpoint_dir / name
        if source.is_file():
            shutil.copy2(source, output_dir / name)
            copied.append(name)
    tokenizer_file = manifest["runtime"].get("policy_tokenizer_file")
    save_vla_checkpoint_metadata(
        output_dir,
        metadata_payload=payloads[VLA_METADATA_FILENAME],
        manifest_payload=manifest,
        normalization_payload=payloads[NORMALIZATION_FILENAME],
        policy_tokenizer_path=(checkpoint_dir / tokenizer_file if tokenizer_file is not None else None),
    )
    if tokenizer_file is not None:
        copied.append(tokenizer_file)
    copied.append(CHECKPOINT_MANIFEST_FILENAME)
    return copied


def _validate_safetensors_layout(output_dir: Path) -> None:
    opaque = sorted(
        path.name
        for pattern in ("pytorch_model*.bin", "*.pt", "*.pth")
        for path in output_dir.glob(pattern)
    )
    if opaque:
        raise ValueError(
            "Consolidated inference checkpoints must use safetensors only; "
            f"found opaque weight artifacts: {opaque}"
        )
    if not validate_policy_safetensors_layout(output_dir):
        raise ValueError(
            "Consolidated checkpoint must contain exactly model.safetensors or "
            "model.safetensors.index.json"
        )


def _validate_safetensors_export_state(
    output_dir: Path,
    *,
    state_dict: dict[str, torch.Tensor],
) -> None:
    from safetensors import safe_open

    mismatched: dict[str, str] = {}
    floating_tensor_count = 0
    for shard in sorted(output_dir.glob("model*.safetensors")):
        with safe_open(str(shard), framework="pt", device="cpu") as handle:
            for name in handle.keys():
                value = handle.get_tensor(name)
                floating_tensor_count += int(value.is_floating_point())
                expected = state_dict.get(name)
                if expected is None or value.dtype != expected.dtype or value.shape != expected.shape:
                    mismatched[name] = str(value.dtype)
    if floating_tensor_count == 0:
        raise ValueError(f"Consolidated safetensors contain no floating tensors: {output_dir}")
    if mismatched:
        raise ValueError(
            "Consolidated safetensors do not match the exported parameter/buffer state: "
            f"mismatched={len(mismatched)}, examples={dict(list(mismatched.items())[:8])}"
        )


def _validate_processor_artifacts(output_dir: Path) -> None:
    tokenizer_config = output_dir / "tokenizer_config.json"
    if not tokenizer_config.is_file():
        raise FileNotFoundError(
            f"Consolidated checkpoint is missing tokenizer_config.json: {tokenizer_config}"
        )
    if not any((output_dir / name).is_file() for name in _TOKENIZER_ASSET_CANDIDATES):
        raise FileNotFoundError(
            "Consolidated checkpoint has no local tokenizer vocabulary/model artifact; "
            f"expected one of {_TOKENIZER_ASSET_CANDIDATES}"
        )
    if not any((output_dir / name).is_file() for name in _PROCESSOR_CONFIG_CANDIDATES):
        raise FileNotFoundError(
            "Consolidated checkpoint has no local processor config; "
            f"expected one of {_PROCESSOR_CONFIG_CANDIDATES}"
        )


def consolidate(
    checkpoint_dir: str,
    output_dir: str,
    *,
    model_config: str,
    data_config: str,
    runtime_config: str,
    init_path: str | None = None,
    via_torch_save: bool = False,
) -> dict:
    """Convert a DCP checkpoint into a self-contained inference checkpoint."""
    from enactive.core.checkpoint.saving import save_pretrained_safetensors as _save_pretrained_safetensors

    ckpt = Path(checkpoint_dir).expanduser().resolve()
    out = Path(output_dir).expanduser().resolve()
    global_step = _checkpoint_global_step(ckpt)
    dcp_dir = ckpt / "pytorch_model_fsdp_0"
    if not dcp_dir.is_dir():
        raise FileNotFoundError(f"Missing DCP model dir: {dcp_dir}")
    if not (dcp_dir / ".metadata").exists():
        raise FileNotFoundError(f"Missing DCP .metadata in {dcp_dir} (checkpoint incomplete on this node)")
    output_manifest = _load_source_policy_contract(ckpt, global_step=global_step)
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Consolidated checkpoint output already exists: {out}")

    model_args, data_args, runtime_args = _parse_training_args(model_config, data_config, runtime_config)
    from enactive.core.checkpoint.loading import resolve_checkpoint_prompt_resource

    checkpoint_prompt = resolve_checkpoint_prompt_resource(ckpt)
    if checkpoint_prompt is not None:
        data_args.prompt_path = checkpoint_prompt[0]
    model, processor = _build_model_and_processor(model_args, data_args, runtime_args, init_path)
    _validate_rebuilt_shape_invariant_contract(ckpt, model)
    num_keys, missing, unexpected = _load_dcp_weights(model, dcp_dir, via_torch_save)
    parameter_precision, parameter_dtype, export_state = _apply_output_parameter_precision(
        model,
        output_manifest,
    )

    staging = out.with_name(f".{out.name}.consolidating-{os.getpid()}")
    if staging.exists() or staging.is_symlink():
        raise FileExistsError(f"Consolidation staging path already exists: {staging}")
    staging.mkdir(parents=True)
    try:
        logger.info("Saving consolidated HF model to %s ...", staging)
        _save_pretrained_safetensors(
            model, export_state, staging, max_shard_size="5GB", parameter_dtype=parameter_dtype,
        )
        if processor is not None:
            processor.save_pretrained(str(staging))
        copied = _save_policy_sidecars(ckpt, staging, output_manifest)

        manifest_path = staging / CHECKPOINT_MANIFEST_FILENAME
        loaded_manifest = load_checkpoint_manifest(manifest_path)
        if loaded_manifest.get("global_step") != global_step:
            raise ValueError(
                "Consolidated checkpoint manifest lost its source global_step: "
                f"expected={global_step}, found={loaded_manifest.get('global_step')}"
            )
        if processor is not None:
            _validate_processor_artifacts(staging)
        _validate_safetensors_layout(staging)
        _validate_safetensors_export_state(staging, state_dict=export_state)
        finalize_policy_checkpoint(staging, purpose="load")
        publish_path_no_replace(staging, out)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    result = {
        "checkpoint": str(ckpt),
        "output": str(out),
        "global_step": global_step,
        "num_keys": num_keys,
        "missing": missing,
        "unexpected": unexpected,
        "parameter_precision": parameter_precision,
        "parameter_dtype": str(parameter_dtype),
        "sidecars_copied": copied,
        "ok": not missing and not unexpected,
    }
    return result
