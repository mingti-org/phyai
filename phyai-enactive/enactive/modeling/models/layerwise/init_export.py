"""Checkpoint-local initialization shared by layerwise generator cores."""
from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Callable

import torch
from transformers import AutoProcessor, AutoTokenizer

from enactive.core.checkpoint.export import begin_policy_export, write_policy_export_contract
from enactive.core.checkpoint.policy_loader import validate_loadable_policy_checkpoint
from enactive.core.checkpoint.schema import finalize_policy_checkpoint
from enactive.core.checkpoint.sidecars import _write_json
from enactive.modeling.components.generator_memory.config import normalize_generator_memory_config
from enactive.modeling.models.common.registry import load_enactive_model


def export_layerwise_source_init(
    *,
    source_checkpoint: str,
    output_dir: str,
    generator_core: str,
    generator_memory: dict | str | None = None,
    visual_memory: dict | None = None,
    inference_context_mix: str | None = None,
    prompt_path: str | None = None,
    online_policy_contract: str | None = None,
    policy_tokenizer_path: str | None = None,
    torch_dtype: torch.dtype = torch.bfloat16,
    max_shard_size: str = "5GB",
    device: str | None = None,
    verify: bool = False,
    config=None,
    prepare_model: Callable | None = None,
) -> str:
    """Install new memory while retaining a source policy's weights and sidecars.

    Core owners may prepare the strict load config and retarget supported runtime
    dimensions through prepare_model. This function owns the export lifecycle.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    output_path = Path(output_dir).expanduser()
    normalization_payload = action_tokenizer_payload = None
    source_path = Path(source_checkpoint).expanduser()
    if source_path.resolve() == output_path.resolve():
        raise ValueError("Initialization output_dir must differ from source_checkpoint")
    manifest = validate_loadable_policy_checkpoint(source_path)
    identity = json.loads((source_path / "config.json").read_text())
    if (manifest.get("model_family"), identity.get("generator_core")) != ("layerwise", generator_core):
        raise ValueError(f"Initialization requires a layerwise/{generator_core} source checkpoint")
    model = load_enactive_model(
        str(source_path), config=config, torch_dtype=torch_dtype,
    ).to(device=device)
    if prepare_model is not None:
        prepare_model(model)
    original_keys = set(model.state_dict())
    if generator_memory is not None:
        memory_config = normalize_generator_memory_config(generator_memory)
        current = normalize_generator_memory_config(model.config.generator_memory)
        if current["type"] != "none" and current != memory_config:
            raise ValueError("Source initialization must preserve existing generator_memory architecture")
        if current != memory_config:
            model.config = type(model.config).from_dict({
                **model.config.to_dict(), "generator_memory": memory_config,
            })
            model._configure_execution(model.config)
            model._execution.configure_generator_memory(model, memory_config)
            memory = model.generator_memory_module()
            prefix = next(name for name, module in model.named_modules() if module is memory)
            added = {f"{prefix}.{key}" for key in memory.state_dict()}
            target_keys = set(model.state_dict())
            if original_keys - target_keys or target_keys - original_keys != added:
                raise RuntimeError("Initialization changed parameters outside the requested generator memory")
    if prompt_path is not None:
        model.config.prompt_path = prompt_path
    history_requested = visual_memory is not None and "history" in visual_memory
    if visual_memory is not None:
        from enactive.core.config.visual_memory import VIDEO_VIT_MODEL_DEFAULTS, normalize_visual_memory_config

        current = normalize_visual_memory_config(model.config.visual_memory)
        selected = normalize_visual_memory_config({**current, **visual_memory})
        if any(
            selected[key] != current.get(key, VIDEO_VIT_MODEL_DEFAULTS.get(key))
            for key in visual_memory if key != "history"
        ):
            raise ValueError("Source initialization must preserve the trained visual-memory architecture")
        if history_requested:
            model.config.visual_memory = {**current, "history": selected["history"]}
    if inference_context_mix is not None:
        model.config.inference_context_mix = inference_context_mix
    runtime = deepcopy(manifest["runtime"])
    artifact_stage = "initialization" if runtime.pop("artifact_stage", None) == "initialization" else "converted_policy"
    runtime.pop("action_horizon", None)
    tokenizer_name = runtime.pop("policy_tokenizer_file", None)
    if policy_tokenizer_path is None and tokenizer_name:
        policy_tokenizer_path = str(source_path / tokenizer_name)
    metadata_payload = json.loads((source_path / manifest["metadata_file"]).read_text())
    if manifest.get("normalization_file"):
        normalization_payload = json.loads((source_path / manifest["normalization_file"]).read_text())
    tokenizer_config = source_path / "action_tokenizer_config.json"
    if tokenizer_config.is_file():
        action_tokenizer_payload = json.loads(tokenizer_config.read_text())
        if prompt_path is not None:
            action_tokenizer_payload["prompt_recipe"] = prompt_path
    if history_requested:
        from enactive.core.config.visual_memory import resolve_visual_history_num_frames

        runtime["visual_memory"] = deepcopy(model.config.visual_memory)
        runtime["understander_memory_size"] = resolve_visual_history_num_frames(model.config.visual_memory)
        if action_tokenizer_payload is not None:
            action_tokenizer_payload["understander_memory_size"] = runtime["understander_memory_size"]
    has_processor_config = any((source_path / name).is_file() for name in (
        "processor_config.json", "preprocessor_config.json",
    ))
    processor_loader = (
        AutoTokenizer if (source_path / "tokenizer_config.json").is_file() and not has_processor_config
        else AutoProcessor
    )
    processor = getattr(model, "understander_processor", None)
    if processor is None:
        processor = processor_loader.from_pretrained(str(source_path), trust_remote_code=False, fix_mistral_regex=True)

    action_horizon = int(model.config.action_horizon)
    runtime["online_policy_contract"] = online_policy_contract or runtime.get("online_policy_contract", "navigation")
    begin_policy_export(output_path)
    model.save_pretrained(str(output_path), max_shard_size=max_shard_size)
    processor.save_pretrained(str(output_path))
    destination = output_path / "action_tokenizer_config.json"
    if action_tokenizer_payload is None:
        destination.unlink(missing_ok=True)
    else:
        _write_json(destination, action_tokenizer_payload)
    write_policy_export_contract(
        output_path,
        artifact_stage=artifact_stage,
        action_horizon=action_horizon,
        runtime=runtime,
        metadata_payload=metadata_payload,
        normalization_payload=normalization_payload,
        policy_tokenizer_path=policy_tokenizer_path,
    )
    finalize_policy_checkpoint(output_path, purpose="load")
    if verify:
        load_enactive_model(str(output_path), torch_dtype=torch_dtype).to(device=device)
        processor_loader.from_pretrained(str(output_path), trust_remote_code=False, fix_mistral_regex=True)
    return str(output_path)
