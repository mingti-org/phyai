from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from transformers import AutoProcessor

from enactive.core.checkpoint.export import begin_policy_export, write_policy_export_contract
from enactive.core.checkpoint.schema import finalize_policy_checkpoint
from enactive.modeling.components.generator_memory.config import normalize_generator_memory_config
from enactive.modeling.models.common.flow_matching_loss import align_horizon_stats
from enactive.modeling.models.common.flow_matching_config import normalize_adarms_layout
from enactive.modeling.models.common.generator_attention import normalize_generator_attention_layout
from enactive.modeling.models.common.registry import build_enactive_model, load_enactive_model
from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
from enactive.modeling.models.layerwise.action_flow.representation import configure_representation_declarations
from enactive.modeling.ops.config import normalize_operators
from enactive.modeling.components.vlm import (
    build_understander_backend,
    infer_understander_backend_name_from_path,
    normalize_understander_backend_name,
)

logger = logging.getLogger(__name__)


def build_action_flow_config_dict(
    *,
    vlm_config,
    vlm_path: str,
    torch_dtype: torch.dtype,
    device: str,
    prompt_path: str | None = None,
    action_dim: int = 32,
    action_horizon: int = 32,
    state_input_mode: str = "gen",
    understander_state_prompt_dims: int = 4,
    adarms_layout: str = "split_per_norm",
    generator_attention_layout: str | None = None,
    operators: Mapping[str, Any] | None = None,
    vision_qkv_layout: str | None = None,
    flow_matching_loss_reduction: str | None = None,
    training_attention_execution: str | None = None,
    generator_hidden_size: int | None = None,
    generator_intermediate_size: int | None = None,
    understander_backend: str = "auto",
) -> dict:
    backend_name = understander_backend
    if normalize_understander_backend_name(backend_name) == "auto":
        backend_name = infer_understander_backend_name_from_path(vlm_path)
    backend = build_understander_backend(backend_name)
    attention_layout = normalize_generator_attention_layout(
        generator_attention_layout,
    )
    config = backend.build_action_flow_config_dict(
        vlm_config=vlm_config,
        vlm_path=vlm_path,
        torch_dtype=torch_dtype,
        device=device,
        prompt_path=prompt_path,
        action_dim=action_dim,
        action_horizon=action_horizon,
        state_input_mode=state_input_mode,
        understander_state_prompt_dims=understander_state_prompt_dims,
        adarms_layout=normalize_adarms_layout(adarms_layout),
        generator_attention_layout=attention_layout,
        operators=normalize_operators(operators),
        vision_qkv_layout=vision_qkv_layout,
        flow_matching_loss_reduction=flow_matching_loss_reduction,
        training_attention_execution=training_attention_execution,
        generator_hidden_size=generator_hidden_size,
        generator_intermediate_size=generator_intermediate_size,
    )
    config["model_type"] = "layerwise"
    config["generator_core"] = "action_flow"
    return config


def patch_vlm_model(
    export_model,
    *,
    vlm_path: str,
    torch_dtype: torch.dtype,
    device: str,
    understander_backend: str = "auto",
) -> None:
    backend_name = understander_backend
    if normalize_understander_backend_name(backend_name) == "auto":
        backend_name = infer_understander_backend_name_from_path(vlm_path)
    backend = build_understander_backend(backend_name)
    logger.info("Loading understander backend=%s weights from %s", backend.name, vlm_path)
    load_into_existing = getattr(backend, "load_weights_into_model", None)
    if callable(load_into_existing):
        vlm_model = load_into_existing(
            export_model.understander,
            vlm_path,
            torch_dtype=torch_dtype,
            device=device,
        )
    else:
        attention = export_model.config.vlm_config.get("attn_implementation")
        load_kwargs = {} if attention is None else {"attn_implementation": attention}
        vlm_model = backend.load_model(vlm_path, torch_dtype=torch_dtype, device_map=device, **load_kwargs)
    export_model.understander = vlm_model
    if hasattr(export_model, "generator"):
        export_model.understander_backend = backend
        export_model.config.understander_backend = backend.name
        if isinstance(export_model.config.vlm_config, dict):
            export_model.config.vlm_config["backend"] = backend.name
        export_model.refresh_understander_binding(refresh_generator=True)


def export_action_flow_init(
    *,
    vlm_path: str | None = None,
    source_checkpoint: str | None = None,
    rlt: dict | str | None = None,
    rlt_head: dict | str | None = None,
    generator_memory: dict | str | None = None,
    visual_memory: dict | None = None,
    inference_context_mix: str | None = None,
    understander_backend: str = "auto",
    output_dir: str,
    prompt_path: str | None = None,
    action_dim: int = 32,
    action_horizon: int | None = None,
    state_input_mode: str = "gen",
    understander_state_prompt_dims: int = 4,
    adarms_layout: str = "split_per_norm",
    generator_attention_layout: str | None = None,
    operators: Mapping[str, Any] | None = None,
    vision_qkv_layout: str | None = None,
    flow_matching_loss_reduction: str | None = None,
    training_attention_execution: str | None = None,
    online_policy_contract: str | None = None,
    policy_tokenizer_path: str | None = None,
    generator_hidden_size: int | None = None,
    generator_intermediate_size: int | None = None,
    fast_tokenizer_type: str | None = None,
    fast_num_bins: int = 1000,
    fast_bpe_dir: str | None = None,
    enable_summary: bool = False,
    torch_dtype: torch.dtype = torch.bfloat16,
    device: str | None = None,
    verify: bool = False,
) -> str:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    output_path = Path(output_dir).expanduser()
    if source_checkpoint and vlm_path:
        raise ValueError("Choose source_checkpoint or vlm_path as the initialization source")
    if source_checkpoint:
        from enactive.modeling.models.layerwise.init_export import export_layerwise_source_init
        from enactive.modeling.models.layerwise.model import LayerwiseModel

        load_config = ActionFlowConfig.from_pretrained(source_checkpoint)
        load_config.apply_operators_override(operators)
        load_config.apply_training_attention_override(training_attention_execution)
        load_config.apply_vision_qkv_layout_override(vision_qkv_layout)
        load_config.apply_flow_matching_loss_reduction_override(flow_matching_loss_reduction)
        load_config.validate_vision_attention_contract()
        for name, requested in (
            ("generator_hidden_size", generator_hidden_size),
            ("generator_intermediate_size", generator_intermediate_size),
        ):
            if requested is not None and requested != load_config.dit_config["generator_cfg"][name]:
                raise ValueError(f"Source initialization must preserve checkpoint-owned {name}")
        if generator_attention_layout is not None:
            layout = normalize_generator_attention_layout(generator_attention_layout)
            load_config.generator_attention_layout = layout
            load_config.dit_config["generator_cfg"]["generator_attention_layout"] = layout

        def prepare_model(model):
            configure_representation_declarations(model, rlt=rlt, rlt_head=rlt_head)
            if action_horizon is not None:
                LayerwiseModel.apply_training_action_horizon_contract(model.config, action_horizon=action_horizon)
                model.generator.config.generator_cfg.action_horizon = int(action_horizon)
                flow = model.generator.flow_model
                flow.config.action_horizon = int(action_horizon)
                for name in ("traj_min", "traj_max"):
                    flow._buffers[name] = align_horizon_stats(flow._buffers[name], int(action_horizon))

        return export_layerwise_source_init(
            source_checkpoint=source_checkpoint,
            output_dir=output_dir,
            generator_core="action_flow",
            generator_memory=generator_memory,
            visual_memory=visual_memory,
            inference_context_mix=inference_context_mix,
            prompt_path=prompt_path,
            online_policy_contract=online_policy_contract,
            policy_tokenizer_path=policy_tokenizer_path,
            torch_dtype=torch_dtype,
            device=device,
            verify=verify,
            config=load_config,
            prepare_model=prepare_model,
        )
    if not vlm_path:
        raise ValueError("vlm_path or source_checkpoint is required to export an action-flow initialization")
    backend_name = understander_backend
    if normalize_understander_backend_name(backend_name) == "auto":
        backend_name = infer_understander_backend_name_from_path(vlm_path)
    backend = build_understander_backend(backend_name)
    logger.info(
        "Exporting action-flow initialization: backend=%s vlm=%s output=%s", backend.name, vlm_path, output_path
    )
    enactive_config_dict = build_action_flow_config_dict(
        understander_backend=backend.name,
        vlm_config=backend.load_config(vlm_path),
        vlm_path=vlm_path,
        torch_dtype=torch_dtype,
        device=device,
        prompt_path=prompt_path,
        action_dim=action_dim,
        action_horizon=32 if action_horizon is None else action_horizon,
        state_input_mode=state_input_mode,
        understander_state_prompt_dims=understander_state_prompt_dims,
        adarms_layout=normalize_adarms_layout(adarms_layout),
        generator_attention_layout=normalize_generator_attention_layout(
            generator_attention_layout,
            default="full"
            if normalize_generator_memory_config(generator_memory)["type"] != "none"
            else "match_understander",
        ),
        operators=operators,
        vision_qkv_layout=vision_qkv_layout,
        flow_matching_loss_reduction=flow_matching_loss_reduction,
        training_attention_execution=training_attention_execution,
        generator_hidden_size=generator_hidden_size,
        generator_intermediate_size=generator_intermediate_size,
    )
    for key, value in (
        ("generator_memory", generator_memory),
        ("visual_memory", visual_memory),
        ("inference_context_mix", inference_context_mix),
    ):
        if value is not None:
            enactive_config_dict[key] = value
    config = ActionFlowConfig(**enactive_config_dict)
    config.validate_vision_attention_contract()
    model = build_enactive_model(config)
    patch_vlm_model(model, vlm_path=vlm_path, torch_dtype=torch_dtype, device=device, understander_backend=backend.name)
    configure_representation_declarations(model, rlt=rlt, rlt_head=rlt_head)
    model = model.to(dtype=torch_dtype, device=device)
    processor = getattr(model, "understander_processor", None)
    if processor is None:
        processor = backend.processor_class().from_pretrained(vlm_path, trust_remote_code=True)

    action_horizon = int(model.config.action_horizon)
    runtime = {"online_policy_contract": online_policy_contract or "navigation"}
    begin_policy_export(output_path)
    model.save_pretrained(str(output_path))
    if fast_tokenizer_type:
        from enactive.modeling.components.fast_tokenizer import create_action_tokenizer

        action_tokenizer = create_action_tokenizer(
            fast_tokenizer_type,
            num_bins=fast_num_bins,
            action_dim=action_dim,
            bpe_dir=fast_bpe_dir or None,
            K_hist=action_horizon,
            H_fut=action_horizon,
            with_summary=enable_summary,
        )
        num_added = action_tokenizer.add_tokens_to_tokenizer(processor.tokenizer)
        if num_added > 0:
            try:
                model.understander.resize_token_embeddings(len(processor.tokenizer), mean_resizing=False)
            except TypeError:
                model.understander.resize_token_embeddings(len(processor.tokenizer))
            model.save_pretrained(str(output_path))
            logger.info(
                "Added %d action tokens to pi init checkpoint tokenizer, vocab=%d",
                num_added,
                len(processor.tokenizer),
            )

    processor.save_pretrained(str(output_path))
    write_policy_export_contract(
        output_path,
        artifact_stage="initialization",
        action_horizon=action_horizon,
        runtime=runtime,
        policy_tokenizer_path=policy_tokenizer_path,
    )
    finalize_policy_checkpoint(output_path, purpose="load")

    if verify:
        load_enactive_model(str(output_path), device_map="auto", torch_dtype=torch_dtype)
        AutoProcessor.from_pretrained(str(output_path), trust_remote_code=False, fix_mistral_regex=True)

    return str(output_path)
