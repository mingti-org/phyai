from __future__ import annotations

import logging
import os
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoProcessor

from enactive.modeling.models.conditioned.component_schema import finalize_conditioned_generator_component_checkpoint
from enactive.core.checkpoint.export import begin_policy_export, write_policy_export_contract
from enactive.core.checkpoint.schema import (
    finalize_policy_checkpoint,
)
from enactive.modeling.components.vlm import (
    build_understander_backend,
    infer_understander_backend_name_from_hf_config,
    infer_understander_backend_name_from_path,
    normalize_understander_backend_name,
)
from enactive.modeling.components.vlm.utils import temporary_prompt_path
from enactive.modeling.models.conditioned.config import (
    DEFAULT_NUM_LATENT_TOKENS,
    ConditionedConfig,
    conditioned_structure_overrides,
    merge_conditioned_structure,
    require_conditioned_structure_match,
    resolve_conditioned_bridge_config,
)
from enactive.modeling.models.conditioned.model import ConditionedModel
from enactive.modeling.models.conditioned.generator_model import ConditionedGeneratorForGoalConditioning
from enactive.modeling.models.conditioned.assembly import (
    CONDITIONED_ACTION_CORE_CROSS_ATTENTION_DIT,
    CONDITIONED_ACTION_CORE_JOINT_ATTENTION_DIT,
    CONDITIONED_CONDITION_PROJECTOR_IDENTITY,
    CONDITIONED_CONDITION_PROJECTOR_QFORMER,
    CONDITIONED_CONDITION_SOURCE_UNDERSTANDER_HIDDEN_STATES,
    ConditionedAssembly,
    resolve_conditioned_assembly,
)
from enactive.modeling.models.conditioned.generator_config import (
    ConditionedGeneratorConfig,
    build_cross_attention_dit_config,
    default_attention_heads,
    joint_attention_dit_defaults,
)

logger = logging.getLogger(__name__)
REPO_ROOT = Path(__file__).resolve().parents[4]


def _without_architectures(value):
    if isinstance(value, dict):
        return {
            key: _without_architectures(child)
            for key, child in value.items()
            if str(key).lower() != "architectures"
        }
    if isinstance(value, list):
        return [_without_architectures(item) for item in value]
    return value


def _assert_generator_matches_understander(
    generator_cfg,
    *,
    hidden_size: int,
    condition_projector: str,
    generator_path: str,
) -> None:
    """Only an identity projector requires equal VLM and condition widths.

    Generator structure comes from its component config and is strict-loaded
    unchanged. Q-Former and MLP project into that component's condition space.
    """
    condition_dim = int(generator_cfg.und_embedding_dim)
    if condition_projector == CONDITIONED_CONDITION_PROJECTOR_IDENTITY and condition_dim != hidden_size:
        raise ValueError(
            "conditioned_condition_projector='identity' requires matching source and action-core "
            f"condition dimensions: VLM hidden_size={hidden_size}, generator "
            f"und_embedding_dim={condition_dim} at {generator_path}. "
            "Use qformer or mlp to project between different dimensions."
        )


def _resolve_attention_dimensions(
    values: dict, requested: dict, *, width_key: str, heads_key: str, head_dim_key: str,
) -> None:
    if width_key in requested:
        width = int(values[width_key])
        if heads_key not in requested and head_dim_key not in requested:
            values[heads_key] = default_attention_heads(width, int(values[heads_key]))
        if head_dim_key not in requested:
            heads = int(values[heads_key])
            if heads <= 0 or width % heads:
                raise ValueError(f"{width_key} must be divisible by {heads_key}")
            values[head_dim_key] = width // heads
        elif heads_key not in requested:
            head_dim = int(values[head_dim_key])
            if head_dim <= 0 or width % head_dim:
                raise ValueError(f"{width_key} must be divisible by {head_dim_key}")
            values[heads_key] = width // head_dim
    else:
        values[width_key] = int(values[heads_key]) * int(values[head_dim_key])
    for key in (width_key, heads_key, head_dim_key):
        if int(values[key]) <= 0:
            raise ValueError(f"{key} must be positive")
    if int(values[width_key]) != int(values[heads_key]) * int(values[head_dim_key]):
        raise ValueError(f"{width_key} must equal {heads_key} * {head_dim_key}")


def _resolve_cross_attention_dimensions(dit_config: dict, requested: dict) -> None:
    generator = dit_config["generator_cfg"]
    explicit = requested.get("generator_cfg", {})
    diffusion = generator["diffusion_model_cfg"]
    explicit_diffusion = explicit.get("diffusion_model_cfg", {})
    shape = {"input_embedding_dim": generator["input_embedding_dim"], **diffusion}
    explicit_shape = {key: explicit[key] for key in ("input_embedding_dim",) if key in explicit}
    explicit_shape.update(explicit_diffusion)
    _resolve_attention_dimensions(
        shape, explicit_shape, width_key="input_embedding_dim",
        heads_key="num_attention_heads", head_dim_key="attention_head_dim",
    )
    generator["input_embedding_dim"] = shape["input_embedding_dim"]
    for key in ("num_attention_heads", "attention_head_dim"):
        diffusion[key] = shape[key]
    if "hidden_size" in explicit and "output_dim" not in explicit_diffusion:
        diffusion["output_dim"] = generator["hidden_size"]
    elif "output_dim" in explicit_diffusion and "hidden_size" not in explicit:
        generator["hidden_size"] = diffusion["output_dim"]
    if int(generator["hidden_size"]) != int(diffusion["output_dim"]):
        raise ValueError("dit_config.generator_cfg.hidden_size must equal diffusion_model_cfg.output_dim")
    if int(diffusion["cross_attention_dim"]) != int(generator["und_embedding_dim"]):
        raise ValueError("diffusion_model_cfg.cross_attention_dim must equal generator_cfg.und_embedding_dim")
    condition_attention = generator["vl_self_attention_cfg"]
    if generator["use_vlln"] and condition_attention is not None:
        condition_shape = {"und_embedding_dim": generator["und_embedding_dim"], **condition_attention}
        requested_shape = {
            "und_embedding_dim": generator["und_embedding_dim"],
            **(explicit.get("vl_self_attention_cfg") or {}),
        }
        _resolve_attention_dimensions(
            condition_shape, requested_shape,
            width_key="und_embedding_dim", heads_key="num_attention_heads", head_dim_key="attention_head_dim",
        )
        for key in ("num_attention_heads", "attention_head_dim"):
            condition_attention[key] = condition_shape[key]
    if "q_former_heads" not in requested:
        dit_config["q_former_heads"] = default_attention_heads(generator["input_embedding_dim"], dit_config["q_former_heads"])


def build_conditioned_config_dict(
    *,
    source_vlm_config,
    vlm_path: str,
    prompt_path: str | None,
    torch_dtype: torch.dtype,
    device: str,
    understander_backend: str = "auto",
    action_horizon: int = 32,
    conditioned_condition_layer_index: int = -1,
    conditioned_condition_visual_layer_index: int | None = None,
    assembly: ConditionedAssembly | None = None,
    generator_config: ConditionedGeneratorConfig | None = None,
    understander_torch_dtype: torch.dtype | None = None,
    generator_torch_dtype: torch.dtype | None = None,
    dit_config: dict | None = None,
    bridge_config: dict | None = None,
    num_latent_tokens: int | None = None,
    action_dim: int = 32,
    state_input_mode: str = "gen",
    understander_state_prompt_dims: int | None = None,
) -> dict:
    assembly = assembly or resolve_conditioned_assembly()
    backend_name = understander_backend
    if normalize_understander_backend_name(backend_name) == "auto":
        backend_name = infer_understander_backend_name_from_hf_config(source_vlm_config)
    backend = build_understander_backend(backend_name)
    hidden_size = backend.hidden_size_from_config(source_vlm_config)
    dtype_name = "bfloat16" if torch_dtype == torch.bfloat16 else str(torch_dtype).replace("torch.", "")
    generator_dtype_name = str(generator_torch_dtype or torch_dtype).removeprefix("torch.")

    with temporary_prompt_path(prompt_path):
        resolved_prompt_path = os.environ.get(
            "PROMPT_PATH",
            str(REPO_ROOT / "scripts/configs/prompts/nothink_directional_cm_2img.py"),
        )

    structure = conditioned_structure_overrides(dit_config, field="dit_config")
    if generator_config is None:
        condition_dim = int(structure.get("generator_cfg", {}).get("und_embedding_dim", hidden_size))
        defaults = build_cross_attention_dit_config(
            und_embedding_dim=condition_dim, model_dtype=generator_dtype_name,
            action_dim=action_dim, action_horizon=action_horizon,
        )
        dit_config = merge_conditioned_structure(defaults, structure)
        _resolve_cross_attention_dimensions(dit_config, structure)
    else:
        if generator_config.action_core != assembly.action_core:
            raise ValueError(
                "Generator component action_core does not match the requested assembly: "
                f"{generator_config.action_core!r} != {assembly.action_core!r}"
            )
        dit_config = generator_config.to_dict()
        # The component uses flow defaults internally; the full policy owns operator selections.
        dit_config["generator_cfg"].pop("operators", None)
        for key in ("action_core", "model_type", "action_horizon", "_name_or_path"):
            dit_config.pop(key, None)
        dit_config["generator_cfg"]["model_dtype"] = generator_dtype_name
        dit_config["generator_cfg"]["action_horizon"] = int(action_horizon)
        require_conditioned_structure_match(dit_config, structure, path="dit_config")

    result = {
        "dtype": dtype_name,
        "model_type": "conditioned",
        "inject_rel_pose_generator": assembly.default_relative_pose_input,
        "prompt_path": resolved_prompt_path,
        "understander_backend": backend.name,
        **assembly.to_config_dict(),
        "conditioned_condition_layer_index": int(conditioned_condition_layer_index),
        "conditioned_condition_visual_layer_index": conditioned_condition_visual_layer_index,
        "vlm_config": _without_architectures(
            backend.build_vlm_config_dict(
                vlm_config=source_vlm_config,
                vlm_path=vlm_path,
                torch_dtype=understander_torch_dtype or torch_dtype,
                device=device,
            )
        ),
        "bridge_config": resolve_conditioned_bridge_config(hidden_size, bridge_config),
        "dit_config": dit_config,
    }
    return _complete_conditioned_structure(
        result, num_latent_tokens=num_latent_tokens, action_dim=action_dim,
        action_horizon=action_horizon, state_input_mode=state_input_mode,
        understander_state_prompt_dims=understander_state_prompt_dims,
    )


def _complete_conditioned_structure(
    result: dict, *, num_latent_tokens: int | None, action_dim: int, action_horizon: int,
    state_input_mode: str, understander_state_prompt_dims: int | None,
) -> dict:
    result["num_latent_tokens"] = DEFAULT_NUM_LATENT_TOKENS if num_latent_tokens is None else int(num_latent_tokens)
    generator = result["dit_config"]["generator_cfg"]
    require_conditioned_structure_match(
        generator, {"action_dim": int(action_dim), "action_horizon": int(action_horizon)},
        path="dit_config.generator_cfg",
    )
    generator["state_input_mode"] = state_input_mode
    result["state_input_mode"] = state_input_mode
    if understander_state_prompt_dims is not None:
        result["understander_state_prompt_dims"] = int(understander_state_prompt_dims)
    return result


def build_joint_attention_conditioned_config_dict(
    *,
    source_vlm_config,
    vlm_path: str,
    prompt_path: str | None,
    understander_torch_dtype: torch.dtype,
    generator_torch_dtype: torch.dtype,
    device: str,
    understander_backend: str,
    action_dim: int,
    action_horizon: int,
    valid_action_dim: int | None = None,
    rtc_training_max_delay_steps: int = 0,
    conditioned_condition_layer_index: int = -1,
    conditioned_condition_visual_layer_index: int | None = None,
    policy_input: dict | None = None,
    assembly: ConditionedAssembly | None = None,
    dit_config: dict | None = None,
    bridge_config: dict | None = None,
    num_latent_tokens: int | None = None,
    state_input_mode: str = "gen",
    understander_state_prompt_dims: int | None = None,
) -> dict:
    assembly = assembly or resolve_conditioned_assembly(
        action_core=CONDITIONED_ACTION_CORE_JOINT_ATTENTION_DIT,
        condition_source=CONDITIONED_CONDITION_SOURCE_UNDERSTANDER_HIDDEN_STATES,
        condition_projector=CONDITIONED_CONDITION_PROJECTOR_IDENTITY,
    )
    backend = build_understander_backend(understander_backend)
    hidden_size = backend.hidden_size_from_config(source_vlm_config)
    generator_dtype_name = str(generator_torch_dtype).removeprefix("torch.")
    with temporary_prompt_path(prompt_path):
        resolved_prompt_path = os.environ.get(
            "PROMPT_PATH",
            str(REPO_ROOT / "scripts/configs/prompts/images_then_instruction.py"),
        )
    structure = conditioned_structure_overrides(dit_config, field="dit_config")
    defaults = joint_attention_dit_defaults(und_embedding_dim=hidden_size, action_dim=action_dim)
    defaults["generator_cfg"].update(
        action_dim=int(action_dim), valid_action_dim=int(valid_action_dim or action_dim),
        action_horizon=int(action_horizon), model_dtype=generator_dtype_name,
        training_noise_std=1.0, rtc_training_max_delay_steps=int(rtc_training_max_delay_steps),
    )
    dit_config = merge_conditioned_structure(defaults, structure)
    _resolve_attention_dimensions(
        dit_config["generator_cfg"], structure.get("generator_cfg", {}),
        width_key="joint_hidden_dim", heads_key="joint_num_attention_heads", head_dim_key="joint_attention_head_dim",
    )
    result = {
        "dtype": generator_dtype_name,
        "model_type": "conditioned",
        "inject_rel_pose_generator": assembly.default_relative_pose_input,
        "prompt_path": resolved_prompt_path,
        "understander_backend": backend.name,
        **assembly.to_config_dict(),
        "conditioned_condition_layer_index": int(conditioned_condition_layer_index),
        "conditioned_condition_visual_layer_index": conditioned_condition_visual_layer_index,
        "vlm_config": _without_architectures(
            backend.build_vlm_config_dict(
                vlm_config=source_vlm_config,
                vlm_path=vlm_path,
                torch_dtype=understander_torch_dtype,
                device=device,
            )
        ),
        "bridge_config": resolve_conditioned_bridge_config(hidden_size, bridge_config),
        "policy_input": dict(policy_input) if policy_input is not None else None,
        "dit_config": dit_config,
    }
    return _complete_conditioned_structure(
        result, num_latent_tokens=num_latent_tokens, action_dim=action_dim,
        action_horizon=action_horizon, state_input_mode=state_input_mode,
        understander_state_prompt_dims=understander_state_prompt_dims,
    )


def _action_tensor_file(path: str | os.PathLike) -> Path:
    source = Path(path).expanduser()
    if source.is_file():
        return source
    candidate = source / "action_header.safetensors"
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(
        f"joint_attention_dit source must be a safetensors file or a directory "
        f"containing action_header.safetensors: {source}"
    )


def export_conditioned_init(
    *,
    vlm_path: str,
    generator_path: str | None = None,
    output_dir: str,
    conditioned_action_core: str = CONDITIONED_ACTION_CORE_CROSS_ATTENTION_DIT,
    conditioned_condition_source: str = CONDITIONED_CONDITION_SOURCE_UNDERSTANDER_HIDDEN_STATES,
    conditioned_condition_projector: str = CONDITIONED_CONDITION_PROJECTOR_QFORMER,
    conditioned_condition_layer_index: int = -1,
    conditioned_condition_visual_layer_index: int | None = None,
    prompt_path: str | None = None,
    torch_dtype: torch.dtype = torch.bfloat16,
    device: str | None = None,
    understander_backend: str = "auto",
    action_horizon: int = 32,
    action_dim: int = 32,
    valid_action_dim: int | None = None,
    rtc_training_max_delay_steps: int = 0,
    policy_input: dict | None = None,
    metadata_payload: dict | None = None,
    normalization_payload: dict | None = None,
    understander_torch_dtype: torch.dtype | None = None,
    generator_torch_dtype: torch.dtype | None = None,
    online_policy_contract: str = "navigation",
    verify: bool = False,
    dit_config: dict | None = None,
    bridge_config: dict | None = None,
    num_latent_tokens: int | None = None,
    state_input_mode: str = "gen",
    understander_state_prompt_dims: int | None = None,
) -> str:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    output_path = Path(output_dir).expanduser()
    assembly = resolve_conditioned_assembly(
        action_core=conditioned_action_core,
        condition_source=conditioned_condition_source,
        condition_projector=conditioned_condition_projector,
    )
    understander_torch_dtype = understander_torch_dtype or torch_dtype
    generator_torch_dtype = generator_torch_dtype or torch_dtype
    backend_name = understander_backend
    if normalize_understander_backend_name(backend_name) == "auto":
        backend_name = infer_understander_backend_name_from_path(vlm_path)
    backend = build_understander_backend(backend_name)
    source_vlm_config = backend.load_config(vlm_path)
    generator_wrapper = None
    if generator_path and assembly.consumes_generator_images:
        finalize_conditioned_generator_component_checkpoint(generator_path)
        generator_wrapper = ConditionedGeneratorForGoalConditioning.from_pretrained(generator_path)
        _assert_generator_matches_understander(
            generator_wrapper.config.generator_cfg,
            hidden_size=backend.hidden_size_from_config(source_vlm_config),
            condition_projector=assembly.condition_projector,
            generator_path=generator_path,
        )
    config_kwargs = dict(
        source_vlm_config=source_vlm_config, vlm_path=vlm_path, prompt_path=prompt_path,
        understander_torch_dtype=understander_torch_dtype,
        generator_torch_dtype=generator_torch_dtype, device=device,
        understander_backend=backend.name, action_dim=action_dim,
        action_horizon=action_horizon, assembly=assembly,
        conditioned_condition_layer_index=conditioned_condition_layer_index,
        conditioned_condition_visual_layer_index=conditioned_condition_visual_layer_index,
        dit_config=dit_config, bridge_config=bridge_config, num_latent_tokens=num_latent_tokens,
        state_input_mode=state_input_mode,
        understander_state_prompt_dims=understander_state_prompt_dims,
    )
    if assembly.consumes_generator_images:
        config_dict = build_conditioned_config_dict(
            **config_kwargs, torch_dtype=torch_dtype,
            generator_config=generator_wrapper.config if generator_wrapper is not None else None,
        )
    else:
        config_dict = build_joint_attention_conditioned_config_dict(
            **config_kwargs, valid_action_dim=valid_action_dim,
            rtc_training_max_delay_steps=rtc_training_max_delay_steps, policy_input=policy_input,
        )
    model = ConditionedModel(ConditionedConfig(**config_dict))
    if generator_wrapper is not None:
        model.generator.load_state_dict(generator_wrapper.generator.state_dict(), strict=True)
    elif generator_path:
        action_state = load_file(str(_action_tensor_file(generator_path)), device="cpu")
        model.generator.flow_model.load_state_dict(action_state, strict=True)
    model.generator.to(dtype=generator_torch_dtype, device=device)

    vlm_model = backend.load_model(vlm_path, torch_dtype=understander_torch_dtype, device_map=device)
    if assembly.requires_latent_tokens:
        tokenizer = model.understander_processor.tokenizer
        vlm_model.resize_token_embeddings(len(tokenizer))
        new_ids = tokenizer.convert_tokens_to_ids(
            [f"<|traj_{i}|>" for i in range(model.config.num_latent_tokens)]
        )
        input_embeddings = vlm_model.get_input_embeddings()
        with torch.no_grad():
            for token_id in new_ids:
                input_embeddings.weight[token_id] = torch.normal(
                    mean=0.0,
                    std=0.02,
                    size=(input_embeddings.weight.shape[1],),
                    device=vlm_model.device,
                    dtype=vlm_model.dtype,
                )
    model.understander = vlm_model
    model.refresh_understander_binding()

    model = model.to(device=device)

    begin_policy_export(output_path)
    model.save_pretrained(str(output_path))
    if getattr(model, "understander_processor", None) is not None:
        model.understander_processor.save_pretrained(str(output_path))
    else:
        backend.processor_class().from_pretrained(vlm_path, trust_remote_code=True).save_pretrained(str(output_path))
    write_policy_export_contract(
        output_path,
        artifact_stage="converted_policy" if generator_path and not assembly.consumes_generator_images else "initialization",
        action_horizon=int(action_horizon),
        runtime={"online_policy_contract": online_policy_contract},
        metadata_payload=metadata_payload,
        normalization_payload=normalization_payload,
    )
    finalize_policy_checkpoint(output_path, purpose="load")

    if verify:
        ConditionedModel.from_pretrained(str(output_path), device_map="auto", torch_dtype=torch_dtype)
        AutoProcessor.from_pretrained(str(output_path), trust_remote_code=False, fix_mistral_regex=True)

    return str(output_path)
