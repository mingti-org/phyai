#!/usr/bin/env python3
"""Import an OpenDM DM0.5 checkpoint into Enactive's Pi checkpoint contract.

The OpenDM checkpoint is a composite Gemma3 VLM plus action expert. Enactive
keeps the same Pi-like information route, but owns the final policy family and
checkpoint ABI. This tool performs the one-time namespace conversion:

    OpenDM ``model.vlm``       -> Enactive ``understander``
    OpenDM ``model.action_expert`` -> layerwise action-flow generator

The output is a normal, self-contained layerwise action-flow initialization checkpoint. It does not
import OpenDM at runtime and it never writes ``model_type=dm05``.
"""

from __future__ import annotations

import argparse
import gc
import json
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import Gemma3Config

from enactive.core.checkpoint.export import begin_policy_export, write_policy_export_contract
from enactive.core.checkpoint.schema import assert_brand_neutral_checkpoint_payload, finalize_policy_checkpoint
from enactive.modeling.components.vlm.gemma3 import Gemma3Backend, normalize_gemma3_config_dict
from enactive.modeling.models.common.flow_matching_config import (
    FLOW_MATCHING_PADDING_MODE_VALID_ONLY,
)
from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
from enactive.modeling.models.layerwise.model import LayerwiseModel
from enactive.modeling.ops.config import normalize_operator_selection
from enactive.modeling.ops.arithmetic_spec import GELU_FLAX_TANH_EAGER, GLU_PRODUCT_EAGER
from enactive.modeling.ops.attention_spec import (
    HF_VISION_ATTENTION_BACKENDS,
    VISION_ATTENTION_PROVIDER_AUTO,
)


SOURCE_MODEL_TYPE = "dm05"
CONVERSION_REPORT_FILENAME = "conversion_report.json"


def _resolve_root(path: str | Path) -> Path:
    root = Path(path).expanduser().resolve()
    if root.is_file():
        root = root.parent
    if not root.is_dir():
        raise FileNotFoundError(f"OpenDM checkpoint directory does not exist: {root}")
    return root


def _read_config(root: Path) -> dict:
    config_path = root / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"OpenDM checkpoint is missing config.json: {config_path}")
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read OpenDM config at {config_path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"OpenDM config must be a JSON object: {config_path}")
    if str(payload.get("model_type", "")).strip().lower() != SOURCE_MODEL_TYPE:
        raise ValueError(
            "This importer accepts only the external OpenDM composite checkpoint "
            f"marker {SOURCE_MODEL_TYPE!r}; got {payload.get('model_type')!r}."
        )
    return payload


def _nested_gemma3_config(source_config: dict) -> dict:
    value = source_config.get("vlm_config")
    if not isinstance(value, dict):
        raise ValueError("OpenDM checkpoint is missing its nested vlm_config object.")
    return value


def _validate_action_config_compatibility(source_config: dict, vlm_config: dict) -> dict:
    action_config = source_config.get("action_config")
    if not isinstance(action_config, dict):
        raise ValueError("OpenDM checkpoint is missing action_config; cannot map the action expert safely.")
    text_config = vlm_config.get("text_config")
    if not isinstance(text_config, dict):
        raise ValueError("OpenDM vlm_config is missing text_config.")

    fields = (
        "num_hidden_layers",
        "layer_types",
        "max_position_embeddings",
        "rope_parameters",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
    )
    mismatches = []
    for field in fields:
        action_value = action_config.get(field)
        language_value = text_config.get(field)
        if field == "head_dim":
            action_value = action_value or (
                int(action_config["hidden_size"]) // int(action_config["num_attention_heads"])
            )
            language_value = language_value or (
                int(text_config["hidden_size"]) // int(text_config["num_attention_heads"])
            )
        if action_value != language_value:
            mismatches.append(f"{field}: action={action_value!r}, language={language_value!r}")
    if mismatches:
        raise ValueError(
            "OpenDM action expert and Gemma3 language config are not layer-compatible: "
            + "; ".join(mismatches)
        )
    for field in ("hidden_size", "intermediate_size"):
        value = action_config.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(
                f"OpenDM action_config.{field} must be a positive integer, got {value!r}"
            )
    return action_config


def build_pi_import_config(
    *,
    source_config: dict,
    source_path: str,
    torch_dtype: torch.dtype,
    action_dim: int | None = None,
    action_horizon: int | None = None,
    processor_path: str | None = None,
    mot_attention: dict[str, str] | None = None,
    vision_attention: dict[str, str] | None = None,
) -> ActionFlowConfig:
    """Build the canonical Pi config while discarding the source family identity."""

    source_vlm_config = _nested_gemma3_config(source_config)
    action_config = _validate_action_config_compatibility(source_config, source_vlm_config)
    vlm_config = normalize_gemma3_config_dict(source_vlm_config)
    mot_attention = normalize_operator_selection(
        "mot_attention",
        mot_attention or {"numerics": "scaled_dot_product", "backend": "torch_sdpa"},
    )
    vision_attention = normalize_operator_selection(
        "vision_attention",
        vision_attention or VISION_ATTENTION_PROVIDER_AUTO,
    )
    vision_backend = HF_VISION_ATTENTION_BACKENDS.get(vision_attention)
    if vision_backend is None:
        raise ValueError(
            "OpenDM vision import accepts a provider-owned Hugging Face vision attention backend; "
            f"got {vision_attention.key!r}"
        )
    resolved_action_dim = int(
        source_config.get("action_dim", 32) if action_dim is None else action_dim
    )
    resolved_action_horizon = int(
        source_config.get("chunk_size", 50) if action_horizon is None else action_horizon
    )
    if resolved_action_dim <= 0 or resolved_action_horizon <= 0:
        raise ValueError(
            f"action_dim and action_horizon must be positive, got {resolved_action_dim}, {resolved_action_horizon}"
        )

    backend = Gemma3Backend()
    config_dict = backend.build_action_flow_config_dict(
        vlm_config=Gemma3Config.from_dict(vlm_config),
        vlm_path=processor_path or source_path,
        torch_dtype=torch_dtype,
        device="cpu",
        prompt_path="scripts/configs/prompts/cobot_joint_state_3view.py",
        action_dim=resolved_action_dim,
        action_horizon=resolved_action_horizon,
        # DM0.5 has no separate continuous state token; state, when present,
        # belongs to the understander prompt.
        state_input_mode="und",
        understander_state_prompt_dims=14,
        adarms_layout="split_per_norm",
        generator_attention_layout="match_understander",
        operators={
            "mot_attention": mot_attention,
            "vision_attention": vision_attention,
            "gelu": GELU_FLAX_TANH_EAGER,
            "glu": GLU_PRODUCT_EAGER,
        },
        # OpenDM's VLM runtime has independent text and vision attention
        # choices. Keep that distinction in the target HF nested config.
        vlm_attn_implementation={
            "": "eager",
            "text_config": "eager",
            "vision_config": vision_backend,
        },
        generator_hidden_size=int(action_config["hidden_size"]),
        generator_intermediate_size=int(action_config["intermediate_size"]),
    )
    config_dict["has_understander_weights"] = False
    config_dict["understander_backend"] = "gemma3"
    config_dict["vlm_config"]["backend"] = "gemma3"
    config_dict["vlm_config"]["processor_path"] = processor_path or source_path
    generator_cfg = config_dict["dit_config"]["generator_cfg"]
    generator_cfg["hidden_size"] = int(action_config["hidden_size"])
    generator_cfg["diffusion_model_cfg"]["output_dim"] = int(action_config["hidden_size"])
    generator_cfg["flow_matching_padding_mode"] = (
        FLOW_MATCHING_PADDING_MODE_VALID_ONLY
    )
    # Keep these values in the portable Pi config for auditability; the action
    # expert itself remains an import source, never a runtime dependency.
    config_dict["dit_config"]["generator_cfg"]["vlm_und_causal"] = True
    config = ActionFlowConfig(**config_dict)
    if (config.model_type != "layerwise" or config.generator_core != "action_flow"):
        raise AssertionError(f"DM05 import must publish model_type='layerwise' with generator_core='action_flow', got {config.model_type!r}")
    return config


def _source_shards(root: Path) -> dict[str, list[str]]:
    index_path = root / "model.safetensors.index.json"
    single_path = root / "model.safetensors"
    if index_path.is_file():
        try:
            payload = json.loads(index_path.read_text(encoding="utf-8"))
            weight_map = payload["weight_map"]
        except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError) as exc:
            raise ValueError(f"Invalid OpenDM safetensors index: {index_path}: {exc}") from exc
        if not isinstance(weight_map, dict):
            raise ValueError(f"OpenDM safetensors index has no object weight_map: {index_path}")
        shards: dict[str, list[str]] = defaultdict(list)
        for key, shard in weight_map.items():
            shards[str(shard)].append(str(key))
        return dict(shards)
    if single_path.is_file():
        return {single_path.name: []}
    raise FileNotFoundError(
        f"OpenDM checkpoint under {root} has no model.safetensors or model.safetensors.index.json"
    )


def map_source_key(source_key: str) -> str | None:
    """Map a source tensor namespace to a layerwise action-flow state_dict key."""

    if source_key.startswith("model.vlm."):
        return "understander." + source_key[len("model.vlm.") :]

    action_layer_prefix = "model.action_expert.layers."
    if source_key.startswith(action_layer_prefix):
        return "generator.flow_model.generator_model.layers." + source_key[len(action_layer_prefix) :]

    module_map = {
        "model.action_expert.input_time_modulators.": "generator.flow_model.adarms_input_proj.",
        "model.action_expert.mlp_time_modulators.": "generator.flow_model.adarms_post_proj.",
        "model.action_expert.final_time_modulator.": "generator.flow_model.adarms_final_proj.",
        "model.action_in_proj.": "generator.flow_model.action_in_proj.",
        "model.action_out_proj.": "generator.flow_model.action_out_proj.",
        "model.time_mlp_in.": "generator.flow_model.action_time_mlp_in.",
        "model.time_mlp_out.": "generator.flow_model.action_time_mlp_out.",
    }
    for source_prefix, target_prefix in module_map.items():
        if source_key.startswith(source_prefix):
            return target_prefix + source_key[len(source_prefix) :]
    return None


def load_mapped_source_weights(
    model: LayerwiseModel,
    source_root: Path,
    *,
    torch_dtype: torch.dtype,
) -> dict[str, int]:
    """Stream source shards directly into the already-shaped Pi modules."""

    model.to(dtype=torch_dtype, device="cpu")
    target_state = model.state_dict()
    target_keys = set(target_state)
    loaded_targets: set[str] = set()
    source_tensor_count = 0
    ignored_tensor_count = 0
    for shard_name, indexed_keys in _source_shards(source_root).items():
        shard_path = source_root / shard_name
        if not shard_path.is_file():
            raise FileNotFoundError(f"OpenDM checkpoint shard does not exist: {shard_path}")
        with safe_open(str(shard_path), framework="pt", device="cpu") as handle:
            source_keys = indexed_keys or list(handle.keys())
            for source_key in source_keys:
                source_tensor_count += 1
                target_key = map_source_key(source_key)
                if target_key is None or target_key not in target_keys:
                    ignored_tensor_count += 1
                    continue
                value = handle.get_tensor(source_key)
                expected = target_state[target_key]
                if tuple(value.shape) != tuple(expected.shape):
                    raise RuntimeError(
                        f"OpenDM tensor shape mismatch for {source_key!r} -> {target_key!r}: "
                        f"source={tuple(value.shape)}, target={tuple(expected.shape)}"
                    )
                with torch.no_grad():
                    expected.copy_(value.to(dtype=expected.dtype, device=expected.device))
                loaded_targets.add(target_key)

    # Transformers may serialize only one side of the tied Gemma embedding/lm
    # head. Re-tie after the streamed copy so both target names are valid.
    model.understander.tie_weights()
    required_prefixes = (
        "understander.model.language_model.",
        "understander.model.vision_tower.",
        "understander.model.multi_modal_projector.",
        "understander.lm_head.",
        "generator.flow_model.generator_model.layers.",
        "generator.flow_model.action_in_proj.",
        "generator.flow_model.action_out_proj.",
        "generator.flow_model.action_time_mlp_in.",
        "generator.flow_model.action_time_mlp_out.",
        "generator.flow_model.adarms_input_proj.",
        "generator.flow_model.adarms_post_proj.",
        "generator.flow_model.adarms_final_proj.",
    )
    required_targets = {
        key for key in target_keys if any(key.startswith(prefix) for prefix in required_prefixes)
    }
    tied_targets = {
        "understander.lm_head.weight",
        "understander.model.language_model.embed_tokens.weight",
    }
    if loaded_targets & tied_targets:
        required_targets -= tied_targets
    missing_targets = sorted(required_targets - loaded_targets)
    if missing_targets:
        raise RuntimeError(
            "OpenDM checkpoint did not provide a complete Pi-compatible tensor mapping: "
            f"missing={missing_targets[:20]}"
        )
    return {
        "source_tensor_count": source_tensor_count,
        "loaded_tensor_count": len(loaded_targets),
        "required_tensor_count": len(required_targets),
        "ignored_tensor_count": ignored_tensor_count,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert an external OpenDM DM0.5 composite checkpoint into a "
            "self-contained layerwise action-flow initialization checkpoint."
        )
    )
    parser.add_argument("--dm05-checkpoint", required=True, help="Local OpenDM checkpoint directory.")
    parser.add_argument("--output-dir", required=True, help="Output layerwise action-flow checkpoint directory.")
    parser.add_argument("--processor-path", default=None, help="Processor directory; defaults to the source checkpoint.")
    parser.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--action-dim", type=int, default=None, help="Override source action_dim.")
    parser.add_argument("--action-horizon", type=int, default=None, help="Override source chunk_size.")
    parser.add_argument(
        "--mot-attention",
        type=json.loads,
        default={"numerics": "scaled_dot_product", "backend": "torch_sdpa"},
        help='Pi action/suffix MoT operator as {"numerics": ..., "backend": ...}.',
    )
    parser.add_argument(
        "--vision-attention",
        type=json.loads,
        default=VISION_ATTENTION_PROVIDER_AUTO.to_dict(),
        help='Gemma3 vision operator as {"numerics": ..., "backend": ...}.',
    )
    parser.add_argument("--max-shard-size", default="5GB")
    return parser.parse_args()


def _resolve_dtype(name: str) -> torch.dtype:
    return {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }[name]


def main() -> int:
    args = parse_args()
    source_root = _resolve_root(args.dm05_checkpoint)
    output_root = Path(args.output_dir).expanduser().resolve()
    source_config = _read_config(source_root)
    dtype = _resolve_dtype(args.dtype)

    config = build_pi_import_config(
        source_config=source_config,
        source_path=str(source_root),
        torch_dtype=dtype,
        action_dim=args.action_dim,
        action_horizon=args.action_horizon,
        processor_path=args.processor_path,
        mot_attention=args.mot_attention,
        vision_attention=args.vision_attention,
    )
    model = LayerwiseModel(config)
    if model.understander_processor is None:
        raise RuntimeError(
            "Could not load a Gemma3 processor from the OpenDM checkpoint. "
            "Pass --processor-path pointing to its tokenizer/image processor files."
        )
    mapping = load_mapped_source_weights(model, source_root, torch_dtype=dtype)
    if (model.config.model_type != "layerwise" or model.config.generator_core != "action_flow"):
        raise AssertionError(f"Converted checkpoint must use model_type='layerwise' with generator_core='action_flow', got {model.config.model_type!r}")
    # Read the persisted operator contract through the canonical checkpoint
    # payload. The runtime config keeps derived implementation attributes for
    # model execution, while exported reports must use numerics/backend pairs.
    persisted_config = model.config.to_dict()

    report = {
        "source_format": "external_gemma3_vla_wrapper",
        "target_model_type": "layerwise",
        "generator_core": "action_flow",
        "target_understander_backend": "gemma3",
        "action_dim": int(model.config.dit_config["generator_cfg"]["action_dim"]),
        "action_horizon": int(model.config.action_horizon),
        "generator_hidden_size": int(
            model.config.dit_config["generator_cfg"]["generator_hidden_size"]
        ),
        "generator_intermediate_size": int(
            model.config.dit_config["generator_cfg"]["generator_intermediate_size"]
        ),
        "understander_state_prompt_dims": int(
            model.config.understander_state_prompt_dims
        ),
        "pi_composition": {
            "state_input_mode": model.config.dit_config["generator_cfg"]["state_input_mode"],
            "adarms_layout": model.config.dit_config["generator_cfg"]["adarms_layout"],
            "generator_attention_layout": model.config.generator_attention_layout,
            "operators": persisted_config.get("operators", {}),
            "vlm_attention_implementation": persisted_config["vlm_config"].get("attn_implementation"),
            "flow_matching_padding_mode": model.config.dit_config["generator_cfg"][
                "flow_matching_padding_mode"
            ],
        },
        "mapping": mapping,
        "notes": [
            "The external composite wrapper identity is consumed only by this offline importer.",
            "The target action path is the generic Pi-like prefix-KV/suffix-self-attention route.",
            "The target VLM keeps eager prefix text attention; its vision operator is reported separately and auto may resolve to FlashAttention2.",
            "OpenDM action-expert SDPA/Triton kernels are not claimed as Enactive MoT kernel parity.",
            "Source action-expert input/pre/final norm tensors replaced by Pi split adaRMS are intentionally ignored.",
            "Prompt, robot profile, and normalization parity must be established by the downstream Enactive run.",
        ],
    }
    assert_brand_neutral_checkpoint_payload(report, artifact_name=CONVERSION_REPORT_FILENAME)

    begin_policy_export(output_root)
    model.save_pretrained(str(output_root), safe_serialization=True, max_shard_size=args.max_shard_size)
    saved_config = json.loads((output_root / "config.json").read_text(encoding="utf-8"))
    saved_vlm_config = dict(saved_config["vlm_config"])
    saved_vlm_config["processor_path"] = str(output_root)
    saved_processor = Gemma3Backend().load_processor_from_config(saved_vlm_config)
    if saved_processor is None:
        raise RuntimeError("Converted checkpoint did not archive a loadable Gemma3 processor")
    (output_root / CONVERSION_REPORT_FILENAME).write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    write_policy_export_contract(
        output_root,
        artifact_stage="initialization",
        action_horizon=int(model.config.action_horizon),
        runtime={"online_policy_contract": "manipulation", "num_inference_steps": 10},
    )
    finalize_policy_checkpoint(output_root, purpose="load")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"saved_policy_checkpoint={output_root}")
    del model
    gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
