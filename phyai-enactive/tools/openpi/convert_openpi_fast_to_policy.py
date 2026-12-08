#!/usr/bin/env python3
"""Convert official Orbax pi0-FAST weights into a self-contained understander.

The scanned SigLIP/Gemma tensor layout follows Physical Intelligence's Apache-2.0
OpenPI implementation. This importer owns its transforms and uses the Orbax SDK;
it never imports an OpenPI source checkout or downloads model weights.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import json
from pathlib import Path
from typing import Any

from accelerate import init_empty_weights
import numpy as np
import sentencepiece as spm
import torch
from transformers import AutoProcessor, GemmaTokenizer, PaliGemmaConfig, PaliGemmaProcessor, SiglipImageProcessor

from enactive.core.checkpoint.export import begin_policy_export, write_policy_export_contract
from enactive.core.checkpoint.policy_normalization import PolicyNormalizer
from enactive.core.checkpoint.schema import finalize_policy_checkpoint
from enactive.modeling.components.fast_tokenizer import create_action_tokenizer, resolve_bpe_asset_directory
from enactive.modeling.models.common.policy_runtime import normalize_policy_input_contract
from enactive.modeling.models.understander.config import UnderstanderConfig
from enactive.modeling.models.understander.model import UnderstanderModel


CONVERSION_REPORT_FILENAME = "conversion_report.json"


def _flatten_params(tree: Mapping[str, Any], prefix: tuple[str, ...] = ()) -> dict[str, Any]:
    flattened = {}
    for key, value in tree.items():
        path = (*prefix, str(key))
        if isinstance(value, Mapping):
            flattened.update(_flatten_params(value, path))
        else:
            flattened["/".join(path)] = value
    return flattened


def normalize_source_params(params: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    """Accept the released tree and NNX checkpoints with a final ``value`` leaf."""
    flattened = _flatten_params(params)
    normalized = {}
    for key, value in flattened.items():
        key = key.removeprefix("params/")
        if key.endswith("/value"):
            key = key[:-6]
        if key in normalized:
            raise ValueError(f"Duplicate source parameter after canonicalizing its path: {key}")
        if isinstance(value, torch.Tensor):
            if not value.is_floating_point():
                raise ValueError(f"Source parameter {key!r} must be floating point, got {value.dtype}")
            tensor = value.detach().cpu().to(dtype=torch.float32)
        else:
            array = np.asarray(value)
            if array.dtype.kind != "f" and str(array.dtype) != "bfloat16":
                raise ValueError(f"Source parameter {key!r} must be floating point, got {array.dtype}")
            # BF16 -> FP32 is exact. In particular, FP32 source arrays never
            # pass through an upstream BF16 model construction.
            tensor = torch.from_numpy(np.asarray(array, dtype=np.float32))
        normalized[key] = tensor
    return normalized


def resolve_params_directory(checkpoint: str | Path) -> tuple[Path, Path]:
    root = Path(checkpoint).expanduser().resolve()
    params = root if (root / "_METADATA").is_file() else root / "params"
    for filename in ("_METADATA", "manifest.ocdbt"):
        if not (params / filename).is_file():
            raise FileNotFoundError(f"Incomplete local Orbax parameter checkpoint: {params / filename}")
    return params, root.parent if params == root else root


def load_orbax_params(params_directory: str | Path) -> dict[str, Any]:
    """Restore arrays onto CPU without source model code or accelerator sharding."""
    try:
        import jax
        import orbax.checkpoint as ocp
    except ImportError as exc:
        raise ImportError("Official FAST conversion requires the checkpoint-import dependency group") from exc

    with ocp.PyTreeCheckpointer() as checkpointer:
        metadata = checkpointer.metadata(str(params_directory))
        metadata = getattr(metadata, "item_metadata", metadata)
        if "params" not in metadata:
            raise ValueError("Official Orbax checkpoint must contain a params tree")
        item = {"params": metadata["params"]}
        restored = checkpointer.restore(
            str(params_directory),
            args=ocp.args.PyTreeRestore(
                item=item,
                restore_args=jax.tree.map(lambda _: ocp.ArrayRestoreArgs(restore_type=np.ndarray), item),
            ),
        )
    return restored["params"]


def paligemma_config_from_params(params: Mapping[str, torch.Tensor]) -> PaliGemmaConfig:
    """Infer dimensions from the source tensors, then validate every shape below."""
    try:
        vocabulary, width = params["PaliGemma/llm/embedder/input_embedding"].shape
        layers, heads, query_width, head_dim = params["PaliGemma/llm/layers/attn/q_einsum/w"].shape
        kv_layers, two, kv_heads, kv_width, kv_dim = params["PaliGemma/llm/layers/attn/kv_einsum/w"].shape
        ffn_layers, gates, ffn_width, ffn_dim = params["PaliGemma/llm/layers/mlp/gating_einsum"].shape
        patch_height, patch_width, channels, vision_width = params["PaliGemma/img/embedding/kernel"].shape
        vision_layers, attention_width, vision_heads, vision_head_dim = params[
            "PaliGemma/img/Transformer/encoderblock/MultiHeadDotProductAttention_0/query/kernel"
        ].shape
        mlp_layers, mlp_width, vision_ffn_dim = params[
            "PaliGemma/img/Transformer/encoderblock/MlpBlock_0/Dense_0/kernel"
        ].shape
        position_batch, image_tokens, position_width = params["PaliGemma/img/pos_embedding"].shape
    except (KeyError, ValueError) as exc:
        raise ValueError("Source checkpoint is missing the official scanned FAST parameter layout") from exc
    side = int(image_tokens**0.5)
    if not (
        layers == kv_layers == ffn_layers and width == query_width == kv_width == ffn_width
        and two == gates == 2 and kv_dim == head_dim and heads % kv_heads == 0
        and patch_height == patch_width and channels == 3 and position_batch == 1
        and side * side == image_tokens and vision_layers == mlp_layers
        and vision_width == attention_width == mlp_width == position_width == vision_heads * vision_head_dim
    ):
        raise ValueError("Source FAST tensor dimensions disagree across the scanned model")
    return PaliGemmaConfig(
        text_config={
            "vocab_size": vocabulary, "hidden_size": width, "intermediate_size": ffn_dim,
            "num_hidden_layers": layers, "num_attention_heads": heads, "num_key_value_heads": kv_heads,
            "head_dim": head_dim, "hidden_activation": "gelu_pytorch_tanh", "rms_norm_eps": 1e-6,
            "rope_theta": 10_000.0, "pad_token_id": 0, "bos_token_id": 2, "eos_token_id": 1,
        },
        vision_config={
            "hidden_size": vision_width, "intermediate_size": vision_ffn_dim,
            "num_hidden_layers": vision_layers, "num_attention_heads": vision_heads,
            "image_size": side * patch_height, "patch_size": patch_height,
            "hidden_act": "gelu_pytorch_tanh", "layer_norm_eps": 1e-6,
            "vision_use_head": False,
        },
        image_token_index=vocabulary, projection_dim=width, hidden_size=width,
        pad_token_id=0, bos_token_id=2, eos_token_id=1,
    )


def map_fast_params(
    params: Mapping[str, torch.Tensor], config: PaliGemmaConfig,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Map every scanned source leaf, rejecting missing, extra, or wrong shapes."""
    mapped: dict[str, torch.Tensor] = {}
    coverage: dict[str, list[str]] = {}
    source_shapes = {}
    prefix = "understander.model."
    vision = config.vision_config
    text = config.text_config
    vl, vw, vh = vision.num_hidden_layers, vision.hidden_size, vision.num_attention_heads
    ll, lw, lh, lkv, ld = (
        text.num_hidden_layers, text.hidden_size, text.num_attention_heads, text.num_key_value_heads, text.head_dim,
    )

    def take(key, shape):
        full_key = "PaliGemma/" + key
        if full_key not in params:
            raise ValueError(f"Missing source parameter: {full_key}")
        value = params[full_key]
        if tuple(value.shape) != tuple(shape):
            raise ValueError(f"Source shape mismatch for {full_key}: got {tuple(value.shape)}, expected {tuple(shape)}")
        coverage[full_key] = []
        source_shapes[full_key] = list(shape)
        return value

    def put(source, target, value):
        key = prefix + target
        if key in mapped:
            raise ValueError(f"Duplicate target parameter: {key}")
        mapped[key] = value.contiguous()
        coverage["PaliGemma/" + source].append(key)

    patch = vision.patch_size
    image_tokens = (vision.image_size // patch) ** 2
    key = "img/embedding/kernel"
    put(key, "vision_tower.vision_model.embeddings.patch_embedding.weight",
        take(key, (patch, patch, 3, vw)).permute(3, 2, 0, 1))
    for source, target, shape in (
        ("img/embedding/bias", "embeddings.patch_embedding.bias", (vw,)),
        ("img/pos_embedding", "embeddings.position_embedding.weight", (1, image_tokens, vw)),
        ("img/Transformer/encoder_norm/scale", "post_layernorm.weight", (vw,)),
        ("img/Transformer/encoder_norm/bias", "post_layernorm.bias", (vw,)),
    ):
        value = take(source, shape)
        put(source, "vision_tower.vision_model." + target, value.reshape(-1, vw) if len(shape) == 3 else value)
    for source, target, shape in (
        ("img/head/kernel", "multi_modal_projector.linear.weight", (vw, lw)),
        ("img/head/bias", "multi_modal_projector.linear.bias", (lw,)),
    ):
        value = take(source, shape)
        put(source, target, value.T if len(shape) == 2 else value)
    block = "img/Transformer/encoderblock/"
    for source_suffix, target_suffix, shape in (
        ("LayerNorm_0/scale", "layer_norm1.weight", (vw,)),
        ("LayerNorm_0/bias", "layer_norm1.bias", (vw,)),
        ("LayerNorm_1/scale", "layer_norm2.weight", (vw,)),
        ("LayerNorm_1/bias", "layer_norm2.bias", (vw,)),
        ("MlpBlock_0/Dense_0/kernel", "mlp.fc1.weight", (vw, vision.intermediate_size)),
        ("MlpBlock_0/Dense_0/bias", "mlp.fc1.bias", (vision.intermediate_size,)),
        ("MlpBlock_0/Dense_1/kernel", "mlp.fc2.weight", (vision.intermediate_size, vw)),
        ("MlpBlock_0/Dense_1/bias", "mlp.fc2.bias", (vw,)),
    ):
        source = block + source_suffix
        values = take(source, (vl, *shape))
        for index, value in enumerate(values):
            put(source, f"vision_tower.vision_model.encoder.layers.{index}.{target_suffix}",
                value.T if source_suffix.endswith("kernel") else value)
    for source_name, target_name in (("query", "q_proj"), ("key", "k_proj"), ("value", "v_proj"), ("out", "out_proj")):
        source = block + f"MultiHeadDotProductAttention_0/{source_name}/kernel"
        shape = (vh, vw // vh, vw) if source_name == "out" else (vw, vh, vw // vh)
        values = take(source, (vl, *shape))
        for index, value in enumerate(values):
            put(source, f"vision_tower.vision_model.encoder.layers.{index}.self_attn.{target_name}.weight",
                value.reshape(vw, vw).T)
        source = block + f"MultiHeadDotProductAttention_0/{source_name}/bias"
        shape = (vw,) if source_name == "out" else (vh, vw // vh)
        values = take(source, (vl, *shape))
        for index, value in enumerate(values):
            put(source, f"vision_tower.vision_model.encoder.layers.{index}.self_attn.{target_name}.bias", value.reshape(vw))
    source = "llm/embedder/input_embedding"
    embedding = take(source, (text.vocab_size, lw))
    put(source, "language_model.embed_tokens.weight", embedding)
    mapped["understander.lm_head.weight"] = mapped[prefix + "language_model.embed_tokens.weight"]
    coverage["PaliGemma/" + source].append("understander.lm_head.weight")
    source = "llm/final_norm/scale"
    put(source, "language_model.norm.weight", take(source, (lw,)))
    for source, suffix in (("llm/layers/pre_attention_norm/scale", "input_layernorm.weight"),
                           ("llm/layers/pre_ffw_norm/scale", "post_attention_layernorm.weight")):
        values = take(source, (ll, lw))
        for index, value in enumerate(values):
            put(source, f"language_model.layers.{index}.{suffix}", value)
    source = "llm/layers/attn/q_einsum/w"
    values = take(source, (ll, lh, lw, ld))
    for index, value in enumerate(values):
        put(source, f"language_model.layers.{index}.self_attn.q_proj.weight", value.permute(0, 2, 1).reshape(lh * ld, lw))
    source = "llm/layers/attn/kv_einsum/w"
    values = take(source, (ll, 2, lkv, lw, ld))
    for index, value in enumerate(values):
        for slot, suffix in enumerate(("k_proj", "v_proj")):
            put(source, f"language_model.layers.{index}.self_attn.{suffix}.weight",
                value[slot].permute(0, 2, 1).reshape(lkv * ld, lw))
    source = "llm/layers/attn/attn_vec_einsum/w"
    values = take(source, (ll, lh, ld, lw))
    for index, value in enumerate(values):
        put(source, f"language_model.layers.{index}.self_attn.o_proj.weight", value.permute(2, 0, 1).reshape(lw, lh * ld))
    source = "llm/layers/mlp/gating_einsum"
    values = take(source, (ll, 2, lw, text.intermediate_size))
    for index, value in enumerate(values):
        for slot, suffix in enumerate(("gate_proj", "up_proj")):
            put(source, f"language_model.layers.{index}.mlp.{suffix}.weight", value[slot].T)
    source = "llm/layers/mlp/linear"
    values = take(source, (ll, text.intermediate_size, lw))
    for index, value in enumerate(values):
        put(source, f"language_model.layers.{index}.mlp.down_proj.weight", value.T)
    extra = sorted(set(params) - set(coverage))
    if extra:
        raise ValueError(f"Unmapped official FAST source parameters: {extra}")
    return mapped, {"source_to_target": coverage, "source_shapes": source_shapes,
                    "source_leaf_count": len(params), "target_tensor_count": len(mapped), "unmapped_source_keys": []}


def build_fast_config(
    vlm_config: PaliGemmaConfig, *, processor_path: str, policy_tokenizer: Path,
    action_dim: int, action_horizon: int, dtype: str = "float32", action_token_max_length: int = 256,
    max_token_len: int = 250, policy_input: dict | None = None,
    vlm_overrides: dict | None = None,
) -> UnderstanderConfig:
    tokenizer = spm.SentencePieceProcessor(model_file=str(policy_tokenizer))
    vocabulary = tokenizer.vocab_size()
    if vocabulary != vlm_config.text_config.vocab_size or vocabulary < 2048 + 128:
        raise ValueError("Original SentencePiece vocabulary does not match the FAST checkpoint embeddings")
    if (tokenizer.pad_id(), tokenizer.bos_id(), tokenizer.eos_id()) != (0, 2, 1):
        raise ValueError("Official PaliGemma tokenizer requires pad=0, bos=2, eos=1")
    if max_token_len is not None and max_token_len <= 0:
        raise ValueError("max_token_len must be positive when provided")
    config = UnderstanderConfig(
        dtype=dtype, action_dim=action_dim, action_horizon=action_horizon,
        action_token_max_length=action_token_max_length, state_input_mode="und",
        understander_state_prompt_dims=(policy_input["model_state_dim"] if policy_input else 32),
        understander_backend="paligemma", policy_input=policy_input,
        prompt_path="scripts/configs/prompts/action_token_state_instruction.py",
        action_token_layout={
            "code_token_ids": [vocabulary - 1 - 128 - code for code in range(2048)],
            "prefix_token_ids": tokenizer.encode("Action: "),
            "suffix_token_ids": tokenizer.encode("|", add_eos=True),
            "prefix_is_condition": False,
        },
        vlm_config={
            "backend": "paligemma", "vl_config": vlm_config.to_dict(),
            "processor_path": processor_path, "dtype": dtype, "attn_implementation": "eager",
            "position_id_offset": -1, "cached_position_id_offset": 0,
            "separate_final_newline": False, "add_bos_token": True,
            **(vlm_overrides or {}),
        },
    )
    if max_token_len is not None:
        config.max_token_len = int(max_token_len)
    return config


def validate_image_processor(processor, config: PaliGemmaConfig) -> None:
    """Reject processor assets that would change the imported visual inputs."""
    image = processor.image_processor
    image_size = config.vision_config.image_size
    sequence_length = (image_size // config.vision_config.patch_size) ** 2
    if processor.image_seq_length != sequence_length or image.image_seq_length != sequence_length:
        raise ValueError("Processor image_seq_length must match the source vision patch count")
    if image.size.get("height") != image_size or image.size.get("width") != image_size:
        raise ValueError("Processor image size must match the source vision encoder")
    for field in ("image_mean", "image_std"):
        values = np.asarray(getattr(image, field, None), dtype=np.float64)
        if values.shape != (3,) or not np.all(values == 0.5):
            raise ValueError(f"Official FAST processor requires {field}=[0.5, 0.5, 0.5]")
    if not image.do_rescale or image.rescale_factor != 1.0 / 255.0:
        raise ValueError("Official FAST processor requires rescaling by 1/255")
    if not image.do_normalize:
        raise ValueError("Official FAST processor requires image normalization")


def convert_checkpoint(
    *, openpi_checkpoint: str | Path, output_dir: str | Path, policy_tokenizer: str | Path,
    action_dim: int, action_horizon: int, normalization_json: str | Path | None = None,
    asset_id: str | None = None, policy_input_json: str | Path | None = None,
    dtype: str = "float32", max_shard_size: str = "5GB", action_token_max_length: int = 256,
    max_token_len: int = 250, processor_path: str | Path | None = None,
) -> dict[str, Any]:
    params_dir, source_root = resolve_params_directory(openpi_checkpoint)
    output = Path(output_dir).expanduser().resolve()
    if output == source_root or source_root in output.parents:
        raise ValueError("Output must be separate from the official source checkpoint")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Refusing to overwrite a non-empty conversion output: {output}")
    tokenizer_path = Path(policy_tokenizer).expanduser().resolve()
    if not tokenizer_path.is_file():
        raise FileNotFoundError(tokenizer_path)
    if normalization_json is not None and asset_id is not None:
        raise ValueError("Select normalization_json or asset_id, not both")
    if asset_id is not None:
        asset_path = Path(asset_id)
        if asset_path.is_absolute() or ".." in asset_path.parts or not asset_path.parts:
            raise ValueError("asset_id must name a directory below checkpoint-local assets")
        normalization_json = source_root / "assets" / asset_path / "norm_stats.json"
    if (normalization_json is None) != (policy_input_json is None):
        raise ValueError("A deployable conversion requires normalization and policy_input together; omit both for initialization")
    policy_input, normalization = None, None
    if normalization_json is not None:
        raw_policy_input = json.loads(Path(policy_input_json).read_text(encoding="utf-8"))
        raw_policy_input.setdefault("image_resize_mode", "pad")
        policy_input = normalize_policy_input_contract(raw_policy_input)
        if policy_input["model_state_dim"] != policy_input["state_dim"]:
            raise ValueError("Official FAST state prompts do not pad state: model_state_dim must equal state_dim")
        if policy_input["image_resize_mode"] != "pad" or policy_input["image_center_crop_hw"] is not None:
            raise ValueError("Official FAST image preprocessing requires padding resize without center cropping")
        payload = json.loads(Path(normalization_json).read_text(encoding="utf-8"))
        normalization = payload.get("norm_stats", payload)
        normalization = {"state": dict(normalization["state"]),
                         "actions": dict(normalization.get("actions", normalization.get("action")))}
        for name, width in (("state", policy_input["state_dim"]), ("actions", policy_input["valid_action_dim"])):
            existing = normalization[name].get("valid_dim")
            if existing is not None and existing != width:
                raise ValueError(f"Normalization {name}.valid_dim={existing} conflicts with policy_input width {width}")
            normalization[name]["valid_dim"] = width
        normalizer = PolicyNormalizer(normalization)
        if normalizer.action_dim != policy_input["valid_action_dim"] or normalizer.action_dim > action_dim:
            raise ValueError("Normalization and policy_input action widths must agree and fit action_dim")
        normalizer.normalize_state(np.zeros(policy_input["state_dim"], dtype=np.float32))
        if not policy_input["normalization_required"]:
            raise ValueError("Official FAST policies require normalized observations and actions")
    if dtype not in {"float32", "bfloat16"}:
        raise ValueError("Conversion dtype must be float32 or bfloat16")
    params = normalize_source_params(load_orbax_params(params_dir))
    vlm_config = paligemma_config_from_params(params)
    if policy_input is not None:
        image_hw = (vlm_config.vision_config.image_size, vlm_config.vision_config.image_size)
        if policy_input["image_resize_hw"] is None:
            policy_input["image_resize_hw"] = image_hw
        elif policy_input["image_resize_hw"] != image_hw:
            raise ValueError(f"Official FAST image resizing must target the source encoder size {image_hw}")
    mapped, report = map_fast_params(params, vlm_config)
    begin_policy_export(output)
    if processor_path is None:
        text_tokenizer = GemmaTokenizer(str(tokenizer_path), add_bos_token=True, add_eos_token=False)
        image_processor = SiglipImageProcessor(size={"height": vlm_config.vision_config.image_size,
                                                   "width": vlm_config.vision_config.image_size})
        image_processor.image_seq_length = (vlm_config.vision_config.image_size // vlm_config.vision_config.patch_size) ** 2
        processor = PaliGemmaProcessor(image_processor=image_processor, tokenizer=text_tokenizer)
    else:
        processor = AutoProcessor.from_pretrained(str(processor_path), local_files_only=True)
    if processor.tokenizer.vocab_size != vlm_config.text_config.vocab_size:
        raise ValueError("Processor vocabulary must match the original SentencePiece vocabulary")
    source_tokenizer = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    if processor.tokenizer.convert_ids_to_tokens(list(range(source_tokenizer.vocab_size()))) != [
        source_tokenizer.id_to_piece(index) for index in range(source_tokenizer.vocab_size())
    ]:
        raise ValueError("Processor token IDs must preserve the original SentencePiece vocabulary")
    # PaliGemmaProcessor resets these flags in its constructor. The checkpoint's
    # backend prompt contract also restores them after AutoProcessor loading.
    processor.tokenizer.add_bos_token = True
    processor.tokenizer.add_eos_token = False
    if processor.tokenizer.convert_tokens_to_ids("<image>") != vlm_config.image_token_id:
        raise ValueError("Processor image token must match the PaliGemma image placeholder")
    validate_image_processor(processor, vlm_config)
    processor.save_pretrained(output)
    config = build_fast_config(
        vlm_config, processor_path=str(output), policy_tokenizer=tokenizer_path, action_dim=action_dim,
        action_horizon=action_horizon, dtype=dtype, action_token_max_length=action_token_max_length,
        max_token_len=max_token_len, policy_input=policy_input,
    )
    with init_empty_weights(include_buffers=False):
        model = UnderstanderModel(config)
    target_shapes = {key: tuple(value.shape) for key, value in model.state_dict().items()}
    if set(target_shapes) != set(mapped):
        raise ValueError(f"Target coverage mismatch: missing={sorted(set(target_shapes) - set(mapped))}, "
                         f"unexpected={sorted(set(mapped) - set(target_shapes))}")
    for key, value in mapped.items():
        if tuple(value.shape) != target_shapes[key]:
            raise ValueError(f"Target shape mismatch for {key}: {tuple(value.shape)} versus {target_shapes[key]}")
    torch_dtype = getattr(torch, dtype)
    mapped = {key: value.to(dtype=torch_dtype) for key, value in mapped.items()}
    model.load_state_dict(mapped, strict=True, assign=True)
    model.understander.tie_weights()
    codec = create_action_tokenizer("pi_fast", action_dim=action_dim, K_hist=action_horizon, H_fut=action_horizon,
                                    bpe_dir=resolve_bpe_asset_directory("pi_native"), clip_input=False)
    model.set_action_tokenizer(codec)
    model.save_pretrained(output, safe_serialization=True, max_shard_size=max_shard_size)
    stage = "converted_policy" if policy_input is not None else "initialization"
    report.update({
        "source_format": "official_openpi_fast_orbax", "model_type": "understander", "dtype": dtype,
        "action_dim": action_dim, "action_horizon": action_horizon, "artifact_stage": stage,
        "max_token_len": max_token_len, "action_token_max_length": action_token_max_length,
        "load_missing_keys": [], "load_unexpected_keys": [],
        "numerical_validation": "Exact tensor transpose/reshape mapping; JAX versus PyTorch forward parity is not claimed.",
        "policy_input_supplied": policy_input is not None,
    })
    (output / CONVERSION_REPORT_FILENAME).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_policy_export_contract(
        output, artifact_stage=stage, action_horizon=action_horizon,
        runtime={"online_policy_contract": "manipulation", "parameter_precision": "fp32" if dtype == "float32" else "bf16"},
        normalization_payload=normalization, policy_tokenizer_path=tokenizer_path,
    )
    finalize_policy_checkpoint(output, purpose="load")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openpi-checkpoint", required=True, help="Local official Orbax root or params directory.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--policy-tokenizer", required=True, help="Original PaliGemma SentencePiece tokenizer.model.")
    parser.add_argument("--action-dim", type=int, required=True)
    parser.add_argument("--action-horizon", type=int, required=True)
    normalization = parser.add_mutually_exclusive_group()
    normalization.add_argument("--normalization-json")
    normalization.add_argument("--asset-id", help="Norm-stats directory under source checkpoint assets/.")
    parser.add_argument("--policy-input-json", help="Canonical observation/action contract, paired with normalization.")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--max-shard-size", default="5GB")
    parser.add_argument("--action-token-max-length", type=int, default=256)
    parser.add_argument("--max-token-len", type=int, default=250,
                        help="Non-image prefix text limit (default 250); the complete generated suffix is limited "
                             "separately by --action-token-max-length.")
    parser.add_argument("--processor-path", help="Optional checkpoint-local PaliGemma processor assets.")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    report = convert_checkpoint(**vars(args))
    print(json.dumps({
        "output_dir": str(Path(args.output_dir).expanduser().resolve()),
        "conversion_report": CONVERSION_REPORT_FILENAME,
        **{key: report[key] for key in ("model_type", "artifact_stage", "source_leaf_count", "target_tensor_count")},
    }, indent=2))


if __name__ == "__main__":
    main()
