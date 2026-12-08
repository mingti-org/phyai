from __future__ import annotations

from functools import partial

import torch
from torch import nn
from transformers import AutoProcessor
from transformers import PaliGemmaForConditionalGeneration
from transformers.models.gemma.modeling_gemma import apply_rotary_pos_emb, rotate_half

from enactive.modeling.components.vlm.paligemma2 import PaliGemma2UndContextBuilder
from enactive.modeling.components.vlm.paligemma2 import PaliGemma2VisualMemoryHost
from enactive.modeling.components.vlm.base import VLMBackend
from collections.abc import Mapping
from typing import Any

from enactive.modeling.components.vlm.attention_config import (
    validate_vision_attention_selection,
    vision_attention_execution_key,
    vision_selection_from_vlm_request,
)
from enactive.modeling.components.vlm.vision_attention import configure_vision_attention
from enactive.modeling.components.vlm.decoder import LayerAlignedDecoderAdapter, project_understander_condition_kv
from enactive.modeling.components.vlm.utils import unwrap_vlm_model
from enactive.modeling.models.common.runtime_dtype import resolve_runtime_compute_dtype
from enactive.modeling.ops.config import normalize_optional_operator_selection
from enactive.modeling.ops.config import OperatorSelection, normalize_operators
from enactive.modeling.ops.arithmetic import GELU
from enactive.modeling.ops.arithmetic import ROTARY
from enactive.modeling.ops.arithmetic import TEXT_EMBEDDING_SCALE
from enactive.modeling.ops.arithmetic_spec import (
    GELU_FLAX_TANH_EAGER,
    GLU_PRODUCT_EAGER,
    RMS_NORM_PROVIDER_INHERIT,
    ROTARY_PROVIDER_INHERIT,
    TEXT_SCALING_TENSOR_MULTIPLY_EAGER,
    VISION_SCALING_TENSOR_DIVIDE_EAGER,
)
from enactive.modeling.ops.attention_spec import CUSTOM_VISION_ATTENTION


def _pi_gelu_class(selection: OperatorSelection) -> type[nn.Module]:
    return GELU.resolve(normalize_optional_operator_selection("gelu", selection))


def _configure_pi_siglip_gelu(vision_model, *, selection: OperatorSelection) -> None:
    activation_cls = _pi_gelu_class(selection)
    for layer in vision_model.encoder.layers:
        mlp = layer.mlp
        original = mlp.__dict__.get("_enactive_jax_reference_original_activation")
        if original is None:
            mlp.__dict__["_enactive_jax_reference_original_activation"] = mlp.activation_fn
        mlp.activation_fn = activation_cls()


def _configure_pi_gemma_gelu(language_model: nn.Module, *, selection: OperatorSelection) -> None:
    activation_cls = _pi_gelu_class(selection)
    for layer in language_model.layers:
        mlp = layer.mlp
        original = mlp.__dict__.get("_enactive_jax_reference_original_activation")
        if original is None:
            mlp.__dict__["_enactive_jax_reference_original_activation"] = mlp.act_fn
        mlp.act_fn = activation_cls()


def _configure_pi_gemma_glu(language_model: nn.Module, *, selection: OperatorSelection) -> None:
    from enactive.modeling.components.vlm.language_arithmetic import configure_gemma_glu

    for layer in language_model.layers:
        configure_gemma_glu(layer.mlp, selection=selection)


def build_paligemma_prompt_inputs(
    processor,
    *,
    texts: list[str],
    batch_images: list[list],
    padding: bool,
    max_text_length: int,
    separate_final_newline: bool = True,
    device: torch.device | str | None = None,
) -> dict[str, object]:
    """Serialize the exact PaliGemma image-prefix contract from processor metadata."""
    if len(texts) != len(batch_images):
        raise ValueError("texts and batch_images must have the same batch size")
    if any(not images for images in batch_images):
        raise ValueError("PaliGemma prompt serialization requires at least one image per sample")
    if max_text_length < 1:
        raise ValueError("max_text_length must be positive")

    tokenizer = processor.tokenizer
    image_processor = processor.image_processor
    image_token_id = int(processor.image_token_id)
    image_seq_length = int(processor.image_seq_length)
    if image_seq_length < 1:
        raise ValueError("processor.image_seq_length must be positive")

    input_ids = []
    attention_masks = []
    for text, images in zip(texts, batch_images, strict=True):
        if separate_final_newline and text.endswith("\n"):
            language_ids = tokenizer.encode(text[:-1], add_special_tokens=True)
            language_ids += tokenizer.encode("\n", add_special_tokens=False)
        else:
            language_ids = tokenizer.encode(text, add_special_tokens=True)
        language_ids = [int(token) for token in language_ids[:max_text_length]]
        image_count = len(images) * image_seq_length
        ids = [image_token_id] * image_count + language_ids
        input_ids.append(torch.tensor(ids, dtype=torch.long))
        attention_masks.append(torch.ones(len(ids), dtype=torch.long))

    flat_images = [image for images in batch_images for image in images]
    if device is None:
        image_inputs = image_processor(images=flat_images, return_tensors="pt")
    else:
        from enactive.core.common.image_processing import process_images_on_device

        image_inputs = process_images_on_device(image_processor, images=flat_images, device=device, return_tensors="pt")
    result: dict[str, object] = {
        "input_ids": input_ids,
        "attention_mask": attention_masks,
        "pixel_values": image_inputs["pixel_values"],
    }
    if padding:
        pad_token_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
        result["input_ids"] = torch.nn.utils.rnn.pad_sequence(
            input_ids,
            batch_first=True,
            padding_value=pad_token_id,
        )
        result["attention_mask"] = torch.nn.utils.rnn.pad_sequence(
            attention_masks,
            batch_first=True,
            padding_value=0,
        )
    return result


def _offset_paligemma_positions(module, args, kwargs, *, prefill_offset: int, cached_offset: int):
    """Apply checkpoint-owned offsets to the native one-based position contract."""

    cache = kwargs.get("past_key_values")
    past_length = cache.get_seq_length() if cache is not None else 0
    offset = cached_offset if past_length > 0 else prefill_offset
    if offset == 0:
        return args, kwargs
    kwargs = dict(kwargs)
    positions = kwargs.get("position_ids")
    if positions is None:
        cache_positions = kwargs.get("cache_position")
        if cache_positions is None:
            inputs = kwargs.get("input_ids")
            if inputs is None:
                inputs = kwargs.get("inputs_embeds")
            if inputs is None and args:
                inputs = args[0]
            if inputs is None:
                raise ValueError("Position offsets require input_ids or inputs_embeds")
            cache_positions = torch.arange(past_length, past_length + inputs.shape[1], device=inputs.device)
        positions = cache_positions.unsqueeze(0) + 1
    kwargs["position_ids"] = positions + offset
    return args, kwargs


class PaliGemmaVisualMemoryHost(PaliGemma2VisualMemoryHost):
    """PaliGemma v1 vision projection with a version-stable scaling contract."""

    name = "paligemma"

    def native_image_features(self, model, pixel_values: torch.FloatTensor, image_grid_thw=None, **kwargs):
        del image_grid_thw, kwargs
        core_model = getattr(model, "model", model)
        batch_size = int(self.visual_memory_config.get("image_batch_size", pixel_values.shape[0]))
        if batch_size <= 0:
            raise ValueError(f"visual_memory.image_batch_size must be positive, got {batch_size}")
        image_features = []
        for pixel_batch in pixel_values.split(batch_size, dim=0):
            if bool(getattr(model, "_enactive_pi05_jax_numerics", False)):
                # Official JAX keeps patch extraction and positional addition in
                # FP32, then casts once before the configured SigLIP compute boundary.
                # The FP32 stem/norm storage must not select the encoder's dtype.
                vision_model = core_model.vision_tower.vision_model
                from torch.distributed.fsdp import FullyShardedDataParallel
                from enactive.modeling.components.vlm.vision_projection import PackedSiglipAttention

                attention = vision_model.encoder.layers[0].self_attn
                attention_module = attention.module if isinstance(attention, FullyShardedDataParallel) else attention
                # Packed QKV is materialized by the whole attention owner.
                # With flattened FSDP parameters its Linear children no longer
                # own parameters from which to resolve the encoder dtype.
                compute_owner = attention if isinstance(attention_module, PackedSiglipAttention) else attention.q_proj
                if isinstance(attention_module, PackedSiglipAttention) and getattr(
                    attention_module, "_enactive_qkv_parent_precision_owner", False
                ):
                    # A homogeneous encoder-layer owner materializes the packed
                    # projections together. Read the current weight view dtype;
                    # its child Parameter registry is empty after flattening.
                    compute_owner = attention_module.q_proj
                compute_dtype = resolve_runtime_compute_dtype(pixel_batch, module=compute_owner)
                with torch.autocast(device_type=pixel_batch.device.type, enabled=False):
                    vision_hidden = vision_model.embeddings(pixel_batch.to(dtype=torch.float32))
                vision_hidden = vision_hidden.to(dtype=compute_dtype)
                vision_output = vision_model.encoder(inputs_embeds=vision_hidden).last_hidden_state
                vision_output = vision_model.post_layernorm(vision_output)
            else:
                vision_output = core_model.vision_tower(pixel_batch).last_hidden_state
            image_features.append(core_model.multi_modal_projector(vision_output))
        return image_features, None

    def project_sequence_vision_features(self, model, current_hidden: torch.Tensor) -> torch.Tensor:
        core_model = getattr(model, "model", model)
        return core_model.multi_modal_projector(current_hidden)


class PaliGemmaUndContextBuilder(PaliGemma2UndContextBuilder):
    """Build the Gemma prefix exactly as the decoder sees it."""

    def prepare_text_embeddings(self, core_model, inputs_embeds: torch.Tensor) -> torch.Tensor:
        implementation = getattr(core_model, "_enactive_text_embedding_scaling", TEXT_SCALING_TENSOR_MULTIPLY_EAGER)
        return TEXT_EMBEDDING_SCALE.resolve(implementation)(inputs_embeds, core_model.config.text_config.hidden_size)

    def scatter_image_features(
        self,
        *,
        core_model,
        input_ids: torch.LongTensor,
        inputs_embeds: torch.Tensor,
        image_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        image_mask = (input_ids == core_model.config.image_token_id).to(device=inputs_embeds.device)
        hidden_size = inputs_embeds.shape[-1]
        if image_mask.is_cuda and torch.cuda.is_current_stream_capturing():
            image_count, remainder = divmod(image_features.numel(), hidden_size)
            if remainder:
                raise ValueError("Image features do not match the text embedding width")
            torch._assert_async(image_mask.sum() == image_count, "Image features and image tokens do not match")
            image_rows = torch.nonzero_static(image_mask.flatten(), size=image_count, fill_value=0).squeeze(1)
        else:
            image_rows = image_mask.flatten().nonzero().squeeze(1)
            if image_features.numel() != image_rows.numel() * hidden_size:
                raise ValueError(
                    "Image features and image tokens do not match: "
                    f"tokens: {image_rows.numel()}, features: {tuple(image_features.shape)}"
                )
        merged = inputs_embeds.reshape(-1, hidden_size).index_copy(
            0, image_rows, image_features.reshape(image_rows.numel(), hidden_size)
        )
        return merged.reshape(inputs_embeds.shape), image_mask


class PaliGemmaDecoderAdapter(LayerAlignedDecoderAdapter):
    """Gemma v1 layer-aligned decoder contract for PaliGemma."""

    name = "paligemma"
    supports_fsdp_layer_forward = True
    prefix_is_bidirectional = True
    und_model_paths = ("model.language_model", "language_model")
    apply_rotary_pos_emb_fn = staticmethod(apply_rotary_pos_emb)

    def prepare_prefix_context(self, context):
        # The shared Pi context exposes projected image features directly.
        # Native HF first divides these by sqrt(H), then the language model
        # rescales its merged embeddings; preserve that rounding order here.
        mask = context.get("visual_pos_masks")
        if mask is not None:
            context = dict(context)
            hidden = context["inputs_embeds"].clone()
            scale = torch.tensor(self.und_model.config.hidden_size**0.5, device=hidden.device, dtype=hidden.dtype)
            hidden[mask] = hidden[mask] / (self.und_model.config.hidden_size**0.5) * scale
            context["inputs_embeds"] = hidden
        return context

    def rotary_embeddings(
        self,
        model,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not bool(getattr(model, "_enactive_pi05_jax_numerics", False)):
            return super().rotary_embeddings(model, hidden_states, position_ids)
        head_dim = int(model.config.head_dim)
        frequency_exponents = (2.0 / head_dim) * torch.arange(
            head_dim // 2,
            dtype=torch.float32,
            device=position_ids.device,
        )
        timescale = 10_000.0**frequency_exponents
        radians = position_ids.float().unsqueeze(-1) / timescale
        embeddings = (torch.cos(radians), torch.sin(radians))
        spec = getattr(model, "_enactive_rotary_embedding_spec", None)
        if spec is None and getattr(model, "_enactive_rotary_embedding", ROTARY_PROVIDER_INHERIT) == ROTARY_PROVIDER_INHERIT:
            return embeddings
        from enactive.modeling.components.vlm.language_arithmetic import RotaryEmbeddingWithPositions

        return RotaryEmbeddingWithPositions(embeddings, position_ids, spec)

    def apply_rotary(
        self,
        layer,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not bool(getattr(layer.self_attn, "_enactive_pi05_jax_numerics", False)):
            return super().apply_rotary(layer, query_states, key_states, position_embeddings)
        implementation = getattr(layer.self_attn, "_enactive_rotary_embedding", ROTARY_PROVIDER_INHERIT)
        cos, sin = position_embeddings
        positions = getattr(position_embeddings, "position_ids", None)
        rotate = ROTARY.resolve(implementation)
        return rotate(query_states, cos, sin, positions), rotate(key_states, cos, sin, positions)

    def compute_kv(
        self,
        layer: nn.Module,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        attention = layer.self_attn
        normed_hidden_states = self._maybe_first(layer.input_layernorm(hidden_states))
        key_states, value_states = project_understander_condition_kv(
            normed_hidden_states,
            key_proj=attention.k_proj,
            value_proj=attention.v_proj,
            num_key_value_heads=attention.k_proj.out_features // attention.head_dim,
            head_dim=attention.head_dim,
        )
        key_states = key_states.transpose(1, 2)
        cos, sin = position_embeddings
        if getattr(attention, "_enactive_pi05_jax_numerics", False):
            implementation = getattr(attention, "_enactive_rotary_embedding", ROTARY_PROVIDER_INHERIT)
            key_states = ROTARY.resolve(implementation)(key_states, cos, sin, getattr(position_embeddings, "position_ids", None))
        else:
            key_states = (key_states * cos.unsqueeze(1)) + (rotate_half(key_states) * sin.unsqueeze(1))
        return key_states, value_states.transpose(1, 2)


class PaliGemmaBackend(VLMBackend):
    """PaliGemma v1 backend with config-selected attention implementation."""

    lora_target_modules = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "out_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "qkv",
        "proj",
        "fc1",
        "fc2",
    )
    name = "paligemma"
    model_cls = PaliGemmaForConditionalGeneration
    processor_cls = AutoProcessor
    und_context_builder_cls = PaliGemmaUndContextBuilder
    layer_aligned_decoder_adapter_cls = PaliGemmaDecoderAdapter
    visual_memory_host_cls = PaliGemmaVisualMemoryHost
    default_hidden_size = 2048
    default_num_layers = 18
    default_num_heads = 8
    default_num_kv_heads = 1
    uses_pi_reference_numerics = True

    def resolve_attention_implementation(self, value, *, torch_dtype: torch.dtype | None = None):
        if value is not None:
            selection = vision_selection_from_vlm_request(value)
            validate_vision_attention_selection(selection, supported_custom=CUSTOM_VISION_ATTENTION)
        resolved = super().resolve_attention_implementation(value, torch_dtype=torch_dtype)
        if isinstance(resolved, Mapping):
            resolved = dict(resolved)
            selected = vision_selection_from_vlm_request(resolved.get("vision_config"))
            if selected is not None:
                resolved["vision_config"] = vision_attention_execution_key(selected)
        elif resolved is not None:
            selected = vision_selection_from_vlm_request(resolved)
            if selected in CUSTOM_VISION_ATTENTION:
                resolved = vision_attention_execution_key(selected)
        return resolved

    @staticmethod
    def _configure_vision_backend(model: nn.Module) -> None:
        core = getattr(model, "model", model)
        configure_vision_attention(core.vision_tower.vision_model)

    def load_model(self, path: str, *, torch_dtype: torch.dtype, device_map: str | None = None, **kwargs) -> nn.Module:
        model = super().load_model(path, torch_dtype=torch_dtype, device_map=device_map, **kwargs)
        self._configure_vision_backend(model)
        return model

    def load_model_from_config(self, config: dict) -> tuple[nn.Module, torch.dtype]:
        offsets = {}
        for name in ("position_id_offset", "cached_position_id_offset"):
            value = config.get(name, 0)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"vlm_config.{name} must be an integer")
            offsets[name] = value
        model, dtype = super().load_model_from_config(config)
        self._configure_vision_backend(model)
        if any(offsets.values()):
            model.model.register_forward_pre_hook(
                partial(
                    _offset_paligemma_positions,
                    prefill_offset=offsets["position_id_offset"],
                    cached_offset=offsets["cached_position_id_offset"],
                ),
                with_kwargs=True,
            )
        return model, dtype

    def configure_pi_model_numerics(
        self,
        vlm_model: nn.Module,
        *,
        generator_model: nn.Module | None,
        operators: Mapping[str, Any],
        vision_qkv_layout: str = "separate",
    ) -> None:
        resolved = normalize_operators(operators)
        gelu = normalize_optional_operator_selection("gelu", resolved.get("gelu"), default=GELU_FLAX_TANH_EAGER)
        glu = normalize_optional_operator_selection("glu", resolved.get("glu"), default=GLU_PRODUCT_EAGER)
        rms_norm = normalize_optional_operator_selection("rms_norm", resolved.get("rms_norm"), default=RMS_NORM_PROVIDER_INHERIT)
        vision_scaling = normalize_optional_operator_selection("vision_attention_scaling", resolved.get("vision_attention_scaling"), default=VISION_SCALING_TENSOR_DIVIDE_EAGER)
        text_scaling = normalize_optional_operator_selection("text_embedding_scaling", resolved.get("text_embedding_scaling"), default=TEXT_SCALING_TENSOR_MULTIPLY_EAGER)
        rotary = normalize_optional_operator_selection("rotary_embedding", resolved.get("rotary_embedding"), default=ROTARY_PROVIDER_INHERIT)
        unwrapped = unwrap_vlm_model(vlm_model)
        core_model = getattr(unwrapped, "model", unwrapped)
        from enactive.modeling.components.vlm.normalization import configure_gemma_rms_norm

        core_model._enactive_text_embedding_scaling = text_scaling
        from enactive.modeling.components.vlm.language_arithmetic import RotaryEmbeddingSpec

        rotary_spec = RotaryEmbeddingSpec(
            layout="split_half",
            frequency_arithmetic="fp32_power_divide",
            frequency_base=10_000.0,
        )
        for language_model in (core_model.language_model, generator_model):
            if language_model is not None:
                language_model._enactive_pi05_jax_numerics = True
                language_model._enactive_rotary_embedding = rotary
                language_model._enactive_rotary_embedding_spec = rotary_spec
                for layer in language_model.layers:
                    layer.self_attn._enactive_pi05_jax_numerics = True
                    layer.self_attn._enactive_rotary_embedding = rotary
                    layer.self_attn._enactive_rotary_embedding_spec = rotary_spec
        configure_gemma_rms_norm(core_model.language_model, selection=rms_norm)
        vision_model = core_model.vision_tower.vision_model
        from enactive.modeling.components.vlm.vision_attention import configure_siglip_attention

        configure_siglip_attention(
            vision_model,
            projection=vision_qkv_layout,
            scaling=vision_scaling,
        )
        _configure_pi_siglip_gelu(vision_model, selection=gelu)
        _configure_pi_gemma_gelu(core_model.language_model, selection=gelu)
        _configure_pi_gemma_glu(core_model.language_model, selection=glu)
        if generator_model is not None:
            _configure_pi_gemma_gelu(generator_model, selection=gelu)
            _configure_pi_gemma_glu(generator_model, selection=glu)
        vlm_model._enactive_pi05_jax_numerics = True

    def prepare_processor_for_prompt(self, processor, *, model_config=None) -> None:
        max_text_length = int(getattr(model_config, "max_token_len", 200) or 200)
        vlm_config = getattr(model_config, "vlm_config", None) or {}
        if "add_bos_token" in vlm_config:
            add_bos_token = vlm_config["add_bos_token"]
            if not isinstance(add_bos_token, bool):
                raise ValueError("vlm_config.add_bos_token must be a boolean")
            processor.tokenizer.add_bos_token = add_bos_token
        separate_final_newline = vlm_config.get("separate_final_newline", True)
        if not isinstance(separate_final_newline, bool):
            raise ValueError("vlm_config.separate_final_newline must be a boolean")
        processor.enactive_build_prompt_inputs = partial(
            build_paligemma_prompt_inputs,
            processor,
            max_text_length=max_text_length,
            separate_final_newline=separate_final_newline,
        )

    def generation_kwargs(self, **kwargs) -> dict:
        allowed = (
            "input_ids",
            "attention_mask",
            "pixel_values",
        )
        return {key: kwargs[key] for key in allowed if kwargs.get(key) is not None}
