from __future__ import annotations

import torch
from transformers import AutoModel, AutoProcessor
from transformers.models.gemma2.modeling_gemma2 import apply_rotary_pos_emb

from enactive.modeling.components.vlm.base import VLMBackend
from enactive.modeling.components.vlm.context import ImagePlaceholderUndContextBuilder
from enactive.modeling.components.vlm.decoder import LayerAlignedDecoderAdapter
from enactive.modeling.components.visual_memory import normalize_visual_memory_config
from enactive.modeling.components.visual_memory.base import VisualMemoryHost
from enactive.modeling.components.visual_memory.sequence_video_vit import SequenceVideoVitMixin

try:
    from transformers import PaliGemmaForConditionalGeneration

    PaliGemmaModelClass = PaliGemmaForConditionalGeneration
except ImportError:
    PaliGemmaModelClass = AutoModel


class PaliGemma2VisualMemoryHost(SequenceVideoVitMixin, VisualMemoryHost):
    """PaliGemma2/SigLIP services consumed by generic visual-memory adapters."""

    name = "paligemma2"

    def __init__(self, visual_memory=None):
        self.set_visual_memory_config(visual_memory)

    def set_visual_memory_config(self, visual_memory=None) -> None:
        self.visual_memory_config = normalize_visual_memory_config(visual_memory)
        self.configure_sequence_temporal_vit(self.visual_memory_config)

    def prepare_processor_for_visual_memory(
        self,
        processor,
        visual_memory: dict | None = None,
        *,
        num_frames: int | None = None,
        logger=None,
    ) -> None:
        del processor, visual_memory, num_frames
        if logger is not None:
            logger.info("✓ PaliGemma2 visual processor uses native image preprocessing for native/video_vit memory")

    def native_image_features(self, model, pixel_values: torch.FloatTensor, image_grid_thw=None, **kwargs):
        del image_grid_thw, kwargs
        core_model = getattr(model, "model", model)
        image_features = core_model.get_image_features(pixel_values)
        return [image_features], None

    def native_video_features(self, model, pixel_values_videos: torch.FloatTensor, video_grid_thw=None, **kwargs):
        del model, pixel_values_videos, video_grid_thw, kwargs
        raise ValueError("PaliGemma2 backend does not expose native video placeholders.")

    def get_sequence_vision_tower(self, model):
        core_model = getattr(model, "model", model)
        vision_tower = getattr(core_model, "vision_tower", None)
        if vision_tower is None:
            raise AttributeError("PaliGemma2 vision_tower not found on model.model")
        return vision_tower

    def project_sequence_vision_features(self, model, current_hidden: torch.Tensor) -> torch.Tensor:
        core_model = getattr(model, "model", model)
        image_features = core_model.multi_modal_projector(current_hidden)
        image_features = image_features / (core_model.config.text_config.hidden_size**0.5)
        return image_features


class PaliGemma2UndContextBuilder(ImagePlaceholderUndContextBuilder):
    """Build PaliGemma2 und inputs for pi-mode without running the text stack."""

    def embedding_input_ids(self, core_model, input_ids: torch.LongTensor) -> torch.LongTensor:
        if input_ids is None or core_model.config.image_token_id < core_model.vocab_size:
            return input_ids
        llm_input_ids = input_ids.clone()
        llm_input_ids[input_ids == core_model.config.image_token_id] = 0
        return llm_input_ids


class PaliGemma2DecoderAdapter(LayerAlignedDecoderAdapter):
    supports_fsdp_layer_forward = True

    """PaliGemma2 layer-aligned decoder contract."""

    name = "paligemma2"
    und_model_paths = ("model.language_model", "language_model")
    attention_output_norm_path = "post_attention_layernorm"
    post_attention_norm_path = "pre_feedforward_layernorm"
    mlp_output_norm_path = "post_feedforward_layernorm"
    apply_rotary_pos_emb_fn = staticmethod(apply_rotary_pos_emb)
    prefix_is_bidirectional = True
    # HF PaliGemma passes its explicit prefix mask into Gemma2; that mask
    # replaces the language model's automatic sliding-window mask.
    prefix_uses_sliding_window = False

    def prepare_prefix_context(self, context):
        context = dict(context)
        hidden = context["inputs_embeds"]
        scale = torch.tensor(self.und_model.config.hidden_size**0.5, device=hidden.device, dtype=hidden.dtype)
        context["inputs_embeds"] = hidden * scale
        return context


class PaliGemma2Backend(VLMBackend):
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
    name = "paligemma2"
    model_cls = PaliGemmaModelClass
    processor_cls = AutoProcessor
    und_context_builder_cls = PaliGemma2UndContextBuilder
    layer_aligned_decoder_adapter_cls = PaliGemma2DecoderAdapter
    visual_memory_host_cls = PaliGemma2VisualMemoryHost
    default_hidden_size = 2048
    default_num_layers = 18
    default_num_heads = 8
    default_num_kv_heads = 1

    def generation_kwargs(self, **kwargs) -> dict:
        allowed = (
            "input_ids",
            "attention_mask",
            "pixel_values",
        )
        return {key: kwargs[key] for key in allowed if kwargs.get(key) is not None}
