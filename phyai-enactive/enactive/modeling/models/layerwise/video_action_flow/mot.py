"""Qwen-family MoT understander/generator split for layerwise video/action models.

This file builds Video/action flow directly in Enactive's canonical two-piece layout:

- ``understander``: Qwen/Qwen-VL understanding stream (text embeddings, optional
  ViT image encoder, causal und layers).
- ``generator``: generation stream (video latent projection, action token
  projection, full-attention gen layers, velocity heads).

The understander side mirrors Pi's VLM/Qwen boundary; the generator side is the
Video/action flow MoT generation stream.
"""

from __future__ import annotations

import math
from functools import partial
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer
from transformers.models.qwen3_next.modeling_qwen3_next import Qwen3NextRMSNorm
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextDecoderLayer

from diffusers.models.attention_dispatch import dispatch_attention_fn
from diffusers.models.embeddings import TimestepEmbedding, Timesteps
from diffusers.models.normalization import RMSNorm

from enactive.modeling.components.visual_memory import build_visual_memory_adapter, normalize_visual_memory_config
from enactive.modeling.components.generator_memory.config import normalize_generator_memory_config
from enactive.modeling.components.generator_memory.ttt import GeneratorMemoryContext, TTTGeneratorMemory
from enactive.modeling.components.vlm import build_understander_backend
from enactive.modeling.components.vlm.layer_call import call_decoder_layer, install_decoder_call_boundary
from enactive.modeling.components.vlm.qwen3_vl import (
    Qwen3VLUnderstanderProvider,
)
from enactive.modeling.components.vlm.qwen3_5 import Qwen35UnderstanderProvider, build_qwen35_decoder_layers
from enactive.modeling.components.vlm.decoder import configure_understander_condition_kv, project_understander_condition_kv
from enactive.modeling.models.common.attention import build_mot_generator_attention_mask
from enactive.modeling.models.common.layout_config import normalize_training_attention_execution
from enactive.modeling.models.common.mot_attention import mot_cross_path_attention
from enactive.modeling.models.common.state_input import uses_gen_state
from enactive.modeling.ops.config import (
    normalize_operators,
    normalize_optional_operator_selection,
    operator_selection_from_config,
    operators_to_dicts,
)
from enactive.modeling.ops.attention_spec import (
    ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2,
    ATTENTION_SCALED_DOT_PRODUCT_SDPA,
)
from enactive.modeling.ops.selection_spec import OperatorSelection
from enactive.modeling.models.layerwise.video_action_flow.mot_layers import (
    MoTGenLayerPrimitives,
    MoTMLP,
    TextRotaryEmbedding,
    DomainAwareLinear,
    apply_partial_rotary,
)


def build_mot_config(**kwargs: Any) -> SimpleNamespace:
    """Build the small config object needed by Video/action flow MoT runtime code."""

    defaults = {
        "attention_bias": False,
        "attention_dropout": 0.0,
        "dtype": "bfloat16",
        "head_dim": 128,
        "hidden_size": 4096,
        "intermediate_size": 12288,
        "base_fps": 24,
        "enable_fps_modulation": True,
        "latent_channel": 48,
        "unified_3d_mrope_reset_spatial_ids": True,
        "unified_3d_mrope_temporal_modality_margin": 15000,
        "latent_patch_size": 2,
        "num_attention_heads": 32,
        "num_hidden_layers": 36,
        "num_key_value_heads": 8,
        "layer_types": None,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 16,
        "max_position_embeddings": 128000,
        "operators": operators_to_dicts({"mot_attention": ATTENTION_SCALED_DOT_PRODUCT_SDPA}),
        "partial_rotary_factor": 1.0,
        "patch_latent_dim": 192,
        "rms_norm_eps": 1e-6,
        "rope_scaling": None,
        "rope_theta": 5000000.0,
        "action_dim": None,
        "action_gen": False,
        "state_input_mode": "und",
        "max_state_dim": 64,
        "num_embodiment_domains": 32,
        "sound_dim": None,
        "sound_gen": False,
        "sound_latent_fps": 25.0,
        "timestep_scale": 0.001,
        "vocab_size": 151936,
    }
    defaults.update(kwargs)
    kwargs = defaults
    kwargs["training_attention_execution"] = normalize_training_attention_execution(kwargs.get("training_attention_execution"))
    kwargs["operators"] = operators_to_dicts({
        "mot_attention": ATTENTION_SCALED_DOT_PRODUCT_SDPA,
        **normalize_operators(kwargs.get("operators"), allowed=("mot_attention",)),
    })
    rope_scaling = kwargs.get("rope_scaling")
    rope_axes_dim = (
        rope_scaling.get("mrope_section", [24, 20, 20])
        if isinstance(rope_scaling, dict)
        else [24, 20, 20]
    )
    values = dict(kwargs)
    values["rope_axes_dim"] = rope_axes_dim
    return SimpleNamespace(**values)


def _mot_generator_layers(config: SimpleNamespace) -> nn.ModuleList:
    layers = []
    for _ in range(config.num_hidden_layers):
        layer = MoTGenLayerPrimitives(
            hidden_size=config.hidden_size,
            head_dim=config.head_dim,
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            intermediate_size=config.intermediate_size,
            attention_bias=config.attention_bias,
            rms_norm_eps=config.rms_norm_eps,
        )
        if bool(getattr(config, "action_factorization_enabled", False)):
            layer.mobility_mlp_moe_gen = MoTMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
            )
            layer.manipulation_mlp_moe_gen = MoTMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
            )
        layers.append(layer)
    return nn.ModuleList(layers)


def _normalize_text_understander_type(text_understander_type: str) -> str:
    normalized = str(text_understander_type).strip().lower().replace("-", "_")
    aliases = {
        "qwen": "qwen3",
        "qwen3": "qwen3",
        "qwen3_text": "qwen3",
        "qwen3_vl": "qwen3_vl",
        "qwen3vl": "qwen3_vl",
        "qwen_vl": "qwen3_vl",
        "qwen3.5": "qwen3_5",
        "qwen3_5": "qwen3_5",
        "qwen35": "qwen3_5",
    }
    if normalized not in aliases:
        raise ValueError(f"Unsupported Video/action flow text_understander_type: {text_understander_type!r}.")
    return aliases[normalized]


def _qwen_text_config(config: SimpleNamespace, *, text_understander_type: str) -> Qwen3Config | Qwen3VLTextConfig:
    common_kwargs = {
        "vocab_size": config.vocab_size,
        "hidden_size": config.hidden_size,
        "intermediate_size": config.intermediate_size,
        "num_hidden_layers": config.num_hidden_layers,
        "num_attention_heads": config.num_attention_heads,
        "num_key_value_heads": config.num_key_value_heads,
        "head_dim": config.head_dim,
        "hidden_act": "silu",
        "max_position_embeddings": 128000,
        "rms_norm_eps": config.rms_norm_eps,
        "use_cache": True,
        "tie_word_embeddings": False,
        "rope_theta": config.rope_theta,
        "attention_bias": config.attention_bias,
        "attention_dropout": config.attention_dropout,
    }
    if text_understander_type == "qwen3_vl":
        return Qwen3VLTextConfig(rope_scaling=config.rope_scaling, **common_kwargs)
    return Qwen3Config(
        rope_scaling=None,
        use_sliding_window=False,
        layer_types=["full_attention"] * int(config.num_hidden_layers),
        **common_kwargs,
    )


def _qwen_text_layers(config: SimpleNamespace, *, text_understander_type: str) -> nn.ModuleList:
    text_understander_type = _normalize_text_understander_type(text_understander_type)
    if text_understander_type == "qwen3_5":
        return build_qwen35_decoder_layers(config)
    qwen_config = _qwen_text_config(config, text_understander_type=text_understander_type)
    layer_cls = Qwen3VLTextDecoderLayer if text_understander_type == "qwen3_vl" else Qwen3DecoderLayer
    return nn.ModuleList(layer_cls(qwen_config, layer_idx=i) for i in range(config.num_hidden_layers))


def _native_prefix_qkv(layer, und_seq, rotary_emb):
    attn = layer.self_attn
    cos_und, sin_und = (value.unsqueeze(1) for value in rotary_emb)
    head_dim = int(attn.head_dim)
    und_norm = layer.input_layernorm(und_seq)
    query = attn.q_proj(und_norm)
    gate = None
    if getattr(layer, "block_type", None) == "full_attention":
        query, gate = query.view(len(und_seq), -1, 2 * head_dim).chunk(2, dim=-1)
    query = query.reshape(len(und_seq), -1, head_dim)
    key = attn.k_proj(und_norm).view(len(und_seq), -1, head_dim)
    value = attn.v_proj(und_norm).view_as(key)
    query = apply_partial_rotary(attn.q_norm(query), cos_und, sin_und)
    key = apply_partial_rotary(attn.k_norm(key), cos_und, sin_und)
    return query, key, value, gate


def _native_prefix_output(layer, und_seq, attention_output, gate):
    if gate is not None:
        attention_output = attention_output * gate.sigmoid()
    residual = und_seq + layer.self_attn.o_proj(attention_output.flatten(-2))
    return residual + layer.mlp(layer.post_attention_layernorm(residual))


def _forward_hf_qwen_und_layer(
    layer: nn.Module,
    und_seq: torch.Tensor,
    *,
    rotary_emb: tuple[torch.Tensor, torch.Tensor],
    cached_und_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    if cached_und_kv is not None:
        return und_seq, cached_und_kv

    q_und, k_und, v_und, gate = _native_prefix_qkv(layer, und_seq, rotary_emb)
    causal_out = dispatch_attention_fn(
        q_und.unsqueeze(0),
        k_und.unsqueeze(0),
        v_und.unsqueeze(0),
        is_causal=True,
        enable_gqa=True,
        backend=None,
    )
    return _native_prefix_output(layer, und_seq, causal_out[0], gate), (k_und, v_und)


def _forward_qwen35_und_layer(
    layer: nn.Module,
    und_seq: torch.Tensor,
    *,
    condition_attn: nn.Module,
    rotary_emb: tuple[torch.Tensor, torch.Tensor],
    cached_und_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    insulate_action_gradients: bool = False,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    if cached_und_kv is not None:
        return und_seq, cached_und_kv

    if layer.block_type != "linear_attention":
        output, kv = _forward_hf_qwen_und_layer(layer, und_seq, rotary_emb=rotary_emb)
        return output, tuple(tensor.detach() for tensor in kv) if insulate_action_gradients else kv
    und_norm = layer.input_layernorm(und_seq)
    k_und, v_und = project_understander_condition_kv(
        und_norm.detach() if insulate_action_gradients else und_norm,
        key_proj=condition_attn.add_k_proj,
        value_proj=condition_attn.add_v_proj,
        num_key_value_heads=condition_attn.num_key_value_heads,
        head_dim=condition_attn.head_dim,
        key_norm=condition_attn.norm_added_k,
    )
    k_und = apply_partial_rotary(k_und, rotary_emb[0].unsqueeze(1), rotary_emb[1].unsqueeze(1))
    token_mixer_out = layer.linear_attn(und_norm.unsqueeze(0)).squeeze(0)
    residual_und = und_seq + token_mixer_out
    und_seq = residual_und + layer.mlp(layer.post_attention_layernorm(residual_und))
    return und_seq, (k_und, v_und)


class MoTGenLayer(nn.Module):
    """One full-attention MoT generation layer.

    ``*_moe_gen`` attributes retain NVIDIA checkpoint names and denote the
    generation tower, not token-routed Mixture-of-Experts parameters.
    """

    def __init__(self, source_layer: nn.Module, *, mot_attention: OperatorSelection) -> None:
        super().__init__()
        self.mot_attention = normalize_optional_operator_selection("mot_attention", mot_attention)
        self.self_attn = source_layer.self_attn
        self.mlp_moe_gen = source_layer.mlp_moe_gen
        self.mobility_mlp_moe_gen = getattr(source_layer, "mobility_mlp_moe_gen", None)
        self.manipulation_mlp_moe_gen = getattr(source_layer, "manipulation_mlp_moe_gen", None)
        self.input_layernorm_moe_gen = source_layer.input_layernorm_moe_gen
        self.post_attention_layernorm_moe_gen = source_layer.post_attention_layernorm_moe_gen

    def forward(
        self,
        gen_seq: torch.Tensor,
        *,
        und_kv: tuple[torch.Tensor, torch.Tensor],
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
        und_ar_mask: torch.Tensor | None = None,
        und_pad_mask: torch.Tensor | None = None,
        gen_attn_mask: torch.Tensor | None = None,
        gen_token_type_ids: torch.Tensor | None = None,
        gen_block_threshold: int = 1,
        after_attention=None,
        prefix_query: torch.Tensor | None = None,
        joint_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        attn = self.self_attn
        k_und, v_und = und_kv
        cos_gen, sin_gen = rotary_emb
        cos_gen = cos_gen.unsqueeze(1)
        sin_gen = sin_gen.unsqueeze(1)

        gen_norm = self.input_layernorm_moe_gen(gen_seq)
        q_gen = attn.add_q_proj(gen_norm).view(-1, attn.num_attention_heads, attn.head_dim)
        k_gen = attn.add_k_proj(gen_norm).view(-1, attn.num_key_value_heads, attn.head_dim)
        v_gen = attn.add_v_proj(gen_norm).view(-1, attn.num_key_value_heads, attn.head_dim)
        q_gen = attn.norm_added_q(q_gen)
        k_gen = attn.norm_added_k(k_gen)
        q_gen = apply_partial_rotary(q_gen, cos_gen, sin_gen)
        k_gen = apply_partial_rotary(k_gen, cos_gen, sin_gen)

        if prefix_query is None:
            full_out, _ = mot_cross_path_attention(
                q_gen.unsqueeze(0), k_und.to(gen_seq.dtype).unsqueeze(0), v_und.to(gen_seq.dtype).unsqueeze(0),
                k_gen.unsqueeze(0), v_gen.unsqueeze(0), und_ar_mask=und_ar_mask, und_pad_mask=und_pad_mask,
                gen_attn_mask=gen_attn_mask, gen_block_threshold=gen_block_threshold,
                num_key_value_groups=attn.num_key_value_groups, mot_attention=self.mot_attention,
            )
        else:
            pairs = ((prefix_query, q_gen), (k_und, k_gen), (v_und, v_gen))
            if any(prefix.shape[1:] != gen.shape[1:] or prefix.dtype != gen.dtype for prefix, gen in pairs):
                raise ValueError("Joint training attention requires matching prefix and generator heads, head_dim and dtype")

            def heads_first(tokens):
                return tokens.transpose(0, 1).unsqueeze(0)

            packed, _ = mot_cross_path_attention(
                heads_first(q_gen), heads_first(k_und), heads_first(v_und), heads_first(k_gen), heads_first(v_gen),
                understander_query=heads_first(prefix_query), sequence_dim=2, attention_mask=joint_mask,
                num_key_value_groups=attn.num_key_value_groups, mot_attention=self.mot_attention,
            )
            prefix_out, full_out = packed.split((prefix_query.shape[0], q_gen.shape[0]), dim=1)
        gen_attn = attn.to_add_out(full_out.squeeze(0).flatten(-2, -1))
        residual_gen = gen_seq + gen_attn
        if after_attention is not None:
            residual_gen = after_attention(residual_gen)
        ffn_in = self.post_attention_layernorm_moe_gen(residual_gen)
        ffn_out = self.mlp_moe_gen(ffn_in)
        if (
            gen_token_type_ids is not None
            and self.mobility_mlp_moe_gen is not None
            and self.manipulation_mlp_moe_gen is not None
        ):
            mobility_mask = gen_token_type_ids == 3
            manipulation_mask = gen_token_type_ids == 4
            if bool(mobility_mask.any().item()):
                ffn_out = ffn_out.clone()
                ffn_out[mobility_mask] = self.mobility_mlp_moe_gen(ffn_in[mobility_mask])
            if bool(manipulation_mask.any().item()):
                ffn_out = ffn_out.clone()
                ffn_out[manipulation_mask] = self.manipulation_mlp_moe_gen(ffn_in[manipulation_mask])
        gen_output = residual_gen + ffn_out
        return gen_output if prefix_query is None else (gen_output, prefix_out.squeeze(0))


class MoTUnderstander(nn.Module):
    """Backend-owned VLM prefix, or the original native checkpoint stream."""

    def __init__(
        self,
        *,
        config: SimpleNamespace | None = None,
        layers: nn.ModuleList | None = None,
        image_pad_token_id: int | None = None,
        vision_encoder_cfg: dict | None = None,
        text_understander_type: str = "qwen3",
        vlm_config: dict | None = None,
        understander_backend: str | None = None,
    ) -> None:
        super().__init__()
        self.decoder_adapter = None
        if vlm_config:
            backend = build_understander_backend(understander_backend or vlm_config.get("backend"))
            self.backend = backend
            self.vlm_model, _ = backend.load_model_from_config(vlm_config)
            self.decoder_adapter = backend.create_layer_aligned_decoder_adapter(self.vlm_model)
            self.runtime = backend.create_understander_runtime(self.vlm_model)
            decoder = self.decoder_adapter.und_model
            self.config = decoder.config
            self.text_understander_type = backend.name
            self.gradient_checkpointing = False
            self.image_pad_token_id = image_pad_token_id
            # All weights have exactly one registered owner: vlm_model. These
            # views preserve the stream interface without duplicate state keys.
            self.__dict__["layers"] = decoder.layers
            install_decoder_call_boundary(self.layers)
            self.__dict__["embed_tokens"] = self.vlm_model.get_input_embeddings()
            self.__dict__["lm_head"] = self.vlm_model.get_output_embeddings()
            self.__dict__["norm"] = decoder.norm
            self.__dict__["vision_encoder"] = backend.visual_model(self.vlm_model)
            self.set_visual_memory_config(None)
            return
        if config is None or layers is None:
            raise ValueError("MoTUnderstander requires config+layers.")

        self.config = config
        self.text_understander_type = _normalize_text_understander_type(text_understander_type)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = layers
        install_decoder_call_boundary(self.layers)
        if self.text_understander_type == "qwen3_5":
            self.norm = Qwen3NextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, elementwise_affine=True, bias=False)
        self.rotary_emb = TextRotaryEmbedding(
            head_dim=config.head_dim,
            rope_theta=config.rope_theta,
            rope_axes_dim=config.rope_axes_dim,
            partial_rotary_factor=float(getattr(config, "partial_rotary_factor", 1.0)),
        )
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.gradient_checkpointing = False

        self.image_pad_token_id = image_pad_token_id
        provider_cls = (
            Qwen35UnderstanderProvider
            if self.text_understander_type == "qwen3_5"
            else Qwen3VLUnderstanderProvider
        )
        self.vlm_provider = provider_cls(self)
        self.vlm_provider.init_vision_modules(
            vision_encoder_cfg,
            hidden_size=int(config.hidden_size),
        )
        self.set_visual_memory_config(None)

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs: dict | None = None) -> None:
        if (gradient_checkpointing_kwargs or {}).get("use_reentrant", False):
            raise ValueError("Paired decoder streams require non-reentrant gradient checkpointing")
        self.gradient_checkpointing = True

    def gradient_checkpointing_disable(self) -> None:
        self.gradient_checkpointing = False

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_visual_memory_config(self, visual_memory=None) -> None:
        self.visual_memory_config = normalize_visual_memory_config(visual_memory)
        if self.decoder_adapter is not None:
            self.runtime.set_visual_memory_config(self.visual_memory_config, prepare_model=False)
            self.visual_memory_host = self.runtime.visual_memory_host
            return
        self.visual_memory_host = self.vlm_provider.create_visual_memory_host(self.visual_memory_config)
        self.visual_memory = build_visual_memory_adapter(
            self.visual_memory_config,
            host=self.visual_memory_host,
        )

    def prepare_visual_memory_model(self) -> None:
        if self.decoder_adapter is not None:
            self.runtime.prepare_model()
            return
        self.visual_memory.prepare_model(self)

    def prepare_und_inputs(self, input_ids, *, token_type_ids=None, position_ids=None, attention_mask=None, **kwargs):
        if self.decoder_adapter is None:
            kwargs.pop("pixel_values_videos", None)
            kwargs.pop("video_grid_thw", None)
            return self.embed_und_tokens(input_ids, **kwargs), None
        geometry = {
            name: kwargs.pop(name, None)
            for name in (
                "geometry_inputs_embeds", "geometry_token_spans",
                "cognitive_map_inputs_embeds", "cognitive_map_token_spans", "visual_memory_state_embeds",
            )
        }
        if not getattr(self, "vit_enabled", True):
            for name in (
                "pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw",
                "visual_memory_pixel_values_videos", "visual_memory_video_grid_thw",
            ):
                kwargs.pop(name, None)
        context = self.runtime.build_context(
            input_ids=input_ids.unsqueeze(0),
            attention_mask=attention_mask.reshape(1, -1) if attention_mask is not None else None,
            position_ids=position_ids,
            **kwargs,
        )
        context = self.decoder_adapter.prepare_prefix_context(context)
        hidden = self._replace_geometry_embeds(context["inputs_embeds"][0], **geometry)
        context["inputs_embeds"] = hidden.unsqueeze(0)
        if token_type_ids is not None:
            context["token_type_ids"] = token_type_ids.reshape(1, -1)
        context["position_embeddings"] = self.decoder_adapter.rotary_embeddings(
            self.decoder_adapter.und_model, hidden.unsqueeze(0), context["position_ids"],
        )
        return hidden, context

    def get_image_features(
        self,
        pixel_values: torch.FloatTensor,
        image_grid_thw: torch.LongTensor | None = None,
    ):
        if self.vision_encoder is None:
            raise ValueError("Video/action flow image features require understander_vit_enabled=true")
        return self.vlm_provider.get_image_features(pixel_values, image_grid_thw)

    def get_video_features(
        self,
        pixel_values_videos: torch.FloatTensor,
        video_grid_thw: torch.LongTensor | None = None,
    ):
        return self.get_image_features(pixel_values_videos, video_grid_thw)

    def embed_und_tokens(
        self,
        input_ids: torch.Tensor,
        *,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        visual_memory_pixel_values_videos: torch.Tensor | None = None,
        visual_memory_video_grid_thw: torch.Tensor | None = None,
        visual_memory_pose_delta: torch.Tensor | None = None,
        visual_memory_frame_gaps: torch.Tensor | None = None,
        visual_memory_global_step: int | None = None,
        visual_memory_image_counts_per_sample: torch.Tensor | None = None,
        visual_memory_view_indices: torch.Tensor | None = None,
        visual_memory_sample_indices: torch.Tensor | None = None,
        visual_memory_state_embeds: torch.Tensor | None = None,
        geometry_inputs_embeds: torch.Tensor | None = None,
        geometry_token_spans: torch.Tensor | None = None,
        cognitive_map_inputs_embeds: torch.Tensor | None = None,
        cognitive_map_token_spans: torch.Tensor | None = None,
    ) -> torch.Tensor:
        und_hidden = self.embed_tokens(input_ids)
        if self.vision_encoder is None or pixel_values is None or self.image_pad_token_id is None:
            if visual_memory_pixel_values_videos is not None:
                raise ValueError("Video/action flow visual_memory requires understander_vit_enabled=true")
            return self._replace_geometry_embeds(
                und_hidden,
                visual_memory_state_embeds=visual_memory_state_embeds,
                geometry_inputs_embeds=geometry_inputs_embeds,
                geometry_token_spans=geometry_token_spans,
                cognitive_map_inputs_embeds=cognitive_map_inputs_embeds,
                cognitive_map_token_spans=cognitive_map_token_spans,
            )

        image_embeds, _ = self.visual_memory.get_image_features(
            self,
            pixel_values,
            image_grid_thw,
            visual_memory_pixel_values_videos=visual_memory_pixel_values_videos,
            visual_memory_video_grid_thw=visual_memory_video_grid_thw,
            visual_memory_pose_delta=visual_memory_pose_delta,
            visual_memory_frame_gaps=visual_memory_frame_gaps,
            visual_memory_global_step=visual_memory_global_step,
            visual_memory_image_counts_per_sample=visual_memory_image_counts_per_sample,
            visual_memory_view_indices=visual_memory_view_indices,
            visual_memory_sample_indices=visual_memory_sample_indices,
        )
        image_embeds = torch.cat(list(image_embeds), dim=0)
        und_hidden = self.vlm_provider.scatter_image_features(
            input_ids=input_ids,
            inputs_embeds=und_hidden,
            image_features=image_embeds,
            image_token_id=self.image_pad_token_id,
        )
        return self._replace_geometry_embeds(
            und_hidden,
            visual_memory_state_embeds=visual_memory_state_embeds,
            geometry_inputs_embeds=geometry_inputs_embeds,
            geometry_token_spans=geometry_token_spans,
            cognitive_map_inputs_embeds=cognitive_map_inputs_embeds,
            cognitive_map_token_spans=cognitive_map_token_spans,
        )

    @staticmethod
    def _replace_geometry_embeds(
        und_hidden: torch.Tensor,
        *,
        geometry_inputs_embeds: torch.Tensor | None,
        geometry_token_spans: torch.Tensor | None,
        cognitive_map_inputs_embeds: torch.Tensor | None = None,
        cognitive_map_token_spans: torch.Tensor | None = None,
        visual_memory_state_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        replacements: list[tuple[torch.Tensor, torch.Tensor, str]] = []
        if geometry_inputs_embeds is not None:
            replacements.append((geometry_inputs_embeds, geometry_token_spans, "geometry_inputs_embeds"))
        if cognitive_map_inputs_embeds is not None:
            replacements.append(
                (cognitive_map_inputs_embeds, cognitive_map_token_spans, "cognitive_map_inputs_embeds")
            )
        if visual_memory_state_embeds is not None:
            raise ValueError("Historical proprio token embeddings have been removed")
        if not replacements:
            return und_hidden
        out = und_hidden.clone()
        for embeds, spans, name in replacements:
            geom = embeds
            if geom.ndim == 3:
                if geom.shape[0] != 1:
                    raise ValueError("Video/action flow MoT packs one sample per forward_tokens call.")
                geom = geom[0]
            if spans is None:
                raise ValueError(f"{name} requires a matching token span")
            span = spans
            if span.ndim == 2:
                if span.shape[0] != 1:
                    raise ValueError("Video/action flow MoT packs one sample per forward_tokens call.")
                span = span[0]
            start = int(span[0].item())
            end = int(span[1].item())
            if start < 0 or end <= start or end > int(out.shape[0]):
                raise ValueError(f"Invalid token span ({start}, {end}) for und length {out.shape[0]}")
            expected = end - start
            if int(geom.shape[0]) != expected:
                raise ValueError(f"{name} length {geom.shape[0]} must match replaced span length {expected}")
            out[start:end] = geom.to(device=out.device, dtype=out.dtype)
        return out

    def forward_und_layer(
        self,
        layer: nn.Module,
        und_seq: torch.Tensor,
        *,
        condition_attn: nn.Module,
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
        cached_und_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        context=None,
        layer_idx: int = 0,
        insulate_action_gradients: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        if cached_und_kv is not None:
            return und_seq, cached_und_kv

        def run(current_layer, hidden):
            return self._forward_und_layer_body(
                current_layer, hidden, condition_attn=condition_attn,
                rotary_emb=rotary_emb, context=context, layer_idx=layer_idx,
                insulate_action_gradients=insulate_action_gradients,
            )

        return call_decoder_layer(layer, und_seq, run)

    def _forward_und_layer_body(
        self, layer, und_seq, *, condition_attn, rotary_emb, context,
        layer_idx, insulate_action_gradients,
    ):
        if self.decoder_adapter is not None:
            hidden = und_seq.unsqueeze(0)
            output, kv = self.decoder_adapter.forward_prefix_layer(
                layer, hidden, context=context, position_embeddings=context["position_embeddings"],
            )
            if kv is None:
                normed = layer.input_layernorm(und_seq)
                if insulate_action_gradients:
                    normed = normed.detach()
                key, value = project_understander_condition_kv(
                    normed.to(dtype=condition_attn.add_k_proj.weight.dtype),
                    key_proj=getattr(condition_attn, "condition_k_proj", condition_attn.add_k_proj),
                    value_proj=getattr(condition_attn, "condition_v_proj", condition_attn.add_v_proj),
                    num_key_value_heads=condition_attn.num_key_value_heads,
                    head_dim=condition_attn.head_dim,
                    key_norm=condition_attn.norm_added_k,
                )
                key = apply_partial_rotary(key, rotary_emb[0].unsqueeze(1), rotary_emb[1].unsqueeze(1))
            else:
                key, value = (tensor[0].transpose(0, 1) for tensor in kv)
                if insulate_action_gradients:
                    key, value = key.detach(), value.detach()
            return self._prefix_output_with_visual(output, context, layer_idx), (key, value)
        if self.text_understander_type == "qwen3_5":
            return _forward_qwen35_und_layer(
                layer,
                und_seq,
                condition_attn=condition_attn,
                rotary_emb=rotary_emb,
                cached_und_kv=None,
                insulate_action_gradients=insulate_action_gradients,
            )
        output, kv = _forward_hf_qwen_und_layer(
            layer,
            und_seq,
            rotary_emb=rotary_emb,
            cached_und_kv=None,
        )
        if insulate_action_gradients:
            kv = tuple(tensor.detach() for tensor in kv)
        return output, kv

    @staticmethod
    def _prefix_output_with_visual(output, context, layer_idx):
        deepstack = context.get("deepstack_visual_embeds")
        visual_mask = context.get("deepstack_visual_pos_masks", context.get("visual_pos_masks"))
        if deepstack is not None and layer_idx < len(deepstack) and visual_mask is not None:
            output = output.clone()
            output[visual_mask] += deepstack[layer_idx].to(output)
        return output[0]

    def joint_prefix_mask(self, layer, und_seq, context):
        positions = torch.arange(len(und_seq), device=und_seq.device)
        if self.decoder_adapter is None:
            return (positions[None, :] <= positions[:, None])[None]
        return self.decoder_adapter.prefix_attention_mask(layer, context, positions)

    def joint_prefix_qkv(self, layer, und_seq, *, rotary_emb, context):
        if getattr(layer, "block_type", None) == "linear_attention":
            raise ValueError("Video/action joint attention requires full-attention prefix layers")
        if self.decoder_adapter is None:
            return _native_prefix_qkv(layer, und_seq, rotary_emb)
        attn = layer.self_attn
        if getattr(attn, "attn_logit_softcapping", None) or getattr(attn.config, "attn_logit_softcapping", None):
            raise ValueError("Video/action joint attention does not support prefix attention softcapping")
        if self.training and getattr(attn, "attention_dropout", 0):
            raise ValueError("Video/action joint attention requires zero attention dropout")
        query, key, value = self.decoder_adapter.compute_qkv(layer, und_seq.unsqueeze(0), context["position_embeddings"])
        generator_scale = attn.head_dim ** -0.5
        if attn.scaling != generator_scale:
            query = query * (attn.scaling / generator_scale)
        return query[0].transpose(0, 1), key[0].transpose(0, 1), value[0].transpose(0, 1), None

    def finish_joint_prefix(self, layer, und_seq, attention_output, *, gate, context, layer_idx):
        if self.decoder_adapter is None:
            return _native_prefix_output(layer, und_seq, attention_output, gate)
        decoder = self.decoder_adapter
        residual = und_seq.unsqueeze(0) + decoder.attention_output(layer, attention_output.flatten(-2).unsqueeze(0))
        output = residual + decoder.mlp(layer, decoder.post_attention_norm(layer, residual))
        return self._prefix_output_with_visual(output, context, layer_idx)


class MoTGenerator(nn.Module):
    """Generation stream and action/video denoising head."""

    def configure_generator_memory(self, config) -> None:
        normalized = normalize_generator_memory_config(config)
        if self.generator_memory is not None:
            if self.generator_memory.config != normalized:
                raise ValueError("Generator memory structure is checkpoint-owned; export a new initialization checkpoint")
            return
        self.generator_memory = None if normalized["type"] == "none" else TTTGeneratorMemory(
            normalized, num_layers=len(self.layers), hidden_size=self.config.hidden_size,
            initializer_std=0.02, device=self.proj_in.weight.device, dtype=self.proj_in.weight.dtype,
        )

    def __init__(
        self,
        source: nn.Module | None = None,
        *,
        config: SimpleNamespace | None = None,
        layers: nn.ModuleList | None = None,
    ) -> None:
        super().__init__()
        self.generator_memory = None
        if source is not None:
            self.config = source.config
            selection = operator_selection_from_config(source.config, "mot_attention", default=ATTENTION_SCALED_DOT_PRODUCT_SDPA)
            self.layers = nn.ModuleList(
                MoTGenLayer(layer, mot_attention=selection)
                for layer in source.layers
            )
            self.norm_moe_gen = source.norm_moe_gen
            self.proj_in = source.proj_in
            self.proj_out = source.proj_out
            self.time_proj = source.time_proj
            self.time_embedder = source.time_embedder
            self.action_gen = source.action_gen
            self.action_dim = source.action_dim
            self.latent_action_enabled = bool(getattr(source, "latent_action_enabled", False))
            self.action_factorization_enabled = bool(getattr(source, "action_factorization_enabled", False))
            self.latent_action_dim = int(getattr(source, "latent_action_dim", 64))
            self.mobility_action_dim = int(getattr(source, "mobility_action_dim", self.action_dim or 1))
            self.manipulation_action_dim = int(getattr(source, "manipulation_action_dim", self.action_dim or 1))
            self.num_embodiment_domains = source.num_embodiment_domains
            if self.action_gen:
                self.action_proj_in = source.action_proj_in
                self.action_proj_out = source.action_proj_out
                self.action_modality_embed = source.action_modality_embed
            if self.latent_action_enabled:
                self.latent_action_proj_in = source.latent_action_proj_in
                self.latent_action_proj_out = source.latent_action_proj_out
                self.latent_action_modality_embed = source.latent_action_modality_embed
            if self.action_factorization_enabled:
                self.mobility_action_proj_in = source.mobility_action_proj_in
                self.mobility_action_proj_out = source.mobility_action_proj_out
                self.mobility_action_modality_embed = source.mobility_action_modality_embed
                self.manipulation_action_proj_in = source.manipulation_action_proj_in
                self.manipulation_action_proj_out = source.manipulation_action_proj_out
                self.manipulation_action_modality_embed = source.manipulation_action_modality_embed
            if hasattr(source, "audio_proj_in"):
                self.audio_proj_in = source.audio_proj_in
                self.audio_proj_out = source.audio_proj_out
                self.audio_modality_embed = source.audio_modality_embed
            return

        if config is None or layers is None:
            raise ValueError("MoTGenerator requires either source or config+layers.")

        self.config = config
        selection = operator_selection_from_config(config, "mot_attention", default=ATTENTION_SCALED_DOT_PRODUCT_SDPA)
        self.layers = nn.ModuleList(
            MoTGenLayer(layer, mot_attention=selection)
            for layer in layers
        )
        self.norm_moe_gen = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, elementwise_affine=True, bias=False)
        self.proj_in = nn.Linear(config.patch_latent_dim, config.hidden_size, bias=True)
        self.proj_out = nn.Linear(config.hidden_size, config.patch_latent_dim, bias=True)
        self.time_proj = Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=0)
        self.time_embedder = TimestepEmbedding(in_channels=256, time_embed_dim=config.hidden_size)
        self.action_gen = bool(config.action_gen)
        self.action_dim = config.action_dim
        self.latent_action_enabled = bool(getattr(config, "latent_action_enabled", False))
        self.action_factorization_enabled = bool(getattr(config, "action_factorization_enabled", False))
        self.latent_action_dim = int(getattr(config, "latent_action_dim", 64))
        self.mobility_action_dim = int(getattr(config, "mobility_action_dim", self.action_dim or 1))
        self.manipulation_action_dim = int(getattr(config, "manipulation_action_dim", self.action_dim or 1))
        self.num_embodiment_domains = int(config.num_embodiment_domains)
        if self.action_gen:
            if self.action_dim is None:
                raise ValueError("`action_dim` must be provided when `action_gen=True`.")
            self.action_proj_in = DomainAwareLinear(self.action_dim, config.hidden_size, self.num_embodiment_domains)
            self.action_proj_out = DomainAwareLinear(config.hidden_size, self.action_dim, self.num_embodiment_domains)
            self.action_modality_embed = nn.Parameter(torch.zeros(config.hidden_size))
        if self.latent_action_enabled:
            self.latent_action_proj_in = nn.Linear(self.latent_action_dim, config.hidden_size, bias=True)
            self.latent_action_proj_out = nn.Linear(config.hidden_size, self.latent_action_dim, bias=True)
            self.latent_action_modality_embed = nn.Parameter(torch.zeros(config.hidden_size))
        if self.action_factorization_enabled:
            self.mobility_action_proj_in = DomainAwareLinear(
                self.mobility_action_dim,
                config.hidden_size,
                self.num_embodiment_domains,
            )
            self.mobility_action_proj_out = DomainAwareLinear(
                config.hidden_size,
                self.mobility_action_dim,
                self.num_embodiment_domains,
            )
            self.mobility_action_modality_embed = nn.Parameter(torch.zeros(config.hidden_size))
            self.manipulation_action_proj_in = DomainAwareLinear(
                self.manipulation_action_dim,
                config.hidden_size,
                self.num_embodiment_domains,
            )
            self.manipulation_action_proj_out = DomainAwareLinear(
                config.hidden_size,
                self.manipulation_action_dim,
                self.num_embodiment_domains,
            )
            self.manipulation_action_modality_embed = nn.Parameter(torch.zeros(config.hidden_size))
        if bool(config.sound_gen):
            if config.sound_dim is None:
                raise ValueError("`sound_dim` must be provided when `sound_gen=True`.")
            self.audio_proj_in = nn.Linear(config.sound_dim, config.hidden_size, bias=True)
            self.audio_proj_out = nn.Linear(config.hidden_size, config.sound_dim, bias=True)
            self.audio_modality_embed = nn.Parameter(torch.zeros(config.hidden_size))
        self.state_proj = (
            nn.Linear(config.max_state_dim, config.hidden_size)
            if uses_gen_state(config.state_input_mode) else None
        )

    def _apply_timestep_embeds_to_noisy_tokens(
        self,
        packed_tokens: torch.Tensor,
        packed_timestep_embeds: torch.Tensor,
        noisy_frame_indexes: list[torch.Tensor],
        token_shapes: list[tuple[int, ...]],
    ) -> torch.Tensor:
        start_noisy_index = 0
        flattened_noisy_frame_indexes: list[torch.Tensor] = []
        for noisy_indexes_i, token_shape_i in zip(noisy_frame_indexes, token_shapes):
            spatial_numel_i = math.prod(token_shape_i[1:])
            spatial_indexes_i = torch.arange(spatial_numel_i, device=packed_tokens.device)
            frame_offsets = (noisy_indexes_i * spatial_numel_i).unsqueeze(-1) + spatial_indexes_i + start_noisy_index
            flattened_noisy_frame_indexes.append(frame_offsets.flatten())
            start_noisy_index += token_shape_i[0] * spatial_numel_i
        if not flattened_noisy_frame_indexes or all(t.numel() == 0 for t in flattened_noisy_frame_indexes):
            return packed_tokens
        flattened = torch.cat(flattened_noisy_frame_indexes, dim=0).unsqueeze(-1).expand(-1, packed_tokens.shape[1])
        return packed_tokens.scatter_add(dim=0, index=flattened, src=packed_timestep_embeds)

    def _patchify_and_pack_latents(
        self,
        tokens_vision: list[torch.Tensor],
    ) -> tuple[torch.Tensor, list[tuple[int, int, int]]]:
        p = self.config.latent_patch_size
        latent_channel = self.config.latent_channel
        packed_latent: list[torch.Tensor] = []
        original_latent_shapes: list[tuple[int, int, int]] = []
        for latent in tokens_vision:
            latent = latent.squeeze(0)
            _, t_actual, h_actual, w_actual = latent.shape
            original_latent_shapes.append((t_actual, h_actual, w_actual))
            h_padded = ((h_actual + p - 1) // p) * p
            w_padded = ((w_actual + p - 1) // p) * p
            if h_padded != h_actual or w_padded != w_actual:
                padded = torch.zeros(
                    (latent_channel, t_actual, h_padded, w_padded),
                    device=latent.device,
                    dtype=latent.dtype,
                )
                padded[:, :, :h_actual, :w_actual] = latent
                latent = padded
            h_patches = h_padded // p
            w_patches = w_padded // p
            latent = latent.reshape(latent_channel, t_actual, h_patches, p, w_patches, p)
            latent = torch.einsum("cthpwq->thwpqc", latent).reshape(-1, p * p * latent_channel)
            packed_latent.append(latent)
        return torch.cat(packed_latent, dim=0), original_latent_shapes

    def _unpatchify_and_unpack_latents(
        self,
        packed_mse_preds: torch.Tensor,
        token_shapes_vision: list[tuple[int, int, int]],
        noisy_frame_indexes_vision: list[torch.Tensor],
        original_latent_shapes: list[tuple[int, int, int]],
    ) -> list[torch.Tensor]:
        p = self.config.latent_patch_size
        latent_channel = self.config.latent_channel
        unpatchified_latents: list[torch.Tensor] = []
        start_idx = 0
        for token_shape, noisy_frame_indexes, original_shape in zip(
            token_shapes_vision,
            noisy_frame_indexes_vision,
            original_latent_shapes,
        ):
            t_c = token_shape[0]
            _, h_orig, w_orig = original_shape
            h_padded = ((h_orig + p - 1) // p) * p
            w_padded = ((w_orig + p - 1) // p) * p
            h_patches = h_padded // p
            w_patches = w_padded // p
            t_n = len(noisy_frame_indexes)
            output_tensor = torch.zeros(
                (latent_channel, t_c, h_orig, w_orig),
                device=packed_mse_preds.device,
                dtype=packed_mse_preds.dtype,
            )
            num_patches = t_n * h_patches * w_patches
            if num_patches > 0:
                end_idx = start_idx + num_patches
                latent_patches = packed_mse_preds[start_idx:end_idx]
                latent_patches = latent_patches.reshape(t_n, h_patches, w_patches, p, p, latent_channel)
                latent = torch.einsum("thwpqc->cthpwq", latent_patches)
                latent = latent.reshape(latent_channel, t_n, h_patches * p, w_patches * p)
                latent = latent[:, :, :h_orig, :w_orig]
                output_tensor[:, noisy_frame_indexes] = latent
                start_idx = end_idx
            unpatchified_latents.append(output_tensor.unsqueeze(0))
        return unpatchified_latents

    def _pack_action_latents(
        self,
        tokens_action: list[torch.Tensor],
        token_shapes_action: list[tuple[int, int, int]],
        domain_ids_action: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        packed: list[torch.Tensor] = []
        domain_ids: list[torch.Tensor] = []
        for action, shape, domain_id in zip(tokens_action, token_shapes_action, domain_ids_action):
            token_count = shape[0]
            packed.append(action[:token_count])
            domain_ids.append(domain_id.reshape(1).expand(token_count))
        return torch.cat(packed, dim=0), torch.cat(domain_ids, dim=0)

    @staticmethod
    def _pack_simple_tokens(
        tokens: list[torch.Tensor],
        token_shapes: list[tuple[int, int, int]],
    ) -> torch.Tensor:
        packed: list[torch.Tensor] = []
        for token, shape in zip(tokens, token_shapes):
            token_count = shape[0]
            packed.append(token[:token_count])
        return torch.cat(packed, dim=0)

    @staticmethod
    def _unpack_simple_tokens(
        packed_preds: torch.Tensor,
        token_shapes: list[tuple[int, int, int]],
        noisy_frame_indexes: list[torch.Tensor],
        output_dim: int,
    ) -> list[torch.Tensor]:
        unpacked: list[torch.Tensor] = []
        start_idx = 0
        for shape, noisy_idxs in zip(token_shapes, noisy_frame_indexes):
            action_steps = shape[0]
            output = torch.zeros((action_steps, output_dim), device=packed_preds.device, dtype=packed_preds.dtype)
            t_noisy = len(noisy_idxs)
            if t_noisy > 0:
                output[noisy_idxs] = packed_preds[start_idx : start_idx + t_noisy]
                start_idx += t_noisy
            unpacked.append(output)
        return unpacked

    def _unpack_action_latents(
        self,
        packed_preds: torch.Tensor,
        token_shapes_action: list[tuple[int, int, int]],
        noisy_frame_indexes_action: list[torch.Tensor],
        output_dim: int | None = None,
    ) -> list[torch.Tensor]:
        unpacked: list[torch.Tensor] = []
        start_idx = 0
        resolved_output_dim = self.action_dim if output_dim is None else int(output_dim)
        for shape, noisy_idxs in zip(token_shapes_action, noisy_frame_indexes_action):
            action_steps = shape[0]
            output = torch.zeros(
                (action_steps, resolved_output_dim),
                device=packed_preds.device,
                dtype=packed_preds.dtype,
            )
            t_noisy = len(noisy_idxs)
            if t_noisy > 0:
                output[noisy_idxs] = packed_preds[start_idx : start_idx + t_noisy]
                start_idx += t_noisy
            unpacked.append(output)
        return unpacked

    @staticmethod
    def _joint_layer(und_seq, gen_seq, *, understander, und_layer, gen_layer, context, layer_idx,
                     rotary_und, rotary_gen, generator_mask, gen_token_type_ids):
        def paired_forward(layer, hidden):
            query, key, value, gate = understander.joint_prefix_qkv(layer, hidden, rotary_emb=rotary_und, context=context)
            prefix_mask = understander.joint_prefix_mask(layer, hidden, context)
            empty_rows = ~prefix_mask.any(dim=-1)
            # An all-masked prefix row averages prefix values in the native finite-mask softmax.
            query = query.masked_fill(empty_rows[0, :, None, None], 0)
            prefix_visibility = nn.functional.pad(prefix_mask | empty_rows.unsqueeze(-1), (0, gen_seq.shape[0]))
            gen_output, prefix_attention = gen_layer(
                gen_seq, und_kv=(key, value), prefix_query=query, rotary_emb=rotary_gen,
                joint_mask=torch.cat((prefix_visibility, generator_mask), dim=1), gen_token_type_ids=gen_token_type_ids,
            )
            und_output = understander.finish_joint_prefix(
                layer, hidden, prefix_attention, gate=gate, context=context, layer_idx=layer_idx,
            )
            return und_output, gen_output

        return call_decoder_layer(und_layer, und_seq, paired_forward)

    def forward_tokens(
        self,
        *,
        understander: MoTUnderstander,
        input_ids: torch.Tensor,
        text_indexes: torch.Tensor,
        position_ids: torch.Tensor,
        und_len: int,
        sequence_length: int,
        vision_tokens: list[torch.Tensor],
        vision_token_shapes: list[tuple[int, int, int]],
        vision_sequence_indexes: torch.Tensor,
        vision_mse_loss_indexes: torch.Tensor,
        vision_timesteps: torch.Tensor,
        vision_noisy_frame_indexes: list[torch.Tensor],
        state_tokens: torch.Tensor | None = None,
        state_sequence_indexes: torch.Tensor | None = None,
        sound_tokens: list[torch.Tensor] | None = None,
        sound_token_shapes: list[tuple[int, int, int]] | None = None,
        sound_sequence_indexes: torch.Tensor | None = None,
        sound_mse_loss_indexes: torch.Tensor | None = None,
        sound_timesteps: torch.Tensor | None = None,
        sound_noisy_frame_indexes: list[torch.Tensor] | None = None,
        action_tokens: list[torch.Tensor] | None = None,
        action_token_shapes: list[tuple[int, int, int]] | None = None,
        action_sequence_indexes: torch.Tensor | None = None,
        action_mse_loss_indexes: torch.Tensor | None = None,
        action_timesteps: torch.Tensor | None = None,
        action_noisy_frame_indexes: list[torch.Tensor] | None = None,
        action_domain_ids: list[torch.Tensor] | None = None,
        latent_action_tokens: list[torch.Tensor] | None = None,
        latent_action_token_shapes: list[tuple[int, int, int]] | None = None,
        latent_action_sequence_indexes: torch.Tensor | None = None,
        latent_action_mse_loss_indexes: torch.Tensor | None = None,
        latent_action_timesteps: torch.Tensor | None = None,
        latent_action_noisy_frame_indexes: list[torch.Tensor] | None = None,
        mobility_action_tokens: list[torch.Tensor] | None = None,
        mobility_action_token_shapes: list[tuple[int, int, int]] | None = None,
        mobility_action_sequence_indexes: torch.Tensor | None = None,
        mobility_action_mse_loss_indexes: torch.Tensor | None = None,
        mobility_action_timesteps: torch.Tensor | None = None,
        mobility_action_noisy_frame_indexes: list[torch.Tensor] | None = None,
        mobility_action_domain_ids: list[torch.Tensor] | None = None,
        manipulation_action_tokens: list[torch.Tensor] | None = None,
        manipulation_action_token_shapes: list[tuple[int, int, int]] | None = None,
        manipulation_action_sequence_indexes: torch.Tensor | None = None,
        manipulation_action_mse_loss_indexes: torch.Tensor | None = None,
        manipulation_action_timesteps: torch.Tensor | None = None,
        manipulation_action_noisy_frame_indexes: list[torch.Tensor] | None = None,
        manipulation_action_domain_ids: list[torch.Tensor] | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
        understander_position_ids: torch.Tensor | None = None,
        visual_memory_pixel_values_videos: torch.Tensor | None = None,
        visual_memory_video_grid_thw: torch.Tensor | None = None,
        visual_memory_pose_delta: torch.Tensor | None = None,
        visual_memory_frame_gaps: torch.Tensor | None = None,
        visual_memory_global_step: int | None = None,
        visual_memory_image_counts_per_sample: torch.Tensor | None = None,
        visual_memory_view_indices: torch.Tensor | None = None,
        visual_memory_sample_indices: torch.Tensor | None = None,
        visual_memory_state_embeds: torch.Tensor | None = None,
        geometry_inputs_embeds: torch.Tensor | None = None,
        geometry_token_spans: torch.Tensor | None = None,
        cognitive_map_inputs_embeds: torch.Tensor | None = None,
        cognitive_map_token_spans: torch.Tensor | None = None,
        und_ar_mask: torch.Tensor | None = None,
        und_pad_mask: torch.Tensor | None = None,
        gen_attn_mask: torch.Tensor | None = None,
        gen_block_threshold: int = 1,
        und_kv_cache: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        return_und_kv_cache: bool = False,
        return_und_output: bool = False,
        insulate_action_gradients: bool = False,
        memory_context: GeneratorMemoryContext | None = None,
    ) -> tuple:
        del sound_tokens, sound_token_shapes, sound_sequence_indexes
        del sound_mse_loss_indexes, sound_timesteps, sound_noisy_frame_indexes
        has_action = action_tokens is not None and action_sequence_indexes is not None
        has_latent_action = latent_action_tokens is not None and latent_action_sequence_indexes is not None
        has_mobility_action = mobility_action_tokens is not None and mobility_action_sequence_indexes is not None
        has_manipulation_action = (
            manipulation_action_tokens is not None and manipulation_action_sequence_indexes is not None
        )
        if has_latent_action and not self.latent_action_enabled:
            raise ValueError("latent_action_tokens require a generator exported with latent-action support")
        if has_mobility_action != has_manipulation_action:
            raise ValueError("factorized action generation requires both mobility and manipulation streams")
        if (has_mobility_action or has_manipulation_action) and not self.action_factorization_enabled:
            raise ValueError("factorized action tokens require a generator exported with action_factorization support")

        context = None
        if und_kv_cache is not None and not return_und_output:
            und_hidden = self.proj_in.weight.new_zeros((und_len, understander.config.hidden_size))
        else:
            und_hidden, context = understander.prepare_und_inputs(
                input_ids,
                token_type_ids=token_type_ids,
                position_ids=understander_position_ids,
                attention_mask=und_pad_mask,
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                visual_memory_pixel_values_videos=visual_memory_pixel_values_videos,
                visual_memory_video_grid_thw=visual_memory_video_grid_thw,
                visual_memory_pose_delta=visual_memory_pose_delta,
                visual_memory_frame_gaps=visual_memory_frame_gaps,
                visual_memory_global_step=visual_memory_global_step,
                visual_memory_image_counts_per_sample=visual_memory_image_counts_per_sample,
                visual_memory_view_indices=visual_memory_view_indices,
                visual_memory_sample_indices=visual_memory_sample_indices,
                visual_memory_state_embeds=visual_memory_state_embeds,
                geometry_inputs_embeds=geometry_inputs_embeds,
                geometry_token_spans=geometry_token_spans,
                cognitive_map_inputs_embeds=cognitive_map_inputs_embeds,
                cognitive_map_token_spans=cognitive_map_token_spans,
            )
        target_dtype = self.proj_in.weight.dtype
        hidden_states = self.proj_in.weight.new_zeros(size=(sequence_length, self.config.hidden_size))
        if input_ids.numel() != und_len or text_indexes.numel() != und_len:
            raise ValueError("Packed prefix token count must match und_len")
        if state_tokens is not None:
            if self.state_proj is None:
                raise ValueError("Numeric generator state requires state_input_mode='gen' or 'both'")
            if state_sequence_indexes is None or state_sequence_indexes.numel() != 1:
                raise ValueError("Numeric generator state requires one packed condition token")
            hidden_states[state_sequence_indexes] = self.state_proj(
                state_tokens.to(device=self.state_proj.weight.device, dtype=self.state_proj.weight.dtype)
            )

        packed_tokens_vision, original_latent_shapes = self._patchify_and_pack_latents(vision_tokens)
        packed_tokens_vision = self.proj_in(packed_tokens_vision.to(target_dtype))
        if vision_timesteps.numel() > 0:
            timesteps_vision = vision_timesteps * self.config.timestep_scale
            timestep_embeds_vision = self.time_embedder(self.time_proj(timesteps_vision))
            timestep_embeds_vision = timestep_embeds_vision.to(target_dtype)
            packed_tokens_vision = self._apply_timestep_embeds_to_noisy_tokens(
                packed_tokens=packed_tokens_vision,
                packed_timestep_embeds=timestep_embeds_vision,
                noisy_frame_indexes=vision_noisy_frame_indexes,
                token_shapes=vision_token_shapes,
            )
        hidden_states[vision_sequence_indexes] = packed_tokens_vision

        if has_latent_action:
            packed_tokens_latent_action = self._pack_simple_tokens(
                latent_action_tokens,
                latent_action_token_shapes,
            ).to(target_dtype)
            packed_tokens_latent_action = self.latent_action_proj_in(packed_tokens_latent_action)
            packed_tokens_latent_action = packed_tokens_latent_action + self.latent_action_modality_embed
            if latent_action_timesteps is not None and latent_action_mse_loss_indexes.numel() > 0:
                timesteps_latent_action = latent_action_timesteps * self.config.timestep_scale
                timestep_embeds_latent_action = self.time_embedder(self.time_proj(timesteps_latent_action))
                timestep_embeds_latent_action = timestep_embeds_latent_action.to(target_dtype)
                packed_tokens_latent_action = self._apply_timestep_embeds_to_noisy_tokens(
                    packed_tokens=packed_tokens_latent_action,
                    packed_timestep_embeds=timestep_embeds_latent_action,
                    noisy_frame_indexes=latent_action_noisy_frame_indexes,
                    token_shapes=latent_action_token_shapes,
                )
            hidden_states[latent_action_sequence_indexes] = packed_tokens_latent_action

        if has_action:
            packed_tokens_action, per_token_domain_ids = self._pack_action_latents(
                action_tokens,
                action_token_shapes,
                action_domain_ids,
            )
            packed_tokens_action = packed_tokens_action.to(target_dtype)
            per_token_domain_ids = per_token_domain_ids.to(device=packed_tokens_action.device)
            packed_tokens_action = self.action_proj_in(packed_tokens_action, per_token_domain_ids)
            packed_tokens_action = packed_tokens_action + self.action_modality_embed
            if action_timesteps is not None and action_mse_loss_indexes.numel() > 0:
                timesteps_action = action_timesteps * self.config.timestep_scale
                timestep_embeds_action = self.time_embedder(self.time_proj(timesteps_action))
                timestep_embeds_action = timestep_embeds_action.to(target_dtype)
                packed_tokens_action = self._apply_timestep_embeds_to_noisy_tokens(
                    packed_tokens=packed_tokens_action,
                    packed_timestep_embeds=timestep_embeds_action,
                    noisy_frame_indexes=action_noisy_frame_indexes,
                    token_shapes=action_token_shapes,
                )
            hidden_states[action_sequence_indexes] = packed_tokens_action

        if has_mobility_action:
            packed_tokens_mobility, per_token_domain_ids = self._pack_action_latents(
                mobility_action_tokens,
                mobility_action_token_shapes,
                mobility_action_domain_ids,
            )
            packed_tokens_mobility = packed_tokens_mobility.to(target_dtype)
            per_token_domain_ids = per_token_domain_ids.to(device=packed_tokens_mobility.device)
            packed_tokens_mobility = self.mobility_action_proj_in(packed_tokens_mobility, per_token_domain_ids)
            packed_tokens_mobility = packed_tokens_mobility + self.mobility_action_modality_embed
            if mobility_action_timesteps is not None and mobility_action_mse_loss_indexes.numel() > 0:
                timesteps_mobility = mobility_action_timesteps * self.config.timestep_scale
                timestep_embeds_mobility = self.time_embedder(self.time_proj(timesteps_mobility))
                timestep_embeds_mobility = timestep_embeds_mobility.to(target_dtype)
                packed_tokens_mobility = self._apply_timestep_embeds_to_noisy_tokens(
                    packed_tokens=packed_tokens_mobility,
                    packed_timestep_embeds=timestep_embeds_mobility,
                    noisy_frame_indexes=mobility_action_noisy_frame_indexes,
                    token_shapes=mobility_action_token_shapes,
                )
            hidden_states[mobility_action_sequence_indexes] = packed_tokens_mobility

        if has_manipulation_action:
            packed_tokens_manipulation, per_token_domain_ids = self._pack_action_latents(
                manipulation_action_tokens,
                manipulation_action_token_shapes,
                manipulation_action_domain_ids,
            )
            packed_tokens_manipulation = packed_tokens_manipulation.to(target_dtype)
            per_token_domain_ids = per_token_domain_ids.to(device=packed_tokens_manipulation.device)
            packed_tokens_manipulation = self.manipulation_action_proj_in(
                packed_tokens_manipulation,
                per_token_domain_ids,
            )
            packed_tokens_manipulation = packed_tokens_manipulation + self.manipulation_action_modality_embed
            if manipulation_action_timesteps is not None and manipulation_action_mse_loss_indexes.numel() > 0:
                timesteps_manipulation = manipulation_action_timesteps * self.config.timestep_scale
                timestep_embeds_manipulation = self.time_embedder(self.time_proj(timesteps_manipulation))
                timestep_embeds_manipulation = timestep_embeds_manipulation.to(target_dtype)
                packed_tokens_manipulation = self._apply_timestep_embeds_to_noisy_tokens(
                    packed_tokens=packed_tokens_manipulation,
                    packed_timestep_embeds=timestep_embeds_manipulation,
                    noisy_frame_indexes=manipulation_action_noisy_frame_indexes,
                    token_shapes=manipulation_action_token_shapes,
                )
            hidden_states[manipulation_action_sequence_indexes] = packed_tokens_manipulation

        gen_token_type_ids = hidden_states.new_zeros((sequence_length - und_len,), dtype=torch.long)
        gen_token_type_ids[vision_sequence_indexes - und_len] = 0
        if has_latent_action:
            gen_token_type_ids[latent_action_sequence_indexes - und_len] = 1
        if has_action:
            gen_token_type_ids[action_sequence_indexes - und_len] = 2
        if has_mobility_action:
            gen_token_type_ids[mobility_action_sequence_indexes - und_len] = 3
        if has_manipulation_action:
            gen_token_type_ids[manipulation_action_sequence_indexes - und_len] = 4

        cos, sin = self.rotary_emb(
            position_ids=position_ids.unsqueeze(0) if position_ids.ndim == 1 else position_ids.unsqueeze(1),
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )
        cos = cos.squeeze(0)
        sin = sin.squeeze(0)
        und_seq = und_hidden
        gen_seq = hidden_states[und_len:]
        rotary_und = (cos[:und_len], sin[:und_len])
        rotary_gen = (cos[und_len:], sin[und_len:])
        if und_ar_mask is not None:
            und_ar_mask = und_ar_mask.to(device=hidden_states.device)
            if und_ar_mask.ndim == 2:
                if und_ar_mask.shape[0] != 1:
                    raise ValueError("Video/action flow MoT runtime currently packs one sample per forward_tokens call.")
                und_ar_mask = und_ar_mask[0]
            if und_ar_mask.shape[0] != und_len:
                raise ValueError(
                    f"Video/action flow und_ar_mask length must match und_len={und_len}, got {tuple(und_ar_mask.shape)}"
                )
        if und_pad_mask is not None:
            und_pad_mask = und_pad_mask.to(device=hidden_states.device)
            if und_pad_mask.ndim == 2:
                if und_pad_mask.shape[0] != 1:
                    raise ValueError("Video/action flow MoT runtime currently packs one sample per forward_tokens call.")
                und_pad_mask = und_pad_mask[0]
            if und_pad_mask.shape[0] != und_len:
                raise ValueError(
                    f"Video/action flow und_pad_mask length must match und_len={und_len}, got {tuple(und_pad_mask.shape)}"
                )
        if gen_attn_mask is not None:
            gen_attn_mask = gen_attn_mask.to(device=hidden_states.device, dtype=torch.bool)
            if gen_attn_mask.ndim == 2:
                gen_attn_mask = gen_attn_mask.unsqueeze(0)
            gen_len = int(sequence_length) - int(und_len)
            if gen_attn_mask.shape[-2:] != (gen_len, gen_len):
                raise ValueError(
                    f"Video/action flow gen_attn_mask must end with ({gen_len}, {gen_len}), "
                    f"got {tuple(gen_attn_mask.shape)}"
                )
            if gen_attn_mask.ndim != 3 or gen_attn_mask.shape[0] != 1:
                raise ValueError(
                    "Video/action flow MoT runtime currently packs one sample per forward_tokens call; "
                    f"gen_attn_mask must be [1,{gen_len},{gen_len}], got {tuple(gen_attn_mask.shape)}"
                )

        memory = getattr(self, "generator_memory", None)
        register_count = 0
        update_mask = None
        if memory is not None and memory_context is not None and not memory_context.memory_bypass:
            registers = memory.prefix_tokens(gen_seq.unsqueeze(0), memory_context).squeeze(0)
            register_count = registers.shape[0]
            gen_len = gen_seq.shape[0]
            # Only keys visible to every query may update shared fast weights.
            # Register queries use that same closed subset, so they cannot relay
            # a future block or later modality around the original visibility.
            if gen_attn_mask is not None:
                shared_keys = gen_attn_mask.all(dim=1)
                expanded = torch.ones((1, gen_len + register_count, gen_len + register_count),
                                      dtype=torch.bool, device=gen_seq.device)
                expanded[:, register_count:, register_count:] = gen_attn_mask
                expanded[:, :register_count, register_count:] = shared_keys[:, None, :]
                gen_attn_mask = expanded
                update_mask = torch.cat((torch.ones((1, register_count), dtype=torch.bool, device=gen_seq.device), shared_keys), dim=1)
            gen_seq = torch.cat((registers, gen_seq), dim=0)
            rotary_gen = (torch.cat((torch.ones_like(rotary_gen[0][:1]).expand(register_count, -1), rotary_gen[0])),
                          torch.cat((torch.zeros_like(rotary_gen[1][:1]).expand(register_count, -1), rotary_gen[1])))
            gen_token_type_ids = torch.cat((gen_token_type_ids.new_full((register_count,), -1), gen_token_type_ids))

        use_cache_path = und_kv_cache is not None or return_und_kv_cache
        joint = getattr(self.config, "training_attention_execution", "split") == "joint"
        if joint and insulate_action_gradients:
            raise ValueError("Joint training attention does not support knowledge insulation")
        joint = joint and not use_cache_path
        if joint:
            if memory is not None or self.layers[0].mot_attention == ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2:
                raise ValueError("Video/action joint training attention requires eager or SDPA attention and no generator memory")
            generator_mask = build_mot_generator_attention_mask(
                und_len=und_len, gen_len=gen_seq.shape[0], und_ar_mask=und_ar_mask,
                und_pad_mask=und_pad_mask, gen_attn_mask=gen_attn_mask, gen_block_threshold=gen_block_threshold,
                device=gen_seq.device,
            )
            if generator_mask is None:
                generator_mask = torch.ones((1, gen_seq.shape[0], sequence_length), device=gen_seq.device, dtype=torch.bool)
        new_kv_cache: list[tuple[torch.Tensor, torch.Tensor]] | None = [] if return_und_kv_cache else None

        for layer_idx, (und_layer, gen_layer) in enumerate(zip(understander.layers, self.layers, strict=True)):
            if joint:
                step = partial(
                    self._joint_layer, understander=understander, und_layer=und_layer, gen_layer=gen_layer,
                    context=context, layer_idx=layer_idx, rotary_und=rotary_und, rotary_gen=rotary_gen,
                    generator_mask=generator_mask, gen_token_type_ids=gen_token_type_ids,
                )
                if torch.is_grad_enabled() and understander.gradient_checkpointing:
                    und_seq, gen_seq = checkpoint(step, und_seq, gen_seq, use_reentrant=False)
                else:
                    und_seq, gen_seq = step(und_seq, gen_seq)
                continue
            memory_hook = None
            if memory is not None and memory_context is not None:
                def memory_hook(hidden, index=layer_idx, _memory_context=memory_context):
                    return memory.after_attention(
                        hidden.unsqueeze(0), index,
                        token_mask=_memory_context.active_mask[:, None].expand(1, hidden.shape[0]),
                        update_token_mask=update_mask, context=_memory_context,
                    ).squeeze(0)
            cached_kv = und_kv_cache[layer_idx] if und_kv_cache is not None else None
            if use_cache_path:
                und_seq, layer_kv = understander.forward_und_layer(
                    und_layer,
                    und_seq,
                    condition_attn=gen_layer.self_attn,
                    rotary_emb=rotary_und,
                    cached_und_kv=cached_kv,
                    context=context,
                    layer_idx=layer_idx,
                    insulate_action_gradients=insulate_action_gradients,
                )
                gen_seq = gen_layer(
                    gen_seq,
                    und_kv=layer_kv,
                    rotary_emb=rotary_gen,
                    und_ar_mask=und_ar_mask,
                    und_pad_mask=und_pad_mask,
                    gen_attn_mask=gen_attn_mask,
                    gen_token_type_ids=gen_token_type_ids,
                    gen_block_threshold=gen_block_threshold,
                    after_attention=memory_hook,
                )
                if new_kv_cache is not None:
                    new_kv_cache.append(layer_kv)
            elif torch.is_grad_enabled() and understander.gradient_checkpointing:
                def _layer_forward(
                    und: torch.Tensor,
                    gen: torch.Tensor,
                    _und_layer=und_layer,
                    _gen_layer=gen_layer,
                    _layer_idx=layer_idx,
                    _memory_hook=memory_hook,
                    _memory_context=None,
                ):
                    und_out, layer_kv_inner = understander.forward_und_layer(
                        _und_layer,
                        und,
                        condition_attn=_gen_layer.self_attn,
                        rotary_emb=rotary_und,
                        context=context,
                        layer_idx=_layer_idx,
                        insulate_action_gradients=insulate_action_gradients,
                    )
                    gen_out = _gen_layer(
                        gen,
                        und_kv=layer_kv_inner,
                        rotary_emb=rotary_gen,
                        und_ar_mask=und_ar_mask,
                        und_pad_mask=und_pad_mask,
                        gen_attn_mask=gen_attn_mask,
                        gen_token_type_ids=gen_token_type_ids,
                        gen_block_threshold=gen_block_threshold,
                        after_attention=(
                            None if _memory_hook is None else
                            lambda hidden: _memory_hook(hidden, _memory_context=_memory_context)
                        ),
                    )
                    return und_out, gen_out

                if memory_context is None:
                    und_seq, gen_seq = checkpoint(_layer_forward, und_seq, gen_seq, use_reentrant=False)
                else:
                    def memory_layer(context, und, gen, _forward=_layer_forward):
                        return _forward(und, gen, _memory_context=context)
                    und_seq, gen_seq = memory_context.checkpoint_layer(memory_layer, und_seq, gen_seq, layer_idx=layer_idx)
            else:
                und_seq, layer_kv = understander.forward_und_layer(
                    und_layer,
                    und_seq,
                    condition_attn=gen_layer.self_attn,
                    rotary_emb=rotary_und,
                    context=context,
                    layer_idx=layer_idx,
                    insulate_action_gradients=insulate_action_gradients,
                )
                gen_seq = gen_layer(
                    gen_seq,
                    und_kv=layer_kv,
                    rotary_emb=rotary_gen,
                    und_ar_mask=und_ar_mask,
                    und_pad_mask=und_pad_mask,
                    gen_attn_mask=gen_attn_mask,
                    gen_token_type_ids=gen_token_type_ids,
                    gen_block_threshold=gen_block_threshold,
                    after_attention=memory_hook,
                )

        und_out = understander.norm(und_seq)
        gen_out = self.norm_moe_gen(gen_seq[register_count:])

        preds_vision_packed = self.proj_out(gen_out[vision_mse_loss_indexes - und_len])
        preds_vision = self._unpatchify_and_unpack_latents(
            preds_vision_packed,
            token_shapes_vision=vision_token_shapes,
            noisy_frame_indexes_vision=vision_noisy_frame_indexes,
            original_latent_shapes=original_latent_shapes,
        )

        preds_action: list[torch.Tensor] | None = None
        if has_action:
            per_noisy_domain_ids = [
                domain_id.reshape(1).expand(len(noisy_idxs))
                for domain_id, noisy_idxs in zip(action_domain_ids, action_noisy_frame_indexes)
            ]
            per_noisy_domain_ids = torch.cat(per_noisy_domain_ids, dim=0).to(device=gen_out.device)
            preds_action_packed = self.action_proj_out(
                gen_out[action_mse_loss_indexes - und_len],
                per_noisy_domain_ids,
            )
            preds_action = self._unpack_action_latents(
                preds_action_packed,
                action_token_shapes,
                action_noisy_frame_indexes,
            )

        preds_latent_action: list[torch.Tensor] | None = None
        if has_latent_action:
            preds_latent_action_packed = self.latent_action_proj_out(
                gen_out[latent_action_mse_loss_indexes - und_len],
            )
            preds_latent_action = self._unpack_simple_tokens(
                preds_latent_action_packed,
                latent_action_token_shapes,
                latent_action_noisy_frame_indexes,
                self.latent_action_dim,
            )

        preds_mobility_action: list[torch.Tensor] | None = None
        if has_mobility_action:
            per_noisy_domain_ids = [
                domain_id.reshape(1).expand(len(noisy_idxs))
                for domain_id, noisy_idxs in zip(mobility_action_domain_ids, mobility_action_noisy_frame_indexes)
            ]
            per_noisy_domain_ids = torch.cat(per_noisy_domain_ids, dim=0).to(device=gen_out.device)
            preds_mobility_packed = self.mobility_action_proj_out(
                gen_out[mobility_action_mse_loss_indexes - und_len],
                per_noisy_domain_ids,
            )
            preds_mobility_action = self._unpack_action_latents(
                preds_mobility_packed,
                mobility_action_token_shapes,
                mobility_action_noisy_frame_indexes,
                output_dim=self.mobility_action_dim,
            )

        preds_manipulation_action: list[torch.Tensor] | None = None
        if has_manipulation_action:
            per_noisy_domain_ids = [
                domain_id.reshape(1).expand(len(noisy_idxs))
                for domain_id, noisy_idxs in zip(
                    manipulation_action_domain_ids,
                    manipulation_action_noisy_frame_indexes,
                )
            ]
            per_noisy_domain_ids = torch.cat(per_noisy_domain_ids, dim=0).to(device=gen_out.device)
            preds_manipulation_packed = self.manipulation_action_proj_out(
                gen_out[manipulation_action_mse_loss_indexes - und_len],
                per_noisy_domain_ids,
            )
            preds_manipulation_action = self._unpack_action_latents(
                preds_manipulation_packed,
                manipulation_action_token_shapes,
                manipulation_action_noisy_frame_indexes,
                output_dim=self.manipulation_action_dim,
            )
        extra_preds = {
            "latent_action": preds_latent_action,
            "mobility_action": preds_mobility_action,
            "manipulation_action": preds_manipulation_action,
        }
        has_extra_preds = has_latent_action or has_mobility_action or has_manipulation_action

        if return_und_kv_cache:
            if return_und_output:
                base_output = (preds_vision, None, preds_action, new_kv_cache, und_out)
            else:
                base_output = (preds_vision, None, preds_action, new_kv_cache)
        elif return_und_output:
            base_output = (preds_vision, None, preds_action, und_out)
        else:
            base_output = (preds_vision, None, preds_action)
        if has_extra_preds:
            return (*base_output, extra_preds)
        return base_output


def build_mot_from_config(
    transformer_kwargs: dict[str, Any],
    *,
    image_pad_token_id: int | None = None,
    vision_encoder_cfg: dict | None = None,
    text_understander_type: str = "qwen3",
    vlm_config: dict | None = None,
    understander_backend: str | None = None,
) -> tuple[MoTUnderstander, MoTGenerator]:
    mot_kwargs = dict(transformer_kwargs)
    mot_kwargs.pop("image_pad_token_id", None)
    mot_kwargs.pop("vision_encoder_cfg", None)
    mot_kwargs.pop("text_understander_type", None)
    config = build_mot_config(**mot_kwargs)
    understander_layers = None
    if not vlm_config:
        text_understander_type = _normalize_text_understander_type(text_understander_type)
        understander_layers = _qwen_text_layers(config, text_understander_type=text_understander_type)
    action_layers = _mot_generator_layers(config)
    understander = MoTUnderstander(
        config=config,
        layers=understander_layers,
        image_pad_token_id=image_pad_token_id,
        vision_encoder_cfg=vision_encoder_cfg,
        text_understander_type=text_understander_type,
        vlm_config=vlm_config,
        understander_backend=understander_backend,
    )
    generator = MoTGenerator(config=config, layers=action_layers)
    generator.rotary_emb = TextRotaryEmbedding(
        head_dim=config.head_dim,
        rope_theta=config.rope_theta,
        rope_axes_dim=config.rope_axes_dim,
        partial_rotary_factor=float(getattr(config, "partial_rotary_factor", 1.0)),
    )
    if understander.decoder_adapter is not None:
        spec = understander.runtime.backend.get_layer_aligned_decoder_spec(understander.vlm_model)
        if (spec.num_layers, spec.num_key_value_heads, spec.head_dim) != (
            config.num_hidden_layers, config.num_key_value_heads, config.head_dim,
        ):
            raise ValueError("Layerwise prefix and generator must share depth, K/V heads and head_dim")
        for und_layer, gen_layer in zip(understander.layers, generator.layers, strict=True):
            if understander.decoder_adapter.is_linear_attention_layer(und_layer):
                attn = gen_layer.self_attn
                configure_understander_condition_kv(
                    attn, hidden_size=spec.hidden_size,
                    key_proj=attn.add_k_proj, value_proj=attn.add_v_proj,
                )
    return understander, generator


__all__ = [
    "MoTGenerator",
    "MoTUnderstander",
    "build_mot_from_config",
]
