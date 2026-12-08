from __future__ import annotations

import copy
from contextlib import nullcontext
import itertools
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoProcessor, BatchFeature, PretrainedConfig, PreTrainedModel
from transformers.activations import ACT2FN
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutput, CausalLMOutputWithPast
from transformers.models.qwen3_next.configuration_qwen3_next import Qwen3NextConfig
from transformers.models.qwen3_next.modeling_qwen3_next import (
    Qwen3NextAttention,
    Qwen3NextGatedDeltaNet,
    Qwen3NextRMSNorm,
    apply_rotary_pos_emb,
)
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionConfig, Qwen3VLVisionModel

from enactive.core.common.rank_logging import rank0_print
from enactive.modeling.components.vlm.base import VLMBackend
from enactive.modeling.components.vlm.decoder import LayerAlignedDecoderAdapter
from enactive.modeling.components.vlm.qwen3_vl import (
    Qwen3VLUndContextBuilder,
    Qwen3VLUnderstanderProvider,
    Qwen3VLVisualMemoryHost,
)
from enactive.modeling.components.vlm.utils import coerce_torch_dtype
from enactive.modeling.models.common.generator_attention import (
    GENERATOR_ATTENTION_LAYOUT_FULL,
    normalize_generator_attention_layout,
)


QWEN35_MODEL_TYPES = {"qwen3_5", "qwen3.5"}


class Qwen35TextConfig(Qwen3NextConfig):
    model_type = "qwen3_5_text"

    def __init__(
        self,
        rope_parameters: dict[str, Any] | None = None,
        attn_output_gate: bool = True,
        **kwargs,
    ) -> None:
        kwargs.pop("model_type", None)
        kwargs.pop("rope_scaling", None)
        rope_parameters = dict(rope_parameters or {})
        rope_parameters.setdefault("rope_type", "default")
        rope_parameters.setdefault("rope_theta", kwargs.pop("rope_theta", 10_000_000.0))
        rope_parameters.setdefault("partial_rotary_factor", kwargs.pop("partial_rotary_factor", 0.25))
        rope_parameters.setdefault("mrope_interleaved", True)
        rope_parameters.setdefault("mrope_section", [11, 11, 10])
        super().__init__(
            rope_scaling=None,
            rope_theta=float(rope_parameters["rope_theta"]),
            partial_rotary_factor=float(rope_parameters["partial_rotary_factor"]),
            attn_output_gate=bool(attn_output_gate),
            **kwargs,
        )
        self.rope_parameters = rope_parameters
        self.attn_output_gate = bool(attn_output_gate)


class Qwen35Config(PretrainedConfig):
    model_type = "qwen3_5"
    is_composition = True

    def __init__(
        self,
        text_config: Qwen35TextConfig | dict[str, Any] | None = None,
        vision_config: Qwen3VLVisionConfig | dict[str, Any] | None = None,
        image_token_id: int = 248056,
        video_token_id: int = 248057,
        vision_start_token_id: int = 248053,
        vision_end_token_id: int = 248054,
        tie_word_embeddings: bool = True,
        **kwargs,
    ) -> None:
        kwargs.pop("model_type", None)
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)
        self.text_config = (
            text_config if isinstance(text_config, Qwen35TextConfig) else Qwen35TextConfig(**dict(text_config or {}))
        )
        vision_data = dict(vision_config or {}) if not isinstance(vision_config, Qwen3VLVisionConfig) else None
        if vision_data is not None:
            vision_data.pop("model_type", None)
            self.vision_config = Qwen3VLVisionConfig(**vision_data)
        else:
            self.vision_config = vision_config
        self.image_token_id = int(image_token_id)
        self.video_token_id = int(video_token_id)
        self.vision_start_token_id = int(vision_start_token_id)
        self.vision_end_token_id = int(vision_end_token_id)

    def to_dict(self) -> dict[str, Any]:
        output = super().to_dict()
        output["text_config"] = self.text_config.to_dict()
        output["vision_config"] = self.vision_config.to_dict()
        output["model_type"] = self.model_type
        return output


def is_qwen35_config(config_data: dict[str, Any]) -> bool:
    return str(config_data.get("model_type", "")).strip().lower() in QWEN35_MODEL_TYPES


def qwen35_transformer_config_from_hf_config(config_data: dict[str, Any]) -> dict[str, Any]:
    """Convert a Qwen3.5 HF config into the compact video/action flow MoT config."""

    if not is_qwen35_config(config_data):
        raise ValueError(f"Expected a Qwen3.5 config, got model_type={config_data.get('model_type')!r}")
    text_cfg = dict(config_data.get("text_config") or {})
    vision_cfg = dict(config_data.get("vision_config") or {})
    if not text_cfg or not vision_cfg:
        raise ValueError("Qwen3.5 config must contain text_config and vision_config")

    rope_cfg = dict(text_cfg.get("rope_parameters") or text_cfg.get("rope_scaling") or {})
    rope_section = list(rope_cfg.get("mrope_section") or [11, 11, 10])
    transformer_cfg = {
        "attention_bias": bool(text_cfg.get("attention_bias", False)),
        "attention_dropout": float(text_cfg.get("attention_dropout", 0.0)),
        "attn_output_gate": bool(text_cfg.get("attn_output_gate", True)),
        "dtype": str(text_cfg.get("dtype", "bfloat16")),
        "head_dim": int(text_cfg["head_dim"]),
        "hidden_size": int(text_cfg["hidden_size"]),
        "intermediate_size": int(text_cfg["intermediate_size"]),
        "layer_types": list(text_cfg["layer_types"]),
        "linear_conv_kernel_dim": int(text_cfg.get("linear_conv_kernel_dim", 4)),
        "linear_key_head_dim": int(text_cfg.get("linear_key_head_dim", 128)),
        "linear_num_key_heads": int(text_cfg.get("linear_num_key_heads", 16)),
        "linear_num_value_heads": int(text_cfg.get("linear_num_value_heads", 16)),
        "linear_value_head_dim": int(text_cfg.get("linear_value_head_dim", 128)),
        "max_position_embeddings": int(text_cfg.get("max_position_embeddings", 262144)),
        "num_attention_heads": int(text_cfg["num_attention_heads"]),
        "num_hidden_layers": int(text_cfg["num_hidden_layers"]),
        "num_key_value_heads": int(text_cfg["num_key_value_heads"]),
        "partial_rotary_factor": float(rope_cfg.get("partial_rotary_factor", 0.25)),
        "rms_norm_eps": float(text_cfg.get("rms_norm_eps", 1e-6)),
        "rope_scaling": {
            "mrope_interleaved": bool(rope_cfg.get("mrope_interleaved", True)),
            "mrope_section": rope_section,
        },
        "rope_theta": float(rope_cfg.get("rope_theta", 10000000.0)),
        "vocab_size": int(text_cfg["vocab_size"]),
    }
    vision_cfg.pop("model_type", None)
    vision_cfg["deepstack_visual_indexes"] = []
    transformer_cfg["vision_encoder_cfg"] = vision_cfg
    return transformer_cfg


class Qwen35GatedDeltaNet(Qwen3NextGatedDeltaNet):
    """Qwen3.5 dense linear-attention block on the Transformers 4.57 kernels.

    Qwen3.5 splits QKV/Z/B/A projections while Qwen3-Next 4.57 stores two
    combined projections. The recurrent kernel is otherwise shared, so this
    adapter keeps the official Qwen3.5 checkpoint namespace and reuses the
    already-installed kernel implementation.
    """

    def __init__(self, config: Qwen3NextConfig, layer_idx: int) -> None:
        super().__init__(config, layer_idx)
        del self.in_proj_qkvz
        del self.in_proj_ba
        self.in_proj_qkv = nn.Linear(self.hidden_size, self.key_dim * 2 + self.value_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if attention_mask is not None:
            hidden_states = hidden_states * attention_mask.to(hidden_states.dtype).unsqueeze(-1)

        batch_size, seq_len, _ = hidden_states.shape
        mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)
        z = self.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, self.head_v_dim)
        beta = self.in_proj_b(hidden_states).sigmoid()
        a = self.in_proj_a(hidden_states)

        if self.causal_conv1d_fn is not None:
            mixed_qkv = self.causal_conv1d_fn(
                x=mixed_qkv,
                weight=self.conv1d.weight.squeeze(1),
                bias=self.conv1d.bias,
                activation=self.activation,
                seq_idx=None,
            )
        else:
            mixed_qkv = F.silu(self.conv1d(mixed_qkv)[:, :, :seq_len])

        query, key, value = torch.split(
            mixed_qkv.transpose(1, 2),
            [self.key_dim, self.key_dim, self.value_dim],
            dim=-1,
        )
        query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
        key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
        value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)

        decay = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        if self.num_v_heads // self.num_k_heads > 1:
            repeats = self.num_v_heads // self.num_k_heads
            query = query.repeat_interleave(repeats, dim=2)
            key = key.repeat_interleave(repeats, dim=2)

        core_attn_out, _ = self.chunk_gated_delta_rule(
            query,
            key,
            value,
            g=decay,
            beta=beta,
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=True,
        )
        core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
        z = z.reshape(-1, self.head_v_dim)
        core_attn_out = self.norm(core_attn_out, z).reshape(batch_size, seq_len, -1)
        return self.out_proj(core_attn_out)


class Qwen35MLP(nn.Module):
    def __init__(self, config: Qwen3NextConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(hidden_states)) * self.up_proj(hidden_states))


def _qwen35_full_attention(
    attn: nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
) -> torch.Tensor:
    input_shape = hidden_states.shape[:-1]
    query_and_gate = attn.q_proj(hidden_states).view(*input_shape, -1, 2 * attn.head_dim)
    query_states, gate = torch.chunk(query_and_gate, 2, dim=-1)
    key_states = attn.k_proj(hidden_states).view(*input_shape, -1, attn.head_dim)
    value_states = attn.v_proj(hidden_states).view(*input_shape, -1, attn.head_dim)
    query_states = attn.q_norm(query_states).transpose(1, 2)
    key_states = attn.k_norm(key_states).transpose(1, 2)
    value_states = value_states.transpose(1, 2)
    query_states, key_states = apply_rotary_pos_emb(
        query_states,
        key_states,
        *position_embeddings,
    )
    key_states = key_states.repeat_interleave(attn.num_key_value_groups, dim=1)
    value_states = value_states.repeat_interleave(attn.num_key_value_groups, dim=1)

    seq_len = hidden_states.shape[1]
    causal_mask = torch.ones(
        (seq_len, seq_len),
        dtype=torch.bool,
        device=hidden_states.device,
    ).tril()
    full_mask = causal_mask[None, None, :, :]
    if attention_mask is not None:
        if attention_mask.ndim == 2:
            full_mask = full_mask & attention_mask[:, None, None, :].to(dtype=torch.bool)
        elif attention_mask.ndim == 4:
            if attention_mask.dtype == torch.bool:
                full_mask = full_mask & attention_mask
            else:
                full_mask = full_mask & (attention_mask >= 0)
        else:
            raise ValueError(f"Unsupported Qwen3.5 attention mask shape: {tuple(attention_mask.shape)}")

    scores = torch.matmul(query_states, key_states.transpose(2, 3)) * float(attn.scaling)
    scores = scores.masked_fill(~full_mask, torch.finfo(scores.dtype).min)
    probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(query_states.dtype)
    attn_output = torch.matmul(probs, value_states).transpose(1, 2).contiguous()
    attn_output = attn_output.reshape(*input_shape, -1)
    attn_output = attn_output * torch.sigmoid(gate.reshape(*input_shape, -1))
    return attn.o_proj(attn_output)


class Qwen35DecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: Qwen3NextConfig, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.block_type = str(config.layer_types[layer_idx])
        if self.block_type == "linear_attention":
            self.linear_attn = Qwen35GatedDeltaNet(config, layer_idx)
        elif self.block_type == "full_attention":
            self.self_attn = Qwen3NextAttention(config, layer_idx)
        else:
            raise ValueError(f"Unsupported Qwen3.5 layer type: {self.block_type!r}")
        self.mlp = Qwen35MLP(config)
        self.input_layernorm = Qwen3NextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3NextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        _enactive_fn=None,
        **kwargs,
    ) -> torch.Tensor:
        del kwargs
        if _enactive_fn is not None:
            return _enactive_fn(self)
        residual = hidden_states
        normed = self.input_layernorm(hidden_states)
        if self.block_type == "linear_attention":
            token_mixer = self.linear_attn(normed, attention_mask=attention_mask)
        else:
            if position_embeddings is None:
                raise ValueError("Qwen3.5 full-attention layers require position_embeddings")
            token_mixer = _qwen35_full_attention(
                self.self_attn,
                normed,
                position_embeddings,
                attention_mask,
            )
        hidden_states = residual + token_mixer
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))


def build_qwen35_decoder_layers(config: SimpleNamespace) -> nn.ModuleList:
    hf_config = Qwen3NextConfig(
        vocab_size=int(config.vocab_size),
        hidden_size=int(config.hidden_size),
        intermediate_size=int(config.intermediate_size),
        num_hidden_layers=int(config.num_hidden_layers),
        num_attention_heads=int(config.num_attention_heads),
        num_key_value_heads=int(config.num_key_value_heads),
        hidden_act="silu",
        max_position_embeddings=int(getattr(config, "max_position_embeddings", 262144)),
        rms_norm_eps=float(config.rms_norm_eps),
        rope_theta=float(config.rope_theta),
        rope_scaling=None,
        partial_rotary_factor=float(getattr(config, "partial_rotary_factor", 0.25)),
        attention_bias=bool(config.attention_bias),
        attention_dropout=float(config.attention_dropout),
        attn_output_gate=bool(getattr(config, "attn_output_gate", True)),
        head_dim=int(config.head_dim),
        linear_conv_kernel_dim=int(config.linear_conv_kernel_dim),
        linear_key_head_dim=int(config.linear_key_head_dim),
        linear_value_head_dim=int(config.linear_value_head_dim),
        linear_num_key_heads=int(config.linear_num_key_heads),
        linear_num_value_heads=int(config.linear_num_value_heads),
        layer_types=list(config.layer_types),
    )
    return nn.ModuleList(Qwen35DecoderLayer(hf_config, layer_idx) for layer_idx in range(hf_config.num_hidden_layers))


class Qwen35TextRotaryEmbedding(nn.Module):
    def __init__(self, config: Qwen35TextConfig) -> None:
        super().__init__()
        rope_parameters = dict(config.rope_parameters)
        rotary_dim = int(config.head_dim * float(rope_parameters.get("partial_rotary_factor", 1.0)))
        inv_freq = 1.0 / (
            float(rope_parameters.get("rope_theta", 10_000_000.0))
            ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.mrope_section = list(rope_parameters.get("mrope_section", [11, 11, 10]))

    def _apply_interleaved_mrope(self, freqs: torch.Tensor) -> torch.Tensor:
        freqs_t = freqs[0]
        for dim, offset in enumerate((1, 2), start=1):
            length = self.mrope_section[dim] * 3
            idx = slice(offset, length, 3)
            freqs_t[..., idx] = freqs[dim, ..., idx]
        return freqs_t

    @torch.no_grad()
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)
        inv_freq = self.inv_freq[None, None, :, None].expand(3, position_ids.shape[1], -1, 1)
        positions = position_ids[:, :, None, :].float()
        freqs = (inv_freq.float() @ positions).transpose(2, 3)
        freqs = self._apply_interleaved_mrope(freqs)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(hidden_states.dtype), emb.sin().to(hidden_states.dtype)


class Qwen35LanguageModel(nn.Module):
    def __init__(self, config: Qwen35TextConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = build_qwen35_decoder_layers(config)
        self.norm = Qwen3NextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen35TextRotaryEmbedding(config)
        self.gradient_checkpointing = False

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        output_hidden_states: bool = False,
        **kwargs,
    ) -> BaseModelOutput:
        del kwargs
        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("Qwen35LanguageModel requires input_ids or inputs_embeds")
            inputs_embeds = self.embed_tokens(input_ids)
        if position_ids is None:
            position_ids = (
                torch.arange(
                    inputs_embeds.shape[1],
                    device=inputs_embeds.device,
                    dtype=torch.long,
                )
                .view(1, 1, -1)
                .expand(3, inputs_embeds.shape[0], -1)
            )
        position_embeddings = self.rotary_emb(inputs_embeds, position_ids)
        hidden_states = inputs_embeds
        all_hidden_states = () if output_hidden_states else None
        for layer in self.layers:
            if output_hidden_states:
                all_hidden_states += (hidden_states,)
            hidden_states = layer(
                hidden_states,
                attention_mask=attention_mask,
                position_embeddings=position_embeddings,
            )
        hidden_states = self.norm(hidden_states)
        if output_hidden_states:
            all_hidden_states += (hidden_states,)
        return BaseModelOutput(last_hidden_state=hidden_states, hidden_states=all_hidden_states)


class Qwen35Model(nn.Module):
    def __init__(self, config: Qwen35Config) -> None:
        super().__init__()
        self.config = config
        self.visual = Qwen3VLVisionModel(config.vision_config)
        self.language_model = Qwen35LanguageModel(config.text_config)

    def get_input_embeddings(self):
        return self.language_model.embed_tokens

    def get_placeholder_mask(
        self,
        input_ids: torch.Tensor,
        inputs_embeds: torch.Tensor,
        image_features: torch.Tensor | None = None,
        video_features: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        image_tokens = input_ids == self.config.image_token_id
        video_tokens = input_ids == self.config.video_token_id
        image_mask = image_tokens.unsqueeze(-1).expand_as(inputs_embeds)
        video_mask = video_tokens.unsqueeze(-1).expand_as(inputs_embeds)
        if image_features is not None and inputs_embeds[image_mask].numel() != image_features.numel():
            raise ValueError(
                "Qwen3.5 image features and placeholders do not match: "
                f"tokens={int(image_tokens.sum())}, features={int(image_features.shape[0])}"
            )
        if video_features is not None and inputs_embeds[video_mask].numel() != video_features.numel():
            raise ValueError(
                "Qwen3.5 video features and placeholders do not match: "
                f"tokens={int(video_tokens.sum())}, features={int(video_features.shape[0])}"
            )
        return image_mask, video_mask

    @staticmethod
    def _vision_position_ids(
        start_position: int,
        grid_thw: torch.Tensor,
        spatial_merge_size: int,
        *,
        device: torch.device,
    ) -> torch.Tensor:
        grid_t = int(grid_thw[0].item())
        grid_h = int(grid_thw[1].item()) // spatial_merge_size
        grid_w = int(grid_thw[2].item()) // spatial_merge_size
        temporal = torch.arange(grid_t, device=device)
        height = torch.arange(grid_h, device=device) + start_position
        width = torch.arange(grid_w, device=device) + start_position
        t_grid, h_grid, w_grid = torch.meshgrid(temporal, height, width, indexing="ij")
        positions = torch.stack([t_grid, h_grid, w_grid], dim=0).reshape(3, -1)
        positions[0] += start_position
        return positions

    def get_rope_index(
        self,
        input_ids: torch.Tensor,
        image_grid_thw: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if image_grid_thw is None and video_grid_thw is None:
            if attention_mask is None:
                position_ids = (
                    torch.arange(
                        input_ids.shape[1],
                        device=input_ids.device,
                        dtype=input_ids.dtype,
                    )
                    .view(1, 1, -1)
                    .expand(3, input_ids.shape[0], -1)
                )
                deltas = torch.zeros((input_ids.shape[0], 1), device=input_ids.device, dtype=input_ids.dtype)
                return position_ids, deltas
            positions = attention_mask.long().cumsum(-1) - 1
            positions.masked_fill_(~attention_mask.bool(), 1)
            position_ids = positions.unsqueeze(0).expand(3, -1, -1)
            deltas = positions.amax(dim=-1, keepdim=True) + 1 - attention_mask.shape[-1]
            return position_ids, deltas

        if video_grid_thw is not None:
            video_grid_thw = torch.repeat_interleave(video_grid_thw, video_grid_thw[:, 0], dim=0)
            video_grid_thw = video_grid_thw.clone()
            video_grid_thw[:, 0] = 1
        modality_ids = torch.zeros_like(input_ids, dtype=torch.int32)
        modality_ids[input_ids == self.config.image_token_id] = 1
        modality_ids[input_ids == self.config.video_token_id] = 2
        grid_iters = {
            1: iter(image_grid_thw) if image_grid_thw is not None else None,
            2: iter(video_grid_thw) if video_grid_thw is not None else None,
        }
        position_ids = torch.zeros(
            (3, input_ids.shape[0], input_ids.shape[1]),
            device=input_ids.device,
            dtype=input_ids.dtype,
        )
        deltas = []
        merge_size = int(self.config.vision_config.spatial_merge_size)
        for batch_idx in range(input_ids.shape[0]):
            visible = torch.ones_like(input_ids[batch_idx], dtype=torch.bool)
            if attention_mask is not None:
                visible = attention_mask[batch_idx].bool()
            token_types = modality_ids[batch_idx][visible]
            groups = []
            for modality, group in itertools.groupby(enumerate(token_types.tolist()), lambda item: item[1]):
                group = list(group)
                groups.append((modality, group[0][0], group[-1][0] + 1))
            current_position = 0
            per_group_positions = []
            for modality, start, end in groups:
                if modality == 0:
                    length = end - start
                    positions = torch.arange(length, device=input_ids.device).view(1, -1).expand(3, -1)
                    per_group_positions.append(positions + current_position)
                    current_position += length
                    continue
                grid_iter = grid_iters[modality]
                if grid_iter is None:
                    raise ValueError(f"Qwen3.5 modality {modality} tokens require matching grid_thw")
                grid = next(grid_iter)
                positions = self._vision_position_ids(
                    current_position,
                    grid,
                    merge_size,
                    device=input_ids.device,
                )
                if positions.shape[1] != end - start:
                    raise ValueError(
                        "Qwen3.5 multimodal RoPE token count mismatch: "
                        f"modality={modality}, positions={positions.shape[1]}, tokens={end - start}"
                    )
                per_group_positions.append(positions)
                current_position += max(int(grid[1]), int(grid[2])) // merge_size
            row_positions = torch.cat(per_group_positions, dim=1)
            position_ids[:, batch_idx, visible] = row_positions.to(position_ids.dtype)
            deltas.append(row_positions.max() + 1 - int(visible.sum()))
        return position_ids, torch.stack(deltas).to(input_ids.device).unsqueeze(1)


class Qwen35ForConditionalGeneration(PreTrainedModel):
    config_class = Qwen35Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Qwen35DecoderLayer"]
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config: Qwen35Config | dict[str, Any]) -> None:
        if isinstance(config, dict):
            config = Qwen35Config(**config)
        super().__init__(config)
        self.model = Qwen35Model(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
        self.tie_weights()

    @property
    def language_model(self):
        return self.model.language_model

    def get_input_embeddings(self):
        return self.model.language_model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.language_model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, value):
        self.lm_head = value

    def tie_weights(self):
        if bool(getattr(self.config, "tie_word_embeddings", True)):
            self.lm_head.weight = self.model.language_model.embed_tokens.weight

    def resize_token_embeddings(self, new_num_tokens: int, mean_resizing: bool = False):
        del mean_resizing
        old_embeddings = self.get_input_embeddings()
        new_embeddings = nn.Embedding(
            int(new_num_tokens),
            old_embeddings.embedding_dim,
            device=old_embeddings.weight.device,
            dtype=old_embeddings.weight.dtype,
        )
        copy_count = min(old_embeddings.num_embeddings, int(new_num_tokens))
        with torch.no_grad():
            new_embeddings.weight[:copy_count].copy_(old_embeddings.weight[:copy_count])
        self.set_input_embeddings(new_embeddings)
        self.config.text_config.vocab_size = int(new_num_tokens)
        self.tie_weights()
        return new_embeddings

    def get_image_features(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, ...], list[torch.Tensor]]:
        visual_dtype = next(self.model.visual.parameters()).dtype
        image_embeds, deepstack = self.model.visual(
            pixel_values.to(dtype=visual_dtype),
            grid_thw=image_grid_thw,
        )
        split_sizes = (image_grid_thw.prod(-1) // self.model.visual.spatial_merge_size**2).tolist()
        return torch.split(image_embeds, split_sizes), deepstack

    def get_video_features(
        self,
        pixel_values_videos: torch.Tensor,
        video_grid_thw: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, ...], list[torch.Tensor]]:
        return self.get_image_features(pixel_values_videos, video_grid_thw)

    def _prepare_multimodal_inputs(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        pixel_values: torch.Tensor | None,
        image_grid_thw: torch.Tensor | None,
        pixel_values_videos: torch.Tensor | None,
        video_grid_thw: torch.Tensor | None,
        *,
        image_features: torch.Tensor | None = None,
        video_features: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        inputs_embeds = self.get_input_embeddings()(input_ids)
        if image_features is None and pixel_values is not None:
            image_features = torch.cat(self.get_image_features(pixel_values, image_grid_thw)[0], dim=0)
        if image_features is not None:
            image_mask, _ = self.model.get_placeholder_mask(
                input_ids,
                inputs_embeds,
                image_features=image_features,
            )
            inputs_embeds = inputs_embeds.masked_scatter(
                image_mask,
                image_features.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype),
            )
        if video_features is None and pixel_values_videos is not None:
            video_features = torch.cat(self.get_video_features(pixel_values_videos, video_grid_thw)[0], dim=0)
        if video_features is not None:
            _, video_mask = self.model.get_placeholder_mask(
                input_ids,
                inputs_embeds,
                video_features=video_features,
            )
            inputs_embeds = inputs_embeds.masked_scatter(
                video_mask,
                video_features.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype),
            )
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        position_ids, _ = self.model.get_rope_index(
            input_ids,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            attention_mask=attention_mask,
        )
        return inputs_embeds, position_ids, image_features, video_features

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        output_hidden_states: bool | None = None,
        past_key_values=None,
        return_dict: bool = True,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        del kwargs
        if past_key_values is not None:
            raise ValueError("Qwen3.5 native forward requires the full sequence; cached continuation is unavailable")
        if output_hidden_states is None:
            output_hidden_states = bool(getattr(self.config, "output_hidden_states", False))
        inputs_embeds, position_ids, _, _ = self._prepare_multimodal_inputs(
            input_ids,
            attention_mask,
            pixel_values,
            image_grid_thw,
            pixel_values_videos,
            video_grid_thw,
        )
        outputs = self.model.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            output_hidden_states=output_hidden_states,
        )
        logits = self.lm_head(outputs.last_hidden_state)
        loss = None
        if labels is not None:
            shifted_labels = labels[:, 1:].to(logits.device)
            loss = F.cross_entropy(
                logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                shifted_labels.reshape(-1), ignore_index=-100, reduction="sum",
            ) / (shifted_labels != -100).sum().clamp_min(1)
        output = CausalLMOutputWithPast(loss=loss, logits=logits, hidden_states=outputs.hidden_states)
        return output if return_dict else output.to_tuple()

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        max_new_tokens: int = 256,
        eos_token_id: int | list[int] | None = None,
        pad_token_id: int | None = None,
        return_dict_in_generate: bool = True,
        logits_processor=None,
        **kwargs,
    ):
        del kwargs
        sequences = input_ids
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.long)
        _, _, image_features, video_features = self._prepare_multimodal_inputs(
            sequences,
            attention_mask,
            pixel_values,
            image_grid_thw,
            pixel_values_videos,
            video_grid_thw,
        )
        stop_ids = {int(eos_token_id)} if isinstance(eos_token_id, int) else {int(v) for v in eos_token_id or []}
        finished = torch.zeros(sequences.shape[0], dtype=torch.bool, device=sequences.device)
        for _ in range(int(max_new_tokens)):
            inputs_embeds, position_ids, _, _ = self._prepare_multimodal_inputs(
                sequences,
                attention_mask,
                None,
                image_grid_thw,
                None,
                video_grid_thw,
                image_features=image_features,
                video_features=video_features,
            )
            hidden = self.model.language_model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
            ).last_hidden_state
            scores = self.lm_head(hidden[:, -1])
            for processor in logits_processor or ():
                scores = processor(sequences, scores)
            next_token = scores.argmax(dim=-1)
            if pad_token_id is not None:
                next_token = torch.where(finished, pad_token_id, next_token)
            sequences = torch.cat([sequences, next_token[:, None]], dim=1)
            attention_mask = torch.cat([attention_mask, torch.ones_like(next_token[:, None])], dim=1)
            if stop_ids:
                finished |= torch.stack([next_token == token_id for token_id in stop_ids], dim=0).any(dim=0)
                if bool(finished.all()):
                    break
        if return_dict_in_generate:
            return BatchFeature({"sequences": sequences})
        return sequences


class Qwen35VisualMemoryHost(Qwen3VLVisualMemoryHost):
    name = "qwen3_5"


class Qwen35UnderstanderProvider(Qwen3VLUnderstanderProvider):
    """Qwen3.5 vision/scatter services for Enactive-owned understanders."""

    def create_visual_memory_host(self, visual_memory=None):
        return Qwen35VisualMemoryHost(visual_memory)


class Qwen35DecoderAdapter(LayerAlignedDecoderAdapter):
    name = "qwen3_5"
    q_norm_path = "self_attn.q_norm"
    k_norm_path = "self_attn.k_norm"
    apply_rotary_pos_emb_fn = staticmethod(apply_rotary_pos_emb)
    supports_fsdp_layer_forward = True
    supports_hybrid_attention = True
    requires_causal_understander = True

    def prefix_attention_mask(self, layer, context, positions):
        causal = positions[None, :] <= positions[:, None]
        return causal[None] & context["und_pad_mask"][:, None, :].bool()

    def forward_prefix_layer(self, layer, hidden_states, *, context, position_embeddings):
        def body(current_layer):
            condition_kv = None
            if not self.is_linear_attention_layer(current_layer):
                normed = current_layer.input_layernorm(hidden_states)
                attn = current_layer.self_attn
                shape = (*normed.shape[:-1], -1, attn.head_dim)
                key = attn.k_norm(attn.k_proj(normed).view(shape)).transpose(1, 2)
                value = attn.v_proj(normed).view(shape).transpose(1, 2)
                _, key = self.apply_rotary(current_layer, key, key, position_embeddings)
                condition_kv = (key, value)
            output = current_layer.forward(
                hidden_states,
                attention_mask=context["und_pad_mask"],
                position_embeddings=position_embeddings,
            )
            return output, condition_kv

        return layer(hidden_states, _enactive_fn=body)

    def create_generator_model(
        self,
        config,
        *,
        existing_generator: nn.Module | None = None,
        refresh_generator: bool = False,
    ) -> nn.Module:
        attention_layout = normalize_generator_attention_layout(getattr(config, "generator_attention_layout", None))
        if attention_layout != GENERATOR_ATTENTION_LAYOUT_FULL:
            if existing_generator is not None and refresh_generator:
                gen_hidden = int(
                    getattr(config, "generator_hidden_size", self.und_model.config.hidden_size)
                    or self.und_model.config.hidden_size
                )
                gen_intermediate = int(
                    getattr(config, "generator_intermediate_size", self.und_model.config.intermediate_size)
                    or self.und_model.config.intermediate_size
                )
                if gen_hidden == int(self.und_model.config.hidden_size) and gen_intermediate == int(
                    self.und_model.config.intermediate_size
                ):
                    existing_keys = set(existing_generator.state_dict())
                    generator_state = {
                        key: value for key, value in self.und_model.state_dict().items() if key in existing_keys
                    }
                    missing, unexpected = existing_generator.load_state_dict(generator_state, strict=False)
                    if missing or unexpected:
                        raise RuntimeError(
                            "Could not refresh the Qwen3.5 layer-aligned generator from the understander: "
                            f"missing={missing[:10]}, unexpected={unexpected[:10]}"
                        )
                    return existing_generator
            return super().create_generator_model(
                config,
                existing_generator=existing_generator,
                refresh_generator=refresh_generator,
            )

        if existing_generator is not None and not refresh_generator:
            return existing_generator

        gen_hidden = int(
            getattr(config, "generator_hidden_size", self.und_model.config.hidden_size)
            or self.und_model.config.hidden_size
        )
        gen_intermediate = int(
            getattr(config, "generator_intermediate_size", self.und_model.config.intermediate_size)
            or self.und_model.config.intermediate_size
        )
        generator_cfg = copy.deepcopy(self.und_model.config)
        generator_cfg.hidden_size = gen_hidden
        generator_cfg.intermediate_size = gen_intermediate
        generator_cfg.layer_types = ["full_attention"] * int(generator_cfg.num_hidden_layers)
        generator_model = type(self.und_model)(generator_cfg)
        generator_model.embed_tokens = None

        copied = 0
        if (
            gen_hidden == int(self.und_model.config.hidden_size)
            and gen_intermediate == int(self.und_model.config.intermediate_size)
            and not next(self.und_model.parameters()).is_meta
        ):
            source_state = self.und_model.state_dict()
            target_state = generator_model.state_dict()
            compatible = {
                key: value
                for key, value in source_state.items()
                if key in target_state and target_state[key].shape == value.shape
            }
            missing, unexpected = generator_model.load_state_dict(compatible, strict=False)
            linear_layer_prefixes = tuple(
                f"layers.{layer_idx}.self_attn."
                for layer_idx, layer_type in enumerate(self.und_model.config.layer_types)
                if layer_type == "linear_attention"
            )
            invalid_missing = [key for key in missing if not key.startswith(linear_layer_prefixes)]
            if invalid_missing or unexpected:
                raise RuntimeError(
                    "Could not initialize the Qwen3.5 full-attention layer-aligned generator: "
                    f"missing={invalid_missing[:10]}, unexpected={unexpected[:10]}"
                )
            copied = len(compatible)

        rank0_print(
            "[LayerAlignedGenerator] qwen3_5 full-attention generator: "
            f"hidden={gen_hidden}, intermediate={gen_intermediate}, "
            f"layers={len(generator_model.layers)}, copied_source_tensors={copied}."
        )
        return generator_model

    def is_linear_attention_layer(self, layer: nn.Module) -> bool:
        return getattr(layer, "block_type", None) == "linear_attention"

    def linear_attention(
        self,
        layer: nn.Module,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return layer.linear_attn(hidden_states, attention_mask=attention_mask)

    def _compute_full_qkv(
        self,
        layer: nn.Module,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        *,
        already_normed: bool,
        adarms_scale: torch.Tensor | None = None,
        adarms_shift: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.is_linear_attention_layer(layer):
            raise ValueError("Qwen3.5 linear-attention layers do not expose full-attention QKV for MoT")
        if not already_normed:
            hidden_states = layer.input_layernorm(hidden_states)
            if adarms_scale is not None:
                norm_dtype = hidden_states.dtype
                if adarms_scale.ndim == 2:
                    adarms_scale = adarms_scale.unsqueeze(1)
                modulated = hidden_states.float() * (1.0 + adarms_scale.float())
                if adarms_shift is not None:
                    if adarms_shift.ndim == 2:
                        adarms_shift = adarms_shift.unsqueeze(1)
                    modulated = modulated + adarms_shift.float()
                hidden_states = modulated.to(dtype=norm_dtype)
        attn = layer.self_attn
        input_shape = hidden_states.shape[:-1]
        query_and_gate = attn.q_proj(hidden_states).view(*input_shape, -1, 2 * attn.head_dim)
        query_states, gate = torch.chunk(query_and_gate, 2, dim=-1)
        key_states = attn.k_proj(hidden_states).view(*input_shape, -1, attn.head_dim)
        value_states = attn.v_proj(hidden_states).view(*input_shape, -1, attn.head_dim)
        query_states = attn.q_norm(query_states).transpose(1, 2)
        key_states = attn.k_norm(key_states).transpose(1, 2)
        value_states = value_states.transpose(1, 2)
        query_states, key_states = apply_rotary_pos_emb(
            query_states,
            key_states,
            *position_embeddings,
        )
        layer._enactive_attn_gate = gate.reshape(*input_shape, -1)
        return query_states, key_states, value_states

    def compute_qkv(
        self,
        layer: nn.Module,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        adarms_scale: torch.Tensor | None = None,
        adarms_shift: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._compute_full_qkv(
            layer,
            hidden_states,
            position_embeddings,
            already_normed=False,
            adarms_scale=adarms_scale,
            adarms_shift=adarms_shift,
        )

    def compute_qkv_from_normed(
        self,
        layer: nn.Module,
        normed_hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._compute_full_qkv(
            layer,
            normed_hidden_states,
            position_embeddings,
            already_normed=True,
        )

    @staticmethod
    def _apply_output_gate(layer: nn.Module, attn_output: torch.Tensor) -> torch.Tensor:
        gate = getattr(layer, "_enactive_attn_gate", None)
        if gate is None:
            raise RuntimeError("Qwen3.5 attention output gate is missing; compute_qkv must run first")
        layer._enactive_attn_gate = None
        return attn_output * torch.sigmoid(gate).to(attn_output.dtype)

    def attention_output(self, layer: nn.Module, attn_output: torch.Tensor) -> torch.Tensor:
        return layer.self_attn.o_proj(self._apply_output_gate(layer, attn_output))

    def raw_attention_output(self, layer: nn.Module, attn_output: torch.Tensor) -> torch.Tensor:
        return self.attention_output(layer, attn_output)


def _load_qwen35_safetensors(checkpoint_dir: str | Path) -> dict[str, torch.Tensor]:
    checkpoint_dir = Path(checkpoint_dir).expanduser()
    index_path = checkpoint_dir / "model.safetensors.index.json"
    single_path = checkpoint_dir / "model.safetensors"
    if index_path.exists():
        with index_path.open("r", encoding="utf-8") as f:
            weight_map = json.load(f)["weight_map"]
        shard_names = sorted(set(weight_map.values()))
    elif single_path.exists():
        shard_names = [single_path.name]
    else:
        raise FileNotFoundError(f"No safetensors checkpoint found under {checkpoint_dir}")
    state_dict: dict[str, torch.Tensor] = {}
    for shard_name in shard_names:
        state_dict.update(load_file(str(checkpoint_dir / shard_name), device="cpu"))
    return state_dict


class Qwen35Backend(VLMBackend):
    name = "qwen3_5"
    model_cls = Qwen35ForConditionalGeneration
    processor_cls = AutoProcessor
    und_context_builder_cls = Qwen3VLUndContextBuilder
    layer_aligned_decoder_adapter_cls = Qwen35DecoderAdapter
    visual_memory_host_cls = Qwen35VisualMemoryHost
    default_attn_implementation = None
    default_hidden_size = 1024
    default_num_layers = 24
    default_num_heads = 8
    default_num_kv_heads = 2
    attention_projection_size_may_differ = True

    def load_config(self, path: str):
        return Qwen35Config.from_pretrained(path)

    def load_model_from_config(self, config: dict) -> tuple[nn.Module, torch.dtype]:
        model_path = config.get("model_path")
        torch_dtype = coerce_torch_dtype(config.get("dtype"), default=torch.bfloat16)
        device = config.get("device_map")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        elif str(device).startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        if model_path is not None:
            return self.load_model(
                model_path,
                torch_dtype=torch_dtype,
                device_map=device,
            ), torch_dtype
        vl_config = config.get("vl_config")
        if vl_config is None:
            raise ValueError("Qwen3.5 backend requires vl_config when model_path is absent")
        qwen_config = vl_config if isinstance(vl_config, Qwen35Config) else Qwen35Config.from_dict(vl_config)
        previous_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch_dtype)
            with torch.device(device) if device is not None else nullcontext():
                model = Qwen35ForConditionalGeneration(qwen_config)
        finally:
            torch.set_default_dtype(previous_dtype)
        return model, torch_dtype

    def load_weights_into_model(
        self,
        model: Qwen35ForConditionalGeneration,
        path: str,
        *,
        torch_dtype: torch.dtype,
        device: str,
    ) -> Qwen35ForConditionalGeneration:
        source_state = _load_qwen35_safetensors(path)
        model_keys = set(model.state_dict())
        target_device = next(model.parameters()).device
        state_dict = {
            key: value.to(device=target_device, dtype=torch_dtype)
            for key, value in source_state.items()
            if key in model_keys
        }
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        real_missing = [key for key in missing if key != "lm_head.weight"]
        if real_missing or unexpected:
            raise RuntimeError(
                "Qwen3.5 source checkpoint does not match the existing Enactive model: "
                f"missing={real_missing[:10]}, unexpected={unexpected[:10]}"
            )
        model.tie_weights()
        model.to(device=device, dtype=torch_dtype)
        rank0_print(
            f"[Qwen35Backend] Patched {len(state_dict)} tensors from {path}; "
            f"ignored {len(source_state) - len(state_dict)} MTP/non-runtime tensors."
        )
        return model

    def load_model(
        self,
        path: str,
        *,
        torch_dtype: torch.dtype,
        device_map: str | None = None,
        **kwargs,
    ) -> nn.Module:
        del kwargs
        config = self.load_config(path)
        previous_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch_dtype)
            with torch.device("meta"):
                model = Qwen35ForConditionalGeneration(config)
        finally:
            torch.set_default_dtype(previous_dtype)
        target_device = device_map
        if target_device in (None, "auto"):
            target_device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to_empty(device=target_device)
        source_state = _load_qwen35_safetensors(path)
        model_keys = set(model.state_dict())
        state_dict = {
            key: value.to(device=target_device, dtype=torch_dtype)
            for key, value in source_state.items()
            if key in model_keys
        }
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        allowed_missing = {"lm_head.weight"}
        real_missing = [key for key in missing if key not in allowed_missing]
        if real_missing or unexpected:
            raise RuntimeError(
                "Qwen3.5 source checkpoint does not match the Enactive backend: "
                f"missing={real_missing[:10]}, unexpected={unexpected[:10]}"
            )
        model.tie_weights()
        rank0_print(
            f"[Qwen35Backend] Loaded {len(state_dict)} tensors from {path}; "
            f"ignored {len(source_state) - len(state_dict)} MTP/non-runtime tensors."
        )
        return model

    def build_action_flow_config_dict(self, **kwargs) -> dict:
        config = super().build_action_flow_config_dict(**kwargs)
        config["dit_config"]["generator_cfg"]["vlm_und_causal"] = True
        return config

    def generation_kwargs(self, **kwargs) -> dict:
        allowed = (
            "input_ids",
            "attention_mask",
            "pixel_values",
            "image_grid_thw",
            "video_grid_thw",
            "pixel_values_videos",
        )
        return {key: kwargs[key] for key in allowed if kwargs.get(key) is not None}


__all__ = [
    "Qwen35Backend",
    "Qwen35Config",
    "Qwen35DecoderLayer",
    "Qwen35ForConditionalGeneration",
    "Qwen35DecoderAdapter",
    "Qwen35TextConfig",
    "Qwen35UnderstanderProvider",
    "Qwen35VisualMemoryHost",
    "build_qwen35_decoder_layers",
    "is_qwen35_config",
    "qwen35_transformer_config_from_hf_config",
]
