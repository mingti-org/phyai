from __future__ import annotations

from enactive.modeling.ops.arithmetic_spec import (
    ROTARY_FP32_COMPILE,
    ROTARY_PROVIDER_INHERIT,
    ROTARY_PROVIDER_TRITON_FUSED,
)

import copy
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from transformers import DynamicCache

from enactive.core.common.rank_logging import rank0_print
from enactive.modeling.components.vlm.utils import nested_getattr, strip_lora_wrappers_inplace, unwrap_vlm_model
from enactive.modeling.models.common.runtime_dtype import resolve_runtime_compute_dtype

if TYPE_CHECKING:
    from enactive.modeling.components.vlm.language_arithmetic import RotaryEmbeddingWithPositions


def _project(module: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    """Enter a projection's storage dtype when AMP is not managing compute.

    A preceding FP32 norm or residual does not determine the projection's
    parameter dtype. Keep the module call so distributed unshard hooks run;
    normalization and residual arithmetic retain their own dtype contracts.
    """
    if not torch.is_autocast_enabled(hidden_states.device.type):
        hidden_states = hidden_states.to(dtype=resolve_runtime_compute_dtype(hidden_states, module=module))
    return module(hidden_states)


def project_understander_condition_kv(
    normalized_hidden_states: torch.Tensor,
    *,
    key_proj,
    value_proj,
    num_key_value_heads: int,
    head_dim: int,
    key_norm=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project normalized understander states into generator condition K/V.

    The leading dimensions are preserved, so this works for both Pi's
    ``[B, U, H]`` tensors and the video/action flow core's packed ``[U, H]`` tensors.
    """

    hidden_shape = (*normalized_hidden_states.shape[:-1], int(num_key_value_heads), int(head_dim))
    key_states = _project(key_proj, normalized_hidden_states).view(hidden_shape)
    value_states = _project(value_proj, normalized_hidden_states).view(hidden_shape)
    if key_norm is not None:
        key_states = key_norm(key_states)
    return key_states, value_states


def configure_understander_condition_kv(
    attention: nn.Module,
    *,
    hidden_size: int,
    key_proj: nn.Linear,
    value_proj: nn.Linear,
) -> None:
    """Materialize generator-owned prefix projections when stream widths differ."""
    if key_proj.in_features == hidden_size and value_proj.in_features == hidden_size:
        return
    for name, projection in (("condition_k_proj", key_proj), ("condition_v_proj", value_proj)):
        current = getattr(attention, name, None)
        if current is not None:
            if (current.in_features, current.out_features) != (hidden_size, projection.out_features):
                raise ValueError(f"Existing {name} does not match the configured prefix dimensions")
            continue
        setattr(
            attention,
            name,
            nn.Linear(
                hidden_size,
                projection.out_features,
                bias=projection.bias is not None,
                device=projection.weight.device,
                dtype=projection.weight.dtype,
            ),
        )


class LayerAlignedDecoderAdapter:
    """Backend-owned access contract for layer-aligned decoder execution.

    Model families such as layerwise action-flow can consume this contract without
    branching on the concrete VLM. Most decoder-only HuggingFace language
    stacks only need class attributes for layer paths and a RoPE function;
    unusual q/k/v layouts can override ``compute_qkv``.
    """

    name = "base"
    # If True, a layer-aligned generator routes understander/generator forward through
    # the decoder layer's ``__call__`` (so FSDP unshard hooks fire). The
    # backend must also provide a same-named subclass installer. Defaults to
    # False so backends can retain a manual-iteration path when required.
    supports_fsdp_layer_forward = False
    und_model_paths = ("language_model", "model.language_model")
    input_norm_path = "input_layernorm"
    self_attn_path = "self_attn"
    q_proj_path = "self_attn.q_proj"
    k_proj_path = "self_attn.k_proj"
    v_proj_path = "self_attn.v_proj"
    q_norm_path: str | None = None
    k_norm_path: str | None = None
    o_proj_path = "self_attn.o_proj"
    attention_output_norm_path: str | None = None
    post_attention_norm_path = "post_attention_layernorm"
    mlp_path = "mlp"
    mlp_output_norm_path: str | None = None
    final_norm_path = "norm"
    apply_rotary_pos_emb_fn = None
    supports_hybrid_attention = False
    requires_causal_understander = False
    prefix_is_bidirectional = False
    prefix_uses_sliding_window = True

    def __init__(self, vlm_model):
        self._und_model = self.resolve_und_model(vlm_model)

    @property
    def und_model(self) -> nn.Module:
        """Understanding-stream decoder module."""
        return self._und_model

    def _required_attr(self, obj, path: str):
        value = nested_getattr(obj, path)
        if value is None:
            raise AttributeError(f"{self.name} decoder adapter expected attribute path {path!r}")
        return value

    def resolve_und_model(self, vlm_model) -> nn.Module:
        base_model = unwrap_vlm_model(vlm_model)
        for path in self.und_model_paths:
            und_model = nested_getattr(base_model, path)
            if und_model is not None:
                return und_model
        raise ValueError(
            f"{self.name} layer-aligned decoder requires a language model at one of: {', '.join(self.und_model_paths)}"
        )

    def create_generator_model(
        self,
        config,
        *,
        existing_generator: nn.Module | None = None,
        refresh_generator: bool = False,
    ) -> nn.Module:
        if existing_generator is not None and not refresh_generator:
            return existing_generator

        gen_h = getattr(config, "generator_hidden_size", None)
        gen_i = getattr(config, "generator_intermediate_size", None)
        und_h = self.und_model.config.hidden_size
        und_i = self.und_model.config.intermediate_size
        for name, value in (("generator_hidden_size", gen_h), ("generator_intermediate_size", gen_i)):
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value <= 0):
                raise ValueError(f"{name} must be a positive integer, got {value!r}")

        if (gen_h is not None and gen_h != und_h) or (gen_i is not None and gen_i != und_i):
            generator_cfg = copy.deepcopy(self.und_model.config)
            generator_cfg.hidden_size = gen_h if gen_h is not None else und_h
            if gen_i is not None:
                generator_cfg.intermediate_size = gen_i
            generator_model = type(self.und_model)(generator_cfg)
            generator_model.embed_tokens = None
            rank0_print(
                f"[LayerAlignedGenerator] {self.name} configured generator: hidden={generator_cfg.hidden_size}, "
                f"intermediate={generator_cfg.intermediate_size}, {len(list(generator_model.layers))} layers."
            )
            return generator_model

        generator_model = copy.deepcopy(self.und_model)
        stripped = strip_lora_wrappers_inplace(generator_model)
        if stripped:
            rank0_print(
                f"[LayerAlignedGenerator] Stripped {stripped} LoRA wrapper layers from copied {self.name} generator."
            )
        generator_model.embed_tokens = None
        rank0_print(
            f"[LayerAlignedGenerator] {self.name} full-size generator: deepcopy of "
            f"understander decoder ({len(list(generator_model.layers))} layers)."
        )
        return generator_model

    def layers(self, model: nn.Module) -> list[nn.Module]:
        return list(model.layers)

    def hidden_size(self, model: nn.Module) -> int:
        return int(model.config.hidden_size)

    def rotary_embeddings(
        self,
        model: nn.Module,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return model.rotary_emb(hidden_states, position_ids)

    def prepare_prefix_context(self, context):
        """Return embeddings at the native decoder-layer boundary."""
        return context

    def prefix_layer_kwargs(self, position_embeddings) -> dict:
        return {"position_embeddings": position_embeddings}

    def prefix_attention_mask(self, layer, context, positions):
        valid = context["und_pad_mask"].bool()
        mask = context.get("understander_attention_mask")
        if mask is None:
            mask = positions[None, :] <= positions[:, None]
            mask = mask.unsqueeze(0).expand(valid.shape[0], -1, -1)
            if self.prefix_is_bidirectional:
                token_types = context.get("token_type_ids")
                if token_types is None:
                    mask = torch.ones_like(mask)
                else:
                    mask = mask | (token_types[:, None, :] == 0)
        mask = mask & valid[:, None, :]
        attn = self._required_attr(layer, self.self_attn_path)
        window = getattr(attn, "sliding_window", None)
        if window is not None and self.prefix_uses_sliding_window:
            mask = mask & ((positions[:, None] - positions[None, :]) < int(window))
            bidirectional = context.get("understander_bidirectional_mask")
            if bidirectional is not None:
                mask = mask | bidirectional
        return mask

    def forward_prefix_layer(
        self,
        layer: nn.Module,
        hidden_states: torch.Tensor,
        *,
        context,
        position_embeddings,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """Execute the native layer and retain its exact, differentiable K/V.

        A call-local dynamic cache has no sliding-window eviction. This keeps
        prefix token indices stable for the generator's visibility mask while
        native attention still applies its own local mask, scaling and softcap.
        Calling the layer also preserves distributed unshard hooks.
        """
        positions = torch.arange(hidden_states.shape[1], device=hidden_states.device)
        mask = self.prefix_attention_mask(layer, context, positions)
        attn = self._required_attr(layer, self.self_attn_path)
        attention_mask = (
            torch.zeros(
                mask.shape,
                device=hidden_states.device,
                dtype=hidden_states.dtype,
            )
            .masked_fill(~mask, torch.finfo(hidden_states.dtype).min)
            .unsqueeze(1)
        )
        cache = DynamicCache()
        output = layer(
            hidden_states,
            attention_mask=attention_mask,
            position_ids=context["position_ids"],
            cache_position=positions,
            past_key_values=cache,
            use_cache=False,
            **self.prefix_layer_kwargs(position_embeddings),
        )
        key, value = cache[int(attn.layer_idx)]
        return self._maybe_first(output), (key, value)

    def compute_qkv(
        self,
        layer: nn.Module,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        adarms_scale: torch.Tensor | None = None,
        adarms_shift: torch.Tensor | None = None,
        *,
        rotate: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden_states = self._maybe_first(self._required_attr(layer, self.input_norm_path)(hidden_states))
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

        attn = self._required_attr(layer, self.self_attn_path)
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, attn.head_dim)

        query_states = _project(self._required_attr(layer, self.q_proj_path), hidden_states).view(hidden_shape)
        key_states = _project(self._required_attr(layer, self.k_proj_path), hidden_states).view(hidden_shape)
        value_states = _project(self._required_attr(layer, self.v_proj_path), hidden_states).view(hidden_shape)

        if self.q_norm_path is not None:
            query_states = self._required_attr(layer, self.q_norm_path)(query_states)
        if self.k_norm_path is not None:
            key_states = self._required_attr(layer, self.k_norm_path)(key_states)

        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)
        value_states = value_states.transpose(1, 2)

        if self.apply_rotary_pos_emb_fn is None:
            raise NotImplementedError(f"{self.name} decoder adapter must set apply_rotary_pos_emb_fn")
        if rotate:
            query_states, key_states = self.apply_rotary(
                layer,
                query_states,
                key_states,
                position_embeddings,
            )
        return query_states, key_states, value_states

    def compute_kv(
        self,
        layer: nn.Module,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return differentiable cache entries when the layer output is unused."""
        _, key_states, value_states = self.compute_qkv(layer, hidden_states, position_embeddings)
        return key_states, value_states

    def apply_rotary(
        self,
        layer: nn.Module,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del layer
        if self.apply_rotary_pos_emb_fn is None:
            raise NotImplementedError(f"{self.name} decoder adapter must set apply_rotary_pos_emb_fn")
        cos, sin = position_embeddings
        return self.apply_rotary_pos_emb_fn(query_states, key_states, cos, sin)

    def compute_qkv_from_normed(
        self,
        layer: nn.Module,
        normed_hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        *,
        rotate: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attn = self._required_attr(layer, self.self_attn_path)
        input_shape = normed_hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, attn.head_dim)

        query_states = _project(self._required_attr(layer, self.q_proj_path), normed_hidden_states).view(hidden_shape)
        key_states = _project(self._required_attr(layer, self.k_proj_path), normed_hidden_states).view(hidden_shape)
        value_states = _project(self._required_attr(layer, self.v_proj_path), normed_hidden_states).view(hidden_shape)

        if self.q_norm_path is not None:
            query_states = self._required_attr(layer, self.q_norm_path)(query_states)
        if self.k_norm_path is not None:
            key_states = self._required_attr(layer, self.k_norm_path)(key_states)

        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)
        value_states = value_states.transpose(1, 2)

        if rotate:
            query_states, key_states = self.apply_rotary(
                layer,
                query_states,
                key_states,
                position_embeddings,
            )
        return query_states, key_states, value_states

    def join_rotary_embeddings(
        self,
        prefix_embeddings: tuple[torch.Tensor, torch.Tensor] | RotaryEmbeddingWithPositions,
        suffix_embeddings: tuple[torch.Tensor, torch.Tensor] | RotaryEmbeddingWithPositions,
        *,
        layer_pairs: tuple[tuple[nn.Module, nn.Module], ...],
        gradient_checkpointing: bool = False,
    ) -> RotaryEmbeddingWithPositions | None:
        """Join token-local rotations only when every layer declares compatibility.

        Adapters opt in by supplying position containers and declaring the same
        arithmetic spec on their attention modules. Undeclared adapters retain
        stream-local rotation. Position IDs keep their original values.
        """
        from enactive.modeling.components.vlm.language_arithmetic import RotaryEmbeddingWithPositions

        if not all(isinstance(value, RotaryEmbeddingWithPositions) for value in (prefix_embeddings, suffix_embeddings)):
            return None
        spec = prefix_embeddings.spec
        if spec is None or spec != suffix_embeddings.spec or not layer_pairs:
            return None
        for prefix_layer, suffix_layer in layer_pairs:
            attentions = tuple(
                self._required_attr(layer, self.self_attn_path) for layer in (prefix_layer, suffix_layer)
            )
            if any(getattr(attention, "_enactive_rotary_embedding_spec", None) != spec for attention in attentions):
                return None
            implementations = tuple(
                getattr(attention, "_enactive_rotary_embedding", ROTARY_PROVIDER_INHERIT) for attention in attentions
            )
            # Static compiled shapes can change gradient rounding; recomputation
            # of the compiled implementation is not yet validated for this path.
            if (
                implementations[0] not in {ROTARY_PROVIDER_INHERIT, ROTARY_PROVIDER_TRITON_FUSED, ROTARY_FP32_COMPILE}
                or implementations[0] != implementations[1]
                or (
                    gradient_checkpointing
                    and implementations[0] not in {ROTARY_PROVIDER_INHERIT, ROTARY_PROVIDER_TRITON_FUSED}
                )
            ):
                return None
            layouts = tuple(
                (
                    attention.head_dim,
                    self._required_attr(layer, self.q_proj_path).out_features,
                    self._required_attr(layer, self.k_proj_path).out_features,
                )
                for layer, attention in zip((prefix_layer, suffix_layer), attentions, strict=True)
            )
            if layouts[0] != layouts[1]:
                return None
        prefix, suffix = prefix_embeddings.position_ids, suffix_embeddings.position_ids
        if (
            prefix.ndim != 2
            or suffix.ndim != 2
            or prefix.shape[0] != suffix.shape[0]
            or prefix.dtype != suffix.dtype
            or prefix.device != suffix.device
        ):
            return None
        for first, second in zip(prefix_embeddings.values, suffix_embeddings.values, strict=True):
            if (
                first.ndim != 3
                or second.ndim != 3
                or first.shape[:2] != prefix.shape
                or second.shape[:2] != suffix.shape
                or first.shape[2:] != second.shape[2:]
                or first.dtype != second.dtype
                or first.device != second.device
            ):
                return None
        values = tuple(
            torch.cat(pair, dim=1)
            for pair in zip(
                prefix_embeddings.values,
                suffix_embeddings.values,
                strict=True,
            )
        )
        return RotaryEmbeddingWithPositions(values, torch.cat((prefix, suffix), dim=1), spec)

    def can_join_rotary_tensors(self, layer: nn.Module, *states: torch.Tensor) -> bool:
        """Check the projected Q/K dtype after the static rotary capability gate.

        CUDA fusion specialization can change FP32 rounding when the token
        dimension is concatenated. Preserve stream-local fused execution for
        those values; BF16 Q/K retain the validated joined path. Inspect the
        actual projections so autocast and FSDP storage never imply a dtype.
        """
        attention = self._required_attr(layer, self.self_attn_path)
        implementation = getattr(attention, "_enactive_rotary_embedding", ROTARY_PROVIDER_INHERIT)
        return bool(states) and (
            implementation in {ROTARY_PROVIDER_INHERIT, ROTARY_PROVIDER_TRITON_FUSED}
            or (implementation == ROTARY_FP32_COMPILE and all(state.dtype == torch.bfloat16 for state in states))
        )

    def compute_condition_kv_from_normed(
        self,
        condition_layer: nn.Module,
        normed_understander_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project understander states with generator-side K/V projections."""

        attn = self._required_attr(condition_layer, self.self_attn_path)
        key_proj = self._required_attr(condition_layer, self.k_proj_path)
        value_proj = self._required_attr(condition_layer, self.v_proj_path)
        key_proj = getattr(attn, "condition_k_proj", key_proj)
        value_proj = getattr(attn, "condition_v_proj", value_proj)
        num_key_value_heads = int(getattr(attn, "num_key_value_heads", key_proj.out_features // int(attn.head_dim)))
        key_norm = self._required_attr(condition_layer, self.k_norm_path) if self.k_norm_path is not None else None
        key_states, value_states = project_understander_condition_kv(
            normed_understander_states,
            key_proj=key_proj,
            value_proj=value_proj,
            num_key_value_heads=num_key_value_heads,
            head_dim=int(attn.head_dim),
            key_norm=key_norm,
        )
        key_states = key_states.transpose(1, 2)
        value_states = value_states.transpose(1, 2)
        _, key_states = self.apply_rotary(
            condition_layer,
            key_states,
            key_states,
            position_embeddings,
        )
        return key_states, value_states

    def num_key_value_groups(self, layer: nn.Module) -> int:
        return int(self._required_attr(layer, self.self_attn_path).num_key_value_groups)

    def is_linear_attention_layer(self, layer: nn.Module) -> bool:
        del layer
        return False

    def linear_attention(
        self,
        layer: nn.Module,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del layer, hidden_states, attention_mask
        raise NotImplementedError(f"{self.name} decoder adapter does not expose linear-attention layers")

    def attention_output(self, layer: nn.Module, attn_output: torch.Tensor) -> torch.Tensor:
        output = self.raw_attention_output(layer, attn_output)
        if self.attention_output_norm_path is not None:
            output = self._maybe_first(self._required_attr(layer, self.attention_output_norm_path)(output))
        return output

    def raw_attention_output(self, layer: nn.Module, attn_output: torch.Tensor) -> torch.Tensor:
        return _project(self._required_attr(layer, self.o_proj_path), attn_output)

    def split_adarms_attention_output(self, layer: nn.Module, attn_output: torch.Tensor) -> torch.Tensor:
        """Project attention inside split-adaRMS blocks.

        OpenPI-style decoders gate the raw projection. Backends whose decoder
        places an output norm before the residual can override this capability
        without adding a backend-name branch to the layerwise model.
        """

        return self.raw_attention_output(layer, attn_output)

    def post_attention_norm(self, layer: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
        return self._maybe_first(self._required_attr(layer, self.post_attention_norm_path)(hidden_states))

    def post_attention_residual_norm(
        self,
        layer: nn.Module,
        residual: torch.Tensor,
        delta: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply residual add followed by post-attention norm, fusing when selected."""
        norm = self._required_attr(layer, self.post_attention_norm_path)
        from enactive.modeling.ops.arithmetic_spec import RMS_NORM_TRITON_FUSED

        if (
            getattr(norm, "_enactive_rms_norm_selection", None) == RMS_NORM_TRITON_FUSED
            and getattr(norm, "dense", None) is None
            and not norm._forward_pre_hooks
            and not norm._forward_hooks
        ):
            from functools import partial
            from transformers.models.gemma.modeling_gemma import GemmaRMSNorm
            from enactive.modeling.ops.arithmetic import apply_fused_add_gemma_rms_norm

            if isinstance(norm, GemmaRMSNorm):
                return apply_fused_add_gemma_rms_norm(
                    norm, residual, delta, partial(GemmaRMSNorm.forward, norm)
                )
        updated = residual + delta
        return updated, self._maybe_first(norm(updated))

    def mlp(self, layer: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
        output = self.raw_mlp(layer, hidden_states)
        if self.mlp_output_norm_path is not None:
            output = self._required_attr(layer, self.mlp_output_norm_path)(output)
        return output

    def raw_mlp(self, layer: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
        return _project(self._required_attr(layer, self.mlp_path), hidden_states)

    def split_adarms_mlp_output(self, layer: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
        """Run the MLP inside split-adaRMS blocks before its residual gate."""

        return self.raw_mlp(layer, hidden_states)

    def final_norm(self, model: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
        return self._maybe_first(self._required_attr(model, self.final_norm_path)(hidden_states))

    @staticmethod
    def _maybe_first(value):
        if isinstance(value, tuple):
            return value[0]
        return value
