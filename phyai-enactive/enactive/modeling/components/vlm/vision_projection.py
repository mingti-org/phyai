"""Optional SigLIP projection graphs that preserve existing parameter ownership."""

from __future__ import annotations

import inspect

import torch
import torch.nn.functional as F
from torch import nn
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.siglip.modeling_siglip import SiglipAttention, eager_attention_forward
from transformers.utils import logging

_EXPLICIT_ATTENTION_OUTPUT = "output_attentions" in inspect.signature(SiglipAttention.forward).parameters
logger = logging.get_logger(__name__)


def _projection_layers(module: SiglipAttention) -> tuple[nn.Linear, nn.Linear, nn.Linear]:
    layers = (module.q_proj, module.k_proj, module.v_proj)
    if any(type(layer) is not nn.Linear for layer in layers):
        raise ValueError(
            "vision_qkv_layout='packed' requires ordinary Linear children. "
            "Wrap the complete attention module with FSDP; separately wrapped QKV "
            "children cannot be bypassed."
        )
    for layer in layers:
        if layer.in_features != module.embed_dim or layer.out_features != module.embed_dim:
            raise ValueError("Packed SigLIP QKV requires equal square projections")
        if layer.weight.shape != (module.embed_dim, module.embed_dim):
            raise ValueError("Packed SigLIP QKV requires fully materialized projection weights")
    biases = [layer.bias for layer in layers]
    if any(bias is None for bias in biases) and not all(bias is None for bias in biases):
        raise ValueError("Packed SigLIP QKV requires all or no projection biases")
    tensors = [layer.weight for layer in layers] + [bias for bias in biases if bias is not None]
    if len({(tensor.dtype, tensor.device) for tensor in tensors}) != 1:
        raise ValueError("Packed SigLIP QKV requires a common projection dtype and device")
    return layers


def _packed_qkv(module: SiglipAttention, hidden_states: torch.Tensor) -> tuple[torch.Tensor, ...]:
    layers = _projection_layers(module)
    weight = torch.cat([layer.weight for layer in layers], dim=0)
    bias = torch.cat([layer.bias for layer in layers], dim=0) if layers[0].bias is not None else None
    # The sequence-first layout also preserves packed-linear arithmetic for B>1.
    projected = F.linear(hidden_states.transpose(0, 1), weight, bias)
    projected = projected.unflatten(-1, (3, module.embed_dim)).permute(2, 0, 1, 3).contiguous()
    # Same QKV/S/B/H storage and B/S/H views, with one partition backward
    # instead of three select-backward nodes and redundant dimension changes.
    return tuple(part.transpose(0, 1) for part in projected.unbind(0))


class PackedSiglipAttention(SiglipAttention):
    """Keep SigLIP attention semantics while jointly projecting Q, K and V.

    The original three Linear modules and their parameters remain authoritative.
    Concatenation is differentiable and never casts or persists packed weights.
    Distributed wrapping must materialize the complete attention owner before
    this forward; independent QKV child wrappers are rejected at execution.
    """

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        output_attentions: bool = False,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        del kwargs
        batch_size, seq_length, embed_dim = hidden_states.shape
        queries, keys, values = _packed_qkv(self, hidden_states)
        queries = queries.view(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)
        keys = keys.view(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)
        values = values.view(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)

        attention_interface = self._attention_interface(output_attentions)
        attn_output, attn_weights = attention_interface(
            self,
            queries,
            keys,
            values,
            attention_mask,
            is_causal=self.is_causal,
            scaling=self.scale,
            dropout=0.0 if not self.training else self.dropout,
        )
        attn_output = attn_output.reshape(batch_size, seq_length, embed_dim).contiguous()
        attn_output = self.out_proj(attn_output)
        if _EXPLICIT_ATTENTION_OUTPUT and not output_attentions:
            attn_weights = None
        return attn_output, attn_weights

    def _attention_interface(self, output_attentions: bool):
        implementation = self.config._attn_implementation
        if implementation == "eager":
            return eager_attention_forward
        if _EXPLICIT_ATTENTION_OUTPUT and implementation == "sdpa" and output_attentions:
            logger.warning_once("SDPA does not support output_attentions=True; falling back to eager attention.")
            return eager_attention_forward
        return ALL_ATTENTION_FUNCTIONS[implementation]


def configure_siglip_qkv_projection(vision_model: nn.Module, *, implementation: str) -> int:
    """Select projection arithmetic within a vision subtree before wrapping.

    ``separate`` is a no-op on ordinary SigLIP and restores configured instances.
    Module identity, child modules, parameters and state-dict names are preserved.
    Only ordinary SigLIP attention is eligible; custom subclasses or instance
    forwards are rejected when selecting packed execution.
    """
    from enactive.modeling.components.vlm.vision_attention import configure_siglip_attention

    return configure_siglip_attention(vision_model, projection=implementation)


__all__ = ["PackedSiglipAttention", "configure_siglip_qkv_projection"]
