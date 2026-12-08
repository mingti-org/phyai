# Adapted from Hugging Face Transformers Qwen3-VL (Apache License 2.0).
# Copyright 2025 The Qwen Team and The HuggingFace Inc. team.
# https://www.apache.org/licenses/LICENSE-2.0
"""Qwen3-VL vision execution with per-call, non-differentiable layout reuse.

The arithmetic below follows Transformers 4.57.1's Qwen3-VL vision forward.
Only grid/length preparation moves to the CPU. Learned position interpolation,
attention kernels, module calls, parameters and state-dict names remain native.
"""
from dataclasses import dataclass
from types import MethodType

import torch
import torch.nn.functional as F
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    ALL_ATTENTION_FUNCTIONS,
    Qwen3VLVisionModel,
    apply_rotary_pos_emb_vision,
    eager_attention_forward,
)


@dataclass(frozen=True)
class VisionLayout:
    grid: torch.Tensor
    cu_seqlens: torch.Tensor
    lengths: tuple[int, ...]
    max_seqlen: int

    @classmethod
    def prepare(cls, grid_thw, device):
        # A bounded copy at most once per visual call, not scalar reads in each
        # layer. This is metadata; no feature or learned tensor is detached.
        grid = grid_thw.detach().to(device="cpu")
        lengths = torch.repeat_interleave(grid[:, 1] * grid[:, 2], grid[:, 0])
        cu = lengths.cumsum(dim=0, dtype=grid.dtype if torch.jit.is_tracing() else torch.int32)
        cu = F.pad(cu, (1, 0), value=0).to(device=device, non_blocking=True)
        values = tuple(lengths.tolist())
        return cls(grid, cu, values, max(values))


def vision_embeddings(visual, pixels, layout):
    hidden_states = visual.patch_embed(pixels)
    hidden_states = hidden_states + visual.fast_pos_embed_interpolate(layout.grid)
    rotary_pos_emb = visual.rot_pos_emb(layout.grid)
    seq_len = hidden_states.size(0)
    hidden_states = hidden_states.reshape(seq_len, -1)
    rotary_pos_emb = rotary_pos_emb.reshape(seq_len, -1)
    emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
    return hidden_states, (emb.cos(), emb.sin())


def vision_attention_forward(
    self, hidden_states, cu_seqlens, rotary_pos_emb=None, position_embeddings=None,
    *, sequence_lengths, max_seqlen, **kwargs,
):
    seq_length = hidden_states.shape[0]
    query_states, key_states, value_states = (
        self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1)
        .permute(1, 0, 2, 3).unbind(0)
    )
    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb_vision(query_states, key_states, cos, sin)
    query_states = query_states.transpose(0, 1).unsqueeze(0)
    key_states = key_states.transpose(0, 1).unsqueeze(0)
    value_states = value_states.transpose(0, 1).unsqueeze(0)
    attention_interface = eager_attention_forward
    if self.config._attn_implementation != "eager":
        attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]
    if self.config._attn_implementation == "flash_attention_2":
        attn_output, _ = attention_interface(
            self, query_states, key_states, value_states, attention_mask=None,
            scaling=self.scaling, dropout=0.0 if not self.training else self.attention_dropout,
            cu_seq_lens_q=cu_seqlens, cu_seq_lens_k=cu_seqlens,
            max_length_q=max_seqlen, max_length_k=max_seqlen,
            is_causal=False, **kwargs,
        )
    else:
        splits = [torch.split(tensor, sequence_lengths, dim=2)
                  for tensor in (query_states, key_states, value_states)]
        attn_outputs = [
            attention_interface(
                self, q, k, v, attention_mask=None, scaling=self.scaling,
                dropout=0.0 if not self.training else self.attention_dropout,
                is_causal=False, **kwargs,
            )[0]
            for q, k, v in zip(*splits)
        ]
        attn_output = torch.cat(attn_outputs, dim=1)
    attn_output = attn_output.reshape(seq_length, -1).contiguous()
    return self.proj(attn_output)


def vision_forward(self, hidden_states, grid_thw, **kwargs):
    layout = VisionLayout.prepare(grid_thw, hidden_states.device)
    hidden_states, position_embeddings = vision_embeddings(self, hidden_states, layout)
    deepstack_feature_lists = []
    for layer_num, block in enumerate(self.blocks):
        hidden_states = block(
            hidden_states, cu_seqlens=layout.cu_seqlens,
            position_embeddings=position_embeddings,
            sequence_lengths=layout.lengths, max_seqlen=layout.max_seqlen, **kwargs,
        )
        if layer_num in self.deepstack_visual_indexes:
            deepstack_feature_lists.append(
                self.deepstack_merger_list[self.deepstack_visual_indexes.index(layer_num)](hidden_states)
            )
    return self.merger(hidden_states), deepstack_feature_lists


def _bind_forward(module, forward):
    # Accelerate dispatch hooks call _old_forward inside their device/offload
    # wrapper. Keep that wrapper and its lifecycle intact when already installed.
    target = "_old_forward" if hasattr(module, "_hf_hook") else "forward"
    setattr(module, target, MethodType(forward, module))


def prepare_qwen3_vision(visual):
    """Select project forwards on this tower only, preserving module identity.

    No process-global class patch, wrapper modules, parameter reconstruction or
    RNG consumption. Keep __call__ and existing Accelerate dispatch wrappers.
    """
    if getattr(visual, "_enactive_prepared_layout", False):
        return visual
    if type(visual) is not Qwen3VLVisionModel:
        raise TypeError("prepared Qwen3-VL layout requires the native Qwen3VLVisionModel")
    _bind_forward(visual, vision_forward)
    for block in visual.blocks:
        _bind_forward(block.attn, vision_attention_forward)
    visual._enactive_prepared_layout = True
    return visual
