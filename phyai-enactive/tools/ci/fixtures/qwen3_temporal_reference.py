"""Frozen numerical reference from 13b5c4a8; tests only, never a training path."""
from functools import partial
from typing import Optional
import torch
import torch.nn.functional as F
from enactive.modeling.components.visual_memory.temporal_vit import apply_temporal_attention, apply_temporal_replace_block

def reference_temporal_forward(
    self,
    visual,
    pixel_values: torch.Tensor,
    grid_thw: torch.LongTensor,
    pose_delta: Optional[torch.Tensor] = None,
    frame_gaps: Optional[torch.Tensor] = None,
    global_step: Optional[int] = None,
):
    hidden_states = visual.patch_embed(pixel_values)

    pos_embeds = visual.fast_pos_embed_interpolate(grid_thw)
    hidden_states = hidden_states + pos_embeds

    rotary_pos_emb = visual.rot_pos_emb(grid_thw)
    seq_len, _ = hidden_states.size()
    hidden_states = hidden_states.reshape(seq_len, -1)
    rotary_pos_emb = rotary_pos_emb.reshape(seq_len, -1)
    emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
    position_embeddings = (emb.cos(), emb.sin())

    cu_seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]).cumsum(
        dim=0,
        dtype=grid_thw.dtype if torch.jit.is_tracing() else torch.int32,
    )
    cu_seqlens = F.pad(cu_seqlens, (1, 0), value=0)

    deepstack_feature_lists = []
    deepstack_indexes = list(getattr(visual, "deepstack_visual_indexes", []))
    for layer_idx, block in enumerate(visual.blocks):
        if self.temporal_config.uses_temporal_attention(layer_idx):
            if self.temporal_config.replaces_spatial_attention:
                # This replacement bypasses GradientCheckpointingLayer.__call__.
                # Bind this layer's inputs now so backward cannot capture a later block.
                temporal_forward = partial(
                    apply_temporal_replace_block,
                    block,
                    grid_thw=grid_thw,
                    ops=self.temporal_ops,
                    config=self.temporal_config,
                    pose_delta=pose_delta,
                    frame_gaps=frame_gaps,
                    global_step=global_step,
                    position_embeddings=position_embeddings,
                )
                if block.training and block.gradient_checkpointing:
                    hidden_states = block._gradient_checkpointing_func(temporal_forward, hidden_states)
                else:
                    hidden_states = temporal_forward(hidden_states)
            else:
                hidden_states = block(
                    hidden_states,
                    cu_seqlens=cu_seqlens,
                    position_embeddings=position_embeddings,
                )
                hidden_states = apply_temporal_attention(
                    block,
                    hidden_states,
                    grid_thw,
                    ops=self.temporal_ops,
                    config=self.temporal_config,
                    pose_delta=pose_delta,
                    frame_gaps=frame_gaps,
                    global_step=global_step,
                    position_embeddings=position_embeddings,
                )
        else:
            hidden_states = block(
                hidden_states,
                cu_seqlens=cu_seqlens,
                position_embeddings=position_embeddings,
            )
        if layer_idx in deepstack_indexes:
            merger_idx = deepstack_indexes.index(layer_idx)
            deepstack_feature = visual.deepstack_merger_list[merger_idx](hidden_states)
            deepstack_feature_lists.append(deepstack_feature)

    hidden_states = visual.merger(hidden_states)
    return hidden_states, deepstack_feature_lists
