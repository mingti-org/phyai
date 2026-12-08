"""Native Qwen integer positions before H2D; no duplicate prompt positions."""
from copy import deepcopy
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn
from transformers import TrainingArguments
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLConfig, Qwen3VLForConditionalGeneration, Qwen3VLModel,
)

from enactive.modeling.components.vlm.qwen3_vl import Qwen3VLBackend
from enactive.modeling.models.layerwise.action_flow.model import ActionFlowCore
from enactive.training.sft.runtime_config import TrainerRuntimeConfig
from enactive.training.sft.vla_trainer import VLACoTrainer


def rope_owner():
    owner = SimpleNamespace(config=SimpleNamespace(
        vision_config=SimpleNamespace(spatial_merge_size=2),
        image_token_id=90, video_token_id=91, vision_start_token_id=89,
    ))
    owner.get_rope_index = MethodType(Qwen3VLModel.get_rope_index, owner)
    return owner


def layout_case(case):
    image = [89, 90, 90, 90, 90, 88]
    video = [7, 89, 91, 91, 91, 91, 88]
    image_grid = video_grid = None
    if case == "text":
        sequences = [[3, 4, 5], [3, 4]]
    elif case == "four_views":
        sequences = [[7] + image * 4 + [11, 12], [8, 9] + image * 2 + [13]]
        image_grid = torch.tensor([[1, 4, 4]] * 6)
    else:
        sequences = [[7] + image + video * 2 + [13, 14], [8, 9] + image + [15]]
        image_grid, video_grid = torch.tensor([[1, 4, 4]] * 2), torch.tensor([[2, 4, 4]])
    length = max(map(len, sequences)) + 2
    # Both padding sides, unequal full/prompt lengths, FAST-like token suffix.
    ids = torch.tensor([row + [0] * (length-len(row)) if i == 0 else [0] * (length-len(row)) + row
                        for i, row in enumerate(sequences)])
    return dict(input_ids=ids, attention_mask=(ids != 0).long(), image_grid_thw=image_grid,
                video_grid_thw=video_grid, prompt_input_ids=ids[:, :-2], prompt_attention_mask=(ids[:, :-2] != 0).long())


@pytest.mark.parametrize("case", ["text", "four_views", "image_video"])
def test_native_cpu_layout_is_pure_and_uses_full_sequence(case):
    owner, backend, batch = rope_owner(), Qwen3VLBackend(), layout_case(case)
    snapshots = {k: v.clone() for k, v in batch.items() if isinstance(v, torch.Tensor)}
    expected = owner.get_rope_index(**{k: batch[k] for k in ("input_ids", "attention_mask", "image_grid_thw", "video_grid_thw")})
    rng = torch.get_rng_state().clone()
    actual = backend.prepare_cpu_training_layout(owner, batch)
    assert torch.equal(actual["position_ids"], expected[0])
    assert actual["position_ids"].shape == (3, *batch["input_ids"].shape)
    assert torch.equal(rng, torch.get_rng_state())
    for key, value in snapshots.items():
        assert torch.equal(batch[key], value), key
    with patch.object(owner, "get_rope_index", side_effect=AssertionError("must use explicit positions")):
        assert backend.prepare_cpu_training_layout(owner, {**batch, **actual}) == {}


def test_trainer_prepares_only_training_and_respects_forward_positions(tmp_path):
    model = nn.Linear(1, 1)
    model.understander_backend = Qwen3VLBackend()
    model.cpu_input_names = ActionFlowCore.cpu_input_names
    owner = rope_owner()
    model.prepare_cpu_training_inputs = lambda batch: model.understander_backend.prepare_cpu_training_layout(owner, batch)
    trainer = VLACoTrainer(model=model, args=TrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to=[]),
                          trainer_runtime_config=TrainerRuntimeConfig(train_diagnostics_grad_coverage_steps=0))
    trainer.filter_forward_inputs = False
    batch = layout_case("four_views")
    with patch.object(owner, "get_rope_index", wraps=owner.get_rope_index) as index:
        prepared = trainer._prepare_inputs(batch)
        assert index.call_count == 1
        assert "position_ids" not in batch
        trainer._prepare_inputs(prepared)
        assert index.call_count == 1
        model.eval()
        assert "position_ids" not in trainer._prepare_inputs(batch)
        model.train()
        trainer.model_forward_kwargs["position_ids"] = None
        assert "position_ids" not in trainer._prepare_inputs(batch)
        assert index.call_count == 1
    assert ActionFlowCore.cpu_input_names <= trainer._cpu_input_names


def context_position_pair(device="cpu", dtype=torch.float32):
    """Same temporal visual and text stacks; only integer preparation moves."""
    torch.manual_seed(781)
    config = Qwen3VLConfig(
        image_token_id=90, video_token_id=91, vision_start_token_id=89, vision_end_token_id=88,
        text_config=dict(vocab_size=96, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                         rope_scaling={"rope_type": "default", "mrope_section": [2, 1, 1]}),
        vision_config=dict(depth=4, hidden_size=32, out_hidden_size=32, intermediate_size=64,
                           num_heads=4, patch_size=2, temporal_patch_size=2, spatial_merge_size=2,
                           num_position_embeddings=16, deepstack_visual_indexes=[0, 3]),
    )
    config._attn_implementation = "sdpa"
    model = Qwen3VLForConditionalGeneration(config).to(device=device, dtype=dtype).train()
    backend = Qwen3VLBackend()
    memory_config = dict(type="video_vit", temporal_attention_every=4, temporal_causal=True,
                         temporal_attn_mode="joint_causal_replace", output_mode="current_only")
    builder = backend.create_und_context_builder(model, visual_memory=memory_config)
    builder.prepare_model(model)
    other = deepcopy(model)
    other_builder = backend.create_und_context_builder(other, visual_memory=memory_config)
    cpu = layout_case("four_views")
    batch = {k: v.to(device) if k in {"input_ids", "attention_mask"} else v for k, v in cpu.items()
             if not k.startswith("prompt_")}
    batch.update(pixel_values=torch.randn(96, 24, device=device, dtype=dtype),
                 visual_memory_pixel_values_videos=torch.randn(64, 24, device=device, dtype=dtype),
                 visual_memory_video_grid_thw=torch.tensor([[2, 4, 4]] * 2),
                 visual_memory_image_counts_per_sample=torch.tensor([4, 2]),
                 visual_memory_sample_indices=torch.tensor([0, 1]), visual_memory_global_step=19)
    positions = backend.prepare_cpu_training_layout(other, cpu)["position_ids"].to(device)
    results = []
    for vlm, context_builder, prepared_positions in ((model, builder, None), (other, other_builder, positions)):
        context = context_builder.build(**batch, position_ids=prepared_positions)
        outputs = vlm.model.language_model(
            inputs_embeds=context["inputs_embeds"], attention_mask=batch["attention_mask"],
            position_ids=context["position_ids"], visual_pos_masks=context["deepstack_visual_pos_masks"],
            deepstack_visual_embeds=context["deepstack_visual_embeds"], use_cache=False,
        )
        loss = vlm.lm_head(outputs.last_hidden_state).float().square().mean()
        loss.backward()
        results.append((context, loss.detach(), {n: None if p.grad is None else p.grad.detach().clone()
                                                for n, p in vlm.named_parameters()}))
    torch.testing.assert_close(results[0], results[1], rtol=0, atol=0)
    return {"visual_text_outputs_gradients_exact": True, "temporal_attention_preserved": True}


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_context_positions_preserve_temporal_vision_text_masks_and_gradients(dtype):
    context_position_pair(dtype=dtype)
