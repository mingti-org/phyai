"""Gradient contracts for Pi knowledge insulation."""

from __future__ import annotations

from enactive.modeling.models.layerwise.components import build_generator_core

import os
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import TrainingArguments
from transformers.feature_extraction_utils import BatchFeature

from enactive.modeling.components.vlm.qwen3_5 import (
    Qwen35Config,
    Qwen35DecoderAdapter,
    Qwen35ForConditionalGeneration,
)
from enactive.modeling.models.common.flow_matching_config import FlowmatchingGeneratorConfig
from enactive.modeling.models.common.flow_matching_state import initialize_flow_matching_state
from enactive.modeling.models.common.training_features import detach_kv_cache
from enactive.modeling.models.layerwise.action_flow.flow_matching_generator import LayerwiseFlowMatchingGenerator
from enactive.modeling.models.layerwise.model import LayerwiseModel
from enactive.training.sft.vla_trainer import VLACoTrainer


class _ToyPiFlow(LayerwiseFlowMatchingGenerator):
    def __init__(self, *, enable_knowledge_insulation: bool) -> None:
        nn.Module.__init__(self)
        self.generator_memory = None
        self.config = SimpleNamespace(
            action_horizon=2,
            enable_knowledge_insulation=enable_knowledge_insulation,
            training_noise_std=0.0,
            state_input_mode="gen",
        )
        self.generator_scale = nn.Parameter(torch.tensor(1.0))
        self.use_abs_loss = False
        self.paths: list[str] = []
        initialize_flow_matching_state(self)

    def _ensure_bound(self):
        return self

    def _build_action_gen(self, noisy_actions, time):
        return noisy_actions, time[:, None]

    def _build_gen_tokens(self, *, und_context, state, action_features, generator_memory_context=None):
        del und_context
        state_token = torch.zeros_like(action_features[:, :1])
        tokens = torch.cat([state_token, action_features], dim=1)
        mask = torch.ones(tokens.shape[:2], dtype=torch.bool)
        positions = torch.arange(tokens.shape[1]).expand(tokens.shape[0], -1)
        return tokens, mask, positions

    def _encode_prefix(
        self,
        und_context,
        und_ar_mask=None,
        return_hidden=False,
        insulate_action_gradients=False,
    ):
        del und_ar_mask
        hidden = und_context["inputs_embeds"]
        cache = (hidden.mean(dim=1, keepdim=True),)
        if insulate_action_gradients:
            cache = detach_kv_cache(cache)
        return cache, hidden if return_hidden else None, False

    def _read_suffix(self, *, und_cache, gen_tokens, **kwargs):
        del kwargs
        self.paths.append("cache")
        signal = und_cache[0] * self.generator_scale
        return signal.expand(-1, gen_tokens.shape[1], -1)

    def _project_action_output(self, hidden_states):
        return hidden_states


def _forward(*, enable_ki: bool, return_und_hidden: bool):
    flow = _ToyPiFlow(enable_knowledge_insulation=enable_ki)
    flow._enactive_profile_step_enabled = True
    und_inputs = torch.ones(1, 2, 1, requires_grad=True)
    condition = BatchFeature(
        {
            "pi_und_context": BatchFeature(
                {
                    "inputs_embeds": und_inputs,
                    "position_ids": torch.arange(2).unsqueeze(0),
                    "und_pad_mask": torch.ones(1, 2, dtype=torch.bool),
                }
            ),
            "return_und_hidden": return_und_hidden,
        }
    )
    action_input = BatchFeature(
        {
            "state": torch.zeros(1, 1, 1),
            "action": torch.zeros(1, 2, 1),
            "action_mask": torch.ones(1, 2, 1),
        }
    )
    outputs = flow(
        condition=condition,
        observation=BatchFeature(),
        action_input=action_input,
        noise=torch.zeros(1, 2, 1),
        time=torch.full((1,), 0.5),
    )
    return flow, und_inputs, outputs


class _CaptureGenerator(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.flow_model = None
        self.condition = None

    def forward(self, *, condition, **kwargs):
        del kwargs
        self.condition = condition
        return BatchFeature(data={"loss": torch.tensor(1.0)})


def _capture_pi_condition(lm_labels: torch.Tensor) -> BatchFeature:
    model = object.__new__(LayerwiseModel)
    nn.Module.__init__(model)
    model._execution = build_generator_core("action_flow")
    model.config = SimpleNamespace(cognitive_map={})
    model.understander_runtime = SimpleNamespace(
        build_context=lambda **_: BatchFeature(
            {
                "inputs_embeds": torch.zeros(1, 3, 2),
                "und_pad_mask": torch.ones(1, 3, dtype=torch.bool),
                "position_ids": torch.arange(3).unsqueeze(0),
            }
        )
    )
    generator = _CaptureGenerator()
    model.generator = generator
    model._shift_lm_labels_for_und = lambda **_: lm_labels
    model._align_sequence_for_memory_replacements = lambda sequence, **_: sequence
    model._discrete_action_classifier = lambda: None
    model._compute_und_lm_outputs = lambda **_: {}
    model._compute_discrete_action_outputs = lambda **_: {}

    model._forward_vla_inner(
        compute_lm=True,
        input_ids=torch.tensor([[1, 2, 3]]),
        attention_mask=torch.ones(1, 3, dtype=torch.long),
        position_ids=torch.arange(3).unsqueeze(0),
        labels=lm_labels,
        prompt_input_ids=None,
        prompt_attention_mask=None,
        pixel_values=None,
        image_grid_thw=None,
        video_grid_thw=None,
        pixel_values_videos=None,
        generator_images=None,
        action_input=BatchFeature(),
        run_generator=True,
    )
    assert generator.condition is not None
    return generator.condition


def test_pi_keeps_lm_hidden_states_in_graph_without_valid_labels() -> None:
    action_only = _capture_pi_condition(torch.full((1, 3), -100, dtype=torch.long))
    with_language = _capture_pi_condition(
        torch.tensor([[-100, 7, -100]], dtype=torch.long)
    )

    torch.testing.assert_close(
        action_only["und_aux_labels"],
        torch.full((1, 3), -100, dtype=torch.long),
    )
    torch.testing.assert_close(
        with_language["und_aux_labels"],
        torch.tensor([[-100, 7, -100]], dtype=torch.long),
    )


def test_all_ignored_lm_labels_return_graph_connected_zero_loss() -> None:
    class TinyUnderstander(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(4, 4, bias=False)
            self.lm_head = nn.Linear(4, 7, bias=False)

    model = object.__new__(LayerwiseModel)
    nn.Module.__init__(model)
    model._execution = build_generator_core("action_flow")
    model.understander = TinyUnderstander()
    und_output = model.understander.proj(torch.randn(2, 3, 4))
    lm_labels = torch.full((2, 3), -100, dtype=torch.long)

    outputs = model._compute_und_lm_outputs(
        und_output=und_output,
        lm_labels=lm_labels,
    )

    assert torch.isfinite(outputs["loss_lm"])
    assert outputs["loss_lm"].item() == 0.0
    outputs["loss_lm"].backward()
    assert model.understander.proj.weight.grad is not None
    assert model.understander.lm_head.weight.grad is not None
    assert torch.count_nonzero(model.understander.proj.weight.grad) == 0
    assert torch.count_nonzero(model.understander.lm_head.weight.grad) == 0


def test_masked_lm_loss_matches_cross_entropy_mean() -> None:
    class TinyUnderstander(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lm_head = nn.Linear(4, 7, bias=False)

    model = object.__new__(LayerwiseModel)
    nn.Module.__init__(model)
    model._execution = build_generator_core("action_flow")
    model.understander = TinyUnderstander()
    und_output = torch.randn(2, 3, 4)
    lm_labels = torch.tensor([[-100, 2, 3], [4, -100, 1]])

    outputs = model._compute_und_lm_outputs(
        und_output=und_output,
        lm_labels=lm_labels,
        return_lm_logits=True,
    )
    expected = torch.nn.functional.cross_entropy(
        outputs["lm_logits"].reshape(-1, 7),
        lm_labels.reshape(-1),
        ignore_index=-100,
    )

    torch.testing.assert_close(outputs["loss_lm"], expected)


class _TinyFSDPPolicy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.understander = nn.Module()
        self.understander.proj = nn.Linear(4, 4, bias=False)
        self.understander.lm_head = nn.Linear(4, 7, bias=False)
        self.action_head = nn.Linear(4, 2, bias=False)

    def _unwrap_vlm_model(self):
        return self.understander

    def forward(self, inputs: torch.Tensor, lm_labels: torch.Tensor) -> torch.Tensor:
        und_output = self.understander.proj(inputs)
        action_loss = self.action_head(und_output.detach()).square().mean()
        lm_outputs = LayerwiseModel._compute_und_lm_outputs(
            self,
            und_output=und_output,
            lm_labels=lm_labels,
        )
        return action_loss + lm_outputs["loss_lm"]


def _run_fsdp_mixed_lm_accumulation(rank: int, world_size: int, init_file: str) -> None:
    import torch.distributed as dist
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    torch.cuda.set_device(rank)
    dist.init_process_group(
        backend="nccl",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        torch.manual_seed(0)
        device = torch.device("cuda", rank)
        model = FSDP(
            _TinyFSDPPolicy().to(device),
            device_id=device,
            sync_module_states=True,
            use_orig_params=True,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        inputs = torch.randn(1, 3, 4, device=device)
        valid = torch.tensor([[-100, 2, 3]], device=device)
        ignored = torch.full((1, 3), -100, dtype=torch.long, device=device)
        labels = (valid, ignored) if rank == 0 else (ignored, valid)

        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            with model.no_sync():
                first_loss = model(inputs, labels[0])
                assert torch.isfinite(first_loss)
                first_loss.backward()
            second_loss = model(inputs, labels[1])
            assert torch.isfinite(second_loss)
            second_loss.backward()
            optimizer.step()
            labels = labels[::-1]
        torch.cuda.synchronize(device)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    os.environ.get("ENACTIVE_RUN_GPU_FSDP_TEST") != "1"
    or torch.cuda.device_count() < 2,
    reason=(
        "FSDP mixed-LM accumulation contract requires explicit opt-in and two CUDA devices"
    ),
)
def test_fsdp_accumulates_mixed_lm_graphs_across_ranks(tmp_path) -> None:
    torch.multiprocessing.spawn(
        _run_fsdp_mixed_lm_accumulation,
        args=(2, str(tmp_path / "fsdp-init")),
        nprocs=2,
        join=True,
    )


def _tiny_qwen35_config() -> Qwen35Config:
    return Qwen35Config(
        text_config={
            "vocab_size": 128,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "layer_types": ["linear_attention", "full_attention"],
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_num_key_heads": 4,
            "linear_num_value_heads": 4,
            "rms_norm_eps": 1e-6,
            "attention_bias": False,
            "attention_dropout": 0.0,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10_000.0,
                "partial_rotary_factor": 1.0,
                "mrope_section": [2, 1, 1],
            },
        },
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "out_hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 4,
            "patch_size": 16,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "in_channels": 3,
            "deepstack_visual_indexes": [],
        },
        image_token_id=120,
        video_token_id=121,
    )


def _tiny_hybrid_flow() -> tuple[LayerwiseFlowMatchingGenerator, Qwen35DecoderAdapter]:
    vlm = Qwen35ForConditionalGeneration(_tiny_qwen35_config())
    adapter = Qwen35DecoderAdapter(vlm)
    flow = LayerwiseFlowMatchingGenerator(
        FlowmatchingGeneratorConfig(
            action_dim=4,
            action_horizon=2,
            max_state_dim=4,
            generator_hidden_size=32,
            generator_intermediate_size=64,
            generator_attention_layout="full",
            adarms_layout="split_per_norm",
            enable_relative_aux_abs_loss=False,
            enable_knowledge_insulation=True,
            vlm_und_causal=True,
            num_inference_timesteps=2,
        )
    )
    flow.bind_vlm(vlm, decoder_adapter=adapter)
    return flow, adapter


def test_ki_detaches_action_gradient_without_lm_hidden_request() -> None:
    flow, und_inputs, outputs = _forward(enable_ki=True, return_und_hidden=False)

    outputs["loss"].backward()

    assert flow.paths == ["cache"]
    assert flow._enactive_last_forward_profile["flow_path"] == "prefix_suffix"
    assert flow._enactive_last_forward_profile["knowledge_insulation"] is True
    assert und_inputs.grad is None
    assert flow.generator_scale.grad is not None
    assert "und_output" not in outputs


def test_ki_keeps_lm_hidden_gradient_separate_from_action_gradient() -> None:
    flow, und_inputs, outputs = _forward(enable_ki=True, return_und_hidden=True)

    outputs["loss"].backward()
    assert und_inputs.grad is None

    outputs["und_output"].sum().backward()
    assert torch.count_nonzero(und_inputs.grad) == und_inputs.numel()
    assert flow.paths == ["cache"]


def test_ki_preserves_generator_hybrid_condition_projections() -> None:
    flow, adapter = _tiny_hybrid_flow()
    inputs_embeds = torch.randn(2, 5, 32, requires_grad=True)
    und_context = BatchFeature(
        {
            "inputs_embeds": inputs_embeds,
            "und_pad_mask": torch.ones(2, 5, dtype=torch.bool),
            "position_ids": torch.arange(5).view(1, 1, 5).expand(3, 2, -1),
        }
    )

    cache, _, fa2_unmasked_eligible = flow._encode_prefix(
        und_context,
        insulate_action_gradients=True,
    )

    assert fa2_unmasked_eligible is False
    generator_k, generator_v = cache[0]
    understander_owned_k, understander_owned_v = cache[-1]
    assert generator_k.requires_grad
    assert generator_v.requires_grad
    assert not understander_owned_k.requires_grad
    assert not understander_owned_v.requires_grad

    (generator_k.sum() + generator_v.sum()).backward()
    assert inputs_embeds.grad is None
    assert all(parameter.grad is None for parameter in adapter.und_model.parameters())
    generator_layer = adapter.layers(flow.generator_model)[0]
    assert torch.count_nonzero(generator_layer.self_attn.k_proj.weight.grad) > 0
    assert torch.count_nonzero(generator_layer.self_attn.v_proj.weight.grad) > 0


def test_disabled_ki_preserves_prefix_suffix_action_gradient() -> None:
    flow, und_inputs, outputs = _forward(enable_ki=False, return_und_hidden=False)

    outputs["loss"].backward()

    assert flow.paths == ["cache"]
    assert flow._enactive_last_forward_profile["flow_path"] == "prefix_suffix"
    assert flow._enactive_last_forward_profile["knowledge_insulation"] is False
    assert torch.count_nonzero(und_inputs.grad) == und_inputs.numel()


def test_ki_enables_ddp_unused_parameter_detection(tmp_path) -> None:
    flow = _ToyPiFlow(enable_knowledge_insulation=True)
    args = TrainingArguments(
        output_dir=tmp_path,
        report_to=[],
        use_cpu=True,
        ddp_find_unused_parameters=False,
    )

    trainer = VLACoTrainer(model=flow, args=args)

    assert trainer.args.ddp_find_unused_parameters is True
