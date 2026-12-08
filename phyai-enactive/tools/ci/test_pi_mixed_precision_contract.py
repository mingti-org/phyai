"""Real tiny joint action/RLT training without runtime-wide dtype hooks."""

from __future__ import annotations

from contextlib import nullcontext

import pytest
import torch
from transformers import BatchFeature, PaliGemmaConfig

from enactive.modeling.components.vlm import build_understander_backend
from enactive.modeling.models.common.training_policy import ModelTrainingPolicy
from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
from enactive.modeling.models.layerwise.action_flow.flow_matching_generator import LayerwiseFlowMatchingGenerator
from enactive.modeling.models.layerwise.model import LayerwiseModel


def tiny_joint_model(*, mixed: bool, layers: int = 2, rlt_embed_dim: int = 16):
    """Reuse the actual PaliGemma joint-training fixture at reduced dimensions."""
    torch.manual_seed(17)
    vlm = PaliGemmaConfig(
        text_config={
            "vocab_size": 32,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": layers,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "max_position_embeddings": 64,
            "pad_token_id": 0,
            "bos_token_id": 1,
            "eos_token_id": 2,
        },
        vision_config={
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": layers,
            "num_attention_heads": 2,
            "image_size": 8,
            "patch_size": 4,
        },
        image_token_index=4,
        projection_dim=16,
        hidden_size=16,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    config = build_understander_backend("paligemma").build_action_flow_config_dict(
        vlm_config=vlm,
        vlm_path="unused",
        torch_dtype=torch.float32,
        device="cpu",
        action_dim=2,
        action_horizon=3,
        generator_hidden_size=16,
        generator_intermediate_size=32,
        state_input_mode="und",
        adarms_layout="split_per_norm",
        generator_attention_layout="full",
    )
    config["vlm_config"].pop("processor_path", None)
    config.update(
        model_type="layerwise",
        generator_core="action_flow",
        rlt={"embed_dim": rlt_embed_dim, "prefix_seq_len": 16, "num_layers": layers, "num_heads": 2},
    )
    model = LayerwiseModel(ActionFlowConfig(**config)).float()
    model.set_knowledge_insulation(False)
    model.configure_training(ModelTrainingPolicy(tune_understander=True, tune_generator=True, tune_bridge=False))
    model.configure_representation_training(enabled=True)
    if mixed:
        # Native selective storage converts the VLM/Gemma stacks, then restores
        # vision stem/position and Gemma norm islands. Heads and RLT stay FP32.
        model.understander.bfloat16()
        model.generator.flow_model.generator_model.bfloat16()
        for name, parameter in model.named_parameters():
            if any(
                part in name
                for part in (
                    "patch_embedding",
                    "position_embedding",
                    "input_layernorm",
                    "post_attention_layernorm",
                    "language_model.norm",
                    "generator_model.norm",
                )
            ):
                parameter.data = parameter.data.float()
    return model.train()


def joint_batch():
    return {
        "input_ids": torch.tensor([[4] * 12 + [5, 6]]),
        "attention_mask": torch.tensor([[1] * 8 + [0] * 4 + [1, 1]]),
        "pixel_values": torch.rand(3, 3, 8, 8) * 2 - 1,
        "action_input": BatchFeature(
            {
                "state": torch.full((1, 1, 64), 0.1),
                "action": torch.full((1, 3, 2), 0.2),
                "action_mask": torch.ones(1, 3, 2, dtype=torch.bool),
            }
        ),
        "noise": torch.ones(1, 3, 2),
        "time": torch.tensor([0.3]),
        "compute_lm_loss": False,
    }


def _openpi_adarms(hidden, modulation, *, eps=1e-6):
    """Independent OpenPI RMS expression and activation-dtype output contract."""
    x = hidden.float()
    normalized = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)
    if modulation.ndim == 2:
        modulation = modulation.unsqueeze(1)
    scale, shift, gate = modulation.chunk(3, dim=-1)
    normalized = normalized * (1 + scale.float()) + shift.float()
    return normalized.to(hidden.dtype), gate.to(hidden.dtype)


@pytest.mark.parametrize("hidden_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("parameter_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("tokenwise", [False, True])
def test_split_adarms_matches_openpi_residual_and_gradients(hidden_dtype, parameter_dtype, tokenwise):
    results = []
    for apply in (LayerwiseFlowMatchingGenerator._apply_split_adarms, _openpi_adarms):
        torch.manual_seed(319)
        projection = torch.nn.Linear(8, 24, dtype=parameter_dtype)
        hidden = torch.randn(2, 3, 8, dtype=hidden_dtype, requires_grad=True)
        condition = torch.randn((2, 3, 8) if tokenwise else (2, 8), requires_grad=True)
        modulation = projection(condition.to(parameter_dtype))
        normalized, gate = apply(hidden, modulation)
        assert normalized.dtype == gate.dtype == hidden_dtype
        # Nonzero residual branch exercises all scale/shift/gate gradients.
        residual = hidden + gate * normalized.tanh()
        assert residual.dtype == hidden_dtype
        weights = torch.linspace(0.25, 1.25, hidden.numel()).reshape(hidden.shape)
        (residual.float() * weights).sum().backward()
        gradients = [value.grad for value in (hidden, condition, projection.weight, projection.bias)]
        assert all(grad is not None and grad.isfinite().all() and grad.count_nonzero() for grad in gradients)
        assert projection.weight.dtype == parameter_dtype and projection.weight.grad.dtype == parameter_dtype
        results.append((normalized.detach(), gate.detach(), residual.detach(), *gradients))
    for actual, expected in zip(*results, strict=True):
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize(
    "mixed,amp,all_bf16",
    [
        (False, False, False),
        (True, False, False),
        (False, True, False),
        (False, False, True),
    ],
    ids=["fp32", "selective-bf16", "fp32-amp-bf16", "all-bf16"],
)
def test_real_generator_block_preserves_adarms_activation_dtype_and_openpi_gradients(mixed, amp, all_bf16):
    results = []
    dtype = torch.bfloat16 if mixed or amp or all_bf16 else torch.float32
    for reference in (False, True):
        model = tiny_joint_model(mixed=mixed, layers=1)
        if all_bf16:
            model.bfloat16()
        flow = model.generator.flow_model
        layer = flow.generator_model.layers[0]
        torch.manual_seed(29)
        for projection in (flow.adarms_input_proj[0], flow.adarms_post_proj[0]):
            torch.nn.init.normal_(projection.weight, std=0.05)
            torch.nn.init.normal_(projection.bias, mean=0.1, std=0.05)
        parameter_dtypes = {name: value.dtype for name, value in flow.named_parameters()}
        if reference:
            flow._apply_split_adarms = _openpi_adarms
        residual_dtypes = []
        original_post_attention = flow._post_attention_generator_hidden

        def observe_residual(value, *args, _dtypes=residual_dtypes, _original=original_post_attention, **kwargs):
            _dtypes.append(value.dtype)
            return _original(value, *args, **kwargs)

        flow._post_attention_generator_hidden = observe_residual
        hidden = torch.randn(2, 3, 16, dtype=dtype, requires_grad=True)
        condition = torch.randn(2, 16, requires_grad=True)
        prefix_k = torch.randn(2, 1, 4, 8, dtype=dtype, requires_grad=True)
        prefix_v = torch.randn(2, 1, 4, 8, dtype=dtype, requires_grad=True)
        mask = torch.ones(2, 3, 7, dtype=torch.bool)
        mask[1, :, 3] = False
        positions = torch.arange(4, 7).expand(2, -1)
        with torch.autocast("cpu", dtype=torch.bfloat16) if amp else nullcontext():
            rotary = flow._decoder().rotary_embeddings(flow.generator_model, hidden, positions)
            output = flow._conditioned_gen_layer_body(
                layer,
                hidden,
                (prefix_k, prefix_v),
                0,
                adarms_cond=condition,
                gen_position_embeddings=rotary,
                attention_mask=mask,
            )
        assert residual_dtypes == [dtype] and output.dtype == dtype
        weights = torch.linspace(0.25, 1.25, output.numel()).reshape(output.shape)
        (output.float() * weights).sum().backward()
        gradients = {
            name: value.grad.detach().clone() for name, value in flow.named_parameters() if value.grad is not None
        }
        for name in (
            "adarms_input_proj.0.weight",
            "adarms_post_proj.0.weight",
            "generator_model.layers.0.self_attn.q_proj.weight",
            "generator_model.layers.0.mlp.up_proj.weight",
        ):
            assert gradients[name].isfinite().all() and gradients[name].count_nonzero(), name
        assert parameter_dtypes == {name: value.dtype for name, value in flow.named_parameters()}
        for name, value in (
            ("hidden", hidden),
            ("condition", condition),
            ("prefix_k", prefix_k),
            ("prefix_v", prefix_v),
        ):
            assert value.grad is not None and value.grad.isfinite().all() and value.grad.count_nonzero(), name
            gradients[name] = value.grad.detach().clone()
        results.append((output.detach(), gradients))
    torch.testing.assert_close(results[0][0], results[1][0], rtol=2e-5, atol=2e-6)
    assert results[0][1].keys() == results[1][1].keys()
    for name, actual in results[0][1].items():
        torch.testing.assert_close(actual, results[1][1][name], rtol=2e-5, atol=2e-6, msg=name)


@pytest.mark.parametrize("rlt_embed_dim", [16, 24], ids=["identity-rlt-input", "projected-rlt-input"])
@pytest.mark.parametrize(
    "mixed,amp,all_bf16",
    [(False, False, False), (False, True, False), (True, False, False), (False, False, True)],
    ids=["fp32", "fp32-amp-bf16", "selective-bf16", "all-bf16"],
)
def test_real_joint_forward_backward_without_dtype_hooks(mixed, amp, all_bf16, rlt_embed_dim):
    model = tiny_joint_model(mixed=mixed, rlt_embed_dim=rlt_embed_dim)
    if all_bf16:
        model.bfloat16()
    # The matched runtime adapter (and its all-module hooks) is never imported.
    assert not any(module._forward_pre_hooks for module in model.modules())
    parameters = {name: parameter.dtype for name, parameter in model.named_parameters()}
    if mixed:
        vision = model.understander.model.vision_tower.vision_model
        assert vision.embeddings.patch_embedding.weight.dtype == torch.float32
        assert vision.embeddings.position_embedding.weight.dtype == torch.float32
        assert vision.encoder.layers[0].layer_norm1.weight.dtype == torch.bfloat16
        assert model.understander.model.language_model.layers[0].input_layernorm.weight.dtype == torch.float32
        assert model.generator.flow_model.generator_model.layers[0].mlp.gate_proj.weight.dtype == torch.bfloat16
        assert all(p.dtype == torch.float32 for p in model.rlt_module.parameters())
    if all_bf16:
        assert set(parameters.values()) == {torch.bfloat16}
    prefixes = (
        "understander.model.vision_tower",
        "understander.model.language_model",
        "generator.flow_model.generator_model.layers.0",
        "generator.flow_model.generator_model.layers.1",
        "rlt_module.encoder",
        "rlt_module.decoder",
        "generator.flow_model.action_out_proj",
    )
    before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    batch = joint_batch()
    nonzero_gradient = set()
    # Preserve the genuine initializer: its zero action projection initially
    # blocks upstream action gradients. Real updates must open that path.
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        context = torch.autocast("cpu", dtype=torch.bfloat16) if amp else nullcontext()
        with context:
            output = model(**batch)
        torch.testing.assert_close(output["loss"], output["loss_action"] + output["loss_representation"])
        output["loss"].backward()
        assert torch.isfinite(output["loss"])
        for name, parameter in model.named_parameters():
            assert parameter.dtype == parameters[name], name
            if parameter.grad is not None:
                assert parameter.grad.dtype == parameter.dtype and parameter.grad.isfinite().all(), name
                if parameter.grad.count_nonzero():
                    nonzero_gradient.update(prefix for prefix in prefixes if name.startswith(prefix))
        optimizer.step()
    assert set(prefixes) == nonzero_gradient
    for prefix in prefixes:
        assert any(
            not torch.equal(before[name], parameter)
            for name, parameter in model.named_parameters()
            if name.startswith(prefix)
        ), prefix
