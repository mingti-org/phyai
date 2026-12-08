from __future__ import annotations

import json
from pathlib import Path
from types import MethodType, SimpleNamespace

import pytest
import torch
from enactive.modeling.components.generator_memory.ttt import GeneratorMemoryState
from torch import nn
from transformers import AutoConfig, BatchFeature

from enactive.modeling.components.catalog import component_specs
from enactive.core.config.composition import explain_model_config
from enactive.modeling.models.common.flow_matching_config import FlowmatchingGeneratorConfig
from enactive.modeling.models.common.model_catalog import (
    built_in_model_types,
    model_generator_attention_capabilities,
    model_stream_capabilities,
)
from enactive.modeling.models.common.registry import register_enactive_auto_configs
from enactive.modeling.models.layerwise.action_flow.flow_matching_generator import LayerwiseFlowMatchingGenerator
from enactive.modeling.models.layerwise.action_flow.generator_config import ActionFlowGeneratorConfig
from enactive.modeling.models.layerwise.action_flow.model import ActionFlowCore
from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
from enactive.modeling.models.layerwise.model import LayerwiseModel
from enactive.modeling.models.layerwise.components import generator_core_spec, resolve_generator_core_spec
from enactive.modeling.ops.attention_spec import ATTENTION_SCALED_DOT_PRODUCT_SDPA


def _generator_memory(**overrides):
    config = {
        "type": "ttt",
        "fast_hidden_size": 3,
        "num_register_tokens": 16,
        "inner_base_lr": 0.1,
        "rope_theta": 10000.0,
        "gate_init": 0.001,
    }
    config.update(overrides)
    return config


class _FakeGeneratorModel(nn.Module):
    def __init__(self, num_layers: int = 2):
        super().__init__()
        self.layers = nn.ModuleList([nn.Identity() for _ in range(num_layers)])
        self.config = SimpleNamespace(initializer_range=0.017)


class _FakeAdapter:
    supports_fsdp_layer_forward = False
    uses_native_action_time_numerics = False

    def __init__(self, *, linear: bool = False):
        self.linear = linear
        self.events: list[str] = []

    def layers(self, model):
        return list(model.layers)

    def is_linear_attention_layer(self, layer):
        del layer
        return self.linear

    def compute_qkv(self, layer, hidden, position_embeddings, **kwargs):
        del layer, position_embeddings, kwargs
        return (hidden.unsqueeze(1),) * 3

    def compute_qkv_from_normed(self, layer, hidden, position_embeddings):
        return self.compute_qkv(layer, hidden, position_embeddings)

    def num_key_value_groups(self, layer):
        del layer
        return 1

    def raw_attention_output(self, layer, hidden):
        del layer
        self.events.append("attention")
        return hidden

    attention_output = raw_attention_output
    split_adarms_attention_output = raw_attention_output

    def post_attention_norm(self, layer, hidden):
        del layer
        return hidden

    def post_attention_residual_norm(self, layer, residual, delta):
        updated = residual + delta
        return updated, self.post_attention_norm(layer, updated)

    def raw_mlp(self, layer, hidden):
        del layer
        self.events.append("ffn")
        return hidden

    mlp = raw_mlp
    split_adarms_mlp_output = raw_mlp


def _flow(
    *,
    linear: bool = False,
    flow_matching_padding_mode: str = "valid_only",
) -> LayerwiseFlowMatchingGenerator:
    config = FlowmatchingGeneratorConfig(
        action_dim=2,
        action_horizon=3,
        max_state_dim=2,
        generator_hidden_size=4,
        generator_attention_layout="full",
        state_input_mode="gen",
        flow_matching_padding_mode=flow_matching_padding_mode,
    )
    flow = LayerwiseFlowMatchingGenerator(config)
    model = _FakeGeneratorModel()
    adapter = _FakeAdapter(linear=linear)
    flow.generator_model = model
    flow.generator_hidden_size = 4
    flow.state_proj = nn.Linear(2, 4)
    flow.action_in_proj = nn.Linear(2, 4)
    flow.__dict__["_und_model"] = nn.Identity()
    flow.__dict__["_decoder_adapter"] = adapter
    if not linear:
        flow.configure_generator_memory(_generator_memory())
    return flow


def _context_inputs(flow: LayerwiseFlowMatchingGenerator, batch_size: int = 2):
    state = flow.initial_fast_state(batch_size, device="cpu")
    active = torch.ones(batch_size, dtype=torch.bool)
    position = torch.arange(batch_size, dtype=torch.long)
    return state, active, position


def _fast_state_tensors(state: GeneratorMemoryState) -> tuple[torch.Tensor, ...]:
    return tuple(
        tensor
        for layer in state.layers
        for tensor in (
            layer.fc1_weight,
            layer.fc1_bias,
            layer.fc2_weight,
            layer.fc2_bias,
        )
    )


def test_initial_fast_state_rejects_a_different_requested_device() -> None:
    flow = _flow()

    with pytest.raises(
        ValueError,
        match="expected cpu, got meta",
    ):
        flow.initial_fast_state(1, device="meta")


def test_model_float_promotes_w0_with_other_parameters() -> None:
    flow = _flow().bfloat16()

    flow.float().cpu()

    assert flow.action_in_proj.weight.dtype == torch.float32
    assert all(
        parameter.dtype == torch.float32
        for layer in flow.generator_memory.layers
        for _, parameter in layer._w0_parameters()
    )


def test_model_dtype_conversion_uses_standard_parameter_and_gradient_lifecycle() -> None:
    flow = _flow().bfloat16()
    optimizer = torch.optim.AdamW(flow.parameters(), lr=0.01)
    w0_parameters = [
        parameter
        for layer in flow.generator_memory.layers
        for _, parameter in layer._w0_parameters()
    ]

    sum(parameter.float().square().mean() for parameter in w0_parameters).backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    sum(parameter.float().square().mean() for parameter in w0_parameters).backward()

    assert flow.cpu() is flow
    flow.float()
    assert flow.action_in_proj.weight.dtype == torch.float32
    assert all(parameter.dtype == torch.float32 for parameter in w0_parameters)
    assert all(parameter.grad.dtype == torch.float32 for parameter in w0_parameters)
    # As for any Module.to(), an existing optimizer's state is not migrated.
    # Production promotion happens before optimizer construction.


def _install_toy_flow_paths(flow) -> None:
    def build_action(self, actions, time):
        del self, time
        padding = torch.zeros(*actions.shape[:-1], 2, device=actions.device, dtype=actions.dtype)
        return torch.cat([actions, padding], dim=-1), padding

    def project_action(self, hidden):
        del self
        return hidden[..., :2]

    def build_cache(self, und_context, **kwargs):
        del self, und_context, kwargs
        return None, None, False

    def run_layers(self, gen_tokens, gen_input_mask, generator_memory_context):
        hidden = gen_tokens
        for layer_idx in range(len(self._decoder().layers(self.generator_model))):
            hidden = self._post_attention_generator_hidden(
                hidden,
                layer_idx,
                token_mask=gen_input_mask,
                generator_memory_context=generator_memory_context,
            )
        return hidden

    def forward_cache(self, *, gen_tokens, gen_input_mask, generator_memory_context=None, **kwargs):
        del kwargs
        return run_layers(self, gen_tokens, gen_input_mask, generator_memory_context)

    def forward_mot(self, *, gen_tokens, gen_input_mask, generator_memory_context=None, **kwargs):
        del kwargs
        return run_layers(self, gen_tokens, gen_input_mask, generator_memory_context)

    flow._build_action_gen = MethodType(build_action, flow)
    flow._project_action_output = MethodType(project_action, flow)
    flow._encode_prefix = MethodType(build_cache, flow)
    flow._read_suffix = MethodType(forward_cache, flow)
    flow._forward_mot = MethodType(forward_mot, flow)


def test_action_flow_generator_memory_is_strict_and_round_trips(tmp_path: Path) -> None:
    config = ActionFlowConfig(
        generator_memory=_generator_memory(),
        dit_config={"generator_cfg": {"generator_attention_layout": "full"}},
    )
    payload = config.to_dict()
    restored = ActionFlowConfig.from_dict(payload)

    assert payload["model_type"] == "layerwise"
    assert restored.generator_memory == _generator_memory()
    assert restored.generator_attention_layout == "full"
    assert ActionFlowGeneratorConfig(**payload["dit_config"]).generator_cfg.flow_matching_padding_mode == "padded_denoise"
    assert ActionFlowGeneratorConfig(**restored.dit_config).generator_cfg.flow_matching_padding_mode == "padded_denoise"
    assert ActionFlowGeneratorConfig(**restored.dit_config).generator_cfg.flow_matching_padding_mode == "padded_denoise"
    assert "source_checkpoint" not in json.dumps(payload)

    padded_loss_config = ActionFlowConfig(
        generator_memory=_generator_memory(),
        dit_config={
            "generator_cfg": {
                "generator_attention_layout": "full",
                "flow_matching_padding_mode": "padded_denoise",
            }
        },
    )
    assert padded_loss_config.to_dict()["dit_config"]["generator_cfg"][
        "flow_matching_padding_mode"
    ] == "padded_denoise"

    assert ActionFlowConfig(generator_memory={}).generator_memory == {"type": "none"}
    with pytest.raises(ValueError, match="unknown fields"):
        ActionFlowConfig(generator_memory=_generator_memory(extra=True))
    with pytest.raises(ValueError, match="requires generator_attention_layout='full'"):
        ActionFlowConfig(
            generator_memory=_generator_memory(),
            generator_attention_layout="match_understander",
        )
    with pytest.raises(ValueError, match="w0_dtype"):
        ActionFlowConfig(generator_memory=_generator_memory(w0_dtype="float32"))
    guided = ActionFlowConfig(
        generator_memory=_generator_memory(),
        dit_config={"generator_cfg": {"pi0_use_cfg": True, "rtc_training_max_delay_steps": 1}},
    )
    assert guided.dit_config["generator_cfg"]["rtc_training_max_delay_steps"] == 1
    with pytest.raises(ValueError, match="flow_matching_padding_mode"):
        ActionFlowGeneratorConfig(**ActionFlowConfig(
            generator_memory=_generator_memory(),
            dit_config={"generator_cfg": {"generator_attention_layout": "full", "flow_matching_padding_mode": 1}},
        ).dit_config)
    with pytest.raises(ValueError, match=r"ttt_fast_hidden_size.*model\.generator_memory"):
        ActionFlowConfig(
            generator_memory=_generator_memory(),
            ttt_fast_hidden_size=3,
        )
    with pytest.raises(ValueError, match=r"ttt_num_register_tokens.*model\.generator_memory"):
        ActionFlowConfig.from_dict(
            {
                **payload,
                "ttt_num_register_tokens": 16,
            }
        )

    checkpoint_dir = tmp_path / "checkpoint"
    config.save_pretrained(checkpoint_dir)
    config_path = checkpoint_dir / "config.json"
    checkpoint_payload = json.loads(config_path.read_text(encoding="utf-8"))
    checkpoint_payload["ttt_inner_base_lr"] = 0.1
    config_path.write_text(json.dumps(checkpoint_payload), encoding="utf-8")
    with pytest.raises(ValueError, match=r"ttt_inner_base_lr.*model\.generator_memory"):
        ActionFlowConfig.from_pretrained(checkpoint_dir)


def test_ttt_uses_shared_padding_policy_for_checkpoint_and_runtime() -> None:
    config = ActionFlowConfig(generator_memory=_generator_memory())
    assert ActionFlowGeneratorConfig(**config.dit_config).generator_cfg.flow_matching_padding_mode == ActionFlowGeneratorConfig(**ActionFlowConfig().dit_config).generator_cfg.flow_matching_padding_mode
    padded = ActionFlowConfig(
        generator_memory=_generator_memory(),
        dit_config={"generator_cfg": {"flow_matching_padding_mode": "padded_denoise"}},
    )
    assert ActionFlowGeneratorConfig(**padded.dit_config).generator_cfg.flow_matching_padding_mode == "padded_denoise"


def test_action_flow_memory_single_sampling_preserves_fast_state_and_smoothing() -> None:
    model = object.__new__(LayerwiseModel)
    nn.Module.__init__(model)
    model._execution = ActionFlowCore()
    model.stream_capabilities = resolve_generator_core_spec({"generator_core": "action_flow", "generator_memory": {"type": "ttt"}}).capabilities
    fast_state = object()
    inner_loss = torch.tensor(0.25)
    action = torch.tensor([[[0.0], [1.0], [0.0]]])
    calls = []

    def run_once():
        calls.append(None)
        return BatchFeature(
            {
                "action_pred": action,
                "memory_state": fast_state,
                "memory_inner_loss": inner_loss,
            }
        )

    outputs = model._apply_action_sampling_postprocess(
        run_once,
        num_samples=1,
        chunk_ensemble=1,
        smooth_sigma=0.5,
    )

    assert len(calls) == 1
    assert outputs["memory_state"] is fast_state
    assert outputs["memory_inner_loss"] is inner_loss
    assert outputs["action_pred"].shape == action.shape
    assert torch.equal(outputs["action_pred"], outputs["action_pred_full"])
    assert not torch.equal(outputs["action_pred"], action)


def test_pi_repeated_sampling_remains_supported() -> None:
    model = object.__new__(LayerwiseModel)
    nn.Module.__init__(model)
    model._execution = ActionFlowCore()
    model.stream_capabilities = generator_core_spec("action_flow").capabilities
    samples = iter(
        (
            torch.zeros(1, 3, 2),
            torch.full((1, 3, 2), 2.0),
        )
    )
    calls = []

    def run_once():
        calls.append(None)
        return BatchFeature({"action_pred": next(samples)})

    outputs = model._apply_action_sampling_postprocess(run_once, num_samples=2)

    assert len(calls) == 2
    assert torch.equal(outputs["action_pred"], torch.ones(1, 3, 2))


def test_family_catalog_autoconfig_and_components_are_independent() -> None:
    assert "layerwise" in built_in_model_types()
    assert "pi_ttt" not in built_in_model_types()
    assert model_generator_attention_capabilities("layerwise", config={"generator_core": "action_flow", "generator_memory": _generator_memory()}).layouts == {"full"}
    assert model_stream_capabilities("layerwise", config={"generator_core": "action_flow", "generator_memory": _generator_memory()}).supports_stateful_policy is True
    assert model_stream_capabilities("layerwise", config={"generator_core": "action_flow"}).supports_stateful_policy is False
    assert all(
        not model_stream_capabilities(mode).supports_stateful_policy
        for mode in built_in_model_types()
        if mode != "layerwise"
    )
    register_enactive_auto_configs()
    assert AutoConfig.for_model("layerwise", generator_core="action_flow", generator_memory=_generator_memory()).model_type == "layerwise"

    generators = {spec.name: spec for spec in component_specs(kind="generator")}
    assert generators["action_flow"].compatible_model_modes == {"layerwise"}
    assert {s.name for s in component_specs(kind="generator_memory")} == {"none", "ttt"}
    explained = explain_model_config(
        {
            "model": {
                "model_type": "layerwise",
                "generator_core": "action_flow",

                "generator_memory": _generator_memory(),
                "understander_backend": "qwen3_vl",
            }
        }
    )
    assert explained["components"]["generator"] == ["action_flow"]
    assert explained["components"]["generator_memory"] == ["ttt"]
    assert explained["components"]["vlm_backend"] == ["qwen3_vl"]


def test_register_prefix_full_token_mask_action_suffix_and_bypass() -> None:
    flow = _flow()
    state, active, position = _context_inputs(flow)
    active_context = flow._new_memory_context(
        state=state,
        active_mask=active,
        temporal_position=position,
        create_graph=True,
        bypass=False,
        action_dimension_mask=torch.ones(state.layers[0].fc1_weight.shape[0], flow.config.action_horizon, flow.config.action_dim, dtype=torch.bool),
    )
    und_context = BatchFeature(
        {
            "position_ids": torch.tensor([[0, 1], [0, 1]]),
            "und_pad_mask": torch.ones(2, 2, dtype=torch.bool),
        }
    )
    action_features = torch.randn(2, 3, 4)
    tokens, mask, position_ids = flow._build_gen_tokens(
        und_context,
        torch.randn(2, 1, 2),
        action_features,
        generator_memory_context=active_context,
    )
    assert tokens.shape == (2, 20, 4)
    assert mask.shape == (2, 20) and mask.all()
    assert position_ids.shape == (2, 20)
    torch.testing.assert_close(tokens[:, :16], flow.generator_memory.register_tokens.unsqueeze(0).expand(2, -1, -1))
    torch.testing.assert_close(
        flow._select_action_hidden(
            tokens,
            action_token_count=3,
            generator_memory_context=active_context,
        ),
        action_features,
    )

    bypass_context = flow._new_memory_context(
        state=state,
        active_mask=active,
        temporal_position=position,
        create_graph=False,
        bypass=True,
        action_dimension_mask=torch.ones(state.layers[0].fc1_weight.shape[0], flow.config.action_horizon, flow.config.action_dim, dtype=torch.bool),
    )
    bypass_tokens, _, _ = flow._build_gen_tokens(
        und_context,
        torch.randn(2, 1, 2),
        action_features,
        generator_memory_context=bypass_context,
    )
    assert bypass_tokens.shape == (2, 4, 4)
    hidden = torch.randn_like(bypass_tokens)
    assert flow._post_attention_generator_hidden(
        hidden,
        0,
        token_mask=torch.ones(2, 4, dtype=torch.bool),
        generator_memory_context=bypass_context,
    ) is hidden
    assert bypass_context.candidate_state() is state


def test_action_token_mask_excludes_fully_padded_horizon_tokens() -> None:
    flow = _flow()
    state, active, position = _context_inputs(flow)
    action_dimension_mask = torch.ones(2, 3, 2, dtype=torch.bool)
    action_dimension_mask[0, 1] = False
    action_dimension_mask[1, 2] = False
    context = flow._new_memory_context(
        state=state,
        active_mask=active,
        temporal_position=position,
        create_graph=True,
        bypass=False,
        action_dimension_mask=action_dimension_mask,
    )
    und_context = BatchFeature(
        {
            "position_ids": torch.tensor([[0, 1], [0, 1]]),
            "und_pad_mask": torch.ones(2, 2, dtype=torch.bool),
        }
    )

    _, token_mask, _ = flow._build_gen_tokens(
        und_context,
        torch.randn(2, 1, 2),
        torch.randn(2, 3, 4),
        generator_memory_context=context,
    )

    assert torch.equal(
        token_mask[:, -3:],
        torch.tensor(
            [
                [True, False, True],
                [True, True, False],
            ]
        ),
    )


@pytest.mark.parametrize("flow_matching_padding_mode", ["valid_only", "padded_denoise"])
def test_training_fast_state_ignores_masked_action_dimensions(
    flow_matching_padding_mode: str,
) -> None:
    torch.manual_seed(17)
    flow = _flow(flow_matching_padding_mode=flow_matching_padding_mode)
    _install_toy_flow_paths(flow)
    state, active, position = _context_inputs(flow, batch_size=1)
    condition = BatchFeature(
        {
            "pi_und_context": BatchFeature(
                {
                    "inputs_embeds": torch.zeros(1, 2, 4),
                    "und_pad_mask": torch.ones(1, 2, dtype=torch.bool),
                    "position_ids": torch.tensor([[0, 1]]),
                }
            )
        }
    )
    action_mask = torch.tensor([[[True, False], [True, False], [True, False]]])
    action_input = BatchFeature(
        {
            "state": torch.zeros(1, 1, 2),
            "action": torch.zeros(1, 3, 2),
            "action_mask": action_mask,
        }
    )
    base_noise = torch.tensor([[[0.1, 1.0], [0.2, 2.0], [0.3, 3.0]]])
    masked_only_noise = base_noise.clone()
    masked_only_noise[..., 1] = torch.tensor([[11.0, 12.0, 13.0]])

    def run(noise: torch.Tensor) -> BatchFeature:
        return flow(
            condition=condition,
            observation=BatchFeature({}),
            action_input=action_input,
            noise=noise,
            time=torch.tensor([0.5]),
            memory_state=state,
            memory_active_mask=active,
            memory_temporal_position=position,
            memory_create_graph=True,
        )

    baseline_output = run(base_noise)
    masked_change_output = run(masked_only_noise)
    baseline = baseline_output["memory_state"]
    masked_change = masked_change_output["memory_state"]
    for expected, actual in zip(
        _fast_state_tensors(baseline),
        _fast_state_tensors(masked_change),
        strict=True,
    ):
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
    if flow_matching_padding_mode == "padded_denoise":
        assert not torch.equal(masked_change_output["loss"], baseline_output["loss"])
        assert baseline_output["loss_rel_pad"].item() > 0.0
    else:
        torch.testing.assert_close(
            masked_change_output["loss"],
            baseline_output["loss"],
            rtol=0.0,
            atol=0.0,
        )
        assert baseline_output["loss_rel_pad"].item() == 0.0

    valid_change_noise = base_noise.clone()
    valid_change_noise[..., 0] += 1.0
    valid_change_output = run(valid_change_noise)
    valid_change = valid_change_output["memory_state"]
    assert any(
        not torch.equal(expected, actual)
        for expected, actual in zip(
            _fast_state_tensors(baseline),
            _fast_state_tensors(valid_change),
            strict=True,
        )
    )
    assert not torch.equal(valid_change_output["loss"], baseline_output["loss"])


def test_inference_fast_state_ignores_noise_outside_valid_action_dim() -> None:
    torch.manual_seed(19)
    flow = _flow().eval()
    _install_toy_flow_paths(flow)
    state, active, position = _context_inputs(flow, batch_size=1)
    condition = BatchFeature(
        {
            "pi_und_context": BatchFeature(
                {
                    "inputs_embeds": torch.zeros(1, 2, 4),
                    "und_pad_mask": torch.ones(1, 2, dtype=torch.bool),
                    "position_ids": torch.tensor([[0, 1]]),
                }
            )
        }
    )
    action_input = BatchFeature({"state": torch.zeros(1, 1, 2), "action_mask": torch.tensor([[[True, False]] * 3])})
    base_noise = torch.tensor([[[0.1, 1.0], [0.2, 2.0], [0.3, 3.0]]])
    masked_only_noise = base_noise.clone()
    masked_only_noise[..., 1] = torch.tensor([[11.0, 12.0, 13.0]])

    def run(initial_noise: torch.Tensor) -> BatchFeature:
        return flow.get_action(
            condition=condition,
            observation=BatchFeature({}),
            action_input=action_input,
            num_inference_steps=2,
            initial_noise=initial_noise,
            memory_state=state,
            memory_active_mask=active,
            memory_temporal_position=position,
            memory_valid_action_dim=1,
        )

    baseline = run(base_noise)
    masked_change = run(masked_only_noise)
    torch.testing.assert_close(
        masked_change["action_pred"][..., :1],
        baseline["action_pred"][..., :1],
        rtol=0.0,
        atol=0.0,
    )
    for expected, actual in zip(
        _fast_state_tensors(baseline["memory_state"]),
        _fast_state_tensors(masked_change["memory_state"]),
        strict=True,
    ):
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)


def test_training_candidate_is_layer_local_functional_and_differentiable() -> None:
    torch.manual_seed(41)
    flow = _flow()
    state, active, position = _context_inputs(flow)
    context = flow._new_memory_context(
        state=state,
        active_mask=active,
        temporal_position=position,
        create_graph=True,
        bypass=False,
        action_dimension_mask=torch.ones(state.layers[0].fc1_weight.shape[0], flow.config.action_horizon, flow.config.action_dim, dtype=torch.bool),
    )
    action_features = torch.randn(2, 3, 4)
    tokens = flow._generator_prefix_tokens(
        action_features,
        generator_memory_context=context,
    )
    tokens = torch.cat([tokens, action_features], dim=1)
    mask = torch.ones(tokens.shape[:2], dtype=torch.bool)
    hidden = tokens
    for layer_idx in range(2):
        hidden = flow._post_attention_generator_hidden(
            hidden,
            layer_idx,
            token_mask=mask,
            generator_memory_context=context,
        )
    candidate = context.candidate_state()
    (hidden.square().mean() + context.inner_loss().mean()).backward()

    assert isinstance(candidate, GeneratorMemoryState)
    assert len(candidate.layers) == 2
    assert candidate.layers[0] is not candidate.layers[1]
    assert flow.generator_memory.register_tokens.grad is not None
    for layer in flow.generator_memory.layers:
        for name, parameter in layer.named_parameters():
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name
    assert all("fast_state" not in key for key in flow.state_dict())


def test_denoising_candidates_share_one_base_and_return_only_the_last(monkeypatch) -> None:
    flow = _flow()
    state, active, position = _context_inputs(flow, batch_size=1)
    slow_parameters_before = {
        name: parameter.detach().clone()
        for name, parameter in flow.named_parameters()
    }
    state_dict_before = {
        name: value.detach().clone()
        for name, value in flow.state_dict().items()
    }
    seen_base_ids = []
    contexts = []

    def fake_denoising(self, **kwargs):
        factory = kwargs["generator_memory_context_factory"]
        for value in (1.0, 2.0, 3.0):
            context = factory()
            contexts.append(context)
            seen_base_ids.append(id(context.base_state.layers[0].fc1_weight))
            hidden = torch.full((1, 2, 4), value)
            mask = torch.ones(1, 2, dtype=torch.bool)
            for layer_idx in range(2):
                hidden = self._post_attention_generator_hidden(
                    hidden,
                    layer_idx,
                    token_mask=mask,
                    generator_memory_context=context,
                )
        return BatchFeature(
            {
                "action_pred": torch.zeros(1, 3, 2),
                "_generator_memory_context": contexts[-1],
            }
        )

    monkeypatch.setattr(flow, "_run_inference_denoising", MethodType(fake_denoising, flow))
    outputs = flow.get_action(
        condition=BatchFeature(
            {
                "pi_und_context": BatchFeature(
                    {
                        "inputs_embeds": torch.zeros(1, 1, 4),
                        "und_pad_mask": torch.ones(1, 1, dtype=torch.bool),
                        "position_ids": torch.zeros(1, 1, dtype=torch.long),
                    }
                )
            }
        ),
        observation=BatchFeature({}),
        action_input=BatchFeature({"state": torch.zeros(1, 1, 2)}),
        memory_state=state,
        memory_active_mask=active,
        memory_temporal_position=position,
    )

    assert len(set(seen_base_ids)) == 1
    assert outputs["memory_state"] == contexts[-1].candidate_state()
    assert torch.equal(contexts[-1].temporal_position, position)
    assert "_generator_memory_context" not in outputs
    assert all(parameter.grad is None for parameter in flow.generator_memory.layers.parameters())
    for name, parameter in flow.named_parameters():
        torch.testing.assert_close(
            parameter,
            slow_parameters_before[name],
        )
    assert set(flow.state_dict()) == set(state_dict_before)
    for name, value in flow.state_dict().items():
        torch.testing.assert_close(value, state_dict_before[name])
    assert all("fast_state" not in name for name in flow.state_dict())


def test_memory_bypass_matches_plain_pi_training_and_denoising() -> None:
    config = FlowmatchingGeneratorConfig(
        action_dim=2,
        action_horizon=3,
        max_state_dim=2,
        generator_hidden_size=4,
        generator_attention_layout="full",
        state_input_mode="gen",
        flow_matching_padding_mode="valid_only",
    )
    plain = LayerwiseFlowMatchingGenerator(config)
    plain.generator_model = _FakeGeneratorModel()
    plain.generator_hidden_size = 4
    plain.state_proj = nn.Linear(2, 4)
    plain.action_in_proj = nn.Linear(2, 4)
    plain.__dict__["_und_model"] = nn.Identity()
    plain.__dict__["_decoder_adapter"] = _FakeAdapter()
    memory = _flow()
    memory.state_proj.load_state_dict(plain.state_proj.state_dict())
    _install_toy_flow_paths(plain)
    _install_toy_flow_paths(memory)

    und_context = BatchFeature(
        {
            "inputs_embeds": torch.zeros(1, 2, 4),
            "und_pad_mask": torch.ones(1, 2, dtype=torch.bool),
            "position_ids": torch.tensor([[0, 1]]),
        }
    )
    condition = BatchFeature({"pi_und_context": und_context})
    action_input = BatchFeature(
        {
            "state": torch.tensor([[[0.2, -0.1]]]),
            "action": torch.tensor([[[0.3, -0.2], [0.1, 0.4], [-0.5, 0.2]]]),
            "action_mask": torch.tensor([[[True, False], [True, False], [True, False]]]),
        }
    )
    noise = torch.tensor([[[0.4, 0.2], [-0.3, 0.5], [0.1, -0.2]]])
    time = torch.tensor([0.6])
    fast_state, active, position = _context_inputs(memory, batch_size=1)

    plain_train = plain(
        condition=condition,
        observation=BatchFeature({}),
        action_input=action_input,
        noise=noise,
        time=time,
    )
    memory_train = memory(
        condition=condition,
        observation=BatchFeature({}),
        action_input=action_input,
        noise=noise,
        time=time,
        memory_state=fast_state,
        memory_active_mask=active,
        memory_temporal_position=position,
        memory_create_graph=True,
        memory_bypass=True,
    )
    torch.testing.assert_close(memory_train["loss"], plain_train["loss"])
    assert memory_train["memory_state"] is fast_state

    plain_action = plain.get_action(
        condition=condition,
        observation=BatchFeature({}),
        action_input=action_input,
        num_inference_steps=3,
        initial_noise=noise,
    )
    memory_action = memory.get_action(
        condition=condition,
        observation=BatchFeature({}),
        action_input=action_input,
        num_inference_steps=3,
        initial_noise=noise,
        memory_state=fast_state,
        memory_active_mask=active,
        memory_temporal_position=position,
        memory_bypass=True,
    )
    torch.testing.assert_close(memory_action["action_pred"], plain_action["action_pred"])
    assert memory_action["memory_state"] is fast_state


def test_shared_joint_and_cache_layer_bodies_call_hook_before_ffn(monkeypatch) -> None:
    class TraceFlow(LayerwiseFlowMatchingGenerator):
        def _use_split_adarms(self):
            return True

        def _project_adarms(self, layer, condition):
            del layer
            return condition

        def _apply_split_adarms(self, hidden_states, modulation, *, eps=1e-6):
            del modulation, eps
            return hidden_states, torch.ones_like(hidden_states)

        def _post_attention_generator_hidden(self, hidden_states, layer_idx, **kwargs):
            del layer_idx, kwargs
            self._decoder().events.append("hook")
            return hidden_states

    flow = TraceFlow(FlowmatchingGeneratorConfig(action_dim=2, action_horizon=2))
    adapter = _FakeAdapter()
    flow.__dict__["_decoder_adapter"] = adapter
    flow.__dict__["_und_model"] = nn.Identity()
    flow.generator_model = _FakeGeneratorModel()
    monkeypatch.setattr(
        flow,
        "_prefix_attention_selection",
        lambda: ATTENTION_SCALED_DOT_PRODUCT_SDPA,
    )
    flow.adarms_input_proj = nn.ModuleList([nn.Identity()])
    flow.adarms_post_proj = nn.ModuleList([nn.Identity()])
    layer = nn.Identity()
    hidden = torch.randn(1, 2, 4)
    qkv = torch.zeros(1, 1, 1, 4)

    flow._run_prefix_suffix_layer(
        layer,
        layer,
        hidden,
        hidden,
        0,
        None,
        adarms_cond=torch.zeros_like(hidden),
        und_position_embeddings=None,
        gen_position_embeddings=None,
        full_mask=torch.ones(1, 4, 4, dtype=torch.bool),
        und_len=2,
        ds_indices=None,
        generator_token_mask=torch.ones(1, 2, dtype=torch.bool),
        generator_memory_context=object(),
    )
    assert adapter.events == ["attention", "ffn", "attention", "hook", "ffn"]

    adapter.events.clear()
    flow._conditioned_gen_layer_body(
        layer,
        hidden,
        (qkv, qkv),
        0,
        adarms_cond=torch.zeros_like(hidden),
        gen_position_embeddings=None,
        attention_mask=torch.ones(1, 2, 3, dtype=torch.bool),
        generator_token_mask=torch.ones(1, 2, dtype=torch.bool),
        generator_memory_context=object(),
    )
    assert adapter.events == ["attention", "hook", "ffn"]


def test_memory_requires_full_attention_layers() -> None:
    with pytest.raises(ValueError, match="full-attention"):
        _flow(linear=True).configure_generator_memory(_generator_memory())
