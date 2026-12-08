"""Diagnostic denoising must use the production memory and action-mask path."""

import pytest
import torch
from types import SimpleNamespace
from transformers import BatchFeature

from enactive.runtime.inference.navigation.realworld_explain import extract_generator_attention
from tools.ci.test_generator_memory_integration import (
    _context_inputs, _fast_state_tensors, _flow, _install_toy_flow_paths,
)


@pytest.mark.parametrize("bypass", [False, True])
@torch.no_grad()
def test_attention_replay_matches_production_without_committing_memory(bypass):
    flow = _flow()
    _install_toy_flow_paths(flow)
    context = BatchFeature({"inputs_embeds": torch.zeros(1, 2, 4),
                            "und_pad_mask": torch.ones(1, 2, dtype=torch.bool),
                            "position_ids": torch.tensor([[0, 1]])})
    state = torch.tensor([[[0.2, -0.1]]])
    noise = torch.randn(1, 3, 2)
    action_mask = torch.tensor([[[True, False]] * 3])
    fast, active, position = _context_inputs(flow, batch_size=1)
    before = [value.clone() for value in _fast_state_tensors(fast)]
    kwargs = dict(memory_state=fast, memory_active_mask=active, memory_temporal_position=position,
                  memory_valid_action_dim=1, memory_bypass=bypass)
    actual = flow.get_action(condition=BatchFeature({"pi_und_context": context}),
                             observation=BatchFeature({}), action_input=BatchFeature({"state": state, "action_mask": action_mask}),
                             initial_noise=noise, num_inference_steps=3, **kwargs)
    replay = extract_generator_attention(
        flow, context, state, num_inference_steps=3, layers=[0], denoise_steps=[0, 2],
        initial_noise=noise, action_mask=action_mask, generator_memory_context_factory=flow.inference_memory_context_factory(**kwargs),
    )
    torch.testing.assert_close(replay["action_pred"], actual["action_pred"])
    assert replay["0"]["action_start"] == (1 if bypass else 17)
    assert "policy_state" not in replay and "memory_state" not in replay
    for old, current in zip(before, _fast_state_tensors(fast), strict=True):
        torch.testing.assert_close(old, current, rtol=0, atol=0)


def test_snapshot_is_not_a_substitute_for_explicit_policy_memory():
    with pytest.raises(ValueError, match="original in-memory policy state"):
        extract_generator_attention(_flow(), BatchFeature({}), torch.zeros(1, 1, 2),
                                    num_inference_steps=1, layers=[0], denoise_steps=[0])


def test_model_owned_factory_reaches_real_generator_flow_owner():
    from enactive.runtime.inference.navigation.realworld_explain import policy_memory_replay_factory
    from enactive.modeling.models.layerwise.action_flow.generator import ActionFlowGenerator
    from enactive.modeling.models.layerwise.model import LayerwiseModel
    from enactive.modeling.models.layerwise.action_flow.model import ActionFlowCore
    from enactive.modeling.models.layerwise.components import resolve_generator_core_spec

    model = object.__new__(LayerwiseModel)
    torch.nn.Module.__init__(model)
    model._execution = ActionFlowCore()
    model.stream_capabilities = resolve_generator_core_spec({"generator_core": "action_flow", "generator_memory": {"type": "ttt"}}).capabilities
    generator = object.__new__(ActionFlowGenerator)
    torch.nn.Module.__init__(generator)
    generator.flow_model = _flow()
    model.generator = generator
    state = model.initial_policy_state(1)
    factory = policy_memory_replay_factory(model, state, action_dim=1)
    first, second = factory(), factory()
    assert first is not second
    assert first.action_dimension_mask.tolist() == [[[True, False]] * 3]
    assert state.observation_sequence == 0


def test_snapshot_normalization_uses_recorded_task_and_rejects_changed_statistics():
    from enactive.core.common.navigation_normalization import NavigationStats, NormalizationSelection
    from enactive.runtime.inference.navigation.normalization import TaskNormalizer
    from tools.model_interpretability.enactive_replay_snapshot_attention import SnapshotAttentionRuntime

    stats = NavigationStats((0.,) * 4, (2.,) * 4, (-1.,) * 4, (1.,) * 4)
    selection = NormalizationSelection("vln", "vln", stats, "checkpoint", "stats.json", "task_match")
    normalizer = TaskNormalizer(selection)
    runtime = object.__new__(SnapshotAttentionRuntime)
    seen = []
    def for_task(task, **kwargs):
        seen.append(task)
        return normalizer
    runtime.normalizer = None
    runtime.device = torch.device("cpu")
    runtime.task_normalizers = SimpleNamespace(for_task=for_task)
    payload = {"normalization": selection.to_dict()}
    assert runtime._normalizer_for_snapshot(payload) is normalizer
    assert seen == ["vln"]
    payload["normalization"]["action"]["q99"][0] = 999
    with pytest.raises(ValueError, match="differs from checkpoint: action"):
        runtime._normalizer_for_snapshot(payload)
    with pytest.raises(ValueError, match="requires normalization provenance"):
        runtime._normalizer_for_snapshot({})


@pytest.mark.parametrize("cfg_scale", [None, 1.5])
@pytest.mark.parametrize("bypass", [False, True])
def test_real_ttt_attention_and_saliency_replay_the_same_pre_action_state(bypass, cfg_scale):
    import numpy as np
    from enactive.runtime.inference.navigation.realworld_explain import (
        compute_gradient_saliency, policy_memory_replay_factory,
    )
    from enactive.modeling.models.layerwise.model import LayerwiseModel
    from tools.ci.test_layerwise_generator_memory_checkpoint import _tiny_action_flow_generator_memory

    model = LayerwiseModel(_tiny_action_flow_generator_memory()).eval()
    inputs = {"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.ones(1, 2, dtype=torch.long)}
    action_input = BatchFeature({
        "state": torch.zeros(1, 1, 64, dtype=torch.bfloat16),
        "action": torch.ones(1, 3, 2, dtype=torch.bfloat16),
        "action_mask": torch.tensor([[[True, False]] * 3]),
    })
    prior = model.initial_policy_state(1)
    noise = torch.randn(1, 3, 2)
    with torch.no_grad():
        result = model.get_action(
            **inputs, action_input=action_input, policy_state=prior, memory_bypass=bypass,
            num_inference_steps=2, action_dim=1, initial_noise=noise, return_intermediates=True, cfg_scale=cfg_scale,
        )
    context = result["_enactive_intermediates"]["understander_condition"]
    factory = policy_memory_replay_factory(model, prior, action_dim=1, memory_bypass=bypass)
    flow = model.generator.flow_model
    with torch.no_grad():
        replay = extract_generator_attention(
            flow, context, action_input.state, num_inference_steps=2, layers=[0], denoise_steps=[0, 1],
            initial_noise=noise, action_mask=action_input.action_mask,
            generator_memory_context_factory=factory, cfg_scale=cfg_scale,
        )
    torch.testing.assert_close(replay["action_pred"][..., :1], result["action_pred"].cpu(), rtol=0, atol=0)
    assert torch.isfinite(replay["0"]["weights"][0]).all()
    saliency, gradient_action = compute_gradient_saliency(
        flow, context, action_input.state, num_inference_steps=2, action_dim=1,
        seed=None, initial_noise=noise, action_mask=action_input.action_mask,
        generator_memory_context_factory=factory, cfg_scale=cfg_scale,
    )
    torch.testing.assert_close(gradient_action[..., :1], result["action_pred"].cpu(), rtol=0, atol=0)
    assert saliency.shape == (2,) and np.isfinite(saliency).all()
    assert prior.observation_sequence == 0
    assert prior.temporal_position.item() == 0
    assert result["policy_state"].observation_sequence == 1
