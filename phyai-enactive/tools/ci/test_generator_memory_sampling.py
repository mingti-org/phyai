"""Guidance and repeated sampling preserve one explicit recurrent decision."""
from dataclasses import fields

import pytest
import torch

from enactive.modeling.components.generator_memory.ttt_layer import TTTFastState
from tools.ci.test_action_flow_ttt_backends import BACKENDS, _model_and_inputs, _state_tensors
from tools.ci.test_video_action_state import video_model, _batch  # noqa: F401
from tools.ci.test_video_generator_memory import MEMORY


def _assert_state_close(left, right):
    for a, b in zip(_state_tensors(left), _state_tensors(right), strict=True):
        torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("backend", BACKENDS)
def test_cfg_one_matches_conditional_and_publishes_one_branch(backend, monkeypatch):
    model, inputs = _model_and_inputs(backend)
    model.eval()
    state = model.initial_policy_state(1)
    before = tuple(t.clone() for t in _state_tensors(state.memory_state))
    noise = torch.randn(1, 2, 4)
    baseline = model.get_action(**inputs, policy_state=state, initial_noise=noise, num_inference_steps=3)
    contexts = []
    flow = model.generator.flow_model
    original = flow._read_suffix

    def capture(**kwargs):
        contexts.append(kwargs["generator_memory_context"])
        return original(**kwargs)

    monkeypatch.setattr(flow, "_read_suffix", capture)
    guided = model.get_action(**inputs, policy_state=state, initial_noise=noise, num_inference_steps=3, cfg_scale=1.)
    torch.testing.assert_close(guided["action_pred"], baseline["action_pred"], rtol=2e-5, atol=2e-6)
    _assert_state_close(guided["policy_state"].memory_state, baseline["policy_state"].memory_state)
    assert guided["policy_state"].observation_sequence == 1
    assert len(contexts) == 3
    for context in contexts:
        assert context.active_mask.shape == (2,)
        _assert_state_close(context.base_state.select_batch(0), state.memory_state)
        _assert_state_close(context.base_state.select_batch(1), state.memory_state)
    for a, b in zip(before, _state_tensors(state.memory_state), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    guided2 = model.get_action(**inputs, policy_state=state, initial_noise=noise, num_inference_steps=3, cfg_scale=2.)
    assert not torch.equal(guided2["action_pred"], baseline["action_pred"])
    assert guided2["policy_state"].temporal_position.tolist() == [1]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("strategy", ["trained-prefix", "training-free"])
def test_rtc_and_cfg_share_memory_without_extra_commits(backend, strategy):
    model, inputs = _model_and_inputs(backend)
    model.eval()
    model.generator.flow_model.config.rtc_training_max_delay_steps = 1
    state = model.initial_policy_state(1)
    kwargs = dict(policy_state=state, initial_noise=torch.randn(1, 2, 4), num_inference_steps=3,
                  cfg_scale=1.5, action_prefix=torch.full((1, 1, 4), .25),
                  action_prefix_length=1, action_prefix_strategy=strategy)
    first = model.get_action(**inputs, **kwargs)
    second = model.get_action(**inputs, **kwargs)
    assert torch.isfinite(first["action_pred"]).all()
    torch.testing.assert_close(first["action_pred"], second["action_pred"], rtol=0, atol=0)
    _assert_state_close(first["policy_state"].memory_state, second["policy_state"].memory_state)
    assert first["policy_state"].observation_sequence == 1
    if strategy == "trained-prefix":
        torch.testing.assert_close(first["action_pred"][:, :1], kwargs["action_prefix"], rtol=0, atol=0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_rtc_training_reaches_memory_parameters(backend):
    model, inputs = _model_and_inputs(backend)
    model.generator.flow_model.config.rtc_training_max_delay_steps = 1
    result = model(**inputs, compute_lm_loss=False, noise=torch.ones(1, 2, 4), time=torch.tensor([.5]),
                   flow_rtc_prefix_seeds=torch.tensor([1]), memory_state=model.initial_fast_state(1),
                   memory_active_mask=torch.ones(1, dtype=torch.bool), memory_temporal_position=torch.zeros(1, dtype=torch.long),
                   memory_create_graph=True)
    result["loss"].backward()
    assert torch.isfinite(result["loss"])
    assert model.generator_memory_module().register_tokens.grad.abs().sum() > 0


@pytest.mark.parametrize("core", ["action_flow", "video_action_flow"])
@pytest.mark.parametrize("num_samples,chunk_ensemble", [(3, 1), (1, 3), (2, 3)])
def test_repeated_samples_fuse_independent_candidates_once(core, num_samples, chunk_ensemble, video_model, monkeypatch):  # noqa: F811
    if core == "action_flow":
        model, inputs = _model_and_inputs("qwen3_vl")
    else:
        model = video_model(generator_memory=MEMORY)
        batch = _batch()
        inputs = dict(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                      vision_latents=batch["video_latents"][:, :, :1], state=batch["state"])
    model.eval()
    state = model.initial_policy_state(1)
    original = model._apply_action_sampling_postprocess
    samples = []

    def capture(run_once, **kwargs):
        def record():
            output = run_once()
            samples.append(output)
            return output
        return original(record, **kwargs)

    monkeypatch.setattr(model, "_apply_action_sampling_postprocess", capture)
    output = model.get_action(**inputs, policy_state=state, num_inference_steps=2,
                              num_samples=num_samples, chunk_ensemble=chunk_ensemble)
    weights = [1 / (num_samples * chunk_ensemble)] * num_samples + [1 / chunk_ensemble] * (chunk_ensemble - 1)
    assert len(samples) == len(weights)
    expected_action = sum(w * s["action_pred"] for w, s in zip(weights, samples, strict=True))
    torch.testing.assert_close(output["action_pred_full"], expected_action)
    for i, layer in enumerate(output["policy_state"].memory_state.layers):
        for field in fields(TTTFastState):
            expected = sum(w * getattr(s["memory_state"].layers[i], field.name)
                           for w, s in zip(weights, samples, strict=True))
            torch.testing.assert_close(getattr(layer, field.name), expected)
    assert output["policy_state"].observation_sequence == 1
    assert output["policy_state"].temporal_position.tolist() == [1]


@pytest.mark.parametrize("core", ["action_flow", "video_action_flow"])
def test_repeated_bypass_preserves_fast_weights_exactly(core, video_model):  # noqa: F811
    if core == "action_flow":
        model, inputs = _model_and_inputs("qwen3_vl")
    else:
        model = video_model(generator_memory=MEMORY)
        batch = _batch()
        inputs = dict(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                      vision_latents=batch["video_latents"][:, :, :1], state=batch["state"])
    model.eval()
    state = model.initial_policy_state(1)
    output = model.get_action(**inputs, policy_state=state, memory_bypass=True,
                              num_samples=3, chunk_ensemble=2, num_inference_steps=2)
    for a, b in zip(_state_tensors(state.memory_state), _state_tensors(output["policy_state"].memory_state), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert output["policy_state"].observation_sequence == 1
