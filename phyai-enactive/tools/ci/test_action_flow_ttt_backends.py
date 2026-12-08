"""Real TTT action-flow composition across native VLM decoder adapters."""

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from transformers import BatchFeature

from enactive.modeling.components.generator_memory.ttt_layer import TTTKVBLayer
from enactive.modeling.models.common.registry import load_enactive_model
from enactive.modeling.models.common.training_policy import ModelTrainingPolicy
from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
from enactive.modeling.models.layerwise.model import LayerwiseModel
from tools.ci.test_layerwise_qwen35_adapter import native_video_vlm


BACKENDS = ["qwen3_vl", "qwen3_5", "paligemma", "paligemma2", "gemma3"]


def _model_and_inputs(backend_name, *, state_mode="gen", visual_type="native", geometry=False, cognitive=False, classifier=False, memory=True):
    torch.manual_seed(53)
    backend, source, ids, visual = native_video_vlm.__wrapped__(SimpleNamespace(param=backend_name))
    payload = backend.build_action_flow_config_dict(
        vlm_config=source.config, vlm_path="unused", torch_dtype=torch.float32, device="cpu",
        action_dim=4, action_horizon=2, generator_hidden_size=16, generator_intermediate_size=32,
        generator_attention_layout="full", state_input_mode=state_mode, vlm_attn_implementation="sdpa",
    )
    payload["vlm_config"].pop("processor_path", None)
    payload["visual_memory"] = {"type": visual_type}
    if visual_type == "video_vit":
        payload["visual_memory"].update(temporal_attention_every=1, output_mode="current_only", temporal_attn_mode="same_patch")
    if memory:
        payload["generator_memory"] = {"type": "ttt", "num_register_tokens": 2, "fast_hidden_size": 8, "gate_init": 0.1}
    if geometry:
        payload["geometry_memory"] = {"type": "mock", "mock_output_dim": 16, "projector": {"input_dim": 16}}
    if cognitive:
        payload["cognitive_map"] = {"type": "slot_mlp", "num_slots": 2, "num_tokens": 2, "hidden_dim": 16,
                                    "use_visual": False, "use_grid": False, "use_pose": True}
    if classifier:
        payload["discrete_action_classifier"] = {"enabled": True, "loss_weight": 0.7}
    model = LayerwiseModel(ActionFlowConfig(**payload))
    # Preserve the native tiny source's nonzero Gemma3 visual projection.
    model.understander.load_state_dict(source.state_dict(), strict=False)
    model.configure_training(ModelTrainingPolicy(tune_understander=True, tune_generator=True, tune_bridge=True))
    # Fresh action experts start with zero residual gates. Use nonzero fixture
    # gates so these tests exercise visual/context gradients as a trained source
    # checkpoint would, rather than only its initial identity residual.
    with torch.no_grad():
        for projection in (*model.generator.flow_model.adarms_input_proj,
                           *model.generator.flow_model.adarms_post_proj):
            projection.bias.chunk(3)[2].fill_(0.1)
    inputs = dict(input_ids=ids, attention_mask=torch.ones_like(ids), **visual)
    if geometry:
        start = ids.shape[1]
        ids = torch.cat((ids, torch.tensor([[90, 90]])), dim=1)
        inputs.update(geometry_token_spans=torch.tensor([[start, start + 2]]),
                      geometry_memory_pixel_values=torch.randn(1, 2, 3, 8, 8))
    if cognitive:
        start = ids.shape[1]
        ids = torch.cat((ids, torch.tensor([[91, 91]])), dim=1)
        inputs.update(cognitive_map_token_spans=torch.tensor([[start, start + 2]]),
                      visual_memory_pose_delta=torch.randn(1, 2, 4), visual_memory_frame_gaps=torch.tensor([[-1., 0.]]))
    inputs.update(input_ids=ids, attention_mask=torch.ones_like(ids))
    inputs["action_input"] = BatchFeature({
        "state": torch.randn(1, 1, 64), "action": torch.randn(1, 2, 4),
        "action_mask": torch.ones(1, 2, 4, dtype=torch.bool), "discrete_action_target": torch.tensor([1]),
    })
    return model, inputs


def _train(model, inputs, *, fast_state=None, active_mask=None, position=None):
    batch = inputs["input_ids"].shape[0]
    return model(
        **inputs, compute_lm_loss=False, noise=torch.ones(batch, 2, 4), time=torch.full((batch,), 0.5),
        memory_state=model.initial_fast_state(batch) if fast_state is None else fast_state,
        memory_active_mask=torch.ones(batch, dtype=torch.bool) if active_mask is None else active_mask,
        memory_temporal_position=torch.zeros(batch, dtype=torch.long) if position is None else position,
        memory_create_graph=True,
    )


def _state_tensors(state):
    return tuple(tensor for layer in state.layers for tensor in TTTKVBLayer._state_tensors(layer))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("state_mode", ["gen", "und", "both"])
@pytest.mark.parametrize("visual_type", ["native", "video_vit"])
@pytest.mark.parametrize("geometry", [False, True])
@pytest.mark.parametrize("cognitive", [False, True])
@pytest.mark.parametrize("classifier", [False, True])
def test_ttt_decoder_composition_trains_and_samples(backend, state_mode, visual_type, geometry, cognitive, classifier):
    model, inputs = _model_and_inputs(backend, state_mode=state_mode, visual_type=visual_type,
                                     geometry=geometry, cognitive=cognitive, classifier=classifier)
    memory = model.generator.flow_model.generator_memory
    before = model.initial_fast_state(1)
    output = _train(model, inputs, fast_state=before)
    assert output["loss"] > 0 and torch.isfinite(output["loss"])
    assert any(not torch.equal(a, b) for a, b in zip(_state_tensors(before), _state_tensors(output["memory_state"]), strict=True))
    perturbed = replace(before, layers=tuple(replace(layer, fc2_bias=layer.fc2_bias +
                        torch.linspace(0, 2, layer.fc2_bias.shape[-1])) for layer in before.layers))
    assert not torch.equal(output["loss_action"], _train(model, inputs, fast_state=perturbed)["loss_action"])
    output["loss"].backward()
    if geometry:
        assert model.understander.geometry_projector.proj.weight.grad.abs().sum() > 0
    if cognitive:
        assert model.cognitive_map.out_mlp[-1].weight.grad.abs().sum() > 0
    if classifier:
        assert output["loss_discrete_action"] > 0
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model._discrete_action_classifier().parameters())
    assert memory.register_tokens.grad.abs().sum() > 0
    for layer in memory.layers:
        assert layer.w0_fc1_weight.grad.abs().sum() > 0
        assert layer.query.weight.grad.abs().sum() > 0
    assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0 for parameter in model.understander.parameters())
    if geometry or cognitive or classifier:
        return
    model.eval()
    original = model.initial_policy_state(1)
    snapshot = [tensor.clone() for tensor in _state_tensors(original.memory_state)]
    sampling = dict(**inputs, policy_state=original, initial_noise=torch.ones(1, 2, 4), num_inference_steps=2, action_dim=4)
    first = model.get_action(**sampling)
    second = model.get_action(**sampling)
    assert first["action_pred"].shape == (1, 2, 4) and torch.isfinite(first["action_pred"]).all()
    torch.testing.assert_close(first["action_pred"], second["action_pred"], rtol=0, atol=0)
    assert first["policy_state"].observation_sequence == 1 and original.observation_sequence == 0
    assert first["policy_state"].temporal_position.item() == 1
    for actual, expected in zip(_state_tensors(original.memory_state), snapshot, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_ttt_inactive_rows_padding_and_reset_preserve_memory_contract(backend):
    model, single = _model_and_inputs(backend)
    # Text-only B=2 isolates recurrent batch semantics from image packing.
    inputs = dict(input_ids=torch.tensor([[2, 3], [4, 5]]), attention_mask=torch.ones(2, 2, dtype=torch.long),
                  action_input=BatchFeature({key: value.repeat(2, *([1] * (value.ndim - 1)))
                                            for key, value in single["action_input"].items()}))
    inputs["action_input"]["action_mask"][:, :, -1] = False
    state = model.initial_fast_state(2)
    active = torch.tensor([True, False])
    first = _train(model, inputs, fast_state=state, active_mask=active)
    changed = deepcopy(inputs)
    changed["action_input"]["action"][:, :, -1] += 1000
    second = _train(model, changed, fast_state=state, active_mask=active)
    torch.testing.assert_close(first["loss"], second["loss"], rtol=0, atol=0)
    for old, new, padded in zip(_state_tensors(state), _state_tensors(first["memory_state"]),
                                _state_tensors(second["memory_state"]), strict=True):
        torch.testing.assert_close(old[1], new[1], rtol=0, atol=0)
        torch.testing.assert_close(new, padded, rtol=0, atol=0)
    reset = model.initial_fast_state(2)
    replay = _train(model, inputs, fast_state=reset, active_mask=active)
    torch.testing.assert_close(first["loss"], replay["loss"], rtol=0, atol=0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_ttt_strict_checkpoint_reproduces_training_and_cached_policy(backend, tmp_path):
    model, inputs = _model_and_inputs(backend)
    model.eval()
    expected = _train(model, inputs)
    expected["loss"].backward()
    model.save_pretrained(tmp_path)
    restored, info = load_enactive_model(str(tmp_path), output_loading_info=True, torch_dtype=torch.float32)
    restored.eval()
    assert not info["missing_keys"] and not info["unexpected_keys"]
    assert restored.config.understander_backend == backend
    assert restored.config.generator_memory == model.config.generator_memory
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], tensor, rtol=0, atol=0)
    # Serialized tensors are exact; independently reconstructed CPU execution
    # may differ in final FP32 rounding.
    checkpoint_rtol = 2 * torch.finfo(torch.float32).eps
    replay = _train(model, inputs)
    torch.testing.assert_close(replay["loss"], expected["loss"], rtol=0, atol=0)
    for a, b in zip(_state_tensors(replay["memory_state"]), _state_tensors(expected["memory_state"]), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    actual = _train(restored, inputs)
    torch.testing.assert_close(actual["loss"], expected["loss"], rtol=checkpoint_rtol, atol=0)
    for a, b in zip(_state_tensors(actual["memory_state"]), _state_tensors(expected["memory_state"]), strict=True):
        # Dot products can produce near-zero coordinates. Bound the maximum
        # error by the tensor's scale, without a fixed absolute error floor.
        torch.testing.assert_close(a, b, rtol=0, atol=checkpoint_rtol * b.detach().abs().amax().item())
    options = dict(**inputs, initial_noise=torch.ones(1, 2, 4), num_inference_steps=2, action_dim=4)
    expected_action = model.get_action(**options, policy_state=model.initial_policy_state(1))
    actual_action = restored.get_action(**options, policy_state=restored.initial_policy_state(1))
    replay_action = model.get_action(**options, policy_state=model.initial_policy_state(1))
    torch.testing.assert_close(replay_action["action_pred"], expected_action["action_pred"], rtol=0, atol=0)
    torch.testing.assert_close(actual_action["action_pred"], expected_action["action_pred"], rtol=checkpoint_rtol, atol=0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_ttt_source_initialization_preserves_all_nonmemory_weights(backend, tmp_path, monkeypatch):
    from enactive.core.checkpoint.export import write_policy_export_contract
    from enactive.modeling.models.layerwise.action_flow import init_export

    source, inputs = _model_and_inputs(backend, memory=False)
    path = tmp_path / "source"
    source.save_pretrained(path)
    write_policy_export_contract(path, artifact_stage="converted_policy", action_horizon=2,
                                 runtime={"online_policy_contract": "navigation"})

    class Processor:
        def save_pretrained(self, destination):
            (init_export.Path(destination) / "preprocessor_config.json").write_text("{}")

    monkeypatch.setattr(init_export.AutoProcessor, "from_pretrained", lambda *a, **k: Processor())
    exported = tmp_path / "memory"
    init_export.export_action_flow_init(
        source_checkpoint=str(path), output_dir=str(exported), generator_memory={"type": "ttt", "fast_hidden_size": 8},
        device="cpu", torch_dtype=torch.float32, verify=True,
    )
    loaded, info = load_enactive_model(str(exported), output_loading_info=True, torch_dtype=torch.float32)
    assert not info["missing_keys"] and not info["unexpected_keys"]
    for name, tensor in source.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], tensor, rtol=0, atol=0)
    added = set(loaded.state_dict()) - set(source.state_dict())
    assert added and all(name.startswith("generator.flow_model.generator_memory.") for name in added)
    output = _train(loaded, inputs)
    assert torch.isfinite(output["loss"])
    output["loss"].backward()
    assert loaded.generator.flow_model.generator_memory.register_tokens.grad.abs().sum() > 0
