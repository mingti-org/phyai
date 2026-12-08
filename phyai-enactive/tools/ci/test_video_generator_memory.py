"""Functional video generator memory respects episode and visibility boundaries."""
# ruff: noqa: F811
from dataclasses import replace

import pytest
import torch

from enactive.modeling.components.generator_memory.ttt import GeneratorMemoryState
from enactive.modeling.models.layerwise.model import LayerwiseModel
from tools.ci.test_video_action_state import video_model, _batch  # noqa: F401
from tools.ci.test_layerwise_qwen35_adapter import native_video_vlm  # noqa: F401


MEMORY = {"type": "ttt", "fast_hidden_size": 8, "num_register_tokens": 2, "gate_init": 0.2}


def _inputs(model, batch_size=1, *, state=None):
    memory = model.generator_memory_module()
    return dict(memory_state=memory.initial_state(batch_size) if state is None else state,
                memory_active_mask=torch.ones(batch_size, dtype=torch.bool),
                memory_temporal_position=torch.zeros(batch_size, dtype=torch.long))


def _tensors(state):
    return tuple(tensor for layer in state.layers for tensor in vars(layer).values())


@pytest.mark.parametrize("mode", ["und", "gen", "both"])
@pytest.mark.parametrize("visibility", ["all_visible", "condition_block_causal", "world_action_cascade"])
def test_video_memory_trains_and_returns_functional_candidate(video_model, mode, visibility):
    model = video_model(mode, generator_memory=MEMORY, generator_visibility_mode=visibility).train()
    inputs = _inputs(model)
    before = [tensor.detach().clone() for tensor in _tensors(inputs["memory_state"])]
    result = model(**_batch(), **inputs, return_loss_per_sample=True)
    assert result["loss_per_sample"].shape == result["loss_action_per_sample"].shape == (1,)
    result["loss"].backward()
    memory = model.generator_memory_module()
    assert memory.register_tokens.grad.abs().sum() > 0
    assert all(layer.key.weight.grad.abs().sum() > 0 for layer in memory.layers)
    assert any(not torch.equal(old, new) for old, new in zip(before, _tensors(result["memory_state"])))
    for old, actual in zip(before, _tensors(inputs["memory_state"])):
        torch.testing.assert_close(actual, old, rtol=0, atol=0)


@pytest.mark.parametrize("visibility", ["condition_block_causal", "world_action_cascade"])
@pytest.mark.parametrize("mode", ["und", "gen"])
def test_memory_cannot_relay_future_targets_across_visibility(video_model, monkeypatch, visibility, mode):
    model = video_model(mode, generator_memory=MEMORY, generator_visibility_mode=visibility).eval()
    batch = _batch()
    batch["video_latents"] = torch.randn(1, 4, 3, 2, 2)
    original = model.generator.forward_tokens
    outputs = []

    def capture(**kwargs):
        result = original(**kwargs)
        outputs.append(result)
        return result

    monkeypatch.setattr(model.generator, "forward_tokens", capture)
    state = _inputs(model)
    torch.manual_seed(91)
    baseline = model(**batch, **state)
    base_predictions = outputs[-1]
    changed = {**batch, "actions": batch["actions"].clone()}
    changed["actions"][:, -1] += 30
    if visibility == "condition_block_causal":
        changed["video_latents"] = batch["video_latents"].clone()
        changed["video_latents"][:, :, -1] += 30
    torch.manual_seed(91)
    perturbed = model(**changed, **state)
    changed_predictions = outputs[-1]
    if visibility == "condition_block_causal":
        torch.testing.assert_close(base_predictions[2][0][0], changed_predictions[2][0][0], rtol=0, atol=0)
    else:
        torch.testing.assert_close(base_predictions[0][0], changed_predictions[0][0], rtol=0, atol=0)
    for left, right in zip(_tensors(baseline["memory_state"]), _tensors(perturbed["memory_state"])):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    changed = {**batch, "input_ids": batch["input_ids"] + 1}
    torch.manual_seed(91)
    observation_changed = model(**changed, **state)
    assert any(not torch.equal(a, b) for a, b in zip(_tensors(baseline["memory_state"]), _tensors(observation_changed["memory_state"])))


def test_video_memory_batch_activity_and_gradients(video_model):
    model = video_model(generator_memory=MEMORY)
    batch = {key: torch.cat((value, value.clone())) if torch.is_tensor(value) else value for key, value in _batch().items()}
    inputs = _inputs(model, 2)
    inputs["memory_active_mask"][1] = False
    result = model(**batch, **inputs)
    for before, after in zip(_tensors(inputs["memory_state"]), _tensors(result["memory_state"])):
        torch.testing.assert_close(before[1], after[1], rtol=0, atol=0)
    result["loss_per_sample"][0].backward()
    assert model.generator_memory_module().register_tokens.grad.abs().sum() > 0


def test_sampling_uses_same_base_and_only_returns_last_candidate(video_model, monkeypatch, tmp_path):
    model = video_model(generator_memory=MEMORY).eval()
    batch, memory_inputs = _batch(), _inputs(model)
    original = model.generator.forward_tokens
    contexts = []

    def capture(**kwargs):
        context = kwargs.get("memory_context")
        if context is not None:
            contexts.append(context)
        return original(**kwargs)

    monkeypatch.setattr(model.generator, "forward_tokens", capture)
    def sample(inputs):
        torch.manual_seed(72)
        condition = model.build_understander_condition(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
            vision_latents=batch["video_latents"][:, :, :1], state=batch["state"],
            num_inference_steps=3, **inputs,
        )["understander_condition"]
        return model.generate_policy_action(condition)
    result = sample(memory_inputs)
    assert len(contexts) == 3
    assert all(context.base_state is memory_inputs["memory_state"] for context in contexts)
    for left, right in zip(_tensors(result["memory_state"]), _tensors(contexts[-1].candidate_state())):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    perturbed = GeneratorMemoryState(tuple(replace(layer, fc2_bias=layer.fc2_bias + 1) for layer in memory_inputs["memory_state"].layers))
    changed = sample({**memory_inputs, "memory_state": perturbed})
    assert not torch.equal(result["action_pred"], changed["action_pred"])
    torch.testing.assert_close(sample(memory_inputs)["action_pred"], result["action_pred"], rtol=0, atol=0)
    model.save_pretrained(tmp_path)
    restored = LayerwiseModel.from_pretrained(tmp_path).eval()
    assert restored.config.generator_memory == model.config.generator_memory
    for name, parameter in model.generator_memory_module().state_dict().items():
        torch.testing.assert_close(restored.generator_memory_module().state_dict()[name], parameter, rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["und", "gen", "both"])
@pytest.mark.parametrize("visual_memory", [False, "joint_causal", "joint_causal_replace"], ids=["native", "joint_causal", "joint_causal_replace"])
@pytest.mark.parametrize("geometry", [False, True], ids=["no_geometry", "geometry"])
@pytest.mark.parametrize("cognitive", [False, True], ids=["no_cognitive", "cognitive"])
@pytest.mark.parametrize("classifier", [False, True], ids=["no_classifier", "classifier"])
def test_all_video_ttt_components_train(native_video_vlm, mode, visual_memory, geometry, cognitive, classifier):
    from enactive.modeling.models.layerwise.video_action_flow.config import VideoActionFlowConfig
    from diffusers import AutoencoderKLWan

    backend, source, ids, pixels = native_video_vlm
    vae = AutoencoderKLWan(base_dim=4, z_dim=4, dim_mult=[1], num_res_blocks=1,
                          temperal_downsample=[], latents_mean=[0.] * 4, latents_std=[1.] * 4)
    config = VideoActionFlowConfig(
        vlm_config=backend.build_vlm_config_dict(vlm_config=source.config, vlm_path=".",
            torch_dtype=torch.float32, device="cpu", attn_implementation="eager"),
        understander_backend=backend.name, understander_vit_enabled=True,
        transformer_cfg={"hidden_size": 24, "intermediate_size": 48, "num_hidden_layers": 2,
                         "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
                         "rope_scaling": {"mrope_section": [2, 1, 1]}, "vocab_size": 128},
        vae_config=dict(vae.config), text_tokenizer_path="", action_dim=4, action_horizon=2,
        compute_dtype="float32", dtype="float32", state_input_mode=mode, max_state_dim=6,
        generator_memory=MEMORY,
        visual_memory={"type": "video_vit", "temporal_attention_every": 1, "temporal_attn_mode": visual_memory} if visual_memory else None,
        geometry_memory={"type": "mock", "mock_output_dim": 16, "projector": {"input_dim": 16}} if geometry else None,
        cognitive_map={"type": "slot_mlp", "num_slots": 2, "num_tokens": 2, "hidden_dim": 16,
                       "grid_dim": 8, "meta_dim": 5, "use_visual": False} if cognitive else None,
        discrete_action_classifier={"enabled": classifier},
    )
    model = LayerwiseModel(config, _skip_component_loading=True).train()
    model.understander.vlm_model.load_state_dict(source.state_dict(), strict=not visual_memory)
    inputs = {}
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
    if visual_memory:
        if backend.name.startswith("qwen"):
            inputs.update(visual_memory_pixel_values_videos=torch.randn(8, 24),
                          visual_memory_video_grid_thw=torch.tensor([[2, 2, 2]]))
        else:
            inputs["visual_memory_pixel_values_videos"] = torch.randn(1, 1, 2, 3, 8, 8)
            inputs["visual_memory_video_grid_thw"] = torch.tensor([[2, 2, 2]])
    if classifier:
        inputs["action_input"] = {"discrete_action_target": torch.tensor([1])}
    memory_inputs = _inputs(model)
    output = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                   state=torch.randn(1, 1, 6), actions=torch.randn(1, 2, 4),
                   video_latents=torch.randn(1, 4, 2, 2, 2), compute_lm_loss=False,
                   **pixels, **inputs, **memory_inputs)
    assert torch.isfinite(output["loss_per_sample"]).all()
    output["loss_per_sample"].mean().backward()
    memory = model.generator_memory_module()
    assert memory.register_tokens.grad.abs().sum() > 0
    assert all(layer.key.weight.grad.abs().sum() > 0 for layer in memory.layers)
    assert any(not torch.equal(a, b) for a, b in zip(_tensors(memory_inputs["memory_state"]), _tensors(output["memory_state"])))
    if geometry:
        assert model.understander.geometry_projector.proj.weight.grad.abs().sum() > 0
    if cognitive:
        assert model.cognitive_map.out_mlp[-1].weight.grad.abs().sum() > 0
    if classifier:
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model._discrete_action_classifier().parameters())
    if mode != "und":
        assert model.generator.state_proj.weight.grad.abs().sum() > 0
    if visual_memory:
        assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0
                   for name, parameter in model.understander.named_parameters() if "temporal" in name)
    if mode == "both" and visual_memory and geometry and cognitive and classifier:
        model.eval()
        condition = model.build_understander_condition(
            input_ids=ids, attention_mask=torch.ones_like(ids), state=torch.randn(1, 1, 6),
            vision_latents=torch.randn(1, 4, 1, 2, 2), num_inference_steps=2,
            **pixels, **inputs, **memory_inputs,
        )["understander_condition"]
        predicted = model.generate_policy_action(condition, initial_noise=torch.ones(1, 2, 4))
        assert predicted["action_pred"].shape == (1, 2, 4) and torch.isfinite(predicted["action_pred"]).all()
        assert isinstance(predicted["memory_state"], GeneratorMemoryState)


def test_video_memory_install_preserves_source_checkpoint(video_model, tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast
    from enactive.core.checkpoint.export import write_policy_export_contract
    from enactive.core.checkpoint.schema import finalize_policy_checkpoint
    from enactive.modeling.models.layerwise.video_action_flow.init_export import export_init

    model = video_model().eval()
    source = tmp_path / "source"
    model.save_pretrained(source)
    PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel({"<unk>": 0, "task": 1}, unk_token="<unk>")),
                           unk_token="<unk>").save_pretrained(source)
    write_policy_export_contract(source, artifact_stage="initialization", action_horizon=2,
                                 runtime={"online_policy_contract": "navigation"})
    finalize_policy_checkpoint(source, purpose="load")
    for change in ({"generator_hidden_size": 128}, {"generator_visibility_mode": "world_action_cascade"},
                   {"state_input_mode": "both"}, {"action_horizon": 5}, {"max_state_dim": 9},
                   {"generator_attention_layout": "causal"}, {"generator_vision_frames_per_block": 4},
                   {"action_factorization": {"enabled": True, "mobility_dim": 1, "manipulation_dim": 3}}):
        with pytest.raises(ValueError, match="checkpoint-owned"):
            export_init(source_checkpoint=str(source), output_dir=str(tmp_path / "invalid"), **change)
    path = export_init(source_checkpoint=str(source), output_dir=str(tmp_path / "memory"),
                       generator_memory=MEMORY, torch_dtype=torch.float32, verify=True)
    restored = LayerwiseModel.from_pretrained(path).eval()
    for name, weight in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], weight, rtol=0, atol=0)
    assert restored.generator_memory_module() is not None
    assert torch.isfinite(restored(**_batch(), **_inputs(restored))["loss"])
    same = restored.generator_memory_module()
    restored._execution.configure_generator_memory(restored, MEMORY)
    assert restored.generator_memory_module() is same
    copied = export_init(source_checkpoint=path, output_dir=str(tmp_path / "same_memory"),
                         generator_memory=MEMORY, torch_dtype=torch.float32, verify=True)
    copied_model = LayerwiseModel.from_pretrained(copied).eval()
    for name, weight in restored.state_dict().items():
        torch.testing.assert_close(copied_model.state_dict()[name], weight, rtol=0, atol=0)
    with pytest.raises(ValueError, match="checkpoint-owned"):
        restored._execution.configure_generator_memory(restored, {"type": "none"})


def test_explicit_video_queries_are_reproducible(video_model):
    model = video_model(generator_memory=MEMORY).eval()
    batch, memory_inputs = _batch(), _inputs(model)
    query = dict(noise=torch.randn_like(batch["actions"]), video_noise=torch.randn_like(batch["video_latents"]),
                 time=torch.tensor([.42]))
    one = model(**batch, **memory_inputs, **query)
    torch.randn(29)
    two = model(**batch, **memory_inputs, **query)
    torch.testing.assert_close(one["loss"], two["loss"], rtol=0, atol=0)
    for a, b in zip(_tensors(one["memory_state"]), _tensors(two["memory_state"])):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    condition = model.build_understander_condition(
        input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
        vision_latents=batch["video_latents"][:, :, :1], state=batch["state"], num_inference_steps=2,
        **memory_inputs,
    )["understander_condition"]
    initial_noise = torch.randn(1, 2, 4)
    one = model.generate_policy_action(condition, initial_noise=initial_noise)
    torch.randn(31)
    two = model.generate_policy_action(condition, initial_noise=initial_noise)
    torch.testing.assert_close(one["action_pred"], two["action_pred"], rtol=0, atol=0)
    with pytest.raises(ValueError, match="initial_noise"):
        model.generate_policy_action(condition, initial_noise=torch.randn(1, 3, 4))


def test_video_demo_cannot_silently_bypass_memory(video_model):
    from enactive.modeling.models.layerwise.video_action_flow.video_generation import generate_video_enactive, generate_video_and_action_enactive
    model = video_model(generator_memory=MEMORY)
    for generate in (generate_video_enactive, generate_video_and_action_enactive):
        with pytest.raises(ValueError, match="policy_state"):
            generate(model, None, None, "task")


def test_video_memory_composes_with_cascade_streams_and_insulation(video_model):
    model = video_model(generator_memory=MEMORY, generator_visibility_mode="world_action_cascade",
                        latent_action={"enabled": True, "dim": 3, "dream_forcing": True},
                        action_factorization={"enabled": True, "mobility_dim": 1, "manipulation_dim": 3},
                        enable_knowledge_insulation=True)
    outputs = model(**_batch(), **_inputs(model))
    torch.testing.assert_close(outputs["loss_per_sample"].mean(), outputs["loss"])
    outputs["loss_per_sample"].mean().backward()
    assert model.generator_memory_module().register_tokens.grad.abs().sum() > 0
    for name in ("latent_action", "mobility_action", "manipulation_action"):
        assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0
                   for parameter in getattr(model.generator, f"{name}_proj_out").parameters())
