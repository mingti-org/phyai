"""Sequence ViT replacement exercises real history, causal masks and checkpoint replay."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen2VLImageProcessor

from enactive.core.config.composition import model_composition_errors
from enactive.modeling.models.common.registry import load_enactive_model
from enactive.modeling.models.common.training_policy import ModelTrainingPolicy
from tools.ci.test_gradient_checkpointing_contract import _model
from tools.ci.test_action_flow_ttt_backends import _model_and_inputs, _state_tensors, _train
from tools.ci.test_layerwise_qwen35_adapter import native_video_vlm


BACKENDS = ["paligemma", "paligemma2", "gemma3"]


@pytest.mark.parametrize("backend", ["qwen3_vl", "qwen3_5", *BACKENDS])
@pytest.mark.parametrize("mode", ["same_patch", "joint_causal", "joint_causal_replace"])
@pytest.mark.parametrize("output_mode", ["current_only", "full_tokens"])
def test_output_mode_capability_rejects_sequence_video_placeholders(backend, mode, output_mode):
    for core in ("action_flow", "video_action_flow"):
        config = {"model_type": "layerwise", "generator_core": core, "understander_backend": backend,
                  "visual_memory": {"type": "video_vit", "temporal_attn_mode": mode,
                                    "output_mode": output_mode,
                                    "history": {"num_frames": 3, "sampling": {"mode": "latest"}}}}
        errors = model_composition_errors(config)
        if backend in BACKENDS and output_mode == "full_tokens":
            assert errors and all("output_mode" in error for error in errors)
        else:
            assert not errors


@pytest.mark.parametrize("backend", ["qwen3_vl", "qwen3_5"])
@pytest.mark.parametrize("mode", ["same_patch", "joint_causal", "joint_causal_replace"])
@pytest.mark.parametrize("selected", [[2], [2, 0, 1]])
def test_packed_single_frame_history_matches_native_processor_and_deepstack(backend, mode, selected):
    if backend == "qwen3_vl":
        wrapper, host = _model(mode)
        model = wrapper.understander.eval()
    else:
        component, model, _, _ = native_video_vlm.__wrapped__(SimpleNamespace(param=backend))
        host = component.create_visual_memory_host({
            "type": "video_vit", "temporal_attn_mode": mode, "temporal_attention_every": 1,
        })
        host.prepare_video_vit_model(model, host.visual_memory_config)
        model.eval()
    pixels = torch.rand(2, 3, 3, 8, 8)
    processor = Qwen2VLImageProcessor(
        patch_size=2, temporal_patch_size=2, merge_size=2,
        do_resize=False, do_rescale=False, do_normalize=False,
    )
    packed = processor(images=list(pixels.flatten(0, 1)), return_tensors="pt")
    expected, expected_deepstack = host.native_image_features(
        model, packed["pixel_values"], packed["image_grid_thw"],
    )
    actual, actual_deepstack = host.video_vit_image_features(
        model, packed["pixel_values"], packed["image_grid_thw"], output_mode="current_only",
        memory_pixels=pixels[:, selected].unsqueeze(2),
        memory_grid=torch.tensor([1, 4, 4]).expand(2, len(selected), 3),
        image_counts_per_sample=torch.tensor([3, 3]), view_indices=torch.tensor(selected),
    )
    torch.testing.assert_close(torch.cat(actual), torch.cat(expected), rtol=0, atol=0)
    if backend == "qwen3_vl":
        assert len(expected_deepstack) == 2
    for actual_layer, expected_layer in zip(actual_deepstack, expected_deepstack, strict=True):
        torch.testing.assert_close(actual_layer, expected_layer, rtol=0, atol=0)


@pytest.mark.parametrize("sharing", ["independent", "shared"])
def test_replacement_mixed_frame_counts_preserve_native_singleton_and_video(sharing):
    wrapper, host = _model("joint_causal_replace", temporal_weight_sharing=sharing)
    visual = wrapper.understander.model.visual.eval()
    pixels = torch.randn(16, 24, requires_grad=True)
    single, single_deepstack = visual(pixels[:4], torch.tensor([[1, 2, 2]]))
    video, video_deepstack = host._forward_visual_with_temporal(visual, pixels[4:], torch.tensor([[3, 2, 2]]))
    together, together_deepstack = host._forward_visual_with_temporal(
        visual, pixels, torch.tensor([[1, 2, 2], [3, 2, 2]]),
    )
    torch.testing.assert_close(together, torch.cat((single, video)), rtol=1e-5, atol=1e-7)
    for merged, first, second in zip(together_deepstack, single_deepstack, video_deepstack, strict=True):
        torch.testing.assert_close(merged, torch.cat((first, second)), rtol=1e-5, atol=1e-7)
    together[0].square().sum().backward()
    assert pixels.grad[:4].abs().sum() > 0
    assert not pixels.grad[4:].count_nonzero()


def _vision(backend_name, *, sharing="independent", causal=True, dtype=torch.float32):
    torch.manual_seed(208)
    backend, model, _, _ = native_video_vlm.__wrapped__(SimpleNamespace(param=backend_name))
    host = backend.create_visual_memory_host({
        "type": "video_vit", "temporal_attn_mode": "joint_causal_replace",
        "temporal_attention_every": 1, "temporal_weight_sharing": sharing,
        "temporal_causal": causal, "pose_dim": 4,
    })
    host.prepare_sequence_video_vit_model(model)
    model.to(dtype=dtype)
    host.freeze_replaced_spatial_attention(model)
    return backend, model, host


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("sharing", ["independent", "shared"])
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_replacement_uses_history_preserves_causality_and_checkpoint_gradients(backend, sharing, causal, dtype):
    _, model, host = _vision(backend, sharing=sharing, causal=causal, dtype=dtype)
    pixels = torch.randn(6, 3, 8, 8, dtype=dtype)
    gaps = torch.tensor([[-3., -1., 0.], [-8., -2., 0.]])

    def run(current_model, values):
        return host.forward_sequence_vision_tower(
            host.get_sequence_vision_tower(current_model), values,
            batch_size=2, num_frames=3, frame_gaps=gaps,
        )

    original = run(model, pixels)
    changed = pixels.clone()
    changed[2] += torch.randn_like(changed[2]) * 4
    future = run(model, changed)
    if causal:
        torch.testing.assert_close(future[:2], original[:2], rtol=0, atol=0)
    else:
        assert not torch.equal(future[:2], original[:2])
    torch.testing.assert_close(future[3:], original[3:], rtol=0, atol=0)
    changed = pixels.clone()
    changed[0] += torch.randn_like(changed[0]) * 4
    assert not torch.equal(run(model, changed)[2], original[2])

    checkpointed = deepcopy(model)
    checkpointed.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    normal_pixels = pixels.clone().requires_grad_()
    checkpoint_pixels = pixels.clone().requires_grad_()
    reference, replay = run(model, normal_pixels), run(checkpointed, checkpoint_pixels)
    torch.testing.assert_close(replay, reference, rtol=0, atol=0)
    reference[2].float().square().mean().backward()
    replay[2].float().square().mean().backward()
    torch.testing.assert_close(checkpoint_pixels.grad, normal_pixels.grad, rtol=0, atol=0)
    assert normal_pixels.grad[0].abs().sum() > 0
    assert not normal_pixels.grad[3:].count_nonzero()
    for (name, parameter), (other_name, other) in zip(model.named_parameters(), checkpointed.named_parameters(), strict=True):
        assert name == other_name
        if parameter.grad is None:
            assert other.grad is None
        else:
            torch.testing.assert_close(other.grad, parameter.grad, rtol=0, atol=0, msg=name)
    block = host.sequence_vision_layers(host.get_sequence_vision_tower(model))[0]
    attention = block.self_attn if sharing == "shared" else block.temporal_attn
    assert attention.q_proj.weight.grad.abs().sum() > 0
    assert block.mlp.fc1.weight.grad.abs().sum() > 0
    assert block.self_attn.q_proj.weight.requires_grad is (sharing == "shared")
    assert block.layer_norm1.weight.requires_grad is (sharing == "shared")


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("sharing", ["independent", "shared"])
def test_single_frame_and_reordered_multiview_replacement_preserve_native_features(backend, sharing):
    _, model, host = _vision(backend, sharing=sharing)
    model.eval()
    pixels = torch.randn(2, 3, 3, 8, 8)
    native, _ = host.native_image_features(model, pixels.flatten(0, 1))
    current, _ = host.video_vit_image_features(
        model, pixels.flatten(0, 1), output_mode="current_only",
        memory_pixels=pixels[:, [2, 0]].unsqueeze(2),
        image_counts_per_sample=torch.tensor([3, 3]), view_indices=torch.tensor([2, 0]),
    )
    torch.testing.assert_close(torch.cat(current), torch.cat(native), rtol=0, atol=0)
    history = torch.randn(2, 3, 3, 3, 8, 8)
    original = host.current_sequence_video_features(model, history)
    history[0, 1, 0] += torch.randn_like(history[0, 1, 0]) * 5
    changed = host.current_sequence_video_features(model, history)
    assert not torch.equal(original[1], changed[1])
    torch.testing.assert_close(original[[0, 2, 3, 4, 5]], changed[[0, 2, 3, 4, 5]], rtol=0, atol=0)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("memory", [False, True])
def test_action_replacement_history_trains_samples_and_strictly_reloads(backend, memory, tmp_path):
    model, inputs = _model_and_inputs(backend, visual_type="video_vit", memory=memory)
    model.config.visual_memory["temporal_attn_mode"] = "joint_causal_replace"
    model.understander_runtime.set_visual_memory_config(model.config.visual_memory)
    model.configure_training(ModelTrainingPolicy(tune_understander=True, tune_generator=True, tune_bridge=True))
    history = torch.randn(1, 3, 3, 8, 8, requires_grad=True)
    inputs.update(visual_memory_pixel_values_videos=history,
                  visual_memory_video_grid_thw=torch.tensor([[3, 2, 2]]),
                  visual_memory_frame_gaps=torch.tensor([[-3., -1., 0.]]))

    def train(current_model, batch):
        if memory:
            return _train(current_model, batch)
        return current_model(**batch, compute_lm_loss=False, noise=torch.ones(1, 2, 4), time=torch.full((1,), 0.5))

    expected = train(model, inputs)
    expected["loss"].backward()
    assert history.grad[:, 0].abs().sum() > 0
    host = model.understander_runtime.visual_memory_host
    block = host.sequence_vision_layers(host.get_sequence_vision_tower(model.understander))[0]
    assert block.temporal_attn.q_proj.weight.grad.abs().sum() > 0
    changed = {**inputs, "visual_memory_pixel_values_videos": history.detach().clone()}
    changed["visual_memory_pixel_values_videos"][:, 0] += 5 * torch.randn_like(history[:, 0])
    perturbed = train(model, changed)
    assert not torch.equal(perturbed["loss_action"], expected["loss_action"])
    if memory:
        assert any(not torch.equal(a, b) for a, b in zip(
            _state_tensors(expected["memory_state"]), _state_tensors(perturbed["memory_state"]), strict=True,
        ))
    model.eval()
    model.save_pretrained(tmp_path)
    restored, info = load_enactive_model(str(tmp_path), output_loading_info=True, torch_dtype=torch.float32)
    restored.eval()
    assert not info["missing_keys"] and not info["unexpected_keys"]
    for name, value in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], value, rtol=0, atol=0)
    # Separate exact serialization/replay from final-bit rounding across
    # independently allocated CPU models; do not mask errors near zero.
    checkpoint_rtol = 2 * torch.finfo(torch.float32).eps
    torch.testing.assert_close(train(restored, inputs)["loss"], train(model, inputs)["loss"], rtol=checkpoint_rtol, atol=0)
    sampling = dict(**inputs, initial_noise=torch.ones(1, 2, 4), num_inference_steps=2, action_dim=4)
    options = {"policy_state": model.initial_policy_state(1)} if memory else {}
    actual = model.get_action(**sampling, **options)
    torch.testing.assert_close(model.get_action(**sampling, **options)["action_pred"], actual["action_pred"], rtol=0, atol=0)
    options = {"policy_state": restored.initial_policy_state(1)} if memory else {}
    torch.testing.assert_close(restored.get_action(**sampling, **options)["action_pred"], actual["action_pred"], rtol=checkpoint_rtol, atol=0)
