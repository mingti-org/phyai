"""CPU contracts for Pi stream checkpointing and shared video ViT execution."""

from collections import Counter
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import (
    PaliGemmaConfig,
    PaliGemmaForConditionalGeneration,
    Qwen3VLConfig,
    Qwen3VLForConditionalGeneration,
)

from enactive.modeling.components.visual_memory.sequence_video_vit import memory_image_indices
from enactive.modeling.components.visual_memory.temporal_vit import TemporalVitConfig
from enactive.modeling.components.vlm.vision_attention import (
    INPUT_DTYPE_ATTENTION_EXECUTION_KEY,
    eager_input_dtype_attention_forward,
)
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from enactive.modeling.components.vlm.paligemma2 import PaliGemma2VisualMemoryHost
from enactive.modeling.components.vlm.qwen3_vl import Qwen3VLBackend, Qwen3VLDecoderAdapter
from enactive.modeling.models.common.flow_matching_config import FlowmatchingGeneratorConfig
from enactive.modeling.models.common.training_policy import ModelTrainingPolicy
from enactive.modeling.models.layerwise.action_flow.generator import ActionFlowGenerator
from enactive.modeling.models.layerwise.action_flow.generator_config import ActionFlowGeneratorConfig
from enactive.modeling.models.layerwise.components import build_generator_core, generator_core_spec
from enactive.modeling.models.layerwise.model import LayerwiseModel
from enactive.modeling.ops.attention_spec import ATTENTION_SCALED_DOT_PRODUCT_SDPA


_SHARED_TEMPORAL = {"temporal_weight_sharing": "shared", "temporal_placement": "before_spatial", "pose_dim": 0}


@pytest.mark.parametrize("backend", ["qwen", "sequence"])
@pytest.mark.parametrize("sharing", ["independent", "shared"])
def test_existing_pose_projection_rejects_incompatible_positive_width(backend, sharing):
    if backend == "qwen":
        wrapper, host = _model("same_patch")
        model = wrapper.understander
    else:
        model, host = _paligemma("same_patch")
    original = {key: value.clone() for key, value in model.state_dict().items()}
    with pytest.raises(ValueError, match="Existing temporal pose projection dimensions"):
        host.prepare_video_vit_model(
            model, dict(host.visual_memory_config, pose_dim=2, temporal_weight_sharing=sharing)
        )
    assert model.state_dict().keys() == original.keys()
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, original[key], rtol=0, atol=0)


def _model(mode="joint_causal_replace", **temporal_config):
    torch.manual_seed(812)
    config = Qwen3VLConfig(
        text_config=dict(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            rope_scaling=dict(rope_type="default", mrope_section=[1, 1, 2]),
        ),
        vision_config=dict(
            depth=4,
            hidden_size=32,
            out_hidden_size=32,
            intermediate_size=64,
            num_heads=4,
            patch_size=2,
            temporal_patch_size=2,
            spatial_merge_size=2,
            num_position_embeddings=16,
            deepstack_visual_indexes=[0, 1],
        ),
    )
    config._attn_implementation = "sdpa"
    vlm = Qwen3VLForConditionalGeneration(config)
    visual_memory = dict(
        type="video_vit",
        temporal_attention_every=2,
        temporal_causal=True,
        temporal_attn_mode=mode,
        output_mode="current_only",
        cross_frame_bias_start=0.0,
        cross_frame_bias_hold_steps=0,
        cross_frame_bias_warmup_steps=0,
    )
    visual_memory.update(temporal_config)
    builder = Qwen3VLBackend().create_und_context_builder(vlm, visual_memory=visual_memory)
    builder.prepare_model(vlm)
    generator = ActionFlowGenerator(
        ActionFlowGeneratorConfig(
            generator_cfg=FlowmatchingGeneratorConfig(
                action_dim=4,
                action_horizon=4,
                max_state_dim=4,
                generator_hidden_size=16,
                generator_intermediate_size=32,
                enable_relative_aux_abs_loss=False,
                enable_knowledge_insulation=True,
                vlm_und_causal=True,
                operators={"mot_attention": ATTENTION_SCALED_DOT_PRODUCT_SDPA},
            )
        )
    )
    generator.bind_vlm(vlm, decoder_adapter=Qwen3VLDecoderAdapter(vlm))
    model = object.__new__(LayerwiseModel)
    nn.Module.__init__(model)
    model._execution = build_generator_core("action_flow")
    model.stream_capabilities = generator_core_spec("action_flow").capabilities
    model.config = SimpleNamespace(generator_core="action_flow", visual_memory=visual_memory)
    model.understander = vlm
    model.understander_runtime = SimpleNamespace(visual_memory_host=builder.visual_memory_host)
    model.generator = generator
    return model, builder.visual_memory_host


@pytest.mark.parametrize(
    "enabled,understander,generator",
    [
        (False, True, True),
        (True, False, False),
        (True, True, False),
        (True, False, True),
        (True, True, True),
    ],
)
def test_reapplying_training_policy_overrides_all_gc_flags(enabled, understander, generator):
    model, _ = _model()
    model.configure_training(
        ModelTrainingPolicy(
            use_gradient_checkpointing=True,
            gradient_checkpointing_understander=True,
            gradient_checkpointing_generator=True,
        )
    )
    model.configure_training(
        ModelTrainingPolicy(
            use_gradient_checkpointing=enabled,
            gradient_checkpointing_understander=understander,
            gradient_checkpointing_generator=generator,
        )
    )
    for module in model.understander.modules():
        if hasattr(module, "gradient_checkpointing"):
            assert module.gradient_checkpointing is (enabled and understander)
    for module in model.generator.modules():
        if hasattr(module, "gradient_checkpointing"):
            assert module.gradient_checkpointing is (enabled and generator)
    assert model.generator.flow_model._checkpoint_prefix() is (enabled and understander)


def _visual_backward(enabled, dtype, training):
    model, host = _model()
    model.to(dtype=dtype)
    model.configure_training(
        ModelTrainingPolicy(
            use_gradient_checkpointing=enabled,
            gradient_checkpointing_understander=True,
        )
    )
    model.train(training)
    visual = model.understander.model.visual
    calls = Counter()
    for index, block in enumerate(visual.blocks):
        projection = block.temporal_attn.qkv if host.temporal_config.uses_temporal_attention(index) else block.attn.qkv

        def count(_module, _inputs, index=index):
            calls[index] += 1

        projection.register_forward_pre_hook(count)
    torch.manual_seed(177)
    output, deepstack = host._forward_visual_with_temporal(
        visual,
        torch.randn(8, 24).to(dtype),
        torch.tensor([[2, 2, 2]]),
        pose_delta=torch.randn(1, 2, 4).to(dtype),
        frame_gaps=torch.tensor([[1.0, 0.0]]),
        global_step=19,
    )
    loss = output.float().square().mean() + sum(item.float().square().mean() for item in deepstack)
    loss.backward()
    gradients = {name: parameter.grad for name, parameter in visual.named_parameters()}
    return loss.detach(), gradients, calls


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("training", [True, False])
def test_temporal_replace_recomputes_without_changing_loss_or_gradients(dtype, training):
    reference = _visual_backward(False, dtype, training)
    checkpointed = _visual_backward(True, dtype, training)
    torch.testing.assert_close(checkpointed[0], reference[0], rtol=0, atol=0)
    assert reference[1].keys() == checkpointed[1].keys()
    nonzero_temporal = 0
    for name, gradient in reference[1].items():
        actual = checkpointed[1][name]
        if gradient is None:
            assert actual is None, name
        else:
            torch.testing.assert_close(actual, gradient, rtol=0, atol=0, msg=name)
            if "temporal_attn" in name and bool(gradient.count_nonzero()):
                nonzero_temporal += 1
    assert nonzero_temporal > 0
    assert reference[2] == {index: 1 for index in range(4)}
    assert checkpointed[2] == {index: 2 if training else 1 for index in range(4)}


def _paligemma(mode="same_patch", **temporal_config):
    torch.manual_seed(812)
    config = PaliGemmaConfig(
        vision_config=dict(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            image_size=4,
            patch_size=2,
            projection_dim=32,
        ),
        text_config=dict(
            model_type="gemma",
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
        ),
        image_token_index=127,
        projection_dim=32,
        hidden_size=32,
    )
    config._attn_implementation = "sdpa"
    model = PaliGemmaForConditionalGeneration(config)
    host = PaliGemma2VisualMemoryHost(
        dict(
            type="video_vit",
            temporal_attn_mode=mode,
            temporal_attention_every=1,
            **temporal_config,
        )
    )
    host.prepare_sequence_video_vit_model(model)
    return model, host


@pytest.mark.parametrize("mode,placement", [
    ("joint_causal", "after_spatial"), ("same_patch", "before_spatial"),
    ("joint_causal_replace", "after_spatial"),
])
def test_sequence_temporal_parameters_execute_inside_owning_block(mode, placement):
    model, host = _paligemma(mode, temporal_placement=placement)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    tower = model.model.vision_tower
    block = tower.vision_model.encoder.layers[0]
    events = []
    block.register_forward_pre_hook(lambda *_: events.append("enter"))
    block.register_forward_hook(lambda *_: events.append("exit"), always_call=True)
    block.temporal_norm.register_forward_pre_hook(lambda *_: events.append("norm"))
    pixels = torch.randn(2, 3, 4, 4, requires_grad=True)
    hidden = host.forward_sequence_vision_tower(tower, pixels, batch_size=1, num_frames=2)
    hidden[-1].float().square().sum().backward()
    assert events == ["enter", "norm", "exit"] * 2
    assert pixels.grad[0].abs().sum() > 0


@pytest.mark.parametrize("backend", ["qwen", "paligemma"])
def test_shared_temporal_preserves_single_frame_and_native_checkpoint_parameters(backend):
    if backend == "qwen":
        wrapper, host = _model("same_patch", **_SHARED_TEMPORAL)
        model = wrapper.understander.eval()
        visual = model.model.visual
        pixels = torch.randn(4, 24)
        grid = torch.tensor([[1, 2, 2]])
        expected = visual(pixels, grid)
        actual = host._forward_visual_with_temporal(visual, pixels, grid)
        torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
        for output, native in zip(actual[1], expected[1], strict=True):
            torch.testing.assert_close(output, native, rtol=0, atol=0)
    else:
        model, host = _paligemma(**_SHARED_TEMPORAL)
        model.eval()
        visual = model.model.vision_tower
        pixels = torch.randn(2, 1, 3, 4, 4)
        expected = model.model.get_image_features(pixels[:, 0])
        actual = host.current_sequence_video_features(model, pixels)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert not any("temporal" in name for name, _ in visual.named_parameters())
    assert host.trainable_markers(dict(type="video_vit")) == {}
    # A native vision state dict loads strictly: sharing adds no checkpoint keys.
    clone_config = model.config
    clone = type(model)(clone_config)
    clone.load_state_dict(model.state_dict(), strict=True)


@pytest.mark.parametrize("backend", ["qwen", "paligemma", "paligemma_input_dtype"])
@pytest.mark.parametrize("causal", [True, False])
def test_shared_temporal_causality_frame_gaps_and_shared_weight_backward(backend, causal):
    if backend == "qwen":
        wrapper, host = _model("same_patch", **_SHARED_TEMPORAL)
        host.set_visual_memory_config(
            dict(
                host.visual_memory_config,
                temporal_causal=causal,
            )
        )
        visual = wrapper.understander.model.visual.eval()
        pixels = torch.randn(12, 24, requires_grad=True)

        def forward(values, gaps):
            output, _ = host._forward_visual_with_temporal(
                visual,
                values,
                torch.tensor([[3, 2, 2]]),
                frame_gaps=gaps,
            )
            return output

        attention_weight = visual.blocks[1].attn.qkv.weight
        frame_size = 4
    else:
        model, host = _paligemma(temporal_causal=causal, **_SHARED_TEMPORAL)
        visual = model.model.vision_tower.eval()
        if backend == "paligemma_input_dtype":
            visual.config._attn_implementation = INPUT_DTYPE_ATTENTION_EXECUTION_KEY
            assert (
                ALL_ATTENTION_FUNCTIONS[INPUT_DTYPE_ATTENTION_EXECUTION_KEY]
                is eager_input_dtype_attention_forward
            )
        pixels = torch.randn(3, 3, 4, 4, requires_grad=True)

        def forward(values, gaps):
            return host.forward_sequence_vision_tower(
                visual,
                values,
                batch_size=1,
                num_frames=3,
                frame_gaps=gaps,
            )

        attention_weight = visual.vision_model.encoder.layers[0].self_attn.q_proj.weight
        frame_size = 1
    gaps = torch.tensor([[-2, -1, 0]])
    output = forward(pixels, gaps)
    changed = pixels.detach().clone()
    changed[2 * frame_size :] += torch.randn_like(changed[2 * frame_size :]) * 4
    future_changed = forward(changed, gaps)
    if causal:
        torch.testing.assert_close(output[:2], future_changed[:2], rtol=0, atol=0)
    else:
        assert not torch.allclose(output[:2], future_changed[:2])
    different_gaps = forward(pixels, torch.tensor([[-40, -3, 0]]))
    assert not torch.allclose(output[-1], different_gaps[-1])
    output[-1].square().mean().backward()
    assert pixels.grad[:frame_size].abs().sum() > 0
    assert attention_weight.grad.abs().sum() > 0


@pytest.mark.parametrize("backend", ["qwen", "paligemma"])
@pytest.mark.parametrize("selected", [[2], [2, 0, 1]])
def test_shared_temporal_multiview_keeps_requested_camera_and_sample_order(backend, selected):
    # Each memory stream contains one current frame, so the full output must
    # equal the native image tower even for a wrist-only/reordered history.
    if backend == "qwen":
        wrapper, host = _model("same_patch", **_SHARED_TEMPORAL)
        model = wrapper.understander.eval()
        pixels = torch.randn(6, 4, 24)
        memory = pixels.reshape(2, 3, 4, 24)[:, selected].reshape(-1, 24)
        current = pixels.flatten(0, 1)
        grid = torch.tensor([[1, 2, 2]] * 6)
        expected, expected_deepstack = host.native_image_features(model, current, grid)
        actual, deepstack = host.video_vit_image_features(
            model,
            current,
            grid,
            output_mode="current_only",
            memory_pixels=memory,
            memory_grid=torch.tensor([[1, 2, 2]] * (2 * len(selected))),
            image_counts_per_sample=torch.tensor([3, 3]),
            view_indices=torch.tensor([selected, selected]),
        )
        for output, native in zip(deepstack, expected_deepstack, strict=True):
            torch.testing.assert_close(output, native, rtol=1e-5, atol=1e-7)
    else:
        model, host = _paligemma(**_SHARED_TEMPORAL)
        model.eval()
        pixels = torch.randn(2, 3, 3, 4, 4)
        current = pixels.flatten(0, 1)
        memory = pixels[:, selected].unsqueeze(2)
        expected, _ = host.native_image_features(model, current)
        actual, _ = host.video_vit_image_features(
            model,
            current,
            output_mode="current_only",
            memory_pixels=memory,
            image_counts_per_sample=torch.tensor([3, 3]),
            view_indices=torch.tensor([selected, selected]),
        )
    torch.testing.assert_close(torch.cat(actual), torch.cat(expected), rtol=1e-5, atol=1e-7)


def test_sequence_multiview_history_keeps_cameras_independent():
    model, host = _paligemma(**_SHARED_TEMPORAL)
    model.eval()
    pixels = torch.randn(2, 3, 3, 3, 4, 4)
    gaps = torch.tensor([[-2, -1, 0], [-8, -2, 0]])
    actual = host.current_sequence_video_features(model, pixels, frame_gaps=gaps)
    expected = torch.cat(
        [
            host.current_sequence_video_features(model, pixels[b : b + 1, v], frame_gaps=gaps[b : b + 1])
            for b in range(2)
            for v in range(3)
        ]
    )
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    changed = pixels.clone()
    changed[0, 1, 0] += torch.randn_like(changed[0, 1, 0]) * 10
    changed_output = host.current_sequence_video_features(model, changed, frame_gaps=gaps)
    torch.testing.assert_close(actual[[0, 2, 3, 4, 5]], changed_output[[0, 2, 3, 4, 5]], rtol=0, atol=0)
    assert not torch.allclose(actual[1], changed_output[1])


def test_visual_memory_view_mapping_rejects_ambiguity_and_supports_sparse_samples():
    assert memory_image_indices(
        image_count=6,
        memory_count=2,
        memory_views=2,
        image_counts_per_sample=torch.tensor([3, 3]),
        sample_indices=torch.tensor([1]),
        view_indices=torch.tensor([2, 0]),
    ) == [5, 3]
    for views in [torch.tensor([3]), torch.tensor([-1]), torch.tensor([0, 0]), torch.tensor([0.5])]:
        with pytest.raises(ValueError):
            memory_image_indices(
                image_count=3,
                memory_count=views.numel(),
                memory_views=views.numel(),
                view_indices=views,
            )


def test_shared_temporal_rejects_pose_projection_and_respects_disabled_positions():
    model, host = _paligemma(temporal_pos_embed="none", **_SHARED_TEMPORAL)
    pixels = torch.randn(1, 2, 3, 4, 4)
    with pytest.raises(ValueError, match="pose_delta"):
        host.current_sequence_video_features(model, pixels, pose_delta=torch.zeros(1, 2, 4))
    first = host.current_sequence_video_features(model, pixels, frame_gaps=torch.tensor([[-1, 0]]))
    second = host.current_sequence_video_features(model, pixels, frame_gaps=torch.tensor([[-100, 0]]))
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    with pytest.raises(ValueError, match="temporal_pos_embed"):
        TemporalVitConfig(temporal_attn_mode="same_patch", temporal_pos_embed="unsupported", **_SHARED_TEMPORAL)


@pytest.mark.parametrize(
    "backend,mode",
    [
        ("qwen", "same_patch"),
        ("qwen", "joint_causal"),
        ("paligemma", "same_patch"),
    ],
)
def test_independent_modes_still_register_parameters_and_run_backward(backend, mode):
    if backend == "qwen":
        wrapper, host = _model(mode)
        visual = wrapper.understander.model.visual
        output, _ = host._forward_visual_with_temporal(
            visual,
            torch.randn(8, 24),
            torch.tensor([[2, 2, 2]]),
        )
    else:
        model, host = _paligemma(mode)
        visual = model.model.vision_tower
        output = host.current_sequence_video_features(model, torch.randn(1, 2, 3, 4, 4))
    output.square().mean().backward()
    assert any("temporal_attn" in name and p.grad is not None for name, p in visual.named_parameters())
    assert any("temporal_pose_proj" in name for name, _ in visual.named_parameters())


@pytest.mark.parametrize("backend", ["qwen", "paligemma"])
def test_shared_temporal_shared_attention_backward_matches_with_gradient_checkpointing(backend):
    results = []
    for checkpointing in (False, True):
        if backend == "qwen":
            wrapper, host = _model("same_patch", **_SHARED_TEMPORAL)
            model = wrapper.understander
            visual = model.model.visual
            pixels = torch.randn(8, 24)

            def forward(host=host, visual=visual, pixels=pixels):
                output, deepstack = host._forward_visual_with_temporal(
                    visual,
                    pixels,
                    torch.tensor([[2, 2, 2]]),
                )
                return output.square().mean() + sum(item.square().mean() for item in deepstack)
        else:
            model, host = _paligemma(**_SHARED_TEMPORAL)
            visual = model.model.vision_tower
            pixels = torch.randn(1, 2, 3, 4, 4)

            def forward(host=host, model=model, pixels=pixels):
                return host.current_sequence_video_features(model, pixels).square().mean()

        model.train()
        if checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        loss = forward()
        loss.backward()
        results.append((loss.detach(), {name: parameter.grad for name, parameter in visual.named_parameters()}))
    torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
    for name, expected in results[0][1].items():
        actual = results[1][1][name]
        if expected is None:
            assert actual is None
        else:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=name)


@pytest.mark.parametrize(
    "backend,old_mode",
    [
        ("qwen", "same_patch"),
        ("qwen", "joint_causal"),
        ("qwen", "joint_causal_replace"),
        ("paligemma", "same_patch"),
    ],
)
def test_switching_to_shared_weights_removes_stale_temporal_weights_from_every_layer(backend, old_mode):
    if backend == "qwen":
        wrapper, host = _model(old_mode)
        model = wrapper.understander
        visual = model.model.visual
        blocks = visual.blocks
    else:
        model, host = _paligemma(old_mode)
        visual = model.model.vision_tower
        blocks = visual.vision_model.encoder.layers
    old_config = dict(host.visual_memory_config)
    native_state = {name: value.clone() for name, value in visual.state_dict().items() if ".temporal_" not in name}
    native_attention = [host.temporal_ops.attention_module(block) for block in blocks]
    native_norms = [host.temporal_ops.norm_module(block) for block in blocks]
    temporal_parameters = {id(parameter) for name, parameter in visual.named_parameters() if ".temporal_" in name}
    assert temporal_parameters

    # Simulate applying a new config after loading all weights from an existing
    # independent-attention checkpoint. Change layer cadence as well: stale
    # temporal weights must disappear even on layers no longer selected.
    model.load_state_dict({name: value.clone() for name, value in model.state_dict().items()}, strict=True)
    host.prepare_video_vit_model(
        model,
        dict(
            old_config,
            temporal_attn_mode="same_patch",
            temporal_attention_every=len(blocks) + 1,
            **_SHARED_TEMPORAL,
        ),
    )
    assert visual.state_dict().keys() == native_state.keys()
    assert not temporal_parameters.intersection(id(parameter) for parameter in model.parameters())
    for name, value in native_state.items():
        torch.testing.assert_close(visual.state_dict()[name], value, rtol=0, atol=0)
    for index, block in enumerate(blocks):
        assert host.temporal_ops.attention_module(block) is native_attention[index]
        assert host.temporal_ops.norm_module(block) is native_norms[index]

    # Reapplying shared config is idempotent, and explicitly returning to the
    # independent topology recreates only its configured layers' modules.
    host.prepare_video_vit_model(model, host.visual_memory_config)
    assert visual.state_dict().keys() == native_state.keys()
    host.prepare_video_vit_model(model, old_config)
    for index, block in enumerate(blocks):
        assert hasattr(block, "temporal_attn") is host.temporal_config.uses_temporal_attention(index)
    for name, value in native_state.items():
        torch.testing.assert_close(visual.state_dict()[name], value, rtol=0, atol=0)


@pytest.mark.parametrize(
    "backend,pattern",
    [
        ("qwen", "same_patch"),
        ("qwen", "joint_causal"),
        ("qwen", "joint_causal_replace"),
        ("paligemma", "same_patch"),
        ("paligemma", "joint_causal"),
        ("paligemma", "joint_causal_replace"),
    ],
)
@pytest.mark.parametrize("sharing", ["independent", "shared"])
@pytest.mark.parametrize("placement", ["after_spatial", "before_spatial"])
def test_temporal_pattern_sharing_and_placement_compose(backend, pattern, sharing, placement, monkeypatch):
    settings = dict(temporal_weight_sharing=sharing, temporal_placement=placement, pose_dim=0)
    if pattern == "joint_causal_replace" and placement == "before_spatial":
        with pytest.raises(ValueError, match="before"):
            _model(pattern, **settings)
        return
    if backend == "qwen":
        wrapper, host = _model(pattern, **settings)
        visual = wrapper.understander.model.visual.eval()
        pixels = torch.randn(12, 24, requires_grad=True)
        block = visual.blocks[1]
        frame_size = 4

        def forward(values):
            output, _ = host._forward_visual_with_temporal(
                visual,
                values,
                torch.tensor([[3, 2, 2]]),
            )
            return output
    else:
        model, host = _paligemma(pattern, **settings)
        visual = model.model.vision_tower.eval()
        pixels = torch.randn(3, 3, 4, 4, requires_grad=True)
        block = visual.vision_model.encoder.layers[0]
        frame_size = 1

        def forward(values):
            return host.forward_sequence_vision_tower(visual, values, batch_size=1, num_frames=3)

    temporal_parameters = [parameter for name, parameter in visual.named_parameters() if ".temporal_" in name]
    assert bool(temporal_parameters) is (sharing == "independent")
    assert host.temporal_config.shares_spatial_parameters is (sharing == "shared")
    events = []
    if backend == "qwen":
        block.register_forward_pre_hook(lambda _module, _inputs: events.append("spatial"))
    else:
        spatial_forward = block._enactive_sequence_spatial_forward

        def record_spatial(*args, **kwargs):
            events.append("spatial")
            return spatial_forward(*args, **kwargs)

        monkeypatch.setattr(block, "_enactive_sequence_spatial_forward", record_spatial)
    attention = host.temporal_ops.attention_module(block) if sharing == "shared" else block.temporal_attn
    kernel = "forward" if pattern == "same_patch" else "joint_forward"
    call_attention = getattr(host.temporal_ops, kernel)

    def record_temporal(attn, states, **kwargs):
        if attn is attention:
            events.append("temporal")
        return call_attention(attn, states, **kwargs)

    monkeypatch.setattr(host.temporal_ops, kernel, record_temporal)
    output = forward(pixels)
    expected_events = (
        ["temporal"]
        if pattern == "joint_causal_replace"
        else (["temporal", "spatial"] if placement == "before_spatial" else ["spatial", "temporal"])
    )
    assert events == expected_events
    changed = pixels.detach().clone()
    changed[2 * frame_size :] += torch.randn_like(changed[2 * frame_size :]) * 5
    perturbed = forward(changed)
    torch.testing.assert_close(output[:2], perturbed[:2], rtol=0, atol=0)
    output[-1].square().mean().backward()
    assert pixels.grad[:frame_size].abs().sum() > 0
    if sharing == "independent":
        assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0 for parameter in temporal_parameters)
    else:
        assert any(
            parameter.grad is not None and parameter.grad.abs().sum() > 0 for parameter in attention.parameters()
        )


@pytest.mark.parametrize("pattern", ["same_patch", "joint_causal", "joint_causal_replace"])
@pytest.mark.parametrize("sharing", ["independent", "shared"])
def test_disabled_pose_projection_rejects_pose_for_every_pattern(pattern, sharing):
    wrapper, host = _model(pattern, temporal_weight_sharing=sharing, pose_dim=0)
    with pytest.raises(ValueError, match="pose_delta"):
        host._forward_visual_with_temporal(
            wrapper.understander.model.visual,
            torch.randn(8, 24),
            torch.tensor([[2, 2, 2]]),
            pose_delta=torch.zeros(1, 2, 4),
        )


@pytest.mark.parametrize("pattern", ["same_patch", "joint_causal", "joint_causal_replace"])
def test_temporal_axis_defaults_preserve_parameters_and_rng(pattern):
    implicit, host = _model(pattern)
    rng = torch.random.get_rng_state().clone()
    explicit, _ = _model(pattern, temporal_weight_sharing="independent", temporal_placement="after_spatial")
    torch.testing.assert_close(torch.random.get_rng_state(), rng, rtol=0, atol=0)
    assert implicit.state_dict().keys() == explicit.state_dict().keys()
    for name, expected in implicit.state_dict().items():
        torch.testing.assert_close(explicit.state_dict()[name], expected, rtol=0, atol=0)
    assert not host.temporal_config.shares_spatial_parameters
    assert host.temporal_config.temporal_placement == "after_spatial"


@pytest.mark.parametrize(
    "settings",
    [
        {"temporal_attn_mode": "separable"},
        {"temporal_attn_mode": "pi_mem"},
        {"temporal_weight_sharing": "invalid"},
        {"temporal_placement": "invalid"},
    ],
)
def test_temporal_config_rejects_bundled_selectors_and_invalid_axes(settings):
    with pytest.raises(ValueError):
        TemporalVitConfig(**settings)


@pytest.mark.parametrize(
    "backend,pattern",
    [
        ("qwen", "same_patch"),
        ("qwen", "joint_causal"),
        ("qwen", "joint_causal_replace"),
        ("paligemma", "same_patch"),
        ("paligemma", "joint_causal"),
        ("paligemma", "joint_causal_replace"),
    ],
)
def test_shared_attention_preserves_configured_pose_projection_and_its_gradients(backend, pattern):
    if backend == "qwen":
        wrapper, host = _model(pattern)
        model = wrapper.understander
        visual = model.model.visual
        blocks = visual.blocks
    else:
        model, host = _paligemma(pattern)
        visual = model.model.vision_tower
        blocks = visual.vision_model.encoder.layers
    old_projections = {
        index: block.temporal_pose_proj for index, block in enumerate(blocks) if hasattr(block, "temporal_pose_proj")
    }
    host.prepare_video_vit_model(model, dict(host.visual_memory_config, temporal_weight_sharing="shared"))
    assert host.trainable_markers(dict(type="video_vit")) == {"temporal_pose_proj": ".temporal_pose_proj."}
    for index, block in enumerate(blocks):
        assert not hasattr(block, "temporal_attn")
        assert not hasattr(block, host.temporal_config.temporal_norm_attr)
        if index in old_projections:
            assert block.temporal_pose_proj is old_projections[index]
        else:
            assert not hasattr(block, "temporal_pose_proj")
    pose = torch.randn(1, 3, 4)
    if backend == "qwen":
        output, _ = host._forward_visual_with_temporal(
            visual,
            torch.randn(12, 24),
            torch.tensor([[3, 2, 2]]),
            pose_delta=pose,
        )
    else:
        output = host.current_sequence_video_features(model, torch.randn(1, 3, 3, 4, 4), pose_delta=pose)
    output.square().mean().backward()
    assert all(projection.weight.grad is not None for projection in old_projections.values())
    assert any(projection.weight.grad.abs().sum() > 0 for projection in old_projections.values())
    host.prepare_video_vit_model(
        model, dict(host.visual_memory_config, pose_dim=0, temporal_attention_every=len(blocks) + 1)
    )
    assert not any(".temporal_" in name for name in visual.state_dict())
    assert host.trainable_markers(dict(type="video_vit")) == {}


@pytest.mark.parametrize("sharing", ["independent", "shared"])
def test_joint_sequence_attention_honors_cross_frame_bias_schedule(sharing):
    model, host = _paligemma(
        "joint_causal",
        temporal_weight_sharing=sharing,
        pose_dim=0,
        cross_frame_bias_start=-100.0,
        cross_frame_bias_hold_steps=1,
        cross_frame_bias_warmup_steps=1,
    )
    model.eval()
    pixels = torch.randn(1, 3, 3, 4, 4)
    changed = pixels.clone()
    changed[:, :2] += torch.randn_like(changed[:, :2]) * 10
    closed = host.current_sequence_video_features(model, pixels, global_step=0)
    closed_changed = host.current_sequence_video_features(model, changed, global_step=0)
    torch.testing.assert_close(closed, closed_changed, rtol=0, atol=0)
    opened = host.current_sequence_video_features(model, pixels, global_step=2)
    opened_changed = host.current_sequence_video_features(model, changed, global_step=2)
    assert not torch.allclose(opened, opened_changed)


def test_qwen_frame_history_does_not_require_physical_sequence_inputs():
    model, _ = _model()
    model.understander_backend = Qwen3VLBackend()
    model.config.visual_memory["history"] = {
        "num_frames": 6,
        "views": ["front"],
        "sampling": {"mode": "frame_ebbinghaus"},
    }
    assert getattr(model.understander, "visual_memory_state_proj", None) is None
