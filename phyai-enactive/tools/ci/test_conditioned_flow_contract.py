"""Exercise explicit flow randomness through the conditioned action cores."""

import pytest
import torch
from transformers import BatchFeature

from enactive.runtime.inference.common.action_noise import _supports_explicit_initial_noise
from enactive.modeling.models.common.flow_matching_config import FlowmatchingGeneratorConfig
from enactive.modeling.models.conditioned.cross_attention_generator import CrossAttentionFlowMatchingGenerator
from enactive.modeling.models.conditioned.cross_attention_dit import CrossAttentionDiT, SelfAttentionTransformer
from enactive.modeling.models.conditioned.joint_attention_dit import JointAttentionFlowMatchingGenerator
from enactive.modeling.models.conditioned.generator_config import ConditionedGeneratorConfig
from enactive.modeling.models.conditioned.generator_model import ConditionedGenerator, _resolve_action_core_strategy
from enactive.modeling.models.conditioned.model import ConditionedModel


@pytest.mark.parametrize("core,field", [
    (CrossAttentionDiT, "compute_dtype"),
    (CrossAttentionDiT, "num_embeds_ada_norm"),
    (SelfAttentionTransformer, "compute_dtype"),
    (SelfAttentionTransformer, "num_embeds_ada_norm"),
    (SelfAttentionTransformer, "output_dim"),
    (SelfAttentionTransformer, "interleave_self_attention"),
])
def test_attention_cores_reject_inert_configuration(core, field) -> None:
    with pytest.raises(TypeError, match=field):
        core(**{field: None})


@pytest.mark.parametrize("field", ["diffusion_model_cfg", "vl_self_attention_cfg"])
@pytest.mark.parametrize("value", [[], "invalid", 1])
def test_attention_configuration_cannot_fall_back_from_invalid_types(field, value) -> None:
    with pytest.raises(TypeError, match=field):
        FlowmatchingGeneratorConfig(**{field: value})


def _generator(
    expand_batch: int | None = None, *, action_core: str = "cross_attention_dit"
) -> ConditionedGenerator:
    config = FlowmatchingGeneratorConfig(
        action_dim=4, action_horizon=3, max_state_dim=4, max_num_embodiments=2,
        hidden_size=8, input_embedding_dim=8, und_embedding_dim=8,
        joint_hidden_dim=16, joint_num_blocks=2, joint_num_attention_heads=2,
        joint_attention_head_dim=8, joint_time_dim=8,
        num_inference_timesteps=2, use_vlln=False, expand_batch=expand_batch,
        diffusion_model_cfg=dict(
            num_attention_heads=2, attention_head_dim=4, output_dim=8,
            num_layers=1, cross_attention_dim=8, dropout=0.0,
        ),
    )
    generator = object.__new__(ConditionedGenerator)
    torch.nn.Module.__init__(generator)
    generator._action_core_strategy = _resolve_action_core_strategy(action_core)
    generator.flow_model = (
        CrossAttentionFlowMatchingGenerator(config) if action_core == "cross_attention_dit"
        else JointAttentionFlowMatchingGenerator(config)
    )
    generator._encode_vision_tokens = lambda images: images
    return generator.eval()


def _inputs() -> dict:
    return dict(
        condition=BatchFeature({"nav_embeddings": torch.ones(2, 2, 8)}),
        images=torch.zeros(2, 2, 8),
        action_input=BatchFeature(dict(
            state=torch.ones(2, 1, 4), action=torch.ones(2, 3, 4),
            action_mask=torch.ones(2, 3, 4), embodiment_id=torch.tensor([0, 1]),
        )),
    )


@pytest.mark.parametrize("expand_batch", [None, 2])
def test_explicit_training_randomness_controls_interpolation_and_gradients(expand_batch) -> None:
    torch.manual_seed(1)
    generator = _generator(expand_batch)
    inputs = _inputs()
    noise = torch.full((2, 3, 4), 3.0)
    sigmas = torch.tensor([0.25, 0.75])
    captured = []
    handle = generator.flow_model.action_encoder.register_forward_pre_hook(
        lambda _module, args: captured.append(args)
    )
    rng_before = torch.get_rng_state()
    output = generator(**inputs, noise=noise, sigmas=sigmas)
    assert torch.equal(torch.get_rng_state(), rng_before)
    handle.remove()
    expected = (1 - sigmas[:, None, None]) * inputs["action_input"].action + sigmas[:, None, None] * noise
    expected_times = (sigmas * 1000).long()[:, None].expand(-1, 3)
    repeats = expand_batch or 1
    torch.testing.assert_close(captured[0][0], expected.repeat(repeats, 1, 1))
    torch.testing.assert_close(captured[0][1], expected_times.repeat(repeats, 1))
    assert inputs["action_input"].action.shape == (2, 3, 4)
    output.loss.backward()
    gradient = generator.flow_model.action_encoder.W1.W.grad
    assert gradient is not None and torch.isfinite(gradient).all() and gradient.abs().sum() > 0


@pytest.mark.parametrize("action_core", ["cross_attention_dit", "joint_attention_dit"])
def test_stable_inference_noise_controls_actions_without_consuming_rng(action_core) -> None:
    generator = _generator(action_core=action_core)
    assert _supports_explicit_initial_noise(object.__new__(ConditionedModel))
    noise = torch.randn(2, 3, 4)
    original_noise = noise.clone()
    rng_before = torch.get_rng_state()
    first = generator.get_action(**_inputs(), initial_noise=noise).action_pred
    assert torch.equal(torch.get_rng_state(), rng_before)
    torch.manual_seed(999)
    repeated = generator.get_action(**_inputs(), initial_noise=noise).action_pred
    changed = generator.get_action(**_inputs(), initial_noise=noise + 1).action_pred
    torch.testing.assert_close(first, repeated, atol=0, rtol=0)
    assert not torch.allclose(first, changed)
    torch.testing.assert_close(noise, original_noise, atol=0, rtol=0)


@pytest.mark.parametrize("parameter,value", [
    ("noise", torch.zeros(1, 3, 4)),
    ("sigmas", torch.zeros(2, 1)),
])
@pytest.mark.parametrize("action_core", ["cross_attention_dit", "joint_attention_dit"])
def test_explicit_training_noise_rejects_broadcast_shapes(parameter, value, action_core) -> None:
    with pytest.raises(ValueError, match=f"{parameter} must have shape"):
        _generator(action_core=action_core)(**_inputs(), **{parameter: value})


@pytest.mark.parametrize("action_core", ["cross_attention_dit", "joint_attention_dit"])
def test_explicit_inference_noise_rejects_broadcast_shapes(action_core) -> None:
    with pytest.raises(ValueError, match="initial_noise must have shape"):
        _generator(action_core=action_core).get_action(**_inputs(), initial_noise=torch.zeros(1, 3, 4))


def test_cross_core_keeps_unsupported_prefix_requests_explicit() -> None:
    generator = _generator()
    with pytest.raises(ValueError, match="does not support RTC prefix training"):
        generator(**_inputs(), rtc_prefix_seeds=torch.tensor([1, 2]))
    with pytest.raises(ValueError, match="action-prefix conditioning is not supported"):
        generator.get_action(**_inputs(), action_prefix=torch.zeros(2, 1, 4), action_prefix_length=1)


def test_joint_guidance_is_neutral_and_rejects_ineffective_overrides(tmp_path) -> None:
    generator = _generator(action_core="joint_attention_dit")
    assert generator.flow_model.config.cfg_scale == 1.0
    noise = torch.randn(2, 3, 4)
    expected = generator.get_action(**_inputs(), initial_noise=noise).action_pred
    actual = generator.get_action(**_inputs(), initial_noise=noise, cfg_scale=1).action_pred
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    with pytest.raises(ValueError, match="does not support classifier-free guidance"):
        generator.get_action(**_inputs(), initial_noise=noise, cfg_scale=9)
    config = ConditionedGeneratorConfig(action_core="joint_attention_dit")
    assert config.generator_cfg.cfg_scale == 1.0
    config.save_pretrained(tmp_path)
    restored = ConditionedGeneratorConfig.from_pretrained(tmp_path)
    assert restored.generator_cfg.cfg_scale == 1.0
    for value in (0, 2, 9):
        with pytest.raises(ValueError, match="does not support classifier-free guidance"):
            ConditionedGeneratorConfig(action_core="joint_attention_dit", generator_cfg={"cfg_scale": value})
        with pytest.raises(ValueError, match="does not support classifier-free guidance"):
            JointAttentionFlowMatchingGenerator(FlowmatchingGeneratorConfig(cfg_scale=value))
    assert ConditionedGeneratorConfig().generator_cfg.cfg_scale == 2.0


def test_joint_generator_checkpoint_preserves_neutral_guidance_and_actions(tmp_path) -> None:
    config = ConditionedGeneratorConfig(
        action_core="joint_attention_dit",
        generator_cfg=_generator(action_core="joint_attention_dit").flow_model.config,
    )
    original = ConditionedGenerator(config).eval()
    noise = torch.randn(2, 3, 4)
    expected = original.get_action(**_inputs(), initial_noise=noise).action_pred
    original.save_pretrained(tmp_path)
    restored = ConditionedGenerator.from_pretrained(tmp_path).eval()
    assert restored.config.generator_cfg.cfg_scale == 1.0
    assert restored.flow_model.config.cfg_scale == 1.0
    assert original.state_dict().keys() == restored.state_dict().keys()
    for name, value in original.state_dict().items():
        torch.testing.assert_close(value, restored.state_dict()[name], rtol=0, atol=0)
    torch.testing.assert_close(
        restored.get_action(**_inputs(), initial_noise=noise).action_pred, expected, rtol=0, atol=0,
    )
