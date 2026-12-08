"""CI contracts for shared flow-matching state."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from enactive.modeling.models.common.action_encoding import (
    CategorySpecificLinear,
    MultiEmbodimentActionEncoder,
    SinusoidalPositionalEncoding,
)
from enactive.modeling.models.common.flow_matching_config import (
    FLOW_MATCHING_PADDING_MODE_PADDED_DENOISE,
    FLOW_MATCHING_PADDING_MODE_VALID_ONLY,
    FlowmatchingGeneratorConfig,
)
from enactive.modeling.models.common.flow_matching_loss import compute_flow_matching_action_losses
from enactive.modeling.models.common.flow_matching_state import (
    FLOW_TRAINING_BUFFER_NAMES,
    configure_flow_matching_norm_stats,
    get_abs_loss_state,
    initialize_flow_matching_state,
    set_abs_loss_state,
)


class _LossStateModule(nn.Module):
    def __init__(self, *, enabled: bool = True):
        super().__init__()
        self.config = SimpleNamespace(
            action_horizon=2,
            enable_relative_aux_abs_loss=enabled,
        )
        initialize_flow_matching_state(self)


class _NestedLossStateModule(nn.Module):
    def __init__(self, *, enabled: bool = True):
        super().__init__()
        self.flow = _LossStateModule(enabled=enabled)


def _stats() -> dict:
    return {
        "action": {"q01": [-1.0] * 4, "q99": [1.0] * 4},
        "traj": {
            "q01": [[-2.0] * 4, [-3.0] * 4],
            "q99": [[2.0] * 4, [3.0] * 4],
        },
    }


def test_current_checkpoint_round_trips_persistent_loss_state() -> None:
    module = _LossStateModule()
    configure_flow_matching_norm_stats(module, _stats(), component="test")
    set_abs_loss_state(module, 0.25, 7)
    state = module.state_dict()

    restored = _LossStateModule()
    restored.load_state_dict(state, strict=True)

    assert get_abs_loss_state(restored) == (0.25, 7)
    assert set(restored.state_dict()) == set(FLOW_TRAINING_BUFFER_NAMES)
    assert torch.equal(restored.action_min, module.action_min)
    assert torch.equal(restored.traj_max, module.traj_max)


def test_strict_load_rejects_retired_aux_loss_bound_names() -> None:
    module = _NestedLossStateModule()
    state = {
        "flow.action_q01": torch.full((4,), -1.0),
        "flow.action_q99": torch.full((4,), 1.0),
        "flow.traj_q01": torch.full((2, 4), -2.0),
        "flow.traj_q99": torch.full((2, 4), 2.0),
    }

    with pytest.raises(RuntimeError, match="Unexpected key"):
        module.load_state_dict(state, strict=True)


@pytest.mark.parametrize("missing", FLOW_TRAINING_BUFFER_NAMES)
def test_strict_load_requires_every_saved_training_buffer(missing: str) -> None:
    module = _LossStateModule()
    state = module.state_dict()
    del state[missing]

    with pytest.raises(RuntimeError, match=missing):
        module.load_state_dict(state, strict=True)


def test_partial_source_initialization_keeps_constructor_training_state() -> None:
    from tools.openpi.convert_openpi_pi05_to_policy import _is_expected_missing_policy_key

    module = _LossStateModule()
    initial = {name: value.clone() for name, value in module.state_dict().items()}
    incompatible = module.load_state_dict({}, strict=False)

    assert set(incompatible.missing_keys) == set(FLOW_TRAINING_BUFFER_NAMES)
    assert incompatible.unexpected_keys == []
    for name, value in initial.items():
        assert torch.equal(module.state_dict()[name], value)
        assert _is_expected_missing_policy_key(f"generator.flow_model.{name}")
    assert not _is_expected_missing_policy_key("generator.flow_model.action_q01")
    assert not _is_expected_missing_policy_key("generator.flow_model.action_proj.weight")


def test_strict_load_does_not_hide_unrelated_unknown_state() -> None:
    module = _LossStateModule()

    with pytest.raises(RuntimeError, match="Unexpected key"):
        module.load_state_dict({"unrelated": torch.ones(1)}, strict=True)


def test_configure_uses_q_bounds_and_resets_fresh_run_scale() -> None:
    module = _LossStateModule(enabled=True)
    set_abs_loss_state(module, 0.25, 7)

    configure_flow_matching_norm_stats(module, _stats(), component="test")

    assert get_abs_loss_state(module) == (1.0, 0)
    assert module.use_abs_loss is True
    assert set(FLOW_TRAINING_BUFFER_NAMES) == set(module.state_dict())
    assert module.action_min.tolist() == [-1.0] * 4
    assert module.traj_max.tolist() == [[2.0] * 4, [3.0] * 4]


def test_disabled_abs_loss_still_loads_action_bounds_without_trajectory_stats() -> None:
    module = _LossStateModule(enabled=False)

    configure_flow_matching_norm_stats(
        module,
        {"action": {"q01": [-0.5] * 4, "q99": [0.5] * 4}},
        component="test",
    )

    assert module.use_abs_loss is False
    assert module.action_min.tolist() == [-0.5] * 4
    assert module.action_max.tolist() == [0.5] * 4


@pytest.mark.parametrize(
    ("stats", "message"),
    [
        (None, "norm stats are empty"),
        ({"action": {"q01": [-1.0] * 4, "q99": [1.0] * 4}}, "traj.q01"),
        (
            {
                "action": {"q01": [-1.0] * 4, "q99": [1.0] * 4},
                "traj": {"q01": [[-1.0] * 4], "q99": [[1.0] * 4]},
            },
            "shape mismatch",
        ),
    ],
)
def test_enabled_abs_loss_rejects_missing_or_invalid_stats(stats, message: str) -> None:
    module = _LossStateModule(enabled=True)

    with pytest.raises(ValueError, match=message):
        configure_flow_matching_norm_stats(module, stats, component="test")


def test_aux_loss_accepts_cpu_stats_and_uses_circular_yaw_scale() -> None:
    shape = (1, 2, 4)
    losses, _, _ = compute_flow_matching_action_losses(
        pred_velocity=torch.zeros(shape),
        target_velocity=torch.ones(shape),
        action_mask=torch.ones(shape),
        config=SimpleNamespace(
            relative_aux_abs_loss_use_circular_yaw=True,
            relative_aux_abs_loss_apply_above_t_min=False,
        ),
        trajectory_mode="relative",
        use_aux_abs_loss=True,
        noisy_trajectory=torch.zeros(shape),
        clean_actions=torch.zeros(shape),
        t=torch.full((1, 1, 1), 0.75),
        action_min=torch.full((4,), -1.0),
        action_max=torch.full((4,), 1.0),
        traj_min=torch.full((2, 4), -2.0),
        traj_max=torch.full((2, 4), 2.0),
    )

    assert torch.isfinite(losses["loss"])
    assert losses["loss_abs"].dtype == torch.float32


def test_generator_defaults_and_missing_legacy_fields_disable_abs_loss() -> None:
    config = FlowmatchingGeneratorConfig()
    assert config.flow_matching_padding_mode == FLOW_MATCHING_PADDING_MODE_PADDED_DENOISE
    assert config.enable_relative_aux_abs_loss is False
    assert config.relative_aux_abs_loss_apply_above_t_min is False
    assert config.relative_aux_abs_loss_use_timestep_reweight is False
    assert config.relative_aux_abs_loss_use_circular_yaw is False

    module = _LossStateModule(enabled=False)
    module.config = SimpleNamespace()
    configure_flow_matching_norm_stats(
        module,
        {
            "action": {"q01": [-1.0] * 4, "q99": [1.0] * 4},
            "traj": {"min": [-2.0] * 4, "max": [2.0] * 4},
        },
        component="test",
    )

    assert module.use_abs_loss is False
    assert module.action_min.tolist() == [-1.0] * 4
    assert module.action_max.tolist() == [1.0] * 4
    assert torch.count_nonzero(module.traj_min) == 0


def test_flow_matching_padding_mode_rejects_unknown_value() -> None:
    with pytest.raises(ValueError, match="flow_matching_padding_mode"):
        FlowmatchingGeneratorConfig(flow_matching_padding_mode="unknown")


def test_valid_only_flow_matching_uses_per_sample_valid_element_mean() -> None:
    pred_velocity = torch.zeros((3, 1, 4), requires_grad=True)
    target_velocity = torch.tensor(
        [
            [[2.0, 90.0, 90.0, 90.0]],
            [[3.0, 3.0, 90.0, 90.0]],
            [[90.0, 90.0, 90.0, 90.0]],
        ]
    )
    action_mask = torch.tensor(
        [
            [[True, False, False, False]],
            [[True, True, False, False]],
            [[False, False, False, False]],
        ]
    )

    losses, _, _ = compute_flow_matching_action_losses(
        pred_velocity=pred_velocity,
        target_velocity=target_velocity,
        action_mask=action_mask,
        config=SimpleNamespace(flow_matching_padding_mode=FLOW_MATCHING_PADDING_MODE_VALID_ONLY),
        trajectory_mode="absolute",
        use_aux_abs_loss=False,
        noisy_trajectory=torch.zeros_like(pred_velocity),
        clean_actions=torch.zeros_like(pred_velocity),
        t=torch.ones((3, 1, 1)),
    )

    torch.testing.assert_close(losses["loss"], torch.tensor(6.5))
    torch.testing.assert_close(losses["fm_loss_per_sample"], torch.tensor([4.0, 9.0, 0.0]))
    assert losses["loss_rel_pad"].item() == 0.0
    losses["loss"].backward()
    assert torch.count_nonzero(pred_velocity.grad[~action_mask]).item() == 0


def test_default_flow_matching_supervises_padded_action_dimensions() -> None:
    shape = (1, 1, 4)
    action_mask = torch.tensor([[[True, True, False, False]]])
    target_velocity = torch.tensor([[[0.0, 0.0, 2.0, 2.0]]])

    losses, _, _ = compute_flow_matching_action_losses(
        pred_velocity=torch.zeros(shape),
        target_velocity=target_velocity,
        action_mask=action_mask,
        config=SimpleNamespace(),
        trajectory_mode="absolute",
        use_aux_abs_loss=False,
        noisy_trajectory=torch.zeros(shape),
        clean_actions=torch.zeros(shape),
        t=torch.ones((1, 1, 1)),
    )

    assert losses["loss"].item() == 2.0
    assert losses["loss_rel_valid"].item() == 0.0
    assert losses["loss_rel_pad"].item() == 4.0


def test_shared_action_encoding_has_expected_shape() -> None:
    encoded = SinusoidalPositionalEncoding(8)(torch.tensor([[0.0, 1.0]]))
    assert encoded.shape == (1, 2, 8)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_category_linear_keeps_master_parameters_and_routes_category_gradients(dtype) -> None:
    layer = CategorySpecificLinear(3, 2, 4)
    inputs = torch.randn(2, 3, 2, dtype=dtype, requires_grad=True)
    ids = torch.tensor([2, 0])
    output = layer(inputs, ids)
    expected = torch.stack(
        [
            inputs[index] @ layer.W[category].to(dtype) + layer.b[category].to(dtype)
            for index, category in enumerate(ids)
        ]
    )
    torch.testing.assert_close(output, expected)
    output.float().sum().backward()
    assert layer.W.dtype == layer.W.grad.dtype == torch.float32
    assert inputs.grad.dtype == dtype
    assert layer.W.grad[1].count_nonzero() == 0
    assert layer.W.grad[0].count_nonzero() > 0
    assert layer.W.grad[2].count_nonzero() > 0


def test_multi_embodiment_encoder_keeps_checkpoint_keys_and_per_token_time() -> None:
    encoder = MultiEmbodimentActionEncoder(action_dim=3, hidden_size=8, num_embodiments=2)
    assert set(encoder.state_dict()) == {f"W{index}.{part}" for index in (1, 2, 3) for part in ("W", "b")}
    restored = MultiEmbodimentActionEncoder(action_dim=3, hidden_size=8, num_embodiments=2)
    restored.load_state_dict(encoder.state_dict(), strict=True)
    actions = torch.ones(2, 3, 3, dtype=torch.bfloat16)
    ids = torch.tensor([0, 1])
    per_sample = torch.tensor([0, 3])[:, None].expand(-1, 3)
    repeated = encoder(actions, per_sample, ids)
    torch.testing.assert_close(repeated[:, 0], repeated[:, 1], atol=0, rtol=0)
    per_token = torch.tensor([[0, 1, 2], [3, 4, 5]])
    output = encoder(actions, per_token, ids)
    assert not torch.equal(output[:, 0], output[:, 1])
    torch.testing.assert_close(output, restored(actions, per_token, ids), atol=0, rtol=0)
    output.float().sum().backward()
    assert all(parameter.grad is not None for parameter in encoder.parameters())
    with pytest.raises(ValueError, match="timesteps must have shape"):
        encoder(actions, torch.tensor([0, 3]), ids)


def test_rtc_supervision_mask_excludes_clean_prefix_from_all_action_losses() -> None:
    shape = (1, 3, 4)
    pred = torch.zeros(shape)
    pred[:, 0, :] = 100.0
    losses, _, _ = compute_flow_matching_action_losses(
        pred_velocity=pred,
        target_velocity=torch.zeros(shape),
        action_mask=torch.ones(shape),
        config=SimpleNamespace(velocity_smooth_weight=1.0),
        trajectory_mode="absolute",
        use_aux_abs_loss=False,
        noisy_trajectory=torch.zeros(shape),
        clean_actions=torch.zeros(shape),
        t=torch.ones((1, 3, 1)),
        supervision_step_mask=torch.tensor([[False, True, True]]),
    )

    assert losses["loss_rel"].item() == 0.0
    assert losses["loss_vel_smooth"].item() == 0.0


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                os.environ.get("ENACTIVE_RUN_GPU_FSDP_TEST") != "1", reason="Allocated GPU opt-in required"
            ),
        ),
    ],
)
@pytest.mark.parametrize("batch", [1, 3])
def test_dense_mean_matches_direct_objective_and_full_gradient(device, batch):
    torch.manual_seed(901)
    pred = torch.randn(batch, 10, 32, device=device, requires_grad=True)
    target = torch.randn_like(pred)
    mask = torch.zeros_like(pred)
    mask[..., :8] = 1  # Padded denoising still supervises all 32 action dimensions.
    config = SimpleNamespace(flow_matching_loss_reduction="dense_mean")
    actual, _, _ = compute_flow_matching_action_losses(
        pred_velocity=pred,
        target_velocity=target,
        action_mask=mask,
        config=config,
        trajectory_mode="absolute",
        use_aux_abs_loss=False,
        noisy_trajectory=pred.detach(),
        clean_actions=target,
        t=torch.ones(batch, device=device),
        return_loss_per_sample=False,
    )
    expected = (pred - target).square().mean()
    torch.testing.assert_close(actual["loss"], expected, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(actual["loss"], pred)[0], torch.autograd.grad(expected, pred)[0], rtol=0, atol=0
    )


@pytest.mark.parametrize("masked", ["dimension", "step", "sample", "empty"])
def test_dense_mean_rejects_changed_supervision_semantics(masked):
    pred = torch.zeros(2, 3, 4, requires_grad=True)
    mask = torch.ones_like(pred)
    extra = {}
    config = SimpleNamespace(flow_matching_loss_reduction="dense_mean")
    if masked == "dimension":
        config.flow_matching_padding_mode = "valid_only"
        mask[..., -1] = 0
    elif masked == "step":
        extra["supervision_step_mask"] = torch.tensor([[1, 1, 0], [1, 1, 1]])
    elif masked == "sample":
        extra["supervision_sample_mask"] = torch.tensor([1, 0])
    else:
        mask.zero_()
    with pytest.raises(ValueError, match="fully supervised"):
        compute_flow_matching_action_losses(
            pred_velocity=pred,
            target_velocity=pred.detach(),
            action_mask=mask,
            config=config,
            trajectory_mode="absolute",
            use_aux_abs_loss=False,
            noisy_trajectory=pred.detach(),
            clean_actions=pred.detach(),
            t=torch.ones(2),
            **extra,
        )
