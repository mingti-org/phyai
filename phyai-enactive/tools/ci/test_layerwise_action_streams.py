"""CI contracts for Cosmos3 action streams."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from enactive.modeling.models.layerwise.video_action_flow.runtime import (
    _ACTION_STREAMS,
    _action_stream_flow_loss,
    _action_stream_forward_kwargs,
    _action_stream_timesteps,
)


def _packed_streams() -> dict:
    packed = {}
    for index, spec in enumerate(_ACTION_STREAMS, start=1):
        packed[f"{spec.name}_tokens"] = [torch.zeros(2, index)]
        packed[f"{spec.name}_token_shapes"] = [(2, 1, index)]
        packed[f"{spec.name}_sequence_indexes"] = torch.arange(2)
        packed[f"{spec.name}_mse_loss_indexes"] = torch.arange(2)
        packed[f"{spec.name}_noisy_frame_indexes"] = [torch.tensor([0, 1])]
        packed[f"num_noisy_{spec.name}_tokens"] = 2
    return packed


def test_action_stream_forward_contract_is_generated_from_one_spec_table() -> None:
    packed = _packed_streams()
    model = SimpleNamespace(domain_id=3)
    timesteps = _action_stream_timesteps(
        packed,
        0.5,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    kwargs = _action_stream_forward_kwargs(
        model,
        packed,
        device=torch.device("cpu"),
        timesteps=timesteps,
        domain_enabled={"action": True, "mobility_action": True, "manipulation_action": True},
    )

    for spec in _ACTION_STREAMS:
        assert kwargs[f"{spec.name}_tokens"] is packed[f"{spec.name}_tokens"]
        assert kwargs[f"{spec.name}_timesteps"].shape == (2,)
        if spec.domain_aware:
            assert kwargs[f"{spec.name}_domain_ids"][0].item() == 3


def test_action_stream_overrides_disable_all_metadata_for_absent_streams() -> None:
    packed = _packed_streams()
    model = SimpleNamespace(domain_id=0)
    latent = torch.ones(2, 3)
    kwargs = _action_stream_forward_kwargs(
        model,
        packed,
        device=torch.device("cpu"),
        timesteps=_action_stream_timesteps(
            packed,
            1.0,
            device=torch.device("cpu"),
            dtype=torch.float32,
            enabled={"latent_action"},
        ),
        token_overrides={"latent_action": latent},
    )

    assert kwargs["latent_action_tokens"][0] is latent
    assert kwargs["action_tokens"] is None
    assert kwargs["action_token_shapes"] is None
    assert kwargs["action_domain_ids"] is None


def test_action_stream_masked_loss_matches_previous_per_stream_formula() -> None:
    packed = _packed_streams()
    action_spec = _ACTION_STREAMS[0]
    prediction = [torch.tensor([[2.0, 4.0, 99.0], [6.0, 8.0, 99.0]])]
    target = torch.zeros(2, 3)
    mask = torch.tensor([[1.0, 0.0, 1.0], [1.0, 1.0, 1.0]])

    loss = _action_stream_flow_loss(
        prediction,
        target,
        packed,
        action_spec,
        mask=mask,
        raw_action_dim=2,
    )

    assert torch.isclose(loss, torch.tensor((4.0 + 36.0 + 64.0) / 3.0))


@pytest.mark.parametrize("value", [
    {"world_action": {}}, {"action_streams": {}}, {"action_factorization": True},
    {"latent_action": True}, {"action_factorization": {"streams": {}}},
    {"latent_action": {"dream_forcing": {"enabled": False}}},
    {"latent_action": {"source": "unimplemented"}},
])
def test_action_mechanisms_reject_retired_or_unimplemented_config(value):
    from enactive.modeling.models.layerwise.video_action_flow.config import VideoActionFlowConfig
    from enactive.core.config.validation import validate_config_bundle

    with pytest.raises(ValueError):
        VideoActionFlowConfig(**value)
    report = validate_config_bundle(model_config={"model": {
        "model_type": "layerwise", "generator_core": "video_action_flow", **value,
    }})
    assert any(issue.code in {"model.structure", "model.action_config", "model.composition"} for issue in report.errors)


def test_training_mechanism_override_preserves_other_checkpoint_mechanism():
    from enactive.modeling.models.layerwise.video_action_flow.config import VideoActionFlowConfig
    from enactive.modeling.models.layerwise.video_action_flow.model import VideoActionFlowCore
    from enactive.training.sft.args import ModelArguments

    config = VideoActionFlowConfig(
        action_dim=5, latent_action={"enabled": True, "dim": 3},
        action_factorization={"enabled": True, "mobility_dim": 2, "manipulation_dim": 3},
    )
    model = SimpleNamespace(config=config, action_dim=5, generator=SimpleNamespace(
        latent_action_enabled=True, latent_action_dim=3, action_factorization_enabled=True,
        mobility_action_dim=2, manipulation_action_dim=3,
    ))
    VideoActionFlowCore.apply_training_overrides(model, ModelArguments(latent_action='{"enabled": false}'))
    assert not config.latent_action["enabled"]
    assert config.action_factorization == {"enabled": True, "mobility_dim": 2, "manipulation_dim": 3}
    restored = VideoActionFlowConfig.from_dict(config.to_dict())
    assert restored.action_factorization == config.action_factorization
    assert not hasattr(restored, "world_action") and not hasattr(restored, "action_streams")


def test_factorized_runtime_uses_declared_canonical_dimensions():
    from enactive.modeling.models.layerwise.video_action_flow.config import VideoActionFlowConfig
    from enactive.modeling.models.layerwise.video_action_flow.runtime import _split_factorized_actions, _action_dims

    model = SimpleNamespace(config=VideoActionFlowConfig(
        action_dim=5, latent_action={"enabled": True, "dim": 7},
        action_factorization={"enabled": True, "mobility_dim": 2, "manipulation_dim": 3},
    ))
    actions = torch.arange(10).reshape(1, 2, 5)
    mobility, manipulation = _split_factorized_actions(actions, model)
    assert _action_dims(model) == (7, 2, 3)
    torch.testing.assert_close(torch.cat((mobility, manipulation), dim=-1), actions)
    torch.testing.assert_close(mobility, actions[..., :2])
