"""Boundary checks for matched simulator features and stochastic training draws."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import BatchFeature

from enactive.modeling.models.layerwise.action_flow.flow_matching_generator import LayerwiseFlowMatchingGenerator
from enactive.modeling.models.layerwise.action_flow.representation import extract_rl_observation_batch
from enactive.modeling.models.layerwise.action_flow.runtime import augment_openpi_pi05_images


def test_process_rng_draws_use_device_gaussian_then_cpu_beta_without_sample_seeds():
    flow = SimpleNamespace(
        config=SimpleNamespace(
            flow_randomness="process_rng",
            noise_beta_alpha=1.5,
            noise_beta_beta=1.0,
        )
    )
    torch.manual_seed(139)
    expected_noise = torch.randn(8, 10, 32)
    expected_time = torch.distributions.Beta(torch.tensor(1.5), torch.tensor(1.0)).sample((8,)) * 0.999 + 0.001
    expected_rng = torch.get_rng_state()
    torch.manual_seed(139)
    noise = LayerwiseFlowMatchingGenerator.sample_noise(flow, None, shape=(8, 10, 32), device=torch.device("cpu"))
    time = LayerwiseFlowMatchingGenerator.sample_time(flow, None, batch_size=8, device="cpu", dtype=torch.float32)
    assert torch.equal(noise, expected_noise) and torch.equal(time, expected_time)
    assert torch.equal(torch.get_rng_state(), expected_rng)


def test_fixed_crop_has_no_random_draws_and_preserves_wrist_views():
    pixels = torch.linspace(-1, 1, 2 * 3 * 3 * 24 * 24).reshape(2, 3, 3, 24, 24)
    before = torch.get_rng_state()
    result = augment_openpi_pi05_images(pixels, mode="fixed_crop").reshape_as(pixels)
    assert torch.equal(before, torch.get_rng_state())
    torch.testing.assert_close(result[:, 1:], pixels[:, 1:], rtol=0, atol=1e-7)
    assert not torch.allclose(result[:, 0], pixels[:, 0])
    with pytest.raises(ValueError, match="augmentation"):
        augment_openpi_pi05_images(pixels, mode="unknown")


def test_batched_rl_features_execute_once_and_return_normalized_proprio():
    class FeatureModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(()))
            self.rlt_module, self.rlt_actor = object(), None
            self.config = SimpleNamespace(policy_input=None)
            self.stream_capabilities = SimpleNamespace(supports_stateful_policy=False)
            self.calls = 0

        def build_policy_inputs(self, *, instruction, rgb_views, proprio_state, device):
            return {
                "input_ids": torch.ones(1, 5, dtype=torch.long),
                "pixel_values": torch.as_tensor(rgb_views["base"])[None],
                "action_input": BatchFeature({"state": torch.as_tensor(proprio_state / 2)[None]}),
            }

        def infer_policy(self, inputs):
            self.calls += 1
            state = inputs["action_input"]["state"]
            return {"action_pred_full": state[:, None, :8].expand(-1, 10, -1), "z_rl": state[:, :2]}

        def decode_policy_actions(self, output, *, proprio_state):
            return output["action_pred_full"][0].numpy() * 3

    model = FeatureModel()
    state = np.arange(27, dtype=np.float32).reshape(3, 9)
    output = extract_rl_observation_batch(
        model, instructions=["insert"] * 3, rgb_views={"base": np.zeros((3, 4, 4, 3))}, proprio_state=state
    )
    assert model.calls == 1
    torch.testing.assert_close(output["proprio"], torch.from_numpy(state / 2))
    torch.testing.assert_close(output["ref_chunk"][:, 0], torch.from_numpy(state[:, :8] * 1.5))
    assert output["ref_chunk"].shape == (3, 10, 8)
