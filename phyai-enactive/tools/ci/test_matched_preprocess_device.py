"""The matched worker preprocesses observations on its model's device."""

from types import SimpleNamespace

import pytest
import torch

from enactive.modeling.models.layerwise.action_flow.runtime import adapt_openpi_pi05_batch
from enactive.training.rl.policies.sft_matched import EnactiveSFTPolicy


class InputModel(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1, device=device, dtype=torch.bfloat16))
        self.understander = SimpleNamespace(
            config=SimpleNamespace(image_token_id=99, text_config=SimpleNamespace(num_image_tokens=4))
        )
        self.understander_backend = SimpleNamespace(uses_pi_reference_numerics=True)

    def adapt_model_inputs(self, inputs, *, training, image_training_augmentation=None):
        return adapt_openpi_pi05_batch(
            self, inputs, training=training, image_training_augmentation=image_training_augmentation
        )


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA allocation required")
        ),
    ],
)
@pytest.mark.parametrize("container", ["observation", "mapping"])
def test_native_preprocessing_runs_after_transfer_without_changing_precision(monkeypatch, device, container):
    pytest.importorskip("rlinf")
    from rlinf.models.embodiment.openpi_rlinf.modules import model as native

    # Non-square images exercise native resize and its deterministic training
    # crop; the wrist and masked camera exercise all three image slots.
    images = {key: torch.linspace(-1, 1, 2 * 31 * 47 * 3).reshape(2, 31, 47, 3) for key in native.IMAGE_KEYS}
    masks = {key: torch.tensor([True, index < 2]) for index, key in enumerate(images)}
    state = torch.arange(64, dtype=torch.float32).reshape(2, 32)
    tokens = torch.tensor([[1, 2, 0], [3, 0, 0]])
    token_mask = tokens != 0
    observation = native.Observation(
        images=images, image_masks=masks, state=state, tokenized_prompt=tokens, tokenized_prompt_mask=token_mask
    )
    original = {key: value.clone() for key, value in images.items()}
    expected = native.preprocess_observation(
        native.Observation(
            images={key: value.to(device) for key, value in images.items()},
            image_masks={key: value.to(device) for key, value in masks.items()},
            state=state.to(device),
            tokenized_prompt=tokens.to(device),
            tokenized_prompt_mask=token_mask.to(device),
        ),
        train=True,
    )
    preprocess = native.preprocess_observation
    seen = []

    def checked_preprocess(obs, **kwargs):
        assert all(value.device.type == device for value in obs.images.values())
        assert all(value.dtype == torch.float32 for value in obs.images.values())
        assert obs.state.device.type == device
        seen.append(True)
        return preprocess(obs, **kwargs)

    monkeypatch.setattr(native, "preprocess_observation", checked_preprocess)
    monkeypatch.setenv("ENACTIVE_MATCHED_NATIVE_PREPROCESS", "1")
    policy = EnactiveSFTPolicy(InputModel(device), image_training_augmentation="none")
    if container == "mapping":
        observation = observation.to_dict()
    actual = policy.prepare_batch((observation, torch.ones(2, 10, 32)))
    pixels = torch.stack([expected.images[key].permute(0, 3, 1, 2) for key in images], dim=1)
    torch.testing.assert_close(actual["pixel_values"], pixels.flatten(0, 1), rtol=0, atol=0)
    assert actual["pixel_values"].dtype == torch.float32
    assert actual["action_input"]["action"].dtype == torch.float32
    assert actual["input_ids"].dtype == torch.long
    assert actual["attention_mask"].dtype == torch.bool
    assert seen == [True]
    for key in images:
        torch.testing.assert_close(images[key], original[key], rtol=0, atol=0)
