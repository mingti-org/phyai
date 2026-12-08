"""Evaluation keeps model frames on device and reproduces planner geometry."""

import os
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from enactive.evaluation.open_loop.batch import prepare_batch_samples
from enactive.evaluation.open_loop.input_building import build_default_prompts
from enactive.runtime.inference.navigation.high_policy.mrr.lingbot_map import LingBotMapBackend


@pytest.fixture
def device():
    result = torch.device(os.environ.get("ENACTIVE_TEST_IMAGE_DEVICE", "cpu"))
    if result.type == "cuda":
        assert torch.cuda.is_available(), "CUDA validation requires a GPU allocation"
    return result


def test_lingbot_device_crop_matches_original_pillow_geometry(device):
    backend = LingBotMapBackend.__new__(LingBotMapBackend)
    backend.image_size, backend.patch_size = 64, 16
    rng = np.random.default_rng(123)
    frames = [rng.integers(0, 256, (h, w, 3), dtype=np.uint8) for h, w in ((49, 81), (95, 51), (53, 57))]
    expected = []
    for frame in frames:
        h, w = frame.shape[:2]
        new_h = round(h * 64 / w / 16) * 16
        resized = np.asarray(Image.fromarray(frame).resize((64, new_h), Image.Resampling.BICUBIC)).copy()
        value = torch.from_numpy(resized).permute(2, 0, 1).float() / 255
        if new_h > 64:
            value = value[:, (new_h - 64) // 2 : (new_h - 64) // 2 + 64]
        expected.append(value)
    max_h = max(value.shape[1] for value in expected)
    expected = torch.stack(
        [
            torch.nn.functional.pad(
                value, (0, 0, (max_h - value.shape[1]) // 2, (max_h - value.shape[1] + 1) // 2), value=1.0
            )
            for value in expected
        ]
    )
    actual = backend._preprocess_frames(frames, device=device)
    assert actual.device == device if device.index is not None else actual.device.type == device.type
    assert actual.dtype == torch.float32
    # Pixel geometry remains exact; CUDA's scalar reciprocal differs from CPU
    # division by at most one ULP in the [0, 1] normalization interval.
    torch.testing.assert_close((actual.cpu() * 255).round(), (expected * 255).round(), rtol=0, atol=0)
    torch.testing.assert_close(
        actual.cpu(), expected, rtol=0, atol=np.finfo(np.float32).eps / 2 if device.type == "cuda" else 0
    )


def test_open_loop_model_frames_do_not_roundtrip_through_plot_images(monkeypatch, device):
    pixels = (torch.arange(2 * 2 * 3 * 7 * 9, device=device) % 256).reshape(2, 2, 3, 7, 9).float()
    batch = {
        "understander_images": pixels,
        "generator_images": pixels[:, :1],
        "instruction": ["left", "right"],
        "action_input": {"state": torch.zeros(2, 1, 4)},
    }
    samples = prepare_batch_samples(batch, 2, 2)
    # Discard plotting copies entirely: inference must retain the device pixels.
    samples.pil_videos = [[None], [None]]

    class Adapter:
        allow_summary = False
        processor_add_special_tokens = False

        def render_sample(self, *, instruction, frames, **kwargs):
            assert len(frames) == 2 and all(frame.device.type == device.type for frame in frames)
            return SimpleNamespace(full_text=instruction, user_text=instruction, images=frames, videos=[])

    observed = []

    def process(processor, *, images, device, **kwargs):
        observed.extend(images)
        return {"input_ids": torch.ones(2, 1, dtype=torch.long, device=device)}

    monkeypatch.setattr("enactive.evaluation.open_loop.input_building.call_processor_on_device", process)
    rt = SimpleNamespace(
        model=SimpleNamespace(config=SimpleNamespace()),
        processor=object(),
        prompt_adapter=Adapter(),
        state_input_mode="gen",
        context_sub_mode=None,
        device=device,
    )
    build_default_prompts(rt, SimpleNamespace(), batch, samples, 2, 2)
    for row in range(2):
        for frame in range(2):
            torch.testing.assert_close(observed[row][frame].permute(2, 0, 1), pixels[row, frame].to(torch.uint8))
