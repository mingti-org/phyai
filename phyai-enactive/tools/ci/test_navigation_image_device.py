"""Raw navigation/VQA images keep their layout until policy-rank preparation."""

import json
from io import BytesIO
import logging
import os
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
import pytest
import torch

from enactive.core.common.decoded_images import DecodedImageSequence
from enactive.data.vqa import build_vqa_data
from enactive.runtime.inference.navigation.history import HistoryBuffer
from enactive.runtime.inference.navigation.inputs import NavigationHistoryAppend, materialize_sim_inputs


@pytest.fixture(scope="module")
def device():
    requested = torch.device(os.environ.get("ENACTIVE_TEST_IMAGE_DEVICE", "cpu"))
    if requested.type == "cuda":
        assert torch.cuda.is_available(), "CUDA validation requested without an allocated CUDA device"
    return requested


def test_embedded_image_decode_preserves_all_legacy_uint8_values():
    from enactive.data.trajectory.embedded_lerobot import _decode_image

    original = np.repeat(np.arange(256, dtype=np.uint8).reshape(16, 16, 1), 3, axis=-1)
    encoded = BytesIO()
    Image.fromarray(original).save(encoded, format="PNG")
    actual = _decode_image({"bytes": encoded.getvalue()})
    # Independent historical LeRobot /255 then LiberoInputs *255 oracle.
    chw_float = original.transpose(2, 0, 1).astype(np.float32) / np.float32(255)
    legacy = (np.float32(255) * chw_float).astype(np.uint8).transpose(1, 2, 0)
    np.testing.assert_array_equal(actual, legacy)
    assert actual.dtype == np.uint8 and actual.flags.c_contiguous


@pytest.mark.parametrize("history_hw", [(224, 224), (36, 48)])
def test_navigation_materializes_raw_history_on_policy_device(device, monkeypatch, history_hw):
    rng = np.random.default_rng(2026)
    originals = [rng.integers(0, 256, (height, 47, 3), dtype=np.uint8) for height in (31, 39)]
    history = HistoryBuffer(max_len=3, height=history_hw[0], width=history_hw[1], understander_memory_size=2)
    generator_reference = np.stack(
        [cv2.resize(frame, history_hw[::-1], interpolation=cv2.INTER_LINEAR) for frame in [originals[0], *originals]]
    )
    generator_reference = torch.from_numpy(generator_reference).permute(0, 3, 1, 2)
    if history_hw != (224, 224):
        generator_reference = torch.nn.functional.interpolate(
            generator_reference,
            (224, 224),
            mode="bilinear",
            align_corners=False,
        )

    def no_cpu_resize(*args, **kwargs):
        raise AssertionError("History update must retain original pixels without CPU resize")

    monkeypatch.setattr(cv2, "resize", no_cpu_resize)
    for index, frame in enumerate(originals):
        history.update(frame, [index, 0, 0, 0], instruction="move forward")
    assert [frame.shape for frame in history.buffer] == [frame.shape for frame in originals]
    selected = history.get_understander_input()
    expected_understander = [
        np.asarray(Image.fromarray(frame).resize((23, 17), Image.Resampling.BILINEAR)) for frame in selected
    ]
    cfg = SimpleNamespace(
        action_state_source="episode_relative",
        embodiment_id=0,
        understander_image_height=17,
        understander_image_width=23,
        visual_history_ablation_mode="none",
    )
    appended = NavigationHistoryAppend(originals[-1], "move forward", {}, {})
    actual = materialize_sim_inputs(
        appended,
        history=history,
        cfg=cfg,
        device=device,
        dtype=torch.float32,
        uses_generator_images=True,
        selected_understander_sampling={"mode": "frame_ebbinghaus"},
        logger=logging.getLogger(__name__),
    )
    assert actual.generator_images.device.type == device.type
    assert actual.generator_images.shape == (1, 3, 3, 224, 224)
    # Keep the old two-stage sampling order for a custom history resolution.
    # Each uint8 interpolation can differ by one rounding level. Two legacy
    # stages accumulate at most two; the default single stage stays within one.
    tolerance = 1 if history_hw == (224, 224) else 2
    assert (actual.generator_images.cpu()[0] - generator_reference.float()).abs().max() <= tolerance
    for frame, expected in zip(actual.image_frames, expected_understander, strict=True):
        assert frame.device.type == device.type and frame.dtype == torch.uint8
        np.testing.assert_array_equal(frame.permute(1, 2, 0).cpu().numpy(), expected)
    assert actual.action_input["state"].dtype == torch.float64
    torch.testing.assert_close(
        actual.action_input["state"][0, 0, :4].cpu(), torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    )


def test_vqa_variable_images_resize_after_decode_without_changing_padding(tmp_path, device, monkeypatch):
    rng = np.random.default_rng(91)
    originals = [rng.integers(0, 256, (height, width, 3), dtype=np.uint8) for height, width in [(9, 13), (19, 7)]]
    for index, frame in enumerate(originals):
        Image.fromarray(frame).save(tmp_path / f"{index}.png")
    manifest = tmp_path / "samples.jsonl"
    manifest.write_text(json.dumps({"images": ["0.png", "1.png"], "question": "Which views?", "answer": "Two."}) + "\n")
    expected = [
        np.asarray(Image.fromarray(frame).resize((11, 8), Image.Resampling.BICUBIC))
        for frame in [originals[0], *originals]
    ]

    def no_worker_resize(*args, **kwargs):
        raise AssertionError("VQA reader must decode without resizing")

    monkeypatch.setattr(Image.Image, "resize", no_worker_resize)
    result = build_vqa_data(
        config={
            "understander_image_resolution": [8, 11],
            "vqa": {
                "image_roots": [str(tmp_path)],
                "index_cache_dir": str(tmp_path / "cache"),
                "max_images": 3,
            },
            "datasets": [{"adapter": "vqa_jsonl", "path": str(manifest)}],
        },
        data_args=SimpleNamespace(understander_memory_size=3, memory_size=3),
        training_args=SimpleNamespace(seed=7),
        is_main_process=False,
    )
    sample = result.train_dataset[0]
    images = sample["understander_images"]
    assert isinstance(images, DecodedImageSequence)
    assert [tuple(frame.shape) for frame in images.frames] == [(3, 9, 13), (3, 9, 13), (3, 19, 7)]
    assert all(frame.dtype == torch.uint8 and frame.device.type == "cpu" for frame in images.frames)
    actual = images.materialize(device=device)
    assert actual.device.type == device.type and actual.dtype == torch.float32
    np.testing.assert_array_equal(actual[0].permute(0, 2, 3, 1).cpu().numpy(), np.stack(expected))
    assert sample["vqa_prompt_image_count"] == 2
    assert sample["lm_only"] and "action_input" not in sample
