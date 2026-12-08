"""Replayable RL images retain history semantics and preprocess on the model device."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn
from transformers import BatchFeature, SiglipImageProcessorFast

from enactive.core.common.image_processing import (
    call_processor_on_device,
    image_to_chw_uint8,
    resize_uint8_image,
    to_image_tensor,
)
from enactive.runtime.inference.navigation.history import HistoryBuffer
from enactive.runtime.inference.common.image_utils import to_pil_safe


def _rollout_boundary():
    # CPU CI does not install the optional RLinf scheduler. Execute the real
    # image/history owner without importing unrelated distributed worker code.
    path = Path("enactive/training/rl/policies/enactive.py")
    names = {
        "RolloutProcessor",
        "_pack_processor_samples",
        "_prune_assignment_histories",
        "_state_xyzyaw_numpy",
        "_decoded_history_image",
    }
    nodes = [
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names
    ]
    assert {node.name for node in nodes} == names
    namespace = dict(
        Any=Any,
        np=np,
        torch=torch,
        nn=nn,
        BatchFeature=BatchFeature,
        HistoryBuffer=HistoryBuffer,
        call_processor_on_device=call_processor_on_device,
        image_to_chw_uint8=image_to_chw_uint8,
        resize_uint8_image=resize_uint8_image,
        to_image_tensor=to_image_tensor,
    )
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


@pytest.mark.parametrize("layout", ["hwc", "chw"])
@pytest.mark.parametrize("dtype", ["uint8", "float32", "float16"])
def test_rollout_decoded_history_keeps_legacy_rgb_quantization(dtype, layout):
    original = np.random.default_rng(8).integers(0, 256, (13, 17, 3), dtype=np.uint8)
    source = torch.from_numpy(original)
    if dtype != "uint8":
        source = source.to(getattr(torch, dtype)) / 255
    if layout == "chw":
        source = source.permute(2, 0, 1)
    expected = np.asarray(to_pil_safe(source).convert("RGB"))
    before = source.clone()
    actual = _rollout_boundary()["_decoded_history_image"](source, device=torch.device("cpu"))
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == np.uint8 and actual.shape == original.shape
    torch.testing.assert_close(source, before, rtol=0, atol=0)


def test_history_frames_preserve_pillow_pixels_and_selected_order():
    cls = _rollout_boundary()["RolloutProcessor"]
    owner = cls.__new__(cls)
    owner.model = nn.Linear(1, 1)
    owner.understander_image_height, owner.understander_image_width = 7, 5
    frames = [np.random.default_rng(seed).integers(0, 256, (13, 17, 3), np.uint8) for seed in (5, 9)]
    history = SimpleNamespace(get_understander_input=lambda: [frames[1], frames[0], frames[1]])
    result = owner._history_frames(history, fallback=frames[0])
    for actual, source in zip(result, [frames[1], frames[0], frames[1]], strict=True):
        expected = np.asarray(Image.fromarray(source).resize((5, 7), Image.Resampling.BILINEAR))
        assert actual.shape == (3, 7, 5) and actual.dtype == torch.uint8
        np.testing.assert_array_equal(actual.permute(1, 2, 0).numpy(), expected)
    empty = SimpleNamespace(get_understander_input=lambda: [])
    torch.testing.assert_close(owner._history_frames(empty, fallback=frames[1])[0], result[0])


class _CompositeProcessor:
    def __init__(self, device):
        self.expected_device = torch.device(device)
        self.image_processor = SiglipImageProcessorFast(
            do_resize=False,
            do_rescale=True,
            rescale_factor=1 / 255,
            do_normalize=True,
            image_mean=[0.5] * 3,
            image_std=[0.5] * 3,
        )
        self.tokenizer = SimpleNamespace(pad_token_id=0)
        self.seen_devices = []

    def __call__(self, *, text, images=None, videos=None, **kwargs):
        frames = (images or videos)[0]
        assert {frame.device for frame in frames} == {self.expected_device}
        assert all(frame.dtype == torch.uint8 for frame in frames)
        self.seen_devices.extend(frame.device for frame in frames)
        pixels = self.image_processor(images=frames, return_tensors="pt")["pixel_values"]
        assert pixels.device == self.expected_device
        return BatchFeature(
            {
                "input_ids": torch.tensor([[4, 7]]),
                "attention_mask": torch.ones((1, 2), dtype=torch.long),
                "pixel_values_videos" if videos else "pixel_values": pixels,
            }
        )


def _processor_fixture(device, *, video_memory):
    cls = _rollout_boundary()["RolloutProcessor"]
    owner = cls.__new__(cls)
    owner.model = nn.Linear(1, 1).to(device)
    # An unindexed 'cuda' request resolves to the current rank's concrete CUDA
    # device. Keep strict index checks against that device, not the alias.
    model_device = next(owner.model.parameters()).device
    owner.model.config = SimpleNamespace(
        visual_memory={"type": "video_vit" if video_memory else "native"},
        geometry_memory={"enabled": True, "vlm_current_image_only": False},
    )
    owner.processor = _CompositeProcessor(model_device)
    owner.prompt_module = SimpleNamespace()
    owner.context_devices = []

    def build_single(*, default_builder, **context):
        owner.context_devices.append(context["device"])
        assert context["device"] == model_device
        assert {frame.device for frame in context["batch_images"][0]} == {model_device}
        return default_builder()

    owner.prompt_adapter = SimpleNamespace(
        processor_add_special_tokens=False,
        render_sample=lambda **kwargs: SimpleNamespace(
            prompt_text=kwargs["instruction"],
            videos=None,
            images=kwargs["frames"][-1:] if kwargs["current_image_only"] else kwargs["frames"],
        ),
        build_single_inference_inputs=build_single,
    )
    owner.normalizer = SimpleNamespace(normalize_action_input=lambda value: value)
    owner._histories, owner._length_logger = {}, None
    owner.history_buffer_len, owner.history_action_key_horizon = 8, 8
    owner.max_history_frames = 2
    owner.history_sampling = {"mode": "frame_ebbinghaus", "k": 0}
    owner.understander_image_height, owner.understander_image_width = 7, 5
    owner.embodiment_id, owner.encoder_seq_length, owner.pad_token_id = 3, 8, 0
    owner.use_history_action_tokens = False
    return owner


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="Real CUDA rollout preprocessing is exercised by GPU validation"
            ),
        ),
    ],
)
@pytest.mark.parametrize("video_memory", [False, True])
def test_prepare_runs_pixels_on_model_device_without_cpu_resize_and_keeps_history(
    monkeypatch,
    device,
    video_memory,
):
    from enactive.core.prompt import markers
    import cv2

    owner = _processor_fixture(device, video_memory=video_memory)
    model_device = next(owner.model.parameters()).device
    first, second = [np.random.default_rng(seed).integers(0, 256, (13, 17, 3), np.uint8) for seed in (4, 6)]
    expected = torch.stack(
        [
            torch.from_numpy(np.array(Image.fromarray(frame).resize((5, 7), Image.Resampling.BILINEAR))).permute(
                2, 0, 1
            )
            for frame in (first, second)
        ]
    )
    monkeypatch.setattr(markers, "geometry_token_spans_from_inputs", lambda *a, **k: None)

    def unexpected_cpu_resize(*args, **kwargs):
        raise AssertionError("RL prepare must not resize images through CPU PIL/OpenCV")

    monkeypatch.setattr(Image.Image, "resize", unexpected_cpu_resize)
    monkeypatch.setattr(cv2, "resize", unexpected_cpu_resize)
    owner.prepare(
        {
            "main_images": np.stack([second, first]),
            "states": np.zeros((2, 4), np.float32),
            "task_descriptions": ["old assignment", "keep assignment"],
            "assignment_ids": ["old", "keep"],
        }
    )
    packed, action = owner.prepare(
        {
            "main_images": second[None],
            "states": np.array([[1, 0, 0, 0]], np.float32),
            "task_descriptions": ["keep assignment"],
            "assignment_ids": ["keep"],
        }
    )
    assert set(owner._histories) == {"keep"}
    history = owner._histories["keep"]
    assert [frame.shape for frame in history.understander_raw_frames] == [(13, 17, 3)] * 2
    np.testing.assert_array_equal(history.understander_raw_frames[0], first)
    np.testing.assert_array_equal(history.understander_raw_frames[1], second)
    torch.testing.assert_close(packed["geometry_memory_pixel_values"][0].cpu(), expected, rtol=0, atol=0)
    assert packed["geometry_memory_pixel_values"].device == model_device
    assert packed["pixel_values"].device == model_device
    reference = (expected.float() / 255 - 0.5) / 0.5
    torch.testing.assert_close(packed["pixel_values"][0].cpu(), reference[-1:] if video_memory else reference)
    if video_memory:
        torch.testing.assert_close(packed["visual_memory_pixel_values_videos"][0].cpu(), reference)
        assert packed["visual_memory_pixel_values_videos"].device == model_device
    assert packed["input_ids"].shape == (1, 8)
    torch.testing.assert_close(packed["input_ids"], torch.tensor([[0, 0, 0, 0, 0, 0, 4, 7]]))
    assert action["state"].shape == (1, 1, 64) and action["state"][0, 0, 0] == 1
    assert action["embodiment_id"].tolist() == [3]
    assert set(owner.context_devices) == {model_device}
    assert set(owner.processor.seen_devices) == {model_device}
