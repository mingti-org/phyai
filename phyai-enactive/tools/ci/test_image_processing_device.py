"""Pixel oracles and model-device preprocessing contracts.

Set ENACTIVE_TEST_IMAGE_DEVICE=cuda under a GPU allocation to require CUDA;
the GPU mode fails rather than skipping when CUDA is unavailable.
"""

import os
import pickle
import time

import numpy as np
from PIL import Image
import pytest
import torch

from enactive.core.common.image_processing import (
    _device_image_processor,
    call_processor_on_device,
    image_to_chw_uint8,
    process_images_on_device,
    resize_area_image,
    resize_linear_image,
    resize_uint8_image,
    to_image_tensor,
)
from enactive.modeling.models.layerwise.action_flow.runtime import (
    Pi05TrainingFeatureAdapter,
    preprocess_openpi_image,
)


@pytest.fixture(scope="module")
def device():
    requested = torch.device(os.environ.get("ENACTIVE_TEST_IMAGE_DEVICE", "cpu"))
    if requested.type == "cuda":
        assert torch.cuda.is_available(), "CUDA validation requested without an allocated CUDA device"
    return requested


@pytest.mark.parametrize("interpolation", ["bilinear", "bicubic"])
def test_integer_resize_matches_independent_pillow_oracle(device, interpolation):
    rng = np.random.default_rng(315)
    shapes = [
        ((480, 640), (224, 224)),
        ((5, 9), (8, 8)),
        ((1, 1), (13, 17)),
        ((256, 256), (224, 224)),
        ((224, 224), (224, 224)),
        ((720, 1280), (176, 320)),
    ]
    shapes += [(tuple(rng.integers(1, 80, 2)), tuple(rng.integers(1, 80, 2))) for _ in range(20)]
    for source_hw, target_hw in shapes:
        source = rng.integers(0, 256, (*source_hw, 3), dtype=np.uint8)
        expected = np.asarray(
            Image.fromarray(source).resize(target_hw[::-1], getattr(Image.Resampling, interpolation.upper()))
        )
        actual = resize_uint8_image(to_image_tensor(source, device=device), target_hw, interpolation=interpolation)
        assert actual.device.type == device.type and actual.dtype == torch.uint8
        np.testing.assert_array_equal(actual.permute(1, 2, 0).cpu().numpy(), expected)


@pytest.mark.parametrize("shape", [(480, 640), (9, 5), (224, 224), (256, 320)])
def test_openpi_pixels_match_original_pillow_and_numpy_recipe(device, shape):
    rng = np.random.default_rng(19)
    source = rng.integers(0, 256, (*shape, 3), dtype=np.uint8)
    ratio = max(shape[1] / 224, shape[0] / 224)
    width, height = int(shape[1] / ratio), int(shape[0] / ratio)
    reference = Image.fromarray(source).resize((width, height), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (224, 224))
    canvas.paste(reference, ((224 - width) // 2, (224 - height) // 2))
    expected = np.asarray(canvas).astype(np.float32) / np.float32(255) * np.float32(2) - np.float32(1)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        actual = preprocess_openpi_image(source, device=device)
    assert actual.device.type == device.type and actual.dtype == torch.float32
    actual = actual.permute(1, 2, 0).cpu().numpy()
    # CUDA scalar division uses a rounded reciprocal. The final normalization
    # can differ by one FP32 epsilon; the underlying integer pixels must agree.
    np.testing.assert_array_equal(np.rint((actual + 1) * 127.5).astype(np.uint8), np.asarray(canvas))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=np.finfo(np.float32).eps if device.type == "cuda" else 0)


@pytest.mark.parametrize("image_dtype", [np.uint8, np.float32], ids=["uint8", "float32"])
def test_pi05_prompt_collation_preserves_resized_uint8(device, image_dtype):
    image = np.repeat(np.arange(256, dtype=np.uint8).reshape(16, 16, 1), 3, axis=2)
    if image_dtype == np.float32:
        image = image.astype(np.float32) / np.float32(256)
    smaller = image[::2, :]
    stats = {"q01": [-1.0, -1.0], "q99": [1.0, 1.0]}
    adapter = Pi05TrainingFeatureAdapter(
        tokenizer_path=None,
        norm_stats={"state": stats, "action": stats},
        image_token_id=122,
        image_seq_len=4,
        image_size=16,
        prompt_collator_enabled=True,
    )
    feature = {
        "rgb_views": {"base": image, "left_wrist": smaller},
        "instruction": "turn the bolt",
        "state": np.zeros(2, dtype=np.float32),
        "actions": np.zeros((4, 2), dtype=np.float32),
    }
    base, left = (preprocess_openpi_image(pixels, size=16, device=device) for pixels in (image, smaller))
    normalized = torch.stack((base, left, torch.full_like(base, -1.0)))
    expected = ((normalized + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8)
    actual = adapter.prepare_on_device(feature, device=device)["understander_images"][0]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_linear_resize_preserves_cv2_half_pixel_contract(device):
    import cv2

    rng = np.random.default_rng(48)
    for source_hw, target_hw in [((480, 640), (224, 224)), ((9, 5), (31, 17)), ((225, 321), (176, 320))]:
        source = rng.integers(0, 256, (*source_hw, 3), dtype=np.uint8)
        expected = cv2.resize(source, target_hw[::-1], interpolation=cv2.INTER_LINEAR)
        actual = resize_linear_image(to_image_tensor(source, device=device), target_hw).permute(1, 2, 0).cpu().numpy()
        difference = np.abs(actual.astype(np.int16) - expected)
        assert difference.max() <= 1


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64, torch.int16])
def test_legacy_image_quantization_matches_pil_safe_before_resize(device, dtype):
    from enactive.runtime.inference.common.image_utils import to_pil_safe

    raw = torch.linspace(-0.2, 257, 5 * 9 * 3).reshape(5, 9, 3).to(dtype)
    expected = np.asarray(to_pil_safe(raw))
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        actual = image_to_chw_uint8(raw, device=device)
    assert actual.device.type == device.type and actual.dtype == torch.uint8
    np.testing.assert_array_equal(actual.permute(1, 2, 0).cpu().numpy(), expected)


def test_fast_processor_conversion_preserves_serializable_source_configuration():
    from transformers import SiglipImageProcessor

    processor = SiglipImageProcessor(size={"height": 32, "width": 48}, image_mean=[0.1, 0.2, 0.3])
    before = processor.to_json_string()
    fast = _device_image_processor(processor)
    assert processor.to_json_string() == before
    assert fast.size == processor.size and fast.image_mean == processor.image_mean
    assert fast._enactive_source_processor_config == processor.to_dict()
    restored = pickle.loads(pickle.dumps(fast))
    assert restored.to_json_string() == fast.to_json_string()


def test_conversion_does_not_replace_custom_resize_geometry(monkeypatch):
    import transformers

    class CustomProcessor(transformers.SiglipImageProcessor):
        pass

    class CustomProcessorFast(transformers.SiglipImageProcessorFast):
        def resize(self, image, size, **kwargs):
            raise AssertionError("Custom image geometry must not be bypassed")

    monkeypatch.setattr(transformers, "CustomProcessorFast", CustomProcessorFast, raising=False)
    with pytest.raises(TypeError, match="custom resize policy"):
        _device_image_processor(CustomProcessor())
    already_fast = CustomProcessorFast()
    assert _device_image_processor(already_fast) is already_fast


def test_processor_pixel_device_and_dtype(device):
    from transformers import SiglipImageProcessor

    processor = SiglipImageProcessor(size={"height": 32, "width": 32})
    source = np.random.default_rng(4).integers(0, 256, (32, 32, 3), dtype=np.uint8)
    expected = processor(images=[source], return_tensors="pt")["pixel_values"]
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        actual = process_images_on_device(processor, images=[source], device=device, return_tensors="pt")[
            "pixel_values"
        ]
    assert actual.device.type == device.type and actual.dtype == torch.float32
    # HF fast normalization fuses scale/mean; quantify its float32 roundoff.
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=3e-7)


@pytest.mark.parametrize("processor_name", ["SiglipImageProcessor", "Qwen2VLImageProcessor", "Gemma3ImageProcessor"])
def test_converted_processor_preserves_pillow_pixels_and_normalization(device, processor_name):
    import transformers

    processor = getattr(transformers, processor_name)()
    fast = _device_image_processor(processor)
    rng = np.random.default_rng(11)
    for shape in ((256, 320), (480, 640), (225, 225)):
        source = rng.integers(0, 256, (*shape, 3), dtype=np.uint8)
        expected = processor(images=[source], return_tensors="pt")["pixel_values"]
        actual = fast(images=[to_image_tensor(source, device=device)], device=device, return_tensors="pt")[
            "pixel_values"
        ]
        assert actual.device.type == device.type and actual.dtype == expected.dtype
        assert actual.shape == expected.shape
        difference = (actual.cpu() - expected).abs()
        print(f"{processor_name} {shape}: slow/fast max={difference.max():.8f}, mean={difference.mean():.8f}")
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=1e-6)
        expected_pixels = processor(images=[source], do_rescale=False, do_normalize=False, return_tensors="pt")[
            "pixel_values"
        ]
        actual_pixels = fast(
            images=[to_image_tensor(source, device=device)],
            device=device,
            do_rescale=False,
            do_normalize=False,
            return_tensors="pt",
        )["pixel_values"]
        torch.testing.assert_close(actual_pixels.cpu(), expected_pixels, rtol=0, atol=0)


@pytest.mark.parametrize("unit_range", [False, True])
def test_converted_processor_retains_pillow_float_input_quantization(device, unit_range):
    from transformers import SiglipImageProcessor

    processor = SiglipImageProcessor(size={"height": 23, "width": 29})
    source = np.random.default_rng(71).integers(0, 256, (31, 47, 3), dtype=np.uint8).astype(np.float32)
    if unit_range:
        source /= np.float32(255)
    expected = processor(images=[source], do_rescale=False, do_normalize=False, return_tensors="pt")["pixel_values"]
    actual = _device_image_processor(processor)(
        images=[to_image_tensor(source, device=device)],
        device=device,
        do_rescale=False,
        do_normalize=False,
        return_tensors="pt",
    )["pixel_values"]
    assert actual.device.type == device.type
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


def test_generator_area_resize_and_grid_preserve_camera_layout(device):
    import cv2
    from enactive.modeling.models.generator.input_normalizer import _compose_video_grid_oxe_droid

    rng = np.random.default_rng(498)
    for shape, target in [
        ((480, 640), (176, 320)),
        ((720, 1280), (176, 320)),
        ((224, 224), (112, 112)),
        ((5, 9), (7, 3)),
        ((4, 5), (8, 9)),
    ]:
        source = rng.integers(0, 256, (*shape, 3), dtype=np.uint8)
        expected = cv2.resize(source, target[::-1], interpolation=cv2.INTER_AREA)
        actual = resize_area_image(to_image_tensor(source, device=device), target)
        difference = np.abs(actual.permute(1, 2, 0).cpu().numpy().astype(np.int16) - expected)
        assert difference.max() <= 1
    views = {
        key: torch.full((2, 8, 9, 3), value, device=device, dtype=torch.uint8)
        for key, value in [
            ("video.wrist_image_left", 31),
            ("video.exterior_image_1_left", 79),
            ("video.exterior_image_2_left", 131),
        ]
    }
    grid = _compose_video_grid_oxe_droid(views)
    assert grid.device.type == device.type and grid.dtype == torch.uint8
    assert grid.shape == (1, 2, 3, 16, 18)
    assert (grid[..., :8, :] == 31).all() and (grid[..., 8:, :9] == 79).all() and (grid[..., 8:, 9:] == 131).all()


def test_unsupported_gpu_processor_fails_before_execution():
    class Unsupported:
        def __call__(self, **kwargs):
            raise AssertionError("unsupported processor must not execute")

    # No image transfer is required to test capability rejection.
    with pytest.raises(TypeError, match="image_processor"):
        call_processor_on_device(Unsupported(), device="cuda", images=[])


def test_resize_performance_smoke(device):
    source = torch.full((3, 1080, 1920), 123, dtype=torch.uint8, device=device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.monotonic()
    resized = resize_uint8_image(source, (224, 224))
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.monotonic() - started
    assert elapsed < 15, f"One 1080p image took {elapsed:.2f}s"
    assert torch.equal(resized, torch.full_like(resized, 123))
    print(f"integer resize 1080p -> 224 on {device}: {elapsed:.4f}s")
