"""Image device boundary and integer resampling shared by model input owners.

Decoding may happen in a loader worker. Pixel arithmetic starts only after the
decoded buffer reaches the requested device; this module never chooses a CUDA
device from global process state.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from functools import lru_cache
from importlib.util import find_spec
import inspect
import math
from typing import Any
from weakref import WeakKeyDictionary

import numpy as np
import torch


_DEVICE_PROCESSORS = WeakKeyDictionary()


def move_image_tree_to_device(value: Any, device: torch.device | str) -> Any:
    """Transfer decoded images/videos without casting, resizing or normalizing."""
    if isinstance(value, dict):
        return {key: move_image_tree_to_device(item, device) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        moved = [move_image_tree_to_device(item, device) for item in value]
        if all(before is after for before, after in zip(value, moved, strict=True)):
            return value
        return type(value)(moved)
    if value is None:
        return None
    if not isinstance(value, torch.Tensor):
        array = np.asarray(value)
        if not array.flags.writeable or any(stride < 0 for stride in array.strides):
            array = array.copy()
        if array.dtype == object:
            # Processor mocks and deferred carriers may contain opaque objects;
            # only numeric image arrays belong on a torch device.
            return value
        value = torch.from_numpy(array)
    return value.to(device=device, non_blocking=True)


def to_image_tensor(image: Any, *, device: torch.device | str) -> torch.Tensor:
    """Return one RGB image in CHW layout, preserving its decoded pixel dtype."""
    tensor = move_image_tree_to_device(image, device)
    if not isinstance(tensor, torch.Tensor) or tensor.ndim != 3:
        raise ValueError("An RGB image must be a rank-three tensor or decoded array")
    if tensor.shape[-1] == 3:
        tensor = tensor.permute(2, 0, 1)
    elif tensor.shape[0] != 3:
        raise ValueError(f"An RGB image must have three channels, got {tuple(tensor.shape)}")
    return tensor


def to_image_batch_tensor(images: Any, *, device: torch.device | str) -> torch.Tensor:
    """Return dense RGB images in BCHW layout without changing the decoded dtype."""
    tensor = move_image_tree_to_device(images, device)
    if not isinstance(tensor, torch.Tensor) or tensor.ndim != 4:
        raise ValueError("An RGB image batch must be a rank-four tensor or decoded array")
    if tensor.shape[-1] == 3:
        return tensor.permute(0, 3, 1, 2)
    if tensor.shape[1] != 3:
        raise ValueError(f"An RGB image batch must have three channels, got {tuple(tensor.shape)}")
    return tensor


def image_to_chw_uint8(image: Any, *, device) -> torch.Tensor:
    """Preserve the legacy PIL-safe display/input quantization on the device."""
    image = to_image_tensor(image, device=device)
    if image.is_floating_point():
        image = image.float()
        outside_unit = (image.min() < 0) | (image.max() > 1)
        image = torch.where(outside_unit, image / 255.0, image).clamp(0, 1) * 255.0
    return image.clamp(0, 255).to(torch.uint8)


def resize_linear_image(image: torch.Tensor, size_hw) -> torch.Tensor:
    """OpenCV-style half-pixel linear resize (uint8 rounding may differ by one)."""
    if image.ndim != 3 or image.dtype != torch.uint8:
        raise ValueError("resize_linear_image requires a CHW uint8 tensor")
    with torch.autocast(device_type=image.device.type, enabled=False):
        resized = torch.nn.functional.interpolate(
            image[None].float(),
            size=tuple(size_hw),
            mode="bilinear",
            align_corners=False,
            antialias=False,
        )[0]
    return resized.round().clamp_(0, 255).to(torch.uint8)


@lru_cache(maxsize=128)
def _area_coefficients(source, target):
    scale = source / target
    taps = math.ceil(scale) + 1
    indices, weights = [], []
    for index in range(target):
        start, end = index * scale, (index + 1) * scale
        pixels = list(range(math.floor(start), min(source, math.ceil(end))))
        overlap = [max(0.0, min(end, pixel + 1) - max(start, pixel)) / scale for pixel in pixels]
        indices.append(pixels + [0] * (taps - len(pixels)))
        weights.append(overlap + [0.0] * (taps - len(pixels)))
    return torch.tensor(indices, device="cpu"), torch.tensor(weights, dtype=torch.float32, device="cpu")


def resize_area_image(image: torch.Tensor, size_hw) -> torch.Tensor:
    """OpenCV-style area resize; FP32 uint8 rounding can differ by one level."""
    if image.ndim != 3 or image.dtype != torch.uint8:
        raise ValueError("resize_area_image requires a CHW uint8 tensor")
    height, width = map(int, size_hw)
    if min(height, width) < 1:
        raise ValueError("Image dimensions must be positive")
    enlarging = height > image.shape[-2] or width > image.shape[-1]
    with torch.autocast(device_type=image.device.type, enabled=False):
        result = image.float()
        for axis, target in ((2, width), (1, height)):
            if result.shape[axis] == target:
                continue
            source = result.movedim(axis, -1)
            if enlarging:
                # OpenCV uses its two-tap area coordinate rule when either
                # axis enlarges (including mixed shrinking/enlarging cases).
                scale = result.shape[axis] / target
                positions = torch.arange(target, device=result.device, dtype=torch.float64)
                base = (positions * scale).floor().long()
                fraction = (positions + 1) - (base + 1) / scale
                fraction = torch.where(fraction <= 0, 0.0, fraction - fraction.floor()).float()
                maximum = result.shape[axis] - 1
                result = (
                    source[..., base.clamp(max=maximum)] * (1 - fraction)
                    + source[..., (base + 1).clamp(max=maximum)] * fraction
                ).movedim(-1, axis)
                continue
            indices, weights = _area_coefficients(result.shape[axis], target)
            indices, weights = indices.to(result.device), weights.to(result.device)
            chunk_size = max(1, min(target, 4_000_000 // (math.prod(source.shape[:-1]) * weights.shape[1])))
            result = torch.cat(
                [
                    (source[..., indices[start : start + chunk_size]] * weights[start : start + chunk_size]).sum(-1)
                    for start in range(0, target, chunk_size)
                ],
                dim=-1,
            ).movedim(-1, axis)
    return result.round().clamp_(0, 255).to(torch.uint8).contiguous()


@lru_cache(maxsize=256)
def _resample_coefficients(source: int, target: int, interpolation: str):
    # Pillow's separable uint8 resampler uses 22-bit coefficients, rounding and
    # saturation after each axis. Only shape metadata is calculated on CPU.
    scale = source / target
    filter_scale = max(scale, 1.0)
    support = filter_scale * (2 if interpolation == "bicubic" else 1)
    taps = math.ceil(support) * 2 + 1
    indices, coefficients = [], []
    for index in range(target):
        center = (index + 0.5) * scale
        start = max(0, int(center - support + 0.5))
        end = min(source, int(center + support + 0.5))
        weights = []
        for source_index in range(start, end):
            distance = abs((source_index - center + 0.5) / filter_scale)
            if interpolation == "bilinear":
                weight = max(0.0, 1.0 - distance)
            elif distance < 1:
                weight = ((1.5 * distance - 2.5) * distance) * distance + 1
            elif distance < 2:
                weight = (((distance - 5) * distance + 8) * distance - 4) * -0.5
            else:
                weight = 0.0
            weights.append(weight)
        total = sum(weights)
        fixed = [int(weight / total * (1 << 22) + (0.5 if weight >= 0 else -0.5)) for weight in weights]
        indices.append(list(range(start, end)) + [0] * (taps - len(fixed)))
        coefficients.append(fixed + [0] * (taps - len(fixed)))
    return torch.tensor(indices, dtype=torch.long, device="cpu"), torch.tensor(
        coefficients, dtype=torch.int64, device="cpu"
    )


@lru_cache(maxsize=64)
def _cuda_resample_coefficients(
    source: int, target: int, interpolation: str, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Upload immutable coefficients before making them available to other streams."""
    indices, weights = _resample_coefficients(source, target, interpolation)
    return indices.to(device), weights.to(device)


@lru_cache(maxsize=16)
def _cuda_bilinear_axis_resizer(device: torch.device):
    if torch.version.cuda is None or torch.cuda.get_device_capability(device)[0] < 8 or find_spec("triton") is None:
        return None
    from enactive.core.common._image_resize_triton import resize_bilinear_axis

    return resize_bilinear_axis


def _fits_bilinear_kernel(image: torch.Tensor, height: int, width: int) -> bool:
    """Bound the tap count and keep all input and output offsets in signed int32."""
    channels, source_height, source_width = image.shape
    return (
        0 < image.numel() < 2**30
        and channels * max(source_height, height) * width < 2**30
        and source_height <= 8 * height
        and source_width <= 8 * width
        and sum((size - 1) * stride for size, stride in zip(image.shape, image.stride(), strict=True)) < 2**31
    )


def resize_uint8_image(image: torch.Tensor, size_hw, *, interpolation: str = "bilinear") -> torch.Tensor:
    """Pillow-compatible bilinear/bicubic uint8 resize on the image's device.

    Integer accumulation avoids autocast and TF32 dependence. Chunking bounds
    the temporary gather for large source images (including aggressive shrink).
    Supported CHW CUDA bilinear inputs fuse the gather and integer arithmetic per axis.
    """
    if image.ndim < 3 or image.dtype != torch.uint8:
        raise ValueError("resize_uint8_image requires a [..., C, H, W] uint8 tensor")
    if interpolation not in {"bilinear", "bicubic"}:
        raise ValueError(f"Unsupported integer image interpolation: {interpolation!r}")
    height, width = map(int, size_hw)
    if min(height, width, *image.shape[-2:]) < 1:
        raise ValueError("Image dimensions must be positive")
    if image.shape[-2:] == (height, width):
        return image.contiguous()
    resize_axis = None
    if (
        image.is_cuda
        and image.ndim == 3
        and interpolation == "bilinear"
        and not torch.compiler.is_compiling()
        and _fits_bilinear_kernel(image, height, width)
    ):
        resize_axis = _cuda_bilinear_axis_resizer(image.device)
    result = image
    for axis, target in ((-1, width), (-2, height)):
        if result.shape[axis] == target:
            continue
        source_size = result.shape[axis]
        if result.is_cuda:
            indices, weights = _cuda_resample_coefficients(source_size, target, interpolation, result.device)
            stream = torch.cuda.current_stream(result.device)
            indices.record_stream(stream)
            weights.record_stream(stream)
        else:
            indices, weights = _resample_coefficients(source_size, target, interpolation)
            indices, weights = indices.to(result.device), weights.to(result.device)
        if resize_axis is not None:
            result = resize_axis(result, indices, weights, axis=axis)
            continue
        source = result.movedim(axis, -1)
        leading = math.prod(source.shape[:-1])
        chunk_size = max(1, min(target, 4_000_000 // (leading * weights.shape[1])))
        chunks = []
        for start in range(0, target, chunk_size):
            stop = start + chunk_size
            gathered = source[..., indices[start:stop]].to(torch.int64)
            summed = (gathered * weights[start:stop]).sum(-1) + (1 << 21)
            chunks.append((summed >> 22).clamp_(0, 255).to(torch.uint8))
        result = torch.cat(chunks, dim=-1).movedim(-1, axis)
    return result.contiguous()


def resize_with_pad(image: torch.Tensor, size_hw) -> torch.Tensor:
    height, width = map(int, size_hw)
    source_h, source_w = image.shape[-2:]
    if (source_h, source_w) == (height, width):
        return image
    ratio = max(source_w / width, source_h / height)
    resized_w, resized_h = int(source_w / ratio), int(source_h / ratio)
    if min(resized_h, resized_w) < 1:
        raise ValueError("Image aspect ratio is too extreme for the configured padded resize")
    resized = resize_uint8_image(image, (resized_h, resized_w))
    result = image.new_zeros((*image.shape[:-2], height, width))
    top, left = (height - resized_h) // 2, (width - resized_w) // 2
    result[..., top : top + resized_h, left : left + resized_w] = resized
    return result


class _PillowResizeMixin:
    """Retain a slow processor's pixel resampler while using its tensor pipeline."""

    def resize(self, image: torch.Tensor, size, interpolation=None, antialias=True, **kwargs) -> torch.Tensor:
        from transformers.image_transforms import get_resize_output_image_size, get_size_with_aspect_ratio
        from transformers.image_utils import ChannelDimension, get_image_size_for_max_height_width

        # Keep the processor's own size policy (including smart resize and
        # pan-and-scan). Only the final pixel resampling implementation changes.
        if size.shortest_edge and size.longest_edge:
            target = get_size_with_aspect_ratio(image.shape[-2:], size.shortest_edge, size.longest_edge)
        elif size.shortest_edge:
            target = get_resize_output_image_size(
                image, size=size.shortest_edge, default_to_square=False, input_data_format=ChannelDimension.FIRST
            )
        elif size.max_height and size.max_width:
            target = get_image_size_for_max_height_width(image.shape[-2:], size.max_height, size.max_width)
        elif size.height and size.width:
            target = (size.height, size.width)
        else:
            raise ValueError(f"Unsupported image resize size: {size}")
        mode = interpolation.value if interpolation is not None else "bilinear"
        if mode not in {"bilinear", "bicubic"}:
            raise ValueError(f"Checkpoint-preserving GPU resize does not support {mode!r}")
        if not antialias:
            raise ValueError("Pillow checkpoint resizing requires antialias=True")

        # Slow processors resize through PIL, including quantization of float
        # inputs. Preserve that contract instead of silently switching floats
        # to torchvision's unquantized interpolation.
        if image.dtype != torch.uint8 and image.ndim > 3:
            frames = image.reshape(-1, *image.shape[-3:])
            resized = torch.stack([self.resize(frame, size, interpolation, antialias) for frame in frames])
            return resized.reshape(*image.shape[:-3], *resized.shape[-3:])
        unit_range = False
        if image.dtype != torch.uint8:
            integer = image.to(torch.int64)
            integral = torch.isclose(image.double(), integer.double(), rtol=1e-5, atol=1e-8).all()
            if integral:
                if not ((image >= 0) & (image <= 255)).all():
                    raise ValueError("Pillow image conversion requires integer pixels in [0, 255]")
            elif ((image >= 0) & (image <= 1)).all():
                unit_range = True
                image = (image.double() * 255).float()
            else:
                raise ValueError("Pillow image conversion requires fractional pixels in [0, 1]")
            image = image.to(torch.uint8)
        resized = resize_uint8_image(image, target, interpolation=mode)
        return (resized.double() * (1 / 255)).float() if unit_range else resized

    def __reduce__(self):
        return _restore_pillow_processor, (type(self).__bases__[1], self.to_dict())


@lru_cache(maxsize=None)
def _pillow_processor_class(fast_class):
    # Keep this adapter on the converted instance, never patch a Transformers
    # class or an already-fast checkpoint's selected interpolation semantics.
    return type(fast_class.__name__, (_PillowResizeMixin, fast_class), {})


def _restore_pillow_processor(fast_class, config):
    return _pillow_processor_class(fast_class).from_dict(config)


def _device_image_processor(processor):
    """Select an explicit tensor implementation, preserving saved configuration."""
    from transformers.image_processing_utils_fast import BaseImageProcessorFast

    if isinstance(processor, BaseImageProcessorFast):
        return processor
    cached = _DEVICE_PROCESSORS.get(processor)
    if cached is not None and cached._enactive_source_processor_config == processor.to_dict():
        return cached
    import transformers

    fast_class = getattr(transformers, type(processor).__name__ + "Fast", None)
    if fast_class is None or not hasattr(processor, "to_dict"):
        raise TypeError(
            f"{type(processor).__name__} has no supported GPU image processor; "
            "provide a tensor/fast image processor with the checkpoint's preprocessing configuration"
        )
    if fast_class.resize is not BaseImageProcessorFast.resize:
        raise TypeError(
            f"{type(processor).__name__} uses a custom resize policy; "
            "its input owner must provide a checkpoint-preserving GPU implementation"
        )
    original = processor.to_dict()
    converted = _pillow_processor_class(fast_class).from_dict(original)
    actual = converted.to_dict()
    # Metadata identifies the implementation; every shared preprocessing option
    # must retain its checkpoint value. The receipt makes conversion inspectable.
    ignored = {"image_processor_type", "_processor_class"}
    mismatches = {
        key: (value, actual.get(key, "<missing>"))
        for key, value in original.items()
        if key not in ignored and (key not in actual or value != actual[key])
    }
    if mismatches:
        raise ValueError(f"Fast image processor changed checkpoint preprocessing options: {mismatches}")
    converted._enactive_source_processor_config = copy.deepcopy(original)
    _DEVICE_PROCESSORS[processor] = converted
    return converted


def _check_pixel_device(result, device):
    expected = torch.device(device)

    def check(key, value):
        if isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                check(f"{key}[{index}]", item)
        elif isinstance(value, torch.Tensor):
            if value.device.type != expected.type or (
                expected.index is not None and value.device.index != expected.index
            ):
                raise RuntimeError(f"Image processor returned {key} on {value.device}, expected {expected}")
        elif expected.type != "cpu":
            raise RuntimeError(
                f"Image processor returned host {type(value).__name__} for {key}, expected a {expected} tensor"
            )

    if not isinstance(result, Mapping):
        return result
    for key, value in result.items():
        if key.startswith("pixel_values"):
            check(key, value)
    return result


def process_images_on_device(processor, *, images, device, **kwargs):
    """Process decoded images on an explicitly selected model device."""
    device = torch.device(device)
    images = move_image_tree_to_device(images, device)
    if device.type == "cpu":
        # CPU is an explicitly requested execution target, including CPU tests.
        return _check_pixel_device(processor(images=images, **kwargs), device)
    processor = _device_image_processor(processor)
    return _check_pixel_device(processor(images=images, device=device, **kwargs), device)


def call_processor_on_device(processor, *, device, **kwargs):
    """Run composite text/image/video processing without a hidden CPU image path."""
    device = torch.device(device)
    kwargs = dict(kwargs)
    for name in ("images", "videos"):
        if kwargs.get(name) is not None:
            kwargs[name] = move_image_tree_to_device(kwargs[name], device)
    if device.type != "cpu":
        processor = copy.copy(processor)
        if kwargs.get("images") is not None:
            if getattr(processor, "image_processor", None) is None:
                raise TypeError("GPU image processing requires an explicit image_processor capability")
            processor.image_processor = _device_image_processor(processor.image_processor)
            kwargs["images_kwargs"] = {**kwargs.get("images_kwargs", {}), "device": device}
        if kwargs.get("videos") is not None:
            video_processor = getattr(processor, "video_processor", None)
            if video_processor is None:
                # Qwen2-VL shares its tensor image processor for videos.
                if getattr(processor, "image_processor", None) is None:
                    raise TypeError("GPU video processing requires a tensor image/video processor")
                processor.image_processor = _device_image_processor(processor.image_processor)
            else:
                from transformers.video_processing_utils import BaseVideoProcessor

                if not isinstance(video_processor, BaseVideoProcessor):
                    raise TypeError(f"Unsupported GPU video processor: {type(video_processor).__name__}")
            kwargs["videos_kwargs"] = {**kwargs.get("videos_kwargs", {}), "device": device}
    return _check_pixel_device(processor(**kwargs), device)


def call_prompt_builder_on_device(builder, *, device, **kwargs):
    """Propagate the device through model-owned raw-text serialization hooks."""
    parameters = inspect.signature(builder).parameters
    if "device" in parameters or any(item.kind == inspect.Parameter.VAR_KEYWORD for item in parameters.values()):
        if torch.device(device).type != "cpu" and kwargs.get("batch_images") is not None:
            kwargs["batch_images"] = move_image_tree_to_device(kwargs["batch_images"], device)
        return _check_pixel_device(builder(device=device, **kwargs), device)
    if torch.device(device).type != "cpu":
        raise TypeError("The prompt-input builder must accept device for GPU image preprocessing")
    return builder(**kwargs)
