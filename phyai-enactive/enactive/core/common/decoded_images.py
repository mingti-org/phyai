"""Data-only image sequences with an explicit deferred resize contract."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torchvision.transforms.v2 import functional as VF
from torchvision.transforms import InterpolationMode

from enactive.core.common.image_processing import resize_linear_image, resize_uint8_image


@dataclass(frozen=True, eq=False)
class DecodedImageSequence:
    """Original CHW uint8 frames; target layout is [1,T,C,H,W].

    Decoding/EXIF orientation belong to the reader. Resize and conversion to
    floating pixels happen only when the model rank materializes this carrier.
    """

    frames: tuple[torch.Tensor, ...]
    size_hw: tuple[int, int]
    interpolation: str

    def __eq__(self, other: object) -> bool:
        """Compare decoded carriers without applying tensor truthiness."""
        if not isinstance(other, DecodedImageSequence):
            return NotImplemented
        return (
            self.size_hw == other.size_hw
            and self.interpolation == other.interpolation
            and len(self.frames) == len(other.frames)
            and all(torch.equal(actual, expected) for actual, expected in zip(self.frames, other.frames))
        )

    def tolist(self) -> list[list]:
        """Expose decoded frames through the legacy list serialization shape."""
        return [frame.tolist() for frame in self.frames]

    def materialize(self, *, device: torch.device) -> torch.Tensor:
        frames = [
            resize_uint8_image(
                frame.to(device=device, non_blocking=True), self.size_hw, interpolation=self.interpolation
            )
            for frame in self.frames
        ]
        return torch.stack(frames).unsqueeze(0).float()


@dataclass(frozen=True, eq=False)
class DeferredImageTensor:
    """Picklable image operations, with no processor or callable in a worker.

    Readers retain decoded pixels. Workers sample augmentation parameters and
    manipulate shapes only; ``materialize`` performs every pixel operation on
    the explicit model device. Operation names distinguish torchvision float
    arithmetic from the legacy OpenCV uint8 path and Pillow frame resizing.
    """

    operation: str
    inputs: tuple[DeferredImageTensor, ...]
    parameters: tuple[Any, ...]
    shape: tuple[int, ...]
    dtype: torch.dtype
    pixels: torch.Tensor | np.ndarray | None = None

    @classmethod
    def from_value(cls, value: Any) -> DeferredImageTensor:
        if isinstance(value, cls):
            return value
        if not isinstance(value, (torch.Tensor, np.ndarray)):
            raise TypeError(f"Expected decoded image tensor/array, got {type(value).__name__}")
        dtype = (
            value.dtype if isinstance(value, torch.Tensor) else torch.from_numpy(np.empty((), dtype=value.dtype)).dtype
        )
        return cls("pixels", (), (), tuple(value.shape), dtype, value)

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def __len__(self) -> int:
        return self.shape[0]

    def _then(
        self,
        operation: str,
        parameters: tuple[Any, ...] = (),
        *,
        shape: tuple[int, ...] | None = None,
        dtype: torch.dtype | None = None,
    ) -> DeferredImageTensor:
        return type(self)(
            operation,
            (self,),
            parameters,
            self.shape if shape is None else tuple(shape),
            self.dtype if dtype is None else dtype,
        )

    def __getitem__(self, index: Any) -> DeferredImageTensor:
        # A meta tensor computes shape only, including list/tuple frame indices.
        shape = tuple(torch.empty(self.shape, device="meta")[index].shape)
        return self._then("slice", (index,), shape=shape)

    def permute(self, *dims: int) -> DeferredImageTensor:
        return self._then("permute", tuple(dims), shape=tuple(self.shape[d] for d in dims))

    def unsqueeze(self, dim: int) -> DeferredImageTensor:
        dim %= self.ndim + 1
        return self._then("unsqueeze", (dim,), shape=self.shape[:dim] + (1,) + self.shape[dim:])

    def squeeze(self, dim: int) -> DeferredImageTensor:
        dim %= self.ndim
        if self.shape[dim] != 1:
            return self
        return self._then("squeeze", (dim,), shape=self.shape[:dim] + self.shape[dim + 1 :])

    def float(self) -> DeferredImageTensor:
        return self if self.dtype == torch.float32 else self._then("float", dtype=torch.float32)

    def clone(self) -> DeferredImageTensor:
        # Nodes are immutable and no materializer operation mutates its inputs.
        return self

    def zeros_like(self) -> DeferredImageTensor:
        return self._then("zeros")

    @classmethod
    def concatenate(cls, values: list[Any], dim: int = 0) -> DeferredImageTensor:
        nodes = tuple(cls.from_value(value) for value in values)
        if not nodes:
            raise ValueError("Cannot concatenate an empty image sequence")
        dim %= nodes[0].ndim
        shape = list(nodes[0].shape)
        for node in nodes[1:]:
            if (
                node.dtype != nodes[0].dtype
                or any(a != b for i, (a, b) in enumerate(zip(shape, node.shape)) if i != dim)
                or node.ndim != len(shape)
            ):
                raise ValueError("Deferred image concatenation requires equal non-concatenated shapes/dtypes")
            shape[dim] += node.shape[dim]
        return cls("concat", nodes, (dim,), tuple(shape), nodes[0].dtype)

    def unit_float(self) -> DeferredImageTensor:
        """Convert uint8 pixels to float32 [0,1], without changing layout."""
        return self._then("unit_float", dtype=torch.float32)

    def uint8_from_unit(self, *, round_if_unit: bool = False) -> DeferredImageTensor:
        """Keep the two historical quantization contracts explicit."""
        return self._then("uint8_from_unit", (round_if_unit,), dtype=torch.uint8)

    def torchvision_resize(self, size: tuple[int, int], interpolation: str, antialias: bool) -> DeferredImageTensor:
        return self._then(
            "torchvision_resize", (tuple(size), interpolation, antialias), shape=self.shape[:-2] + tuple(size)
        )

    def torchvision_crop(self, *, top: int, left: int, height: int, width: int) -> DeferredImageTensor:
        return self._then("torchvision_crop", (top, left, height, width), shape=self.shape[:-2] + (height, width))

    def torchvision_center_crop(self, size: tuple[int, int]) -> DeferredImageTensor:
        return self._then("torchvision_center_crop", (tuple(size),), shape=self.shape[:-2] + tuple(size))

    def torchvision_color_jitter(self, params: dict[str, Any]) -> DeferredImageTensor:
        order = tuple(int(index) for index in params["fn_idx"])
        factors = tuple(params[name + "_factor"] for name in ("brightness", "contrast", "saturation", "hue"))
        return self._then("torchvision_color_jitter", (order, factors))

    def linear_resize_hwc(self, size: tuple[int, int]) -> DeferredImageTensor:
        if self.ndim != 4 or self.shape[-1] != 3 or self.dtype != torch.uint8:
            raise ValueError("Legacy linear resize requires THWC uint8 images")
        if self.shape[1:3] == tuple(size):
            return self
        return self._then("linear_resize_hwc", (tuple(size),), shape=(self.shape[0], *size, self.shape[-1]))

    def legacy_color_jitter_hwc(
        self,
        brightness: float,
        contrast: float,
        saturation: float,
        hue: float = 0.0,
    ) -> DeferredImageTensor:
        if self.ndim != 4 or self.shape[-1] != 3 or self.dtype != torch.uint8:
            raise ValueError("Legacy color jitter requires THWC uint8 images")
        # Hue is sampled and retained for RNG/receipt parity. The historical
        # OpenCV path intentionally omitted hue arithmetic.
        return self._then("legacy_color_jitter_hwc", (brightness, contrast, saturation, hue))

    def materialize(self, *, device: torch.device | str, _cache: dict[int, torch.Tensor] | None = None) -> torch.Tensor:
        cache = {} if _cache is None else _cache
        if id(self) in cache:
            return cache[id(self)]
        target = torch.device(device)
        if self.operation == "pixels":
            pixels = self.pixels
            if isinstance(pixels, np.ndarray):
                # Negative strides cannot be exposed by torch.from_numpy; copying
                # decoded bytes is allowed here and performs no pixel arithmetic.
                pixels = torch.from_numpy(np.ascontiguousarray(pixels))
            result = pixels.to(device=target, non_blocking=True)
        else:
            values = [node.materialize(device=target, _cache=cache) for node in self.inputs]
            x = values[0]
            p = self.parameters
            match self.operation:
                case "slice":
                    result = x[p[0]]
                case "permute":
                    result = x.permute(*p)
                case "unsqueeze":
                    result = x.unsqueeze(p[0])
                case "squeeze":
                    result = x.squeeze(p[0])
                case "float":
                    result = x.float()
                case "zeros":
                    result = torch.zeros_like(x)
                case "concat":
                    result = torch.cat(values, dim=p[0])
                case "unit_float":
                    result = x.float() / 255.0
                case "uint8_from_unit":
                    if p[0]:
                        x = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
                        if x.is_floating_point():
                            if x.numel():
                                unit_range = (x.amax() <= 1) & (x.amin() >= 0)
                                x = torch.where(unit_range, (x * 255).round(), x)
                            x = x.clamp(0, 255)
                        result = x.to(torch.uint8)
                    else:
                        result = (x * 255).to(torch.uint8)
                case "torchvision_resize":
                    result = VF.resize(x, list(p[0]), interpolation=InterpolationMode(p[1]), antialias=p[2])
                case "torchvision_crop":
                    result = VF.crop(x, *p)
                case "torchvision_center_crop":
                    result = VF.center_crop(x, list(p[0]))
                case "torchvision_color_jitter":
                    result = x
                    functions = (VF.adjust_brightness, VF.adjust_contrast, VF.adjust_saturation, VF.adjust_hue)
                    for index in p[0]:
                        if p[1][index] is not None:
                            result = functions[index](result, p[1][index])
                case "linear_resize_hwc":
                    frames = [resize_linear_image(frame.permute(2, 0, 1), p[0]).permute(1, 2, 0) for frame in x]
                    result = torch.stack(frames) if frames else x.new_empty(self.shape)
                case "legacy_color_jitter_hwc":
                    # Preserve uint8 quantization between brightness/contrast and
                    # saturation. OpenCV's omitted hue remains omitted.
                    b, c, saturation, _hue = p
                    mean = x.to(torch.float64).mean(dim=(1, 2, 3), keepdim=True)
                    beta = (b * 255.0 * c + mean * (1.0 - c)).float()
                    adjusted = (x.float() * c + beta).abs().round().clamp(0, 255)
                    # OpenCV RGB2GRAY uses 15-bit integer coefficients for uint8.
                    integer = adjusted.to(torch.int32)
                    gray = (
                        ((integer[..., 0] * 9798 + integer[..., 1] * 19235 + integer[..., 2] * 3735 + 16384) >> 15)
                        .float()
                        .unsqueeze(-1)
                    )
                    result = (adjusted * saturation + gray * (1.0 - saturation)).round().clamp(0, 255).to(torch.uint8)
                case _:
                    raise ValueError(f"Unsupported deferred image operation: {self.operation}")
        if (
            tuple(result.shape) != self.shape
            or result.dtype != self.dtype
            or (result.device.type != target.type or (target.index is not None and result.device.index != target.index))
        ):
            raise RuntimeError(f"Deferred image operation {self.operation} violated its shape/dtype/device contract")
        cache[id(self)] = result
        return result


def materialize_decoded_images(feature: dict[str, Any], *, device: torch.device) -> dict[str, Any]:
    """Resolve image fields and nested goals; preserve non-image metadata objects."""
    cache: dict[int, torch.Tensor] = {}

    def resolve(value: Any) -> Any:
        if isinstance(value, DeferredImageTensor):
            return value.materialize(device=device, _cache=cache)
        if isinstance(value, DecodedImageSequence):
            return value.materialize(device=device)
        if isinstance(value, Mapping):
            pairs = {key: resolve(item) for key, item in value.items()}
            return type(value)(pairs)
        if isinstance(value, list):
            return [resolve(item) for item in value]
        if isinstance(value, tuple):
            return tuple(resolve(item) for item in value)
        return value

    return resolve(feature)
