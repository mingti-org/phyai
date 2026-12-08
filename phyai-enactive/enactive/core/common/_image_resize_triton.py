"""Integer Pillow bilinear resampling, one CUDA kernel per axis."""

import torch
import triton
import triton.language as tl


@triton.jit
def _resize_axis(
    pixels,
    indices,
    weights,
    output,
    channel_stride: tl.constexpr,
    row_stride: tl.constexpr,
    column_stride: tl.constexpr,
    height: tl.constexpr,
    width: tl.constexpr,
    count: tl.constexpr,
    taps: tl.constexpr,
    horizontal: tl.constexpr,
    block: tl.constexpr,
):
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    valid = offsets < count
    column = offsets % width
    row = offsets // width % height
    channel = offsets // (width * height)
    base = channel * channel_stride + (row * row_stride if horizontal else column * column_stride)
    coordinate = column if horizontal else row
    stride = column_stride if horizontal else row_stride
    accumulated = tl.full((block,), 1 << 21, tl.int32)
    for tap in tl.static_range(taps):
        coefficient = coordinate * taps + tap
        index = tl.load(indices + coefficient, valid, 0).to(tl.int32)
        weight = tl.load(weights + coefficient, valid, 0).to(tl.int32)
        value = tl.load(pixels + base + index * stride, valid & (weight != 0), 0).to(tl.int32)
        accumulated += value * weight
    resized = tl.minimum(tl.maximum(accumulated >> 22, 0), 255)
    tl.store(output + offsets, resized.to(tl.uint8), valid)


def resize_bilinear_axis(
    pixels: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor, *, axis: int
) -> torch.Tensor:
    """Resize one CHW axis using the caller's 22-bit bilinear coefficients."""
    shape = list(pixels.shape)
    shape[axis] = indices.shape[0]
    output = torch.empty(shape, dtype=torch.uint8, device=pixels.device)
    block = 128
    with torch.cuda.device(pixels.device):
        _resize_axis[(triton.cdiv(output.numel(), block),)](
            pixels, indices, weights, output, *pixels.stride(), *output.shape[-2:],
            output.numel(), weights.shape[-1], axis == -1, block,
        )
    return output
