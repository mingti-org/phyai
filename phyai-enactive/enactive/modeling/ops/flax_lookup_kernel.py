"""Optional CUDA kernels for the BF16 Flax GELU value and first VJP."""

from functools import lru_cache
import math

import torch
import triton
import triton.language as tl

from enactive.modeling.ops.arithmetic import EagerTanhGELU


@lru_cache(None)
@torch.no_grad()
def _tables(device, amp):
    states = torch.arange(65536, device=device, dtype=torch.int32).short().view(torch.bfloat16)
    scale = states.new_tensor(math.sqrt(2 / math.pi))
    with torch.autocast("cuda", torch.bfloat16, enabled=amp):
        inner = (scale * (states + 0.044715 * states.pow(3))).tanh()
        gate = 0.5 * (1 + inner)
        slope = torch.ops.aten.tanh_backward(torch.ones_like(inner), inner)
        tables = EagerTanhGELU()(states), gate, slope, 3 * states.pow(2)
    torch.cuda.current_stream(device).synchronize()
    return tables


@triton.jit
def _rounded(value):
    return value.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _kernel(states, grad, result, values, gates, slopes, squares, count,
            BACKWARD: tl.constexpr, AMP: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = offsets < count
    state = tl.load(states + offsets, mask=active, other=0)
    index = state.to(tl.uint16, bitcast=True).to(tl.int32)
    if BACKWARD:
        incoming = tl.load(grad + offsets, mask=active, other=0).to(tl.float32)
        direct = _rounded(incoming * tl.load(gates + index).to(tl.float32))
        slope = tl.load(slopes + index).to(tl.float32)
        cube_grad = tl.load(squares + index).to(tl.float32)
        if AMP:
            tanh_grad = (incoming * state.to(tl.float32)) * 0.5
            linear = (tanh_grad * slope) * 0.796875
            cubic = _rounded((linear * 0.044715) * cube_grad)
        else:
            tanh_grad = _rounded(0.5 * _rounded(incoming * state.to(tl.float32)))
            linear = _rounded(_rounded(tanh_grad * slope) * 0.796875)
            cubic = _rounded(_rounded(linear * 0.044715) * cube_grad)
        value = _rounded(direct + _rounded(linear)) + cubic
    else:
        value = tl.load(values + index)
    tl.store(result + offsets, value, mask=active)


def lookup(states, amp, incoming=None):
    with torch.cuda.device(states.device):
        tables = _tables(states.device, amp)
        output = torch.empty_like(states, dtype=tables[0].dtype if incoming is None else states.dtype)
        _kernel[(triton.cdiv(states.numel(), 512),)](
            states, states if incoming is None else incoming, output, *tables, states.numel(),
            incoming is not None, amp, 512, enable_fp_fusion=False,
        )
        return output


@lru_cache(None)
@torch.inference_mode(False)
@torch.enable_grad()
def compatible(device, amp):
    """Check the actual device's value table and VJP once per autocast policy."""
    states = torch.arange(65536, device=device, dtype=torch.int32).short().view(torch.bfloat16).requires_grad_()
    with torch.autograd.graph.saved_tensors_hooks(torch.Tensor.detach, lambda saved: saved):
        with torch.autocast("cuda", torch.bfloat16, enabled=amp):
            expected = EagerTanhGELU()(states)
    incoming = states.detach().roll(32765).to(expected.dtype)
    with torch.autocast("cuda", enabled=False):
        gradient, = torch.autograd.grad(expected, states, incoming)
    value = lookup(states, amp)
    actual = lookup(states, amp, incoming)
    word = torch.int32 if expected.dtype == torch.float32 else torch.int16
    return torch.equal(value.view(word), expected.detach().view(word)) and torch.equal(actual.view(torch.int16), gradient.view(torch.int16))
