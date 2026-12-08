"""Flax GELU with native higher-order edges and a qualified lookup VJP."""

from functools import lru_cache

import torch

from enactive.modeling.ops.arithmetic_spec import GELU_FLAX_TANH_FIRST_ORDER


@lru_cache(None)
def _device_backend(device):
    if torch.cuda.get_device_capability(device) != (9, 0) or "H800" not in torch.cuda.get_device_name(device):
        return None, "unqualified_device"
    if torch.__version__.split("+")[0] != "2.8.0" or torch.version.cuda != "12.8":
        return None, "unqualified_torch_cuda"
    try:
        import triton
    except ImportError:
        return None, "triton_unavailable"
    if triton.__version__ != "3.4.0":
        return None, "unqualified_triton"
    from enactive.modeling.ops import flax_lookup_kernel

    return flax_lookup_kernel, None


def _backend(states):
    if not states.is_cuda or states.dtype != torch.bfloat16:
        return None, "requires_cuda_bfloat16"
    if states.layout != torch.strided or states.is_nested or not states.is_contiguous() or states.is_neg():
        return None, "input_layout"
    if not 0 < states.numel() < 2**31:
        return None, "input_size"
    if torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") != torch.bfloat16:
        return None, "autocast_dtype"
    if torch.compiler.is_compiling() or torch._C._are_functorch_transforms_active():
        return None, "graph_transform"
    if torch.autograd.forward_ad.unpack_dual(states).tangent is not None:
        return None, "forward_ad"
    backend, reason = _device_backend(states.device)
    if backend is None:
        return None, reason
    with torch.cuda.device(states.device):
        if torch.cuda.is_current_stream_capturing():
            return None, "cuda_graph_capture"
    if not backend.compatible(states.device, torch.is_autocast_enabled("cuda")):
        return None, "device_lookup_mismatch"
    return backend, None


class _LookupVJP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, states, backend, amp, dispatch):
        ctx.save_for_backward(states)
        ctx.backend = backend
        ctx.amp = amp
        ctx.dispatch = dispatch
        ctx.native_edges = False
        return value

    @staticmethod
    def backward(ctx, incoming):
        if torch.is_grad_enabled():
            ctx.native_edges = True
        if ctx.native_edges or incoming.layout != torch.strided or torch.is_autocast_enabled("cuda"):
            ctx.dispatch["backward"] = "torch_eager"
            ctx.dispatch["backward_reason"] = "higher_order_graph" if ctx.native_edges else "backward_context"
            return incoming, None, None, None, None
        states, = ctx.saved_tensors
        result = ctx.backend.lookup(states, ctx.amp, incoming.resolve_neg().contiguous())
        ctx.dispatch["backward"] = "triton_lookup"
        return None, result, None, None, None


class _FirstOrderLookup(torch.autograd.Function):
    @staticmethod
    def forward(ctx, states, backend, amp, dispatch):
        ctx.save_for_backward(states)
        ctx.backend = backend
        ctx.amp = amp
        ctx.dispatch = dispatch
        return backend.lookup(states, amp)

    @staticmethod
    def backward(ctx, incoming):
        if torch.is_grad_enabled():
            raise RuntimeError("triton_lookup_first_order cannot use create_graph=True. Select triton_lookup_vjp before forward for higher derivatives.")
        if incoming.layout != torch.strided or torch.is_autocast_enabled("cuda"):
            raise RuntimeError("triton_lookup_first_order requires a strided cotangent and backward outside CUDA autocast.")
        states, = ctx.saved_tensors
        result = ctx.backend.lookup(states, ctx.amp, incoming.resolve_neg().contiguous())
        ctx.dispatch["backward"] = "triton_lookup"
        return result, None, None, None


def apply_lookup(module, states, reference, selection):
    backend, reason = _backend(states)
    dispatch = {"requested": selection.key, "forward": "torch_eager", "fallback_reason": reason}
    module._enactive_gelu_execution = dispatch
    if backend is None:
        return reference(states)
    amp = torch.is_autocast_enabled("cuda")
    if torch.is_grad_enabled() and states.requires_grad:
        if selection == GELU_FLAX_TANH_FIRST_ORDER:
            dispatch["forward"] = "triton_lookup"
            return _FirstOrderLookup.apply(states, backend, amp, dispatch)
        dispatch["forward"] = "torch_eager_native_edges"
        return _LookupVJP.apply(reference(states), states, backend, amp, dispatch)
    dispatch["forward"] = "triton_lookup"
    return backend.lookup(states, amp)
