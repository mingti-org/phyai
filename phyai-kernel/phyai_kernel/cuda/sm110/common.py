"""Shared SM110 JIT plans and stable parameter storage for CUDA graph replay."""

from functools import cache
import hashlib
import json
import re
from threading import Lock
import weakref

import torch

from phyai_kernel.jit_utils.compile import PHYAI_KERNEL_CUDA_CSRC_DIR, load_cuda_jit
from phyai_kernel.jit_utils.cutlass import CUTLASS_REVISION, cutlass_include_dirs


def source_digest(source: str, flags) -> str:
    """Fingerprint the translation unit, its local includes and build options."""
    root = PHYAI_KERNEL_CUDA_CSRC_DIR / "sm110"
    digest = hashlib.sha256(json.dumps([CUTLASS_REVISION, *flags]).encode())
    pending = [root / source]
    seen = set()
    while pending:
        path = pending.pop()
        if path in seen:
            continue
        seen.add(path)
        data = path.read_bytes()
        digest.update(str(path.relative_to(root)).encode())
        digest.update(data)
        for name in re.findall(rb'^\s*#\s*include\s*"([^"]+)"', data, re.MULTILINE):
            include = path.parent / name.decode()
            if include.is_file():
                pending.append(include)
    return digest.hexdigest()[:16]


@cache
def load_native_module(family, name, rows, device_index, source, flags):
    with torch.cuda.device(device_index):
        return load_cuda_jit(
            family,
            name,
            str(rows),
            source_digest(source, flags),
            cuda_files=["sm110/" + source],
            cuda_wrappers=[
                ("create", "phyai_sm110::Create"),
                ("run", "phyai_sm110::Run"),
                ("destroy", "phyai_sm110::Destroy"),
            ],
            extra_cuda_cxx_flags=list(flags),
            extra_include_paths=list(cutlass_include_dirs()),
        )


def weight_key(tensor):
    if tensor is None:
        return None
    return (
        tensor.data_ptr(),
        tensor.stride(),
        None if tensor.is_inference() else tensor._version,
    )


def valid_parameter(tensor, shape, device):
    return (
        tensor is not None
        and tensor.shape == shape
        and tensor.device == device
        and tensor.dtype == torch.bfloat16
        and tensor.is_contiguous()
        and tensor.data_ptr() % 16 == 0
    )


def aligned_contiguous(tensor):
    tensor = tensor.contiguous()
    return tensor if tensor.data_ptr() % 16 == 0 else tensor.clone()


class GraphWeights:
    """Keep packed weights, bias and per-stream plans alive across graph replays."""

    def __init__(self, weight, bias, layout=None):
        self.layout = layout
        self.weight = self.weight_view(weight).contiguous()
        self.bias = None if bias is None else aligned_contiguous(bias.detach())
        self.plans = {}
        self.lock = Lock()
        self.remember_sources(weight, bias)
        # A plan warmed on another stream may immediately consume these buffers.
        torch.cuda.current_stream(weight.device).synchronize()

    def weight_view(self, weight):
        source = weight.detach()
        return source if self.layout is None else self.layout(source)

    def remember_sources(self, weight, bias):
        # Retain the old storage if a loader replaces a Parameter or its .data.
        self.source_storage = weight.detach(), None if bias is None else bias.detach()
        self.source_keys = weight_key(weight), weight_key(bias)

    @torch.inference_mode()
    def refresh(self, weight, bias):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Refresh Thor weights before CUDA graph capture")
        source = self.weight_view(weight)
        if (source.shape, source.dtype, source.device) != (
            self.weight.shape,
            self.weight.dtype,
            self.weight.device,
        ):
            raise ValueError("Thor weight shape, dtype or device changed after warmup")
        if (bias is None) != (self.bias is None) or (
            bias is not None
            and (bias.shape, bias.dtype, bias.device)
            != (self.bias.shape, self.bias.dtype, self.bias.device)
        ):
            raise ValueError("Thor bias shape, dtype or device changed after warmup")
        # Wait for prior graph readers, then publish updated bytes to every stream.
        torch.cuda.synchronize(weight.device)
        if source.data_ptr() != self.weight.data_ptr():
            self.weight.copy_(source)
        if bias is not None and bias.data_ptr() != self.bias.data_ptr():
            self.bias.copy_(bias.detach())
        torch.cuda.current_stream(weight.device).synchronize()
        self.remember_sources(weight, bias)


class NativePlan:
    def __init__(
        self, module, width, flat, weight, auxiliary, output, stream, swizzle, raster
    ):
        self.module = module
        self.auxiliary = auxiliary
        self.handle = module.create(
            flat.shape[0],
            width,
            flat.shape[1],
            flat.data_ptr(),
            weight.data_ptr(),
            0 if auxiliary is None else auxiliary.data_ptr(),
            output.data_ptr(),
            stream,
            swizzle,
            raster,
        )
        self.finalizer = weakref.finalize(self, module.destroy, self.handle)

    def run(self, flat, weight, output, stream):
        self.module.run(
            self.handle,
            flat.data_ptr(),
            weight.data_ptr(),
            0 if self.auxiliary is None else self.auxiliary.data_ptr(),
            output.data_ptr(),
            stream,
        )
