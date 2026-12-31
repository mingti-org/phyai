"""Runtime capabilities for a PyTorch device type.

Vendor packages can publish a DeviceBackend object in the
``phyai.device_backends`` entry-point group under their PyTorch device type.
Each process loads the backend on first use of that type. Basic device
operations use the module registered with PyTorch for the target type.
CUDA and ROCm share the same PyTorch device type and graph implementation.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from functools import cache
from importlib.metadata import entry_points
from types import ModuleType
from typing import Protocol

import torch


class CapturedGraph(Protocol):
    """The graph manager calls replay and reset with the capture device active."""

    def replay(self) -> None: ...
    def reset(self) -> None: ...


class CaptureContext(Protocol):
    def __call__(
        self, graph: CapturedGraph, /, *, pool: object = None, stream: object = None
    ) -> AbstractContextManager: ...


@dataclass(frozen=True)
class GraphBackend:
    """Native graph constructor and capture context used by the graph manager."""

    create: Callable[[], CapturedGraph]
    capture: CaptureContext


@dataclass(frozen=True)
class DeviceBackend:
    """Optional capabilities beyond the target's standard torch device module."""

    device_type: str
    graph: GraphBackend | None = None
    distributed_backend: str | None = None
    profiler_activity: torch.profiler.ProfilerActivity | None = None

    @property
    def module(self) -> ModuleType:
        return torch.get_device_module(self.device_type)


_backends = {
    "cpu": DeviceBackend("cpu", profiler_activity=torch.profiler.ProfilerActivity.CPU),
    "cuda": DeviceBackend(
        "cuda",
        graph=GraphBackend(torch.cuda.CUDAGraph, torch.cuda.graph),
        profiler_activity=torch.profiler.ProfilerActivity.CUDA,
    ),
}


def register_device_backend(backend: DeviceBackend) -> None:
    """Register capabilities in this process before creating an Engine."""
    device = torch.device(backend.device_type)
    if device.index is not None:
        raise ValueError("Register a device type without a device index")
    existing = _backends.setdefault(device.type, backend)
    if existing != backend:
        raise ValueError(f"A device backend is already registered for {device.type!r}")


@cache
def _installed_device_backend(device_type: str) -> DeviceBackend:
    matches = entry_points(group="phyai.device_backends", name=device_type)
    if not matches:
        if device_type == "npu":
            try:
                import torch_npu
            except ImportError as exc:
                raise RuntimeError(
                    "An NPU target requires torch_npu matching PyTorch and CANN"
                ) from exc
            npu = torch_npu.npu
            graph = None
            if hasattr(npu, "NPUGraph") and hasattr(npu, "graph"):
                graph = GraphBackend(npu.NPUGraph, npu.graph)
            backend = DeviceBackend("npu", graph=graph, distributed_backend="hccl")
            register_device_backend(backend)
            return backend
        return DeviceBackend(device_type)
    if len(matches) > 1:
        raise ValueError(f"Multiple installed device backends for {device_type!r}")
    backend = matches[device_type].load()
    if not isinstance(backend, DeviceBackend) or backend.device_type != device_type:
        raise ValueError(
            f"Expected a DeviceBackend for {device_type!r}, got {backend!r}"
        )
    register_device_backend(backend)
    return backend


def parse_device(device: torch.device | str) -> torch.device:
    """Parse a target, loading its vendor extension if it defines the torch type."""
    if isinstance(device, torch.device):
        return device
    try:
        return torch.device(device)
    except RuntimeError:
        if not isinstance(device, str):
            raise
        device_type = device.partition(":")[0]
        if device_type in _backends:
            raise
        # PrivateUse1 names become valid when the vendor module is imported.
        _installed_device_backend(device_type)
        if device_type not in _backends:
            raise
        return torch.device(device)


def get_device_backend(device: torch.device | str) -> DeviceBackend:
    """Resolve by explicit target. Unregistered types can use torch eager ops."""
    device_type = parse_device(device).type
    backend = _backends.get(device_type)
    return backend if backend is not None else _installed_device_backend(device_type)


def supports_graph(device: torch.device | str) -> bool:
    """Whether this device type provides graph capture/replay to PhyAI."""
    return get_device_backend(device).graph is not None


def auto_device() -> torch.device:
    """Select an available accelerator that a worker can bind, falling back to CPU."""
    target = torch.accelerator.current_accelerator(check_available=True)
    if target is not None and hasattr(torch.get_device_module(target), "set_device"):
        return target
    return torch.device("cpu")


def current_device() -> torch.device:
    """Return the active device and index for callers without an explicit target."""
    device = auto_device()
    if device.type == "cpu":
        return device
    return torch.device(device.type, torch.accelerator.current_device_index())


def resolve_device(device: torch.device | str) -> torch.device:
    """Keep an explicit index; bind an unindexed accelerator to LOCAL_RANK."""
    device = parse_device(device)
    if device.index is None and device.type not in {"cpu", "meta"}:
        from phyai.utils.torch_setup import local_rank

        return torch.device(device.type, local_rank())
    return device


def bind_device(device: torch.device | str) -> torch.device:
    """Bind this thread to the target device and return its concrete index."""
    device = resolve_device(device)
    if device.type != "cpu":
        get_device_backend(device).module.set_device(device)
    return device


def memory_summary(
    device: torch.device | str | int | None = None,
) -> tuple[int, int]:
    """Free and total device bytes, or zeros when the module cannot report them."""
    try:
        if device is None:
            device = current_device()
        elif isinstance(device, int):
            # The original CUDA helper accepts integer CUDA ordinals.
            device = torch.device("cuda", device)
        else:
            device = parse_device(device)
        if device.type == "cpu":
            return 0, 0
        module = get_device_backend(device).module
        if hasattr(module, "mem_get_info") and module.is_available():
            free, total = module.mem_get_info(device)
            return int(free), int(total)
    except (RuntimeError, AssertionError, ValueError):
        pass
    return 0, 0


def available_memory_bytes(device: torch.device | str | int | None = None) -> int:
    return memory_summary(device)[0]
