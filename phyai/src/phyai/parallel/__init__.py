"""Distributed primitives over explicit logical groups."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.distributed as torch_dist

from phyai.device import auto_device, get_device_backend, parse_device
from phyai.env import envs
from phyai.parallel.backend import Backend, Op, Topology
from phyai.parallel.config import ParallelConfig
from phyai.parallel.dispatch import (
    Dispatcher,
    get_dispatcher,
    reset_dispatcher,
    set_dispatcher,
)
from phyai.parallel.dist import (
    default_backend_for_device,
    group_backend_for_device,
    resolve_collective_device,
)
from phyai.parallel.exceptions import NoBackendError, PhyaiDistError
from phyai.parallel.layout import GROUP_NAMES, WORLD, RankLayout, build_rank_layout
from phyai.parallel.mesh import Mesh
from phyai.parallel.process_groups import ProcessGroupPool
from phyai.parallel.topology import PlacementEntry, probe_placement
from phyai.parallel.ops import (
    all_gather,
    all_reduce,
    all_to_all,
    barrier,
    broadcast,
    recv,
    reduce_scatter,
    send,
)
from phyai.parallel.registry import DefaultPolicy, ForcedPolicy, Policy, Registry
from phyai.parallel.state import (
    Mode,
    clear_meshes,
    current_mode,
    default_mesh,
    graph_capture,
    register_mesh,
    registered_meshes,
    use_mesh,
)
from phyai.parallel.backends import GlooBackend, HcclBackend, NcclBackend, PyNCCLBackend
from phyai.utils import get_logger

logger = get_logger(__name__)


_collective_factories: dict[str, Callable[[Mesh, torch.device], Backend]] = {}


def register_collective_backend(
    name: str, factory: Callable[[Mesh, torch.device], Backend]
) -> None:
    """Register a PhyAI collective backend factory for a torch process-group backend.

    Register before parallel initialization, in each worker process. Each mesh
    gets its own backend, which the dispatcher closes during shutdown.
    """
    if name in ("nccl", "gloo") or name in _collective_factories:
        raise ValueError(f"Collective backend {name!r} is already registered.")
    _collective_factories[name] = factory


def _resolve_backend(backend: str | None, device: str | torch.device | None) -> str:
    if backend not in (None, "auto"):
        return backend
    world_backend = group_backend_for_device(device)
    if world_backend is not None:
        return world_backend
    return default_backend_for_device(auto_device() if device is None else device)


def _make_registry(
    mesh: Mesh,
    *,
    backend: str,
    device: str | torch.device | None,
    enable_pynccl: bool,
    pynccl_groups: list[str] | None,
    pynccl_library_path: str | None,
) -> Registry:
    registry = Registry()
    if backend == "nccl":
        if enable_pynccl:
            pynccl = PyNCCLBackend(library_path=pynccl_library_path)
            groups = list(mesh.group_names) if pynccl_groups is None else pynccl_groups
            try:
                pynccl.attach(mesh, groups, device=resolve_collective_device(device))
            except BaseException:
                pynccl.close()
                raise
            registry.register(
                pynccl,
                prefer_for={
                    Op.ALL_REDUCE,
                    Op.ALL_GATHER,
                    Op.REDUCE_SCATTER,
                    Op.BROADCAST,
                    Op.SEND,
                    Op.RECV,
                },
            )
        registry.register(NcclBackend())
    elif backend == "gloo":
        registry.register(GlooBackend())
    elif backend == "hccl" and backend not in _collective_factories:
        resolve_collective_device(device, backend=backend)
        registry.register(HcclBackend())
    else:
        factory = _collective_factories.get(backend)
        if factory is None:
            raise ValueError(
                f"No PhyAI collective backend for torch process group {backend!r}. "
                "Register a factory with phyai.parallel.register_collective_backend()."
            )
        registry.register(
            factory(mesh, resolve_collective_device(device, backend=backend))
        )
    try:
        registry.validate(
            group_sizes={mesh.group_size(name) for name in mesh.group_names}
        )
    except BaseException:
        for registered in registry.all():
            registered.close()
        raise
    return registry


def init(
    parallel: ParallelConfig,
    *,
    replica_world_size: int | None = None,
    device: str | torch.device | None = None,
    backend: str | None = None,
    enable_pynccl: bool = True,
    pynccl_groups: list[str] | None = None,
    pynccl_library_path: str | None = None,
) -> Mesh:
    """Initialize all logical groups of one serving replica.

    The physical replica world is the size of the initialized torch process
    group. Without one only a single-rank replica can be initialized; its
    size is ``replica_world_size`` or is inferred from ``parallel``.

    ``device`` selects this rank's collective device. An explicit index is
    honored, and a bare accelerator type uses the device the caller pinned.
    Gloo uses the CPU.

    ``pynccl_groups`` names the groups that get a direct NCCL communicator
    for graph capture. ``None`` attaches every group of the mesh, ``world``
    included; groups with the same members share one communicator, and a
    group left out falls back to torch's own NCCL process group.
    """
    if not isinstance(parallel, ParallelConfig):
        raise TypeError(
            "phyai.parallel.init expects a ParallelConfig, "
            f"got {type(parallel).__name__}."
        )
    if torch_dist.is_initialized():
        world = torch_dist.get_world_size()
        if replica_world_size is not None and replica_world_size != world:
            raise ValueError(
                f"replica_world_size={replica_world_size} does not match the "
                f"initialized process group of {world} ranks."
            )
    else:
        world = (
            parallel.infer_replica_world_size()
            if replica_world_size is None
            else replica_world_size
        )
        if world > 1:
            raise RuntimeError(
                "phyai.parallel.init requires an initialized torch.distributed "
                f"process group for a multi-rank replica (world_size={world})."
            )
    layout = build_rank_layout(parallel.resolve(world))
    if world == 1:
        mesh = Mesh(layout, device=parse_device(device) if device is not None else None)
        register_mesh(mesh)
        set_dispatcher(Dispatcher(registry=Registry()))
        return mesh

    resolved_backend = _resolve_backend(backend, device)
    rank = torch_dist.get_rank()
    rank_device = resolve_collective_device(device, backend=resolved_backend)
    # On ROCm use ProcessGroupNCCL (RCCL) unless a direct library was supplied.
    if torch.version.hip and not (pynccl_library_path or envs.PHYAI_NCCL_SO_PATH.get()):
        enable_pynccl = False
    build_cpu = enable_pynccl and resolved_backend == "nccl"
    pool = ProcessGroupPool(
        layout, backend=resolved_backend, build_cpu=build_cpu, device=rank_device
    )
    process_groups: dict[str, torch_dist.ProcessGroup] = {}
    cpu_groups: dict[str, torch_dist.ProcessGroup] = {}
    for name in layout.groups:
        ranks = layout.members_for(name, rank)
        if len(ranks) > 1:
            process_groups[name] = pool.get(ranks, resolved_backend)
            if build_cpu:
                cpu_groups[name] = pool.get(ranks, "gloo")
    mesh = Mesh(
        layout,
        rank=rank,
        device=rank_device,
        process_groups=process_groups,
        cpu_groups=cpu_groups,
        pool=pool,
    )
    # Placement is probed, not configured: node identity and NVML device
    # index are gathered over the world group, NVLink is checked with NVML.
    try:
        mesh.set_placement(probe_placement(mesh.group(WORLD), device=rank_device))
    except Exception as error:  # noqa: BLE001 - a probe failure must not fail init
        logger.warning_rank0(
            "placement probe failed (%s: %s); using the device-count fallback",
            type(error).__name__,
            error,
        )
    try:
        registry = _make_registry(
            mesh,
            backend=resolved_backend,
            device=rank_device,
            enable_pynccl=enable_pynccl,
            pynccl_groups=pynccl_groups,
            pynccl_library_path=pynccl_library_path,
        )
        dispatcher = Dispatcher(registry=registry)
    except BaseException:
        mesh.close()
        raise
    register_mesh(mesh)
    set_dispatcher(dispatcher)
    return mesh


def warmup(callable, /, *args, **kwargs) -> object:
    """Warm device work on a side stream; host-only calls run inline."""
    for value in (*args, *kwargs.values()):
        if isinstance(value, torch.Tensor) and value.device.type != "cpu":
            device = value.device
            break
    else:
        return callable(*args, **kwargs)
    module = get_device_backend(device).module
    with module.device(device):
        stream = module.Stream()
        current = module.current_stream()
        stream.wait_stream(current)
        with module.stream(stream):
            result = callable(*args, **kwargs)
        current.wait_stream(stream)
        module.synchronize()
    return result


def collective_device(mesh: Mesh, group: str) -> torch.device:
    """Return the rank-local device used by this group."""
    return mesh.collective_device(group)


def warmup_collectives(groups: tuple[str, ...] | None = None) -> tuple[str, ...]:
    """Build communicators up front with one tiny all-reduce per group.

    The implicit ``world`` group is included by default so its NCCL
    communicator is built during engine warmup rather than on the first
    world-spanning collective (for example a tiled VAE decode). Each group is
    warmed on the device its process group serves (see
    :func:`collective_device`).
    """
    if not torch_dist.is_initialized():
        return ()
    mesh = default_mesh()
    candidates = mesh.group_names if groups is None else groups
    warmed: list[str] = []
    for group in candidates:
        if mesh.group_size(group) <= 1:
            continue
        device = collective_device(mesh, group)
        tensor = torch.zeros(1, dtype=torch.float32, device=device)
        warmup(all_reduce, tensor, group=group)
        warmed.append(group)
    return tuple(warmed)


def shutdown() -> None:
    """Release everything :func:`init` built, leaving torch.distributed alone.

    Closes every registered backend (pynccl destroys its direct NCCL
    communicators), destroys owned device and CPU groups, and drops the
    process-level dispatcher and mesh registry so a later :func:`init` in the
    same process starts clean. Call it before
    ``torch.distributed.destroy_process_group``. Idempotent.
    """
    try:
        dispatcher = get_dispatcher()
    except RuntimeError:
        dispatcher = None
    error: BaseException | None = None
    resources = list(dispatcher.registry.all()) if dispatcher is not None else []
    resources.extend(registered_meshes())
    for resource in resources:
        try:
            resource.close()
        except BaseException as caught:
            if error is None:
                error = caught
    reset_dispatcher()
    clear_meshes()
    if error is not None:
        raise error


__all__ = [
    "init",
    "shutdown",
    "collective_device",
    "register_collective_backend",
    "GROUP_NAMES",
    "WORLD",
    "RankLayout",
    "PlacementEntry",
    "Mesh",
    "Mode",
    "default_mesh",
    "use_mesh",
    "current_mode",
    "graph_capture",
    "all_reduce",
    "all_gather",
    "reduce_scatter",
    "all_to_all",
    "broadcast",
    "send",
    "recv",
    "barrier",
    "warmup",
    "warmup_collectives",
    "NcclBackend",
    "GlooBackend",
    "PyNCCLBackend",
    "Backend",
    "Op",
    "Topology",
    "Registry",
    "Policy",
    "DefaultPolicy",
    "ForcedPolicy",
    "Dispatcher",
    "get_dispatcher",
    "PhyaiDistError",
    "NoBackendError",
]
