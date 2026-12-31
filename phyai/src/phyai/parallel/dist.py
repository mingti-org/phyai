"""Discrete ``torch.distributed`` bootstrap entry point."""

from __future__ import annotations

import os
from datetime import timedelta

import torch
import torch.distributed as dist

from phyai.device import (
    auto_device,
    bind_device,
    current_device,
    get_device_backend,
    parse_device,
    resolve_device,
)


def default_backend_for_device(device: torch.device | str) -> str:
    """Look up the process-group backend for a device, including vendor overrides."""
    override = get_device_backend(device).distributed_backend
    return override or dist.get_default_backend_for_device(device)


def group_backend_for_device(
    device: torch.device | str | None, group: dist.ProcessGroup | None = None
) -> str | None:
    """Return the backend serving this device in a plain or composite group."""
    try:
        backend = str(dist.get_backend(group))
    except ValueError:
        # An invalid or nonmember handle cannot serve any collective.
        return None
    if backend != dist.Backend.UNDEFINED and ":" not in backend:
        return backend
    target = auto_device() if device is None else parse_device(device)
    config = dist.get_backend_config(group)
    return dict(pair.split(":") for pair in config.split(",")).get(target.type)


def resolve_collective_device(
    device: str | torch.device | None, *, backend: str | None = "nccl"
) -> torch.device:
    """Use the rank's pinned device for collectives unless an index is explicit."""
    if backend == "gloo":
        return torch.device("cpu")
    if device is None:
        if backend in ("nccl", "hccl"):
            device = "cuda" if backend == "nccl" else "npu"
        else:
            device = current_device()
    target = parse_device(device)
    if backend == "hccl" and target.type != "npu":
        raise ValueError(f"HCCL collectives require an NPU device, got {device!r}.")
    if backend == "nccl" and target.type != "cuda":
        raise ValueError(f"NCCL collectives require a CUDA device, got {device!r}.")
    if target.type != "cpu" and target.index is None:
        return torch.device(
            target.type, get_device_backend(target).module.current_device()
        )
    return target


def init_dist(
    *,
    world_size: int,
    device_type: str,
    timeout: timedelta | None = None,
    require_launcher: bool = False,
    device: torch.device | str | None = None,
) -> bool:
    """Bring up the process group for the requested ``world_size``.

    ``world_size`` is the rank count of one complete model replica — the
    resolved rank count for the configured model-parallel groups.
    Serving replicas are outside this process group.

    Args:
        world_size: total rank count for the global mesh.
        device_type: the requested PyTorch device type.
        timeout: collective timeout handed to ``init_process_group``.
            ``None`` keeps torch's own default. Engine passes
            :attr:`~phyai.engine_config.RuntimeConfig.dist_timeout_s`.
        require_launcher: require ``RANK``/``WORLD_SIZE``/rendezvous
            environment variables for a multi-rank group. Engine workers set
            this flag so a missing launcher cannot silently create duplicate
            rank-zero processes.
        device: target owned by this rank. An explicit accelerator index is
            pinned as-is. A bare type takes its index from ``LOCAL_RANK``.

    Returns
    -------
    bool
        ``True`` if this call **owns** the process group (created it
        and is responsible for ``dist.destroy_process_group()`` on
        shutdown). ``False`` if a group was already up or single-rank
        short-circuited.

    Behaviour
    ---------
    * ``world_size == 1`` with no existing group -> no-op, returns ``False``.
    * ``world_size > 1`` with no existing group -> spin one up
      with the device's distributed backend and return ``True``.
    * Any ``world_size`` with an existing group -> reuse it; raise
      :class:`ValueError` if its world size disagrees with the request.
    """
    if not dist.is_initialized():
        target = resolve_device(device if device is not None else device_type)
        if target.type != device_type:
            raise ValueError(
                f"Device {target} does not match device_type={device_type!r}"
            )
        if world_size == 1:
            bind_device(target)
            return False

        backend = default_backend_for_device(target)
        # WorkerSupervisor or an external launcher populates the rendezvous
        # environment so each process has its own replica-local rank.
        launcher_keys = ("RANK", "WORLD_SIZE")
        missing = tuple(key for key in launcher_keys if key not in os.environ)
        if require_launcher and missing:
            raise RuntimeError(
                "multi-rank Engine workers require launcher environment "
                f"variables {launcher_keys!r}; missing {missing!r}."
            )
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29500")
        os.environ.setdefault("RANK", "0")
        os.environ.setdefault("WORLD_SIZE", str(world_size))
        os.environ.setdefault("LOCAL_RANK", "0")
        try:
            rank = int(os.environ["RANK"])
            launcher_world_size = int(os.environ["WORLD_SIZE"])
        except ValueError as error:
            raise RuntimeError(
                "RANK and WORLD_SIZE must be integer launcher values."
            ) from error
        if launcher_world_size != world_size:
            raise ValueError(
                f"launcher WORLD_SIZE={launcher_world_size} does not match "
                f"requested world_size={world_size}."
            )
        if rank < 0 or rank >= world_size:
            raise ValueError(f"launcher RANK={rank} is outside [0, {world_size}).")
        # Device collectives may bind the current device while creating their communicator.
        bind_device(target)
        kwargs = {} if timeout is None else {"timeout": timeout}
        dist.init_process_group(backend, rank=rank, world_size=world_size, **kwargs)
        return True

    actual = dist.get_world_size()
    if actual != world_size:
        raise ValueError(
            f"init_dist: world_size={world_size} does not match the existing "
            f"process-group world_size={actual}. Either set the parallel sizes "
            f"to match the launcher, or destroy the current process group first."
        )
    return False


__all__ = ["init_dist"]
