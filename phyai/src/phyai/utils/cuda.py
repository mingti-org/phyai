"""CUDA capability, library warmup and topology helpers."""

from __future__ import annotations

import sys
from typing import TextIO

import torch

from phyai.device import (
    bind_device,
    current_device as current_device,
    memory_summary as memory_summary,
    resolve_device as resolve_device,
    available_memory_bytes as available_memory_bytes,
)


def device_capability(
    device: "torch.device | str | int | None" = None,
) -> tuple[int, int]:
    return torch.cuda.get_device_capability(device)


def sm_arch(
    device: "torch.device | str | int | None" = None,
) -> int:
    """Compute capability as ``major * 10 + minor``, or ``0`` without CUDA.

    The ``0`` is a *truth value*, not a version. Callers may test it; they must
    not compare it. ``phyai.kernel`` uses the opposite convention -- ``None`` for
    "this device has no compute capability" -- precisely because a 0 that reaches
    a comparison makes a CPU host read as "too old" rather than "unknown", which
    is how the old selector reported "no backend available" on CPU.
    """

    if not torch.cuda.is_available():
        return 0
    try:
        major, minor = torch.cuda.get_device_capability(device)
    except (RuntimeError, AssertionError):
        # CUDA may be visible but unusable (e.g. forked subprocess of a
        # parent that already initialized CUDA).
        return 0
    return major * 10 + minor


def init_cuda(
    device: "torch.device | str",
    params_dtype: torch.dtype,
) -> None:
    """Bind the target device and set the process-wide default dtype."""
    bind_device(device)
    torch.set_default_dtype(params_dtype)


def init_cublas(*, allow_tf32: bool = False) -> None:
    """Create the cuBLAS handle up front and set fp32 matmul precision.

    The handle is built by running one tiny matmul. That looks pointless
    and is not: cuBLAS initializes lazily on first use, so without this
    the cost (and any failure — a missing library, a driver mismatch)
    surfaces inside whatever happens to issue the first GEMM. That is
    frequently a warmup step inside CUDA-graph capture, where a lazy
    initialization is both hard to read in a profile and, for some
    library versions, illegal.

    ``allow_tf32`` controls the fp32 paths only (``matmul.allow_tf32`` and
    the equivalent ``set_float32_matmul_precision``). Default off: phyai
    runs bf16/fp8/nvfp4 weights, where the flag is irrelevant, and the
    fp32 modules that do exist (ViT stems, time-embedding MLPs) are
    exactly the places a silent precision drop would be unwelcome.

    cuDNN is deliberately left alone. ``cudnn.benchmark`` re-plans on new
    shapes, which fights CUDA-graph capture, and cuDNN kernels inside a
    captured region have already caused hangs in the multi-replica
    green-context path — so tuning it is an explicit, per-model decision,
    not a process default.
    """
    if not torch.cuda.is_available():
        return None
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.set_float32_matmul_precision("high" if allow_tf32 else "highest")
    a = torch.ones((16, 16), dtype=torch.float16, device="cuda")
    torch.matmul(a, a)
    return None


def format_gib(num_bytes: int) -> str:
    """``12.34`` for a byte count, for log lines that append ``GiB`` themselves."""
    return f"{num_bytes / (1 << 30):.2f}"


def print_topology(*, file: TextIO | None = None) -> None:
    out = file if file is not None else sys.stdout

    if not torch.cuda.is_available():
        print("CUDA: unavailable", file=out)
        return

    n = torch.cuda.device_count()
    cur = torch.cuda.current_device()
    print(f"CUDA: {n} device(s), current=cuda:{cur}", file=out)

    for i in range(n):
        props = torch.cuda.get_device_properties(i)
        major, minor = device_capability(i)
        mem_gib = props.total_memory / (1 << 30)
        print(
            f"  cuda:{i}  {props.name}  sm_{major}{minor}  "
            f"SMs={props.multi_processor_count}  mem={mem_gib:.1f} GiB",
            file=out,
        )

    if n >= 2:
        print("peer access (P=can access, .=cannot):", file=out)
        print("       " + " ".join(f"{j:>3}" for j in range(n)), file=out)
        for i in range(n):
            cells = []
            for j in range(n):
                if i == j:
                    cells.append("  -")
                else:
                    ok = torch.cuda.can_device_access_peer(i, j)
                    cells.append("  P" if ok else "  .")
            print(f"  {i:>3}: " + "".join(cells), file=out)


def print_distributed_topology(*, file: TextIO | None = None) -> None:
    import os
    import glob
    import socket
    import subprocess

    import torch.distributed as dist

    out = file if file is not None else sys.stdout

    if not dist.is_available() or not dist.is_initialized():
        print(
            "torch.distributed not initialized; "
            "call dist.init_process_group(...) first",
            file=out,
        )
        return

    rank = dist.get_rank()
    world_size = dist.get_world_size()

    dev_idx = torch.cuda.current_device() if torch.cuda.is_available() else -1
    gpu_uuid = ""
    if dev_idx >= 0:
        gpu_uuid = str(getattr(torch.cuda.get_device_properties(dev_idx), "uuid", ""))

    ib_hcas = sorted(os.path.basename(p) for p in glob.glob("/sys/class/infiniband/*"))

    nvsmi_topo = ""
    try:
        nvsmi_topo = subprocess.run(
            ["nvidia-smi", "topo", "-m"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        ).stdout.rstrip()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    info = {
        "hostname": socket.gethostname(),
        "local_rank_env": os.environ.get("LOCAL_RANK"),
        "dev_idx": dev_idx,
        "gpu_uuid": gpu_uuid,
        "ib_hcas": ib_hcas,
        "nvsmi_topo": nvsmi_topo,
    }

    gathered: list[dict | None] = [None] * world_size
    dist.all_gather_object(gathered, info)

    if rank != 0:
        return

    by_host: dict[str, list[tuple[int, dict]]] = {}
    for r, item in enumerate(gathered):
        assert item is not None
        by_host.setdefault(item["hostname"], []).append((r, item))

    print(
        f"distributed: world_size={world_size}, hosts={len(by_host)}",
        file=out,
    )

    for host, ranks_on_host in by_host.items():
        print(f"\n[{host}]", file=out)
        for r, item in ranks_on_host:
            lr = item["local_rank_env"] or "?"
            uuid = item["gpu_uuid"] or "?"
            print(
                f"  rank {r:>3} (LOCAL_RANK={lr}): cuda:{item['dev_idx']}  {uuid}",
                file=out,
            )
        # NIC info is host-level, so report once per host (first rank).
        rep = ranks_on_host[0][1]
        if rep["ib_hcas"]:
            print(f"  IB HCAs: {', '.join(rep['ib_hcas'])}", file=out)
        if rep["nvsmi_topo"]:
            print("  nvidia-smi topo -m:", file=out)
            for line in rep["nvsmi_topo"].splitlines():
                print(f"    {line}", file=out)
