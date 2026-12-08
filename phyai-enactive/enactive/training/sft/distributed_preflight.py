from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from datetime import timedelta
from typing import Any

import torch
import torch.distributed as dist


_CONFIG_ENV_KEYS = (
    "MODEL_CONFIG_FILE",
    "DATASET_CONFIG_FILE",
    "TRAIN_RUNTIME_CONFIG_FILE",
    "ACCELERATE_CONFIG",
)
_REQUIRED_SHARED_LAUNCH_ENV_KEYS = (
    "NUM_NODES",
    "MAIN_NODE_IP",
    "MASTER_PORT",
    "ENACTIVE_PREFLIGHT_PORT",
    "ENACTIVE_NCCL_TRANSPORT",
)
_OPTIONAL_SHARED_LAUNCH_ENV_KEYS = ("ENACTIVE_RESUME_CHECKPOINT_ID",)
_REQUIRED_NODE_LAUNCH_ENV_KEYS = (
    "NODE_RANK",
    "NUM_GPUS_PER_NODE",
    "OUTPUT_DIR",
)
_NODE_NETWORK_ENV_KEYS = (
    "NCCL_SOCKET_IFNAME",
    "GLOO_SOCKET_IFNAME",
    "NCCL_IB_HCA",
    "NCCL_IB_DISABLE",
    "ENACTIVE_NCCL_RDMA_SUMMARY",
)
_SOURCE_ROOTS = ("enactive", "scripts/entrypoints/train")
_SOURCE_FILES = ("pyproject.toml", "uv.lock")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_digest(repo: Path) -> tuple[str, int]:
    paths: set[Path] = set()
    for root_name in _SOURCE_ROOTS:
        root = repo / root_name
        if root.is_dir():
            paths.update(
                path
                for path in root.rglob("*")
                if path.is_file() and path.suffix in {".py", ".sh"}
            )
    paths.update(path for name in _SOURCE_FILES if (path := repo / name).is_file())

    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda item: item.relative_to(repo).as_posix()):
        digest.update(path.relative_to(repo).as_posix().encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\0")
    return digest.hexdigest(), len(paths)


def _git_revision(repo: Path) -> str:
    try:
        completed = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return "unavailable"
    return completed.stdout.strip() or "unavailable"


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unavailable"


def _nccl_version() -> str:
    try:
        value = torch.cuda.nccl.version()
    except (AttributeError, RuntimeError):
        return "unavailable"
    if isinstance(value, tuple):
        return ".".join(str(part) for part in value)
    return str(value)


def build_launch_contract(repo: str | Path) -> dict[str, Any]:
    repo_path = Path(repo).expanduser().resolve()
    source_sha256, source_file_count = _source_digest(repo_path)
    configs: dict[str, dict[str, Any]] = {}
    for key in _CONFIG_ENV_KEYS:
        raw_path = os.environ.get(key)
        if not raw_path:
            configs[key] = {"state": "unset"}
            continue
        path = Path(raw_path).expanduser()
        if not path.is_absolute():
            path = repo_path / path
        if not path.is_file():
            configs[key] = {"state": "missing"}
            continue
        configs[key] = {
            "state": "present",
            "bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
        }

    return {
        "git_revision": _git_revision(repo_path),
        "source": {"sha256": source_sha256, "file_count": source_file_count},
        "configs": configs,
        "runtime": {
            "python": ".".join(str(part) for part in sys.version_info[:3]),
            "torch": str(torch.__version__),
            "accelerate": _package_version("accelerate"),
            "transformers": _package_version("transformers"),
            "safetensors": _package_version("safetensors"),
            "numpy": _package_version("numpy"),
            "cuda": str(torch.version.cuda or "unavailable"),
            "nccl": _nccl_version(),
        },
        "shared_launch": {
            key: os.environ.get(key, "")
            for key in (
                *_REQUIRED_SHARED_LAUNCH_ENV_KEYS,
                *_OPTIONAL_SHARED_LAUNCH_ENV_KEYS,
            )
        },
        "node": {
            "hostname": socket.gethostname(),
            "launch": {
                key: os.environ.get(key, "") for key in _REQUIRED_NODE_LAUNCH_ENV_KEYS
            },
            "network": {
                key: os.environ.get(key, "") for key in _NODE_NETWORK_ENV_KEYS
            },
        },
    }


def launch_contract_digest(contract: dict[str, Any]) -> str:
    shared_contract = {
        key: contract.get(key)
        for key in ("git_revision", "source", "configs", "runtime", "shared_launch")
    }
    payload = json.dumps(
        shared_contract, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _automatic_network_fabric(contract: dict[str, Any]) -> str | None:
    summary = str(
        (((contract.get("node") or {}).get("network") or {}).get(
            "ENACTIVE_NCCL_RDMA_SUMMARY", ""
        ))
    )
    if summary == "tcp":
        return "tcp"
    if summary == "auto:no-active-rdma":
        return "none"
    if not summary.startswith("auto:"):
        return None
    parts = summary.split(":", 3)
    return parts[2] if len(parts) == 4 and parts[2] else None


def launch_contract_mismatches(contracts: list[dict[str, Any]]) -> list[str]:
    if not contracts:
        return ["no rank contracts were gathered"]
    reference = contracts[0]
    mismatches: list[str] = []
    node_contracts: dict[int, list[tuple[int, dict[str, Any]]]] = {}
    declared_gpu_counts: dict[int, int] = {}

    for process_rank, contract in enumerate(contracts):
        if "preflight_error" in contract:
            mismatches.append(
                f"rank {process_rank} could not build its contract: "
                f"{contract['preflight_error']}"
            )
            continue
        invalid_configs = [
            key
            for key, value in (contract.get("configs") or {}).items()
            if value.get("state") != "present"
        ]
        if invalid_configs:
            mismatches.append(
                f"rank {process_rank} has unavailable configs: "
                f"{', '.join(sorted(invalid_configs))}"
            )
        shared_launch = contract.get("shared_launch") or {}
        node = contract.get("node") or {}
        node_launch = node.get("launch") or {}
        empty_shared_launch = [
            key
            for key in _REQUIRED_SHARED_LAUNCH_ENV_KEYS
            if not str(shared_launch.get(key, "")).strip()
        ]
        if empty_shared_launch:
            mismatches.append(
                f"rank {process_rank} has unset shared launch values: "
                f"{', '.join(sorted(empty_shared_launch))}"
            )
        empty_node_launch = [
            key
            for key in _REQUIRED_NODE_LAUNCH_ENV_KEYS
            if not str(node_launch.get(key, "")).strip()
        ]
        if empty_node_launch:
            mismatches.append(
                f"rank {process_rank} has unset node-local launch values: "
                f"{', '.join(sorted(empty_node_launch))}"
            )
        for field in ("git_revision", "source", "configs", "runtime", "shared_launch"):
            if contract.get(field) != reference.get(field):
                mismatches.append(f"rank {process_rank} differs from rank 0 in {field}")

        try:
            node_rank = int(node_launch.get("NODE_RANK", ""))
            gpu_count = int(node_launch.get("NUM_GPUS_PER_NODE", ""))
        except (TypeError, ValueError):
            mismatches.append(
                f"rank {process_rank} has a non-integer NODE_RANK or NUM_GPUS_PER_NODE"
            )
            continue
        if gpu_count <= 0:
            mismatches.append(
                f"rank {process_rank} has non-positive NUM_GPUS_PER_NODE={gpu_count}"
            )
            continue
        node_contracts.setdefault(node_rank, []).append((process_rank, contract))
        previous_gpu_count = declared_gpu_counts.setdefault(node_rank, gpu_count)
        if gpu_count != previous_gpu_count:
            mismatches.append(
                f"node {node_rank} reports inconsistent NUM_GPUS_PER_NODE values"
            )

    try:
        num_nodes = int((reference.get("shared_launch") or {}).get("NUM_NODES", ""))
    except (TypeError, ValueError):
        num_nodes = 0
        mismatches.append("rank 0 has a non-integer NUM_NODES")
    if num_nodes <= 0:
        mismatches.append(f"rank 0 has non-positive NUM_NODES={num_nodes}")
    else:
        expected_node_ranks = set(range(num_nodes))
        actual_node_ranks = set(node_contracts)
        if actual_node_ranks != expected_node_ranks:
            mismatches.append(
                "NODE_RANK coverage differs from the declared topology: "
                f"expected {sorted(expected_node_ranks)}, got {sorted(actual_node_ranks)}"
            )

    for node_rank, members in sorted(node_contracts.items()):
        if node_rank < 0 or (num_nodes > 0 and node_rank >= num_nodes):
            mismatches.append(f"NODE_RANK={node_rank} is outside [0, {num_nodes})")
        expected_processes = declared_gpu_counts[node_rank]
        if len(members) != expected_processes:
            mismatches.append(
                f"node {node_rank} gathered {len(members)} processes but declares "
                f"NUM_GPUS_PER_NODE={expected_processes}"
            )
        node_reference = members[0][1].get("node") or {}
        for process_rank, member in members[1:]:
            if member.get("node") != node_reference:
                mismatches.append(
                    f"rank {process_rank} disagrees with other processes on node {node_rank} "
                    "about node-local launch or network values"
                )

    unique_gpu_counts = set(declared_gpu_counts.values())
    if len(unique_gpu_counts) > 1:
        mismatches.append(
            "heterogeneous NUM_GPUS_PER_NODE is unsupported by the current "
            "Accelerate/FSDP launch topology"
        )
    node_fabrics = {
        node_rank: _automatic_network_fabric(members[0][1])
        for node_rank, members in node_contracts.items()
    }
    known_fabrics = {fabric for fabric in node_fabrics.values() if fabric is not None}
    if len(known_fabrics) > 1:
        details = ", ".join(
            f"node {node_rank}={fabric or 'explicit/unknown'}"
            for node_rank, fabric in sorted(node_fabrics.items())
        )
        mismatches.append(
            "automatic NCCL fabric selection is incompatible across nodes "
            f"({details}); set ENACTIVE_NCCL_TRANSPORT=tcp on every node or provide a "
            "known-compatible explicit NCCL_IB_HCA selection"
        )
    return mismatches


def _raise_contract_mismatch(mismatches: list[str]) -> None:
    if not mismatches:
        return
    details = "; ".join(mismatches)
    raise RuntimeError(
        "distributed launch contract mismatch; synchronize code, configs, runtime, "
        f"rendezvous values, and process topology before training: {details}"
    )


def _gather_contracts_before_process_group(
    local_contract: dict[str, Any],
    *,
    timeout_seconds: int,
) -> list[dict[str, Any]]:
    try:
        rank = int(os.environ.get("RANK", "0"))
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
    except ValueError as exc:
        raise RuntimeError("RANK and WORLD_SIZE must be integers before distributed initialization") from exc
    if world_size < 1:
        raise RuntimeError(f"WORLD_SIZE must be positive; got {world_size}")
    if not 0 <= rank < world_size:
        raise RuntimeError(f"RANK must be in [0, {world_size}); got {rank}")
    if world_size == 1:
        return [local_contract]

    host = os.environ.get("MAIN_NODE_IP", "").strip()
    try:
        port = int(os.environ.get("ENACTIVE_PREFLIGHT_PORT", ""))
    except ValueError:
        port = 0
    if not host or not 1 <= port <= 65535:
        raise RuntimeError(
            "MAIN_NODE_IP and a valid ENACTIVE_PREFLIGHT_PORT are required before "
            "distributed initialization"
        )

    timeout = timedelta(seconds=max(1, int(timeout_seconds)))
    store = dist.TCPStore(
        host,
        port,
        world_size,
        rank == 0,
        timeout,
        wait_for_workers=True,
    )
    key = f"contract/{rank}"
    store.set(key, json.dumps(local_contract, ensure_ascii=True, sort_keys=True))
    keys = [f"contract/{process_rank}" for process_rank in range(world_size)]
    store.wait(keys, timeout)
    contracts = [json.loads(store.get(contract_key).decode("utf-8")) for contract_key in keys]

    # Keep the rank-0 TCPStore server alive until every client has read all
    # contracts. Otherwise a fast rank 0 can return and close the store while a
    # slower peer is still in ``get()``, causing a misleading connection reset.
    done_key = f"contract_read/{rank}"
    done_keys = [f"contract_read/{process_rank}" for process_rank in range(world_size)]
    store.set(done_key, "1")
    store.wait(done_keys, timeout)
    return contracts


def assert_distributed_launch_consistency(
    repo: str | Path,
    *,
    timeout_seconds: int = 120,
) -> dict[str, Any]:
    try:
        local_contract = build_launch_contract(repo)
    except Exception as exc:  # keep every rank in the collective so peers do not hang
        local_contract = {"preflight_error": f"{type(exc).__name__}: {exc}"}

    if not dist.is_available():
        raise RuntimeError("distributed launch preflight requires torch.distributed")

    if not dist.is_initialized():
        gathered = _gather_contracts_before_process_group(
            local_contract,
            timeout_seconds=timeout_seconds,
        )
    elif dist.get_world_size() == 1:
        gathered = [local_contract]
    else:
        contracts: list[dict[str, Any] | None] = [None] * dist.get_world_size()
        dist.all_gather_object(contracts, local_contract)
        gathered = [contract or {"preflight_error": "empty contract"} for contract in contracts]

    if len(gathered) == 1:
        if "preflight_error" in local_contract:
            raise RuntimeError(
                f"distributed launch preflight failed: {local_contract['preflight_error']}"
            )
    else:
        _raise_contract_mismatch(launch_contract_mismatches(gathered))
    return local_contract
