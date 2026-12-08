"""Portable, opt-in Inductor selections for an isolated candidate compiler cache.

Preparation is CPU-only and read-only. Workers validate their actual CUDA device
before reserving a fresh rank directory. Only best-config JSON is written: no
reference Python, generated wrapper, or binary is loaded. A seed receipt is not
proof of a cache hit; numerical acceptance must also observe actual launchers.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

SCHEMA = "enactive.inductor-autotune-contract.v1"
_MODULES = ("torch._inductor.runtime.autotune_cache", "torch._inductor.runtime.triton_heuristics")
_DEVICE_KEYS = {
    "type",
    "index",
    "multi_processor_count",
    "cc",
    "major",
    "regs_per_multiprocessor",
    "max_threads_per_multi_processor",
    "warp_size",
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _json_digest(value: Any) -> str:
    return _digest(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def _hex(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{64}", value) is not None


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        _require(key not in result, "Duplicate JSON key: " + key)
        result[key] = value
    return result


def software_identity() -> dict[str, Any]:
    """Return canonical module identities without querying or initializing CUDA."""
    import torch
    import triton
    from torch.compiler import config
    from torch._inductor.codecache import torch_key

    return {
        "torch": torch.__version__,
        "torch_git": torch.version.git_version,
        "cuda": torch.version.cuda,
        "triton": triton.__version__,
        "python": sys.version,
        "torch_key": torch_key().hex(),
        "cache_key_tag": config.cache_key_tag,
        "runtime_source_sha256": {
            name: _digest(Path(importlib.import_module(name).__file__).read_bytes()) for name in _MODULES
        },
    }


def _validate_shape(contract: dict[str, Any]) -> None:
    _require(set(contract) == {"schema", "world_size", "software", "ranks"}, "Unexpected contract fields")
    _require(contract["schema"] == SCHEMA, "Unsupported compiler contract schema")
    size = contract["world_size"]
    _require(type(size) is int and size > 0, "Invalid world_size")
    software = contract["software"]
    _require(
        set(software)
        == {"torch", "torch_git", "cuda", "triton", "python", "torch_key", "cache_key_tag", "runtime_source_sha256"},
        "Unexpected software identity",
    )
    _require(
        set(software["runtime_source_sha256"]) == set(_MODULES), "Software identities must use canonical module names"
    )
    _require(all(_hex(v) for v in software["runtime_source_sha256"].values()), "Invalid module source SHA")
    _require(_hex(software["torch_key"]), "Invalid Torch key")
    ranks = contract["ranks"]
    _require(isinstance(ranks, list) and len(ranks) == size, "Missing rank contracts")
    _require([r["rank"] for r in ranks] == list(range(size)), "Ranks must occur once, in order")
    for rank in ranks:
        _require(set(rank) == {"rank", "device", "backend_hash", "kernels"}, "Unexpected rank fields")
        _require(type(rank["rank"]) is int, "Invalid rank")
        device = rank["device"]
        _require(set(device) == _DEVICE_KEYS and device["type"] == "cuda", "Invalid CUDA device identity")
        _require(all(type(v) is int and v >= 0 for k, v in device.items() if k != "type"), "Invalid device properties")
        _require(_hex(rank["backend_hash"]), "Invalid Triton backend hash")
        _require(isinstance(rank["kernels"], list) and rank["kernels"], "Empty kernel contract")
        names = set()
        for kernel in rank["kernels"]:
            _require(
                set(kernel) == {"filename", "source_sha256", "kernel_name", "configs_hash", "selected_config"},
                "Unexpected kernel fields",
            )
            name = kernel["filename"]
            _require(
                isinstance(name, str) and re.fullmatch(r"c[a-z2-7]{51}\.py", name) is not None,
                "Unsafe generated kernel filename",
            )
            _require(name not in names, "Duplicate kernel or conflicting selections")
            names.add(name)
            _require(
                _hex(kernel["source_sha256"]) and _hex(kernel["configs_hash"]), "Invalid kernel source/configs SHA"
            )
            _require(
                isinstance(kernel["kernel_name"], str) and kernel["kernel_name"].isidentifier(), "Invalid kernel name"
            )
            config = kernel["selected_config"]
            _require(
                isinstance(config, dict) and {"num_warps", "num_stages"} <= set(config), "Incomplete selected config"
            )
            _require(
                all(
                    re.fullmatch(r"[A-Z][A-Z0-9_]*|num_warps|num_stages", k) and type(v) is int and v > 0
                    for k, v in config.items()
                ),
                "Unsupported config fields or nonpositive values",
            )


def _load(contract_path: Path | str, expected_sha256: str) -> tuple[dict[str, Any], dict[str, Any]]:
    _require(_hex(expected_sha256), "Expected manifest SHA256 is required")
    raw = Path(contract_path).read_bytes()
    _require(_digest(raw) == expected_sha256.lower(), "Compiler contract SHA256 mismatch")
    contract = json.loads(raw, object_pairs_hook=_pairs)
    _validate_shape(contract)
    actual = software_identity()
    _require(contract["software"] == actual, "Software/compiler source identity mismatch")
    identity = {
        "schema": SCHEMA,
        "manifest_sha256": expected_sha256.lower(),
        "world_size": contract["world_size"],
        "software_identity_sha256": _json_digest(actual),
    }
    return contract, identity


def _root(path: Path | str) -> Path:
    value = Path(path)
    _require(
        value.is_absolute() and value == value.resolve() and ".." not in value.parts,
        "Cache root must be an absolute canonical path without symlinks",
    )
    _require(len(value.parts) >= 3, "Cache root must be a dedicated run directory")
    return value


def prepare_contract(contract_path: Path | str, expected_sha256: str, cache_root: Path | str) -> dict[str, Any]:
    """Validate portable metadata on the head process; do not create node-local caches."""
    contract, identity = _load(contract_path, expected_sha256)
    root = _root(cache_root)
    return {
        "passed": True,
        "cpu_only": True,
        "cache_root": str(root),
        "checkpoint_contract": identity,
        "world_size": contract["world_size"],
        "runtime_device_backend_validated": False,
        "actual_candidate_launch_selection_proven": False,
    }


def _runtime_device() -> tuple[dict[str, Any], str]:
    import torch
    from torch._inductor.runtime.hints import DeviceProperties
    from torch.utils._triton import triton_hash_with_backend

    device = torch.device("cuda", torch.cuda.current_device())
    return DeviceProperties.create(device)._asdict(), triton_hash_with_backend()


def _reserve_rank(root: Path, identity: dict[str, Any], rank: int) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    allowed = {".owner.lock", "owner.json"} | {f"rank-{r}" for r in range(identity["world_size"])}
    _require(
        all(p.name in allowed and not p.is_symlink() for p in root.iterdir()), "Cache root contains foreign entries"
    )
    lock = root / ".owner.lock"
    _require(not lock.is_symlink(), "Cache ownership lock is a symlink")
    with lock.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        owner = root / "owner.json"
        _require(
            all(p.name in allowed and not p.is_symlink() for p in root.iterdir()), "Cache root contains foreign entries"
        )
        if owner.exists():
            _require(json.loads(owner.read_text()) == identity, "Cache root belongs to another contract")
        else:
            _require(set(p.name for p in root.iterdir()) == {".owner.lock"}, "Cache root has no ownership receipt")
            with owner.open("x") as output:
                json.dump(identity, output, sort_keys=True)
        target = root / f"rank-{rank}"
        _require(not target.exists(), "Rank cache already exists; use a fresh cache root for every run")
        target.mkdir()
    return target


def seed_rank(
    contract_path: Path | str, expected_sha256: str, cache_root: Path | str, rank: int, world_size: int
) -> dict[str, Any]:
    """Validate this worker and seed only its fresh private best-config cache.

    Call before model construction/compilation in each worker. This intentionally
    sets TORCHINDUCTOR_CACHE_DIR and TRITON_CACHE_DIR only for the calling process.
    Failure leaves a reserved directory that cannot silently be reused.
    """
    contract, identity = _load(contract_path, expected_sha256)
    _require(
        type(world_size) is int and world_size == contract["world_size"], "World size differs from compiler contract"
    )
    _require(type(rank) is int and 0 <= rank < world_size, "Rank is outside compiler contract")
    root = _root(cache_root)
    target = contract["ranks"][rank]
    device, backend = _runtime_device()
    _require(target["device"] == device, "Runtime CUDA device differs from rank contract")
    _require(target["backend_hash"] == backend, "Runtime Triton backend differs from rank contract")
    private = _reserve_rank(root, identity, rank)
    inductor, triton = private / "inductor", private / "triton"
    inductor.mkdir()
    triton.mkdir()
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(inductor)
    os.environ["TRITON_CACHE_DIR"] = str(triton)
    from torch._inductor.runtime.autotune_cache import AutotuneCache

    entries = []
    for kernel in target["kernels"]:
        generated_path = inductor / kernel["filename"][1:3] / kernel["filename"]
        meta = {
            "autotune_local_cache": True,
            "autotune_remote_cache": False,
            "is_fbcode": False,
            "backend_hash": backend,
            "coordinate_descent_tuning": False,
        }
        cache = AutotuneCache.create(meta, str(generated_path), kernel["configs_hash"])
        _require(cache is not None and cache.local_cache is not None, "Runtime local autotune cache is unavailable")
        path = Path(cache.local_cache[1])
        _require(
            path.parent == generated_path.parent and path.suffix == ".best_config", "Unexpected runtime cache location"
        )
        path.parent.mkdir(exist_ok=True)
        best = {**kernel["selected_config"], "configs_hash": kernel["configs_hash"], "found_by_coordesc": False}
        raw = json.dumps(best, sort_keys=True).encode()
        with path.open("xb") as output:
            output.write(raw)
        entries.append({**kernel, "cache_file": str(path), "cache_file_sha256": _digest(raw)})
    receipt = {
        "passed": True,
        "rank": rank,
        "world_size": world_size,
        "checkpoint_contract": identity,
        "inductor_cache": str(inductor),
        "triton_cache": str(triton),
        "device": device,
        "backend_hash": backend,
        "kernels": entries,
        "files_written": len(entries),
        "reference_modified": False,
        "copied_wrapper_or_binary": False,
        "actual_candidate_launch_selection_proven": False,
    }
    (private / "seed-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def _portable_software(software: dict[str, Any]) -> dict[str, Any]:
    result = dict(software)
    sources = software["runtime_source_sha256"]
    portable = {}
    for name in _MODULES:
        matches = [v for k, v in sources.items() if k == name or k.endswith("/" + name.replace(".", "/") + ".py")]
        _require(len(matches) == 1, "Cannot identify captured runtime module: " + name)
        portable[name] = matches[0]
    _require(len(sources) == len(portable), "Unexpected captured software modules")
    result["runtime_source_sha256"] = portable
    return result


def export_contract(capture: dict[str, Any]) -> dict[str, Any]:
    """Convert captured data without reading or executing captured source paths.

    Accept the single-process experimental v1 contract or an actual-launch bundle
    {software, ranks:[{rank, events:[...]}]}. Every event in the latter must have
    backward_completed=true. Conflicting selections cannot form a static contract.
    """
    software = _portable_software(capture["software"])
    if capture.get("schema") == "candidate-inductor-config.v1":
        kernel = capture["kernel"]
        ranks = [
            {
                "rank": 0,
                "device": kernel["device"],
                "backend_hash": kernel["backend_hash"],
                "kernels": [
                    {k: kernel[k] for k in ("filename", "source_sha256", "kernel_name")}
                    | {k: capture[k] for k in ("configs_hash", "selected_config")}
                ],
            }
        ]
    else:
        ranks = []
        for item in capture["ranks"]:
            events = item["events"]
            _require(
                events and all(e.get("backward_completed") is True and e["rank"] == item["rank"] for e in events),
                "Incomplete or incorrectly ranked actual launch events",
            )
            first = events[0]
            kernels = {}
            for event in events:
                _require(
                    event["device"] == first["device"] and event["backend_hash"] == first["backend_hash"],
                    "Device/backend changed within rank",
                )
                kernel = {
                    "filename": event["source_filename"],
                    **{k: event[k] for k in ("source_sha256", "kernel_name", "configs_hash", "selected_config")},
                }
                name = kernel["filename"]
                _require(name not in kernels or kernels[name] == kernel, "Conflicting actual selections for one kernel")
                kernels[name] = kernel
            ranks.append(
                {
                    "rank": item["rank"],
                    "device": first["device"],
                    "backend_hash": first["backend_hash"],
                    "kernels": [kernels[k] for k in sorted(kernels)],
                }
            )
    result = {"schema": SCHEMA, "world_size": len(ranks), "software": software, "ranks": ranks}
    _validate_shape(result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="CPU-only read-only contract admission")
    prepare.add_argument("--contract", type=Path, required=True)
    prepare.add_argument("--expected-sha256", required=True)
    prepare.add_argument("--cache-root", type=Path, required=True)
    export = commands.add_parser("export", help="Convert captured JSON to a portable contract")
    export.add_argument("--capture", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare_contract(args.contract, args.expected_sha256, args.cache_root)
    else:
        contract = export_contract(json.loads(args.capture.read_text(), object_pairs_hook=_pairs))
        raw = (json.dumps(contract, indent=2) + "\n").encode()
        with args.output.open("xb") as output:
            output.write(raw)
        result = {"passed": True, "manifest_sha256": _digest(raw), "world_size": contract["world_size"]}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
