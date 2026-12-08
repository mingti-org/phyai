"""Filesystem exchange contract for OpenPI/Enactive lockstep training probes."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Mapping

import numpy as np


FIXTURE_CONTRACT = "enactive.openpi.pi05.lockstep-fixture.v1"
COMPACT_FIXTURE_CONTRACT = "enactive.openpi.pi05.compact-fixtures.v1"
COMPACT_SAMPLE_SIZE = 32
FIXTURE_FIELDS = (
    "input_ids",
    "attention_mask",
    "position_ids",
    "pixel_values",
    "state",
    "actions",
    "action_mask",
    "noise",
    "time",
)


def atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(dict(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, path)


def append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(dict(payload), sort_keys=True) + "\n")
        stream.flush()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compact_array_sample(
    array: np.ndarray,
    *,
    sample_size: int = COMPACT_SAMPLE_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    value = np.asarray(array)
    if value.size < 1:
        raise ValueError("Cannot sample an empty lockstep tensor")
    if sample_size < 1:
        raise ValueError("sample_size must be positive")
    flat = value.reshape(-1)
    count = min(int(sample_size), int(flat.size))
    indices = np.unique(np.linspace(0, int(flat.size) - 1, num=count, dtype=np.int64))
    return indices, np.asarray(flat[indices])


def compact_fixture_samples(
    arrays: Mapping[str, np.ndarray],
    *,
    update_step: int,
    sample_size: int = COMPACT_SAMPLE_SIZE,
) -> dict[str, np.ndarray]:
    missing = sorted(set(FIXTURE_FIELDS) - set(arrays))
    extra = sorted(set(arrays) - set(FIXTURE_FIELDS))
    if missing or extra:
        raise ValueError(f"Invalid compact fixture fields: missing={missing}, extra={extra}")
    samples: dict[str, np.ndarray] = {}
    for name in FIXTURE_FIELDS:
        indices, values = compact_array_sample(arrays[name], sample_size=sample_size)
        prefix = f"step_{int(update_step):06d}__{name}"
        samples[f"{prefix}__indices"] = indices
        samples[f"{prefix}__values"] = values
    return samples


def write_compact_fixture_evidence(
    output_dir: Path,
    *,
    manifests: list[Mapping[str, Any]],
    samples: Mapping[str, np.ndarray],
    sample_size: int = COMPACT_SAMPLE_SIZE,
) -> dict[str, Any]:
    archive = output_dir / "fixture_samples.npz"
    atomic_npz(archive, samples)
    payload = {
        "contract": COMPACT_FIXTURE_CONTRACT,
        "num_steps": len(manifests),
        "sample_size": int(sample_size),
        "fields": list(FIXTURE_FIELDS),
        "archive": {"filename": archive.name, "sha256": sha256_file(archive)},
        "steps": [dict(manifest) for manifest in manifests],
    }
    atomic_json(output_dir / "fixture_contracts.json", payload)
    return payload


def fixture_directory(exchange_dir: Path, update_step: int) -> Path:
    return exchange_dir / f"fixture-{int(update_step):06d}"


def acknowledgement_path(exchange_dir: Path, update_step: int) -> Path:
    return exchange_dir / "enactive" / f"step-{int(update_step):06d}.json"


def publish_fixture(
    exchange_dir: Path,
    *,
    update_step: int,
    arrays: Mapping[str, np.ndarray],
) -> tuple[Path, dict[str, Any]]:
    missing = sorted(set(FIXTURE_FIELDS) - set(arrays))
    extra = sorted(set(arrays) - set(FIXTURE_FIELDS))
    if missing or extra:
        raise ValueError(f"Invalid lockstep fixture fields: missing={missing}, extra={extra}")
    batch_sizes = {int(np.asarray(arrays[name]).shape[0]) for name in FIXTURE_FIELDS}
    if len(batch_sizes) != 1:
        raise ValueError(f"Lockstep fixture batch dimensions disagree: {sorted(batch_sizes)}")

    exchange_dir.mkdir(parents=True, exist_ok=True)
    target = fixture_directory(exchange_dir, update_step)
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Lockstep fixture already exists: {target}")
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    temporary.mkdir()
    metadata: dict[str, Any] = {}
    try:
        for name in FIXTURE_FIELDS:
            array = np.ascontiguousarray(np.asarray(arrays[name]))
            path = temporary / f"{name}.npy"
            np.save(path, array, allow_pickle=False)
            metadata[name] = {
                "dtype": str(array.dtype),
                "shape": list(array.shape),
                "sha256": sha256_file(path),
            }
        manifest = {
            "contract": FIXTURE_CONTRACT,
            "update_step": int(update_step),
            "global_batch_size": batch_sizes.pop(),
            "arrays": metadata,
        }
        atomic_json(temporary / "manifest.json", manifest)
        os.replace(temporary, target)
    except Exception:
        for child in temporary.glob("*"):
            child.unlink(missing_ok=True)
        temporary.rmdir()
        raise
    return target, manifest


def load_fixture_manifest(path: Path, *, update_step: int, verify_hashes: bool) -> dict[str, Any]:
    manifest_path = path / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid lockstep fixture manifest: {manifest_path}") from exc
    if not isinstance(manifest, dict) or manifest.get("contract") != FIXTURE_CONTRACT:
        raise ValueError(f"Unsupported lockstep fixture contract: {manifest_path}")
    if int(manifest.get("update_step", -1)) != int(update_step):
        raise ValueError(
            f"Lockstep fixture step mismatch: expected={update_step}, actual={manifest.get('update_step')}"
        )
    arrays = manifest.get("arrays")
    if not isinstance(arrays, dict) or set(arrays) != set(FIXTURE_FIELDS):
        raise ValueError(f"Invalid lockstep fixture array manifest: {manifest_path}")
    for name in FIXTURE_FIELDS:
        path_i = path / f"{name}.npy"
        if not path_i.is_file():
            raise FileNotFoundError(path_i)
        array = np.load(path_i, mmap_mode="r", allow_pickle=False)
        expected = arrays[name]
        if list(array.shape) != expected.get("shape") or str(array.dtype) != expected.get("dtype"):
            raise ValueError(f"Lockstep fixture array metadata mismatch: {path_i}")
        if verify_hashes and sha256_file(path_i) != expected.get("sha256"):
            raise ValueError(f"Lockstep fixture SHA256 mismatch: {path_i}")
    return manifest


def load_fixture_slice(path: Path, *, start: int, stop: int) -> dict[str, np.ndarray]:
    if start < 0 or stop <= start:
        raise ValueError(f"Invalid fixture slice [{start}:{stop}]")
    result: dict[str, np.ndarray] = {}
    for name in FIXTURE_FIELDS:
        array = np.load(path / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        if stop > int(array.shape[0]):
            raise ValueError(f"Fixture slice [{start}:{stop}] exceeds {name} batch={array.shape[0]}")
        result[name] = np.array(array[start:stop], copy=True)
    return result


def wait_for_path(
    path: Path,
    *,
    timeout_seconds: float,
    poll_seconds: float = 0.25,
    peer_failure_path: Path | None = None,
) -> None:
    deadline = time.monotonic() + float(timeout_seconds)
    while not path.exists():
        if peer_failure_path is not None and peer_failure_path.is_file():
            raise RuntimeError(peer_failure_path.read_text(encoding="utf-8", errors="replace"))
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting for lockstep artifact: {path}")
        time.sleep(float(poll_seconds))


__all__ = [
    "COMPACT_FIXTURE_CONTRACT",
    "COMPACT_SAMPLE_SIZE",
    "FIXTURE_CONTRACT",
    "FIXTURE_FIELDS",
    "acknowledgement_path",
    "append_jsonl",
    "atomic_json",
    "atomic_npz",
    "compact_array_sample",
    "compact_fixture_samples",
    "fixture_directory",
    "load_fixture_manifest",
    "load_fixture_slice",
    "publish_fixture",
    "sha256_file",
    "wait_for_path",
    "write_compact_fixture_evidence",
]
