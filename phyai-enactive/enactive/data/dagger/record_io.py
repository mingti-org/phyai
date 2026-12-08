"""DAgger disk references are relative to the index that contains them.

Consumers work with resolved records; only the I/O boundary encodes/decodes
paths. Audit fields (model/prompt/debug paths) are deliberately not resources.
"""
from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from .utils import to_jsonable


def map_resource_paths(record: dict[str, Any], transform: Callable[[str], str]) -> dict[str, Any]:
    """Copy a record, transforming only its resource references."""
    result = dict(record)
    for key in ("image_path", "episode_sample_path", "source_record"):
        if result.get(key):
            result[key] = transform(result[key])
    if result.get("current_view_image_paths"):
        result["current_view_image_paths"] = {
            view: transform(path) for view, path in result["current_view_image_paths"].items()
        }
    if result.get("understander_image_paths"):
        result["understander_image_paths"] = [
            transform(path) for path in result["understander_image_paths"]
        ]
    return result


def relative_record(record: dict[str, Any], index: str | Path) -> dict[str, Any]:
    """Encode an internal record for this particular output index."""
    parent = Path(index).absolute().parent
    return map_resource_paths(record, lambda path: os.path.relpath(path, parent))


def resolve_record(record: dict[str, Any], index: str | Path) -> dict[str, Any]:
    """Decode a disk record once, independently of the process working directory."""
    parent = Path(index).absolute().parent
    return map_resource_paths(record, lambda path: os.path.abspath(parent / path))


def iter_record_offsets(index: str | Path, *, resolve_resources: bool = True) -> Iterator[tuple[int, dict[str, Any]]]:
    """Stream byte offsets and records; numeric-only readers can skip resource resolution."""
    with open(index, "rb") as handle:
        while True:
            offset = handle.tell()
            line = handle.readline()
            if not line:
                return
            if line.strip():
                record = json.loads(line.decode("utf-8"))
                yield offset, resolve_record(record, index) if resolve_resources else record


def iter_records(index: str | Path) -> Iterator[dict[str, Any]]:
    """Read an index into internal records with resolved resource paths."""
    for _, record in iter_record_offsets(index):
        yield record


def read_record_at(index: str | Path, offset: int) -> dict[str, Any]:
    """Read one record without retaining a file handle in a Dataset worker."""
    with open(index, "rb") as handle:
        handle.seek(offset)
        return resolve_record(json.loads(handle.readline().decode("utf-8")), index)


def append_record(index: str | Path, record: dict[str, Any]) -> None:
    with open(index, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(to_jsonable(relative_record(record, index)), ensure_ascii=False) + "\n")


def record_index_receipt(index: str | Path) -> dict[str, Any]:
    """Identify one closed session index, including an explicitly empty index."""
    index = Path(index).resolve()
    digest = hashlib.sha256()
    records = 0
    with index.open("rb") as handle:
        for line in handle:
            digest.update(line)
            if line.strip():
                json.loads(line)
                records += 1
    return {"schema": "enactive_dagger_index_v1", "index_path": str(index),
            "records": records, "sha256": digest.hexdigest()}


def validate_record_index_receipt(receipt: dict[str, Any]) -> Path:
    """Reject missing, changed or partial indexes before acknowledging an episode."""
    if not isinstance(receipt, dict) or receipt.get("schema") != "enactive_dagger_index_v1":
        raise ValueError("DAgger completion requires a committed index receipt")
    index = Path(receipt["index_path"])
    if record_index_receipt(index) != receipt:
        raise ValueError("DAgger index no longer matches its episode completion receipt")
    return index
