from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping
from pathlib import Path, PurePath
from typing import Any

from enactive.core.common.json_utils import atomic_write_path


def fsync_checkpoint_directory(path: str | Path) -> None:
    path = Path(path)
    if os.name != "posix":
        return
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def write_checkpoint_json(
    path: str | Path,
    payload: Mapping[str, Any],
    *,
    default: Callable[[Any], Any] | None = None,
    sort_keys: bool = False,
    sync_directory: bool = True,
) -> None:
    """Atomically replace one JSON artifact; callers own schema and publish order."""

    path = Path(path)
    with atomic_write_path(path) as temporary:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(dict(payload), stream, indent=2, default=default, sort_keys=sort_keys, ensure_ascii=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
    if sync_directory:
        fsync_checkpoint_directory(path.parent)


def revoke_checkpoint_completion_record(
    checkpoint_dir: str | Path,
    *,
    manifest_filename: str,
) -> Path:
    """Begin an in-place artifact publication by revoking its old completion record."""

    if (
        not manifest_filename
        or PurePath(manifest_filename).name != manifest_filename
        or "/" in manifest_filename
        or "\\" in manifest_filename
    ):
        raise ValueError(
            "Checkpoint completion record must be a checkpoint-local filename, "
            f"got {manifest_filename!r}"
        )

    root = Path(checkpoint_dir).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    completion_record = root / manifest_filename
    completion_record.unlink(missing_ok=True)
    fsync_checkpoint_directory(root)
    return root


def raise_checkpoint_publication_error(
    error: Exception | None,
    *,
    operation: str = "Checkpoint publication",
) -> None:
    """Propagate a writer failure to all ranks before publication continues."""

    from torch import distributed

    if distributed.is_available() and distributed.is_initialized():
        failures: list[str | None] = [None] * distributed.get_world_size()
        distributed.all_gather_object(
            failures, None if error is None else f"{type(error).__name__}: {error}"
        )
        if error is None and any(failures):
            raise RuntimeError(f"{operation} failed on peer ranks: {failures}")
    if error is not None:
        raise error


__all__ = [
    "fsync_checkpoint_directory",
    "raise_checkpoint_publication_error",
    "revoke_checkpoint_completion_record",
    "write_checkpoint_json",
]
