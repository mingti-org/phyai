"""Ray runtime tmpdir helpers for online RL jobs."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path


_RAY_SOCKET_PATH_LIMIT = 107
_RAY_SOCKET_SUFFIX_BUDGET = 80


@dataclass(frozen=True)
class RayTmpDir:
    """Resolved Ray tmpdir paths.

    ``storage`` is the Enactive-owned directory where files should live. ``runtime``
    is the short path passed to Ray; it may be a symlink to ``storage`` when the
    checkout/output path is too deep for AF_UNIX socket names.
    """

    storage: Path
    runtime: Path
    shortened: bool = False


def prepare_ray_tmpdir(path: str | Path) -> RayTmpDir:
    """Create a Ray tmpdir and return a socket-safe runtime path."""

    storage = _absolute_path(path)
    storage.mkdir(parents=True, exist_ok=True)
    if _socket_path_is_safe(storage):
        return RayTmpDir(storage=storage, runtime=storage)

    runtime = Path("/tmp") / f"xnr-{_stable_id(storage)}"
    if runtime.exists() or runtime.is_symlink():
        if runtime.is_symlink() and Path(os.readlink(runtime)) == storage:
            pass
        else:
            fallback = storage / "_ray_socket_tmp"
            fallback.mkdir(parents=True, exist_ok=True)
            if _socket_path_is_safe(fallback):
                return RayTmpDir(storage=storage, runtime=fallback, shortened=True)
            runtime = Path("/tmp") / f"xnr-{_stable_id(storage, salt=str(os.getpid()))}"
    if not runtime.exists():
        runtime.symlink_to(storage, target_is_directory=True)
    return RayTmpDir(storage=storage, runtime=runtime, shortened=True)


def ray_socket_path_is_safe(path: str | Path) -> bool:
    return _socket_path_is_safe(_absolute_path(path))


def _absolute_path(path: str | Path) -> Path:
    return Path(path).expanduser().absolute()


def _socket_path_is_safe(path: Path) -> bool:
    return len(str(path)) + _RAY_SOCKET_SUFFIX_BUDGET <= _RAY_SOCKET_PATH_LIMIT


def _stable_id(path: Path, *, salt: str = "") -> str:
    text = f"{path.resolve()}:{salt}"
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]


__all__ = ["RayTmpDir", "prepare_ray_tmpdir", "ray_socket_path_is_safe"]
