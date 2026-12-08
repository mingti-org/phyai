"""Path handling for subprocess executables."""

from __future__ import annotations

import os
from pathlib import Path


def resolve_executable(base_dir: Path, value: str | os.PathLike[str]) -> Path:
    """Return an absolute executable path without dereferencing venv symlinks."""
    path = Path(value).expanduser()
    candidate = path if path.is_absolute() else base_dir / path
    return Path(os.path.abspath(candidate))


__all__ = ["resolve_executable"]
