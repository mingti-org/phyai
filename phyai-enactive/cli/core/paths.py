from __future__ import annotations

import os
import sys
from pathlib import Path

from .errors import CliError


def find_repo_root(start: str | os.PathLike[str] | Path | None = None) -> Path:
    base = Path(start or Path.cwd()).expanduser()
    if base.is_file():
        base = base.parent
    base = base.resolve()

    for candidate in (base, *base.parents):
        if (candidate / "pyproject.toml").exists() and (candidate / "enactive").is_dir():
            return candidate
    raise CliError(f"无法从 {base} 向上找到 Enactive 项目根目录")


def python_executable(repo: str | os.PathLike[str] | Path) -> str:
    root = Path(repo)
    candidates = (
        root / ".venv" / "Scripts" / "python.exe",
        root / ".venv" / "bin" / "python",
    )
    if os.name != "nt":
        candidates = tuple(reversed(candidates))
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return sys.executable or "python3"

