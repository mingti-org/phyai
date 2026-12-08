from __future__ import annotations

import os
from pathlib import Path

from .errors import CliError


def parse_env_pair(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise CliError(f"环境变量需要使用 KEY=VALUE 格式: {value!r}")
    key, raw = value.split("=", 1)
    key = key.strip()
    if not key:
        raise CliError(f"环境变量名不能为空: {value!r}")
    return key, raw


def read_env_file(path: str | Path) -> dict[str, str]:
    env: dict[str, str] = {}
    p = Path(path).expanduser()
    if not p.exists():
        raise CliError(f"env 文件不存在: {p}")
    for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        if text.startswith("export "):
            text = text[len("export ") :].strip()
        if "=" not in text:
            raise CliError(f"{p}:{lineno} 不是 KEY=VALUE 格式")
        key, raw = parse_env_pair(text)
        env[key] = raw.strip().strip("\"'")
    return env


def collect_extra_env(ctx, extra: dict[str, object | None] | None = None) -> dict[str, str]:
    merged: dict[str, str] = {}
    env_file = getattr(ctx, "env_file", None)
    if env_file:
        merged.update(read_env_file(env_file))
    for item in getattr(ctx, "env", []) or []:
        key, value = parse_env_pair(item)
        merged[key] = value
    for key, value in (extra or {}).items():
        if value is None:
            continue
        merged[str(key)] = str(value)
    return merged


def child_env(ctx, extra: dict[str, object | None] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env.update(collect_extra_env(ctx, extra))
    return env

