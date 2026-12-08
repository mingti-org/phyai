from __future__ import annotations

import shlex
import subprocess
from pathlib import Path

from .env import child_env, collect_extra_env
from .output import emit


_CREDENTIAL_ENV_SUFFIXES = (
    "_ACCESS_KEY",
    "_API_KEY",
    "_PASSWORD",
    "_PRIVATE_KEY",
    "_SECRET",
    "_TOKEN",
)


def quote_cmd(cmd: list[str | Path]) -> str:
    return " ".join(shlex.quote(str(part)) for part in cmd)


def run_process(
    ctx,
    cmd: list[str | Path],
    *,
    env: dict[str, object | None] | None = None,
    cwd: str | Path | None = None,
) -> int:
    cwd_path = Path(cwd or ctx.repo)
    dry_run = bool(getattr(ctx, "dry_run", False))
    if dry_run or getattr(ctx, "print_cmd", False):
        display_env = {
            key: "<redacted>" if value and f"_{key.upper()}".endswith(_CREDENTIAL_ENV_SUFFIXES) else value
            for key, value in collect_extra_env(ctx, env).items()
        }
        printable = {
            "cwd": cwd_path,
            "command": [str(part) for part in cmd],
            "env": display_env,
            "dry_run": dry_run,
        }
        text_lines = [f"cwd: {cwd_path}"]
        if display_env:
            text_lines.append("env:")
            text_lines.extend(f"  {key}={value}" for key, value in sorted(display_env.items()))
        text_lines.append(f"cmd: {quote_cmd(cmd)}")
        emit(ctx, printable, "\n".join(text_lines))
    if dry_run:
        return 0
    completed = subprocess.run(
        [str(part) for part in cmd],
        cwd=str(cwd_path),
        env=child_env(ctx, env),
        check=False,
    )
    return int(completed.returncode)

