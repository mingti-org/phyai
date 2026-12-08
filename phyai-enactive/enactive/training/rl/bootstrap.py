"""Dependency bootstrap and compatibility checks for Enactive RL."""

from __future__ import annotations

import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

from enactive.core.common.source_dependencies import verify_checkout


SUPPORTED_SETUP_GROUPS = {"rl", "maniskill"}


def setup_commands(repo_root: Path, *, group: str = "rl") -> list[list[str]]:
    if group not in SUPPORTED_SETUP_GROUPS:
        raise ValueError(f"Unsupported RL dependency group: {group}")
    return [
        [sys.executable, "scripts/fetch_deps.py", "rlinf"],
        [
            "uv",
            "sync",
            "--group",
            group,
        ],
    ]


def build_setup_command(repo_root: Path, *, group: str = "rl") -> str:
    return " && ".join(shlex.join(command) for command in setup_commands(repo_root, group=group))


def run_setup(repo_root: Path, *, group: str = "rl") -> None:
    for command in setup_commands(repo_root, group=group):
        subprocess.run(command, cwd=repo_root, check=True)


def doctor_checks(repo_root: Path) -> list[dict[str, Any]]:
    root = Path(repo_root).resolve()
    rlinf = root / "third_party/RLinf"
    checks = [
        _path_check("RLinf checkout", rlinf / "rlinf/models/embodiment/base_policy.py"),
        _path_check("uv project Python", root / ".venv/bin/python", executable=True),
    ]
    if (rlinf / ".git").exists():
        checks.append(
            _command_check("RLinf clean", ["git", "-C", str(rlinf), "status", "--porcelain"], expect_empty=True)
        )
    try:
        verify_checkout(root, "rlinf")
    except (ValueError, OSError) as exc:
        checks.append({"name": "RLinf revision", "ok": False, "detail": str(exc)})
    else:
        checks.append({"name": "RLinf revision", "ok": True, "detail": "matches dependencies.toml"})
    checks.append(_api_check(root))
    return checks


def _path_check(name: str, path: Path, *, executable: bool = False) -> dict[str, Any]:
    ok = path.is_file()
    if executable:
        import os

        ok = ok and os.access(path, os.X_OK)
    return {"name": name, "ok": ok, "detail": str(path)}


def _command_check(name: str, command: list[str], *, expect_empty: bool = False, cwd: Path | None = None):
    completed = subprocess.run(command, cwd=cwd, text=True, capture_output=True, check=False)
    output = completed.stdout.strip()
    ok = completed.returncode == 0 and (not expect_empty or not output)
    return {"name": name, "ok": ok, "detail": output or completed.stderr.strip()}


def _api_check(root: Path) -> dict[str, Any]:
    if not (root / ".venv/bin/python").is_file():
        return {"name": "RLinf API", "ok": False, "detail": "run `uv run python -m cli train setup`"}
    code = (
        "import inspect;"
        "from rlinf.models import register_model;"
        "from rlinf.runners.embodied_runner import EmbodiedRunner;"
        "from rlinf.workers.actor.embodied_fsdp_actor_worker import EmbodiedFSDPActor;"
        "from rlinf.workers.env.env_worker import EnvWorker;"
        "from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker;"
        "assert 'force' in inspect.signature(register_model).parameters;"
        "assert hasattr(EmbodiedRunner, '_save_checkpoint');"
        "assert hasattr(EmbodiedFSDPActor, '_process_received_rollout_batch');"
        "assert hasattr(EnvWorker, 'env_interact_step');"
        "assert hasattr(MultiStepRolloutWorker, 'predict')"
    )
    return _command_check("RLinf API", ["uv", "run", "--group", "rl", "--no-sync", "python", "-c", code], cwd=root)


__all__ = [
    "build_setup_command",
    "doctor_checks",
    "run_setup",
    "setup_commands",
]
