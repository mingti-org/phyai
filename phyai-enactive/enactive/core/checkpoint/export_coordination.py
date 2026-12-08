"""Filesystem coordination shared by model-owned checkpoint exporters."""

from __future__ import annotations

import shutil
import time
from pathlib import Path

from enactive.core.checkpoint.validate import checkpoint_config_path


class CheckpointExportLock:
    def __init__(self, path: Path, timeout_s: int = 7200):
        self.path = path
        self.timeout_s = timeout_s
        self.acquired = False

    def __enter__(self):
        start = time.time()
        while True:
            try:
                self.path.mkdir(parents=True)
                self.acquired = True
                return self
            except FileExistsError:
                if time.time() - start > self.timeout_s:
                    raise TimeoutError(
                        f"Timed out waiting for export lock: {self.path}"
                    )
                time.sleep(5)

    def __exit__(self, exc_type, exc, tb):
        if self.acquired:
            shutil.rmtree(self.path, ignore_errors=True)


def wait_for_checkpoint_config(path: Path, timeout_s: int = 7200) -> None:
    config_path = checkpoint_config_path(path)
    start = time.time()
    while not config_path.exists():
        if time.time() - start > timeout_s:
            raise TimeoutError(
                f"Timed out waiting for exported config.json: {config_path}"
            )
        time.sleep(5)


def require_export_argument(
    name: str,
    value: str | None,
    *,
    reason: str,
) -> str:
    if value:
        return value
    raise ValueError(f"{name} is required to {reason}")


__all__ = [
    "CheckpointExportLock",
    "require_export_argument",
    "wait_for_checkpoint_config",
]
