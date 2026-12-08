"""Pipe lifecycle shared by isolated native environment workers."""

from __future__ import annotations

import multiprocessing
import os
from pathlib import Path
import subprocess
from typing import Any


class NativeWorkerProcess:
    """Private stdlib Pipe shared only with this client's native subprocess."""

    def __init__(
        self, python: Path, options: dict[str, Any], *, worker_script: Path | None = None,
        worker_module: str | None = None,
        worker_args: tuple[str, ...] = (), cwd: Path | None = None,
        environment: dict[str, str] | None = None,
    ) -> None:
        if (worker_script is None) == (worker_module is None):
            raise ValueError("Specify exactly one native worker script or module")
        entrypoint = ["-m", worker_module] if worker_module is not None else [str(worker_script)]
        self._pipe, child = multiprocessing.Pipe()
        if environment is None:
            environment = os.environ.copy()
            environment.pop("PYTHONPATH", None)
        else:
            environment = dict(environment)
        environment.update(PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
        try:
            self._process = subprocess.Popen(
                [str(python), *entrypoint, "--rpc-fd", str(child.fileno()), *worker_args],
                pass_fds=(child.fileno(),), env=environment, cwd=cwd or Path(__file__).resolve().parents[3],
            )
        except BaseException:
            self._pipe.close()
            raise
        finally:
            child.close()
        try:
            self.hello = self.request({"command": "initialize", **options})
        except BaseException:
            self.close()
            raise

    def request(self, command: dict[str, Any]) -> dict[str, Any]:
        # Habitat owns episode termination. A slow reset/render must not create
        # an extra wall-clock failure; EOF still reports an exited native worker.
        self._pipe.send(command)
        response = self._pipe.recv()
        if not isinstance(response, dict):
            raise RuntimeError("Native worker response must be a mapping")
        if "error" in response:
            raise RuntimeError(response["error"])
        return response

    def close(self) -> None:
        # EOF asks the worker to close Env; terminate only this owned process if stuck.
        self._pipe.close()
        try:
            self._process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._process.terminate()
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
