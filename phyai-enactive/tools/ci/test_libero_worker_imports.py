"""A symlinked checkout must not shadow the external MuJoCo package."""

import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("worker", ["libero_worker.py", "robocasa_worker.py"])
@pytest.mark.parametrize("symlinked", [False, True])
def test_worker_removes_its_real_directory_from_import_path(tmp_path, symlinked, worker):
    simulator = Path(__file__).resolve().parents[2] / "enactive" / "runtime" / "simulator"
    launch_dir = simulator / "mujoco"
    if symlinked:
        launch_dir = tmp_path / "simulator-link"
        launch_dir.symlink_to(simulator / "mujoco", target_is_directory=True)
    external = tmp_path / "external"
    external.mkdir()
    (external / "mujoco.py").write_text("external_package = True\n")
    # Python resolves the script directory, even when __file__ uses a symlink.
    code = """
import runpy, sys
sys.path[:0] = sys.argv[2:4]
runpy.run_path(sys.argv[1], run_name='worker_import_test')
import mujoco
assert mujoco.external_package
"""
    env = dict(os.environ, PYTHONPATH=str(external))
    subprocess.run(
        [sys.executable, "-c", code, str(launch_dir / worker), str(launch_dir), str(simulator)],
        env=env,
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
