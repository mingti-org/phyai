"""Package upstream Habitat-Sim and its matching Python bindings from one build."""

import os
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory

from hatchling.builders.hooks.plugin.interface import BuildHookInterface
import pybind11


SOURCE_REVISION = "3d6d67d6deae4ab2472cc84df7a3cef1503f606d"


class HabitatBuildHook(BuildHookInterface):
    def initialize(self, version, build_data):
        source = Path(self.root).resolve().parents[2] / "outputs/cache/evtbench/habitat-sim"
        if not source.is_dir():
            raise RuntimeError(f"Prepare the Habitat-Sim checkout at {source} as described in docs/closed_loop/evtbench.md")
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
        if revision != SOURCE_REVISION:
            raise RuntimeError(f"Expected Habitat-Sim {SOURCE_REVISION} at {source}, found {revision}")
        subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], cwd=source, check=True)
        self._stage = TemporaryDirectory()
        stage = Path(self._stage.name)
        native = stage / "native"
        modules = stage / "modules"
        cmake_args = shlex.join([
            "-DUSE_SYSTEM_PYBIND11=ON",
            f"-Dpybind11_DIR={pybind11.get_cmake_dir()}",
            "-DMAGNUM_TARGET_EGL=ON",
        ])
        env = {**os.environ, "CMAKE_ARGS": cmake_args, "WITH_CUDA": "OFF"}
        command = [
            sys.executable, "setup.py", "--headless", "--bullet", "--build-type", "Release", "--no-lto", "--no-update-submodules",
            "--skip-install-magnum", "build", "--build-lib", str(modules),
            "build_ext", "--build-temp", str(native), "--parallel", os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL", "4"),
        ]
        subprocess.run(command, cwd=source, env=env, check=True)
        bindings = native / "deps/magnum-bindings/src/python"
        subprocess.run([sys.executable, "setup.py", "build", "--build-lib", str(modules)], cwd=bindings, check=True)
        build_data["pure_python"] = False
        build_data["infer_tag"] = True
        includes = build_data["force_include"]
        for module in modules.iterdir():
            includes[str(module)] = module.name
        for library in ("magnum", "corrade", "magnum-bindings", "bullet3", "pybind11"):
            directory = source / "src/deps" / library
            license_file = next(directory / name for name in ("COPYING", "LICENSE.txt", "LICENSE") if (directory / name).is_file())
            includes[str(license_file)] = f"habitat_sim/licenses/{library}.txt"
        includes[str(source / "LICENSE")] = "habitat_sim/licenses/habitat-sim.txt"

    def finalize(self, version, build_data, artifact_path):
        self._stage.cleanup()
