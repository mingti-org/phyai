"""Source qualification for the retained integration, without importing torch."""

import hashlib
import importlib.util
from pathlib import Path

QUALIFIED_SOURCE = {
    "models/pi05/main_pi05.py": "d40c3584075c3d1c394e0ff10ff1239623141892e61f0940dbfcb0764b17f3a6",
    "models/pi05/model_runner_pi05.py": "8a0f9bb3f37d0088c70cbf88dc142b8b4fb8ade71ac9eada4393b0dea820ff42",
    "models/pi05/scheduler_ws1_pi05.py": "e827cf7e8284d06c31234dac75e1c7aadaa1cd5a067acb0ed0a9223a417ba57e",
}
QUALIFIED_TOOLCHAIN = {"torch": "2.6", "cuda": "12.6", "triton": "3.0.0"}


def inspect_source(package_dir=None):
    """Report source matches only; this does not qualify a GPU or toolchain."""
    if package_dir is None:
        spec = importlib.util.find_spec("phyai")
        locations = None if spec is None else spec.submodule_search_locations
        if not locations:
            return {"state": "PHYAI_NOT_FOUND", "source_matches": False, "files": {}}
        package_dir = next(iter(locations))
    root = Path(package_dir)
    files = {}
    for name, expected in QUALIFIED_SOURCE.items():
        path = root / name
        actual = (
            hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        )
        files[name] = {
            "expected_sha256": expected,
            "actual_sha256": actual,
            "match": actual == expected,
        }
    matches = all(item["match"] for item in files.values())
    return {
        "state": "QUALIFIED_SOURCE" if matches else "UNQUALIFIED_SOURCE",
        "source_matches": matches,
        "files": files,
        "qualified_toolchain": QUALIFIED_TOOLCHAIN,
        "gpu_validation_performed": False,
    }


def require_qualified_source(package_dir=None):
    """Reject a changed source baseline before building or modifying a model."""
    report = inspect_source(package_dir)
    if not report["source_matches"]:
        raise RuntimeError(
            "This draft contains the retained Orin integration reference. The current PhyAI source has not been qualified for it. See examples/pi05/orin_int8/README.md and run python -m phyai_orin_int8 --check-source. No model changes or native builds were performed."
        )
    return report
