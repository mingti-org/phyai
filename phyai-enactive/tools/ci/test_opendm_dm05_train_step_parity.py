from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_ROOT = REPO_ROOT / "tools/ci/fixtures/opendm_dm05_train_step_v1"
RUNNER = REPO_ROOT / "tools/opendm/check_dm05_train_step_parity.py"
OFFICIAL_COMMIT = "c4762fed95e430bf14e86beed73166b8dd18b094"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def test_opendm_dm05_tiny_training_step_matches_official_golden(tmp_path: Path) -> None:
    manifest = json.loads((GOLDEN_ROOT / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["official_commit"] == OFFICIAL_COMMIT
    for relative_path, expected_hash in manifest["sha256"].items():
        assert _sha256(GOLDEN_ROOT / relative_path) == expected_hash

    work_dir = tmp_path / "opendm-parity"
    shutil.copytree(GOLDEN_ROOT, work_dir)
    common = [
        str(RUNNER),
        "--work-dir",
        str(work_dir),
        "--atol",
        "5e-7",
        "--rtol",
        "1e-6",
    ]
    subprocess.run(
        [sys.executable, *common, "--stage", "enactive"],
        cwd=REPO_ROOT,
        check=True,
    )
    subprocess.run(
        [sys.executable, *common, "--stage", "compare"],
        cwd=REPO_ROOT,
        check=True,
    )

    report = json.loads((work_dir / "report.json").read_text(encoding="utf-8"))
    assert report["passed"] is True
    assert report["first_difference"] is None
    # The official and Enactive stages intentionally run under separate
    # environments. Their pinned reference tensors can differ by a few ulps
    # across CPU/CUDA and transformer releases; the parity runner already
    # applies the explicit tolerances above to every activation, parameter and
    # gradient comparison.
    loss_delta = abs(report["losses"]["official"] - report["losses"]["enactive"])
    assert loss_delta <= 5e-7 + 1e-6 * abs(report["losses"]["official"])
    assert all(item["passed"] for item in report["comparisons"].values())
