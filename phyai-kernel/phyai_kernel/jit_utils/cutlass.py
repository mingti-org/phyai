"""Locate the pinned CUTLASS headers used by the SM110 JIT compiler."""

from functools import cache
from pathlib import Path
import subprocess


PACKAGE_ROOT = Path(__file__).resolve().parent.parent
CUTLASS_REVISION = (
    (PACKAGE_ROOT / "third_party/cutlass_revision.txt").read_text().strip()
)


@cache
def cutlass_include_dirs() -> tuple[str, str]:
    root = PACKAGE_ROOT / "third_party/cutlass"
    if not root.is_dir():
        root = PACKAGE_ROOT.parents[1] / "third_party/cutlass"
        hint = "Run 'git submodule update --init third_party/cutlass' in the checkout."
        if not (root / "include/cutlass/cutlass.h").is_file():
            raise RuntimeError(f"Missing pinned CUTLASS headers. {hint}")
        revision = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip()
        if revision != CUTLASS_REVISION:
            raise RuntimeError(
                f"Expected CUTLASS {CUTLASS_REVISION}, found {revision}. {hint}"
            )
        subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "diff",
                "--quiet",
                "HEAD",
                "--",
                "include",
                "tools/util/include",
            ],
            check=True,
        )
    headers, utilities = root / "include", root / "tools/util/include"
    if not (headers / "cutlass/cutlass.h").is_file() or not utilities.is_dir():
        raise RuntimeError("The installed CUTLASS headers are incomplete.")
    return str(headers), str(utilities)
