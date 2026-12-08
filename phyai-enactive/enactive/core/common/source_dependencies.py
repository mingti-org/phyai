"""Read pinned external source revisions without importing the model stack."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path


def read_pin(root: Path, name: str) -> dict[str, str]:
    try:
        import tomllib
    except ImportError:  # Python 3.10
        try:
            import tomli as tomllib
        except ImportError as exc:
            raise ValueError("Use Python 3.11+ or install tomli to read dependencies.toml.") from exc

    with (root / "dependencies.toml").open("rb") as stream:
        manifest = tomllib.load(stream)
    if name not in manifest:
        raise ValueError(f"Unknown dependency {name!r}. Available: {', '.join(manifest)}")
    pin = manifest[name]
    if not isinstance(pin, dict) or not all(isinstance(pin.get(k), str) and pin[k] for k in ("path", "url", "commit")):
        raise ValueError(f"Incomplete entry for {name} in dependencies.toml")
    path = Path(pin["path"])
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"Expected a project-relative path for {name}")
    if not re.fullmatch(r"[a-f0-9]{40}", pin["commit"]):
        raise ValueError(f"Expected a full Git commit for {name}")
    return pin


def verify_checkout(root: Path, name: str) -> Path:
    """Check the dependency's own HEAD, even when the project is inside a larger checkout."""
    pin = read_pin(root, name)
    target = root / pin["path"]
    setup = f"python scripts/fetch_deps.py {name}"
    if not (target / ".git").exists():
        raise ValueError(f"Missing {name} checkout at {target}. Run {setup}")
    result = subprocess.run(
        ["git", "-C", str(target), "rev-parse", "--show-toplevel", "HEAD"],
        capture_output=True, text=True,
    )
    if result.returncode:
        raise ValueError(f"Cannot verify {target}: {result.stderr.strip()}")
    top, head = result.stdout.rstrip("\n").splitlines()
    if Path(top).resolve() != target.resolve() or head != pin["commit"]:
        raise ValueError(f"{name} checkout at {target} must be at {pin['commit']}, found {head}")
    return target.resolve()
