"""Fetch selected Enactive source dependencies at their locked commits."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from enactive.core.common.source_dependencies import read_pin, verify_checkout


def fetch(root: Path, name: str, recursive: bool = False) -> None:
    pin = read_pin(root, name)
    target = root / pin["path"]
    if target.is_symlink() or not target.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Refusing to write outside the project or replace a symlink: {target}")
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        verify_checkout(root, name)
        status = subprocess.check_output(
            ["git", "-C", str(target), "status", "--porcelain", "--ignore-submodules=none"], text=True,
        )
        if status.strip():
            raise ValueError(f"Local changes in {target}. Kept the checkout untouched.")
        if recursive:
            subprocess.run(["git", "-C", str(target), "submodule", "update", "--init", "--recursive"], check=True)
        print(f"{name}: already at {pin['commit']}")
        return

    target.parent.mkdir(parents=True, exist_ok=True)
    # Publish only a fully populated checkout; failed transfers leave the destination alone.
    with TemporaryDirectory(prefix=f".{name}-", dir=target.parent) as tmp:
        checkout = Path(tmp) / "repo"
        subprocess.run(["git", "init", "--quiet", str(checkout)], check=True)
        git = ["git", "-C", str(checkout)]
        subprocess.run([*git, "remote", "add", "origin", pin["url"]], check=True)
        subprocess.run([*git, "fetch", "--quiet", "--depth=1", "origin", pin["commit"]], check=True)
        subprocess.run([*git, "checkout", "--quiet", "--detach", pin["commit"]], check=True)
        if recursive:
            subprocess.run([*git, "submodule", "update", "--init", "--recursive"], check=True)
        if target.is_dir() and not target.is_symlink() and not any(target.iterdir()):
            target.rmdir()
        checkout.rename(target)
    print(f"{name}: installed {pin['commit']} at {target}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="verify each installed checkout without downloading")
    modes.add_argument("--print-commit", action="store_true", help="print the locked commit for each name")
    modes.add_argument("--recursive", action="store_true", help="also initialize submodules owned by the dependency")
    parser.add_argument("names", metavar="NAME", nargs="+", help="dependency keys from dependencies.toml")
    args = parser.parse_args()
    try:
        for name in args.names:
            if args.print_commit:
                print(read_pin(ROOT, name)["commit"])
            elif args.check:
                print(f"{name}: verified {verify_checkout(ROOT, name)}")
            else:
                fetch(ROOT, name, args.recursive)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
