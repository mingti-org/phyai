"""Local, pinned Git checkout for benchmark and DAgger CLI tests."""
from pathlib import Path
import subprocess

NAVBENCH_PATH = Path("benchmarks/UE-Navigation-Benchmark")


def pin_navbench_checkout(repo: Path) -> None:
    checkout = repo / NAVBENCH_PATH
    git = ["git", "-C", str(checkout)]
    subprocess.run([*git, "init", "--quiet"], check=True)
    subprocess.run([*git, "add", "pyproject.toml", "configs"], check=True)
    subprocess.run([
        *git, "-c", "user.name=Test", "-c", "user.email=test@example.org",
        "-c", "commit.gpgsign=false", "commit", "--quiet", "-m", "NavBench fixture",
    ], check=True)
    commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    url = "https://example.org/NavBench.git"
    subprocess.run([*git, "remote", "add", "origin", url], check=True)
    (repo / "dependencies.toml").write_text(
        f'[navbench]\nurl = "{url}"\npath = "{NAVBENCH_PATH.as_posix()}"\ncommit = "{commit}"\n',
        encoding="utf-8",
    )
