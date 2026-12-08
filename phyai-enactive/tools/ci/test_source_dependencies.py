"""Exercise the dependency installer with real Git objects and no network."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


class SourceDependencyTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "harness"
        for name in ("scripts/fetch_deps.py", "enactive/core/common/source_dependencies.py"):
            destination = self.root / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, destination)

        self.upstream = Path(temporary.name) / "upstream"
        self.upstream.mkdir()
        self.git(self.upstream, "init", "--quiet")
        self.git(self.upstream, "config", "commit.gpgsign", "false")
        self.git(self.upstream, "config", "user.name", "Dependency test")
        self.git(self.upstream, "config", "user.email", "test@example.invalid")
        self.git(self.upstream, "commit", "--quiet", "--allow-empty", "-m", "locked")
        self.pin = self.git(self.upstream, "rev-parse", "HEAD")
        self.git(self.upstream, "commit", "--quiet", "--allow-empty", "-m", "new tip")
        self.manifest = self.root / "dependencies.toml"
        self.manifest.write_text(
            f'[fixture]\npath = "benchmarks/fixture"\nurl = "{self.upstream.as_uri()}"\ncommit = "{self.pin}"\n',
            encoding="utf-8",
        )
        self.target = self.root / "benchmarks" / "fixture"

    @staticmethod
    def git(path, *args):
        return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()

    def run_cli(self, *args, success=True, env=None):
        result = subprocess.run(
            [sys.executable, str(self.root / "scripts/fetch_deps.py"), *args],
            capture_output=True, text=True, env=env,
        )
        self.assertEqual(result.returncode == 0, success, result.stderr)
        return result

    def test_fetch_old_pin_into_empty_directory_and_repeat(self):
        self.target.mkdir(parents=True)
        self.assertEqual(self.run_cli("--print-commit", "fixture").stdout.strip(), self.pin)
        self.run_cli("fixture")
        self.assertEqual(self.git(self.target, "rev-parse", "HEAD"), self.pin)
        self.run_cli("--check", "fixture")
        self.run_cli("fixture")
        self.assertEqual(self.git(self.target, "rev-parse", "HEAD"), self.pin)

    def test_dirty_checkout_is_preserved(self):
        self.run_cli("fixture")
        note = self.target / "local.txt"
        note.write_text("keep me", encoding="utf-8")
        self.run_cli("fixture", success=False)
        self.assertEqual(note.read_text(encoding="utf-8"), "keep me")
        self.assertEqual(self.git(self.target, "rev-parse", "HEAD"), self.pin)

    def test_wrong_revision_is_preserved(self):
        subprocess.run(["git", "clone", "--quiet", str(self.upstream), str(self.target)], check=True)
        head = self.git(self.target, "rev-parse", "HEAD")
        self.run_cli("fixture", success=False)
        self.run_cli("--check", "fixture", success=False)
        self.assertEqual(self.git(self.target, "rev-parse", "HEAD"), head)

    def test_recursive_fetch_checks_out_the_dependency_own_submodule(self):
        child = self.upstream.parent / "child"
        subprocess.run(["git", "clone", "--quiet", str(self.upstream), str(child)], check=True)
        self.git(self.upstream, "-c", "protocol.file.allow=always", "submodule", "add", child.as_uri(), "nested")
        self.git(self.upstream, "commit", "--quiet", "-m", "add nested checkout")
        parent_pin = self.git(self.upstream, "rev-parse", "HEAD")
        self.manifest.write_text(self.manifest.read_text().replace(self.pin, parent_pin))
        git_env = {**os.environ, "GIT_ALLOW_PROTOCOL": "file"}
        self.run_cli("fixture", env=git_env)
        self.assertFalse((self.target / "nested/.git").exists())
        self.run_cli("--recursive", "fixture", env=git_env)
        self.assertTrue((self.target / "nested/.git").is_file())
        self.assertEqual(self.git(self.target / "nested", "rev-parse", "HEAD"), self.git(child, "rev-parse", "HEAD"))

    def test_failed_fetch_and_unknown_name_do_not_create_a_checkout(self):
        self.manifest.write_text(self.manifest.read_text().replace(self.pin, "a" * 40))
        self.run_cli("unknown", success=False)
        self.run_cli("fixture", success=False)
        self.assertEqual(list(self.target.parent.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
