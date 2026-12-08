from pathlib import Path
import subprocess

import pytest


INSTALLER = Path(__file__).resolve().parents[2] / "agents/install_claude_skill.sh"


@pytest.mark.parametrize(("canonical", "previous"), [
    ("enactive-docs", ("enactive-docs-reader", "enactive-docs-organization", "enactive-docs-spacex")),
    ("enactive-training", ("enactive-training-monitor", "enactive-training-framework-optimization")),
    ("enactive-eval", ("enactive-eval-canary", "enactive-eval-artifact-visualizer")),
])
def test_old_skill_names_install_one_bundle_and_preserve_local_files(tmp_path, canonical, previous):
    skills_root = tmp_path / "skills"
    for name in (*previous, canonical, "personal-skill"):
        directory = skills_root / name
        directory.mkdir(parents=True)
        (directory / "local-note").write_text(name)

    install = ["bash", str(INSTALLER), "--claude-home", str(tmp_path)]
    migration = subprocess.run([*install, *previous, canonical], capture_output=True, text=True, check=True)

    assert migration.stdout.count("Installed Claude skill:") == 1
    assert {path.name for path in skills_root.iterdir()} == {canonical, "personal-skill"}
    assert (skills_root / "personal-skill/local-note").read_text() == "personal-skill"
    assert (skills_root / canonical / "SKILL.md").read_bytes() == (
        INSTALLER.parent / "skills" / canonical / "SKILL.md"
    ).read_bytes()
    backups = {path: path.read_text() for path in (tmp_path / "skill-backups").rglob("local-note")}
    assert sorted(backups.values()) == sorted((*previous, canonical))

    subprocess.run([*install, previous[0]], check=True)
    assert {path: path.read_text() for path in (tmp_path / "skill-backups").rglob("local-note")} == backups
