from __future__ import annotations

import subprocess
import sys

import pytest

from enactive.core.checkpoint.training_lifecycle import classify_checkpoint_layout


@pytest.mark.parametrize("layout", ["missing", "plain", "fsdp", "deepspeed"])
def test_layout_classifier_matches_command_without_changing_files(tmp_path, layout) -> None:
    checkpoint = tmp_path / "checkpoint-12"
    if layout != "missing":
        checkpoint.mkdir()
    if layout == "fsdp":
        (checkpoint / "pytorch_model_fsdp_0").mkdir()
    elif layout == "deepspeed":
        (checkpoint / "global_step12").mkdir()
        (checkpoint / "latest").write_text("global_step12\n")
    before = sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*"))

    assert classify_checkpoint_layout(checkpoint, expected_global_step=12) == layout
    result = subprocess.run(
        [sys.executable, "-m", "enactive.core.checkpoint.training_lifecycle", "layout", str(checkpoint), "12"],
        check=True, capture_output=True, text=True,
    )

    assert result.stdout.strip() == layout
    assert sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*")) == before


@pytest.mark.parametrize("invalid", ["foreign", "linked_tag", "linked_latest", "stale_latest", "orphan_latest", "mixed"])
def test_layout_rejects_ambiguous_or_nonlocal_state(tmp_path, invalid) -> None:
    checkpoint = tmp_path / "checkpoint-12"
    checkpoint.mkdir()
    if invalid == "foreign":
        (checkpoint / "global_step11").mkdir()
    elif invalid == "linked_tag":
        (checkpoint / "global_step12").symlink_to(tmp_path / "missing")
    elif invalid == "linked_latest":
        (checkpoint / "latest").symlink_to(tmp_path / "missing")
    elif invalid == "orphan_latest":
        (checkpoint / "latest").write_text("global_step12\n")
    else:
        (checkpoint / "global_step12").mkdir()
        if invalid == "stale_latest":
            (checkpoint / "latest").write_text("global_step11\n")
        else:
            (checkpoint / "optimizer_0").mkdir()

    with pytest.raises(ValueError):
        classify_checkpoint_layout(checkpoint, expected_global_step=12)


def test_layout_does_not_follow_linked_checkpoint(tmp_path) -> None:
    target = tmp_path / "target"
    target.mkdir()
    (target / "global_step12").mkdir()
    checkpoint = tmp_path / "checkpoint-12"
    checkpoint.symlink_to(target, target_is_directory=True)

    assert classify_checkpoint_layout(checkpoint, expected_global_step=12) == "missing"
