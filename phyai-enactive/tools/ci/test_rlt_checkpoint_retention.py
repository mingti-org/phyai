"""Retention must not remove recovery candidates, outside data, or evidence."""

from enactive.training.rl.common.rlt_retention import prune_checkpoints


def test_retention_only_deletes_redundant_committed_regular_snapshots(tmp_path):
    root = tmp_path / "checkpoints"
    root.mkdir()
    for number in range(5):
        path = root / f"round-{number:06d}"
        path.mkdir()
        (path / "complete").write_text("three-worker-rlt-v2\n")
    (root / "round-000005.incomplete-x").mkdir()
    (root / "round-000003-candidate-x").mkdir()
    (root / "round-000006").mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "complete").write_text("three-worker-rlt-v2\n")
    (root / "round-000007").symlink_to(outside, target_is_directory=True)
    (tmp_path / "training_updates.jsonl").write_text("retained evidence\n")
    assert prune_checkpoints(root, keep_last=2) == ["round-000001", "round-000002"]
    assert (root / "round-000000").is_dir()
    assert (root / "round-000003").is_dir() and (root / "round-000004").is_dir()
    assert (root / "round-000005.incomplete-x").is_dir()
    assert (root / "round-000003-candidate-x").is_dir()
    assert (root / "round-000006").is_dir() and outside.is_dir()
    assert (tmp_path / "training_updates.jsonl").read_text() == "retained evidence\n"
    assert len((tmp_path / "checkpoint-retention.jsonl").read_text().splitlines()) == 2
    assert prune_checkpoints(root, keep_last=2) == []
