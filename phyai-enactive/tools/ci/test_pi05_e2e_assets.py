"""Integrity and split-isolation checks for the real-data GPU fixture."""

from io import BytesIO
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tools.ci import pi05_e2e_assets as assets
from tools.openpi import download_openpi_libero as downloader


def test_download_rejects_changed_bytes_and_removes_partial(tmp_path, monkeypatch):
    monkeypatch.setattr(downloader, "urlopen", lambda *args, **kwargs: BytesIO(b"changed upstream"))
    destination = tmp_path / "episode.parquet"
    with pytest.raises(ValueError, match="checksum mismatch"):
        assets._download("https://example.invalid/episode", destination, "0" * 64)
    assert not destination.exists()
    assert not destination.with_suffix(".parquet.partial").exists()


def test_download_rechecks_cached_bytes(tmp_path, monkeypatch):
    destination = tmp_path / "episode.parquet"
    destination.write_bytes(b"modified cached file")
    monkeypatch.setattr(downloader, "urlopen", lambda *args, **kwargs: pytest.fail("Unexpected request"))
    with pytest.raises(ValueError, match="checksum mismatch"):
        assets._download("https://example.invalid/episode", destination, "0" * 64)


def test_split_identity_and_contamination(tmp_path, monkeypatch):
    source = tmp_path / "source"
    (source / "meta").mkdir(parents=True)
    metadata = [
        {"episode_index": spec["episode_index"], "length": spec["frames"], "tasks": [assets.TASK]}
        for spec in assets.SPLITS.values()
    ]
    (source / "meta/episodes.jsonl").write_text("\n".join(json.dumps(item) for item in metadata))
    (source / "paligemma_tokenizer.model").write_bytes(b"fixture")
    for spec in assets.SPLITS.values():
        episode, frames = spec["episode_index"], spec["frames"]
        parquet = source / f"data/chunk-001/episode_{episode:06d}.parquet"
        parquet.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({
            "episode_index": [episode] * frames,
            "frame_index": list(range(frames)),
            "task_index": [31] * frames,
        }), parquet)
    hashes = {str(path.relative_to(source)): assets.sha256(path) for path in source.rglob("*") if path.is_file()}
    monkeypatch.setattr(assets, "FILE_HASHES", hashes)
    manifest = assets.prepare_assets(tmp_path)
    assert manifest["splits"]["train"]["episode_index"] != manifest["splits"]["heldout"]["episode_index"]
    assert (tmp_path / "train/meta/episodes.jsonl").read_bytes() == (source / "meta/episodes.jsonl").read_bytes()
    extra = tmp_path / "heldout/data/chunk-001/episode_001272.parquet"
    extra.write_bytes(b"leaked training episode")
    with pytest.raises(ValueError, match="contaminate heldout"):
        assets.prepare_assets(tmp_path)


@pytest.fixture
def learning_source(tmp_path, monkeypatch):
    import numpy as np

    source = tmp_path / "source"
    (source / "meta").mkdir(parents=True)
    metadata = []
    pinned = {}
    for episode, (frames, _) in assets.LEARNING_EPISODES.items():
        metadata.append({"episode_index": episode, "length": frames, "tasks": [assets.TASK]})
        offset = 1.0 if episode in assets.LEARNING_SPLITS["train"] else 10000.0
        path = assets._episode_path(source, episode)
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({
            "episode_index": [episode] * frames, "frame_index": list(range(frames)),
            "task_index": [34] * frames,
            "state": (offset + np.linspace(0, 1, frames)[:, None] + np.arange(8)).tolist(),
            "actions": (offset + np.linspace(0, 1, frames)[:, None] + np.arange(7)).tolist(),
        }), path)
        pinned[episode] = (frames, assets.sha256(path))
    (source / "meta/episodes.jsonl").write_text("\n".join(json.dumps(item) for item in metadata))
    (source / "meta/tasks.jsonl").write_text(json.dumps({"task_index": 34, "task": assets.TASK}) + "\n")
    (source / "meta/openpi_norm_stats.json").write_text('{"public_stats": "must not be used"}\n')
    (source / "paligemma_tokenizer.model").write_bytes(b"fixture")
    hashes = {
        path.relative_to(source).as_posix(): assets.sha256(path)
        for path in source.rglob("*")
        if path.is_file() and not path.is_relative_to(source / "data")
    }
    monkeypatch.setattr(assets, "FILE_HASHES", hashes)
    monkeypatch.setattr(assets, "LEARNING_EPISODES", pinned)
    monkeypatch.setattr(downloader, "urlopen", lambda *args, **kwargs: pytest.fail("Unexpected request"))
    return tmp_path


def test_complete_learning_splits_and_training_only_stats(learning_source):
    root = learning_source
    manifest = assets.prepare_learning_assets(root)
    norm_bytes = (root / "train-only-norm-stats.json").read_bytes()
    norm = json.loads(norm_bytes)["norm_stats"]
    assert norm["state"]["count"] == norm["actions"]["count"] == 3863
    # The held-out demonstration values are 10000 larger than training values.
    assert norm["actions"]["mean"] == pytest.approx([1.5 + i for i in range(7)])
    assert max(norm["state"]["q99"]) < 10
    assert [s["frames"] for s in manifest["splits"].values()] == [3863, 271, 268, 85]
    selected_ids = [i for split in manifest["splits"].values() for i in split["episode_ids"]]
    assert len(selected_ids) == len(set(selected_ids)) == 45
    assert len(manifest["splits"]["train"]["episode_ids"]) == 38
    assert {name: manifest["splits"][name]["episode_ids"] for name in ("dev", "actor_holdout", "external_holdout")} == {
        "dev": [1395, 1397, 1401], "actor_holdout": [1410, 1425, 1449], "external_holdout": [1273],
    }
    for name, split in manifest["splits"].items():
        files = sorted((root / name / "data").rglob("*.parquet"))
        assert len(files) == len(split["episode_ids"])
        assert sum(pq.ParquetFile(p).metadata.num_rows for p in files) == split["frames"]
        assert (root / name / "meta/openpi_norm_stats.json").read_bytes() == norm_bytes
        assert ((root / name / "meta/episodes.jsonl").read_bytes()
                == (root / "source/meta/episodes.jsonl").read_bytes())
    assert "public_stats" in (root / "source/meta/openpi_norm_stats.json").read_text()
    assert list(manifest["files"]) == sorted(manifest["files"])
    assert not manifest["closed_loop"]["initial_states"]["verified_local"]
    original_manifest = (root / "manifest.json").read_bytes()
    assert assets.prepare_learning_assets(root) == manifest
    assert (root / "manifest.json").read_bytes() == original_manifest
    assert (root / "train-only-norm-stats.json").read_bytes() == norm_bytes


@pytest.mark.parametrize("name", ["dev", "actor_holdout", "external_holdout"])
def test_learning_rejects_training_episode_in_holdout(learning_source, name):
    path = assets._episode_path(learning_source / name, 1272)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"leaked training example")
    with pytest.raises(ValueError, match=f"contaminate {name}"):
        assets.prepare_learning_assets(learning_source)


@pytest.mark.parametrize("corruption", ["truncated", "frame_order", "wrong_task", "nonfinite"])
@pytest.mark.parametrize("episode", [1272, 1679])
def test_learning_validates_complete_episode_values(learning_source, monkeypatch, corruption, episode):
    path = assets._episode_path(learning_source / "source", episode)
    payload = pq.read_table(path).to_pydict()
    if corruption == "truncated":
        payload = {key: values[:-1] for key, values in payload.items()}
    elif corruption == "frame_order":
        payload["frame_index"][0] = 1
    elif corruption == "wrong_task":
        payload["task_index"][0] = 35
    else:
        payload["actions"][0][0] = float("nan")
    pq.write_table(pa.table(payload), path)
    # Re-pin these test bytes so the semantic boundary is exercised separately
    # from the checksum boundary covered above.
    pinned = dict(assets.LEARNING_EPISODES)
    pinned[episode] = (pinned[episode][0], assets.sha256(path))
    monkeypatch.setattr(assets, "LEARNING_EPISODES", pinned)
    with pytest.raises(ValueError, match="identity changed|Invalid LIBERO actions"):
        assets.prepare_learning_assets(learning_source)


def test_learning_sdk_state_hash_and_partition(learning_source, monkeypatch):
    sdk = learning_source / "sdk"
    path = sdk / assets.LEARNING_INITIAL_STATES["path"]
    path.parent.mkdir(parents=True)
    path.write_bytes(b"fixed SDK fixture")
    monkeypatch.setattr(assets, "LEARNING_INITIAL_STATES", {
        **assets.LEARNING_INITIAL_STATES, "sha256": assets.sha256(path),
    })
    manifest = assets.prepare_learning_assets(learning_source, libero_root=sdk)
    closed = manifest["closed_loop"]
    assert closed["initial_states"]["verified_local"]
    assert closed["rl_collection"] + closed["development"] + closed["final"] == list(range(50))
    path.write_bytes(b"changed SDK states")
    with pytest.raises(ValueError, match="initial-state checksum mismatch"):
        assets.prepare_learning_assets(learning_source, libero_root=sdk)
