import glob
import gzip
import hashlib
import json
from pathlib import Path
import shutil

import pytest

from tools.dagger.finalize_ovon_train_subset import finalize_subset
from enactive.runtime.simulator.ovon_worker import _collection_scene_config


def _gzip_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        json.dump(value, stream)


def _fixture(
    root: Path,
    *,
    scene_counts: tuple[int, ...] | None = None,
    algorithm: str = "scene_then_category_balanced_farthest_start",
) -> None:
    if scene_counts is None:
        scene_counts = (138,) * 135 + (137,) * 10
    selected_scenes = []
    total = 0
    for scene_index, count in enumerate(scene_counts):
        scene = f"scene{scene_index:03d}"
        episodes = []
        selected = []
        for episode_index in range(count):
            episode_id = str(episode_index)
            category = f"category{episode_index % 3}"
            episodes.append(
                {
                    "episode_id": episode_id,
                    "scene_id": f"hm3d/train/00000-{scene}/{scene}.basis.glb",
                    "object_category": category,
                    "children_object_categories": [],
                }
            )
            selected.append({"episode_id": episode_id, "object_category": category})
        total += count
        _gzip_json(
            root / "train" / f"{scene}.json.gz",
            {
                "episodes": episodes,
                "goals_by_category": {},
                "category_to_task_category_id": {},
                "category_to_scene_annotation_category_id": {},
            },
        )
        selected_scenes.append(
            {
                "scene_key": scene,
                "selected_episode_count": count,
                "episodes": selected,
            }
        )
    _gzip_json(
        root / "selection.json.gz",
        {
            "schema_version": 1,
            "selected_episode_count": total,
            "seed": 20260917,
            "algorithm": algorithm,
            "scenes": selected_scenes,
        },
    )
    (root / "summary.json").write_text(
        json.dumps(
            {
                "selected_episode_count": total,
                "source_scene_count": len(scene_counts),
                "seed": 20260917,
            }
        )
    )


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_finalize_existing_ovon_selection_is_deterministic_and_non_destructive(tmp_path):
    _fixture(tmp_path)
    originals = {
        path: _digest(path)
        for path in [tmp_path / "selection.json.gz", tmp_path / "summary.json", *sorted((tmp_path / "train").glob("*.gz"))]
    }
    first = finalize_subset(tmp_path)
    second = finalize_subset(tmp_path)
    assert first == second
    assert first["target"] == 20_000
    assert first["scene_count"] == 145
    assert [row["output_dataset_index"] for row in first["episodes"]] == list(range(20_000))
    assert all(_digest(path) == digest for path, digest in originals.items())
    assert {path.name for path in tmp_path.iterdir() if path.is_file()} == {
        "selection.json.gz",
        "summary.json",
        "train.json.gz",
        "hm3d_train_basis.scene_dataset_config.json",
        "manifest.json",
    }


def test_finalize_accepts_a_different_positive_train_subset(tmp_path):
    _fixture(tmp_path, scene_counts=(2, 3), algorithm="user_constructed_subset_v1")
    manifest = finalize_subset(tmp_path)
    assert manifest["target"] == 5
    assert manifest["scene_count"] == 2
    assert [row["output_dataset_index"] for row in manifest["episodes"]] == list(range(5))
    assert [row["instruction"] for row in manifest["episodes"]] == [
        "Find a category0.", "Find a category1.",
        "Find a category0.", "Find a category1.", "Find a category2.",
    ]


def test_finalize_refuses_conflicting_frozen_output(tmp_path):
    _fixture(tmp_path)
    (tmp_path / "manifest.json").write_text("different")
    with pytest.raises(FileExistsError, match="non-matching frozen artifacts"):
        finalize_subset(tmp_path)


def test_subset_can_move_between_hosts_without_rewriting_artifacts(tmp_path):
    source = tmp_path / "host_a" / "subset"
    destination = tmp_path / "host_b" / "subset"
    _fixture(source, scene_counts=(1,))
    manifest = finalize_subset(source)
    shutil.copytree(source, destination)
    before = {p.relative_to(destination): _digest(p) for p in destination.rglob("*") if p.is_file()}
    assert finalize_subset(destination) == manifest
    for host, subset in (("host_a", source), ("host_b", destination)):
        scenes = tmp_path / host / "assets"
        stage = scenes / "hm3d/train/00000-scene000000/scene000000.basis.glb"
        stage.parent.mkdir(parents=True)
        stage.touch()
        config = _collection_scene_config(subset / manifest["scene_dataset_config"], scenes)
        assert glob.glob(config["stages"]["paths"][".glb"][0]) == [str(stage)]
        assert config["stages"]["default_attributes"]["up"] == [0, 0, 1]
        assert config["scene_instances"]["paths"][".json"][0].startswith(str(scenes))
    assert all(_digest(destination / p) == digest for p, digest in before.items())


def test_finalize_rejects_selection_shard_identity_mismatch(tmp_path):
    _fixture(tmp_path)
    shard = tmp_path / "train" / "scene000.json.gz"
    with gzip.open(shard, "rt", encoding="utf-8") as stream:
        payload = json.load(stream)
    payload["episodes"][0]["object_category"] = "different"
    _gzip_json(shard, payload)
    with pytest.raises(ValueError, match="identity/category mismatch"):
        finalize_subset(tmp_path)
