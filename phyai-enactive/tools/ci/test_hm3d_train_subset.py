from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from tools.dagger.build_hm3d_train_subset import build_subset


def _episode(scene: str, category: str, index: int) -> dict:
    return {
        "episode_id": str(index),
        "scene_id": f"hm3d_v0.2/train/00000-{scene}/{scene}.basis.glb",
        "scene_dataset_config": "default",
        "start_position": [float(index), 0.0, float(index) / 2],
        "start_rotation": [0.0, 0.0, 0.0, 1.0],
        "info": {
            "geodesic_distance": float(index + 1),
            "euclidean_distance": float(index + 1) / 2,
            "closest_goal_object_id": index,
        },
        "start_room": f"room-{index % 2}",
        "object_category": category,
    }


def _source(tmp_path: Path) -> Path:
    root = tmp_path / "train"
    content = root / "content"
    content.mkdir(parents=True)
    maps = {
        "category_to_task_category_id": {"chair": 0, "table": 1},
        "category_to_scene_annotation_category_id": {"chair": 10, "table": 11},
    }
    for scene in ("scene-a", "scene-b"):
        episodes = [
            _episode(scene, category, category_index * 3 + index)
            for category_index, category in enumerate(("chair", "table"))
            for index in range(3)
        ]
        goals = {
            f"{scene}.basis.glb_{category}": [{"object_id": f"{scene}-{category}", "view_points": []}]
            for category in ("chair", "table")
        }
        with gzip.open(content / f"{scene}.json.gz", "wt") as stream:
            json.dump({**maps, "episodes": episodes, "goals_by_category": goals}, stream)
    return root


def _read(path: Path) -> dict:
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def test_builder_writes_one_deterministic_shard_per_scene(tmp_path):
    source = _source(tmp_path)
    first = tmp_path / "subset-a"
    second = tmp_path / "subset-b"
    manifest_a = build_subset(
        source_train=source, output=first, asset_root=tmp_path / "assets", target=4, seed="fixture"
    )
    manifest_b = build_subset(
        source_train=source, output=second, asset_root=tmp_path / "assets", target=4, seed="fixture"
    )
    assert manifest_a["selection_identity"] == manifest_b["selection_identity"]
    assert manifest_a["scene_targets"] == {"scene-a": 2, "scene-b": 2}
    assert manifest_a["category_targets"] == {"chair": 2, "table": 2}
    assert [row["output_dataset_index"] for row in manifest_a["episodes"]] == list(range(4))
    assert {row["source_scene"] for row in manifest_a["episodes"]} == {"scene-a", "scene-b"}
    assert len(manifest_a["shards"]) == 2
    for shard in manifest_a["shards"]:
        payload = _read(first / shard["file"])
        assert len(payload["episodes"]) == 2
        assert len(payload["goals_by_category"]) == 2
        for episode in payload["episodes"]:
            subset = episode["info"]["enactive_subset"]
            assert subset["selection_identity"] == manifest_a["selection_identity"]
            assert subset["source_scene"] == shard["scene"]
    root = _read(first / "train.json.gz")
    assert root["episodes"] == []
    assert root["content_scenes_path"] == "{data_path}/content/{scene}.json.gz"
    assert root["enactive_subset"]["selection_identity"] == manifest_a["selection_identity"]
    assert [
        row["info"]["enactive_subset"]["source_episode_id"]
        for row in _read(first / "content/scene-a.json.gz")["episodes"]
    ] == [
        row["info"]["enactive_subset"]["source_episode_id"]
        for row in _read(second / "content/scene-a.json.gz")["episodes"]
    ]


def test_builder_refuses_invalid_target_and_existing_output(tmp_path):
    source = _source(tmp_path)
    output = tmp_path / "subset"
    build_subset(source_train=source, output=output, asset_root=tmp_path / "assets", target=4, seed="fixture")
    with pytest.raises(FileExistsError):
        build_subset(source_train=source, output=output, asset_root=tmp_path / "assets", target=4, seed="fixture")
    with pytest.raises(ValueError, match="target"):
        build_subset(
            source_train=source,
            output=tmp_path / "too-large",
            asset_root=tmp_path / "assets",
            target=100,
            seed="fixture",
        )
