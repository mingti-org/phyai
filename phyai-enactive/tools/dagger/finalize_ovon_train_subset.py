#!/usr/bin/env python3
"""Freeze an existing scene-sharded OVON train selection for DAgger collection."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from enactive.runtime.simulator.objectnav_instruction import objectnav_instruction


SCHEMA = "ovon_train_subset_v1"


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def _gzip_bytes(value: Any) -> bytes:
    import io

    buffer = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buffer, mtime=0) as stream:
        stream.write(_canonical_bytes(value))
    return buffer.getvalue()


def _read_json(path: Path) -> dict[str, Any]:
    with (gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else path.open(encoding="utf-8")) as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _train_scene_config() -> dict[str, Any]:
    # Resolved against the runtime --ovon-scenes-dir, never the subset location.
    pattern = "hm3d/train/[0-9][0-9][0-9][0-9][0-9]-???????????"
    return {
        "stages": {
            "paths": {".glb": [pattern + "/*.basis.glb"]},
            "default_attributes": {
                "shader_type": "flat",
                "up": [0, 0, 1],
                "front": [0, 1, 0],
                "origin": [0, 0, 0],
            },
        },
        "objects": {},
        "light_setups": {},
        "scene_instances": {
            "default_attributes": {"default_lighting": "no_lights"},
            "paths": {".json": [pattern + "/*.basis.scene_instance.json"]},
        },
    }


def _write_frozen(path: Path, content: bytes) -> None:
    if path.exists():
        if path.read_bytes() != content:
            raise FileExistsError(f"refusing to replace non-matching frozen artifact: {path}")
        return
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    try:
        temporary.write_bytes(content)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def finalize_subset(subset_root: Path) -> dict[str, Any]:
    subset_root = Path(subset_root).resolve()
    selection_path = subset_root / "selection.json.gz"
    summary_path = subset_root / "summary.json"
    selection = _read_json(selection_path)
    summary = _read_json(summary_path)
    scenes = selection.get("scenes")
    selected_episode_count = selection.get("selected_episode_count")
    if (
        selection.get("schema_version") != 1
        or not isinstance(selection.get("algorithm"), str)
        or not str(selection.get("algorithm", "")).strip()
        or type(selected_episode_count) is not int
        or selected_episode_count <= 0
        or not isinstance(scenes, list)
        or not scenes
    ):
        raise ValueError("unsupported OVON selection contract")
    if (
        summary.get("selected_episode_count") != selected_episode_count
        or summary.get("source_scene_count") != len(scenes)
        or int(summary.get("seed", -1)) != int(selection.get("seed", -2))
    ):
        raise ValueError("OVON selection and summary disagree")

    scene_rows: list[dict[str, Any]] = []
    manifest_episodes: list[dict[str, Any]] = []
    category_maps: dict[str, Any] | None = None
    global_index = 0
    seen_scenes: set[str] = set()
    seen_identities: set[tuple[str, str]] = set()
    if not all(isinstance(item, dict) for item in scenes):
        raise ValueError("OVON selection contains an invalid scene row")
    for selected_scene in sorted(scenes, key=lambda item: str(item.get("scene_key", ""))):
        scene = str(selected_scene.get("scene_key", ""))
        if not scene or scene in seen_scenes:
            raise ValueError("OVON selection contains a missing or duplicate scene")
        seen_scenes.add(scene)
        shard_path = (subset_root / "train" / f"{scene}.json.gz").resolve()
        try:
            shard_path.relative_to(subset_root)
        except ValueError as exc:
            raise ValueError("OVON shard escapes subset root") from exc
        shard = _read_json(shard_path)
        episodes = shard.get("episodes")
        expected_rows = selected_scene.get("episodes")
        if not isinstance(episodes, list) or not isinstance(expected_rows, list):
            raise ValueError(f"OVON scene {scene} lacks episode rows")
        expected = {
            str(row.get("episode_id", "")): str(row.get("object_category", ""))
            for row in expected_rows
            if isinstance(row, dict)
        }
        expected_count = selected_scene.get("selected_episode_count")
        if (
            len(expected) != len(expected_rows)
            or type(expected_count) is not int
            or expected_count <= 0
            or len(episodes) != expected_count
        ):
            raise ValueError(f"OVON scene {scene} selection count/identity mismatch")
        maps = {
            "category_to_task_category_id": shard.get("category_to_task_category_id", {}),
            "category_to_scene_annotation_category_id": shard.get(
                "category_to_scene_annotation_category_id", {}
            ),
        }
        if category_maps is None:
            category_maps = maps
        elif maps != category_maps:
            raise ValueError(f"OVON category maps differ in scene {scene}")
        actual_ids: set[str] = set()
        for episode in episodes:
            episode_id = str(episode.get("episode_id", ""))
            category = str(episode.get("object_category", ""))
            identity = (scene, episode_id)
            if (
                not episode_id
                or identity in seen_identities
                or expected.get(episode_id) != category
            ):
                raise ValueError(f"OVON scene {scene} episode identity/category mismatch")
            seen_identities.add(identity)
            actual_ids.add(episode_id)
            manifest_episodes.append(
                {
                    "source_scene": scene,
                    "source_content_file": f"train/{scene}.json.gz",
                    "source_episode_id": episode_id,
                    "output_dataset_index": global_index,
                    "scene_id": str(episode.get("scene_id", "")),
                    "object_category": category,
                    "instruction": objectnav_instruction(category, benchmark="ovon"),
                }
            )
            global_index += 1
        if actual_ids != set(expected):
            raise ValueError(f"OVON scene {scene} shard does not match selection")
        scene_rows.append(
            {
                "scene": scene,
                "file": f"train/{scene}.json.gz",
                "episode_count": len(episodes),
                "sha256": _sha256(shard_path),
                "episode_ids": [str(episode["episode_id"]) for episode in episodes],
            }
        )
    if global_index != selected_episode_count:
        raise ValueError(
            f"OVON subset contains {global_index} episodes, expected {selected_episode_count}"
        )

    identity_input = {
        "schema": SCHEMA,
        "selection_sha256": _sha256(selection_path),
        "summary_sha256": _sha256(summary_path),
        "seed": int(selection["seed"]),
        "shards": scene_rows,
    }
    selection_identity = hashlib.sha256(_canonical_bytes(identity_input)).hexdigest()
    root_payload = {
        **(category_maps or {}),
        "episodes": [],
        "goals_by_category": {},
        "content_scenes_path": "{data_path}/train/{scene}.json.gz",
        "enactive_subset": {
            "schema": SCHEMA,
            "selection_identity": selection_identity,
            "selection_seed": int(selection["seed"]),
        },
    }
    config_payload = _train_scene_config()
    root_bytes = _gzip_bytes(root_payload)
    config_bytes = _canonical_bytes(config_payload) + b"\n"
    for row in manifest_episodes:
        row.update(
            schema=SCHEMA,
            selection_identity=selection_identity,
            selection_seed=int(selection["seed"]),
        )
    manifest = {
        "schema": SCHEMA,
        "selection_identity": selection_identity,
        "selection_seed": int(selection["seed"]),
        "selection_file": selection_path.name,
        "selection_sha256": identity_input["selection_sha256"],
        "summary_file": summary_path.name,
        "summary_sha256": identity_input["summary_sha256"],
        "target": global_index,
        "scene_count": len(scene_rows),
        "root_file": "train.json.gz",
        "root_sha256": hashlib.sha256(root_bytes).hexdigest(),
        "scene_dataset_config": "hm3d_train_basis.scene_dataset_config.json",
        "scene_dataset_config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "shards": [
            {key: value for key, value in row.items() if key != "episode_ids"}
            for row in scene_rows
        ],
        "episodes": manifest_episodes,
    }
    outputs = {
        subset_root / "train.json.gz": root_bytes,
        subset_root / "hm3d_train_basis.scene_dataset_config.json": config_bytes,
        subset_root / "manifest.json": _canonical_bytes(manifest) + b"\n",
    }
    conflicts = [path for path, content in outputs.items() if path.exists() and path.read_bytes() != content]
    if conflicts:
        raise FileExistsError(f"refusing to replace non-matching frozen artifacts: {conflicts}")
    for path, content in outputs.items():
        _write_frozen(path, content)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset-root", type=Path, required=True)
    args = parser.parse_args()
    manifest = finalize_subset(args.subset_root)
    print(
        json.dumps(
            {
                "schema": manifest["schema"],
                "selection_identity": manifest["selection_identity"],
                "target": manifest["target"],
                "scene_count": manifest["scene_count"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
