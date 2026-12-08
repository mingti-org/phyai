#!/usr/bin/env python3
"""Build a deterministic, scene-sharded HM3D-v2 ObjectNav train subset."""

from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
import shutil
from typing import Any, Iterable

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array


SCHEMA = "hm3d_v2_train_subset_v1"
DEFAULT_SEED = "hm3d-v2-train-20k-v1"


def _read_gzip_json(path: Path) -> dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def _write_gzip_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as stream:
            stream.write(_canonical_bytes(value))


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_canonical_bytes(value) + b"\n")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _stable_digest(seed: str, *parts: Any) -> str:
    payload = "\0".join([seed, *(str(part) for part in parts)])
    return hashlib.sha256(payload.encode()).hexdigest()


def discover_source_scenes(source_train: Path) -> list[tuple[str, Path]]:
    content = source_train / "content"
    rows = []
    for path in sorted(content.glob("*.json.gz"), key=lambda item: item.name):
        scene = path.name.removesuffix(".json.gz")
        rows.append((scene, path.resolve()))
    if not rows:
        raise ValueError(f"no HM3D scene shards found in {content}")
    scenes = [scene for scene, _ in rows]
    if len(scenes) != len(set(scenes)):
        raise ValueError("duplicate HM3D scene shard identity")
    return rows


def scan_capacities(
    source_scenes: Iterable[tuple[str, Path]],
) -> tuple[list[str], list[str], dict[tuple[str, str], int]]:
    scenes = []
    categories: set[str] = set()
    capacities: dict[tuple[str, str], int] = {}
    for scene, path in source_scenes:
        payload = _read_gzip_json(path)
        episodes = payload.get("episodes")
        if not isinstance(episodes, list):
            raise ValueError(f"{path} has no episodes list")
        episode_ids = [str(episode.get("episode_id", "")) for episode in episodes]
        if "" in episode_ids or len(episode_ids) != len(set(episode_ids)):
            raise ValueError(f"{path} contains missing or duplicate episode ids")
        counts = Counter(str(episode.get("object_category", "")) for episode in episodes)
        if "" in counts:
            raise ValueError(f"{path} contains an episode without object_category")
        scenes.append(scene)
        categories.update(counts)
        for category, count in counts.items():
            capacities[(scene, category)] = int(count)
    return scenes, sorted(categories), capacities


def _balanced_targets(names: list[str], total: int, seed: str, namespace: str) -> dict[str, int]:
    base, extra = divmod(total, len(names))
    ordered = sorted(names, key=lambda name: _stable_digest(seed, namespace, name))
    return {name: base + int(name in set(ordered[:extra])) for name in names}


def solve_quota_matrix(
    *,
    scenes: list[str],
    categories: list[str],
    capacities: dict[tuple[str, str], int],
    target: int,
    seed: str,
) -> tuple[dict[tuple[str, str], int], dict[str, int], dict[str, int]]:
    if target <= 0 or target > sum(capacities.values()):
        raise ValueError("target must be positive and no larger than source capacity")
    scene_targets = _balanced_targets(scenes, target, seed, "scene-target")
    category_targets = _balanced_targets(categories, target, seed, "category-target")
    for scene in scenes:
        if sum(capacities.get((scene, category), 0) for category in categories) < scene_targets[scene]:
            raise ValueError(f"scene {scene} cannot satisfy quota {scene_targets[scene]}")

    cells = [(scene, category) for scene in scenes for category in categories]
    cell_count = len(cells)
    # x(cell), y(cell-used), positive/negative category deviation.
    variable_count = cell_count * 2 + len(categories) * 2
    objective = np.zeros(variable_count, dtype=np.float64)
    stable_cells = sorted(cells, key=lambda cell: _stable_digest(seed, "cell-rank", *cell))
    rank = {cell: index + 1 for index, cell in enumerate(stable_cells)}
    for index, cell in enumerate(cells):
        objective[index] = rank[cell] / max(1.0, float(cell_count * target * 1000))
        objective[cell_count + index] = -1_000_000_000.0
    deviation_offset = cell_count * 2
    objective[deviation_offset:] = 10_000.0

    lower = np.zeros(variable_count, dtype=np.float64)
    upper = np.full(variable_count, np.inf, dtype=np.float64)
    for index, cell in enumerate(cells):
        upper[index] = capacities.get(cell, 0)
        upper[cell_count + index] = 1

    rows: list[int] = []
    columns: list[int] = []
    values: list[float] = []
    constraint_lower: list[float] = []
    constraint_upper: list[float] = []

    def add_constraint(coefficients: dict[int, float], lo: float, hi: float) -> None:
        row = len(constraint_lower)
        for column, value in coefficients.items():
            rows.append(row)
            columns.append(column)
            values.append(value)
        constraint_lower.append(lo)
        constraint_upper.append(hi)

    for scene in scenes:
        add_constraint(
            {index: 1.0 for index, cell in enumerate(cells) if cell[0] == scene},
            scene_targets[scene],
            scene_targets[scene],
        )
    for category_index, category in enumerate(categories):
        coefficients = {
            index: 1.0 for index, cell in enumerate(cells) if cell[1] == category
        }
        coefficients[deviation_offset + category_index * 2] = -1.0
        coefficients[deviation_offset + category_index * 2 + 1] = 1.0
        add_constraint(coefficients, category_targets[category], category_targets[category])
    for index, cell in enumerate(cells):
        capacity = capacities.get(cell, 0)
        # y <= x and x <= capacity*y.
        add_constraint({cell_count + index: 1.0, index: -1.0}, -np.inf, 0.0)
        add_constraint({index: 1.0, cell_count + index: -float(capacity)}, -np.inf, 0.0)

    matrix = coo_array(
        (values, (rows, columns)), shape=(len(constraint_lower), variable_count)
    ).tocsr()
    result = milp(
        c=objective,
        integrality=np.ones(variable_count, dtype=np.int8),
        bounds=Bounds(lower, upper),
        constraints=LinearConstraint(matrix, constraint_lower, constraint_upper),
        options={"presolve": True},
    )
    if not result.success or result.x is None:
        raise ValueError(f"HM3D quota solver failed: {result.message}")
    quotas = {cell: int(round(result.x[index])) for index, cell in enumerate(cells)}
    if any(quotas[cell] < 0 or quotas[cell] > capacities.get(cell, 0) for cell in cells):
        raise ValueError("HM3D quota solver returned an invalid capacity allocation")
    if any(sum(quotas[(scene, category)] for category in categories) != scene_targets[scene] for scene in scenes):
        raise ValueError("HM3D quota solver violated a scene target")
    if sum(quotas.values()) != target:
        raise ValueError("HM3D quota solver returned the wrong total")
    return quotas, scene_targets, category_targets


def _yaw_degrees(rotation: Any) -> float:
    values = np.asarray(rotation, dtype=np.float64).reshape(-1)
    if values.shape != (4,) or not np.isfinite(values).all():
        return 0.0
    x, y, z, w = values
    yaw = math.atan2(2.0 * (w * y + x * z), 1.0 - 2.0 * (y * y + z * z))
    return math.degrees(yaw)


def _quantile_bucket(value: float, edges: np.ndarray) -> int:
    return int(np.searchsorted(edges, value, side="right"))


def _feature_tokens(episodes: list[dict[str, Any]]) -> list[tuple[str, ...]]:
    geodesic = np.asarray(
        [float(episode.get("info", {}).get("geodesic_distance", 0.0)) for episode in episodes]
    )
    euclidean = np.asarray(
        [max(float(episode.get("info", {}).get("euclidean_distance", 0.0)), 1e-6) for episode in episodes]
    )
    tortuosity = geodesic / euclidean
    geo_edges = np.quantile(geodesic, [0.2, 0.4, 0.6, 0.8]) if len(episodes) > 1 else np.asarray([])
    tort_edges = np.quantile(tortuosity, [1 / 3, 2 / 3]) if len(episodes) > 1 else np.asarray([])
    result = []
    for index, episode in enumerate(episodes):
        info = episode.get("info", {})
        position = np.asarray(episode.get("start_position", [0, 0, 0]), dtype=np.float64)
        if position.shape != (3,) or not np.isfinite(position).all():
            raise ValueError("episode start_position must be a finite xyz vector")
        yaw = _yaw_degrees(episode.get("start_rotation", [0, 0, 0, 1]))
        pose = (math.floor(position[0]), math.floor(position[2] * 2), math.floor((yaw + 180) / 45))
        result.append(
            (
                f"geo:{_quantile_bucket(float(geodesic[index]), geo_edges)}",
                f"tort:{_quantile_bucket(float(tortuosity[index]), tort_edges)}",
                f"goal:{info.get('closest_goal_object_id')}",
                f"room:{episode.get('start_room')}",
                f"pose:{pose}",
            )
        )
    return result


def select_diverse(
    episodes: list[dict[str, Any]], *, quota: int, seed: str, source_name: str
) -> list[dict[str, Any]]:
    if quota < 0 or quota > len(episodes):
        raise ValueError(f"invalid quota {quota} for {source_name} capacity {len(episodes)}")
    if quota == 0:
        return []
    tokens = _feature_tokens(episodes)
    counts = Counter(token for row in tokens for token in row)
    selected: list[int] = []
    remaining = set(range(len(episodes)))
    covered: set[str] = set()
    stable = {
        index: _stable_digest(seed, source_name, episodes[index].get("episode_id", ""))
        for index in remaining
    }
    while len(selected) < quota:
        index = min(
            remaining,
            key=lambda item: (
                -sum(token not in covered for token in tokens[item]),
                sum(counts[token] for token in tokens[item]),
                stable[item],
            ),
        )
        selected.append(index)
        remaining.remove(index)
        covered.update(tokens[index])
    return [episodes[index] for index in selected]


def _goal_key(episode: dict[str, Any]) -> str:
    return f"{Path(str(episode['scene_id'])).name}_{episode['object_category']}"


def _train_scene_config(asset_root: Path) -> dict[str, Any]:
    pattern = str((asset_root / "train" / "[0-9][0-9][0-9][0-9][0-9]-???????????").resolve())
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


def build_subset(
    *, source_train: Path, output: Path, asset_root: Path, target: int, seed: str
) -> dict[str, Any]:
    source_train = source_train.resolve()
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing subset: {output}")
    source_scenes = discover_source_scenes(source_train)
    scenes, categories, capacities = scan_capacities(source_scenes)
    quotas, scene_targets, category_targets = solve_quota_matrix(
        scenes=scenes,
        categories=categories,
        capacities=capacities,
        target=target,
        seed=seed,
    )
    identity_input = {
        "schema": SCHEMA,
        "seed": seed,
        "target": target,
        "scene_targets": scene_targets,
        "category_targets": category_targets,
        "quotas": {f"{scene}\0{category}": quotas[(scene, category)] for scene in scenes for category in categories},
        "source": [{"scene": scene, "file": path.name, "sha256": _sha256(path)} for scene, path in source_scenes],
    }
    selection_identity = hashlib.sha256(_canonical_bytes(identity_input)).hexdigest()
    staging = output.with_name(output.name + f".building-{os.getpid()}")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    config_name = "hm3d_train_basis.scene_dataset_config.json"
    manifest_episodes: list[dict[str, Any]] = []
    shard_metadata: list[dict[str, Any]] = []
    global_index = 0
    category_maps: dict[str, Any] | None = None
    try:
        for scene, source_path in source_scenes:
            payload = _read_gzip_json(source_path)
            maps = {
                "category_to_task_category_id": payload.get("category_to_task_category_id", {}),
                "category_to_scene_annotation_category_id": payload.get(
                    "category_to_scene_annotation_category_id", {}
                ),
            }
            if category_maps is None:
                category_maps = maps
            elif maps != category_maps:
                raise ValueError(f"category maps differ in {source_path}")
            by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for episode in payload["episodes"]:
                by_category[str(episode["object_category"])].append(episode)
            selected: list[dict[str, Any]] = []
            for category in categories:
                chosen = select_diverse(
                    by_category.get(category, []),
                    quota=quotas[(scene, category)],
                    seed=seed,
                    source_name=f"{source_path.name}:{category}",
                )
                for original in chosen:
                    episode = copy.deepcopy(original)
                    source_episode_id = str(original["episode_id"])
                    subset_info = {
                        "schema": SCHEMA,
                        "selection_identity": selection_identity,
                        "selection_seed": seed,
                        "source_content_file": source_path.name,
                        "source_scene": scene,
                        "source_episode_id": source_episode_id,
                        "output_dataset_index": global_index,
                    }
                    info = dict(episode.get("info") or {})
                    info["enactive_subset"] = subset_info
                    episode["info"] = info
                    episode["scene_dataset_config"] = str((output / config_name).resolve())
                    selected.append(episode)
                    manifest_episodes.append(
                        {
                            **subset_info,
                            "scene_id": str(original["scene_id"]),
                            "object_category": category,
                            "instruction": f"Find a {category}.",
                        }
                    )
                    global_index += 1
            selected.sort(key=lambda episode: int(episode["info"]["enactive_subset"]["output_dataset_index"]))
            goal_keys = {_goal_key(episode) for episode in selected}
            goals = payload.get("goals_by_category", {})
            missing_goals = sorted(goal_keys.difference(goals))
            if missing_goals:
                raise ValueError(f"{source_path} is missing goal keys {missing_goals[:3]}")
            shard = {
                **(category_maps or {}),
                "episodes": selected,
                "goals_by_category": {key: goals[key] for key in sorted(goal_keys)},
            }
            shard_path = staging / "content" / f"{scene}.json.gz"
            _write_gzip_json(shard_path, shard)
            shard_metadata.append(
                {
                    "scene": scene,
                    "episode_count": len(selected),
                    "sha256": _sha256(shard_path),
                    "file": f"content/{scene}.json.gz",
                }
            )
        if global_index != target:
            raise ValueError(f"selected {global_index} episodes, expected {target}")
        root = {
            **(category_maps or {}),
            "episodes": [],
            "goals_by_category": {},
            "content_scenes_path": "{data_path}/content/{scene}.json.gz",
            "enactive_subset": {
                "schema": SCHEMA,
                "selection_identity": selection_identity,
                "selection_seed": seed,
            },
        }
        _write_gzip_json(staging / "train.json.gz", root)
        _write_json(staging / config_name, _train_scene_config(asset_root))
        manifest = {
            "schema": SCHEMA,
            "selection_identity": selection_identity,
            "selection_seed": seed,
            "source_train": str(source_train),
            "target": target,
            "scene_count": len(scenes),
            "category_targets": category_targets,
            "scene_targets": scene_targets,
            "root_file": "train.json.gz",
            "root_sha256": _sha256(staging / "train.json.gz"),
            "scene_dataset_config": config_name,
            "scene_dataset_config_sha256": _sha256(staging / config_name),
            "shards": shard_metadata,
            "episodes": manifest_episodes,
        }
        _write_json(staging / "manifest.json", manifest)
        os.replace(staging, output)
        return manifest
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-train", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--target", type=int, default=20_000)
    parser.add_argument("--seed", default=DEFAULT_SEED)
    return parser


def main() -> int:
    args = _parser().parse_args()
    manifest = build_subset(
        source_train=args.source_train,
        output=args.output,
        asset_root=args.asset_root,
        target=args.target,
        seed=args.seed,
    )
    print(json.dumps({key: manifest[key] for key in ("schema", "selection_identity", "target", "scene_count")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
