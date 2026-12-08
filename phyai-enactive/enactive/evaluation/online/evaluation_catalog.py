"""Native-interpreter dataset enumeration; never creates a simulator or model."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from enactive.core.common.episode_scheduler_protocol import atomic_json, stable_digest
from enactive.evaluation.online.habitat_ndtw import ground_truth_locations, load_ground_truth


def select_catalog(episodes, *, backend, ids=(), indices=None, target=0):
    selected = set(str(value) for value in ids)
    if backend in {"evtbench", "hm3d", "ovon"}:
        if indices is not None:
            if len(indices) != len(set(indices)) or any(i < 0 or i >= len(episodes) for i in indices):
                raise ValueError("invalid selected dataset indices")
            episodes = [episodes[index] for index in indices]
    else:
        episodes = sorted(episodes, key=lambda item: item["scene_path"])
        if selected:
            episodes = [item for item in episodes if item["episode_id"] in selected]
            missing = selected - {item["episode_id"] for item in episodes}
            if missing:
                raise ValueError("requested episode IDs absent from dataset: " + str(sorted(missing)))
    if target < 0 or target > len(episodes):
        raise ValueError("target exceeds the selected episode population")
    return episodes[:target] if target else episodes


def native_catalog(
    backend,
    config_path,
    split,
    data_root=None,
    ovon_root=None,
    scenes_dir=None,
    benchmark_seed=None,
):
    import habitat
    from habitat.datasets import make_dataset
    from omegaconf import OmegaConf

    if backend == "hm3d":
        config_root = Path(config_path).resolve().parents[3]
        config = habitat.get_config(str(config_path), overrides=[f"hydra.searchpath=[file://{config_root}]"])
    elif backend == "ovon":
        if not ovon_root or not data_root or not scenes_dir:
            raise ValueError("OVON catalog requires --ovon-root, --data-root, and --scenes-dir")
        from enactive.runtime.simulator.ovon import SPLIT_MANIFEST
        from enactive.runtime.simulator.ovon_worker import register_official_ovon

        register_official_ovon(Path(ovon_root).resolve())
        config_root = Path(config_path).resolve().parents[1]
        config = habitat.get_config(
            str(config_path), overrides=[f"hydra.searchpath=[file://{config_root}]"]
        )
    elif backend == "evtbench":
        from evt_bench.default import get_config

        config = get_config(config_path)
    else:
        from internnav.evaluator.ndtw import NDTW

        config = habitat.get_config(config_path)
    with habitat.config.read_write(config):
        config.habitat.dataset.split = split
        if backend == "hm3d":
            if not data_root:
                raise ValueError("HM3D catalog requires --data-root")
            root = Path(data_root).resolve()
            config.habitat.dataset.data_path = str(root / "{split}" / "{split}.json.gz")
            config.habitat.dataset.scenes_dir = str(root)
        elif backend == "ovon":
            root = Path(data_root).resolve()
            data_path = root / SPLIT_MANIFEST[split]
            config.habitat.dataset.type = "OVON-v1"
            config.habitat.dataset.data_path = str(data_path)
            config.habitat.dataset.scenes_dir = str(Path(scenes_dir).resolve())
            config.habitat.dataset.content_scenes = sorted(
                path.name[: -len(".json.gz")]
                for path in (data_path.parent / "content").glob("*.json.gz")
                if not path.name.startswith("._")
            )
    dataset = make_dataset(config.habitat.dataset.type, config=config.habitat.dataset)
    # Metadata only, no recursive image/scene scan and no renderer initialization.
    metadata_provider = getattr(dataset, "get_catalog_metadata", None)
    if callable(metadata_provider):
        metadata = metadata_provider()
    else:
        metadata_path = Path(str(config.habitat.dataset.data_path).format(split=split))
        with gzip.open(metadata_path, "rt", encoding="utf-8") as handle:
            metadata = json.load(handle)
    # The installed EVTBench DatasetJSONEncoder contains an interactive debugger;
    # identify the official source metadata without modifying that native checkout.
    # HM3D's top-level index may contain no episodes; the native loader also
    # consumes per-scene content. Bind those loaded metadata for safe resume.
    dataset_identity = stable_digest(
        json.loads(dataset.to_json()) if backend in {"hm3d", "ovon"} else metadata
    )
    episodes = []
    for index, episode in enumerate(dataset.episodes):
        scene = str(episode.scene_id)
        if backend == "ovon":
            from enactive.runtime.simulator.ovon_worker import _logical_scene_id

            scene = _logical_scene_id(scene, Path(scenes_dir))
        episodes.append(
            {
                "dataset_index": index,
                "episode_id": str(episode.episode_id),
                "scene_path": scene,
                "scene_id": scene.split("/")[-2] if backend == "habitat" else scene,
                **(
                    {"object_category": str(episode.object_category)}
                    if backend in {"hm3d", "ovon"}
                    else {}
                ),
            }
        )
    ndtw_contract = None
    if backend == "habitat":
        measurement = OmegaConf.select(config, f"habitat.task.measurements.{NDTW.cls_uuid}")
        if measurement is not None:
            gt, ndtw_contract = load_ground_truth(measurement.gt_path)
            for episode in episodes:
                ground_truth_locations(gt, episode["episode_id"])
    return {
        **({"ndtw_contract": ndtw_contract} if ndtw_contract is not None else {}),
        "backend": backend,
        "split": split,
        "dataset_identity": dataset_identity,
        "benchmark_seed": int(
            benchmark_seed
            if benchmark_seed is not None
            else (
                config.habitat.seed
                if backend in {"habitat", "ovon"}
                else config.habitat.simulator.seed
            )
        ),
        "native_config": OmegaConf.to_container(config, resolve=True),
        "episodes": episodes,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("evtbench", "habitat", "hm3d", "ovon"), required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--data-root")
    parser.add_argument("--ovon-root")
    parser.add_argument("--scenes-dir")
    parser.add_argument("--benchmark-seed", type=int)
    args = parser.parse_args()
    atomic_json(
        Path(args.output),
        native_catalog(
            args.backend,
            args.config,
            args.split,
            args.data_root,
            args.ovon_root,
            args.scenes_dir,
            args.benchmark_seed,
        ),
    )


if __name__ == "__main__":
    main()
