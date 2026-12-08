"""Catalog identity must bind shard content without changing existing backends."""

import contextlib
import gzip
import json
import sys
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from enactive.evaluation.online.dynamic_evaluation import make_tasks
from enactive.core.common.episode_scheduler_protocol import stable_digest
from enactive.evaluation.online.evaluation_catalog import native_catalog


def setup_native(monkeypatch, tmp_path, backend, dataset):
    split = "val_seen"
    source = tmp_path / "val_seen" / "val_seen.json.gz"
    if backend == "ovon":
        source = tmp_path / "hm3d" / "val_seen" / "val_seen.json.gz"
    source.parent.mkdir(parents=True)
    metadata = {"episodes": [], "instruction_vocab": {"word_list": ["walk"]}}
    with gzip.open(source, "wt") as handle:
        json.dump(metadata, handle)
    config = OmegaConf.create(
        {
            "habitat": {
                "seed": 7,
                "simulator": {"seed": 11},
                "dataset": {
                    "type": "fixture",
                    "data_path": str(source),
                    "split": split,
                    "scenes_dir": str(tmp_path),
                    "content_scenes": ["*"],
                },
            }
        }
    )

    def getter(*args, **kwargs):
        return config

    monkeypatch.setitem(
        sys.modules,
        "habitat",
        SimpleNamespace(
            get_config=getter,
            config=SimpleNamespace(read_write=lambda _: contextlib.nullcontext()),
        ),
    )
    monkeypatch.setitem(sys.modules, "habitat.datasets", SimpleNamespace(make_dataset=lambda *a, **kw: dataset))
    monkeypatch.setitem(sys.modules, "evt_bench.default", SimpleNamespace(get_config=getter))
    monkeypatch.setitem(sys.modules, "internnav.evaluator.ndtw", SimpleNamespace(NDTW=SimpleNamespace(cls_uuid="ndtw")))
    if backend == "ovon":
        monkeypatch.setitem(
            sys.modules,
            "enactive.runtime.simulator.ovon_worker",
            SimpleNamespace(
                register_official_ovon=lambda _: None,
                _logical_scene_id=lambda scene, root: scene,
            ),
        )
    kwargs = {"data_root": str(tmp_path), "ovon_root": str(tmp_path), "scenes_dir": str(tmp_path)}
    return config, source, metadata, kwargs


def episode():
    return SimpleNamespace(episode_id="a-string-id", scene_id="hm3d/scene/scene.glb", object_category="chair")


@pytest.mark.parametrize("backend", ["habitat", "evtbench", "hm3d", "ovon"])
def test_existing_catalog_identity_and_task_contract(monkeypatch, tmp_path, backend):
    serialized = {"episodes": [{"episode_id": "loaded-content-episode"}]}
    dataset = SimpleNamespace(episodes=[episode()], to_json=lambda: json.dumps(serialized))
    config, _, metadata, kwargs = setup_native(monkeypatch, tmp_path, backend, dataset)
    catalog = native_catalog(backend, str(tmp_path / "configs/a/b/c.yaml"), "val_seen", **kwargs)
    expected = stable_digest(serialized if backend in {"hm3d", "ovon"} else metadata)
    assert catalog["dataset_identity"] == expected
    assert catalog["native_config"] == OmegaConf.to_container(config, resolve=True)
    if backend in {"habitat", "evtbench"}:
        assert catalog["dataset_identity"] != stable_digest(serialized)


def test_native_catalog_uses_explicit_benchmark_seed(monkeypatch, tmp_path):
    dataset = SimpleNamespace(episodes=[episode()], to_json=lambda: json.dumps({"episodes": []}))
    _, _, _, kwargs = setup_native(monkeypatch, tmp_path, "ovon", dataset)
    catalog = native_catalog(
        "ovon",
        str(tmp_path / "configs/a/b/c.yaml"),
        "val_seen",
        benchmark_seed=19,
        **kwargs,
    )
    assert catalog["benchmark_seed"] == 19


def test_habitat_catalog_binds_dense_ndtw_ground_truth(monkeypatch, tmp_path):
    dataset = SimpleNamespace(episodes=[episode()])
    config, _, _, kwargs = setup_native(monkeypatch, tmp_path, "habitat", dataset)
    gt_path = tmp_path / "gt.json.gz"
    config.habitat.task = {"measurements": {"ndtw": {"type": "NDTW", "gt_path": str(gt_path)}}}

    def build_catalog(gt):
        gt_path.write_bytes(gzip.compress(json.dumps(gt).encode(), mtime=0))
        return native_catalog("habitat", "config.yaml", "val_seen", **kwargs)

    first = build_catalog({"a-string-id": {"locations": [[1, 2, 3]]}})
    changed = build_catalog({"a-string-id": {"locations": [[1, 2, 4]]}})
    assert first["ndtw_contract"] != changed["ndtw_contract"]
    task, = make_tasks(first, first["episodes"], "habitat")
    assert task["payload"]["ndtw_contract"] == first["ndtw_contract"]
    with pytest.raises(ValueError, match="invalid or missing nDTW GT for episode a-string-id"):
        build_catalog({"a-string-id": {"locations": [[1, 2, float("nan")]]}})


def test_scalevln_provider_bypasses_raw_gzip_and_changes_task_identity(monkeypatch, tmp_path):
    metadata = {"adapter_schema_version": 1, "routes_sha256": "first-source"}
    dataset = SimpleNamespace(episodes=[episode()], get_catalog_metadata=lambda: dict(metadata))
    config, source, _, kwargs = setup_native(monkeypatch, tmp_path, "habitat", dataset)
    source.unlink()
    config.habitat.dataset.type = "ScaleVLNVLN-v1"
    config.habitat.dataset.data_path = str(tmp_path / "selection_manifest.json")
    config_path = str(tmp_path / "config.yaml")
    before = native_catalog("habitat", config_path, "train", **kwargs)
    assert before["dataset_identity"] == stable_digest(metadata)
    metadata["routes_sha256"] = "changed-second-shard"
    after = native_catalog("habitat", config_path, "train", **kwargs)
    tasks_before = make_tasks(before, before["episodes"], "habitat")
    tasks_after = make_tasks(after, after["episodes"], "habitat")
    assert tasks_before[0]["key"] != tasks_after[0]["key"]
    assert tasks_before[0]["seed"] != tasks_after[0]["seed"]
