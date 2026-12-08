from __future__ import annotations

import json
from threading import Thread
from urllib.request import urlopen

from enactive.runtime.simulator.ue_bridge import (
    create_server,
    load_scene_catalog,
    materialize_interactive_scene_config,
)


def _write_json(path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_scene(root, scene_ref: str, scene_id: str, *, default_index: int = 0) -> None:
    scene_dir = root.joinpath(*scene_ref.split("/"))
    _write_json(
        scene_dir / "scene_config.json",
        {"scene_id": scene_id, "format": "glb", "scene_file": "scene.glb"},
    )
    (scene_dir / "scene.glb").write_bytes(b"glTF")
    _write_json(
        scene_dir / "spawns.json",
        {
            "default_spawn_id": f"spawn_{default_index}",
            "spawns": [
                {
                    "spawn_id": "spawn_0",
                    "location": {"x": 1, "y": 2, "z": 3},
                    "rotation": {"yaw": 4},
                },
                {
                    "spawn_id": "spawn_1",
                    "location": {"x": 10, "y": 20, "z": 30},
                    "rotation": {"yaw": 40},
                },
            ],
        },
    )


def test_materialize_interactive_scene_config_uses_manifest_and_default_spawns(tmp_path) -> None:
    scene_root = tmp_path / "SceneLibrary"
    _write_scene(scene_root, "Group/SceneA", "SceneA")
    _write_scene(scene_root, "Group/SceneB", "SceneB", default_index=1)
    _write_json(
        scene_root / "manifest.json",
        {
            "version": 1,
            "scenes": [
                {
                    "scene_id": "SceneA",
                    "directory": "Group/SceneA",
                    "scene_config": "Group/SceneA/scene_config.json",
                },
                {
                    "scene_id": "SceneB",
                    "directory": "Group/SceneB",
                    "scene_config": "Group/SceneB/scene_config.json",
                },
            ],
        },
    )
    template = tmp_path / "template.json"
    _write_json(
        template,
        {
            "task_type": "goal-free-exploration",
            "embodiment": "go2",
            "tasks": [
                {
                    "task_id": "existing",
                    "interactive": True,
                    "instruction": "",
                    "scene_ref": "Local/Existing",
                    "start": {"x": 0, "y": 0, "z": 100, "yaw_deg": 0},
                    "model_max_chunks": 100,
                }
            ],
        },
    )

    output = materialize_interactive_scene_config(
        template,
        scene_root,
        tmp_path / "runtime" / "generated.json",
    )
    payload = json.loads(output.read_text(encoding="utf-8"))

    assert len(payload["tasks"]) == 3
    assert payload["tasks"][1]["task_id"] == "ue_live_group_scenea"
    assert "scene_id" not in payload["tasks"][2]
    assert payload["tasks"][2]["start"] == {
        "x": 10.0,
        "y": 20.0,
        "z": 30.0,
        "yaw_deg": 40.0,
    }
    catalog = load_scene_catalog(output)
    assert len(catalog) == 3
    assert catalog[2]["scene_id"] == "SceneB"


def test_materialize_removes_legacy_scene_fields_from_template_tasks(tmp_path) -> None:
    scene_root = tmp_path / "SceneLibrary"
    _write_scene(scene_root, "Group/SceneA", "SceneA")
    _write_json(
        scene_root / "manifest.json",
        {
            "version": 1,
            "scenes": [
                {
                    "scene_id": "SceneA",
                    "directory": "Group/SceneA",
                    "scene_config": "Group/SceneA/scene_config.json",
                }
            ],
        },
    )
    template = tmp_path / "template.json"
    _write_json(
        template,
        {
            "tasks": [
                {
                    "task_id": "existing",
                    "interactive": True,
                    "scene_ref": "Group/SceneA",
                    "scene_id": "legacy-id",
                    "scene_config": "legacy-config.json",
                    "lcc_scene_dir": "legacy-dir",
                    "map": "legacy-map",
                    "start": {"x": 0, "y": 0, "z": 1, "yaw_deg": 0},
                }
            ]
        },
    )

    output = materialize_interactive_scene_config(
        template,
        scene_root,
        tmp_path / "generated.json",
    )
    task = json.loads(output.read_text(encoding="utf-8"))["tasks"][0]

    assert task["scene_ref"] == "Group/SceneA"
    assert not {"map", "scene_id", "lcc_scene_dir", "scene_config"}.intersection(task)


def test_materialize_does_not_duplicate_template_scene(tmp_path) -> None:
    scene_root = tmp_path / "SceneLibrary"
    _write_scene(scene_root, "Group/SceneA", "SceneA")
    _write_json(
        scene_root / "manifest.json",
        {
            "version": 1,
            "scenes": [
                {
                    "scene_id": "SceneA",
                    "directory": "Group/SceneA",
                    "scene_config": "Group/SceneA/scene_config.json",
                }
            ],
        },
    )
    template = tmp_path / "template.json"
    _write_json(
        template,
        {
            "tasks": [
                {
                    "task_id": "existing",
                    "interactive": True,
                    "scene_ref": "Group/SceneA",
                    "start": {"x": 0, "y": 0, "z": 1, "yaw_deg": 0},
                }
            ]
        },
    )

    output = materialize_interactive_scene_config(
        template,
        scene_root,
        tmp_path / "generated.json",
    )

    assert len(load_scene_catalog(output)) == 1


def test_materialize_discovers_unmanifested_scenes_with_spawns(tmp_path) -> None:
    scene_root = tmp_path / "SceneLibrary"
    _write_scene(scene_root, "Manifest/SceneA", "SceneA")
    _write_scene(scene_root, "Local/SceneB", "SceneB")
    incomplete_dir = scene_root / "Local" / "Incomplete"
    _write_json(
        incomplete_dir / "scene_config.json",
        {"scene_id": "Incomplete", "format": "glb", "scene_file": "scene.glb"},
    )
    _write_json(
        scene_root / "manifest.json",
        {
            "version": 1,
            "scenes": [
                {
                    "scene_id": "SceneA",
                    "directory": "Manifest/SceneA",
                    "scene_config": "Manifest/SceneA/scene_config.json",
                }
            ],
        },
    )
    template = tmp_path / "template.json"
    _write_json(
        template,
        {
            "tasks": [
                {
                    "task_id": "existing",
                    "interactive": True,
                    "scene_ref": "Template/Scene",
                    "start": {"x": 0, "y": 0, "z": 1, "yaw_deg": 0},
                }
            ]
        },
    )

    output = materialize_interactive_scene_config(
        template,
        scene_root,
        tmp_path / "generated.json",
    )
    catalog = load_scene_catalog(output)

    assert [scene["scene_ref"] for scene in catalog] == [
        "Template/Scene",
        "Manifest/SceneA",
        "Local/SceneB",
    ]


def test_bridge_scenes_endpoint_returns_the_materialized_catalog() -> None:
    catalog = [
        {"task_id": "scene-a", "scene_id": "SceneA", "scene_ref": "Group/SceneA"},
        {"task_id": "scene-b", "scene_id": "SceneB", "scene_ref": "Group/SceneB"},
    ]
    server = create_server("127.0.0.1", 0, scene_catalog=catalog)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = int(server.server_address[1])
        with urlopen(f"http://127.0.0.1:{port}/scenes", timeout=2) as response:
            payload = json.loads(response.read().decode("utf-8"))
        assert payload["ok"] is True
        assert payload["scenes"] == catalog
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
