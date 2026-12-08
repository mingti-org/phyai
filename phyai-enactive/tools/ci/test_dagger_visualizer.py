from __future__ import annotations

import gzip
import importlib.util
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = ROOT / "tools" / "dagger" / "visualize_dagger_trajectory.py"
SPEC = importlib.util.spec_from_file_location("dagger_trajectory_visualizer", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
visualizer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(visualizer)


def test_embedded_reference_path_stays_in_model_coordinates() -> None:
    expected = np.array([[0.0, 0.0], [-5.0, 10.0]], dtype=np.float32)

    actual = visualizer.embedded_reference_path([{"reference_path_gps": expected.tolist()}])

    np.testing.assert_array_equal(actual, expected)


def test_external_habitat_reference_path_flips_lateral_axis(tmp_path: Path) -> None:
    dataset = tmp_path / "train.json.gz"
    payload = {
        "episodes": [
            {
                "episode_id": "45",
                "scene_id": "mp3d/scene/scene.glb",
                "start_position": [0.0, 0.0, 0.0],
                "start_rotation": [0.0, 0.0, 0.0, 1.0],
                "reference_path": [[0.0, 0.0, 0.0], [2.0, 0.0, -3.0]],
            }
        ]
    }
    with gzip.open(dataset, "wt", encoding="utf-8") as stream:
        json.dump(payload, stream)

    actual = visualizer.load_gt_reference_path("45", dataset_path=dataset)

    np.testing.assert_array_equal(actual, np.array([[0.0, 0.0], [3.0, -2.0]], dtype=np.float32))
