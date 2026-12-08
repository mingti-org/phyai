from __future__ import annotations

from pathlib import Path
import sys


INTERPRETABILITY_ROOT = Path(__file__).resolve().parents[1] / "model_interpretability"
sys.path.insert(0, str(INTERPRETABILITY_ROOT))

from sample_sources import (  # noqa: E402
    closed_loop_frame_paths,
    select_closed_loop_snapshot_paths,
)


def _snapshot(root: Path, episode: str, step: int) -> Path:
    episode_dir = root / "enactive_server_snapshots" / f"{episode}_trial"
    episode_dir.mkdir(parents=True, exist_ok=True)
    path = episode_dir / f"infer_{step:06d}.txt"
    path.write_text(f"episode_id: {episode}\nstep_id: {step}\n", encoding="utf-8")
    return path


def test_closed_loop_selection_supports_auto_pair_and_explicit_path(tmp_path: Path) -> None:
    paths = [_snapshot(tmp_path, "ep-a", step) for step in (1, 5, 9)]

    assert select_closed_loop_snapshot_paths(tmp_path, "auto", 2) == [paths[0], paths[2]]
    assert select_closed_loop_snapshot_paths(tmp_path, "ep-a:5", 8) == [paths[1]]
    assert select_closed_loop_snapshot_paths(tmp_path, str(paths[2]), 8) == [paths[2]]


def test_closed_loop_frames_prefer_archived_model_inputs(tmp_path: Path) -> None:
    snapshot = _snapshot(tmp_path, "ep-b", 3)
    frame_dir = snapshot.parent / "infer_000003_frames"
    frame_dir.mkdir()
    expected = [frame_dir / f"understander_{index}.png" for index in range(2)]
    for path in expected:
        path.touch()

    assert closed_loop_frame_paths(snapshot, [11, 12]) == expected
