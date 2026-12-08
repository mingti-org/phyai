from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import matplotlib
import numpy as np

from enactive.core.common.artifacts import (
    artifact_group_name,
    episode_artifact_relative_path,
)
from enactive.runtime.inference.navigation.artifacts import (
    EpisodeArtifactSnapshot,
    EpisodeArtifactWriter,
    finalize_episode_observation,
    save_episode_artifacts,
    take_episode_artifact_snapshot,
)
from enactive.core.common.video_codec import probe_video


def test_server_episode_plots_use_headless_backend() -> None:
    assert matplotlib.get_backend().lower() == "agg"


def test_artifact_layout_is_shared_type_split_id_instruction() -> None:
    assert artifact_group_name("vln", "val_seen") == "vln_seen"
    assert artifact_group_name("objectnav", "val_unseen") == "objectnav_unseen"
    assert episode_artifact_relative_path(
        task_type="vln",
        split="val_seen",
        episode_id="vln_val_seen_001",
        instruction="Turn left at the red shelf.",
        backend="ue",
        artifact_id="vln_val_seen_001",
    ).as_posix() == (
        "vln_seen/vln_val_seen_001_Turn_left_at_the_red_shelf"
    )


def test_server_artifact_layout_uses_client_display_id_not_dataset_hash() -> None:
    assert episode_artifact_relative_path(
        task_type="vln",
        split="val_seen",
        episode_id="vln_val_seen_4f3d35a808687d6ffef4",
        instruction="Move forward through the narrow hallway.",
        backend="ue",
        artifact_id="vln_val_seen_001",
    ).as_posix() == (
        "vln_seen/vln_val_seen_001_Move_forward_through_the_narrow_hallway"
    )


def test_server_episode_artifact_records_client_trajectory(tmp_path) -> None:
    relative = episode_artifact_relative_path(
        task_type="vln",
        split="val_seen",
        episode_id="episode-1",
        instruction="Go forward.",
        backend="habitat",
    )
    save_episode_artifacts(
        str(relative),
        frames=[],
        positions=np.asarray([[0.0, 0.0, 0.0], [1.0, 0.5, 90.0]]),
        base_dir=tmp_path,
        trajectory_source="client",
    )

    payload = json.loads(
        (tmp_path / relative / "episode_trajectory.json").read_text(
            encoding="utf-8"
        )
    )
    assert payload["source"] == "client"
    assert payload["positions_xyyaw"] == [[0.0, 0.0, 0.0], [1.0, 0.5, 90.0]]


def test_server_episode_video_is_written_once_as_browser_h264(tmp_path) -> None:
    save_episode_artifacts(
        "episode-1",
        frames=[
            np.zeros((5, 7, 3), dtype=np.uint8),
            np.full((4, 6, 3), 127, dtype=np.uint8),
        ],
        positions=[[0.0, 0.0, 0.0]],
        base_dir=tmp_path,
        termination_kind="model_stop",
        event_id="end-1",
    )

    videos = list((tmp_path / "episode-1").glob("episode_video_*.mp4"))
    assert len(videos) == 1
    video = probe_video(videos[0])
    assert video.browser_compatible
    assert (video.width, video.height) == (8, 6)
    assert len(list((tmp_path / "episode-1" / "frames").glob("*.png"))) == 2
    assert not list((tmp_path / "episode-1").glob(".*tmp*"))


def test_episode_end_replaces_pre_action_trajectory() -> None:
    state = SimpleNamespace(
        last_episode_id="episode-1",
        client_trajectory_xyyaw=[np.asarray([0.0, 0.0, 0.0])],
    )
    simulator = SimpleNamespace(
        parse_episode_end_trajectory=lambda payload: np.asarray(
            payload["client_trajectory_xyyaw_m"], dtype=np.float32
        )
    )

    result = finalize_episode_observation(
        {
            "task_id": "episode-1",
            "client_trajectory_xyyaw_m": [
                [0.0, 0.0, 0.0],
                [1.0, 0.5, 90.0],
            ],
        },
        episode_state=state,
        simulator=simulator,
    )

    assert result.accepted
    assert result.trajectory_updated
    assert result.trajectory_points == 2
    np.testing.assert_allclose(
        state.client_trajectory_xyyaw,
        [[0.0, 0.0, 0.0], [1.0, 0.5, 90.0]],
    )


def test_episode_end_cannot_overwrite_a_different_active_episode() -> None:
    state = SimpleNamespace(
        last_episode_id="episode-2",
        client_trajectory_xyyaw=[],
    )
    simulator = SimpleNamespace(
        parse_episode_end_trajectory=lambda payload: np.asarray(
            payload["client_trajectory_xyyaw_m"], dtype=np.float32
        )
    )

    result = finalize_episode_observation(
        {
            "task_id": "episode-1",
            "client_trajectory_xyyaw_m": [[9.0, 9.0, 9.0]],
        },
        episode_state=state,
        simulator=simulator,
    )

    assert not result.accepted
    assert result.reason == "episode_id_mismatch"
    assert state.client_trajectory_xyyaw == []


def test_terminal_artifact_snapshot_is_consumed_exactly_once(tmp_path) -> None:
    state = SimpleNamespace(
        artifact_terminal_event_id=None,
        last_artifact_folder="vln/episode-1",
        last_debug_base_dir=tmp_path,
        episode_frames=[np.zeros((2, 3, 3), dtype=np.uint8)],
        client_trajectory_xyyaw=[[0.0, 0.0, 0.0]],
        mapping_states_xyzyaw=[],
        episode_positions=[],
    )
    kwargs = {
        "identity": ("assignment", "env", "episode-1"),
        "event_id": "end-1",
        "episode_state": state,
        "save_enabled": True,
        "termination_kind": "model_stop",
        "terminal_payload": {
            "reason": "model_stop",
            "success": True,
            "steps": 7,
        },
        "complete": True,
    }

    snapshot = take_episode_artifact_snapshot(**kwargs)

    assert snapshot is not None
    assert snapshot.event_id == "end-1"
    assert snapshot.complete is True
    assert snapshot.success is True
    assert snapshot.steps == 7
    assert take_episode_artifact_snapshot(**kwargs) is None


def test_artifact_writer_deduplicates_event_and_drains_on_close(tmp_path) -> None:
    written = []
    snapshot = EpisodeArtifactSnapshot(
        identity=("assignment", "env", "episode"),
        event_id="end-1",
        artifact_name="episode",
        frames=(),
        positions_xyyaw=(),
        base_dir=tmp_path,
        trajectory_source="client",
        termination_kind="model_stop",
        termination_reason="model_stop",
        success=False,
        steps=4,
        complete=True,
    )

    async def scenario() -> None:
        writer = EpisodeArtifactWriter(
            queue_capacity=1,
            write_snapshot=written.append,
        )
        assert await writer.submit(snapshot) is True
        assert await writer.submit(snapshot) is False
        await writer.close()
        assert writer.metrics() == {
            "artifact_pending": 0,
            "artifact_completed": 1,
            "artifact_failed": 0,
        }

    asyncio.run(scenario())
    assert written == [snapshot]
