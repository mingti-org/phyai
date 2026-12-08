from __future__ import annotations

import json
from pathlib import Path

import av
import numpy as np
import pytest
from fastapi.testclient import TestClient

from enactive.core.common.video_codec import probe_video, transcode_mp4_to_h264, write_h264_video
from tools.eval.serve_debug_artifacts import (
    PAGE,
    build_episode_index,
    create_app,
    resolve_source,
)


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(f"{json.dumps(record)}\n" for record in records),
        encoding="utf-8",
    )


def _relation_summary(attention_direction: str, action_direction: str) -> dict:
    crosstab = {
        attention: {action: 0 for action in ("left", "right", "center", "unavailable")}
        for attention in ("left", "right", "tie", "unavailable")
    }
    crosstab[attention_direction][action_direction] = 1
    same = int(attention_direction == action_direction)
    opposite = 1 - same
    return {
        "crosstab": crosstab,
        "same_direction_steps": same,
        "opposite_direction_steps": opposite,
        "other_steps": 0,
        "same_direction_percent": 100.0 * same,
        "opposite_direction_percent": 100.0 * opposite,
    }


def _left_right_summary() -> dict:
    return {
        "total_episodes": 1,
        "total_steps": 1,
        "max_relation": _relation_summary("right", "right"),
        "mean_relation": _relation_summary("left", "right"),
    }


def test_navbench_source_and_same_category_navigation(tmp_path: Path) -> None:
    root = tmp_path / "vln"
    run = root / "val_seen" / "20260811"
    episode_id = "vln_val_seen_deadbeef"
    _write_jsonl(
        run / "episode_results.jsonl",
        [
            {
                "episode_id": episode_id,
                "task_type": "vln",
                "split": "val_seen",
                "runtime_success": True,
                "termination_reason": "model_stop",
                "support_patch_count": 3,
            }
        ],
    )
    episode = run / "snapshots" / "vln" / f"{episode_id}_Walk_forward"
    episode.mkdir(parents=True)
    (episode / "episode_trajectory.json").write_text("{}\n", encoding="utf-8")
    trajectory = run / "episodes" / episode_id
    trajectory.mkdir(parents=True)
    (trajectory / "trajectory_reference.webp").write_bytes(b"reference")
    (trajectory / "trajectory_executed.webp").write_bytes(b"executed")
    (trajectory / "trajectory_meta.json").write_text(
        json.dumps(
            {
                "schema": "navbench_trajectory_visualization",
                "schema_version": 3,
                "episode_id": episode_id,
                "scene_ref": "navbench/office/scene-1",
                "navigation_surface": {
                    "status": "available",
                    "profile_id": "go2_32x100",
                    "graph_path": ("navbench/office/scene-1/go2_32x100/graph.json"),
                    "capture_kind": "posthoc_backfill",
                    "source_hosts": ["win-01"],
                },
                "recorded_pose_count": 12,
                "outside_support_pose_count": 2,
                "first_outside_support_pose_index": 7,
                "first_outside_support_pose_xyz_cm": [1.0, 2.0, 3.0],
                "reference_deviation": {
                    "metric": "decision_pose_to_gt_polyline_xy",
                    "unit": "cm",
                    "steps": [{"step_id": 7, "distance_cm": 250.0}],
                },
                "images": {
                    "reference": "trajectory_reference.webp",
                    "executed": "trajectory_executed.webp",
                },
            }
        ),
        encoding="utf-8",
    )

    source = resolve_source(root)
    episodes = build_episode_index(source)
    assert source.kind == "navbench_task"
    assert list(episodes) == [("vln", "val_seen", episode_id)]
    run_source = resolve_source(run)
    assert run_source.kind == "navbench_run"
    assert run_source.scope_root == run.resolve()
    assert run_source.result_paths == ((run / "episode_results.jsonl").resolve(),)
    assert list(build_episode_index(run_source)) == [("vln", "val_seen", episode_id)]
    assert 'id="previous-episode"' in PAGE
    assert 'id="next-episode"' in PAGE
    assert "grid-template-columns: minmax(0, 3fr) minmax(0, 5fr)" in PAGE
    assert "grid-template-columns: minmax(0, 1fr) minmax(0, 2fr)" in PAGE
    assert 'id="reference-trajectory-box"' in PAGE
    assert 'id="executed-trajectory-box"' in PAGE
    assert PAGE.index("Task instruction") < PAGE.index("Episode video")
    assert PAGE.index("Episode video") < PAGE.index("Reference and executed trajectories")
    assert PAGE.count('class="legend"') == 1
    assert 'id="snapshot-slider"' in PAGE
    assert 'id="step-markers"' in PAGE
    assert 'id="step-number"' in PAGE
    assert 'id="previous-step"' in PAGE
    assert 'id="next-step"' in PAGE
    assert "Return to first inference step" in PAGE
    assert "selectedIndex >= current.snapshots.length - 1\n        ? 0" in PAGE
    assert PAGE.index("Action-token attention over instruction words") < PAGE.index("Per-step generator attention")
    assert "All four current-view maps share one per-step pooled p5/p95 color scale" in PAGE
    assert 'id="left-right-global-summary"' in PAGE
    assert 'id="action-output-line"' in PAGE
    assert 'id="left-right-max-line"' in PAGE
    assert 'id="left-right-mean-line"' in PAGE
    assert "h16 endpoint" in PAGE
    assert 'id="instruction-attention"' in PAGE
    assert 'id="history-input-grid"' in PAGE
    assert 'id="current-input-grid"' in PAGE
    assert "flex-wrap: wrap" in PAGE
    assert ".instruction-attention-word { display: inline-block" in PAGE
    assert "max-height: 480px" in PAGE
    assert "width: min(100%, 1080px)" in PAGE
    assert "max-height: 240px" in PAGE
    assert ".step-scrubber { position: sticky" in PAGE
    assert "repeat(4, minmax(0, 240px))" in PAGE
    assert ".step-slider::-webkit-slider-thumb" in PAGE
    assert ".step-marker { position: absolute; width: 6px" in PAGE
    assert "Model output and step diagnostics" not in PAGE
    assert 'id="snapshot-select"' not in PAGE
    assert 'id="snapshot-box"' not in PAGE
    assert 'id="attention-trajectory-box"' not in PAGE

    input_directory = episode / "enactive_inputs" / "step_00007_20260824"
    input_directory.mkdir(parents=True)
    for index in range(10):
        (input_directory / f"understander_{index}.png").write_bytes(b"history")
    for view in ("front", "left", "right", "rear"):
        (input_directory / f"current_{view}.png").write_bytes(b"current")
    infer_text = episode / "infer_20260824_010000.txt"
    infer_text.write_text(
        "instruction: Walk forward\nframe_dir: enactive_inputs/step_00007_20260824\nstep_id: 7\n",
        encoding="utf-8",
    )
    analysis = tmp_path / "attention"
    analysis_episode = analysis / episode_id
    heatmap = analysis_episode / "steps" / "step_00007" / "views.jpg"
    heatmap.parent.mkdir(parents=True)
    heatmap.write_bytes(b"heatmap")
    (analysis / "summary.json").write_text(
        json.dumps(
            {
                "schema": "enactive_attention_analysis",
                "schema_version": 1,
                "episodes": [{"episode_id": episode_id}],
                "left_right_action_summary": _left_right_summary(),
            }
        ),
        encoding="utf-8",
    )
    (analysis_episode / "attention_manifest.json").write_text(
        json.dumps(
            {
                "schema": "enactive_episode_attention",
                "schema_version": 4,
                "episode_id": episode_id,
                "instruction": "Walk forward",
                "steps": [
                    {
                        "step_id": 7,
                        "segment_attention_pct": {"image": 34.5},
                        "instruction_attention": [
                            {
                                "index": 0,
                                "text": "Walk",
                                "value": 0.1,
                                "value_mean": 0.08,
                                "fraction": 1 / 3,
                            },
                            {
                                "index": 1,
                                "text": "forward",
                                "value": 0.2,
                                "value_mean": 0.2,
                                "fraction": 2 / 3,
                            },
                        ],
                        "action_output": {
                            "endpoint_x_m": 0.8,
                            "endpoint_y_m": -0.25,
                            "endpoint_yaw_deg": -12.5,
                            "lateral_direction": "right",
                        },
                        "left_right_attention": {
                            "left_max": 0.4,
                            "right_max": 0.7,
                            "max_winner": "right",
                            "left_mean": 0.02,
                            "right_mean": 0.01,
                            "mean_winner": "left",
                            "max_matches_action": True,
                            "mean_matches_action": False,
                        },
                        "replay_validation": {
                            "exact_replay": True,
                            "noise_sha256_match": True,
                            "action_max_abs_error": 0.0,
                        },
                        "images": {"views_heatmap": "steps/step_00007/views.jpg"},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    client = TestClient(create_app(run, analysis_path=analysis, auto_repair=False))
    health = client.get("/api/health").json()
    assert health["source"] == str(run.resolve())
    assert health["scope_root"] == str(run.resolve())
    assert health["source_kind"] == "navbench_run"
    assert health["episodes"] == 1
    assert health["attention_episodes"] == 1
    assert health["attention_steps"] == 1
    index = client.get("/api/index").json()
    assert index["left_right_action_summary"]["max_relation"]["same_direction_steps"] == 1
    payload = client.get(
        "/api/episode",
        params={"task": "vln", "split": "val_seen", "episode": episode_id},
    ).json()
    assert payload["runtime_success"] is True
    assert payload["termination_reason"] == "model_stop"
    assert payload["trajectory_title"] == ("Reference and executed trajectories on one Go2 support graph")
    assert "&v=" in payload["reference_trajectory_image"]
    assert "&v=" in payload["executed_trajectory_image"]
    assert payload["snapshots"][0]["step_id"] == 7
    assert payload["snapshots"][0]["gt_path_deviation_m"] == 2.5
    assert [frame["label"] for frame in payload["snapshots"][0]["history_inputs"]] == [
        f"history {index}" for index in range(9)
    ]
    assert [frame["label"] for frame in payload["snapshots"][0]["current_inputs"]] == ["front", "left", "right", "rear"]
    assert {
        "name",
        "step_id",
        "gt_path_deviation_m",
        "history_inputs",
        "current_inputs",
        "attention",
    } == set(payload["snapshots"][0])
    assert set(payload["snapshots"][0]["attention"]) == {
        "action_output",
        "instruction_attention",
        "left_right_attention",
        "views_heatmap",
    }
    assert payload["snapshots"][0]["attention"]["action_output"]["lateral_direction"] == "right"
    assert payload["snapshots"][0]["attention"]["left_right_attention"]["max_matches_action"] is True
    assert [word["text"] for word in payload["snapshots"][0]["attention"]["instruction_attention"]] == [
        "Walk",
        "forward",
    ]
    attention_url = payload["snapshots"][0]["attention"]["views_heatmap"]
    assert "scope=analysis" in attention_url
    assert "&v=" in attention_url
    assert client.get(attention_url).status_code == 200
    assert client.get(payload["snapshots"][0]["history_inputs"][0]["image"]).status_code == 200
    assert client.get(payload["snapshots"][0]["current_inputs"][0]["image"]).status_code == 200
    assert payload["trajectory_diagnostics"]["surface_label"] == ("posthoc support graph")
    assert payload["trajectory_diagnostics"]["outside_support_pose_count"] == 2
    assert payload["trajectory_diagnostics"]["reference_deviation_steps"] == [{"step_id": 7, "distance_m": 2.5}]
    assert {item["name"]: item["value"] for item in payload["metrics"]}["Virtual support patches"] == "3"
    assert {item["name"]: item["value"] for item in payload["metrics"]}["Outside support"] == "2/12 recorded poses"


def test_closed_loop_source_ignores_dagger_samples(tmp_path: Path) -> None:
    run = tmp_path / "r2r" / "val_seen"
    _write_jsonl(
        run / "result.json",
        [
            {
                "episode_id": "95",
                "success": 0.0,
                "spl": 0.0,
                "episode_instruction": "Enter the bedroom.",
            }
        ],
    )
    episode = run / "enactive_server_snapshots" / "canonical" / "95_Enter_the_bedroom"
    episode.mkdir(parents=True)
    (episode / "episode_trajectory.json").write_text("{}\n", encoding="utf-8")
    replay = run / "enactive_server_snapshots" / "dagger_samples"
    replay.mkdir(parents=True)
    (replay / "all_samples.jsonl").write_text("{}\n", encoding="utf-8")

    source = resolve_source(run / "enactive_server_snapshots")
    episodes = build_episode_index(source)
    assert [path.name for path in source.artifact_groups] == ["canonical"]
    assert len(episodes) == 1

    client = TestClient(create_app(run, auto_repair=False))
    index = client.get("/api/index").json()
    assert len(index["tasks"]["r2r"]["val_seen"]) == 1
    assert client.get("/file", params={"path": "../outside"}).status_code == 404

    with pytest.raises(ValueError, match="enactive dagger inspect"):
        resolve_source(replay)


def test_video_transcode_is_browser_compatible_and_idempotent(tmp_path: Path) -> None:
    path = tmp_path / "episode_video_test.mp4"
    with av.open(path, mode="w") as output:
        stream = output.add_stream("mpeg4", rate=5)
        stream.width = 32
        stream.height = 24
        stream.pix_fmt = "yuv420p"
        for value in (0, 64, 128):
            frame = av.VideoFrame.from_ndarray(
                np.full((24, 32, 3), value, dtype=np.uint8),
                format="rgb24",
            )
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)

    assert not probe_video(path).browser_compatible
    assert transcode_mp4_to_h264(path)
    assert probe_video(path).browser_compatible
    assert not transcode_mp4_to_h264(path)
    assert list(tmp_path.iterdir()) == [path]


def test_failed_rerender_preserves_published_video(tmp_path: Path) -> None:
    path = tmp_path / "episode_video_test.mp4"
    frame = np.zeros((24, 32, 3), dtype=np.uint8)
    write_h264_video(path, [frame], fps=5.0)
    original = path.read_bytes()

    def incomplete_frames():
        yield frame
        raise OSError("frame source disconnected")

    with pytest.raises(OSError, match="frame source disconnected"):
        write_h264_video(path, incomplete_frames(), fps=5.0)

    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]
