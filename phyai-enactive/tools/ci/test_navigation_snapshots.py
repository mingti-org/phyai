"""Snapshot behavior through the current simulator and terminal artifact owners."""
from __future__ import annotations

import asyncio
from dataclasses import replace
import threading

import numpy as np
from PIL import Image
import pytest

from enactive.runtime.inference.navigation.artifacts import EpisodeArtifactSnapshot, EpisodeArtifactWriter
from enactive.runtime.inference.navigation.snapshots import save_inference_snapshot


def test_decision_snapshots_preserve_every_step_and_named_camera_pixels(tmp_path):
    images = [Image.fromarray(np.full((4, 6, 3), value, dtype=np.uint8))
              for value in (32, 96, 160, 224)]
    names = ("front", "left", "right", "rear")
    for step in (0, 1):
        save_inference_snapshot(
            generator_pil_list=[images[0]], understander_pil_list=[images[0]],
            current_view_pil_list=images, current_view_names=names,
            pred_traj_4d=np.zeros((8, 4)), actions_list=[1], instruction=f"instruction {step}",
            base_dir=tmp_path, folder_name="episode", extra_debug={"step_id": step},
        )
    records = sorted((tmp_path / "episode").glob("infer_*.txt"))
    assert len(records) == 2
    for step, record in enumerate(records):
        text = record.read_text()
        assert f"instruction {step}" in text
        directory = next(line.removeprefix("frame_dir: ") for line in text.splitlines()
                         if line.startswith("frame_dir: "))
        for name, image in zip(names, images):
            saved = Image.open(record.parent / directory / f"current_{name}.png")
            np.testing.assert_array_equal(np.asarray(saved), np.asarray(image))


def test_terminal_writer_keeps_sessions_independent_and_drains_after_write_failure(tmp_path):
    sample = EpisodeArtifactSnapshot(
        identity=("assignment", "env", "first"), event_id="end", artifact_name="first", frames=(),
        positions_xyyaw=(), base_dir=tmp_path, trajectory_source="client", termination_kind="model_stop",
        termination_reason="model_stop", success=True, steps=1, complete=True,
    )
    second = replace(sample, identity=("assignment", "env", "second"), artifact_name="second")
    writes = []
    event_thread = threading.get_ident()

    def write(snapshot):
        assert threading.get_ident() != event_thread
        writes.append(snapshot)
        if snapshot == sample:
            raise OSError("artifact disk failure")

    async def scenario():
        writer = EpisodeArtifactWriter(queue_capacity=1, write_snapshot=write)
        assert await writer.submit(sample)
        assert await writer.submit(second)
        await writer.close()
        await writer.close()
        assert writer.metrics() == {"artifact_pending": 0, "artifact_completed": 1, "artifact_failed": 1}
        with pytest.raises(RuntimeError, match="closing"):
            await writer.submit(second)

    asyncio.run(scenario())
    assert writes == [sample, second]
