"""Timestamped observation evidence and browser-playable videos for RL episodes."""

from __future__ import annotations

import json
from pathlib import Path
import time

import cv2
import numpy as np


class EpisodeArtifacts:
    def __init__(self, root, *, enabled=False):
        self.enabled = bool(enabled)
        self.root = Path(root)
        self.entries = []
        if self.enabled:
            self.root.mkdir(parents=True, exist_ok=False)

    def record(self, observation, step, source):
        if not self.enabled:
            return
        images = {}
        index = len(self.entries)
        for view_index, (view, rgb) in enumerate(observation["rgb_views"].items()):
            array = np.asarray(rgb)
            if array.ndim != 3 or array.shape[-1] != 3 or array.dtype != np.uint8:
                raise ValueError("Episode video requires uint8 RGB observations")
            name = f"view-{view_index}-{index:06d}.jpg"
            ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(array, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ok:
                raise RuntimeError("Could not encode episode frame")
            (self.root / name).write_bytes(encoded.tobytes())
            images[view] = name
        entry = {
            "receipt_time": time.time(),
            "step": int(step),
            "source": str(source),
            "proprio": np.asarray(observation["proprio_state"]).tolist(),
            "images": images,
        }
        self.entries.append(entry)
        with (self.root / "timeline.jsonl").open("a") as stream:
            stream.write(json.dumps(entry, allow_nan=False) + "\n")

    def close(self):
        if not self.enabled or not self.entries:
            return
        import imageio_ffmpeg

        fps = 5
        for view_index, view in enumerate(self.entries[0]["images"]):
            first = cv2.imread(str(self.root / self.entries[0]["images"][view]))
            height, width = first.shape[:2]
            writer = imageio_ffmpeg.write_frames(
                str(self.root / f"view-{view_index}.mp4"),
                (width, height),
                fps=fps,
                codec="libx264",
                pix_fmt_in="rgb24",
                pix_fmt_out="yuv420p",
            )
            writer.send(None)
            try:
                for index, entry in enumerate(self.entries):
                    rgb = cv2.cvtColor(cv2.imread(str(self.root / entry["images"][view])), cv2.COLOR_BGR2RGB)
                    duration = (
                        self.entries[index + 1]["receipt_time"] - entry["receipt_time"]
                        if index + 1 < len(self.entries)
                        else 1.0 / fps
                    )
                    for _ in range(max(1, round(duration * fps))):
                        writer.send(np.ascontiguousarray(rgb))
            finally:
                writer.close()
        (self.root / "video.json").write_text(
            json.dumps(
                {
                    "fps": fps,
                    "clock": "observation_receipt_wall_time",
                    "sampled_observations": len(self.entries),
                    "views": {view: f"view-{index}.mp4" for index, view in enumerate(self.entries[0]["images"])},
                },
                indent=2,
            )
            + "\n"
        )
