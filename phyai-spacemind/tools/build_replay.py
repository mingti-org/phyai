"""Build a clearly labelled model-input video from an existing native recording.

Each call occupies exactly one second. This reconstructs model inputs, not camera motion.
Only derived replay/ assets are written; original evidence is never changed.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageOps


def build(directory: Path):
    directory = directory.resolve()
    calls = [
        json.loads(line)
        for line in (directory / "calls.jsonl").read_text().splitlines()
    ]
    calls.sort(key=lambda c: (c["t"], c["n"]))
    if not calls:
        raise ValueError("Recording has no model calls")
    destination = directory / "replay"
    destination.mkdir(exist_ok=True)
    temporary = destination / "inputs.build.mp4"
    index = []
    try:
        with imageio.get_writer(
            temporary,
            fps=2,
            codec="libx264",
            quality=7,
            macro_block_size=1,
            ffmpeg_log_level="error",
            output_params=["-movflags", "+faststart"],
        ) as writer:
            for number, call in enumerate(calls):
                canvas = Image.new("RGB", (1280, 800), "#101a2c")
                draw = ImageDraw.Draw(canvas)
                draw.text(
                    (24, 18),
                    "MODEL INPUT REPLAY | NOT A CONTINUOUS CAMERA RECORDING",
                    fill="#71e2cf",
                )
                draw.text(
                    (24, 42),
                    f"Call #{call['n']} | {call['role']} | {call.get('subgoal') or 'plan'}",
                    fill="white",
                )
                images = call.get("images", [])
                cols = min(3, max(1, len(images)))
                rows = max(1, math.ceil(len(images) / cols))
                width, height = 1232 // cols, 680 // rows
                for i, filename in enumerate(images):
                    path = (directory / "images" / filename).resolve()
                    if not path.is_relative_to(directory / "images"):
                        raise ValueError("Image path outside recording")
                    with Image.open(path) as source:
                        picture = ImageOps.contain(
                            source.convert("RGB"), (width - 12, height - 30)
                        )
                    x, y = 24 + i % cols * width, 86 + i // cols * height
                    canvas.paste(picture, (x + (width - picture.width) // 2, y + 24))
                    draw.text((x + 8, y), f"Input {i + 1} | {filename}", fill="#b3c5db")
                if not images:
                    draw.text(
                        (440, 380), "TEXT-ONLY CALL / NO IMAGE INPUT", fill="#b3c5db"
                    )
                array = np.asarray(canvas)
                writer.append_data(array)
                writer.append_data(array)
                index.append(
                    {
                        "time": number,
                        "end": number + 1,
                        "call": call["n"],
                        "wall": call["t"],
                        "images": images,
                    }
                )
        temporary.replace(destination / "inputs.mp4")
        pending = destination / "index.build.json"
        pending.write_text(
            json.dumps(
                {
                    "kind": "model_inputs",
                    "fps": 2,
                    "seconds_per_call": 1,
                    "index": index,
                },
                ensure_ascii=False,
            )
        )
        pending.replace(destination / "index.json")
    finally:
        temporary.unlink(missing_ok=True)
    print(f"{destination / 'inputs.mp4'}: {len(calls)} calls / {len(calls)} seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    build(parser.parse_args().recording)
