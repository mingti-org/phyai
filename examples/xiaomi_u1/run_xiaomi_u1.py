"""Generate or edit images with Xiaomi Robotics U1 ScanAR and the Emu3.5 vision tokenizer."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from phyai.engine import Engine, EngineArgs
from phyai.engine_config import EngineConfig
from phyai.models.xiaomi_u0 import U0VisionArgs
from phyai.models.xiaomi_u1 import U1Args, U1GenerationRequest
from phyai_utils_tools.models.xiaomi_u1 import (
    U1Processor,
    image_from_pixels,
    reference_pixels,
)


def vision_engine(checkpoint: Path, config: EngineConfig, *, encode: bool) -> Engine:
    # U0 and U1 ship with the same Emu3.5 image codebook and 16x spatial stride.
    return Engine(
        EngineArgs(
            plugin="xiaomi_u0_encode" if encode else "xiaomi_u0_decode",
            plugin_args=U0VisionArgs(checkpoint_dir=str(checkpoint)),
            config=config.replace(
                device=replace(config.device, params_dtype=torch.float32)
            ),
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument(
        "--vision-tokenizer-dir",
        type=Path,
        required=True,
        help="Local BAAI/Emu3.5-VisionTokenizer checkpoint.",
    )
    parser.add_argument(
        "--task", choices=("t2i", "x2i", "scene_gen", "scene_edit"), default="t2i"
    )
    parser.add_argument(
        "--prompt",
        required=True,
        help="Caption, edit instruction or four-line scene description.",
    )
    parser.add_argument(
        "--images", nargs="+", type=Path, help="Source views in camera order."
    )
    parser.add_argument(
        "--arm-type", default="AgiBot G1", help="Robot arm for scene_gen."
    )
    parser.add_argument(
        "--proprio-json",
        type=Path,
        help="Optional scene_gen end-effector state as a JSON file.",
    )
    parser.add_argument(
        "--aspect-ratio", default="1:1", help="Output aspect ratio for t2i."
    )
    parser.add_argument(
        "--image-area", type=int, default=1024**2, help="Target pixel area for t2i."
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument(
        "--capacity",
        type=int,
        help="KV slots per branch, including the prompt and output (default: checkpoint context length).",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    editing = args.task in ("x2i", "scene_edit")
    if editing != bool(args.images):
        parser.error(
            "--images is required for x2i and scene_edit and only applies to those tasks."
        )
    if args.proprio_json and args.task != "scene_gen":
        parser.error("--proprio-json only applies to scene_gen.")
    processor = U1Processor(args.checkpoint_dir)
    config = EngineConfig.from_env()
    config = config.replace(runtime=replace(config.runtime, use_cuda_graph=False))
    grids = []
    if editing:
        pixels = reference_pixels(args.images, task=args.task)
        with vision_engine(args.vision_tokenizer_dir, config, encode=True) as encoder:
            grids = [encoder.step(view)[0].cpu() for view in pixels]
    payload = processor.preprocess(
        {
            "task": args.task,
            "text": args.prompt,
            "grids": grids,
            "arm_type": args.arm_type,
            "proprio": json.loads(args.proprio_json.read_text())
            if args.proprio_json
            else None,
            "aspect_ratio": args.aspect_ratio,
            "image_area": args.image_area,
            "seed": args.seed,
        }
    )
    if args.max_new_tokens is not None:
        payload["max_new_tokens"] = args.max_new_tokens
    request = U1GenerationRequest(**payload)
    with Engine(
        EngineArgs(
            plugin="xiaomi_u1",
            plugin_args=U1Args(args.checkpoint_dir, capacity=args.capacity),
            config=config,
        )
    ) as model:
        result = model.step(request)
    output = processor.postprocess(result.generated_ids)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if output["text"]:
        print(output["text"])
    if not output["grids"]:
        raise RuntimeError(
            f"Generation ended with {result.stop_reason!r} before completing an image."
        )
    with vision_engine(args.vision_tokenizer_dir, config, encode=False) as decoder:
        for index, grid in enumerate(output["grids"]):
            path = args.output_dir / f"view_{index}.png"
            image_from_pixels(decoder.step(grid.unsqueeze(0))).save(path)
            print(path)
    if request.max_images is not None and len(output["grids"]) < request.max_images:
        print(
            f"Generated {len(output['grids'])} of {request.max_images} views ({result.stop_reason})."
        )


if __name__ == "__main__":
    main()
