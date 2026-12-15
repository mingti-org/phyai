"""Generate images, robot scenes or embodied video with Xiaomi U0 in PhyAI."""

from __future__ import annotations

import argparse
from dataclasses import replace
import gc
import json
from pathlib import Path
import shutil
import subprocess
import time
from typing import TYPE_CHECKING

import numpy as np
import torch

from phyai_utils_tools.models.xiaomi_u0 import (
    U0TextProcessor,
    image_from_pixels,
    reference_image_pixels,
    scene_visual_codes,
    visual_codes,
)

if TYPE_CHECKING:
    from phyai.engine import EngineCore

# Five 28 x 37 frame blocks from Xiaomi's example, followed by ESS and EOS.
VIDEO_BUDGET = 5 * (28 * 37 + 28 + 7) + 2


def engine_config(dtype: torch.dtype):
    """Configure one CUDA device for native U0 inference."""
    from phyai.engine_config import EngineConfig

    config = EngineConfig.from_env(base=None)
    return config.replace(
        device=replace(config.device, target="cuda:0", params_dtype=dtype),
        runtime=replace(
            config.runtime, use_cuda_graph=False, freeze_kernel_choices=False
        ),
    )


def encode_reference(
    image_path: Path,
    checkpoint: Path,
    *,
    da3_model_path: str | None = None,
    preserve_size: bool = False,
) -> torch.Tensor:
    """Encode the prepared reference and release the vision model before generation."""
    from phyai.engine import EngineArgs, EngineCore
    from phyai.models.xiaomi_u0 import U0VisionArgs

    pixels = (
        reference_image_pixels(image_path, preserve_size=True)
        if preserve_size
        else reference_image_pixels(image_path, da3_model_path=da3_model_path)
    )
    core = EngineCore(
        EngineArgs(
            plugin="xiaomi_u0_encode",
            config=engine_config(torch.float32),
            plugin_args=U0VisionArgs(checkpoint_dir=str(checkpoint)),
        )
    )
    try:
        codes = core.step(pixels).squeeze(0).cpu()
    finally:
        core.close()
    del core
    gc.collect()
    torch.cuda.empty_cache()
    return codes


def save_video(
    vision_core: EngineCore,
    grids: tuple[torch.Tensor, ...],
    reference: Path,
    output: Path,
    ffmpeg: str,
) -> tuple[int, int]:
    """Decode future frames and prepend the initial observation to a 1 FPS MP4."""
    from PIL import Image

    frame_dir = output / "frames"
    frame_dir.mkdir()
    first = image_from_pixels(vision_core.step(grids[0].unsqueeze(0)))
    size = first.size
    with Image.open(reference) as initial:
        initial.convert("RGB").resize(size).save(frame_dir / "0000.png")
    first.save(frame_dir / "0001.png")
    for index, grid in enumerate(grids[1:], start=2):
        image = image_from_pixels(vision_core.step(grid.unsqueeze(0)))
        image.resize(size).save(frame_dir / f"{index:04d}.png")

    temporary_video = output / "video.tmp.mp4"
    try:
        subprocess.run(
            [
                ffmpeg,
                "-nostdin",
                "-loglevel",
                "error",
                "-framerate",
                "1",
                "-start_number",
                "0",
                "-i",
                str(frame_dir / "%04d.png"),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(temporary_video),
            ],
            check=True,
        )
        temporary_video.replace(output / "video.mp4")
    finally:
        temporary_video.unlink(missing_ok=True)
    return size


def main() -> None:
    """Parse local checkpoints, generate tokens and save the decoded output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--vision-tokenizer-dir", type=Path)
    parser.add_argument(
        "--task", choices=("t2i", "x2i", "scene-gen", "transfer", "interleave_video")
    )
    parser.add_argument("--prompt", required=True)
    parser.add_argument(
        "--reference-image",
        type=Path,
        help="Reference image for X2I, Transfer or Video Gen.",
    )
    parser.add_argument(
        "--robot-arm-type",
        help="Robot for Scene Gen (AgiBot G1) or Video Gen (aloha-agilex).",
    )
    parser.add_argument(
        "--input-image-type",
        choices=("depth", "rgb"),
        help="Transfer reference type (default: depth). RGB requires Depth Anything 3.",
    )
    parser.add_argument(
        "--image-style",
        choices=("real", "simulator"),
        help="Transfer output style (default: real).",
    )
    parser.add_argument(
        "--da3-model-path", help="Local directory or Hub model ID for RGB Transfer."
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        help=f"Default: {VIDEO_BUDGET} for Video Gen, 8192 for Scene Gen and Transfer, 4169 for T2I and X2I.",
    )
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    task = args.task or ("x2i" if args.reference_image is not None else "t2i")
    scene_gen = task == "scene-gen"
    transfer = task == "transfer"
    video = task == "interleave_video"
    multi_view = scene_gen or transfer
    if (task in ("x2i", "transfer", "interleave_video")) != (
        args.reference_image is not None
    ):
        parser.error(
            "--reference-image is required for x2i, transfer and interleave_video and only valid for those tasks."
        )
    if args.robot_arm_type is not None and not (scene_gen or video):
        parser.error(
            "--robot-arm-type requires --task scene-gen or --task interleave_video."
        )
    if not transfer and any(
        arg is not None
        for arg in (args.input_image_type, args.image_style, args.da3_model_path)
    ):
        parser.error(
            "--input-image-type, --image-style and --da3-model-path require --task transfer."
        )
    if args.da3_model_path is not None and args.input_image_type != "rgb":
        parser.error("--da3-model-path requires --input-image-type rgb.")
    image_style = args.image_style or "real"
    da3_model_path = (
        args.da3_model_path or "depth-anything/DA3-LARGE-1.1"
        if args.input_image_type == "rgb"
        else None
    )
    if args.max_new_tokens is None:
        args.max_new_tokens = {
            "interleave_video": VIDEO_BUDGET,
            "scene-gen": 8192,
            "transfer": 8192,
        }.get(task, 4169)
    if args.max_new_tokens <= 0:
        parser.error("--max-new-tokens must be positive.")
    if not (multi_view or video) and args.max_new_tokens < 4169:
        parser.error("A complete fixed-grid image requires max-new-tokens >= 4169.")
    if (
        args.reference_image is not None or not args.prepare_only
    ) and args.vision_tokenizer_dir is None:
        parser.error(
            "--vision-tokenizer-dir is required to encode or generate an image."
        )
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Use an empty output directory to preserve earlier results.")
    ffmpeg = None
    if video and not args.prepare_only:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            parser.error(
                "--task interleave_video requires FFmpeg on PATH to write MP4."
            )
    processor = U0TextProcessor(args.checkpoint_dir)
    reference_codes = None
    unc_positions = None
    robot_arm_type = (
        args.robot_arm_type
        if args.robot_arm_type is not None
        else ("aloha-agilex" if video else "AgiBot G1")
    )
    if scene_gen:
        ids, unc = processor.build_scene_gen_inputs(args.prompt, robot_arm_type)
    elif transfer:
        reference_codes = encode_reference(
            args.reference_image,
            args.vision_tokenizer_dir,
            da3_model_path=da3_model_path,
        )
        ids, unc = processor.build_transfer_inputs(
            args.prompt, reference_codes, image_style=image_style
        )
    elif video:
        reference_codes = encode_reference(
            args.reference_image, args.vision_tokenizer_dir, preserve_size=True
        )
        ids, unc, unc_positions = processor.build_video_inputs(
            args.prompt, reference_codes, robot_arm_type
        )
    elif args.reference_image is not None:
        reference_codes = encode_reference(
            args.reference_image, args.vision_tokenizer_dir
        )
        ids, unc = processor.build_x2i_inputs(args.prompt, reference_codes)
    else:
        ids, unc = processor.build_inputs(args.prompt)
    mapping = processor.header_mapping()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.output_dir / "input_ids.npy", ids.numpy())
    np.save(args.output_dir / "unconditional_ids.npy", unc.numpy())
    if unc_positions is not None:
        np.save(
            args.output_dir / "unconditional_position_ids.npy", unc_positions.numpy()
        )
    (args.output_dir / "tokenizer_mapping.json").write_text(
        json.dumps(mapping, indent=2) + "\n"
    )
    record = {
        "task": task,
        "prompt": args.prompt,
        "seed": args.seed,
        "max_new_tokens": args.max_new_tokens,
        "checkpoint_dir": str(args.checkpoint_dir),
        "vision_tokenizer_dir": str(args.vision_tokenizer_dir)
        if args.vision_tokenizer_dir
        else None,
        "backend": "flashinfer",
        "vision_backend": "phyai",
        "input_tokens": ids.shape[1],
        "unconditional_tokens": unc.shape[1],
        "torch": torch.__version__,
        "prepared_only": args.prepare_only,
    }
    if scene_gen or video:
        record["robot_arm_type"] = robot_arm_type
    if transfer:
        record.update(
            input_image_type=args.input_image_type or "depth", image_style=image_style
        )
        if da3_model_path is not None:
            record["da3_model_path"] = da3_model_path
    if reference_codes is not None:
        np.save(args.output_dir / "reference_codes.npy", reference_codes.numpy())
        record["reference_image"] = str(args.reference_image)
        record["reference_grid_shape"] = list(reference_codes.shape)
    report_path = args.output_dir / "generation.json"
    report_path.write_text(json.dumps(record, indent=2) + "\n")
    if args.prepare_only:
        print(
            f"Prepared input: {ids.shape[1]} conditional, {unc.shape[1]} unconditional tokens."
        )
        return

    from phyai.engine import EngineArgs, EngineCore
    from phyai.models.xiaomi_u0 import UNISArgs, UNISGenerationRequest, U0VisionArgs

    if unc_positions is not None:
        from phyai.models.xiaomi_u0 import UNISVideoRequest

        request = UNISVideoRequest(
            ids, unc, unc_positions, args.max_new_tokens, args.seed
        )
    else:
        request = UNISGenerationRequest(
            input_ids=ids,
            unconditional_ids=unc,
            max_new_tokens=args.max_new_tokens,
            seed=args.seed,
            scene_gen=scene_gen,
            transfer=transfer,
        )

    cfg = engine_config(torch.bfloat16)
    started = time.perf_counter()
    core = EngineCore(
        EngineArgs(
            plugin="xiaomi_u0",
            config=cfg,
            plugin_args=UNISArgs(
                checkpoint_dir=str(args.checkpoint_dir),
                tokenizer_mapping=mapping,
                capacity=max(ids.shape[1], unc.shape[1]) + args.max_new_tokens,
                paged_backend="flashinfer",
            ),
        )
    )
    torch.cuda.synchronize()
    record["engine_setup_seconds"] = time.perf_counter() - started
    try:
        started = time.perf_counter()
        result = core.step(request)
        torch.cuda.synchronize()
        record["generation_seconds_including_prefill"] = time.perf_counter() - started
        np.save(args.output_dir / "generated_ids.npy", result.generated_ids.numpy())
        record.update(
            stop_reason=result.stop_reason,
            generated_tokens=result.generated_ids.numel(),
            conditional_cached_tokens=result.conditional_cached_tokens,
            unconditional_cached_tokens=result.unconditional_cached_tokens,
        )
        if video:
            record.update(
                format_valid=result.stop_reason == "eos" and bool(result.image_codes),
                generated_frames=len(result.image_codes),
                frame_grid_shapes=[list(grid.shape) for grid in result.image_codes],
            )
        report_path.write_text(json.dumps(record, indent=2) + "\n")
        if video:
            if not result.image_codes:
                raise RuntimeError(
                    f"Video stopped with {result.stop_reason!r} before completing a frame."
                )
        elif multi_view:
            if result.stop_reason != "image_end" or result.replay:
                raise RuntimeError(
                    f"{task} stopped with {result.stop_reason!r} before completing an image."
                )
            codes = scene_visual_codes(result.generated_ids)
            record["image_grid_shape"] = list(codes.shape)
        elif result.stop_reason != "eos" or result.replay:
            raise RuntimeError("Generation did not finish with a sampled EOS.")
        else:
            codes = visual_codes(result.generated_ids)
    finally:
        core.close()
    del core
    gc.collect()
    torch.cuda.empty_cache()

    started = time.perf_counter()
    vision_cfg = cfg.replace(device=replace(cfg.device, params_dtype=torch.float32))
    vision_core = EngineCore(
        EngineArgs(
            plugin="xiaomi_u0_decode",
            config=vision_cfg,
            plugin_args=U0VisionArgs(checkpoint_dir=str(args.vision_tokenizer_dir)),
        )
    )
    try:
        if ffmpeg is not None:
            size = save_video(
                vision_core,
                result.image_codes,
                args.reference_image,
                args.output_dir,
                ffmpeg,
            )
            output_file = args.output_dir / "video.mp4"
            record.update(video_size=list(size), fps=1)
        else:
            pixels = vision_core.step(codes.unsqueeze(0))
            image = image_from_pixels(pixels)
            output_file = args.output_dir / "image.png"
            image.save(output_file)
            record["image_size"] = list(image.size)
        torch.cuda.synchronize()
    finally:
        vision_core.close()
    record["vision_load_and_decode_seconds"] = time.perf_counter() - started
    report_path.write_text(json.dumps(record, indent=2) + "\n")
    print(f"Saved {'video' if video else 'image'}: {output_file}")


if __name__ == "__main__":
    main()
