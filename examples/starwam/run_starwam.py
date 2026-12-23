"""Run one StarWAM action chunk from upright RGB views and a cached prompt or instruction."""

import argparse
from pathlib import Path

import torch
from PIL import Image
from phyai.engine import Engine, EngineArgs
from phyai.engine_config import EngineConfig
from phyai.models.starwam import (
    StarWAMArgs,
    StarWAMConfig,
    StarWAMRequest,
    CosmosStarWAMConfig,
)
from phyai_utils_tools.models.starwam import StarWAMProcessor


def local_path(value: str) -> Path:
    path = Path(value).absolute()
    if not path.exists():
        raise argparse.ArgumentTypeError("expected an existing local file or directory")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=local_path, required=True)
    parser.add_argument(
        "--config",
        type=local_path,
        help="Policy config JSON. Defaults to first-frame MoT.",
    )
    parser.add_argument("--vae", type=local_path, required=True)
    parser.add_argument("--benchmark", choices=("libero", "robotwin"), default="libero")
    parser.add_argument(
        "--images",
        type=local_path,
        nargs="+",
        required=True,
        help="Front/wrist or head/left/right RGB views",
    )
    parser.add_argument("--state", type=float, nargs="+", required=True)
    parser.add_argument(
        "--stats",
        type=local_path,
        help="Omit only for normalized state and action tensors",
    )
    prompt = parser.add_mutually_exclusive_group(required=True)
    prompt.add_argument(
        "--text-cache",
        type=local_path,
        help="A .pt file with context [L,D] and optional mask [L]",
    )
    prompt.add_argument("--instruction")
    parser.add_argument("--text-encoder", type=local_path)
    parser.add_argument("--tokenizer", type=local_path)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--action-steps", type=int)
    parser.add_argument("--video-frames", type=int, default=9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    raw = {
        "images": [Image.open(path).convert("RGB") for path in args.images],
        "state": args.state,
    }
    tokenizer = None
    if args.text_cache is not None:
        raw.update(torch.load(args.text_cache, map_location="cpu", weights_only=True))
    else:
        if args.tokenizer is None or args.text_encoder is None:
            parser.error("--instruction requires --tokenizer and --text-encoder")
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
        raw["instruction"] = args.instruction
    dimensions = (
        {"action_dim": 14, "proprio_dim": 14} if args.benchmark == "robotwin" else {}
    )
    config = (
        StarWAMConfig.from_json(args.config)
        if args.config
        else StarWAMConfig(**dimensions)
    )
    cosmos = isinstance(config, CosmosStarWAMConfig)
    processor = StarWAMProcessor(
        benchmark=args.benchmark,
        tokenizer=tokenizer,
        stats_path=args.stats,
        text_length=512 if cosmos else 128,
        libero_view_size=320 if cosmos else 224,
    )
    plugin = StarWAMArgs(
        args.checkpoint,
        config=config,
        vae_checkpoint=args.vae,
        text_checkpoint=args.text_encoder,
    )
    request = StarWAMRequest(
        **processor.preprocess(raw),
        num_inference_steps=args.steps,
        action_num_inference_steps=args.action_steps,
        num_video_frames=args.video_frames,
        seed=args.seed,
    )
    with Engine(
        EngineArgs(plugin="starwam", plugin_args=plugin, config=EngineConfig())
    ) as engine:
        action = engine.step(request).action
    torch.save(processor.postprocess(action)[0], args.output)


if __name__ == "__main__":
    main()
