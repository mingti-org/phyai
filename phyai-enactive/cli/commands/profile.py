from __future__ import annotations

import argparse
from pathlib import Path

from ..core.config import load_yaml
from ..core.paths import python_executable
from ..core.presets import PresetResolver
from ..core.process import run_process
from ..core.validation import training_checkpoint


def profile_train(args) -> int:
    resolver = PresetResolver(args.repo)
    model = resolver.resolve("models", args.model).path
    data = resolver.resolve("data", args.data).path
    runtime = resolver.resolve("runtime", args.runtime).path
    cmd = [
        python_executable(args.repo),
        Path(args.repo) / "tools" / "profiling" / "profile_train_enactive.py",
        "--init", training_checkpoint(args.repo, args.init, load_yaml(model), load_yaml(data)),
        "--profile_interval",
        str(args.profile_interval),
    ]
    if args.profile_max_steps is not None:
        cmd.extend(["--profile_max_steps", str(args.profile_max_steps)])
    if args.profile_disable:
        cmd.append("--profile_disable")
    cmd.extend(
        [
            "--model_config_path",
            str(model),
            "--train_runtime_config_path",
            str(runtime),
            "--vla_dataset_config_path",
            str(data),
            "--output_dir",
            args.output,
        ]
    )
    if args.max_steps is not None:
        cmd.extend(["--max_steps", str(args.max_steps)])
    return run_process(args, cmd, cwd=args.repo)


def speed(args) -> int:
    cmd = [python_executable(args.repo), Path(args.repo) / "tools" / "profiling" / "profile_enactive_speed.py"]
    cmd.extend(args.extra or [])
    return run_process(args, cmd, cwd=args.repo)


def register(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="profile_command", required=True)

    p_train = sub.add_parser("train", help="profile 训练吞吐、显存和 step 耗时。")
    p_train.add_argument(
        "--model",
        default="layerwise-qwen3-vl-action-video-vit-gen",
    )
    p_train.add_argument("--init", required=True, metavar="CHECKPOINT")
    p_train.add_argument("--data", default="seg-ce-h16")
    p_train.add_argument("--runtime", default="mix-vlnbpe")
    p_train.add_argument("--output", default="output/enactive_profile")
    p_train.add_argument("--profile-interval", type=int, default=10)
    p_train.add_argument("--profile-max-steps", type=int)
    p_train.add_argument("--profile-disable", action="store_true")
    p_train.add_argument("--max-steps", type=int)
    p_train.set_defaults(func=profile_train)

    p_speed = sub.add_parser(
        "speed",
        help="profile 真实 batch 的推理速度；参数原样透传给 tools/profiling/profile_enactive_speed.py。",
        description=(
            "真实 GPU 推理测速。必需 --checkpoint、--batch（已 collate 的本地 CPU .pt）和 --output；"
            "支持 --warmup、--iterations、--inference-steps、--compile-mode、--profile。"
        ),
        epilog="示例: enactive profile speed --checkpoint <ckpt> --batch <batch.pt> --output <out> --warmup 5 --iterations 30",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_speed.add_argument("extra", nargs=argparse.REMAINDER)
    p_speed.set_defaults(func=speed)
