from __future__ import annotations

import argparse
from pathlib import Path

from ..core.config import load_json
from ..core.output import emit, table
from ..core.paths import python_executable
from ..core.presets import PresetResolver
from ..core.process import run_process


def train_bpe(args) -> int:
    resolver = PresetResolver(args.repo)
    cmd = [
        python_executable(args.repo),
        Path(args.repo) / "tools" / "action_tokenizer" / "train_pi_fast_action_bpe.py",
        "--output-dir",
        args.output_dir,
        "--dataset-backend",
        args.dataset_backend,
        "--num-samples",
        str(args.num_samples),
        "--vocab-size",
        str(args.vocab_size),
        "--min-frequency",
        str(args.min_frequency),
        "--scale",
        str(args.scale),
        "--min-token",
        str(args.min_token),
        "--seed",
        str(args.seed),
        "--memory-size",
        str(args.memory_size),
        "--understander-memory-size",
        str(args.understander_memory_size),
        "--memory-step",
        str(args.memory_step),
        "--goal-step",
        str(args.goal_step),
        "--report-samples",
        str(args.report_samples),
    ]
    if args.data_config:
        cmd.extend(["--data-config", str(resolver.resolve("data", args.data_config).path)])
    else:
        cmd.extend(["--actions-npy", args.actions_npy])
    if args.include_history:
        cmd.append("--include-history")
    if args.action_dim is not None:
        cmd.extend(["--action-dim", str(args.action_dim)])
    if args.action_horizon is not None:
        cmd.extend(["--action-horizon", str(args.action_horizon)])
    if args.no_shuffle:
        cmd.append("--no-shuffle")
    if args.fast_ce_parquet:
        cmd.append("--fast-ce-parquet")
    return run_process(args, cmd, cwd=args.repo)


def eval_bpe(args) -> int:
    resolver = PresetResolver(args.repo)
    cmd = [
        python_executable(args.repo),
        Path(args.repo) / "tools" / "action_tokenizer" / "evaluate_pi_fast_bpe.py",
        "--output-json",
        args.output_json,
        "--dataset-backend",
        args.dataset_backend,
        "--num-samples",
        str(args.num_samples),
    ]
    if args.data_config:
        cmd.extend(["--data-config", str(resolver.resolve("data", args.data_config).path)])
    else:
        cmd.extend(["--actions-npy", args.actions_npy])
    for tokenizer in args.tokenizer:
        cmd.extend(["--tokenizer", tokenizer])
    if args.include_history:
        cmd.append("--include-history")
    return run_process(args, cmd, cwd=args.repo)


def inspect_tokenizer(args) -> int:
    path = Path(args.path).expanduser()
    if path.is_dir():
        for candidate in (path / "action_tokenizer_config.json", path / "tokenizer_config.json", path / "training_report.json"):
            if candidate.exists():
                path = candidate
                break
    payload = load_json(path)
    rows = [(key, value) for key, value in payload.items() if not isinstance(value, (dict, list))]
    emit(args, payload, table(("key", "value"), rows))
    return 0


def register(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="tokenizer_command", required=True)

    p_train = sub.add_parser("train-bpe", help="训练 pi_fast action BPE。")
    src = p_train.add_mutually_exclusive_group(required=True)
    src.add_argument("--data-config", help="数据 preset/YAML。")
    src.add_argument("--actions-npy")
    p_train.add_argument("--output-dir", required=True)
    p_train.add_argument("--dataset-backend", default="auto")
    p_train.add_argument("--num-samples", type=int, default=200000)
    p_train.add_argument("--include-history", action="store_true")
    p_train.add_argument("--action-dim", type=int)
    p_train.add_argument("--action-horizon", type=int)
    p_train.add_argument("--vocab-size", type=int, default=2048)
    p_train.add_argument("--min-frequency", type=int, default=2)
    p_train.add_argument("--scale", type=float, default=10.0)
    p_train.add_argument("--min-token", type=int, default=-354)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--no-shuffle", action="store_true")
    p_train.add_argument("--memory-size", type=int, default=4)
    p_train.add_argument("--understander-memory-size", type=int, default=0)
    p_train.add_argument("--memory-step", type=int, default=1)
    p_train.add_argument("--goal-step", type=int, default=1)
    p_train.add_argument("--report-samples", type=int, default=4096)
    p_train.add_argument("--fast-ce-parquet", action="store_true")
    p_train.set_defaults(func=train_bpe)

    p_eval = sub.add_parser("eval-bpe", help="评估一个或多个 BPE tokenizer。")
    src_eval = p_eval.add_mutually_exclusive_group(required=True)
    src_eval.add_argument("--data-config")
    src_eval.add_argument("--actions-npy")
    p_eval.add_argument("--tokenizer", action="append", required=True)
    p_eval.add_argument("--output-json", required=True)
    p_eval.add_argument("--dataset-backend", default="auto")
    p_eval.add_argument("--num-samples", type=int, default=50000)
    p_eval.add_argument("--include-history", action="store_true")
    p_eval.set_defaults(func=eval_bpe)

    p_inspect = sub.add_parser("inspect", help="查看 tokenizer 配置/报告 JSON。")
    p_inspect.add_argument("path")
    p_inspect.set_defaults(func=inspect_tokenizer)
