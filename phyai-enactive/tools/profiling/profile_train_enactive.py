# -*- coding: utf-8 -*-
"""Profile the real Enactive training path.

This script intentionally delegates to scripts.train_enactive instead of keeping a
copied Trainer implementation. That keeps profiling aligned with the current
PI/VLA training path, including resume, action-token settings, losses,
DeepSpeed behavior, and length grouping.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def _parse_profile_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--profile_interval",
        type=int,
        default=int(os.environ.get("ENACTIVE_PROFILE_INTERVAL", "10")),
        help="Log Enactive training_step timings every N micro-batches.",
    )
    parser.add_argument(
        "--profile_max_steps",
        type=int,
        default=int(os.environ["ENACTIVE_PROFILE_MAX_STEPS"]) if os.environ.get("ENACTIVE_PROFILE_MAX_STEPS") else None,
        help="Override --max_steps for a short profiling run if --max_steps is not already set.",
    )
    parser.add_argument(
        "--profile_disable",
        action="store_true",
        help="Run through this wrapper without enabling ENACTIVE_PROFILE.",
    )
    return parser.parse_known_args(argv)


def _has_training_arg(argv: list[str], name: str) -> bool:
    assignment_form = name + "="
    return any(arg == name or arg.startswith(assignment_form) for arg in argv)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    profile_args, train_argv = _parse_profile_args(sys.argv[1:])

    if not profile_args.profile_disable:
        os.environ["ENACTIVE_PROFILE"] = "1"
        os.environ["ENACTIVE_PROFILE_INTERVAL"] = str(max(1, int(profile_args.profile_interval)))

    if (
        profile_args.profile_max_steps is not None
        and not _has_training_arg(train_argv, "--max_steps")
    ):
        train_argv.extend(["--max_steps", str(int(profile_args.profile_max_steps))])

    # train_enactive.main parses sys.argv directly via HfArgumentParser.
    sys.argv = [str(repo_root / "scripts" / "entrypoints" / "train" / "train_enactive.py"), *train_argv]

    from scripts.entrypoints.train.train_enactive import main as train_main

    train_main()


if __name__ == "__main__":
    main()
