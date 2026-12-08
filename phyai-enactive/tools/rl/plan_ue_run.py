#!/usr/bin/env python3
"""Manual wrapper for `enactive train plan JOB` and `enactive train plan-evaluate JOB`."""

from __future__ import annotations

import argparse
from pathlib import Path

from enactive.training.rl.run import plan_payload, print_json


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--generated-dir", type=Path)
    parser.add_argument("--python", help="Python executable used by the generated RLinf command.")
    args = parser.parse_args()
    print_json(
        plan_payload(
            args.config,
            evaluate=args.evaluate,
            generated_dir=args.generated_dir,
            python_executable=args.python,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
