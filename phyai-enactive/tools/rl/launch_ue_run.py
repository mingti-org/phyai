#!/usr/bin/env python3
"""Manual wrapper for `enactive train --config JOB` and `enactive train evaluate JOB`."""

from __future__ import annotations

import argparse
from pathlib import Path

from enactive.training.rl.run import launch_rl_run


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--generated-dir", type=Path)
    parser.add_argument("--python", help="Python executable used by the generated RLinf command.")
    parser.add_argument("--skip-readiness", action="store_true")
    parser.add_argument("--no-stop-services", action="store_true")
    args = parser.parse_args()
    return launch_rl_run(
        args.config,
        evaluate=args.evaluate,
        generated_dir=args.generated_dir,
        python_executable=args.python,
        skip_readiness=args.skip_readiness,
        stop_services=not args.no_stop_services,
    )


if __name__ == "__main__":
    raise SystemExit(main())
