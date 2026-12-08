#!/usr/bin/env python3
"""Manual wrapper for `enactive train readiness JOB`."""

from __future__ import annotations

import argparse
from pathlib import Path

from enactive.training.rl.run import ensure_backend_ready, print_json


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--service-only", action="store_true")
    parser.add_argument("--shutdown-after-check", action="store_true")
    parser.add_argument("--timeout", type=float)
    parser.add_argument("--service-timeout", type=float)
    parser.add_argument("--request-timeout", type=float, default=5.0)
    args = parser.parse_args()
    print_json(
        ensure_backend_ready(
            args.config,
            service_only=args.service_only,
            shutdown_after_check=args.shutdown_after_check,
            timeout=args.timeout,
            service_timeout=args.service_timeout,
            request_timeout=args.request_timeout,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
