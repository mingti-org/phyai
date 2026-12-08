#!/usr/bin/env python3
"""Manual wrapper for `enactive train stop-workers JOB`."""

from __future__ import annotations

import argparse
from pathlib import Path

from enactive.training.rl.run import print_json, stop_backend_workers


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--services", action="store_true")
    args = parser.parse_args()
    payload = stop_backend_workers(args.config, services=args.services)
    print_json(payload)
    return 0 if payload["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
