#!/usr/bin/env python3
"""Manual wrapper for `enactive train ray`."""

from __future__ import annotations

import argparse

from enactive.training.rl.run import cleanup_ray_run, print_json


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stop", action="store_true", help="Run `ray stop` in the current environment.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    payload = cleanup_ray_run(stop=args.stop, dry_run=args.dry_run)
    print_json(payload)
    return int(payload.get("returncode", 0) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
