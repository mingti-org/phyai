"""Inspect source compatibility or explicitly compile the native operators."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument(
        "--check-source",
        action="store_true",
        help="CPU-only source qualification check",
    )
    action.add_argument(
        "--build",
        action="store_true",
        help="Compile native operators; does not qualify model integration",
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        help="PhyAI package directory for a source-only check",
    )
    parser.add_argument("--cutlass-include", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--build-jobs", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    if args.check_source:
        from .compatibility import inspect_source

        report = inspect_source(args.source_root)
        print(json.dumps(report, indent=2))
        raise SystemExit(0 if report["source_matches"] else 2)
    if args.source_root is not None:
        parser.error("--source-root is only used with --check-source")
    if args.cutlass_include is None:
        parser.error("--build requires --cutlass-include")
    from . import configure, prepare

    configure(
        cutlass_include=args.cutlass_include,
        cache_dir=args.cache_dir,
        build_jobs=args.build_jobs,
    )
    print(json.dumps(prepare(), indent=2))


if __name__ == "__main__":
    main()
