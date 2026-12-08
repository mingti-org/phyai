from __future__ import annotations

import argparse
import logging
from pathlib import Path

from mkdocs.commands import build, serve
from mkdocs.config import load_config


DOCS_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = DOCS_ROOT.parent
CONFIG_FILE = PROJECT_ROOT / "mkdocs.yml"
SITE_DIR = PROJECT_ROOT / "outputs" / "docs" / "site"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build or serve the Enactive docs site.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve_parser = subparsers.add_parser("serve", help="Start a local docs server.")
    serve_parser.add_argument("--host", default="0.0.0.0")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.add_argument(
        "--dirtyreload",
        action="store_true",
        help="Only rebuild changed pages during local preview.",
    )

    build_parser = subparsers.add_parser("build", help="Build static HTML into outputs/docs/site.")
    build_parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail on MkDocs warnings.",
    )
    build_parser.add_argument(
        "--site-dir",
        type=Path,
        help="Override the build output directory (useful for CI).",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")

    if args.command == "serve":
        print(
            f"Serving Enactive docs on http://{args.host}:{args.port}/ "
            "(use the server public IP from another machine).",
            flush=True,
        )
        serve.serve(
            config_file=str(CONFIG_FILE),
            dev_addr=f"{args.host}:{args.port}",
            build_type="dirty" if args.dirtyreload else None,
        )
        return

    config = load_config(
        config_file=str(CONFIG_FILE),
        strict=args.strict,
    )
    site_dir = args.site_dir or SITE_DIR
    if not site_dir.is_absolute():
        site_dir = PROJECT_ROOT / site_dir
    config["site_dir"] = str(site_dir)
    site_dir.parent.mkdir(parents=True, exist_ok=True)
    build.build(config)
    print(f"Built Enactive docs into {site_dir}", flush=True)


if __name__ == "__main__":
    main()
