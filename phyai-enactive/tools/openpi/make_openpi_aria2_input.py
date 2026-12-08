#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.parse import quote


GCS_MEDIA_URL = "https://storage.googleapis.com/download/storage/v1/b/{bucket}/o/{name}?alt=media"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create an aria2 input file from a GCS manifest.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--aria2-input", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    bucket = manifest["bucket"]
    object_root = manifest["object_root"]
    output_dir = Path(args.output_dir).expanduser().resolve()
    output = Path(args.aria2_input).expanduser().resolve()
    lines: list[str] = []
    for item in manifest["items"]:
        name = item["name"]
        rel = name[len(object_root) :].lstrip("/")
        if not rel:
            continue
        dest = output_dir / rel
        if dest.exists() and dest.stat().st_size == int(item.get("size", 0)):
            continue
        url = GCS_MEDIA_URL.format(bucket=bucket, name=quote(name, safe=""))
        lines.extend(
            [
                url,
                f"  dir={dest.parent}",
                f"  out={dest.name}",
            ]
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    print(f"aria2_entries={len(lines) // 3} path={output}")


if __name__ == "__main__":
    main()
