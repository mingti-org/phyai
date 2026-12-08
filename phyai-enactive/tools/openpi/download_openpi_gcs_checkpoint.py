#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import json
from pathlib import Path
from urllib.parse import quote

import requests
from tqdm import tqdm


GCS_LIST_URL = "https://storage.googleapis.com/storage/v1/b/{bucket}/o"
GCS_MEDIA_URL = "https://storage.googleapis.com/download/storage/v1/b/{bucket}/o/{name}?alt=media"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download a public GCS checkpoint tree without gsutil.")
    parser.add_argument("--bucket", default="openpi-assets")
    parser.add_argument("--object-root", required=True, help="GCS object root, e.g. checkpoints/pi05_base/")
    parser.add_argument("--output-dir", required=True, help="Local directory that mirrors the object root contents.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def list_objects(bucket: str, object_root: str, timeout: int) -> list[dict]:
    items: list[dict] = []
    page_token = None
    with requests.Session() as session:
        while True:
            params = {"prefix": object_root, "maxResults": 1000}
            if page_token:
                params["pageToken"] = page_token
            response = session.get(GCS_LIST_URL.format(bucket=bucket), params=params, timeout=timeout)
            response.raise_for_status()
            payload = response.json()
            items.extend(payload.get("items", []))
            page_token = payload.get("nextPageToken")
            if not page_token:
                break
    return items


def download_one(
    *,
    bucket: str,
    object_root: str,
    item: dict,
    output_dir: Path,
    timeout: int,
    force: bool,
) -> tuple[str, int, str]:
    name = item["name"]
    size = int(item.get("size", 0))
    rel = name[len(object_root) :].lstrip("/")
    if not rel:
        return name, size, "skip"
    dest = output_dir / rel
    if not force and dest.exists() and dest.stat().st_size == size:
        return name, size, "exists"

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".partial")
    url = GCS_MEDIA_URL.format(bucket=bucket, name=quote(name, safe=""))
    with requests.get(url, stream=True, timeout=timeout) as response:
        response.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    tmp.replace(dest)
    return name, size, "downloaded"


def main() -> None:
    args = parse_args()
    object_root = args.object_root.strip("/")
    if object_root:
        object_root += "/"
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    items = list_objects(args.bucket, object_root, args.timeout)
    manifest = {
        "bucket": args.bucket,
        "object_root": object_root,
        "num_objects": len(items),
        "total_size": sum(int(item.get("size", 0)) for item in items),
        "items": [
            {
                "name": item["name"],
                "size": int(item.get("size", 0)),
                "crc32c": item.get("crc32c"),
                "md5Hash": item.get("md5Hash"),
                "generation": item.get("generation"),
            }
            for item in items
        ],
    }
    (output_dir / "_gcs_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"objects={len(items)} total_size={manifest['total_size']} output_dir={output_dir}")
    downloaded = exists = skipped = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as executor:
        futures = [
            executor.submit(
                download_one,
                bucket=args.bucket,
                object_root=object_root,
                item=item,
                output_dir=output_dir,
                timeout=args.timeout,
                force=bool(args.force),
            )
            for item in items
        ]
        for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures), unit="file"):
            _, _, status = future.result()
            downloaded += int(status == "downloaded")
            exists += int(status == "exists")
            skipped += int(status == "skip")

    print(f"downloaded={downloaded} exists={exists} skipped={skipped}")


if __name__ == "__main__":
    main()
