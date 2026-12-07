#!/usr/bin/env python3
"""Download the pinned model using Hugging Face's resumable downloader."""

import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from huggingface_hub import HfApi, configure_http_backend, hf_hub_download

MAX_ATTEMPTS = 10


def http_backend():
    session = requests.Session()
    session.trust_env = False
    proxy = os.environ["SPACEMIND_PROXY_URL"]
    session.proxies = {"http": proxy, "https": proxy}
    # A host-specific empty proxy takes precedence over the scheme proxy.
    # Unlike NO_PROXY, it survives requests' redirect proxy resolution.
    if os.environ["SPACEMIND_DIRECT_CDN"] == "1":
        session.proxies.update(
            {
                "https://us.aws.cdn.hf.co": "",
                "https://cas-bridge.xethub.hf.co": "",
            }
        )
    return session


def download_file(filename):
    for attempt in range(MAX_ATTEMPTS):
        try:
            return hf_hub_download(
                repo_id=os.environ["SPACEMIND_MODEL_ID"],
                filename=filename,
                revision=os.environ["SPACEMIND_MODEL_REVISION"],
                local_dir=os.environ["SPACEMIND_MODEL_PATH"],
                token=False,
            )
        except (
            requests.exceptions.ChunkedEncodingError,
            requests.exceptions.ConnectionError,
            requests.exceptions.Timeout,
        ) as exc:
            print(
                f"{filename}: {type(exc).__name__}, attempt {attempt + 1}/{MAX_ATTEMPTS}",
                flush=True,
            )
            if attempt == MAX_ATTEMPTS - 1:
                raise


if __name__ == "__main__":
    configure_http_backend(backend_factory=http_backend)
    files = HfApi().list_repo_files(
        os.environ["SPACEMIND_MODEL_ID"],
        revision=os.environ["SPACEMIND_MODEL_REVISION"],
        token=False,
    )
    failed = []
    with ThreadPoolExecutor(max_workers=32) as pool:
        pending = {pool.submit(download_file, name): name for name in files}
        for future in as_completed(pending):
            name = pending[future]
            try:
                future.result()
            except Exception as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                print(f"FAILED {name}: {type(exc).__name__}, HTTP {status}", flush=True)
                failed.append(name)
            else:
                print(f"Downloaded {name}", flush=True)
    if failed:
        raise RuntimeError(f"Download failed for {len(failed)} files: {failed}")
    print(os.environ["SPACEMIND_MODEL_PATH"])
