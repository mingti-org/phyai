from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


DEFAULT_REPOSITORY = "USC-PSI-Lab/psi-model"
DEFAULT_REVISION = "40387265a606adc7f8dd55b289ab400b4b86ab40"
VLM_DIRECTORY = "psi0/pre.fast.1by1.2601091803.ckpt.ego200k.he30k"
ACTION_DIRECTORY = "psi0/postpre.1by1.pad36.2601131206.ckpt.he30k"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download the official Psi0 baseline weights.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--repository", default=DEFAULT_REPOSITORY)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    snapshot_download(
        repo_id=args.repository,
        revision=args.revision,
        local_dir=output_dir,
        allow_patterns=[f"{VLM_DIRECTORY}/**", f"{ACTION_DIRECTORY}/**"],
    )
    print(output_dir / VLM_DIRECTORY)
    print(output_dir / ACTION_DIRECTORY / "action_header.safetensors")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
