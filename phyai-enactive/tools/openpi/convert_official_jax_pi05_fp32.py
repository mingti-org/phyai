#!/usr/bin/env python3
"""Convert official JAX pi0.5 weights without the upstream BF16 load round-trip."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--openpi-root", default="../reference/openpi")
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--config-name", default="pi05_libero")
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    openpi_root = Path(args.openpi_root).expanduser().resolve()
    converter_path = openpi_root / "examples" / "convert_jax_model_to_pytorch.py"
    spec = importlib.util.spec_from_file_location("_official_openpi_jax_converter", converter_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import official converter: {converter_path}")
    converter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(converter)

    train_config = converter._config.get_config(args.config_name)
    source_model_config = train_config.model
    if not source_model_config.pi05:
        raise ValueError(f"Expected a pi0.5 config, got {args.config_name}")
    model_config = dataclasses.replace(
        source_model_config,
        dtype="float32",
        pytorch_compile_mode=None,
    )
    output_path = Path(args.output_path).expanduser().resolve()
    converter.convert_pi0_checkpoint(
        str(Path(args.checkpoint_dir).expanduser().resolve()),
        "float32",
        str(output_path),
        model_config,
    )

    provenance = {
        "contract": "enactive.openpi.pi05.jax-to-pytorch-fp32.v1",
        "reason": (
            "The upstream converter constructs PI0Pytorch from the source config's default "
            "bfloat16 dtype before applying the requested float32 output cast. This wrapper "
            "sets the construction dtype to float32 before calling the same official converter."
        ),
        "openpi_root": str(openpi_root),
        "openpi_git_head": (
            subprocess.check_output(
                ["git", "-C", str(openpi_root), "rev-parse", "HEAD"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            if (openpi_root / ".git").exists()
            else "non-git-source"
        ),
        "official_converter": str(converter_path),
        "official_converter_sha256": _sha256(converter_path),
        "checkpoint_dir": str(Path(args.checkpoint_dir).expanduser().resolve()),
        "config_name": args.config_name,
        "source_model_dtype": source_model_config.dtype,
        "construction_dtype": model_config.dtype,
        "output_precision": "float32",
    }
    (output_path / "fp32_conversion_provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(f"saved_fp32_openpi_checkpoint={output_path}")


if __name__ == "__main__":
    main()
