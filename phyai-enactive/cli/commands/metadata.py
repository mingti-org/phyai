from __future__ import annotations

import argparse
from pathlib import Path

from ..core.presets import PresetResolver
from ..core.paths import python_executable
from ..core.process import run_process
from ..core.validation import checkpoint_checks, checks_payload, format_checks
from ..core.output import emit


def verify_metadata(args) -> int:
    checks = [
        c
        for c in checkpoint_checks(args.checkpoint)
        if c.name
        in {
            "vla metadata",
            "checkpoint manifest",
            "normalization",
            "action tokenizer config",
            "checkpoint artifact contract",
        }
    ]
    payload = checks_payload(checks)
    emit(args, payload, format_checks(checks))
    return 0 if payload["ok"] else 1


def rebuild_metadata(args) -> int:
    resolver = PresetResolver(args.repo)
    config = resolver.resolve("data", args.config).path
    model_config = resolver.resolve("model", args.model).path
    cmd = [
        python_executable(args.repo),
        Path(args.repo) / "tools" / "data" / "save_metadata.py",
        "--config", config,
        "--model-config", model_config,
        "--output-dir", args.output_dir,
    ]
    return run_process(args, cmd, cwd=args.repo)


def register(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="metadata_command", required=True)

    p_verify = sub.add_parser("verify", help="检查 checkpoint-local metadata sidecar。")
    p_verify.add_argument("checkpoint")
    p_verify.set_defaults(func=verify_metadata)

    p_rebuild = sub.add_parser("rebuild", help="从当前 Data YAML 重建已解析的 VLA metadata。")
    p_rebuild.add_argument("--config", required=True, help="Data preset 或 YAML 路径。")
    p_rebuild.add_argument("--model", required=True, help="提供 visual history 合同的 Model preset 或 YAML 路径。")
    p_rebuild.add_argument("--output-dir", required=True)
    p_rebuild.set_defaults(func=rebuild_metadata)
