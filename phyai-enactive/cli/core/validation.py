from __future__ import annotations

import importlib.util
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from enactive.core.checkpoint.schema import (
    CHECKPOINT_MANIFEST_FILENAME,
    NORMALIZATION_FILENAME,
    POLICY_TOKENIZER_FILENAME,
    VLA_METADATA_FILENAME,
    checkpoint_model_family,
    load_checkpoint_manifest,
    validate_policy_safetensors_layout,
)
from enactive.core.checkpoint.policy_loader import validate_loadable_policy_checkpoint

from .config import load_yaml
from .errors import CliError


def training_checkpoint(repo, path, model: dict, data: dict, *, resume: bool = False) -> str:
    from enactive.core.checkpoint.training_init import validate_training_init

    try:
        return validate_training_init(Path(repo) / Path(path).expanduser(), model, data, resume=resume)
    except (OSError, ValueError) as exc:
        raise CliError(f"训练 checkpoint 校验失败：{exc}") from exc


@dataclass
class Check:
    name: str
    ok: bool
    level: str
    detail: str


def _exists_check(name: str, path: Path, *, level: str = "error") -> Check:
    return Check(name, path.exists(), level, str(path))


def doctor_checks(repo: str | Path) -> list[Check]:
    root = Path(repo)
    checks = [
        _exists_check("pyproject.toml", root / "pyproject.toml"),
        _exists_check("enactive package", root / "enactive"),
        _exists_check("train script", root / "scripts" / "entrypoints" / "train" / "train_enactive.py"),
        _exists_check("train launcher", root / "scripts" / "entrypoints" / "train" / "train_enactive.sh"),
        _exists_check("model configs", root / "scripts" / "configs" / "models"),
        _exists_check("data configs", root / "scripts" / "configs" / "data"),
        _exists_check("runtime configs", root / "scripts" / "configs" / "runtime"),
    ]
    checks.append(Check("accelerate executable", shutil.which("accelerate") is not None or (root / ".venv/bin/accelerate").exists(), "warning", "accelerate"))
    checks.append(Check("torch importable", importlib.util.find_spec("torch") is not None, "warning", "python package torch"))
    checks.append(Check("yaml importable", importlib.util.find_spec("yaml") is not None, "error", "python package PyYAML"))
    return checks


def checkpoint_checks(path: str | Path) -> list[Check]:
    ckpt = Path(path).expanduser()
    base = ckpt.parent if ckpt.is_file() else ckpt
    checks = [_exists_check("checkpoint path", ckpt)]

    config_path = base / "config.json"
    try:
        config_payload = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(config_payload, dict):
            raise ValueError("config.json must contain a JSON object")
        model_type = checkpoint_model_family(config_payload)
        checks.append(Check("config.json", True, "error", f"{config_path} (model_type={model_type})"))
    except Exception as exc:
        checks.append(Check("config.json", False, "error", f"{config_path}: {exc}"))

    try:
        if not validate_policy_safetensors_layout(base):
            raise ValueError("checkpoint requires verified safetensors weights")
        checks.append(Check("model weights", True, "error", "checkpoint-local safetensors layout validated"))
    except Exception as exc:
        checks.append(Check("model weights", False, "error", str(exc)))

    tokenizer_candidates = [
        base / "tokenizer.json",
        base / "tokenizer_config.json",
        base / POLICY_TOKENIZER_FILENAME,
    ]
    checks.append(
        Check(
            "tokenizer sidecar",
            any(p.is_file() for p in tokenizer_candidates),
            "warning",
            "checkpoint-local tokenizer.json, tokenizer_config.json, or "
            f"{POLICY_TOKENIZER_FILENAME}",
        )
    )

    metadata = base / VLA_METADATA_FILENAME
    checks.append(Check("vla metadata", metadata.is_file(), "error", str(metadata)))
    manifest = base / CHECKPOINT_MANIFEST_FILENAME
    manifest_payload: dict[str, Any] | None = None
    try:
        if not manifest.is_file():
            raise FileNotFoundError(
                f"required checkpoint-local manifest is missing: {manifest}"
            )
        manifest_payload = load_checkpoint_manifest(manifest)
        checks.append(Check("checkpoint manifest", True, "error", f"validated {manifest}"))
    except Exception as exc:
        checks.append(Check("checkpoint manifest", False, "error", str(exc)))

    normalization = base / NORMALIZATION_FILENAME
    normalization_declared = bool(
        manifest_payload
        and manifest_payload.get("normalization_file") == NORMALIZATION_FILENAME
    )
    checks.append(
        Check(
            "normalization",
            not normalization_declared or normalization.is_file(),
            "error",
            str(normalization) if normalization_declared else "not declared by manifest",
        )
    )
    action_tokenizer = base / "action_tokenizer_config.json"
    checks.append(
        Check(
            "action tokenizer config",
            action_tokenizer.is_file(),
            "warning",
            str(action_tokenizer),
        )
    )

    try:
        validate_loadable_policy_checkpoint(base)
        checks.append(
            Check(
                "checkpoint artifact contract",
                True,
                "error",
                "loadable policy manifest, weights, sidecars, paths, and completion state validated",
            )
        )
    except Exception as exc:
        checks.append(Check("checkpoint artifact contract", False, "error", str(exc)))
    return checks


def data_config_checks(path: str | Path, repo: str | Path, *, strict_paths: bool = False) -> list[Check]:
    from enactive.core.config.validation import validate_data_config

    cfg_path = Path(path)
    checks = [_exists_check("data config", cfg_path)]
    if not cfg_path.exists():
        return checks
    report = validate_data_config(
        load_yaml(cfg_path),
        repo=repo,
        strict_paths=strict_paths,
    )
    checks.extend(
        Check(
            issue.code,
            False,
            issue.severity,
            f"{issue.location}: {issue.message}",
        )
        for issue in report.issues
    )
    if report.ok and not report.warnings:
        checks.append(Check("data config contract", True, "info", "canonical validation passed"))
    return checks


def checks_payload(checks: list[Check]) -> dict[str, Any]:
    failed_errors = [c for c in checks if not c.ok and c.level == "error"]
    failed_warnings = [c for c in checks if not c.ok and c.level == "warning"]
    return {
        "ok": not failed_errors,
        "failed_errors": len(failed_errors),
        "failed_warnings": len(failed_warnings),
        "checks": checks,
    }


def format_checks(checks: list[Check]) -> str:
    lines = []
    for check in checks:
        mark = "OK" if check.ok else check.level.upper()
        lines.append(f"[{mark:<7}] {check.name}: {check.detail}")
    return "\n".join(lines)
