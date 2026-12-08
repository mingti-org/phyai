from __future__ import annotations

import logging
from pathlib import Path
from collections.abc import Callable, Mapping
from typing import Any

from enactive.core.checkpoint.export_coordination import (
    CheckpointExportLock,
    wait_for_checkpoint_config,
)
from enactive.core.checkpoint.policy_loader import validate_loadable_policy_checkpoint
from enactive.core.checkpoint.validate import checkpoint_config_path, validate_enactive_checkpoint
from enactive.modeling.models.common.registry import registered_model_types, resolve_enactive_model_class

logger = logging.getLogger(__name__)


def _ensure_checkpoint_directory(
    path: str | Path | None,
    *,
    reuse: Callable[[Path], None],
    export: Callable[[Path], None],
    force: bool = False,
    wait_timeout_s: int = 7200,
) -> str | None:
    """Reuse a valid artifact or create it once under the export lock.

    The caller owns artifact-specific validation and export.  This helper owns
    the shared existence, lock, wait, and second-check protocol.
    """
    if not path:
        return path

    output_path = Path(path).expanduser()
    config_path = checkpoint_config_path(output_path)
    if config_path.exists() and not force:
        reuse(output_path)
        return str(output_path)

    lock_path = output_path.parent / f".{output_path.name}.export.lock"
    with CheckpointExportLock(lock_path, timeout_s=wait_timeout_s):
        if config_path.exists() and not force:
            reuse(output_path)
            return str(output_path)
        export(output_path)

    wait_for_checkpoint_config(output_path, timeout_s=wait_timeout_s)
    reuse(output_path)
    return str(output_path)


def ensure_enactive_init_checkpoint(
    *,
    model_name_or_path: str | None,
    model_type: str | None,
    export_kwargs: Mapping[str, Any] | None = None,
    validation_kwargs: Mapping[str, Any] | None = None,
    force_export_init: bool = False,
    wait_timeout_s: int = 7200,
) -> str | None:
    if not model_name_or_path:
        return model_name_or_path

    output_path = Path(model_name_or_path).expanduser()
    expected_model_type = str(model_type).strip().lower() if model_type else None
    if expected_model_type is not None:
        try:
            resolve_enactive_model_class(expected_model_type)
        except (ImportError, ValueError) as exc:
            raise ValueError(
                f"Unknown model_type={model_type!r}. Available model types: {', '.join(registered_model_types())}"
            ) from exc
    validation = dict(validation_kwargs or {})

    def reuse(path: Path) -> None:
        validate_loadable_policy_checkpoint(path)
        found_model_type = validate_enactive_checkpoint(
            path,
            expected_model_type,
            **validation,
        )
        logger.info(
            "Using existing Enactive init checkpoint: %s (model_type=%s)",
            path,
            found_model_type,
        )

    def export(path: Path) -> None:
        if expected_model_type is None:
            raise ValueError(
                "model_type is required when auto-exporting a missing Enactive init checkpoint. "
                "Set model.model_type in the model config YAML."
            )
        model_cls = resolve_enactive_model_class(expected_model_type)
        kwargs = dict(export_kwargs or {})
        kwargs["output_dir"] = str(path)
        model_cls.export_init_checkpoint(**kwargs)

    return _ensure_checkpoint_directory(
        output_path,
        reuse=reuse,
        export=export,
        force=force_export_init,
        wait_timeout_s=wait_timeout_s,
    )
