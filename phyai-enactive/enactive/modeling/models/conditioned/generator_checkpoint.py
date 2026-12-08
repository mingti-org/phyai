"""Initialization and validation of Conditioned generator component checkpoints."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from enactive.core.checkpoint.export_coordination import (
    require_export_argument,
)
from enactive.core.checkpoint.ensure import _ensure_checkpoint_directory
from enactive.modeling.models.conditioned.component_schema import (
    finalize_conditioned_generator_component_checkpoint,
)
from enactive.modeling.models.conditioned.generator_init_export import export_conditioned_generator_init


logger = logging.getLogger(__name__)


def ensure_conditioned_generator_checkpoint(
    *,
    model_name_or_path: str | None,
    gr00t_checkpoint: str | None = None,
    depth_anything_checkpoint: str | None = None,
    dinov2_encoder_name: str = "vits",
    force_export_init: bool = False,
    device: str | None = None,
    wait_timeout_s: int = 7200,
) -> str | None:
    env_depth_checkpoint = os.environ.get("ENACTIVE_DEPTH_ANYTHING_CKPT")
    if env_depth_checkpoint:
        if (
            depth_anything_checkpoint
            and env_depth_checkpoint != depth_anything_checkpoint
        ):
            logger.info(
                "ENACTIVE_DEPTH_ANYTHING_CKPT overrides depth_anything_checkpoint: %s -> %s",
                depth_anything_checkpoint,
                env_depth_checkpoint,
            )
        depth_anything_checkpoint = env_depth_checkpoint

    def reuse(path: Path) -> None:
        finalize_conditioned_generator_component_checkpoint(path)
        logger.info("Using existing Conditioned generator checkpoint: %s", path)

    def export(path: Path) -> None:
        export_conditioned_generator_init(
            gr00t_checkpoint=require_export_argument(
                "gr00t_checkpoint",
                gr00t_checkpoint,
                reason="auto-export conditioned generator",
            ),
            depth_anything_checkpoint=require_export_argument(
                "depth_anything_checkpoint",
                depth_anything_checkpoint,
                reason="auto-export conditioned generator",
            ),
            output_dir=str(path),
            dinov2_encoder_name=dinov2_encoder_name,
            device=device,
        )

    return _ensure_checkpoint_directory(
        model_name_or_path,
        reuse=reuse,
        export=export,
        force=force_export_init,
        wait_timeout_s=wait_timeout_s,
    )


__all__ = ["ensure_conditioned_generator_checkpoint"]
