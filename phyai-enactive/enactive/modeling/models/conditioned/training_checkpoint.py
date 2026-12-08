"""Trainer callbacks for Conditioned generator component checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from enactive.core.checkpoint.metadata import build_training_precision_metadata
from enactive.core.checkpoint.training_callbacks import CheckpointSaveCallback

from enactive.modeling.models.conditioned.component_schema import (
    finalize_conditioned_generator_component_checkpoint,
    write_conditioned_generator_component_manifest,
)


class ConditionedGeneratorComponentManifestCallback(CheckpointSaveCallback):
    """Write the component manifest after Trainer has persisted its checkpoint."""

    def __init__(self, manifest_payload: Mapping[str, Any]):
        self.manifest_payload = dict(manifest_payload)

    def _save_artifacts(self, args: Any, state: Any, **kwargs: Any) -> None:
        checkpoint_dir = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        write_conditioned_generator_component_manifest(
            checkpoint_dir,
            {**self.manifest_payload, "global_step": int(state.global_step)},
        )


class ConditionedGeneratorComponentFinalizerCallback(CheckpointSaveCallback):
    """Strictly finalize a component checkpoint after every writer callback."""

    def _save_artifacts(self, args: Any, state: Any, **kwargs: Any) -> None:
        checkpoint_dir = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        finalize_conditioned_generator_component_checkpoint(checkpoint_dir)


def append_conditioned_generator_checkpoint_callbacks(trainer, manifest_payload: Mapping[str, Any]):
    """Append the component writer and a unique, final validation callback."""

    callbacks = trainer.callback_handler.callbacks
    callback_types = (
        ConditionedGeneratorComponentManifestCallback,
        ConditionedGeneratorComponentFinalizerCallback,
    )
    if any(isinstance(callback, callback_types) for callback in callbacks):
        raise RuntimeError("Conditioned generator component checkpoint callbacks are already registered")

    manifest_payload = {
        **manifest_payload,
        "runtime": {
            **manifest_payload["runtime"],
            **build_training_precision_metadata(trainer.trainer_runtime_config),
        },
    }
    writer = ConditionedGeneratorComponentManifestCallback(manifest_payload)
    finalizer = ConditionedGeneratorComponentFinalizerCallback()
    trainer.add_callback(writer)
    trainer.add_callback(finalizer)
    if trainer.callback_handler.callbacks[-2:] != [writer, finalizer]:
        raise RuntimeError(
            "Conditioned generator component manifest writer and finalizer must be the last callbacks"
        )
    return writer, finalizer


__all__ = [
    "ConditionedGeneratorComponentFinalizerCallback",
    "ConditionedGeneratorComponentManifestCallback",
    "append_conditioned_generator_checkpoint_callbacks",
]
