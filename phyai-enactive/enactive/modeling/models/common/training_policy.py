from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelTrainingPolicy:
    """Runtime trainability policy applied before Trainer wraps the model."""

    tune_understander: bool = True
    tune_generator: bool = True
    tune_bridge: bool = True
    use_understander_lora: bool = False
    lora_r: int = 128
    lora_alpha: int = 256
    lora_dropout: float = 0.05
    freeze_understander_visual_encoder: bool = False
    train_architecture: str = "full"
    use_gradient_checkpointing: bool = False
    gradient_checkpointing_understander: bool = True
    gradient_checkpointing_generator: bool = True
