"""Checkpoint-owned structural layout and training-attention topology selectors."""

from __future__ import annotations

VISION_QKV_PROJECTIONS = frozenset({"separate", "packed"})
TRAINING_ATTENTION_EXECUTION_SPLIT = "split"
TRAINING_ATTENTION_EXECUTION_JOINT = "joint"
JOINT_TRAINING_ATTENTION_EXECUTIONS = frozenset({TRAINING_ATTENTION_EXECUTION_JOINT})


def normalize_vision_qkv_layout(value: str | None, *, default: str = "separate") -> str:
    resolved = default if value is None else value
    normalized = str(resolved).strip().lower()
    if normalized == "packed_mha":
        raise ValueError(
            "vision_qkv_layout='packed_mha' is retired: select 'packed' projection "
            "and operators.vision_attention={'numerics': 'packed_qkv', 'backend': 'torch_mha'} with "
            "operators.vision_attention_scaling={'numerics': 'scalar_multiply', "
            "'backend': 'torch_eager'}. Migrate old checkpoints using "
            "tools/checkpoint/migrate_artifact_schema.py --migrate-vision-attention"
        )
    if normalized not in VISION_QKV_PROJECTIONS:
        raise ValueError(f"vision_qkv_layout must be 'separate' or 'packed'; got {value!r}")
    return normalized


def normalize_training_attention_execution(value: str | None, *, default: str | None = None) -> str:
    """Canonicalize topology, including the former opt-in rotary execution alias."""
    if value is None:
        value = TRAINING_ATTENTION_EXECUTION_SPLIT if default is None else default
    normalized = str(value).strip().lower()
    if normalized == "joint_rotary":
        normalized = TRAINING_ATTENTION_EXECUTION_JOINT
    if normalized not in {TRAINING_ATTENTION_EXECUTION_SPLIT, *JOINT_TRAINING_ATTENTION_EXECUTIONS}:
        raise ValueError(f"training_attention_execution must be 'split' or 'joint'; got {value!r}")
    return normalized


def resolve_saved_training_attention_execution(top_level: str | None, nested: str | None) -> str:
    """Read the canonical field or its legacy location in the generator config."""
    execution = normalize_training_attention_execution(top_level if top_level is not None else nested)
    if nested is not None and normalize_training_attention_execution(nested) != execution:
        raise ValueError("Conflicting top-level and nested training_attention_execution values")
    return execution


__all__ = [
    "JOINT_TRAINING_ATTENTION_EXECUTIONS",
    "TRAINING_ATTENTION_EXECUTION_JOINT",
    "TRAINING_ATTENTION_EXECUTION_SPLIT",
    "VISION_QKV_PROJECTIONS",
    "normalize_training_attention_execution",
    "normalize_vision_qkv_layout",
    "resolve_saved_training_attention_execution",
]
