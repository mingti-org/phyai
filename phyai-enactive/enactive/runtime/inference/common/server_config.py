"""Shared environment parsing for the canonical policy server.

Task handlers keep their own action and lifecycle settings, while checkpoint,
runtime and process settings are resolved through this small common contract.
"""

from __future__ import annotations

import os
import json
from dataclasses import dataclass
from pathlib import Path

from enactive.runtime.inference.common.checkpoint import resolve_num_inference_steps


@dataclass(frozen=True)
class OnlinePolicyServerConfig:
    """Common server settings shared by navigation and manipulation."""

    checkpoint: Path
    runtime_path: Path | None
    host: str
    port: int
    num_inference_steps: int
    seed: int
    debug_dir: Path
    compute_precision: str | None
    visual_memory_history_override: dict | None
    compile_mode: str | None = None

    def __post_init__(self) -> None:
        if not self.host.strip():
            raise ValueError("server host must not be empty")
        if not 0 < self.port < 65536:
            raise ValueError(f"port must be in [1, 65535], got {self.port}")
        if self.num_inference_steps <= 0:
            raise ValueError("num_inference_steps must be positive")

    @classmethod
    def from_env(
        cls,
        *,
        default_port: int,
        default_debug_dir: str | Path,
    ) -> "OnlinePolicyServerConfig":
        checkpoint_value = os.getenv("ENACTIVE_SIM_MODEL_PATH", "").strip()
        if not checkpoint_value:
            raise FileNotFoundError("ENACTIVE_SIM_MODEL_PATH is required")
        checkpoint = Path(checkpoint_value).expanduser().resolve()

        runtime_value = os.getenv("ENACTIVE_SIM_INFERENCE_RUNTIME", "").strip()
        runtime_path = Path(runtime_value).expanduser().resolve() if runtime_value else None

        history_override_value = os.getenv("ENACTIVE_SIM_VISUAL_MEMORY_HISTORY_OVERRIDE", "").strip()
        history_override = None
        if history_override_value:
            try:
                decoded = json.loads(history_override_value)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "ENACTIVE_SIM_VISUAL_MEMORY_HISTORY_OVERRIDE must be a JSON history mapping"
                ) from exc
            if not isinstance(decoded, dict):
                raise ValueError(
                    "ENACTIVE_SIM_VISUAL_MEMORY_HISTORY_OVERRIDE must be a JSON history mapping"
                )
            history_override = decoded

        return cls(
            checkpoint=checkpoint,
            runtime_path=runtime_path,
            host=os.getenv("ENACTIVE_SIM_HOST", "0.0.0.0").strip() or "0.0.0.0",
            port=int(os.getenv("ENACTIVE_SIM_PORT", str(default_port))),
            num_inference_steps=resolve_num_inference_steps(checkpoint),
            seed=int(os.getenv("ENACTIVE_SIM_POLICY_SEED", "0")),
            debug_dir=Path(os.getenv("ENACTIVE_SIM_DEBUG_DIR", str(default_debug_dir))).expanduser(),
            compute_precision=os.getenv("ENACTIVE_SIM_COMPUTE_PRECISION") or None,
            compile_mode=os.getenv("ENACTIVE_SIM_COMPILE_MODE") or None,
            visual_memory_history_override=history_override,
        )


__all__ = ["OnlinePolicyServerConfig"]
