"""Explicit server configuration for the manipulation policy handler."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path

from enactive.runtime.inference.common.openai_responses import ResponsesClientConfig
from enactive.runtime.inference.common.server_config import OnlinePolicyServerConfig
from enactive.runtime.inference.manipulation.high_policy.config import (
    CodexHarnessConfig,
    ManipulationHighPolicyConfig,
)


_TRUE = {"1", "true", "yes", "on"}


def _bool_env(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    return default if value is None else value.strip().lower() in _TRUE


@dataclass(frozen=True)
class ManipulationServerConfig:
    checkpoint: Path
    runtime_path: Path | None = None
    host: str = "0.0.0.0"
    port: int = 8000
    num_inference_steps: int = 4
    seed: int = 0
    debug_dir: Path = Path("./output/enactive_sim_debug")
    compute_precision: str | None = None
    visual_memory_history_override: dict | None = None
    high_policy: ManipulationHighPolicyConfig = field(default_factory=ManipulationHighPolicyConfig)
    compile_mode: str | None = None

    def __post_init__(self) -> None:
        if self.num_inference_steps <= 0:
            raise ValueError("num_inference_steps must be positive")
        if not 0 < self.port < 65536:
            raise ValueError(f"port must be in [1, 65535], got {self.port}")

    @classmethod
    def from_env(cls) -> "ManipulationServerConfig":
        common = OnlinePolicyServerConfig.from_env(
            default_port=8000,
            default_debug_dir="./output/enactive_sim_debug",
        )
        high_policy_path = os.getenv("ENACTIVE_MANIPULATION_HIGH_POLICY_CONFIG", "").strip()
        if high_policy_path:
            high_policy = ManipulationHighPolicyConfig.from_yaml(
                high_policy_path,
                provider_override=os.getenv("ENACTIVE_MANIPULATION_HIGH_POLICY") or None,
            )
            api_key = os.getenv("ENACTIVE_MANIPULATION_HIGH_POLICY_API_KEY", "").strip()
            if api_key:
                high_policy = replace(
                    high_policy,
                    client=replace(high_policy.client, api_key=api_key),
                )
        else:
            high_policy_mode = os.getenv("ENACTIVE_MANIPULATION_HIGH_POLICY", "off").strip().lower() or "off"
            high_policy = ManipulationHighPolicyConfig(
                mode=high_policy_mode,
                client=ResponsesClientConfig(
                    responses_base_url=os.getenv(
                        "ENACTIVE_MANIPULATION_HIGH_POLICY_RESPONSES_BASE_URL", ""
                    ).strip(),
                    responses_url=os.getenv("ENACTIVE_MANIPULATION_HIGH_POLICY_RESPONSES_URL", "").strip(),
                    api_key=(
                        os.getenv("ENACTIVE_MANIPULATION_HIGH_POLICY_API_KEY", "").strip()
                        or os.getenv("OPENAI_API_KEY", "").strip()
                    ),
                ),
                codex_harness=CodexHarnessConfig(
                    model=os.getenv("ENACTIVE_MANIPULATION_HIGH_POLICY_MODEL", "").strip(),
                    reasoning_effort=os.getenv("ENACTIVE_MANIPULATION_HIGH_POLICY_REASONING", "xhigh").strip(),
                    progress_timeout_s=float(
                        os.getenv("ENACTIVE_MANIPULATION_HIGH_POLICY_PROGRESS_TIMEOUT", "300")
                    ),
                    summary_stall_timeout_s=float(
                        os.getenv("ENACTIVE_MANIPULATION_HIGH_POLICY_SUMMARY_STALL_TIMEOUT", "120")
                    ),
                    response_retries=max(
                        0,
                        int(os.getenv("ENACTIVE_MANIPULATION_HIGH_POLICY_RETRIES", "2")),
                    ),
                    max_output_tokens=max(
                        256,
                        int(os.getenv("ENACTIVE_MANIPULATION_HIGH_POLICY_MAX_OUTPUT_TOKENS", "4096")),
                    ),
                    max_stalled_tool_rounds=max(
                        1,
                        int(os.getenv("ENACTIVE_MANIPULATION_HIGH_POLICY_MAX_STALLED_TOOL_ROUNDS", "3")),
                    ),
                    max_images=max(1, int(os.getenv("ENACTIVE_MANIPULATION_HIGH_POLICY_MAX_IMAGES", "2"))),
                    response_path=os.getenv("ENACTIVE_MANIPULATION_HIGH_POLICY_RESPONSE", "").strip(),
                    task_memory_dir=os.getenv("ENACTIVE_MANIPULATION_HIGH_POLICY_TASK_MEMORY_DIR", "").strip(),
                    global_memory_path=os.getenv("ENACTIVE_MANIPULATION_HIGH_POLICY_GLOBAL_MEMORY", "").strip(),
                    reference_memory_dir=os.getenv(
                        "ENACTIVE_MANIPULATION_HIGH_POLICY_REFERENCE_MEMORY", ""
                    ).strip(),
                    sam3_checkpoint=os.getenv(
                        "ENACTIVE_MANIPULATION_HIGH_POLICY_SAM3_CHECKPOINT", ""
                    ).strip(),
                    sam3_device=os.getenv(
                        "ENACTIVE_MANIPULATION_HIGH_POLICY_SAM3_DEVICE", "cuda"
                    ).strip(),
                    vla_pick_contract=os.getenv(
                        "ENACTIVE_MANIPULATION_HIGH_POLICY_VLA_PICK_CONTRACT",
                        "memory_guided",
                    ).strip(),
                    learn_memory=_bool_env("ENACTIVE_MANIPULATION_HIGH_POLICY_LEARN_MEMORY"),
                    strict=_bool_env("ENACTIVE_MANIPULATION_HIGH_POLICY_STRICT"),
                ),
            )
        return cls(
            checkpoint=common.checkpoint,
            runtime_path=common.runtime_path,
            host=common.host,
            port=common.port,
            num_inference_steps=common.num_inference_steps,
            seed=common.seed,
            debug_dir=common.debug_dir,
            compute_precision=common.compute_precision,
            compile_mode=common.compile_mode,
            visual_memory_history_override=common.visual_memory_history_override,
            high_policy=high_policy,
        )


__all__ = ["ManipulationServerConfig"]
