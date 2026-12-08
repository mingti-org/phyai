"""Explicit configuration for manipulation high-policy providers."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from enactive.core.common.config_loading import (
    dataclass_from_mapping,
    pop_mapping,
    reject_unknown_keys,
)
from enactive.runtime.inference.common.high_policy_config import (
    read_high_policy_yaml,
    validate_high_policy_keys,
    validate_responses_endpoint,
)
from enactive.runtime.inference.common.openai_responses import ResponsesClientConfig
from .registry import registered_manipulation_high_policy_modes


@dataclass(frozen=True)
class CodexHarnessConfig:
    model: str = ""
    reasoning_effort: str | None = "xhigh"
    reasoning_summary: str | None = "auto"
    progress_timeout_s: float = 300.0
    summary_stall_timeout_s: float = 120.0
    response_retries: int = 2
    response_retry_base_delay_s: float = 5.0
    response_retry_max_delay_s: float = 30.0
    max_output_tokens: int = 4096
    max_stalled_tool_rounds: int = 3
    max_planner_turns: int = 100
    max_images: int = 2
    response_path: str = ""
    task_memory_dir: str = ""
    global_memory_path: str = ""
    reference_memory_dir: str = ""
    memory_mode: Literal["full", "no_task_memory", "none"] = "full"
    completion_mode: Literal["environment", "planner_visual_environment_scored"] = "environment"
    artifact_dir: str = "outputs/eval/harness-vla/agent-artifacts"
    sam3_checkpoint: str = ""
    sam3_device: Literal["cpu", "cuda"] = "cuda"
    vla_pick_contract: Literal["memory_guided", "grasp_only"] = "memory_guided"
    vla_tool_contract: Literal["macros", "single_chunk"] = "macros"
    learn_memory: bool = False
    strict: bool = False

    def __post_init__(self) -> None:
        if not math.isfinite(self.progress_timeout_s) or self.progress_timeout_s <= 0:
            raise ValueError("Codex Harness progress timeout must be positive")
        if not math.isfinite(self.summary_stall_timeout_s) or self.summary_stall_timeout_s <= 0:
            raise ValueError("Codex Harness summary-stall timeout must be positive")
        if self.summary_stall_timeout_s > self.progress_timeout_s:
            raise ValueError("Codex Harness summary-stall timeout cannot exceed progress timeout")
        if self.response_retries < 0:
            raise ValueError("Codex Harness response_retries must be non-negative")
        if not math.isfinite(self.response_retry_base_delay_s) or self.response_retry_base_delay_s < 0:
            raise ValueError("Codex Harness response_retry_base_delay_s must be non-negative")
        if (not math.isfinite(self.response_retry_max_delay_s)
                or self.response_retry_max_delay_s < self.response_retry_base_delay_s):
            raise ValueError(
                "Codex Harness response_retry_max_delay_s cannot be smaller than "
                "response_retry_base_delay_s"
            )
        if self.max_stalled_tool_rounds <= 0:
            raise ValueError("Codex Harness max_stalled_tool_rounds must be positive")
        if self.max_planner_turns <= 0:
            raise ValueError("Codex Harness max_planner_turns must be positive")
        if self.max_images <= 0 or self.max_output_tokens <= 0:
            raise ValueError("Codex Harness max_images and max_output_tokens must be positive")
        if self.sam3_device not in {"cpu", "cuda"}:
            raise ValueError("Codex Harness sam3_device must be 'cpu' or 'cuda'")
        if self.vla_pick_contract not in {"memory_guided", "grasp_only"}:
            raise ValueError(
                "Codex Harness vla_pick_contract must be 'memory_guided' or 'grasp_only'"
            )
        if self.vla_tool_contract not in {"macros", "single_chunk"}:
            raise ValueError(
                "Codex Harness vla_tool_contract must be 'macros' or 'single_chunk'"
            )
        if self.memory_mode not in {"full", "no_task_memory", "none"}:
            raise ValueError("Codex Harness memory_mode must be 'full', 'no_task_memory', or 'none'")
        if self.completion_mode not in {"environment", "planner_visual_environment_scored"}:
            raise ValueError(
                "Codex Harness completion_mode must be 'environment' or "
                "'planner_visual_environment_scored'"
            )


@dataclass(frozen=True)
class ManipulationHighPolicyConfig:
    mode: str = "off"
    client: ResponsesClientConfig = field(default_factory=ResponsesClientConfig)
    codex_harness: CodexHarnessConfig = field(default_factory=CodexHarnessConfig)

    def __post_init__(self) -> None:
        validate_responses_endpoint(self.client, field="client")

    @classmethod
    def from_mapping(
        cls,
        payload: dict[str, Any],
        *,
        source: str = "manipulation high-policy config",
        provider_override: str | None = None,
    ) -> "ManipulationHighPolicyConfig":
        validate_high_policy_keys(payload, source=source)
        data = dict(payload)
        configured_provider = str(data.pop("provider", "")).strip().lower()
        if not configured_provider:
            raise ValueError(f"{source}.provider is required")
        provider_sections = set(registered_manipulation_high_policy_modes())
        providers = {"off", *provider_sections}
        if configured_provider not in providers:
            raise ValueError(
                f"{source}.provider must be one of: {', '.join(sorted(providers))}"
            )
        override = str(provider_override or "").strip().lower()
        if override and override not in {"off", configured_provider}:
            raise ValueError(
                f"High-policy override {override!r} does not match configured provider "
                f"{configured_provider!r}; only the same provider or 'off' is allowed"
            )
        inactive_sections = provider_sections.intersection(data) - {configured_provider}
        if configured_provider == "off" and "client" in data:
            inactive_sections.add("client")
        if inactive_sections:
            raise ValueError(
                f"{source} contains sections for inactive providers: {', '.join(sorted(inactive_sections))}"
            )
        client_payload = pop_mapping(data, "client", source=source)
        if "api_key" in client_payload:
            raise ValueError(f"{source}.client.api_key must come from auth or the environment, not YAML")
        harness_payload = pop_mapping(data, "codex_harness", source=source)
        reject_unknown_keys(data, set(), source=source)
        return cls(
            mode=override or configured_provider,
            client=dataclass_from_mapping(
                ResponsesClientConfig,
                client_payload,
                source=f"{source}.client",
            ),
            codex_harness=dataclass_from_mapping(
                CodexHarnessConfig,
                harness_payload,
                source=f"{source}.codex_harness",
            ),
        )

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        *,
        provider_override: str | None = None,
    ) -> "ManipulationHighPolicyConfig":
        source = str(Path(path).expanduser())
        return cls.from_mapping(
            read_high_policy_yaml(path, label="manipulation high-policy"),
            source=source,
            provider_override=provider_override,
        )


__all__ = ["CodexHarnessConfig", "ManipulationHighPolicyConfig"]
