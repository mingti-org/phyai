"""RL environment backend contracts.

The RL trainer should only depend on these contracts. Simulator-specific
orchestration lives behind a registered backend.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


MEASURED_CRITIC_ACTION = "measured_position_normalized_v1"


@dataclass(frozen=True)
class EnvBuildContext:
    config_path: Path
    run_output_dir: Path
    run_metadata: dict[str, Any]
    reward: dict[str, Any]
    summary: dict[str, Any]
    evaluate: bool


@dataclass(frozen=True)
class EnvConfigPair:
    train: dict[str, Any]
    eval: dict[str, Any]


@runtime_checkable
class RLTFeatureBackend(Protocol):
    name: str

    def rlt_feature_contract(self, config: dict, *, root: Path, manifest: dict, action_dim: int) -> dict:
        """Resolve portable coordinates and optional actor_output_activations bounds without an executor."""


@runtime_checkable
class RLTExecutionGuardBackend(Protocol):
    def validate_execution_guard(self, spec: Mapping[str, Any]) -> None:
        """Validate the limits enforced by the episode environment's check_execution before each actor chunk."""


class RLEnvBackend(Protocol):
    name: str

    def validate_config(
        self,
        config: dict[str, Any],
        *,
        common: dict[str, Any],
    ) -> dict[str, Any]:
        """Return environment-derived summary fields, including known RLT action_units in robot-axis order."""

    def build_rlinf_envs(
        self,
        config: dict[str, Any],
        *,
        context: EnvBuildContext,
    ) -> EnvConfigPair:
        """Build RLinf train/eval env configs."""

    def env_worker_class(self) -> Any:
        """Return the RLinf EnvWorker class for this backend."""

    def validate_rlinf_config(self, cfg: Any) -> None:
        """Validate generated Hydra config before launching RLinf workers."""

    def plan_metadata(
        self,
        *,
        config: dict[str, Any],
        summary: dict[str, Any],
        generated_config: dict[str, Any],
    ) -> dict[str, Any]:
        """Return backend-specific run-plan fields."""

    def describe_plan(self, plan: Any) -> dict[str, Any]:
        """Return backend-specific JSON payload fields for `enactive train plan JOB`."""

    def check_workers(
        self,
        config: dict[str, Any],
        *,
        timeout: float,
    ) -> dict[str, Any]:
        """Check backend worker health for the CLI."""

    def ensure_ready(
        self,
        plan: Any,
        *,
        service_only: bool,
        shutdown_after_check: bool,
        timeout: float | None,
        service_timeout: float | None,
        request_timeout: float,
    ) -> dict[str, Any]:
        """Start/check external services required before rollout."""

    def should_check_readiness(self, plan: Any) -> bool:
        """Return whether launch must probe external backend services first."""

    def stop_workers(
        self,
        plan: Any,
        *,
        services: bool,
        raise_on_error: bool,
    ) -> dict[str, Any]:
        """Stop external backend workers/services."""


def build_video_cfg(value: Any, *, base_dir: str) -> dict[str, Any]:
    """Return the RLinf video config every env backend must expose."""

    cfg = dict(value or {})
    cfg.setdefault("save_video", False)
    cfg.setdefault("info_on_video", False)
    cfg.setdefault("fps", 10)
    cfg["video_base_dir"] = str(base_dir)
    if not str(cfg["video_base_dir"]).strip():
        raise ValueError("video_cfg.video_base_dir must be non-empty")
    return cfg
