"""Resolve environment settings before constructing a navigation policy handler.

The immutable configuration is passed explicitly into NavigationPolicyHandler.
Importing the handler does not read checkpoint files or initialize runtime state.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from enactive.core.checkpoint.metadata import find_checkpoint_metadata_paths
from enactive.runtime.inference.navigation.checkpoint_runtime import (
    resolve_canonical_history_target_path_length_m,
    resolve_canonical_sampling_rule,
    resolve_embodiment_id,
    resolve_hist_key_action_horizon,
    resolve_hist_token_horizon,
    resolve_understander_image_size_from_checkpoint,
    resolve_understander_sampling_config,
    resolve_trajectory_representation,
    resolve_valid_action_dim,
)
from enactive.core.checkpoint.loading import resolve_prompt_path
from enactive.runtime.inference.common.checkpoint import (
    resolve_state_input_mode,
    resolve_visual_memory_config,
)
from enactive.runtime.inference.common.action_noise import (
    normalize_action_noise_mode,
    normalize_action_noise_namespace,
)
from enactive.runtime.inference.common.server_config import OnlinePolicyServerConfig
from enactive.runtime.inference.navigation.high_policy.config import HighPolicyConfig
from enactive.runtime.protocol import default_chunk_execute_horizon
from enactive.runtime.inference.common.stateful_policy import normalize_policy_memory_mode

_STOP_MODE_ALIASES = {
    "": "raw",
    "raw": "raw",
    "none": "raw",
    "off": "raw",
    "guard": "guarded",
    "guarded": "guarded",
    "no_early_stop": "no_early_stop",
    "no_early": "no_early_stop",
}

_SUMMARY_MODE_ALIASES = {
    "": "generated",
    "on": "generated",
    "generated": "generated",
    "online": "generated",
    "carry": "generated",
    "carry_forward": "generated",
    "empty": "empty",
    "blank": "empty",
    "off": "empty",
    "none": "empty",
    "no_summary": "empty",
    "no_completion": "no_completion",
    "no_complete": "no_completion",
    "filter_completion": "no_completion",
    "filter_completed": "no_completion",
    "gt_like": "gt_like",
    "gt": "gt_like",
    "oracle": "gt_like",
    "oracle_progress": "gt_like",
    "scripted": "gt_like",
    "scripted_progress": "gt_like",
}

def _validate_segment_low_policy(scheduler: str, low_policy_mode: str) -> None:
    if scheduler == "segment" and low_policy_mode in {
        "gt",
        "oracle",
        "gt_oracle",
        "teacher",
        "teacher_oracle",
    }:
        raise ValueError(
            "segment high-policy scheduling requires an instruction-following low policy; "
            "GT/oracle low-policy modes ignore the issued segment instruction"
        )


@dataclass(frozen=True)
class NavigationServerConfig:
    """All env-derived settings for the navigation handler (ENACTIVE_SIM_* interface)."""

    # ---- checkpoint / metadata ----
    model_path: str
    runtime_path: Path | None
    compute_precision: str | None
    visual_memory_history_override: dict[str, Any] | None
    metadata_path: str
    action_dim: int
    prompt_path: str
    prompt_source: str
    embodiment_id: int
    hist_key_action_horizon: int
    hist_token_horizon: int
    canonical_history_target_path_length_m: float | None
    canonical_sampling_rule: dict | None
    state_input_mode: str
    action_state_source: str
    visual_memory_config: dict[str, Any]
    visual_memory_history_diagnostics: dict[str, Any]
    understander_sampling_config: dict[str, Any]
    understander_image_height: int
    understander_image_width: int
    trajectory_representation: str
    context_mix: str | None
    # ---- server / debug ----
    debug_dir: Path
    save_server_debug: bool
    server_debug_every_n: int
    record_requests_dir: str
    explain_mode: str
    visual_history_ablation_mode: str
    port: int
    num_inference_steps: int
    action_noise_mode: str
    action_noise_seed: int
    action_noise_namespace: str
    action_noise_std: float
    # ---- action emission ----
    disable_past_actions: bool
    low_policy_mode: str
    gt_oracle_lookahead_points: int
    gt_oracle_goal_radius: float
    gt_oracle_max_steps: int
    gt_oracle_stop_radius: float
    # ---- stop gate ----
    stop_mode: str
    stop_min_step: int
    stop_confirm_steps: int
    stop_max_endpoint_dist_m: float
    stop_fallback_action: int
    progress_stop_gate: bool
    progress_force_stop: bool
    progress_force_max_endpoint_dist_m: float
    progress_force_small_movement_steps: int
    progress_force_stagnation_steps: int
    # ---- summary memory ----
    summary_max_new_tokens: int
    summary_mode: str
    gt_progress_path: str
    summary_fallback_max_chars: int
    # ---- high policy ----
    high_policy: HighPolicyConfig
    normalization_task: str | None = None
    normalization_path: str | None = None
    policy_memory_mode: str = "episode"
    compile_mode: str | None = None
    host: str = "0.0.0.0"

    @property
    def action_execute_horizon(self) -> int:
        """Default execution prefix derived from the checkpoint action horizon."""

        return default_chunk_execute_horizon(self.hist_token_horizon)

    @classmethod
    def from_env(cls, repo_root: Path, num_history_frames: int = 8) -> "NavigationServerConfig":
        common = OnlinePolicyServerConfig.from_env(
            default_port=9998,
            default_debug_dir="./output/tmps1",
        )
        model_path = str(common.checkpoint)
        ckpt_metadata_path, _ = find_checkpoint_metadata_paths(model_path)
        metadata_path = os.getenv("ENACTIVE_SIM_METADATA_PATH", "").strip() or ckpt_metadata_path
        if not metadata_path:
            raise FileNotFoundError(
                "Simulator eval metadata not found. Expected checkpoint-local "
                "`vla_metadata.json`, or set ENACTIVE_SIM_METADATA_PATH explicitly."
            )

        hist_token_horizon = resolve_hist_token_horizon(model_path)

        high_policy = HighPolicyConfig.from_env()
        low_policy_mode = os.getenv("ENACTIVE_SIM_LOW_POLICY_MODE", "model").strip().lower()
        _validate_segment_low_policy(high_policy.scheduler, low_policy_mode)

        prompt_path, prompt_source = resolve_prompt_path(model_path, env_var="ENACTIVE_SIM_PROMPT_PATH")
        understander_image_height, understander_image_width = resolve_understander_image_size_from_checkpoint(
            model_path
        )
        action_noise_std = float(os.getenv("ENACTIVE_SIM_ACTION_NOISE_STD", "1.0"))
        if not math.isfinite(action_noise_std) or action_noise_std <= 0.0:
            raise ValueError("ENACTIVE_SIM_ACTION_NOISE_STD must be finite and positive")
        action_noise_mode = os.getenv("ENACTIVE_SIM_ACTION_NOISE_MODE", "auto").strip()
        action_state_source = (
            os.getenv("ENACTIVE_SIM_ACTION_STATE_SOURCE", "episode_relative").strip().lower() or "episode_relative"
        )
        if action_state_source not in {"episode_relative", "adapter_state", "zero"}:
            raise ValueError("ENACTIVE_SIM_ACTION_STATE_SOURCE must be one of episode_relative, adapter_state, zero")
        visual_memory_history_diagnostics: dict[str, Any] = {}
        visual_memory_config = resolve_visual_memory_config(
            model_path,
            history_override=common.visual_memory_history_override,
            diagnostics=visual_memory_history_diagnostics,
        )

        return cls(
            policy_memory_mode=normalize_policy_memory_mode(os.getenv("ENACTIVE_SIM_POLICY_MEMORY_MODE")),
            model_path=model_path,
            normalization_task=os.getenv("ENACTIVE_SIM_NORMALIZATION_TASK", "").strip() or None,
            normalization_path=os.getenv("ENACTIVE_SIM_NORMALIZATION_PATH", "").strip() or None,
            metadata_path=metadata_path,
            action_dim=resolve_valid_action_dim(model_path),
            prompt_path=prompt_path,
            prompt_source=prompt_source,
            embodiment_id=resolve_embodiment_id(model_path),
            hist_key_action_horizon=resolve_hist_key_action_horizon(model_path, default=num_history_frames),
            hist_token_horizon=hist_token_horizon,
            canonical_history_target_path_length_m=resolve_canonical_history_target_path_length_m(model_path),
            canonical_sampling_rule=resolve_canonical_sampling_rule(model_path),
            state_input_mode=resolve_state_input_mode(
                model_path, override=os.getenv("ENACTIVE_SIM_STATE_INPUT_MODE", "").strip() or None,
            ),
            action_state_source=action_state_source,
            visual_memory_config=visual_memory_config,
            visual_memory_history_diagnostics=visual_memory_history_diagnostics,
            understander_sampling_config=resolve_understander_sampling_config(
                model_path, visual_memory_config=visual_memory_config,
            ),
            understander_image_height=understander_image_height,
            understander_image_width=understander_image_width,
            trajectory_representation=resolve_trajectory_representation(model_path),
            context_mix=(
                os.environ["ENACTIVE_SIM_CONTEXT_MIX"].strip()
                if os.getenv("ENACTIVE_SIM_CONTEXT_MIX")
                else None
            ),
            debug_dir=common.debug_dir,
            save_server_debug=os.getenv("ENACTIVE_SIM_SAVE_SNAPSHOTS", "0").strip().lower()
            not in {"0", "false", "no", "off"},
            server_debug_every_n=max(1, int(os.getenv("ENACTIVE_SIM_SNAPSHOT_EVERY_N", "1"))),
            record_requests_dir=os.getenv("ENACTIVE_SIM_RECORD_REQUESTS_DIR", "").strip(),
            explain_mode=os.getenv("ENACTIVE_SIM_EXPLAIN", "0").strip().lower() or "0",
            visual_history_ablation_mode=os.getenv("ENACTIVE_SIM_VISUAL_HISTORY_ABLATION", "none").strip().lower()
            or "none",
            runtime_path=common.runtime_path,
            compute_precision=common.compute_precision,
            compile_mode=common.compile_mode,
            visual_memory_history_override=common.visual_memory_history_override,
            host=common.host,
            port=common.port,
            num_inference_steps=common.num_inference_steps,
            action_noise_mode=normalize_action_noise_mode(action_noise_mode),
            action_noise_seed=int(os.getenv("ENACTIVE_SIM_ACTION_NOISE_SEED", "0")),
            action_noise_namespace=normalize_action_noise_namespace(
                os.getenv("ENACTIVE_SIM_ACTION_NOISE_NAMESPACE")
            ),
            action_noise_std=action_noise_std,
            disable_past_actions=os.getenv("ENACTIVE_SIM_DISABLE_PAST_ACTIONS", "0").strip().lower()
            in {"1", "true", "yes", "on"},
            low_policy_mode=low_policy_mode,
            gt_oracle_lookahead_points=max(1, int(os.getenv("ENACTIVE_SIM_GT_ORACLE_LOOKAHEAD_POINTS", "3"))),
            gt_oracle_goal_radius=float(os.getenv("ENACTIVE_SIM_GT_ORACLE_GOAL_RADIUS", "0.35")),
            gt_oracle_max_steps=max(1, int(os.getenv("ENACTIVE_SIM_GT_ORACLE_MAX_STEPS", "80"))),
            gt_oracle_stop_radius=float(os.getenv("ENACTIVE_SIM_GT_ORACLE_STOP_RADIUS", "0.75")),
            stop_mode=_STOP_MODE_ALIASES.get(os.getenv("ENACTIVE_SIM_STOP_MODE", "raw").strip().lower(), "raw"),
            stop_min_step=int(os.getenv("ENACTIVE_SIM_STOP_MIN_STEP", "12")),
            stop_confirm_steps=int(os.getenv("ENACTIVE_SIM_STOP_CONFIRM_STEPS", "2")),
            stop_max_endpoint_dist_m=float(os.getenv("ENACTIVE_SIM_STOP_MAX_ENDPOINT_DIST_M", "0.25")),
            stop_fallback_action=int(os.getenv("ENACTIVE_SIM_STOP_FALLBACK_ACTION", "1")),
            progress_stop_gate=os.getenv("ENACTIVE_SIM_PROGRESS_STOP_GATE", "1").strip().lower()
            not in {"0", "false", "no", "off"},
            progress_force_stop=os.getenv("ENACTIVE_SIM_PROGRESS_FORCE_STOP", "1").strip().lower()
            not in {"0", "false", "no", "off"},
            progress_force_max_endpoint_dist_m=float(
                os.getenv("ENACTIVE_SIM_PROGRESS_FORCE_MAX_ENDPOINT_DIST_M", "0.15")
            ),
            progress_force_small_movement_steps=int(os.getenv("ENACTIVE_SIM_PROGRESS_FORCE_SMALL_MOVEMENT_STEPS", "1")),
            progress_force_stagnation_steps=int(os.getenv("ENACTIVE_SIM_PROGRESS_FORCE_STAGNATION_STEPS", "1")),
            summary_max_new_tokens=int(os.getenv("ENACTIVE_SIM_SUMMARY_MAX_NEW_TOKENS", "160")),
            summary_mode=_SUMMARY_MODE_ALIASES.get(
                os.getenv("ENACTIVE_SIM_SUMMARY_MODE", "generated").strip().lower(), "generated"
            ),
            gt_progress_path=os.getenv("ENACTIVE_SIM_GT_PROGRESS_PATH", "").strip(),
            summary_fallback_max_chars=max(32, int(os.getenv("ENACTIVE_SIM_SUMMARY_FALLBACK_MAX_CHARS", "240"))),
            high_policy=high_policy,
        )
