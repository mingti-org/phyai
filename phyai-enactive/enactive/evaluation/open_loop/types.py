from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any


@dataclass
class WorkerRuntime:
    """Batch/single open-loop eval shared model/runtime state."""

    device: str
    logger: logging.Logger
    model: Any
    processor: Any
    normalizer: Any
    trajectory_representation: str
    state_input_mode: str
    prompt_adapter: Any
    runtime_context_mix: str
    context_sub_mode: Any
    generator_prompt_only: bool
    infer_generate: bool
    inject_rel_pose_generator: bool
    resolved_understander_memory_size: int
    history_action_min: list
    history_action_max: list
    visual_memory_history_resolution: dict[str, Any]
    data_collator: Any = None


@dataclass
class BatchSamples:
    """Phase 1 output: per-sample PIL images and text metadata."""

    pil_videos: list
    pil_generator: list
    instructions: list
    gt_goal_strs: list
    eval_user_texts: list
    processor_frames: list | None = None


@dataclass
class BatchInference:
    """Phase 4 output: batched model inference result and aligned tensors."""

    action_pred_full: Any
    predicted_goals: list
    result: dict | None
    action_input: Any
    gt_action_normalized: Any
    past_actions_t: Any
    b_generator_state: Any
    b_understander_state: Any
    normalizer: Any = None
    action_targets: tuple[bool, ...] | None = None


@dataclass
class SingleEvalSettings:
    """Single-process eval environment and derived config."""

    repo_root: str
    model_path: str
    metadata_path: str
    metadata_config_path: str
    dataset_backend: str
    eval_dataset_path: str
    eval_data_config: str
    eval_output_base: str
    output_is_exact: bool
    vla_primary_dataset_path: str | None
    prompt_path: str
    enable_summary: bool
    summary_generation: bool
    num_test_samples: int
    num_inference_steps: int
    action_dim: int
    num_workers: int
    sample_indices: list | None
    seed: int
    pi_num_samples: int
    pi_smooth_sigma: float
    pi_chunk_ensemble: int
    pi_act_lambda: float
    device: str
    torch_dtype: Any
    save_plots: bool
    inject_rel_pose_generator_override: bool | None
    context_mix_override: str | None
    keep_gt_goal_texts: bool
    normalization_path: str | None = None
    normalization_task: str | None = None


@dataclass
class SingleSample:
    """Phase A output: B=1 tensors, PIL images, and text metadata."""

    generator_images: Any
    understander_images: Any
    action_input: Any
    past_actions_t: Any
    gt_action_normalized: Any
    gt_goal_str: str | None
    understander_state: Any
    generator_state: Any
    instruction: str
    pil_videos: list
    pil_generator: list
    num_understander_frames: int
    processor_frames: list | None = None


@dataclass
class SingleInference:
    """Phase C output: single-sample inference result."""

    action_pred_full: Any
    predicted_understander_goal: Any
    result: dict | None
    normalizer: Any = None


@dataclass
class OpenLoopSampleMetrics:
    """Canonical per-sample metrics shared by batch and single eval."""

    pred_traj_np: Any
    gt_traj_np: Any
    pred_abs_path: Any
    gt_abs_path: Any
    pred_goal_pt: Any
    gt_goal_pt: Any
    goal_dist_error: Any
    goal_angle_diff: Any
    is_goal_success: int
    is_dir_success: int
    is_strict_understander_success: int
    ade_score: Any
    fde_score: Any
    is_traj_success: int
    midpoint_step: int
    ade_half_score: float
    fde_half_score: float
    is_traj_success_half: int
    pred_length: Any
    gt_length: Any
    length_ratio: Any
    displacement_errors: Any
    dist_pred_to_goal: float | None
    dist_teacher_to_goal: float | None
    is_traj_reach_goal: int
    is_better_than_teacher: int
    geometry_bucket: dict[str, Any]
