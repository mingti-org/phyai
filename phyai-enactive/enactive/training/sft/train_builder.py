"""Unified Enactive training builder.

The process entry point calls :func:`run_enactive_training` for every model.  Model
differences are handled as trainer/collator contracts, not as separate session
classes.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from copy import copy
from pathlib import Path
from typing import Callable

import torch
import transformers

from enactive.core.checkpoint.training_lifecycle import (
    finalize_training_output,
    remove_training_completion_record,
    resolve_policy_resume_checkpoint,
)
from enactive.core.checkpoint.sidecars import save_vla_checkpoint_metadata
from enactive.core.checkpoint.policy_tokenizer import checkpoint_policy_text_tokenizer
from enactive.core.checkpoint.training_init import validate_training_init
from enactive.core.checkpoint.schema import (
    CHECKPOINT_MANIFEST_FILENAME,
    DAGGER_BATCH_OFFSET_RESET_FIELD,
    DAGGER_REPLAY_IDENTITY_FIELD,
    DAGGER_REPLAY_IDENTITY_VERSION,
    config_state_input_mode_sources,
    load_checkpoint_manifest,
)
from enactive.core.checkpoint.validate import load_checkpoint_config
from enactive.core.checkpoint.training_callbacks import (
    DDPCheckpointConsistencyCallback,
    VLACheckpointMetadataCallback,
    append_checkpoint_artifact_finalizer,
)
from enactive.data.vla import build_vla_data, read_dataset_config, with_resolved_navigation_config
from enactive.data.dagger.resume_identity import dagger_replay_sha256
from enactive.core.config.visual_memory import (
    resolve_visual_history_num_frames,
    validate_visual_history_generation,
)
from enactive.data.common.dataloaders import (
    build_vla_dataloaders,
    optimizer_steps_per_epoch,
)
from enactive.training.sft.vla_trainer import VLACoTrainer
from enactive.training.sft.vla_collator import VLACoTrainDataCollator
from enactive.training.sft.runtime_config import (
    LossRuntimeConfig,
    TrainerRuntimeConfig,
    normalize_image_training_augmentation,
)
from enactive.core.common.dtype import materialize_model_parameter_precision
from enactive.training.sft.objectives import normalize_training_objectives
from enactive.modeling.models.common.state_input import (
    normalize_state_input_mode,
    resolve_understander_state_prompt_dims,
)
from enactive.modeling.components.visual_memory import resolve_visual_memory_type
from enactive.core.prompt.config import load_prompt_adapter, resolve_num_understander_images
from enactive.core.prompt.context_mix import (
    context_mix_requires_cot_label,
    context_mix_requires_future_tokens,
    context_mix_requires_generator_label_context,
    context_mix_uses_only_none,
    parse_context_mix,
)
from enactive.core.checkpoint.metadata import build_vla_checkpoint_metadata
from enactive.data.common.metadata import build_vla_metadata
from enactive.training.sft.action_tokenizer_wiring import (
    ActionTokenizerCheckpointCallback,
    create_and_attach_action_tokenizer,
    persist_action_tokenizer_config_once,
    wire_action_tokenizer_for_common_collator,
)
from enactive.training.sft.model_wiring import (
    apply_action_dataset_spec_to_args,
    bind_training_state_prompt,
    configure_training_model,
    apply_model_action_contract,
    apply_shared_training_features,
    build_generator_overrides,
    build_cognitive_map_config,
    build_geometry_memory_config,
    build_visual_memory_config,
    build_understander_action_gradient_router,
    configure_model_training,
    load_enactive_checkpoint_model,
    log_action_dataset_spec,
    normalize_adarms_layout_arg,
    reject_model_action_horizon,
    resolve_action_dataset_spec,
    resolve_model_type,
    validate_requested_generator_attention_contract,
    resolve_training_pose_injection,
    resolve_requested_action_dim,
    resolve_vqa_action_input_shape,
    sync_prompt_image_slots,
    try_load_processor,
    validate_context_mix_support,
    validate_memory_feature_support,
)
from enactive.modeling.models.common.registry import resolve_enactive_model_class
from enactive.modeling.models.common.model_catalog import model_execution_spec

logger = logging.getLogger(__name__)


def _load_distillation_teacher(
    runtime_args,
    *,
    student,
    torch_dtype: torch.dtype,
    compute_dtype: torch.dtype,
    is_main_process: bool,
):
    """Load the Teacher's own checkpoint contract, never Student model overrides."""
    weight = float(getattr(runtime_args, "policy_distillation_weight", 0.0))
    if not torch.isfinite(torch.tensor(weight)) or weight < 0:
        raise ValueError("policy_distillation_weight must be finite and nonnegative")
    if weight == 0:
        return None
    validate_teacher = getattr(student, "validate_distillation_teacher", None)
    if not callable(validate_teacher):
        raise ValueError("Model does not support policy distillation")
    path = getattr(runtime_args, "policy_teacher_checkpoint", None)
    prompt = getattr(runtime_args, "policy_teacher_prompt_path", None)
    if not path or not prompt:
        raise ValueError("Policy distillation requires policy_teacher_checkpoint and policy_teacher_prompt_path")
    # The frozen teacher is unwrapped and has no optimizer master promotion.
    # FP32 compute therefore requires FP32 weights at load time.
    teacher_dtype = torch.float32 if compute_dtype is torch.float32 else torch_dtype
    teacher = load_enactive_checkpoint_model(path, model_type=None, torch_dtype=teacher_dtype)
    processor = try_load_processor(path, logger=logger, is_main_process=is_main_process)
    if processor is None:
        processor = getattr(teacher, "understander_processor", None)
    if processor is None:
        raise ValueError("Teacher checkpoint requires its own processor")
    memory = dict(getattr(teacher.config, "visual_memory", {}) or {})
    count = resolve_visual_history_num_frames(
        memory,
        default=resolve_num_understander_images(prompt, default=1),
    )
    if count <= 0:
        raise ValueError("Teacher visual input count must be positive")
    validate_teacher(teacher, history_num_frames=count)
    teacher.prepare_understander_processor_for_visual_memory(processor, visual_memory=memory, num_frames=count)
    teacher.requires_grad_(False)
    teacher.eval()
    return teacher, processor, prompt, memory, count


def _check_teacher_navigation_normalization(runtime_args, *, teacher, norm_stats, tasks):
    from enactive.core.common.navigation_normalization import NavigationNormalization

    root = Path(runtime_args.policy_teacher_checkpoint)
    manifest = load_checkpoint_manifest(root / "checkpoint_manifest.json")
    filename = manifest.get("normalization_file")
    if not filename or norm_stats.get("schema") != "navigation_normalization_v1":
        raise ValueError("Navigation policy distillation requires task normalization on Student and Teacher")
    teacher_stats = NavigationNormalization.load(root / filename)
    student_stats = NavigationNormalization.from_dict(norm_stats)
    for task in tasks:
        if task not in teacher_stats.tasks or teacher_stats[task] != student_stats[task]:
            raise ValueError(f"Teacher/Student navigation normalization differs for {task}")
    teacher.set_action_normalization(teacher_stats.to_dict())


def _collator_long_sample_kwargs(runtime_args, training_args) -> dict:
    return {
        "long_sample_policy": str(getattr(runtime_args, "long_sample_policy", "warn")),
        "long_sample_max_tokens": int(getattr(runtime_args, "long_sample_max_tokens", 200000)),
        "long_sample_max_image_grid_tokens": int(getattr(runtime_args, "long_sample_max_image_grid_tokens", 0)),
        "long_sample_dump_dir": str(Path(training_args.output_dir) / "training_diagnostics" / "long_samples"),
        "long_sample_dump_decoded_chars": int(getattr(runtime_args, "long_sample_dump_decoded_chars", 0)),
        "batch_memory_budget_policy": str(getattr(runtime_args, "batch_memory_budget_policy", "off")),
        "batch_memory_budget_max_cost": int(getattr(runtime_args, "batch_memory_budget_max_cost", 0)),
        "batch_memory_budget_max_padded_input_tokens": int(
            getattr(runtime_args, "batch_memory_budget_max_padded_input_tokens", 0)
        ),
        "batch_memory_budget_min_samples": int(getattr(runtime_args, "batch_memory_budget_min_samples", 1)),
        "batch_memory_budget_min_action_samples": int(getattr(runtime_args, "batch_memory_budget_min_action_samples", 0)),
        "batch_memory_budget_allow_action_drop": bool(
            getattr(runtime_args, "batch_memory_budget_allow_action_drop", False)
        ),
        "batch_memory_budget_dump_dir": str(
            Path(training_args.output_dir) / "training_diagnostics" / "batch_memory_budget"
        ),
        "batch_memory_budget_dump_decoded_chars": int(
            getattr(runtime_args, "batch_memory_budget_dump_decoded_chars", 256)
        ),
    }


def _resolve_training_data_config(data_args, action_spec, model_args) -> dict:
    """Project an explicit model history into the dataset reader input contract."""
    raw_config = getattr(action_spec, "raw_config", None)
    raw = dict(raw_config) if isinstance(raw_config, dict) else {}
    visual_memory = build_visual_memory_config(model_args)
    from enactive.data.vla import resolve_visual_history_data_config

    data_args.visual_memory_config = visual_memory
    return resolve_visual_history_data_config(raw, data_args)


@dataclass
class TrainingContext:
    """Process-level, model-agnostic training context."""

    torch_dtype: torch.dtype
    compute_dtype: torch.dtype
    compute_precision: str
    world_size: int
    rank: int
    is_main_process: bool
    optimizer_precision: str = "fp32"
    optimizer_dtype: torch.dtype = torch.float32


def _trainer_runtime_config(
    runtime_args,
    *,
    enable_ddp_static_graph: bool = False,
) -> TrainerRuntimeConfig:
    return TrainerRuntimeConfig(
        cuda_graph_prefix_length=getattr(runtime_args, "cuda_graph_prefix_length", None),
        image_training_augmentation=getattr(runtime_args, "image_training_augmentation", "random"),
        periodic_cuda_empty_cache=bool(runtime_args.periodic_cuda_empty_cache),
        empty_cuda_cache_before_log=bool(runtime_args.empty_cuda_cache_before_log),
        enable_ddp_static_graph=bool(enable_ddp_static_graph),
        enable_ddp_gradient_as_bucket_view=bool(runtime_args.enable_ddp_gradient_as_bucket_view),
        train_diagnostics_enabled=bool(runtime_args.train_diagnostics_enabled),
        train_diagnostics_interval=int(runtime_args.train_diagnostics_interval),
        train_diagnostics_norm_interval=int(runtime_args.train_diagnostics_norm_interval),
        train_diagnostics_max_source_metrics=int(runtime_args.train_diagnostics_max_source_metrics),
        train_diagnostics_spike_dump=bool(runtime_args.train_diagnostics_spike_dump),
        train_diagnostics_spike_threshold=float(runtime_args.train_diagnostics_spike_threshold),
        train_diagnostics_spike_mad_k=float(runtime_args.train_diagnostics_spike_mad_k),
        train_diagnostics_clip_dump_threshold=float(runtime_args.train_diagnostics_clip_dump_threshold),
        train_diagnostics_max_spike_dumps=int(runtime_args.train_diagnostics_max_spike_dumps),
        train_diagnostics_spike_dump_all_ranks=bool(runtime_args.train_diagnostics_spike_dump_all_ranks),
        train_diagnostics_output_dir=runtime_args.train_diagnostics_output_dir,
        train_diagnostics_update_sample_tensors_per_group=int(
            runtime_args.train_diagnostics_update_sample_tensors_per_group
        ),
        train_diagnostics_update_sample_elements=int(runtime_args.train_diagnostics_update_sample_elements),
        train_diagnostics_log_mode=str(runtime_args.train_diagnostics_log_mode),
        train_diagnostics_write_full_metrics=bool(runtime_args.train_diagnostics_write_full_metrics),
        train_diagnostics_ddp_rank_metrics_enabled=bool(runtime_args.train_diagnostics_ddp_rank_metrics_enabled),
        train_diagnostics_layer_metrics_enabled=bool(runtime_args.train_diagnostics_layer_metrics_enabled),
        train_diagnostics_layer_metrics_interval=int(runtime_args.train_diagnostics_layer_metrics_interval),
        train_diagnostics_layer_metrics_max_modules=int(runtime_args.train_diagnostics_layer_metrics_max_modules),
        train_diagnostics_layer_rank_max_dim=int(runtime_args.train_diagnostics_layer_rank_max_dim),
        train_diagnostics_layer_rank_max_params=int(runtime_args.train_diagnostics_layer_rank_max_params),
        optimizer_contract=str(runtime_args.optimizer_contract),
        compute_precision=(str(runtime_args.compute_precision) if runtime_args.compute_precision is not None else None),
        parameter_precision=str(runtime_args.parameter_precision),
        reduction_precision=runtime_args.reduction_precision,
        export_precision=runtime_args.export_precision,
        optimizer_precision=(
            str(getattr(runtime_args, "optimizer_precision", None))
            if getattr(runtime_args, "optimizer_precision", None) is not None
            else None
        ),
        parameter_precision_overrides=runtime_args.parameter_precision_overrides,
        parameter_ema_decay=(
            float(runtime_args.parameter_ema_decay) if runtime_args.parameter_ema_decay is not None else None
        ),
        checkpoint_export_safetensors=bool(runtime_args.checkpoint_export_safetensors),
        checkpoint_export_max_shard_size=str(runtime_args.checkpoint_export_max_shard_size),
    )


def _prepare_checkpoint_metadata(
    *,
    vla_build,
    model_args,
    runtime_args,
    data_args,
    model_family: str,
    trajectory_representation: str,
    policy_tokenizer_path: str | Path | None = None,
) -> dict:
    return build_vla_checkpoint_metadata(
        metadata_payload=build_vla_metadata(
            vla_build=vla_build,
            trajectory_representation=trajectory_representation,
        ),
        reduce_action_horizon_stats=vla_build.reduce_action_horizon_stats,
        canonical_history_target_path_length_m=vla_build.canonical_history_target_path_length_m,
        canonical_sampling_rule=vla_build.canonical_sampling_rule,
        navigation_training_tasks=getattr(vla_build, "navigation_training_tasks", ()),
        data_args=data_args,
        model_args=model_args,
        runtime_args=runtime_args,
        model_family=model_family,
        trajectory_representation=trajectory_representation,
        policy_tokenizer_path=policy_tokenizer_path,
    )


def _configure_sequence_collation(
    model,
    collator,
    *,
    collation_contract,
    runtime_args,
    action_loss_weight,
    prompt_path,
    representation_loss_weight=0.0,
    teacher=None,
    teacher_collator=None,
):
    """Connect one episode contract to the same collator and Trainer for every core."""
    if collation_contract == "single_step":
        if teacher is not None:
            raise ValueError("Policy distillation requires trajectory sequence data")
        return collator, None
    wrap_collator = getattr(model, "wrap_training_collator", None)
    build_adapter = getattr(model, "build_training_step_adapter", None)
    if not callable(wrap_collator) or not callable(build_adapter):
        raise ValueError(f"Model cannot train data collation contract {collation_contract!r}")
    collator = wrap_collator(
        base_collator=collator,
        teacher_collator=teacher_collator,
        collation_contract=collation_contract,
        sequence_tbptt_segment_length=runtime_args.sequence_tbptt_segment_length,
        prompt_path=prompt_path,
    )
    adapter = build_adapter(
        teacher=teacher,
        distillation_weight=runtime_args.policy_distillation_weight,
        action_loss_weight=action_loss_weight,
        representation_loss_weight=representation_loss_weight,
    )
    if not callable(adapter):
        raise TypeError("Model must return a callable sequence training adapter")
    return collator, adapter


def _dagger_replay_resume_identity(train_dataset, training_args) -> dict | None:
    replay_digest = dagger_replay_sha256(train_dataset)
    identity = None
    if replay_digest is not None:
        identity = {"version": DAGGER_REPLAY_IDENTITY_VERSION, "sha256": replay_digest}
    resume = getattr(training_args, "resume_from_checkpoint", None)
    if not resume:
        return identity

    saved_manifest = load_checkpoint_manifest(Path(resume) / CHECKPOINT_MANIFEST_FILENAME, require_sidecars=False)
    saved_identity = saved_manifest.get(DAGGER_REPLAY_IDENTITY_FIELD)
    if getattr(training_args, "ignore_data_skip", False):
        if identity is None and saved_identity is not None:
            identity = {"version": DAGGER_REPLAY_IDENTITY_VERSION}
        if identity is not None:
            identity[DAGGER_BATCH_OFFSET_RESET_FIELD] = True
        return identity
    if saved_identity is None and identity is None:
        return None
    saved_version = saved_identity["version"] if saved_identity is not None else None
    reset_hint = "Set IGNORE_DATA_SKIP=true to resume without reusing the saved batch offset."
    if saved_version != DAGGER_REPLAY_IDENTITY_VERSION:
        found = "no identity" if saved_version is None else f"version {saved_version}"
        raise ValueError(f"Cannot verify DAgger replay batch positions for {resume}: checkpoint has {found}. {reset_hint}")
    if saved_identity.get(DAGGER_BATCH_OFFSET_RESET_FIELD):
        raise ValueError(
            f"Cannot verify DAgger replay batch positions for {resume}: a previous resume reset the batch offset. "
            f"{reset_hint}"
        )
    if saved_identity != identity:
        raise ValueError(
            f"DAgger replay identity mismatch for {resume}. Restore the checkpoint's replay inputs "
            f"and sampling schedule. {reset_hint}"
        )
    return identity


def _create_vla_trainer(
    *,
    model,
    model_args,
    runtime_args,
    data_args,
    training_args,
    vla_build,
    collator,
    action_tokenizer,
    trainer_runtime_config: TrainerRuntimeConfig,
    loss_runtime_config: LossRuntimeConfig,
    metadata_payload: dict,
    train_dataloader=None,
    eval_dataloader=None,
    model_forward_kwargs: dict | None = None,
    forward_step_key: str | None = None,
    filter_forward_inputs: bool = False,
    training_step_adapter=None,
    policy_tokenizer_path: str | Path | None = None,
):
    manifest_payload = dict(metadata_payload["manifest"])
    replay_identity = _dagger_replay_resume_identity(vla_build.train_dataset, training_args)
    if replay_identity is not None:
        manifest_payload[DAGGER_REPLAY_IDENTITY_FIELD] = replay_identity
    routing_layers = int(getattr(runtime_args, "understander_action_grad_last_n_layers", -1))
    if routing_layers < -1:
        raise ValueError("understander_action_grad_last_n_layers must be >= -1")
    gradient_router = (
        build_understander_action_gradient_router(
            model,
            last_n_layers=routing_layers,
            logger=logger if training_args.process_index == 0 else None,
        )
        if loss_runtime_config.action_loss_weight > 0
        else None
    )
    trainer = VLACoTrainer(
        model=model,
        args=training_args,
        train_dataset=vla_build.train_dataset,
        eval_dataset=vla_build.eval_dataset,
        data_collator=collator,
        train_dataloader=train_dataloader,
        eval_dataloader=eval_dataloader,
        trainer_runtime_config=trainer_runtime_config,
        loss_runtime_config=loss_runtime_config,
        model_forward_kwargs=model_forward_kwargs,
        forward_step_key=forward_step_key,
        filter_forward_inputs=filter_forward_inputs,
        gradient_router=gradient_router,
        training_step_adapter=training_step_adapter,
    )
    if action_tokenizer is not None:
        trainer.add_callback(
            ActionTokenizerCheckpointCallback(
                action_tokenizer,
                prompt_path=data_args.prompt_path,
                understander_memory_size=int(data_args.understander_memory_size),
                state_input_mode=normalize_state_input_mode(model_args.state_input_mode),
                visual_memory_type=resolve_visual_memory_type(build_visual_memory_config(model_args)),
                geometry_memory=build_geometry_memory_config(model_args),
            )
        )
    trainer.add_callback(DDPCheckpointConsistencyCallback())
    # The consistency marker and every other checkpoint artifact must exist
    # before the manifest is atomically published as the completion record.
    trainer.add_callback(
        VLACheckpointMetadataCallback(
            metadata_payload=metadata_payload["metadata"],
            manifest_payload=manifest_payload,
            normalization_payload=vla_build.checkpoint_norm_stats or vla_build.norm_stats,
            policy_tokenizer_path=policy_tokenizer_path,
            model=model,
        )
    )
    append_checkpoint_artifact_finalizer(trainer)

    def _post_save():
        if trainer.is_world_process_zero():
            global_step = int(trainer.state.global_step)
            save_vla_checkpoint_metadata(
                training_args.output_dir,
                metadata_payload=metadata_payload["metadata"],
                manifest_payload={
                    **manifest_payload,
                    "global_step": global_step,
                },
                normalization_payload=vla_build.checkpoint_norm_stats or vla_build.norm_stats,
                policy_tokenizer_path=policy_tokenizer_path,
            )

    return trainer, _post_save


def _build_conditioned_vla_session(model_args, data_args, runtime_args, training_args, ctx, *, model_type: str, model_path: str):
    """Wire a conditioned understander/generator model into the shared trainer.

    Returns ``(trainer, post_save)`` where ``post_save`` is a no-arg callable
    that writes the checkpoint metadata sidecar after training.
    """
    torch_dtype = ctx.torch_dtype
    world_size = ctx.world_size
    rank = ctx.rank
    is_main_process = ctx.is_main_process
    reject_model_action_horizon(model_args)

    sync_prompt_image_slots(data_args, logger=logger, is_main_process=is_main_process)
    requested_action_dim = resolve_requested_action_dim(model_args)
    objectives = normalize_training_objectives(runtime_args.objectives)
    if objectives.language_enabled and not bool(runtime_args.tune_vlm):
        raise ValueError("runtime.objectives enables language loss but runtime.tune_vlm is false")
    action_spec = resolve_action_dataset_spec(data_args, model_action_dim=requested_action_dim)
    apply_action_dataset_spec_to_args(data_args, action_spec)
    log_action_dataset_spec(
        action_spec,
        model_action_dim=requested_action_dim,
        logger=logger,
        is_main_process=is_main_process,
    )
    training_data_config = _resolve_training_data_config(data_args, action_spec, model_args)
    action_horizon = action_spec.action_horizon
    key_action_horizon = action_spec.key_action_horizon
    traj_repr = action_spec.trajectory_representation
    normalize_adarms_layout_arg(model_args)
    prompt_adapter = load_prompt_adapter(data_args.prompt_path)

    visual_memory_config = build_visual_memory_config(model_args)
    geometry_memory_config = build_geometry_memory_config(model_args)
    cognitive_map_config = build_cognitive_map_config(model_args)
    generator_overrides = build_generator_overrides(
        model_args,
        runtime_args,
        action_dim=requested_action_dim,
        use_absolute_trajectory=action_spec.use_absolute_trajectory,
    )

    context_mix = prompt_adapter.select_context_mix(runtime_args.context_mix)
    parsed_context_mix = parse_context_mix(context_mix)
    context_mix_needs_cot_label = context_mix_requires_cot_label(parsed_context_mix)
    context_mix_needs_future_tokens = context_mix_requires_future_tokens(parsed_context_mix)
    context_mix_needs_action_tokenizer = bool(
        context_mix_needs_future_tokens or (prompt_adapter.uses_action_tokenizer and parsed_context_mix)
    )
    include_goal_text_labels = bool(objectives.language_enabled and prompt_adapter.allow_goal_text_labels)
    generator_visible_context = context_mix_requires_generator_label_context(parsed_context_mix)
    resolved_prompt_only_branch_training = bool(
        prompt_adapter.allow_prompt_only_branch_training
        and parsed_context_mix
        and not context_mix_uses_only_none(parsed_context_mix)
        and not generator_visible_context
    )
    infer_generate = False
    inference_context_mix = (
        context_mix if len(parsed_context_mix) == 1 else ("none=1.0" if not parsed_context_mix else None)
    )

    # --------------------------------------------------------------------------
    # A. 准备模型 (Enactive)
    # --------------------------------------------------------------------------

    from enactive.training.sft.navigation_normalization import uses_task_normalization

    navigation_config = None
    if uses_task_normalization(training_data_config):
        from enactive.training.sft.navigation_normalization import prepare_navigation_training_config

        if action_horizon != 16 or action_spec.valid_action_dim != 4 or traj_repr != "step_delta":
            raise ValueError("Task normalization requires H16 / 4D / step_delta navigation")
        if bool(getattr(model_args, "inject_rel_pose_generator", False)):
            raise ValueError("Task normalization does not support inject_rel_pose_generator")
        if generator_overrides.get("enable_relative_aux_abs_loss", False):
            raise ValueError("Task normalization does not support relative auxiliary absolute loss")
        navigation_config = prepare_navigation_training_config(
            training_data_config,
            checkpoint=model_path,
            resume=bool(getattr(training_args, "resume_from_checkpoint", None)),
            output_dir=training_args.output_dir,
            rank=rank,
            world_size=world_size,
            generator_memory_size=getattr(data_args, "memory_size", None),
            understander_memory_size=getattr(data_args, "understander_memory_size", None),
            understander_sampling_config=(data_args.visual_memory_config.get("history") or {}).get("sampling"),
        )
        training_data_config = with_resolved_navigation_config(
            training_data_config,
            table=navigation_config["_navigation_normalization"],
            sources=navigation_config["_navigation_normalization_sources"],
        )

    if is_main_process:
        logger.info(f"Loading Enactive model from pretrained: {model_path}...")
    model = load_enactive_checkpoint_model(
        model_path,
        resume=bool(getattr(training_args, "resume_from_checkpoint", None)),
        model_type=model_type,
        torch_dtype=torch_dtype,
        model_args=model_args,
        action_horizon=action_horizon,
        parameter_precision_overrides=runtime_args.parameter_precision_overrides,
    )
    action_tokenizer_enabled = bool(
        context_mix_needs_action_tokenizer or getattr(model, "training_uses_common_action_tokenizer", False)
    )
    materialize_model_parameter_precision(
        model,
        runtime_args.parameter_precision,
        runtime_args.parameter_precision_overrides,
    )
    validate_context_mix_support(model, context_mix)
    validate_memory_feature_support(
        model,
        visual_memory_config=visual_memory_config,
        geometry_memory_config=geometry_memory_config,
    )
    processor = try_load_processor(model_path, logger=logger, is_main_process=is_main_process)
    if processor is None:
        processor = getattr(model, "understander_processor", None)
    if processor is None and bool(getattr(model, "training_requires_processor", True)):
        raise ValueError(
            f"{model_type} conditioned VLA training requires a processor "
            f"at {model_path} or model.understander_processor."
        )
    model.validate_training_action_dim(requested_action_dim)

    if processor is not None and hasattr(model, "prepare_understander_processor_for_visual_memory"):
        model.prepare_understander_processor_for_visual_memory(
            processor,
            visual_memory=visual_memory_config,
            num_frames=resolve_visual_history_num_frames(
                visual_memory_config, default=int(data_args.understander_memory_size)
            ),
            logger=logger if is_main_process else None,
        )
    resolved_inject_rel_pose_generator = resolve_training_pose_injection(model, model_args)
    configure_training_model(
        model,
        model_args,
        data_args,
        runtime_args,
        key_action_horizon=key_action_horizon,
        visual_memory_config=visual_memory_config,
        geometry_memory_config=geometry_memory_config,
        cognitive_map_config=cognitive_map_config,
        resolved_inject_rel_pose_generator=resolved_inject_rel_pose_generator,
        runtime_context_mix=inference_context_mix,
        action_tokenizer_enabled=action_tokenizer_enabled,
        generator_overrides=generator_overrides,
    )
    apply_model_action_contract(model, model_args, data_args, action_spec)

    action_tokenizer = None
    if action_tokenizer_enabled:
        action_tokenizer = create_and_attach_action_tokenizer(
            model=model,
            processor=processor,
            runtime_args=runtime_args,
            action_dim=requested_action_dim,
            action_horizon=action_horizon,
            logger=logger,
            is_main_process=is_main_process,
            log_label="context_mix",
        )

    if is_main_process:
        logger.info(
            f"✓ context_mix={context_mix!r} → "
            f"generator_prompt_only={resolved_prompt_only_branch_training}, "
            f"include_labels={include_goal_text_labels}, "
            f"infer_generate={infer_generate}"
        )
        logger.info(
            f"✓ architecture={type(model).__name__}, "
            f"tune_vlm={runtime_args.tune_vlm}, "
            f"inject_rel_pose_generator={bool(resolved_inject_rel_pose_generator)}, "
            f"state_input_mode={normalize_state_input_mode(model_args.state_input_mode)}, "
            f"visual_memory.type={resolve_visual_memory_type(visual_memory_config)}, "
            f"geometry_memory.type={geometry_memory_config['type']}, "
            f"cognitive_map.type={cognitive_map_config['type']}"
        )
        logger.info(f"✓ understander_action_grad_last_n_layers={runtime_args.understander_action_grad_last_n_layers}")
        logger.info(
            f"✓ generator_overrides: relative_aux_abs_loss={generator_overrides['enable_relative_aux_abs_loss']}, "
            f"knowledge_insulation={generator_overrides['enable_knowledge_insulation']}, "
            f"vlm_und_causal={generator_overrides['vlm_und_causal']}, "
            f"endpoint_w={generator_overrides['relative_aux_endpoint_loss_weight']}, "
            f"heading_w={generator_overrides['relative_aux_heading_loss_weight']}, "
            f"yaw_range_w={generator_overrides['relative_aux_yaw_range_loss_weight']}, "
            f"training_noise_std={generator_overrides['training_noise_std']}, "
            f"rtc_training_max_delay_steps={generator_overrides['rtc_training_max_delay_steps']}, "
            f"inference_init_mode={generator_overrides['inference_init_mode']}"
        )

    apply_shared_training_features(
        model,
        model_args,
        runtime_args,
        logger=logger,
        is_main_process=is_main_process,
    )
    if is_main_process:
        print("[train_builder] after apply_shared_training_features", flush=True)
    configure_model_training(
        model,
        runtime_args,
        logger=logger if is_main_process else None,
    )
    # Model-owned training setup may create LoRA/adaptor or action-head
    # parameters after the initial checkpoint materialization. Re-apply the
    # committed parameter axis at this final pre-Trainer boundary so newly
    # registered tensors cannot silently fall back to their constructor dtype.
    materialize_model_parameter_precision(
        model,
        runtime_args.parameter_precision,
        runtime_args.parameter_precision_overrides,
    )
    if is_main_process:
        print("[train_builder] after configure_model_training", flush=True)

    # --------------------------------------------------------------------------
    # B. 准备 VLA 数据集 (Robot Trajectories)
    # --------------------------------------------------------------------------
    if is_main_process:
        logger.info("Preparing VLA Dataset...")
        print("[train_builder] before build_vla_data", flush=True)

    validate_sequence = getattr(model, "validate_sequence_training", None)
    if callable(validate_sequence):
        validate_sequence(
            training_data_config,
            runtime_args,
            training_args,
            action_weight=objectives.action_weight,
            language_weight=objectives.language_weight,
            representation_weight=objectives.representation_weight,
        )
    data_args.visual_memory_config = dict(visual_memory_config)
    teacher_bundle = _load_distillation_teacher(
        runtime_args,
        student=model,
        torch_dtype=torch_dtype,
        compute_dtype=ctx.compute_dtype,
        is_main_process=is_main_process,
    )
    reader_data_args = data_args
    if teacher_bundle is not None:
        # Reader supplies the teacher's declared history; the student's saved
        # prompt/model contract remains current-only.
        reader_data_args = copy(data_args)
        reader_data_args.visual_memory_config = teacher_bundle[3]
        reader_data_args.understander_memory_size = teacher_bundle[4]
    model.configure_representation_training(enabled=objectives.representation_enabled)
    vla_build = build_vla_data(
        emit_discrete_action_target=model_args.discrete_action_classifier_enabled,
        config_path=data_args.vla_dataset_config_path,
        config_data=training_data_config,
        data_args=reader_data_args,
        training_args=training_args,
        traj_repr=traj_repr,
        resolved_inject_rel_pose_generator=bool(resolved_inject_rel_pose_generator),
        require_trajectory_stats=(
            traj_repr == "step_delta" and bool(generator_overrides.get("enable_relative_aux_abs_loss", False))
        ),
        world_size=world_size,
        rank=rank,
        is_main_process=is_main_process,
    )
    if is_main_process:
        print("[train_builder] after build_vla_data", flush=True)
    bind_training_state_prompt(model, vla_build, resume=bool(training_args.resume_from_checkpoint))
    policy_tokenizer_path = checkpoint_policy_text_tokenizer(model_path)
    feature_adapter_factory = getattr(model, "build_training_feature_adapter", None)
    training_feature_adapter = None
    if vla_build.sample_contract != "vla":
        validate_visual_history_generation(
            visual_memory_config,
            physical_history=True,
            infer_generate=prompt_adapter.resolve_runtime(inference_context_mix).infer_generate,
        )
        if (
            visual_memory_config["type"] == "video_vit"
            and visual_memory_config.get("history")
            and not model.get_stream_capabilities().supports_observation_history
        ):
            raise ValueError(f"{type(model).__name__} does not support physical observation history")
        if not callable(feature_adapter_factory):
            raise ValueError(
                f"Model {type(model).__name__} cannot consume data sample contract {vla_build.sample_contract!r}"
            )
        training_feature_adapter = feature_adapter_factory(
            sample_contract=vla_build.sample_contract,
            checkpoint_metadata=vla_build.checkpoint_metadata,
            policy_tokenizer_path=policy_tokenizer_path,
            norm_stats=vla_build.norm_stats,
            prompt_collator_enabled=prompt_adapter.uses_processor_collation(context_mix),
            prompt_collator_requires_cot=bool(context_mix_needs_cot_label),
        )
    if processor is None and training_feature_adapter is None:
        raise ValueError("Model understander does not have a processor loaded!")
    training_batch_adapter_factory = getattr(model, "build_training_batch_adapter", None)
    training_batch_adapter = (
        training_batch_adapter_factory(compute_lm_loss=bool(objectives.language_enabled and runtime_args.tune_vlm))
        if callable(training_batch_adapter_factory)
        else None
    )
    expected_global_batch = runtime_args.expected_global_batch_size
    if expected_global_batch is not None:
        actual_global_batch = (
            int(training_args.per_device_train_batch_size)
            * int(world_size)
            * int(training_args.gradient_accumulation_steps)
        )
        if actual_global_batch != int(expected_global_batch):
            raise ValueError(
                "Runtime requires one optimizer update per global batch with expected_global_batch_size="
                f"{expected_global_batch}; got per_device={training_args.per_device_train_batch_size}, "
                f"world_size={world_size}, gradient_accumulation={training_args.gradient_accumulation_steps}, "
                f"global={actual_global_batch}"
            )
    checkpoint_metadata_payload = _prepare_checkpoint_metadata(
        vla_build=vla_build,
        model_args=model_args,
        runtime_args=runtime_args,
        data_args=data_args,
        model_family=model_type,
        trajectory_representation=traj_repr,
        policy_tokenizer_path=(policy_tokenizer_path if training_feature_adapter is not None else None),
    )

    model.set_action_normalization(vla_build.norm_stats)

    vla_collator = VLACoTrainDataCollator(
        processor,
        defer_to_model_device=True,
        target_dtype=torch_dtype,
        include_goal_text_labels=include_goal_text_labels,
        prompt_path=data_args.prompt_path,
        enable_prompt_only_branch_training=bool(resolved_prompt_only_branch_training),
        context_mix=context_mix,
        enable_summary=runtime_args.enable_summary,
        state_input_mode=normalize_state_input_mode(model_args.state_input_mode),
        understander_state_prompt_dims=resolve_understander_state_prompt_dims(model),
        current_image_only_when_video_mode=(
            resolve_visual_memory_type(visual_memory_config) == "video_vit"
            and str(visual_memory_config.get("output_mode", "current_only")) == "current_only"
        ),
        enable_geometry_memory=bool(geometry_memory_config.get("enabled", False)),
        geometry_current_image_only=bool(geometry_memory_config.get("vlm_current_image_only", True)),
        enable_cognitive_map=bool(cognitive_map_config.get("enabled", False)),
        model_ready_batch=bool(
            training_feature_adapter is not None and getattr(training_feature_adapter, "model_ready_batch", True)
        ),
        training_feature_adapter=training_feature_adapter,
        training_batch_adapter=training_batch_adapter,
        consume_generator_images=bool(model.training_consumes_generator_images),
        preserve_model_ready_float32=bool(
            training_feature_adapter is not None and getattr(training_feature_adapter, "model_ready_batch", True)
        ),
        action_targets_enabled="action" in objectives.required_targets,
        vqa_action_input_shape=(
            resolve_vqa_action_input_shape(model, action_horizon=action_horizon)
            if vla_build.data_kind in {"vqa", "mixed"} else None
        ),
        language_target=objectives.language_target,
        **_collator_long_sample_kwargs(runtime_args, training_args),
    )
    # context_mix: pass action normalization stats so collator can quantize past_actions
    bounds = None if navigation_config is not None else model.action_normalization_bounds()
    if navigation_config is not None:
        vla_collator.set_navigation_normalization(vla_build.norm_stats)
    elif bounds is not None:
        action_min, action_max = bounds
        vla_collator.set_action_norm_stats(action_min=action_min.tolist(), action_max=action_max.tolist())
        if is_main_process:
            logger.info("✓ context_mix: action norm stats passed to collator for hist quantization")

    # Wire action tokenizer to collator + model
    if action_tokenizer is not None:
        if context_mix_needs_action_tokenizer:
            vla_collator.set_action_tokenizer(action_tokenizer)
        # Persist tokenizer config for eval / inference reload
        persist_action_tokenizer_config_once(
            action_tokenizer,
            training_args.output_dir,
            prompt_path=data_args.prompt_path,
            understander_memory_size=int(data_args.understander_memory_size),
            state_input_mode=normalize_state_input_mode(model_args.state_input_mode),
            visual_memory_type=resolve_visual_memory_type(visual_memory_config),
            geometry_memory=geometry_memory_config,
            is_main_process=is_main_process,
        )
        if is_main_process:
            logger.info(f"✓ action tokenizer ({runtime_args.fast_tokenizer_type}) wired to collator + model")

    teacher_collator = None
    if vla_build.collation_contract != "single_step":
        if teacher_bundle is not None:
            if vla_build.sample_contract != "vla":
                raise ValueError("Navigation policy distillation requires canonical VLA samples")
            teacher, teacher_processor, teacher_prompt, teacher_memory, _ = teacher_bundle
            _check_teacher_navigation_normalization(
                runtime_args,
                teacher=teacher,
                norm_stats=vla_build.norm_stats,
                tasks=vla_build.navigation_training_tasks,
            )
            teacher_context = load_prompt_adapter(teacher_prompt).select_context_mix(
                getattr(teacher.config, "inference_context_mix", None) or context_mix,
            )
            if teacher_context != context_mix:
                raise ValueError("Teacher and Student must share the same Hist-action context recipe")
            if processor.tokenizer.get_vocab() != teacher_processor.tokenizer.get_vocab():
                raise ValueError("Teacher/Student tokenizers must agree for shared Hist action tokens")
            teacher_geometry = getattr(teacher.config, "geometry_memory", {}) or {}
            teacher_cognitive = getattr(teacher.config, "cognitive_map", {}) or {}
            teacher_collator = VLACoTrainDataCollator(
                teacher_processor,
                target_dtype=torch_dtype,
                include_goal_text_labels=False,
                defer_to_model_device=True,
                prompt_path=teacher_prompt,
                context_mix=context_mix,
                enable_summary=runtime_args.enable_summary,
                state_input_mode=normalize_state_input_mode(model_args.state_input_mode),
                understander_state_prompt_dims=resolve_understander_state_prompt_dims(teacher),
                current_image_only_when_video_mode=(
                    resolve_visual_memory_type(teacher_memory) == "video_vit"
                    and teacher_memory.get("output_mode", "current_only") == "current_only"
                ),
                enable_geometry_memory=bool(teacher_geometry.get("enabled", False)),
                geometry_current_image_only=bool(teacher_geometry.get("vlm_current_image_only", True)),
                enable_cognitive_map=bool(teacher_cognitive.get("enabled", False)),
                training_batch_adapter=teacher.build_training_batch_adapter(compute_lm_loss=False),
                consume_generator_images=bool(teacher.training_consumes_generator_images),
                action_targets_enabled=True,
                vqa_action_input_shape=(
                    resolve_vqa_action_input_shape(teacher, action_horizon=action_horizon)
                    if vla_build.data_kind in {"vqa", "mixed"} else None
                ),
                **_collator_long_sample_kwargs(runtime_args, training_args),
            )
            teacher_collator.set_navigation_normalization(vla_build.norm_stats)
            if action_tokenizer is not None:
                teacher_collator.set_action_tokenizer(action_tokenizer)
    vla_collator, training_step_adapter = _configure_sequence_collation(
        model,
        vla_collator,
        collation_contract=vla_build.collation_contract,
        runtime_args=runtime_args,
        action_loss_weight=objectives.action_weight,
        representation_loss_weight=objectives.representation_weight,
        prompt_path=data_args.prompt_path,
        teacher=teacher_bundle[0] if teacher_bundle is not None else None,
        teacher_collator=teacher_collator,
    )

    vla_dataloader, vla_eval_dataloader = build_vla_dataloaders(
        vla_build=vla_build,
        vla_collator=vla_collator,
        training_args=training_args,
        train_drop_last=bool(getattr(training_args, "dataloader_drop_last", False)),
    )

    # --------------------------------------------------------------------------
    # E. Accelerator Prepare & Start Training
    # --------------------------------------------------------------------------
    if is_main_process:
        logger.info("✓ Evaluation DataLoaders prepared")

    # Calculate max_steps if not provided
    if training_args.max_steps <= 0:
        # 1. 获取当前进程 DataLoader 的 batch 数
        # 注意: 在分布式训练下，这里的长度通常已经是“当前进程可见的长度”，
        # 不应再次除以 world_size，否则会导致 max_steps 偏小，训练提前结束。
        per_process_batches = len(vla_dataloader)

        # 2. 考虑梯度累积
        # 实际更新步数 = 每个进程的 batch 数 / 梯度累积步数
        steps_per_epoch = optimizer_steps_per_epoch(
            vla_dataloader,
            training_args.gradient_accumulation_steps,
        )

        # 3. 计算总 max_steps
        training_args.max_steps = int(training_args.num_train_epochs * steps_per_epoch)

        if is_main_process:
            logger.info("🔄 Calculated max_steps based on epochs:")
            logger.info(f"   Num Epochs: {training_args.num_train_epochs}")
            logger.info(f"   Per-Process Batches: {per_process_batches}")
            logger.info(f"   Num Processes (for reference): {world_size}")
            logger.info(f"   Gradient Accumulation: {training_args.gradient_accumulation_steps}")
            logger.info(f"   Steps per Epoch: {steps_per_epoch}")
            logger.info(f"   => Calculated max_steps: {training_args.max_steps}")
    else:
        if is_main_process:
            logger.info(f"🔄 Using provided max_steps: {training_args.max_steps} (Overriding epochs)")

    return _create_vla_trainer(
        model=model,
        model_args=model_args,
        runtime_args=runtime_args,
        data_args=data_args,
        training_args=training_args,
        vla_build=vla_build,
        collator=vla_collator,
        action_tokenizer=action_tokenizer,
        train_dataloader=vla_dataloader,
        eval_dataloader=vla_eval_dataloader,
        trainer_runtime_config=_trainer_runtime_config(
            runtime_args,
            enable_ddp_static_graph=int(training_args.gradient_accumulation_steps) == 1,
        ),
        loss_runtime_config=LossRuntimeConfig(
            action_loss_weight=objectives.action_weight,
            language_loss_weight=objectives.language_weight,
            representation_loss_weight=objectives.representation_weight,
            reweight_action_loss=True,
        ),
        model_forward_kwargs={
            "run_generator": True,
            "generator_prompt_only": bool(resolved_prompt_only_branch_training),
            "infer_generate": bool(infer_generate),
            "compute_lm_loss": bool(
                objectives.language_enabled and runtime_args.tune_vlm and prompt_adapter.allow_goal_text_labels
            ),
            "bridge_diversity_loss_weight": float(runtime_args.bridge_diversity_loss_weight),
            "bridge_branch_consistency_loss_weight": float(runtime_args.bridge_branch_consistency_loss_weight),
        },
        forward_step_key="visual_memory_global_step",
        filter_forward_inputs=True,
        training_step_adapter=training_step_adapter,
        metadata_payload=checkpoint_metadata_payload,
        policy_tokenizer_path=(policy_tokenizer_path if training_feature_adapter is not None else None),
    )


def _build_model_ready_session(
    model_args,
    data_args,
    runtime_args,
    training_args,
    ctx,
    *,
    model_type: str,
    model_path: str,
):
    """Wire a model-owned, model-ready input contract into the shared trainer."""

    reject_model_action_horizon(model_args)
    sync_prompt_image_slots(data_args, logger=logger, is_main_process=ctx.is_main_process)
    objectives = normalize_training_objectives(runtime_args.objectives)
    if objectives.language_enabled and not bool(runtime_args.tune_vlm):
        raise ValueError("runtime.objectives enables language loss but runtime.tune_vlm is false")
    action_spec = resolve_action_dataset_spec(
        data_args,
        model_action_dim=int(model_args.action_dim),
        model_type=model_type,
    )
    apply_action_dataset_spec_to_args(data_args, action_spec)
    log_action_dataset_spec(
        action_spec,
        model_action_dim=int(model_args.action_dim),
        logger=logger,
        is_main_process=ctx.is_main_process,
    )
    training_data_config = _resolve_training_data_config(data_args, action_spec, model_args)
    action_horizon = int(action_spec.action_horizon)
    visual_memory_config = build_visual_memory_config(model_args)
    geometry_memory_config = build_geometry_memory_config(model_args)
    cognitive_map_config = build_cognitive_map_config(model_args)
    if ctx.is_main_process:
        logger.info("[train] Loading %s model from %s", model_type, model_path)
    from enactive.training.sft.navigation_normalization import (
        prepare_navigation_training_config,
        uses_task_normalization,
    )

    task_normalization = uses_task_normalization(training_data_config)
    if task_normalization:
        navigation_config = prepare_navigation_training_config(
            training_data_config,
            checkpoint=model_path,
            resume=bool(getattr(training_args, "resume_from_checkpoint", None)),
            output_dir=training_args.output_dir,
            rank=ctx.rank,
            world_size=ctx.world_size,
            generator_memory_size=getattr(data_args, "memory_size", None),
            understander_memory_size=getattr(data_args, "understander_memory_size", None),
            understander_sampling_config=(data_args.visual_memory_config.get("history") or {}).get("sampling"),
        )
        training_data_config = with_resolved_navigation_config(
            training_data_config,
            table=navigation_config["_navigation_normalization"],
            sources=navigation_config["_navigation_normalization_sources"],
        )
    model = load_enactive_checkpoint_model(
        model_path,
        resume=bool(getattr(training_args, "resume_from_checkpoint", None)),
        model_type=model_type,
        torch_dtype=ctx.torch_dtype,
        model_args=model_args,
        action_horizon=action_horizon,
        parameter_precision_overrides=runtime_args.parameter_precision_overrides,
    )
    materialize_model_parameter_precision(
        model,
        runtime_args.parameter_precision,
        runtime_args.parameter_precision_overrides,
    )
    model.validate_training_action_dim(int(model_args.action_dim))
    model.apply_training_overrides(model_args)
    model_args.action_dim = model.resolve_action_dim()

    validate_memory_feature_support(
        model,
        visual_memory_config=visual_memory_config,
        geometry_memory_config=geometry_memory_config,
    )
    if hasattr(model, "set_visual_memory_config"):
        model.set_visual_memory_config(visual_memory_config)
    elif hasattr(model, "config"):
        model.config.visual_memory = visual_memory_config
    if hasattr(model, "set_geometry_memory_config"):
        model.set_geometry_memory_config(geometry_memory_config)
    elif hasattr(model, "config"):
        model.config.geometry_memory = geometry_memory_config
    model.set_cognitive_map_config(cognitive_map_config)
    apply_shared_training_features(
        model,
        model_args,
        runtime_args,
        logger=logger,
        is_main_process=ctx.is_main_process,
    )
    if hasattr(model, "set_state_input_mode"):
        model.set_state_input_mode(getattr(model_args, "state_input_mode", "gen"))
    apply_model_action_contract(model, model_args, data_args, action_spec)
    configure_model_training(
        model,
        runtime_args,
        logger=logger if ctx.is_main_process else None,
    )
    # Generator LoRA and other model-owned setup can register parameters here;
    # keep the final model-wide storage contract authoritative before Trainer
    # creates optimizer groups.
    materialize_model_parameter_precision(
        model,
        runtime_args.parameter_precision,
        runtime_args.parameter_precision_overrides,
    )
    validate_sequence = getattr(model, "validate_sequence_training", None)
    if callable(validate_sequence):
        validate_sequence(
            training_data_config,
            runtime_args,
            training_args,
            action_weight=objectives.action_weight,
            language_weight=objectives.language_weight,
            representation_weight=objectives.representation_weight,
        )
    if runtime_args.policy_distillation_weight or runtime_args.policy_teacher_checkpoint:
        raise ValueError("Selected input strategy does not support policy distillation")
    data_args.visual_memory_config = dict(visual_memory_config)
    model.configure_representation_training(enabled=objectives.representation_enabled)
    vla_build = build_vla_data(
        emit_discrete_action_target=model_args.discrete_action_classifier_enabled,
        config_path=data_args.vla_dataset_config_path,
        config_data=training_data_config,
        data_args=data_args,
        training_args=training_args,
        traj_repr=action_spec.trajectory_representation,
        resolved_inject_rel_pose_generator=False,
        require_trajectory_stats=False,
        world_size=ctx.world_size,
        rank=ctx.rank,
        is_main_process=ctx.is_main_process,
    )
    bind_training_state_prompt(model, vla_build, resume=bool(training_args.resume_from_checkpoint))
    checkpoint_metadata_payload = _prepare_checkpoint_metadata(
        vla_build=vla_build,
        model_args=model_args,
        runtime_args=runtime_args,
        data_args=data_args,
        model_family=model_type,
        trajectory_representation=action_spec.trajectory_representation,
    )
    processor = None
    if bool(getattr(model, "training_requires_processor", True)):
        processor = try_load_processor(model_path, logger=logger, is_main_process=ctx.is_main_process)
        if processor is None:
            processor = getattr(model, "understander_processor", None)
        if processor is None:
            raise ValueError(
                f"{model_type} training through the common collator requires a processor "
                f"at {model_path} or model.understander_processor."
            )
        if hasattr(model, "prepare_understander_processor_for_visual_memory"):
            model.prepare_understander_processor_for_visual_memory(
                processor,
                visual_memory=visual_memory_config,
                num_frames=resolve_visual_history_num_frames(
                    visual_memory_config, default=int(data_args.understander_memory_size)
                ),
                logger=logger if ctx.is_main_process else None,
            )

    prompt_adapter = load_prompt_adapter(data_args.prompt_path)
    supports_lm_loss = bool(model.supports_lm_loss())
    supports_action_context = bool(model.supports_action_context_tokens())
    collator = VLACoTrainDataCollator(
        processor,
        # Model-ready samples already contain tensors and do not require a
        # processor or rank-local image preparation. Collate them immediately
        # so episode sequence wrappers receive the actual action carriers.
        defer_to_model_device=False,
        target_dtype=ctx.torch_dtype,
        include_goal_text_labels=bool(
            objectives.language_enabled and supports_lm_loss and prompt_adapter.allow_goal_text_labels
        ),
        prompt_path=data_args.prompt_path,
        enable_prompt_only_branch_training=bool(
            supports_action_context and prompt_adapter.allow_prompt_only_branch_training
        ),
        context_mix=prompt_adapter.select_context_mix(getattr(runtime_args, "context_mix", "")),
        enable_summary=bool(getattr(runtime_args, "enable_summary", False)),
        state_input_mode=normalize_state_input_mode(getattr(model_args, "state_input_mode", "gen")),
        understander_state_prompt_dims=resolve_understander_state_prompt_dims(model),
        model_ready_batch=bool(getattr(model, "model_ready_training_samples", False)),
        current_image_only_when_video_mode=(
            resolve_visual_memory_type(visual_memory_config) == "video_vit"
            and str(visual_memory_config.get("output_mode", "current_only")) == "current_only"
        ),
        enable_geometry_memory=bool(geometry_memory_config.get("enabled", False)),
        geometry_current_image_only=bool(geometry_memory_config.get("vlm_current_image_only", True)),
        enable_cognitive_map=bool(cognitive_map_config.get("enabled", False)),
        action_targets_enabled="action" in objectives.required_targets,
        vqa_action_input_shape=(
            resolve_vqa_action_input_shape(model, action_horizon=action_horizon)
            if vla_build.data_kind in {"vqa", "mixed"} else None
        ),
        language_target=objectives.language_target,
        **_collator_long_sample_kwargs(runtime_args, training_args),
    )
    validate_context_mix_support(model, getattr(runtime_args, "context_mix", "") or "")
    if task_normalization:
        model.set_action_normalization(vla_build.norm_stats)
        collator.set_navigation_normalization(vla_build.norm_stats)
    action_tokenizer = None
    if bool(getattr(model, "training_uses_common_action_tokenizer", False)):
        action_tokenizer = wire_action_tokenizer_for_common_collator(
            model,
            processor,
            collator,
            model_args,
            runtime_args,
            model_type=model_type,
            is_main_process=ctx.is_main_process,
            logger=logger,
            output_dir=training_args.output_dir,
            prompt_path=data_args.prompt_path,
            understander_memory_size=int(data_args.understander_memory_size),
            visual_memory_type=resolve_visual_memory_type(visual_memory_config),
            geometry_memory=geometry_memory_config,
        )
    training_batch_adapter_factory = getattr(model, "build_training_batch_adapter", None)
    collator.training_batch_adapter = (
        training_batch_adapter_factory(
            compute_lm_loss=bool(objectives.language_enabled and getattr(runtime_args, "tune_vlm", True)),
        )
        if callable(training_batch_adapter_factory)
        else None
    )

    collator, training_step_adapter = _configure_sequence_collation(
        model,
        collator,
        collation_contract=vla_build.collation_contract,
        runtime_args=runtime_args,
        action_loss_weight=objectives.action_weight,
        representation_loss_weight=objectives.representation_weight,
        prompt_path=data_args.prompt_path,
    )

    if ctx.is_main_process:
        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info("[train] %s trainable params: %.3fB", model_type, n_trainable / 1e9)

    return _create_vla_trainer(
        model=model,
        model_args=model_args,
        runtime_args=runtime_args,
        data_args=data_args,
        training_args=training_args,
        vla_build=vla_build,
        collator=collator,
        action_tokenizer=action_tokenizer,
        trainer_runtime_config=_trainer_runtime_config(runtime_args),
        loss_runtime_config=LossRuntimeConfig(
            action_loss_weight=objectives.action_weight,
            language_loss_weight=objectives.language_weight,
            representation_loss_weight=objectives.representation_weight,
            reweight_action_loss=True,
        ),
        training_step_adapter=training_step_adapter,
        model_forward_kwargs={"compute_lm_loss": objectives.language_enabled},
        metadata_payload=checkpoint_metadata_payload,
    )


def build_enactive_trainer(
    model_args,
    data_args,
    runtime_args,
    training_args,
    ctx,
    *,
    init: str | None = None,
    requested_model: dict | None = None,
) -> tuple[transformers.Trainer, Callable[[], None] | None]:
    """Build the concrete trainer for every Enactive model type."""

    resume = getattr(training_args, "resume_from_checkpoint", None)
    init = init or getattr(training_args, "init", None)
    if bool(init) == bool(resume):
        raise ValueError("Choose exactly one training checkpoint: --init or --resume-from-checkpoint")
    data = read_dataset_config(data_args.vla_dataset_config_path) if data_args.vla_dataset_config_path else None
    model_path = validate_training_init(resume or init, requested_model or {}, data, resume=bool(resume))
    model_type = resolve_model_type(model_args, model_path)
    saved_model = load_checkpoint_config(model_path)
    if model_args.generator_core is None:
        model_args.generator_core = saved_model.get("generator_core")
    if requested_model is not None and "state_input_mode" not in requested_model:
        state_sources = config_state_input_mode_sources(saved_model)
        if state_sources:
            model_args.state_input_mode = normalize_state_input_mode(state_sources[0][1])
    validate_requested_generator_attention_contract(model_args, model_type=model_type)
    model_class = resolve_enactive_model_class(model_type)
    strategy = str(model_execution_spec(model_type, model_args).training_input_strategy).strip()
    builders = {
        "conditioned_vla": _build_conditioned_vla_session,
        "model_ready": _build_model_ready_session,
    }
    builder = builders.get(strategy)
    if builder is None:
        raise ValueError(f"Model {model_class.__name__} declares unsupported training_input_strategy={strategy!r}")
    return builder(
        model_args,
        data_args,
        runtime_args,
        training_args,
        ctx,
        model_type=model_type,
        model_path=model_path,
    )


def _resume_checkpoint(training_args):
    return resolve_policy_resume_checkpoint(
        getattr(training_args, "resume_from_checkpoint", None),
        output_dir=training_args.output_dir,
    )


def run_enactive_training(
    model_args,
    data_args,
    runtime_args,
    training_args,
    ctx: TrainingContext,
    *,
    init: str | None = None,
    requested_model: dict | None = None,
    deepspeed_contract: dict | None = None,
    precision=None,
    callbacks: list[transformers.TrainerCallback] | None = None,
) -> None:
    """Run the unified Enactive train lifecycle."""

    transformers.set_seed(training_args.seed)
    training_args.remove_unused_columns = False
    resume_checkpoint = _resume_checkpoint(training_args)
    # The loader and Trainer must consume the same resolved path, including
    # auto-resume and disabled string values, for every model contract.
    training_args.resume_from_checkpoint = str(resume_checkpoint) if resume_checkpoint is not None else None
    if resume_checkpoint is not None:
        saved_config = Path(resume_checkpoint) / "config.json"
        if saved_config.is_file():
            legacy_augmentation = json.loads(saved_config.read_text()).get("image_training_augmentation")
            requested_augmentation = normalize_image_training_augmentation(
                getattr(runtime_args, "image_training_augmentation", None)
            )
            if legacy_augmentation is not None and (
                normalize_image_training_augmentation(legacy_augmentation) != requested_augmentation
            ):
                raise ValueError(
                    "Resume requires the legacy checkpoint's image augmentation mode. "
                    f"Set runtime.image_training_augmentation: {legacy_augmentation} in the Runtime YAML."
                )

    # Every rank removes the marker because multi-node training may use
    # node-local output filesystems.  Concurrent missing_ok unlinks are safe,
    # and no peer watchdog can mistake a prior successful run for this one.
    remove_training_completion_record(training_args.output_dir)

    trainer, post_save = build_enactive_trainer(
        model_args,
        data_args,
        runtime_args,
        training_args,
        ctx,
        init=init,
        requested_model=requested_model,
    )
    for callback in callbacks or ():
        trainer.add_callback(callback)
    if deepspeed_contract is not None:
        from enactive.training.sft.deepspeed_config import DeepSpeedConfigCallback

        trainer.add_callback(DeepSpeedConfigCallback(trainer, deepspeed_contract, precision))
    trainer.train(resume_from_checkpoint=resume_checkpoint)
    save_final_policy_model = getattr(trainer, "save_final_policy_model", None)
    if callable(save_final_policy_model):
        save_final_policy_model()
    else:
        trainer.save_model()
    trainer.save_state()
    if post_save is not None:
        post_save()

    if ctx.is_main_process:
        finalize_training_output(
            training_args.output_dir,
            global_step=int(trainer.state.global_step),
        )
        logger.info("Training finished successfully.")


__all__ = [
    "TrainingContext",
    "build_enactive_trainer",
    "run_enactive_training",
]
