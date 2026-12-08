#!/usr/bin/env python3
"""Distill native VLM visual context into video_vit current-only context.

This is a sidecar training entrypoint. It does not alter the default
``scripts/entrypoints/train/train_enactive.py`` path. The first implementation distills only future
action-token LM logits, which avoids fragile hidden-state alignment between
teacher/student visual-token layouts.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import DistributedType
from torch.utils.data import DataLoader, DistributedSampler
from tqdm.auto import tqdm
from transformers import AutoProcessor, HfArgumentParser, get_scheduler, set_seed

sys.path.append(os.getcwd())

from enactive.training.sft.cli_config import expand_yaml_config_args, load_cli_args_from_yaml  # noqa: E402
from enactive.training.sft.batch_contract import resolve_training_batch_size  # noqa: E402
from enactive.training.sft.deepspeed_config import configure_inline_deepspeed, validate_engine  # noqa: E402
from enactive.training.sft.deepspeed_precision import configure_deepspeed_engine_precision  # noqa: E402
from enactive.training.sft.fsdp_precision import configure_fsdp_precision  # noqa: E402
from enactive.training.sft.args import (  # noqa: E402
    CoTrainDataArguments,
    EnactiveTrainingArguments,
    ModelArguments,
    TrainingRuntimeArguments,
)
from enactive.core.common.rank_logging import configure_training_process_logging  # noqa: E402
from enactive.core.checkpoint.sidecars import save_vla_checkpoint_metadata  # noqa: E402
from enactive.core.checkpoint.metadata import build_vla_checkpoint_metadata  # noqa: E402
from enactive.data.common.metadata import build_vla_metadata  # noqa: E402
from enactive.core.checkpoint.training_init import validate_training_init
from enactive.core.config.yaml_io import read_yaml_mapping
from enactive.core.checkpoint.export import begin_policy_export  # noqa: E402
from enactive.core.checkpoint.schema import finalize_policy_checkpoint  # noqa: E402
from enactive.data.vla import (  # noqa: E402
    build_vla_data,
    read_dataset_config,
    resolve_action_horizon_from_config,
    resolve_key_action_horizon_from_config,
    resolve_trajectory_representation_from_config,
    resolve_valid_action_dim_from_config,
)
from enactive.modeling.models.common.state_input import (  # noqa: E402
    normalize_state_input_mode,
    resolve_understander_state_prompt_dims,
)
from enactive.modeling.models.common.registry import (  # noqa: E402
    infer_model_type_from_path,
)
from enactive.modeling.models.common.model_catalog import model_execution_spec  # noqa: E402
from enactive.modeling.components.fast_tokenizer import create_action_tokenizer  # noqa: E402
from enactive.modeling.models.common.action_input import (  # noqa: E402
    ensure_inject_rel_pose_generator_consistency,
    resolve_inject_rel_pose_generator,
)
from enactive.modeling.components.visual_memory import resolve_visual_memory_type
from enactive.core.config.visual_memory import resolve_visual_history_num_frames  # noqa: E402
from enactive.core.prompt.config import resolve_num_understander_images  # noqa: E402
from enactive.training.sft.vla_collator import VLACoTrainDataCollator  # noqa: E402
from enactive.training.sft.action_tokenizer_wiring import persist_action_tokenizer_config_once  # noqa: E402
from enactive.training.sft.model_wiring import (  # noqa: E402
    bind_training_state_prompt,
    build_geometry_memory_config,
    build_visual_memory_config,
    build_generator_overrides,
    load_enactive_checkpoint_model,
)
from enactive.core.common.dtype import materialize_model_parameter_precision, resolve_parameter_dtype
from enactive.training.sft.precision import cast_parameter_state_dict, configure_training_precision, prepare_optimizer_parameter_precision, validate_accelerator_precision, validate_model_parameter_precision


logger = logging.getLogger(__name__)


def _parse_student_args(argv: list[str]):
    parser = HfArgumentParser(
        (ModelArguments, CoTrainDataArguments, TrainingRuntimeArguments, EnactiveTrainingArguments)
    )
    return parser.parse_args_into_dataclasses(args=expand_yaml_config_args(argv))


def _parse_teacher_model_args(path: str) -> ModelArguments:
    parser = HfArgumentParser((ModelArguments,))
    (args,) = parser.parse_args_into_dataclasses(args=load_cli_args_from_yaml(path))
    return args






def _load_model_and_processor(
    *,
    model_args: ModelArguments,
    checkpoint: str,
    requested_model: dict,
    data_args: CoTrainDataArguments,
    torch_dtype,
    action_horizon: int,
    requested_action_dim: int,
    traj_repr: str,
    is_teacher: bool,
    runtime_args: TrainingRuntimeArguments,
):
    requested_model_type = str(model_args.model_type).strip().lower() if model_args.model_type else None
    model_path = validate_training_init(checkpoint, requested_model, {"action_horizon": action_horizon})
    model_type = requested_model_type or infer_model_type_from_path(model_path)
    if model_type == "layerwise" and model_args.generator_core is None:
        model_args.generator_core = json.loads((Path(model_path) / "config.json").read_text())["generator_core"]
    execution = model_execution_spec(model_type, model_args)
    if not bool(getattr(execution, "supports_video_vit_distillation", False)):
        raise ValueError(f"model_type={model_type!r} with the selected core does not support video_vit distillation")
    model = load_enactive_checkpoint_model(
        model_path,
        model_type=model_type,
        torch_dtype=torch_dtype,
        model_args=model_args,
        action_horizon=action_horizon,
        parameter_precision_overrides=(
            {} if is_teacher and runtime_args.compute_precision == "fp32"
            else runtime_args.parameter_precision_overrides
        ),
    )
    processor = AutoProcessor.from_pretrained(model_path, fix_mistral_regex=True)

    visual_memory_config = build_visual_memory_config(model_args)
    if hasattr(model, "prepare_understander_processor_for_visual_memory"):
        model.prepare_understander_processor_for_visual_memory(
            processor,
            visual_memory=visual_memory_config,
            num_frames=resolve_visual_history_num_frames(visual_memory_config, default=int(data_args.understander_memory_size)),
            logger=logger,
        )
    model.config.prompt_path = data_args.prompt_path
    model.config.enable_summary = bool(runtime_args.enable_summary)
    model.config.fast_tokenizer_type = str(runtime_args.fast_tokenizer_type)
    model.set_state_input_mode(model_args.state_input_mode)
    if hasattr(model, "set_visual_memory_config"):
        model.set_visual_memory_config(visual_memory_config)
    model.validate_training_action_dim(requested_action_dim)
    model.configure_action_data(
        action_horizon=action_horizon, trajectory_representation=traj_repr,
        prompt_path=data_args.prompt_path, tokenizer_path=None,
        embodiment=model_args.embodiment_tag,
    )
    model.configure_action_training(build_generator_overrides(
        model_args, TrainingRuntimeArguments() if is_teacher else runtime_args,
        action_dim=requested_action_dim, use_absolute_trajectory=traj_repr != "step_delta",
    ))
    if is_teacher:
        model.eval()
        model.requires_grad_(False)
    return model, processor, visual_memory_config


def _move_batch_to_device(batch, device):
    if isinstance(batch, torch.Tensor):
        return batch.to(device)
    if isinstance(batch, dict):
        return {k: _move_batch_to_device(v, device) for k, v in batch.items()}
    if hasattr(batch, "items"):
        for k, v in list(batch.items()):
            batch[k] = _move_batch_to_device(v, device)
        return batch
    return batch


def _cast_vla_kwargs(batch_vla, target_dtype):
    vla_kwargs = {}
    for k in ["input_ids", "attention_mask", "labels", "prompt_input_ids", "prompt_attention_mask", "und_ar_mask"]:
        if batch_vla.get(k) is not None:
            vla_kwargs[k] = batch_vla[k]
    if batch_vla.get("action_input") is not None:
        action_input = batch_vla["action_input"]
        for key in ["action", "action_mask", "state"]:
            val = action_input.get(key) if hasattr(action_input, "get") else None
            if isinstance(val, torch.Tensor) and val.is_floating_point() and val.dtype != target_dtype:
                action_input[key] = val.to(dtype=target_dtype)
        vla_kwargs["action_input"] = action_input
    for key in [
        "generator_images",
        "pixel_values",
        "image_grid_thw",
        "video_grid_thw",
        "pixel_values_videos",
        "visual_memory_pixel_values_videos",
        "visual_memory_video_grid_thw",
    ]:
        val = batch_vla.get(key)
        if val is None and key == "generator_images":
            val = batch_vla.get("generator_images")
        if val is not None:
            if isinstance(val, torch.Tensor) and val.is_floating_point() and val.dtype != target_dtype:
                val = val.to(dtype=target_dtype)
            vla_kwargs[key] = val
    return vla_kwargs


def _select_valid_logits(outputs: dict, nav_token_ids: torch.Tensor):
    logits = outputs.get("lm_logits")
    labels = outputs.get("lm_labels")
    if logits is None or labels is None:
        raise RuntimeError("Model did not return lm_logits/lm_labels. Did you pass return_lm_logits=True?")
    valid = labels != -100
    if not bool(valid.any().item()):
        return None, None
    selected_logits = logits[valid]
    selected_labels = labels[valid]
    return selected_logits.index_select(-1, nav_token_ids), selected_labels


def _save_checkpoint(
    accelerator: Accelerator,
    model,
    processor,
    action_tokenizer,
    output_dir: Path,
    step: int,
    *,
    metadata_payload: dict[str, Any],
    manifest_payload: dict[str, Any],
    normalization_payload: dict[str, Any] | None,
    action_tokenizer_metadata: dict[str, Any],
    parameter_precision: str,
    parameter_precision_overrides: Any = None,
) -> None:
    if not accelerator.is_main_process:
        return
    # This sidecar trainer does not persist optimizer/scheduler state and is not
    # resumable. Publish an explicitly loadable policy snapshot instead of
    # pretending to be a Trainer checkpoint-N directory.
    ckpt_dir = output_dir / f"policy-step-{step}"
    begin_policy_export(ckpt_dir)
    unwrapped = accelerator.unwrap_model(model)
    state_dict = dict(unwrapped.state_dict())
    cast_parameter_state_dict(
        unwrapped,
        state_dict,
        parameter_precision=parameter_precision,
        parameter_precision_overrides=parameter_precision_overrides,
    )
    unwrapped.save_pretrained(str(ckpt_dir), state_dict=state_dict, safe_serialization=True)
    config_path = ckpt_dir / "config.json"
    config_payload = json.loads(config_path.read_text(encoding="utf-8"))
    config_payload["dtype"] = str(resolve_parameter_dtype(parameter_precision)).removeprefix("torch.")
    config_path.write_text(
        json.dumps(config_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    processor.save_pretrained(str(ckpt_dir))
    persist_action_tokenizer_config_once(
        action_tokenizer,
        str(ckpt_dir),
        **action_tokenizer_metadata,
        is_main_process=True,
    )
    save_vla_checkpoint_metadata(
        ckpt_dir,
        metadata_payload=metadata_payload,
        manifest_payload={
            **manifest_payload,
            "runtime": {
                **manifest_payload["runtime"],
                "artifact_stage": "converted_policy",
            },
            "global_step": int(step),
        },
        normalization_payload=normalization_payload,
    )
    finalize_policy_checkpoint(
        ckpt_dir,
        expected_global_step=int(step),
        require_trainer_state=False,
        purpose="load",
    )


def _prune_policy_checkpoints(output_dir: Path, save_total_limit: int) -> None:
    """Keep the newest sidecar policy snapshots within the requested limit."""

    limit = int(save_total_limit)
    if limit <= 0:
        return
    candidates: list[tuple[int, Path]] = []
    for path in output_dir.glob("policy-step-*"):
        if not path.is_dir():
            continue
        try:
            step = int(path.name.rsplit("-", 1)[1])
        except (IndexError, ValueError):
            continue
        candidates.append((step, path))
    candidates.sort(key=lambda item: item[0], reverse=True)
    for _, path in candidates[limit:]:
        shutil.rmtree(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--init", required=True, help="Initial student policy checkpoint")
    ap.add_argument("--teacher-init", required=True, help="Frozen teacher policy checkpoint")
    ap.add_argument("--teacher_model_config_path", required=True)
    ap.add_argument("--student_model_config_path", required=True)
    ap.add_argument("--train_runtime_config_path", required=True)
    ap.add_argument("--vla_dataset_config_path", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--kl_weight", type=float, default=1.0)
    ap.add_argument("--ce_weight", type=float, default=1.0)
    ap.add_argument("--temperature", type=float, default=1.0)
    args, unknown = ap.parse_known_args()

    student_argv = [
        "--model_config_path",
        args.student_model_config_path,
        "--train_runtime_config_path",
        args.train_runtime_config_path,
        "--vla_dataset_config_path",
        args.vla_dataset_config_path,
        "--output_dir",
        args.output_dir,
    ] + unknown
    student_args, data_args, runtime_args, training_args = _parse_student_args(student_argv)
    teacher_args = _parse_teacher_model_args(args.teacher_model_config_path)

    resume_from_checkpoint = getattr(training_args, "resume_from_checkpoint", None)
    if resume_from_checkpoint not in (None, False, "", "none", "false", "False"):
        raise ValueError(
            "video_vit_distill publishes policy snapshots without optimizer state and does not support "
            f"resume_from_checkpoint={resume_from_checkpoint!r}"
        )
    eval_strategy = getattr(training_args, "eval_strategy", getattr(training_args, "evaluation_strategy", "no"))
    eval_strategy = str(getattr(eval_strategy, "value", eval_strategy)).lower()
    if eval_strategy != "no":
        raise ValueError("video_vit_distill does not implement evaluation; set training.eval_strategy=no")
    if bool(getattr(training_args, "load_best_model_at_end", False)):
        raise ValueError("video_vit_distill does not implement load_best_model_at_end")

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    resolve_training_batch_size(
        training_args,
        expected_global_batch_size=runtime_args.expected_global_batch_size,
        world_size=world_size,
    )
    deepspeed_contract = configure_inline_deepspeed(
        training_args, runtime_args.accelerate_config_path, resolve_runtime=True,
    )
    rank = int(os.environ.get("RANK", 0))
    configure_training_process_logging(rank)
    precision = configure_training_precision(
        training_args,
        runtime_args.compute_precision,
        runtime_args.parameter_precision,
        runtime_args.optimizer_precision,
        parameter_precision_overrides=runtime_args.parameter_precision_overrides,
        requested_reduction=runtime_args.reduction_precision,
        requested_export=runtime_args.export_precision,
    )
    runtime_args.compute_precision = precision.compute_precision
    runtime_args.parameter_precision = precision.parameter_precision
    runtime_args.optimizer_precision = precision.optimizer_precision
    runtime_args.reduction_precision = precision.reduction_precision
    runtime_args.export_precision = precision.export_precision
    gradient_accumulation_steps = max(1, int(training_args.gradient_accumulation_steps))
    accelerator = Accelerator(
        gradient_accumulation_steps=gradient_accumulation_steps,
        deepspeed_plugin=getattr(training_args, "deepspeed_plugin", None),
    )
    validate_accelerator_precision(accelerator, precision)
    fsdp_plugin = getattr(accelerator.state, "fsdp_plugin", None)
    if fsdp_plugin is not None:
        configure_fsdp_precision(
            fsdp_plugin,
            compute_precision=precision.compute_precision,
            parameter_precision=precision.parameter_precision,
            optimizer_precision=precision.optimizer_precision,
            reduction_precision=precision.reduction_precision,
            parameter_precision_overrides=runtime_args.parameter_precision_overrides,
        )
    elif accelerator.distributed_type != DistributedType.DEEPSPEED and precision.reduction_precision != precision.optimizer_precision:
        raise ValueError("Ordinary/DDP distillation requires reduction_precision to match optimizer_precision")
    is_main = accelerator.is_main_process
    set_seed(training_args.seed)
    torch_dtype = precision.parameter_dtype
    target_dtype = precision.compute_dtype
    if is_main:
        logger.info(
            "Distill precision: compute=%s (%s), parameters=%s (%s), optimizer=%s (%s), accelerator=%s",
            precision.compute_precision,
            precision.compute_dtype,
            precision.parameter_precision,
            precision.parameter_dtype,
            precision.optimizer_precision,
            precision.optimizer_dtype,
            precision.accelerator_mixed_precision,
        )

    prompt_understander = resolve_num_understander_images(getattr(data_args, "prompt_path", None), default=None)
    if prompt_understander is not None:
        data_args.understander_memory_size = int(prompt_understander)
    data_args.understander_memory_size = int(data_args.understander_memory_size)

    dataset_cfg = read_dataset_config(args.vla_dataset_config_path)
    traj_repr = resolve_trajectory_representation_from_config(dataset_cfg)
    action_horizon = resolve_action_horizon_from_config(dataset_cfg)
    key_action_horizon = resolve_key_action_horizon_from_config(dataset_cfg)
    valid_action_dim = resolve_valid_action_dim_from_config(dataset_cfg)
    requested_action_dim = int(student_args.action_dim)
    if valid_action_dim > requested_action_dim:
        raise ValueError(f"valid_action_dim={valid_action_dim} > action_dim={requested_action_dim}")
    data_args.action_horizon = int(action_horizon)
    data_args.key_action_horizon = int(key_action_horizon) if key_action_horizon is not None else None
    data_args.valid_action_dim = int(valid_action_dim)

    if is_main:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Loading student model...")
    student, student_processor, student_vm = _load_model_and_processor(
        model_args=student_args,
        checkpoint=args.init,
        requested_model=read_yaml_mapping(args.student_model_config_path),
        data_args=data_args,
        torch_dtype=torch_dtype,
        action_horizon=action_horizon,
        requested_action_dim=requested_action_dim,
        traj_repr=traj_repr,
        is_teacher=False,
        runtime_args=runtime_args,
    )
    materialize_model_parameter_precision(
        student,
        precision.parameter_precision,
        runtime_args.parameter_precision_overrides,
    )
    validate_model_parameter_precision(
        student,
        parameter_precision=precision.parameter_precision,
        parameter_precision_overrides=runtime_args.parameter_precision_overrides,
    )
    if is_main:
        logger.info("Loading teacher model...")
    teacher_args.action_dim = requested_action_dim
    teacher_args.state_input_mode = student_args.state_input_mode
    teacher_precision = "fp32" if precision.compute_precision == "fp32" else precision.parameter_precision
    teacher_overrides = {} if precision.compute_precision == "fp32" else runtime_args.parameter_precision_overrides
    teacher, teacher_processor, teacher_vm = _load_model_and_processor(
        model_args=teacher_args,
        checkpoint=args.teacher_init,
        requested_model=read_yaml_mapping(args.teacher_model_config_path),
        data_args=data_args,
        torch_dtype=resolve_parameter_dtype(teacher_precision),
        action_horizon=action_horizon,
        requested_action_dim=requested_action_dim,
        traj_repr=traj_repr,
        is_teacher=True,
        runtime_args=runtime_args,
    )
    materialize_model_parameter_precision(
        teacher,
        teacher_precision,
        teacher_overrides,
    )
    validate_model_parameter_precision(
        teacher,
        parameter_precision=teacher_precision,
        parameter_precision_overrides=teacher_overrides,
    )

    action_tokenizer = create_action_tokenizer(
        runtime_args.fast_tokenizer_type,
        num_bins=runtime_args.fast_num_bins,
        action_dim=requested_action_dim,
        bpe_dir=runtime_args.fast_bpe_dir or None,
        K_hist=action_horizon,
        H_fut=action_horizon,
        with_summary=runtime_args.enable_summary,
    )
    for model, processor in [(student, student_processor), (teacher, teacher_processor)]:
        num_added = action_tokenizer.add_tokens_to_tokenizer(processor.tokenizer)
        if num_added > 0:
            try:
                model.understander.resize_token_embeddings(len(processor.tokenizer), mean_resizing=False)
            except TypeError:
                model.understander.resize_token_embeddings(len(processor.tokenizer))
        model.understander_processor.tokenizer = processor.tokenizer
        model.set_action_tokenizer(action_tokenizer)
    teacher.requires_grad_(False)
    teacher.eval()

    student.understander.requires_grad_(bool(runtime_args.tune_vlm))
    if hasattr(student, "generator"):
        student.generator.requires_grad_(bool(runtime_args.tune_dit))
    if hasattr(student, "bridge"):
        student.bridge.requires_grad_(bool(runtime_args.tune_bridge))
    if runtime_args.use_gradient_checkpointing and hasattr(student, "gradient_checkpointing_enable"):
        student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if getattr(training_args, "deepspeed_plugin", None) is None:
        # Resize/adapters above may create fresh parameters; promote only after
        # the complete student graph is assembled and trainability is fixed.
        prepare_optimizer_parameter_precision(
            student,
            parameter_precision=precision.parameter_precision,
            optimizer_precision=precision.optimizer_precision,
            parameter_precision_overrides=runtime_args.parameter_precision_overrides,
        )

    resolved_inject_rel_pose_generator = resolve_inject_rel_pose_generator(
        default=False,
        model_config=student.config,
        prefer_env=False,
    )
    ensure_inject_rel_pose_generator_consistency(
        runtime_enabled=resolved_inject_rel_pose_generator,
        model_config=student.config,
        source="video_vit_distill",
    )
    vla_build = build_vla_data(
        config_path=args.vla_dataset_config_path,
        requested_backend=data_args.dataset_backend,
        data_args=data_args,
        training_args=training_args,
        traj_repr=traj_repr,
        resolved_inject_rel_pose_generator=bool(resolved_inject_rel_pose_generator),
        require_trajectory_stats=(
            traj_repr == "step_delta"
            and runtime_args.enable_relative_aux_abs_loss
        ),
        world_size=world_size,
        rank=rank,
        is_main_process=is_main,
    )
    bind_training_state_prompt(student, vla_build, resume=False)
    student.set_action_normalization(vla_build.norm_stats)
    teacher.set_action_normalization(vla_build.norm_stats)

    checkpoint_payload = build_vla_checkpoint_metadata(
        metadata_payload=build_vla_metadata(
            vla_build=vla_build, trajectory_representation=traj_repr,
        ),
        reduce_action_horizon_stats=vla_build.reduce_action_horizon_stats,
        canonical_history_target_path_length_m=vla_build.canonical_history_target_path_length_m,
        data_args=data_args,
        model_args=student_args,
        checkpoint=args.init,
        requested_model=read_yaml_mapping(args.student_model_config_path),
        runtime_args=runtime_args,
        model_family=infer_model_type_from_path(args.init),
        trajectory_representation=traj_repr,
    )
    checkpoint_normalization = vla_build.checkpoint_norm_stats
    action_tokenizer_metadata = {
        "prompt_path": data_args.prompt_path,
        "understander_memory_size": int(data_args.understander_memory_size),
        "state_input_mode": normalize_state_input_mode(student_args.state_input_mode),
        "visual_memory_type": resolve_visual_memory_type(student_vm),
        "geometry_memory": build_geometry_memory_config(student_args),
    }
    if is_main:
        persist_action_tokenizer_config_once(
            action_tokenizer,
            str(Path(args.output_dir)),
            **action_tokenizer_metadata,
            is_main_process=True,
        )

    student_collator = VLACoTrainDataCollator(
        student_processor,
        target_dtype=torch_dtype,
        include_goal_text_labels=True,
        prompt_path=data_args.prompt_path,
        enable_prompt_only_branch_training=True,
        context_mix=runtime_args.context_mix or "fut_only=1.0",
        enable_summary=runtime_args.enable_summary,
        state_input_mode=normalize_state_input_mode(student_args.state_input_mode),
        understander_state_prompt_dims=resolve_understander_state_prompt_dims(student),
        current_image_only_when_video_mode=(
            resolve_visual_memory_type(student_vm) == "video_vit"
            and str(student_vm.get("output_mode", "current_only")) == "current_only"
        ),
    )
    teacher_collator = VLACoTrainDataCollator(
        teacher_processor,
        target_dtype=torch_dtype,
        include_goal_text_labels=True,
        prompt_path=data_args.prompt_path,
        enable_prompt_only_branch_training=True,
        context_mix=runtime_args.context_mix or "fut_only=1.0",
        enable_summary=runtime_args.enable_summary,
        state_input_mode=normalize_state_input_mode(student_args.state_input_mode),
        understander_state_prompt_dims=resolve_understander_state_prompt_dims(teacher),
        current_image_only_when_video_mode=(
            resolve_visual_memory_type(teacher_vm) == "video_vit"
            and str(teacher_vm.get("output_mode", "current_only")) == "current_only"
        ),
    )
    for collator, model in [(student_collator, student), (teacher_collator, teacher)]:
        bounds = model.action_normalization_bounds()
        if bounds is not None:
            collator.set_action_norm_stats(
                action_min=bounds[0].tolist(),
                action_max=bounds[1].tolist(),
            )
        collator.set_action_tokenizer(action_tokenizer)

    def distill_collate(features):
        return {
            "student": student_collator(features),
            "teacher": teacher_collator(features),
        }

    sampler = DistributedSampler(vla_build.train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
    dataloader_kwargs = {
        "dataset": vla_build.train_dataset,
        "batch_size": training_args.per_device_train_batch_size,
        "sampler": sampler,
        "collate_fn": distill_collate,
        "num_workers": training_args.dataloader_num_workers,
        "pin_memory": training_args.dataloader_pin_memory,
        "drop_last": bool(getattr(training_args, "dataloader_drop_last", False)),
    }
    if training_args.dataloader_num_workers > 0:
        dataloader_kwargs["persistent_workers"] = bool(
            getattr(training_args, "dataloader_persistent_workers", False)
        )
        if getattr(training_args, "dataloader_prefetch_factor", None) is not None:
            dataloader_kwargs["prefetch_factor"] = int(training_args.dataloader_prefetch_factor)
    dataloader = DataLoader(**dataloader_kwargs)
    if len(dataloader) == 0:
        raise ValueError("video_vit_distill produced an empty training DataLoader")
    optimizer = torch.optim.AdamW(
        (p for p in student.parameters() if p.requires_grad),
        lr=training_args.learning_rate,
        betas=(float(training_args.adam_beta1), float(training_args.adam_beta2)),
        eps=float(training_args.adam_epsilon),
        weight_decay=training_args.weight_decay,
    )
    max_steps_arg = int(training_args.max_steps)
    if max_steps_arg > 0:
        max_steps = max_steps_arg
    else:
        updates_per_epoch = max(1, (len(dataloader) + gradient_accumulation_steps - 1) // gradient_accumulation_steps)
        max_steps = max(1, int(float(training_args.num_train_epochs) * updates_per_epoch))
    if hasattr(training_args, "get_warmup_steps"):
        warmup_steps = int(training_args.get_warmup_steps(max_steps))
    else:
        warmup_steps = max(
            int(training_args.warmup_steps),
            int(float(getattr(training_args, "warmup_ratio", 0.0)) * max_steps),
        )
    scheduler_kwargs = getattr(training_args, "lr_scheduler_kwargs", {})
    if scheduler_kwargs is None:
        scheduler_kwargs = {}
    if not isinstance(scheduler_kwargs, dict):
        raise ValueError("training.lr_scheduler_kwargs must be a JSON object")
    scheduler = get_scheduler(
        training_args.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=max_steps,
        scheduler_specific_kwargs=dict(scheduler_kwargs),
    )
    student, optimizer, dataloader, scheduler = accelerator.prepare(
        student, optimizer, dataloader, scheduler
    )
    if getattr(training_args, "deepspeed_plugin", None) is not None:
        configure_deepspeed_engine_precision(student, accelerator=accelerator)
        validate_engine(student, deepspeed_contract)
    teacher = teacher.to(accelerator.device)
    teacher.eval()

    nav_token_ids = torch.tensor(
        [
            student_processor.tokenizer.convert_tokens_to_ids(f"<nav_bpe_{i}>")
            for i in range(action_tokenizer.num_vocab_tokens)
        ]
        + [student_processor.tokenizer.convert_tokens_to_ids(v) for v in action_tokenizer.delimiter_names.values()],
        dtype=torch.long,
        device=accelerator.device,
    )
    nav_token_ids = nav_token_ids[nav_token_ids >= 0].unique(sorted=True)

    save_steps = max(0, int(training_args.save_steps))
    log_steps = max(0, int(training_args.logging_steps))
    save_strategy = getattr(training_args.save_strategy, "value", training_args.save_strategy)
    save_strategy = str(save_strategy).lower()
    if save_strategy not in {"no", "steps", "epoch"}:
        raise ValueError(f"video_vit_distill does not support save_strategy={save_strategy!r}")
    logging_strategy = getattr(training_args, "logging_strategy", "steps")
    logging_strategy = str(getattr(logging_strategy, "value", logging_strategy)).lower()
    if logging_strategy not in {"no", "steps", "epoch"}:
        raise ValueError(f"video_vit_distill does not support logging_strategy={logging_strategy!r}")
    temperature = float(args.temperature)
    progress = tqdm(total=max_steps, disable=not is_main, desc="video_vit_distill")
    global_step = 0
    epoch = 0
    while global_step < max_steps:
        sampler.set_epoch(epoch)
        for batch in dataloader:
            if global_step >= max_steps:
                break
            student.train()
            with accelerator.accumulate(student):
                sb = _move_batch_to_device(batch["student"], accelerator.device)
                tb = _move_batch_to_device(batch["teacher"], accelerator.device)
                sk = _cast_vla_kwargs(sb, target_dtype)
                tk = _cast_vla_kwargs(tb, target_dtype)

                with torch.no_grad(), precision.autocast(accelerator):
                    tout = teacher(
                        input_ids=tk["input_ids"],
                        attention_mask=tk["attention_mask"],
                        labels=tk.get("labels"),
                        prompt_input_ids=tk.get("prompt_input_ids"),
                        prompt_attention_mask=tk.get("prompt_attention_mask"),
                        generator_images=tk.get("generator_images"),
                        action_input=tk.get("action_input"),
                        pixel_values=tk.get("pixel_values"),
                        image_grid_thw=tk.get("image_grid_thw"),
                        video_grid_thw=tk.get("video_grid_thw"),
                        pixel_values_videos=tk.get("pixel_values_videos"),
                        visual_memory_pixel_values_videos=tk.get("visual_memory_pixel_values_videos"),
                        visual_memory_video_grid_thw=tk.get("visual_memory_video_grid_thw"),
                        und_ar_mask=tk.get("und_ar_mask"),
                        generator_prompt_only=True,
                        compute_lm_loss=True,
                        return_lm_logits=True,
                    )

                with precision.autocast(accelerator):
                    sout = student(
                        input_ids=sk["input_ids"],
                        attention_mask=sk["attention_mask"],
                        labels=sk.get("labels"),
                        prompt_input_ids=sk.get("prompt_input_ids"),
                        prompt_attention_mask=sk.get("prompt_attention_mask"),
                        generator_images=sk.get("generator_images"),
                        action_input=sk.get("action_input"),
                        pixel_values=sk.get("pixel_values"),
                        image_grid_thw=sk.get("image_grid_thw"),
                        video_grid_thw=sk.get("video_grid_thw"),
                        pixel_values_videos=sk.get("pixel_values_videos"),
                        visual_memory_pixel_values_videos=sk.get("visual_memory_pixel_values_videos"),
                        visual_memory_video_grid_thw=sk.get("visual_memory_video_grid_thw"),
                        und_ar_mask=sk.get("und_ar_mask"),
                        generator_prompt_only=True,
                        compute_lm_loss=True,
                        return_lm_logits=True,
                    )
                    slogits, slabels = _select_valid_logits(sout, nav_token_ids)
                    tlogits, tlabels = _select_valid_logits(tout, nav_token_ids)
                    if slogits is None or tlogits is None:
                        loss_kl = torch.tensor(0.0, device=accelerator.device)
                    else:
                        if slogits.shape[0] != tlogits.shape[0]:
                            n = min(slogits.shape[0], tlogits.shape[0])
                            slogits = slogits[:n]
                            tlogits = tlogits[:n]
                            slabels = slabels[:n]
                            tlabels = tlabels[:n]
                        if slabels is not None and tlabels is not None and not torch.equal(slabels, tlabels):
                            logger.warning("Teacher/student distill labels differ; continuing with positional KL.")
                        s_logp = F.log_softmax(slogits.float() / temperature, dim=-1)
                        t_prob = F.softmax(tlogits.float() / temperature, dim=-1)
                        loss_kl = F.kl_div(s_logp, t_prob, reduction="batchmean") * (temperature**2)
                    loss_ce = sout.get("loss_lm")
                    if loss_ce is None:
                        loss_ce = torch.tensor(0.0, device=accelerator.device)
                    loss = float(args.ce_weight) * loss_ce + float(args.kl_weight) * loss_kl

                accelerator.backward(loss)
                if not accelerator.sync_gradients:
                    continue
                if training_args.max_grad_norm and training_args.max_grad_norm > 0:
                    accelerator.clip_grad_norm_(student.parameters(), training_args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if (
                    is_main
                    and logging_strategy != "no"
                    and logging_strategy == "steps"
                    and log_steps > 0
                    and global_step % log_steps == 0
                ):
                    logger.info(
                        "step=%s loss=%.4f ce=%.4f kl=%.4f lr=%.6g",
                        global_step,
                        float(loss.detach().item()),
                        float(loss_ce.detach().item()),
                        float(loss_kl.detach().item()),
                        float(scheduler.get_last_lr()[0]),
                    )
                should_save = (
                    save_strategy == "steps"
                    and save_steps > 0
                    and global_step % save_steps == 0
                )
                if should_save:
                    accelerator.wait_for_everyone()
                    _save_checkpoint(
                        accelerator,
                        student,
                        student_processor,
                        action_tokenizer,
                        Path(args.output_dir),
                        global_step,
                        metadata_payload=checkpoint_payload["metadata"],
                        manifest_payload=checkpoint_payload["manifest"],
                        normalization_payload=checkpoint_normalization,
                        action_tokenizer_metadata=action_tokenizer_metadata,
                        parameter_precision=precision.export_precision or precision.parameter_precision,
                        parameter_precision_overrides=(runtime_args.parameter_precision_overrides if precision.export_precision is None else {}),
                    )
                    if is_main:
                        _prune_policy_checkpoints(
                            Path(args.output_dir),
                            int(training_args.save_total_limit or 0),
                        )
                progress.update(1)
        epoch += 1
        if save_strategy == "epoch" and global_step > 0:
            accelerator.wait_for_everyone()
            _save_checkpoint(
                accelerator,
                student,
                student_processor,
                action_tokenizer,
                Path(args.output_dir),
                global_step,
                metadata_payload=checkpoint_payload["metadata"],
                manifest_payload=checkpoint_payload["manifest"],
                normalization_payload=checkpoint_normalization,
                action_tokenizer_metadata=action_tokenizer_metadata,
                parameter_precision=precision.export_precision or precision.parameter_precision,
                parameter_precision_overrides=(runtime_args.parameter_precision_overrides if precision.export_precision is None else {}),
            )
            if is_main:
                _prune_policy_checkpoints(
                    Path(args.output_dir),
                    int(training_args.save_total_limit or 0),
                )
        if is_main and logging_strategy == "epoch" and global_step > 0:
            logger.info("epoch=%s step=%s", epoch + 1, global_step)

    accelerator.wait_for_everyone()
    _save_checkpoint(
        accelerator,
        student,
        student_processor,
        action_tokenizer,
        Path(args.output_dir),
        global_step,
        metadata_payload=checkpoint_payload["metadata"],
        manifest_payload=checkpoint_payload["manifest"],
        normalization_payload=checkpoint_normalization,
        action_tokenizer_metadata=action_tokenizer_metadata,
        parameter_precision=precision.export_precision or precision.parameter_precision,
        parameter_precision_overrides=(runtime_args.parameter_precision_overrides if precision.export_precision is None else {}),
    )
    if is_main:
        logger.info("Distill training completed: %s", args.output_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
