from __future__ import annotations

from itertools import islice
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from enactive.core.checkpoint.loading import find_action_tokenizer_config
from enactive.evaluation.open_loop.dataset_resolution import load_eval_dataset_config
from enactive.evaluation.open_loop.artifacts import DETAILED_METRICS_FILENAME
from enactive.evaluation.open_loop.types import (
    SingleEvalSettings as _SingleEvalSettings,
    WorkerRuntime as _WorkerRuntime,
)
from enactive.evaluation.open_loop.runtime import patch_eval_config_with_checkpoint_normalization
from enactive.runtime.inference.common.checkpoint import configure_state_input_mode, resolve_state_input_mode
from enactive.runtime.inference.navigation.history_bounds import restore_history_action_bounds
from enactive.runtime.inference.common.precision import InferencePrecision
from enactive.runtime.inference.navigation.normalization import NavigationNormalizers, uses_task_normalization
from enactive.runtime.inference.navigation.checkpoint_runtime import (
    resolve_reduce_action_horizon_stats,
    resolve_trajectory_representation,
)
from enactive.runtime.inference.common.model_modes import (
    cognitive_map_enabled,
    geometry_memory_enabled,
    visual_memory_type_from_config,
)
from enactive.modeling.models.common.state_input import resolve_understander_state_prompt_dims
from enactive.core.prompt.config import load_prompt_adapter
from enactive.core.prompt.context_mix import (
    context_mix_requires_future_tokens,
    context_mix_uses_only_none,
)
from enactive.evaluation.open_loop.metrics import (
    DIRECTION_ANGLE_THRESHOLD,
    SUCCESS_DIST_THRESHOLD,
    new_open_loop_metrics,
)

MEMORY_SIZE = 8
MEMORY_STEP = 4
GOAL_STEP = 60

logger = logging.getLogger("enactive_traindata_inference")


def _assert_metadata_in_sync(normalizer, norm_stats: dict | None) -> None:
    """Compare checkpoint bounds with the active source transforms' statistics."""
    if norm_stats is None:
        raise ValueError("Dataset construction did not resolve action normalization statistics")
    for key in ("q01", "q99"):
        expected = torch.as_tensor(norm_stats["action"][key], dtype=torch.float32)
        actual = getattr(normalizer, "action_" + key).detach().cpu().float()
        if actual.shape != expected.shape or not torch.allclose(actual, expected, atol=1e-4, rtol=0):
            raise ValueError(
                f"Checkpoint action {key} does not match the resolved training data transforms; "
                "use the matching checkpoint/data contract or an explicit evaluation dataset override"
            )


def single_load_model(st: _SingleEvalSettings) -> tuple[_WorkerRuntime, str]:
    """阶段 1：模型/processor/action tokenizer/normalizer 加载 + OUTPUT_DIR 推导。

    与 batch 的 _load_worker_model 的区别（保持独立的原因）：支持 CPU 推理、
    processor 视觉内存准备在 to(device) 之前、OUTPUT_DIR 由
    config.json 关键字段自动生成、额外执行 _assert_metadata_in_sync 校验、
    action tokenizer 在此阶段加载（batch 在 dataloader 阶段加载并接线 collator）。
    """
    from enactive.modeling.models.common.registry import load_enactive_model, register_enactive_auto_configs

    register_enactive_auto_configs()
    from transformers import AutoProcessor

    from enactive.runtime.inference.navigation.normalization import MetadataNormalizer
    from enactive.modeling.models.common.action_input import (
        resolve_inject_rel_pose_generator,
        ensure_inject_rel_pose_generator_consistency,
    )
    from enactive.core.config.visual_memory import resolve_visual_history_num_frames
    from enactive.runtime.inference.common.checkpoint import resolve_visual_memory_config

    logger.info(f"Loading Enactive model from {st.model_path}...")

    model = load_enactive_model(st.model_path, torch_dtype="auto")
    precision = InferencePrecision(str(st.torch_dtype).removeprefix("torch."))
    precision.validate_device(torch.device(st.device))
    precision.validate_model(model)
    processor = AutoProcessor.from_pretrained(st.model_path, fix_mistral_regex=True)
    visual_memory_resolution: dict[str, Any] = {}
    visual_memory = resolve_visual_memory_config(
        st.model_path,
        diagnostics=visual_memory_resolution,
    )
    model.set_visual_memory_config(visual_memory)
    state_input_mode = resolve_state_input_mode(st.model_path)
    configure_state_input_mode(model, state_input_mode)
    history_frames = resolve_visual_history_num_frames(visual_memory)
    logger.info("Resolved history frame count=%s from checkpoint", history_frames)
    if hasattr(model, "prepare_understander_processor_for_visual_memory"):
        model.prepare_understander_processor_for_visual_memory(
            processor,
            visual_memory=getattr(model.config, "visual_memory", None),
            num_frames=history_frames,
            logger=logger,
        )
    model = model.to(st.device)
    model.eval()

    prompt_adapter = load_prompt_adapter(st.prompt_path)
    prompt_runtime = prompt_adapter.resolve_runtime(
        st.context_mix_override,
        recipe_name=Path(st.prompt_path).stem,
    )
    context_mix = prompt_runtime.context_mix
    context_mix_mode = prompt_runtime.context_mode
    context_sub_mode = prompt_runtime.context_sub_mode
    generator_prompt_only = prompt_runtime.generator_prompt_only
    infer_generate = prompt_runtime.infer_generate
    inject_rel_pose_generator = resolve_inject_rel_pose_generator(
        default=False, model_config=model.config, prefer_env=False
    )
    if st.inject_rel_pose_generator_override is not None:
        inject_rel_pose_generator = bool(st.inject_rel_pose_generator_override)
    ensure_inject_rel_pose_generator_consistency(
        runtime_enabled=inject_rel_pose_generator,
        model_config=model.config,
        source="eval_runtime",
    )
    logger.info(f"Inference context_mix: {context_mix!r} (from {'env' if st.context_mix_override else 'default'})")
    logger.info(f"Inference generator_prompt_only: {generator_prompt_only}")
    logger.info(f"Inference infer_generate: {infer_generate}")
    logger.info(f"Eval keep_gt_goal_texts: {bool(st.keep_gt_goal_texts)}")
    if st.inject_rel_pose_generator_override is not None:
        logger.info(
            f"Inference inject_rel_pose_generator override applied: {bool(st.inject_rel_pose_generator_override)}"
        )
    logger.info(f"Inference inject_rel_pose_generator: {inject_rel_pose_generator}")
    logger.info("✓ Model loaded successfully")

    tok_cfg_path = find_action_tokenizer_config(st.model_path)
    needs_action_tokenizer = context_mix_requires_future_tokens(context_mix)
    if not needs_action_tokenizer and not (prompt_adapter.uses_action_tokenizer and tok_cfg_path is not None):
        _action_tok = None
        if prompt_adapter.uses_action_tokenizer:
            logger.info(
                "No action tokenizer config found; running context_mix=%r without optional history action tokens",
                context_mix,
            )
    elif tok_cfg_path is not None:
        from enactive.modeling.components.fast_tokenizer import load_action_tokenizer

        _action_tok = load_action_tokenizer(str(tok_cfg_path))
        _num_added = _action_tok.add_tokens_to_tokenizer(processor.tokenizer)
        if _num_added > 0:
            model.understander.resize_token_embeddings(len(processor.tokenizer))
        model.set_action_tokenizer(_action_tok)
        logger.info(
            f"✓ action tokenizer loaded for context_mix inference: {_action_tok.tokenizer_type()} (+{_num_added} tokens)"
        )
    else:
        raise FileNotFoundError(
            f"context_mix={context_mix!r} requires action_tokenizer_config.json, but not found at:\n"
            f"  {os.path.join(st.model_path, 'action_tokenizer_config.json')}\n"
            "This file is saved automatically during training."
        )

    if not infer_generate:
        logger.info(
            "infer_generate=False: Understander will not generate coordinate text; "
            "goal-text metrics may be unavailable in end-to-end mode."
        )

    # trajectory representation 是数据/解码语义，从 checkpoint metadata 读取。
    trajectory_representation = resolve_trajectory_representation(st.model_path)

    # =========================================================================
    # OUTPUT_DIR: 从 config.json 关键字段自动生成，避免手动拼后缀
    # 格式: {dataset}_{checkpoint}_{context_mix_mode}_{traj}_{tf/e2e}_{N}step
    # =========================================================================
    _ds_name = (
        os.path.basename(st.vla_primary_dataset_path.rstrip("/"))
        if st.vla_primary_dataset_path
        else Path(st.metadata_config_path).stem
    )
    _ckpt_name = os.path.basename(st.model_path.rstrip("/"))  # e.g. "checkpoint-10000" or "policy-init-pi"
    _traj_short = trajectory_representation[:3]  # "rel" or "abs"
    _mode_str = "e2e"  # teacher-forcing vs end-to-end
    _tok_type = getattr(model.config, "dit_config", {}).get("fast_tokenizer_type", None)
    _tok_tag = f"_{_tok_type}" if _tok_type else ""
    _eval_dir_name = (
        f"{_ds_name}_{_ckpt_name}_{context_mix_mode}_{_traj_short}_{_mode_str}_{st.num_inference_steps}step{_tok_tag}"
    )
    output_dir = st.eval_output_base if st.output_is_exact else os.path.join(st.eval_output_base, _eval_dir_name)
    os.makedirs(output_dir, exist_ok=True)
    logger.info(f"Output directory: {output_dir}")

    # 加载 Normalizer
    # eval 时统一使用 metadata.json 中的 stats，不读取 checkpoint config 中的冗余 norm_stats。
    logger.info(
        f"Loading normalizer from {st.metadata_path} (trajectory_representation={trajectory_representation})..."
    )
    if st.normalization_path or uses_task_normalization(st.model_path):
        normalizer = NavigationNormalizers(
            st.model_path,
            normalization_path=st.normalization_path,
            normalization_task=st.normalization_task,
        )
        model.set_action_normalization(normalizer.table.to_dict())
        history_action_min = history_action_max = None
    else:
        if st.normalization_task:
            raise ValueError(
                "normalization_task requires checkpoint task normalization or an explicit normalization_path"
            )
        normalizer = MetadataNormalizer(
            st.metadata_path,
            device=st.device,
            dtype=torch.float32,
            trajectory_representation=trajectory_representation,
            reduce_action_horizon_stats=resolve_reduce_action_horizon_stats(
                st.model_path,
            ),
        )

        logger.info("✓ Normalizer loaded successfully")

        history_action_min, history_action_max = restore_history_action_bounds(
            model,
            normalizer,
            action_dim=st.action_dim,
            logger=logger,
        )

    rt = _WorkerRuntime(
        device=st.device,
        logger=logger,
        model=model,
        processor=processor,
        normalizer=normalizer,
        trajectory_representation=trajectory_representation,
        state_input_mode=state_input_mode,
        prompt_adapter=prompt_adapter,
        runtime_context_mix=context_mix,
        context_sub_mode=context_sub_mode,
        generator_prompt_only=generator_prompt_only,
        infer_generate=infer_generate,
        inject_rel_pose_generator=inject_rel_pose_generator,
        resolved_understander_memory_size=history_frames,
        history_action_min=history_action_min,
        history_action_max=history_action_max,
        visual_memory_history_resolution=visual_memory_resolution,
    )
    return rt, output_dir


def _single_build_dataloader(st: _SingleEvalSettings, rt: _WorkerRuntime):
    """阶段 2：dataset + collator + dataloader 构建。

    与 batch 的 _build_worker_dataloader 的区别：batch_size=1、走
    build_vla_dataloaders、action tokenizer 已在模型加载阶段就位（此处仅接线 collator）。
    """
    from enactive.data.vla import (
        build_vla_data,
        load_vla_transform_metadata,
        resolve_action_horizon_from_config,
    )
    from enactive.data.common.dataloaders import build_vla_dataloaders
    from enactive.evaluation.open_loop.collator import OpenLoopCollator
    from enactive.training.sft.model_wiring import resolve_vqa_action_input_shape

    model = rt.model
    logger.info("Preparing VLA Dataset...")

    metadata = (
        None if isinstance(rt.normalizer, NavigationNormalizers) else load_vla_transform_metadata(st.metadata_path)
    )

    eval_data_args = SimpleNamespace(
        visual_memory_config=dict(getattr(model.config, "visual_memory", {}) or {}),
        memory_size=MEMORY_SIZE,
        understander_memory_size=rt.resolved_understander_memory_size,
        memory_step=MEMORY_STEP,
        goal_step=GOAL_STEP,
        group_by_vla_length=False,
    )
    eval_training_args = SimpleNamespace(
        eval_strategy="no",
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        world_size=1,
        process_index=0,
        seed=st.seed,
        dataloader_num_workers=st.num_workers,
        dataloader_pin_memory=st.device.startswith("cuda"),
    )
    raw_config = load_eval_dataset_config(
        st.metadata_config_path,
        repo_root=st.repo_root,
        dataset_path=st.eval_dataset_path,
        dataset_config=st.eval_data_config,
        dataset_backend=st.dataset_backend,
    )
    config_data, _ = patch_eval_config_with_checkpoint_normalization(
        raw_config,
        st.model_path,
        normalization_path=st.normalization_path,
        normalization_task=st.normalization_task,
    )
    vla_build = build_vla_data(
        config_path=st.metadata_config_path,
        config_data=config_data,
        requested_backend=st.dataset_backend,
        data_args=eval_data_args,
        training_args=eval_training_args,
        traj_repr=rt.trajectory_representation,
        resolved_inject_rel_pose_generator=bool(rt.inject_rel_pose_generator),
        emit_discrete_action_target=bool(
            (getattr(rt.model.config, "discrete_action_classifier", None) or {}).get("enabled")
        ),
        world_size=1,
        rank=0,
        is_main_process=True,
        transform_metadata=metadata,
        eval_mode=True,
        inspect_sample=False,
    )
    from enactive.data.vla import dataset_config_requires_post_transform_stats_sync

    if (
        not isinstance(rt.normalizer, NavigationNormalizers)
        and not st.eval_dataset_path
        and dataset_config_requires_post_transform_stats_sync(raw_config)
    ):
        _assert_metadata_in_sync(rt.normalizer, vla_build.norm_stats)
    vla_dataset = vla_build.train_dataset
    logger.info(f"✓ VLA Dataset loaded: data_kind={vla_build.data_kind}, samples={len(vla_dataset)}")

    # 创建 Collator
    vla_collator = OpenLoopCollator(
        rt.processor,
        defer_to_model_device=True,
        target_dtype=st.torch_dtype,
        include_goal_text_labels=bool(st.keep_gt_goal_texts and rt.prompt_adapter.allow_goal_text_labels),
        prompt_path=st.prompt_path,
        enable_prompt_only_branch_training=bool(
            rt.generator_prompt_only
            and not context_mix_uses_only_none(rt.runtime_context_mix)
            and rt.prompt_adapter.allow_prompt_only_branch_training
        ),
        context_mix=rt.prompt_adapter.select_context_mix(rt.runtime_context_mix),
        enable_summary=st.enable_summary,
        state_input_mode=rt.state_input_mode,
        understander_state_prompt_dims=resolve_understander_state_prompt_dims(model),
        current_image_only_when_video_mode=(
            visual_memory_type_from_config(getattr(model, "config", None)) == "video_vit"
            and getattr(model.config, "visual_memory", {}).get("output_mode", "current_only") == "current_only"
        ),
        enable_geometry_memory=geometry_memory_enabled(getattr(model, "config", None)),
        enable_cognitive_map=cognitive_map_enabled(getattr(model, "config", None)),
        vqa_action_input_shape=(
            resolve_vqa_action_input_shape(model, action_horizon=resolve_action_horizon_from_config(config_data))
            if vla_build.data_kind in {"mixed", "vqa"} else None
        ),
    )

    if isinstance(rt.normalizer, NavigationNormalizers):
        vla_collator.set_navigation_normalization(rt.normalizer.table.to_dict())

    # context_mix: wire action tokenizer + norm stats to collator
    action_tokenizer = model.get_action_tokenizer() if hasattr(model, "get_action_tokenizer") else None
    if action_tokenizer is not None:
        vla_collator.set_action_tokenizer(action_tokenizer)
        if not isinstance(rt.normalizer, NavigationNormalizers):
            vla_collator.set_action_norm_stats(
                action_min=rt.history_action_min,
                action_max=rt.history_action_max,
            )
        logger.info("✓ action tokenizer + norm stats wired to collator for hist encoding")

    vla_dataloader, _ = build_vla_dataloaders(
        vla_build=vla_build,
        vla_collator=vla_collator,
        training_args=eval_training_args,
        train_drop_last=False,
    )

    logger.info("✓ DataLoader created")
    rt.data_collator = vla_collator
    return vla_dataloader


def _single_select_test_loader(st: _SingleEvalSettings, vla_dataloader) -> tuple[list, Any]:
    """阶段 3：测试索引生成（streaming / 显式 indices / 随机采样）+ 子集 DataLoader。"""
    from torch.utils.data import DataLoader, Subset
    from enactive.data.common.dataloaders import is_streaming_vla_dataset

    # 1. 获取原始数据集
    original_dataset = vla_dataloader.dataset
    total_len = len(original_dataset)
    is_streaming_dataset = is_streaming_vla_dataset(original_dataset)

    # 2. 生成/解析测试索引。单进程和 batch 必须共享同一套边界与 seed 合同。
    from enactive.evaluation.open_loop.config import select_eval_sample_indices

    indices = select_eval_sample_indices(
        total_len=total_len,
        num_samples=st.num_test_samples,
        seed=st.seed,
        sample_indices=(tuple(st.sample_indices) if st.sample_indices is not None else None),
        streaming_dataset=is_streaming_dataset,
    )

    logger.info("Selected sample indices: %s (seed=%s)", indices, st.seed)

    # 3. 创建子数据集和 Loader
    if not indices:
        return indices, ()
    if is_streaming_dataset:
        select_ordered = getattr(original_dataset, "ordered_eval_subset", None)
        if not callable(select_ordered):
            return indices, islice(vla_dataloader, len(indices))
        test_subset = select_ordered(indices)
    else:
        test_subset = Subset(original_dataset, indices)
    test_loader = DataLoader(
        test_subset,
        batch_size=1,
        shuffle=False,
        num_workers=st.num_workers,
        collate_fn=vla_dataloader.collate_fn,
        pin_memory=st.device.startswith("cuda"),
    )
    return indices, test_loader


def _single_init_metrics(
    st: _SingleEvalSettings,
    rt: _WorkerRuntime,
    output_dir: str,
    *,
    sample_count: int | None = None,
) -> tuple[str, dict, dict, bool]:
    """阶段 4：详细指标日志头 + 指标容器初始化（文本指标按 infer_generate 条件加入）。"""
    metrics_log_path = os.path.join(output_dir, DETAILED_METRICS_FILENAME)
    with open(metrics_log_path, "w", encoding="utf-8") as f:
        f.write("Inference Detailed Metrics Log\n")
        f.write(f"Checkpoint: {st.model_path}\n")
        f.write(f"Dataset config: {st.metadata_config_path}\n")
        if st.eval_dataset_path:
            f.write(f"Dataset override: {st.eval_dataset_path}\n")
        f.write(f"Seed: {st.seed}\n")
        f.write(f"Total Samples: {sample_count if sample_count is not None else st.num_test_samples}\n")
        f.write(
            f"Visual memory history resolution: {json.dumps(rt.visual_memory_history_resolution, sort_keys=True)}\n"
        )
        f.write("Parameters:\n")
        f.write(f"  - Goal Distance Threshold: {SUCCESS_DIST_THRESHOLD} m\n")
        f.write(f"  - Direction Similarity Angle: {DIRECTION_ANGLE_THRESHOLD} degrees\n")
        f.write(f"{'=' * 60}\n\n")

    has_text_metrics = bool(rt.infer_generate)
    all_metrics_stats = new_open_loop_metrics(enable_text_metrics=has_text_metrics)

    # Summary quality metrics (when ENABLE_SUMMARY and GT summary available)
    summary_stats = {
        "f1": [],
        "exact_match": [],
        "generated_count": 0,  # successfully generated <summary> tag
        "gt_count": 0,  # samples with non-empty GT summary
        "gen_texts": [],  # (sample_idx, generated, gt) tuples for logging
    }
    return metrics_log_path, all_metrics_stats, summary_stats, has_text_metrics


_single_load_model = single_load_model
