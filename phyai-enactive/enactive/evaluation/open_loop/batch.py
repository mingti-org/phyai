from __future__ import annotations

from itertools import islice
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, Mapping

import numpy as np
import torch
from torch.utils.data import IterableDataset

from enactive.core.checkpoint.loading import find_action_tokenizer_config
from enactive.core.common.image_processing import image_to_chw_uint8
from enactive.runtime.inference.common.policy_execution import extract_action_pred_full, run_policy_inference
from enactive.evaluation.open_loop.input_building import build_default_prompts
from enactive.evaluation.open_loop.metrics import (
    compute_open_loop_sample_metrics,
    record_open_loop_sample_metrics,
)
from enactive.evaluation.open_loop.metrics_plot import (
    _plot_batch_sample,
    record_discrete_action_metric,
)
from enactive.runtime.inference.navigation.summary_generation import extract_summary_text
from enactive.evaluation.open_loop.types import BatchInference, BatchSamples, WorkerRuntime
from enactive.evaluation.open_loop.runtime import select_eval_normalizer
from enactive.runtime.inference.common.checkpoint import configure_state_input_mode, resolve_state_input_mode
from enactive.runtime.inference.navigation.history_bounds import restore_history_action_bounds
from enactive.runtime.inference.navigation.normalization import NavigationNormalizers, uses_task_normalization
from enactive.runtime.inference.navigation.checkpoint_runtime import (
    resolve_reduce_action_horizon_stats,
    resolve_trajectory_representation,
)
from enactive.runtime.inference.common.image_utils import to_pil_safe
from enactive.runtime.inference.common.precision import InferencePrecision
from enactive.runtime.inference.common.model_modes import (
    cognitive_map_enabled,
    geometry_memory_enabled,
    resolve_visual_memory_modes,
    visual_memory_type_from_config,
)
from enactive.modeling.models.common.state_input import (
    resolve_understander_state_prompt_dims,
)
from enactive.core.prompt.config import load_prompt_adapter, load_prompt_module
from enactive.core.prompt.context_mix import (
    context_mix_requires_future_tokens,
    context_mix_uses_only_none,
)


class _StreamingEvalSelection(IterableDataset):
    """Project one rank's global sample positions from the evaluation stream."""

    def __init__(self, dataset: Iterable, positions: range) -> None:
        self.dataset = dataset
        self.positions = positions

    def __iter__(self):
        if not self.positions:
            return iter(())
        return islice(self.dataset, self.positions.start, self.positions.stop, self.positions.step)

    def __len__(self) -> int:
        return len(self.positions)


def _keep_stream_sample(sample):
    return sample


def load_batch_worker_model(
    cfg: dict,
    device: str,
    logger,
    *,
    torch_dtype: torch.dtype,
    action_dim: int,
) -> WorkerRuntime:
    """Load model, processor, normalizer, context mix, and history action bounds for one batch worker."""
    from enactive.modeling.models.common.registry import load_enactive_model, register_enactive_auto_configs

    register_enactive_auto_configs()
    from transformers import AutoProcessor

    from enactive.runtime.inference.navigation.normalization import MetadataNormalizer
    from enactive.modeling.models.common.action_input import (
        ensure_inject_rel_pose_generator_consistency,
        resolve_inject_rel_pose_generator,
    )
    from enactive.core.config.visual_memory import resolve_visual_history_num_frames
    from enactive.runtime.inference.common.checkpoint import resolve_visual_memory_config

    logger.info("Loading model on %s...", device)
    model = load_enactive_model(cfg["model_path"], torch_dtype="auto")
    precision = InferencePrecision(str(torch_dtype).removeprefix("torch."))
    precision.validate_device(torch.device(device))
    precision.validate_model(model)
    processor = AutoProcessor.from_pretrained(cfg["model_path"], fix_mistral_regex=True)
    visual_memory_resolution: dict[str, Any] = {}
    visual_memory = resolve_visual_memory_config(
        cfg["model_path"],
        diagnostics=visual_memory_resolution,
    )
    model.set_visual_memory_config(visual_memory)
    state_input_mode = resolve_state_input_mode(cfg["model_path"])
    configure_state_input_mode(model, state_input_mode)
    prompt_adapter = load_prompt_adapter(cfg["prompt_path"])
    model = model.to(device)
    model.eval()

    prompt_runtime = prompt_adapter.resolve_runtime(
        cfg["context_mix_override"],
        recipe_name=Path(cfg["prompt_path"]).stem,
    )

    inject_rel_pose_generator = resolve_inject_rel_pose_generator(
        default=False, model_config=model.config, prefer_env=False
    )
    if cfg["inject_rel_pose_generator_override"] is not None:
        inject_rel_pose_generator = bool(cfg["inject_rel_pose_generator_override"])
    ensure_inject_rel_pose_generator_consistency(
        runtime_enabled=inject_rel_pose_generator,
        model_config=model.config,
        source="eval_runtime",
    )
    logger.info(
        "context_mix=%r, generator_prompt_only=%s, infer_generate=%s, inject_rel_pose_generator=%s, "
        "state_input_mode=%s",
        prompt_runtime.context_mix,
        prompt_runtime.generator_prompt_only,
        prompt_runtime.infer_generate,
        inject_rel_pose_generator,
        state_input_mode,
    )

    resolved_understander_memory_size = resolve_visual_history_num_frames(visual_memory)
    logger.info("Resolved history frame count=%s from checkpoint", resolved_understander_memory_size)

    if hasattr(model, "prepare_understander_processor_for_visual_memory"):
        model.prepare_understander_processor_for_visual_memory(
            processor,
            visual_memory=getattr(model.config, "visual_memory", None),
            num_frames=resolved_understander_memory_size,
            logger=logger,
        )

    trajectory_representation = resolve_trajectory_representation(cfg["model_path"])
    if cfg.get("normalization_path") or uses_task_normalization(cfg["model_path"]):
        normalizer = NavigationNormalizers(
            cfg["model_path"],
            normalization_path=cfg.get("normalization_path"),
            normalization_task=cfg.get("normalization_task"),
        )
        model.set_action_normalization(normalizer.table.to_dict())
        history_action_min = history_action_max = None
    else:
        if cfg.get("normalization_task"):
            raise ValueError(
                "normalization_task requires checkpoint task normalization or an explicit normalization_path"
            )
        normalizer = MetadataNormalizer(
            cfg["metadata_path"],
            device=device,
            dtype=torch.float32,
            trajectory_representation=trajectory_representation,
            reduce_action_horizon_stats=resolve_reduce_action_horizon_stats(
                cfg["model_path"],
            ),
        )
        history_action_min, history_action_max = restore_history_action_bounds(
            model,
            normalizer,
            action_dim=action_dim,
            logger=logger,
        )

    return WorkerRuntime(
        device=device,
        logger=logger,
        model=model,
        processor=processor,
        normalizer=normalizer,
        trajectory_representation=trajectory_representation,
        state_input_mode=state_input_mode,
        prompt_adapter=prompt_adapter,
        runtime_context_mix=prompt_runtime.context_mix,
        context_sub_mode=prompt_runtime.context_sub_mode,
        generator_prompt_only=prompt_runtime.generator_prompt_only,
        infer_generate=prompt_runtime.infer_generate,
        inject_rel_pose_generator=inject_rel_pose_generator,
        resolved_understander_memory_size=resolved_understander_memory_size,
        history_action_min=history_action_min,
        history_action_max=history_action_max,
        visual_memory_history_resolution=visual_memory_resolution,
    )


def build_batch_worker_dataloader(
    cfg: dict,
    rt: WorkerRuntime,
    rank: int,
    world_size: int,
    my_indices: list,
    *,
    torch_dtype: torch.dtype,
    memory_size: int,
    memory_step: int,
    goal_step: int,
):
    """Build dataset, collator, dataloader, and prompt module for a batch worker."""
    from torch.utils.data import DataLoader, Subset

    from enactive.data.vla import (
        build_vla_data,
        load_vla_transform_metadata,
        resolve_action_horizon_from_config,
    )
    from enactive.data.common.dataloaders import is_streaming_vla_dataset
    from enactive.evaluation.open_loop.collator import OpenLoopCollator
    from enactive.modeling.components.fast_tokenizer import load_action_tokenizer
    from enactive.training.sft.model_wiring import resolve_vqa_action_input_shape

    logger = rt.logger
    model = rt.model
    processor = rt.processor
    batch_size = cfg["batch_size_per_gpu"]
    num_workers = int(cfg.get("dataloader_num_workers", 0))

    metadata = (
        None if isinstance(rt.normalizer, NavigationNormalizers) else load_vla_transform_metadata(cfg["metadata_path"])
    )

    sampling_batch_size = 1 if cfg.get("streaming_dataset", False) else batch_size
    eval_data_args = SimpleNamespace(
        visual_memory_config=dict(getattr(model.config, "visual_memory", {}) or {}),
        memory_size=memory_size,
        understander_memory_size=rt.resolved_understander_memory_size,
        memory_step=memory_step,
        goal_step=goal_step,
        group_by_vla_length=False,
    )
    eval_training_args = SimpleNamespace(
        eval_strategy="no",
        per_device_train_batch_size=sampling_batch_size,
        per_device_eval_batch_size=batch_size,
        world_size=1,
        process_index=0,
        seed=cfg["seed"],
        dataloader_num_workers=num_workers,
        dataloader_pin_memory=True,
    )
    config_data = cfg["resolved_dataset_config"]
    vla_build = build_vla_data(
        config_path=cfg["metadata_config_path"],
        config_data=config_data,
        requested_backend=cfg["dataset_backend"],
        data_args=eval_data_args,
        training_args=eval_training_args,
        traj_repr=rt.trajectory_representation,
        resolved_inject_rel_pose_generator=bool(rt.inject_rel_pose_generator),
        emit_discrete_action_target=bool(
            (getattr(rt.model.config, "discrete_action_classifier", None) or {}).get("enabled")
        ),
        world_size=1,
        rank=0,
        is_main_process=(rank == 0),
        transform_metadata=metadata,
        eval_mode=True,
        inspect_sample=False,
    )
    vla_dataset = vla_build.train_dataset
    streaming_dataset = is_streaming_vla_dataset(vla_dataset)

    vla_collator = OpenLoopCollator(
        processor,
        defer_to_model_device=True,
        target_dtype=torch_dtype,
        include_goal_text_labels=bool(cfg["keep_gt_goal_texts"] and rt.prompt_adapter.allow_goal_text_labels),
        prompt_path=cfg["prompt_path"],
        enable_prompt_only_branch_training=bool(
            rt.generator_prompt_only
            and not context_mix_uses_only_none(rt.runtime_context_mix)
            and rt.prompt_adapter.allow_prompt_only_branch_training
        ),
        context_mix=rt.prompt_adapter.select_context_mix(rt.runtime_context_mix),
        enable_summary=bool(cfg.get("enable_summary", False)),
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

    tok_cfg_path = find_action_tokenizer_config(cfg["model_path"])
    needs_action_tokenizer = context_mix_requires_future_tokens(rt.runtime_context_mix)
    if not needs_action_tokenizer and not (rt.prompt_adapter.uses_action_tokenizer and tok_cfg_path is not None):
        action_tokenizer = None
        if rt.prompt_adapter.uses_action_tokenizer:
            logger.info(
                "No action tokenizer config found; running context_mix=%r without optional history action tokens",
                rt.runtime_context_mix,
            )
    elif tok_cfg_path is not None:
        action_tokenizer = load_action_tokenizer(str(tok_cfg_path))
        num_added = action_tokenizer.add_tokens_to_tokenizer(processor.tokenizer)
        if num_added > 0:
            model.understander.resize_token_embeddings(len(processor.tokenizer))
        vla_collator.set_action_tokenizer(action_tokenizer)
        model.set_action_tokenizer(action_tokenizer)
        if not isinstance(rt.normalizer, NavigationNormalizers):
            vla_collator.set_action_norm_stats(
                action_min=rt.history_action_min,
                action_max=rt.history_action_max,
            )
        logger.info("✓ Loaded action tokenizer from %s (%s new tokens)", tok_cfg_path, num_added)
    else:
        raise FileNotFoundError(
            f"context_mix={rt.runtime_context_mix!r} requires action_tokenizer_config.json, "
            f"but not found under {cfg['model_path']}"
        )

    select_ordered = getattr(vla_dataset, "ordered_eval_subset", None)
    if not streaming_dataset:
        test_subset = Subset(vla_dataset, my_indices)
    elif callable(select_ordered):
        test_subset = select_ordered(my_indices)
        if not my_indices:
            num_workers = 0
    else:
        stream = vla_dataset
        if num_workers > 1 and my_indices:
            stream = DataLoader(
                vla_dataset, batch_size=None, num_workers=num_workers, collate_fn=_keep_stream_sample, prefetch_factor=4,
            )
        if num_workers > 1 or not my_indices:
            num_workers = 0
        positions = range(my_indices[0], my_indices[-1] + 1, world_size) if my_indices else range(0)
        test_subset = _StreamingEvalSelection(stream, positions)
    dataloader_kwargs = dict(
        dataset=test_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=vla_collator.for_worker(),
        pin_memory=True,
    )
    if num_workers > 0:
        dataloader_kwargs["prefetch_factor"] = 4
    test_loader = DataLoader(**dataloader_kwargs)
    rt.data_collator = vla_collator

    return test_loader, load_prompt_module(cfg["prompt_path"])


def prepare_batch_samples(batch: Mapping, actual_bs: int, cur_batch_size: int) -> BatchSamples:
    """Prepare per-sample PIL images and text metadata for one batch."""
    understander_imgs = batch["understander_images"]
    generator_imgs = batch["generator_images"]
    num_understander_frames = understander_imgs.shape[1]

    all_pil_videos = []
    processor_frames = []
    all_pil_generator = []
    all_instructions = []
    all_gt_goal_strs = []

    for b in range(actual_bs):
        frames = [
            image_to_chw_uint8(understander_imgs[b, f], device=understander_imgs.device)
            for f in range(num_understander_frames)
        ]
        processor_frames.append([frame.permute(1, 2, 0) for frame in frames])
        all_pil_videos.append([to_pil_safe(frame) for frame in frames])
        all_pil_generator.append([to_pil_safe(generator_imgs[b, f]) for f in range(generator_imgs.shape[1])])

        instr_list = batch.get("instruction", [""] * cur_batch_size)
        all_instructions.append(instr_list[b] if isinstance(instr_list, (list, tuple)) else instr_list)

        goal_texts = batch.get("goal_texts")
        gt_goal = None
        if isinstance(goal_texts, (list, tuple)) and len(goal_texts) > b:
            gt_goal = str(goal_texts[b]) if goal_texts[b] is not None else None
        elif goal_texts is not None and not isinstance(goal_texts, (list, tuple)):
            gt_goal = str(goal_texts)
        if gt_goal is not None and gt_goal.strip() == "":
            gt_goal = None
        all_gt_goal_strs.append(gt_goal)

    return BatchSamples(
        pil_videos=all_pil_videos,
        pil_generator=all_pil_generator,
        instructions=all_instructions,
        gt_goal_strs=all_gt_goal_strs,
        eval_user_texts=[],
        processor_frames=processor_frames,
    )


def build_batch_prompts(
    rt: WorkerRuntime,
    cfg: dict,
    prompt_mod: Any,
    batch: Mapping,
    samples: BatchSamples,
    actual_bs: int,
    num_understander_frames: int,
) -> tuple[dict, dict, Any]:
    visual_modes = resolve_visual_memory_modes(
        getattr(rt.model, "config", None),
        num_understander_frames=num_understander_frames,
    )
    states = [batch["action_input"]["state"][b, -1] for b in range(actual_bs)]
    return rt.prompt_adapter.build_inference_inputs(
        default_builder=lambda: build_default_prompts(
            rt,
            prompt_mod,
            batch,
            samples,
            actual_bs,
            num_understander_frames,
        ),
        processor=rt.processor,
        instructions=samples.instructions[:actual_bs],
        batch_images=(samples.processor_frames if samples.processor_frames is not None else samples.pil_videos)[
            :actual_bs
        ],
        states=states,
        device=rt.device,
        visual_modes=visual_modes,
        eval_user_texts=samples.eval_user_texts,
        sub_mode=rt.context_sub_mode,
    )


def run_batch_inference(
    rt: WorkerRuntime,
    cfg: dict,
    prompt_mod: Any,
    batch: Mapping,
    samples: BatchSamples,
    vlm_inputs: dict,
    visual_memory_inputs: dict,
    visual_modes: Any,
    actual_bs: int,
    *,
    num_inference_steps: int,
    action_dim: int,
) -> BatchInference:
    """Run one batched model inference call."""
    from transformers import BatchFeature

    device = rt.device

    b_generator = batch["generator_images"][:actual_bs].to(device)
    world_state = batch.get("world_state_m", {})
    model_understander_state, model_generator_state = (
        state[:actual_bs].to(device) if isinstance(state, torch.Tensor) else state
        for state in (world_state.get("understander_state"), world_state.get("generator_state"))
    )
    reference_world_state = batch.get("eval_world_state_m", world_state)
    b_understander_state, b_generator_state = (
        state[:actual_bs] if isinstance(state, torch.Tensor) else state
        for state in (reference_world_state.get("understander_state"), reference_world_state.get("generator_state"))
    )

    action_input_raw = batch.get("action_input")
    action_input_device = {}
    for key, value in action_input_raw.items():
        if isinstance(value, torch.Tensor):
            action_input_device[key] = value[:actual_bs].to(device)
        elif isinstance(value, (list, tuple)):
            action_input_device[key] = value[:actual_bs]
        else:
            action_input_device[key] = value
    action_input = BatchFeature(action_input_device)
    action_targets = batch.get("eval_action_targets")
    if action_targets is not None:
        action_targets = action_targets[:actual_bs]
    normalizer = select_eval_normalizer(rt.normalizer, action_input, device=device, action_targets=action_targets)

    action_reference = batch.get("eval_action_reference")
    gt_action_normalized = action_reference[:actual_bs].to(device) if action_reference is not None else None
    past_actions_t = action_input.get("past_actions")

    result = run_policy_inference(
        rt,
        cfg,
        prompt_mod,
        batch,
        vlm_inputs,
        visual_memory_inputs,
        visual_modes,
        generator_images=b_generator,
        action_input=action_input,
        generator_state=model_generator_state,
        understander_state=model_understander_state,
        batch_size=actual_bs,
        num_inference_steps=num_inference_steps,
        action_dim=action_dim,
        normalizer=normalizer,
    )
    action_pred_full = extract_action_pred_full(result)
    raw_texts = result.get("raw_texts", [result.get("raw_text", "")] * actual_bs)
    predicted_goals = [str(text) if text is not None and str(text).strip() else None for text in raw_texts]

    return BatchInference(
        action_pred_full=action_pred_full,
        predicted_goals=predicted_goals,
        result=result,
        action_input=action_input,
        gt_action_normalized=gt_action_normalized,
        past_actions_t=past_actions_t,
        b_generator_state=b_generator_state,
        b_understander_state=b_understander_state,
        normalizer=normalizer,
        action_targets=action_targets,
    )


def denormalize_batch_outputs(rt: WorkerRuntime, inf: BatchInference, *, action_dim: int) -> dict:
    """Denormalize batch outputs and convert discrete action tensors to numpy."""
    normalizer = inf.normalizer if inf.normalizer is not None else rt.normalizer
    pred_denorm_np = gt_denorm_np = None

    if inf.gt_action_normalized is not None and (inf.action_targets is None or any(inf.action_targets)):
        action_pred_4d = inf.action_pred_full[..., :action_dim].float()
        gt_action_4d = inf.gt_action_normalized[..., :action_dim]
        pred_denorm_np = normalizer.denormalize_action_pred(action_pred_4d).cpu().float().numpy()
        gt_denorm_np = normalizer.denormalize_action_pred(gt_action_4d).cpu().float().numpy()

    discrete_action_pred_np = None
    discrete_pred = inf.result.get("discrete_action_pred") if inf.result is not None else None
    if discrete_pred is not None:
        try:
            discrete_action_pred_np = discrete_pred.detach().long().cpu().numpy().reshape(-1)
        except Exception:
            discrete_action_pred_np = np.asarray(discrete_pred, dtype=np.int64).reshape(-1)
    discrete_action_gt_np = None
    discrete_target = inf.action_input.get("discrete_action_target")
    if discrete_target is not None:
        try:
            discrete_action_gt_np = discrete_target.detach().long().cpu().numpy().reshape(-1)
        except Exception:
            discrete_action_gt_np = np.asarray(discrete_target, dtype=np.int64).reshape(-1)

    return {
        "pred_denorm_np": pred_denorm_np,
        "gt_denorm_np": gt_denorm_np,
        "discrete_action_pred_np": discrete_action_pred_np,
        "discrete_action_gt_np": discrete_action_gt_np,
    }


def _accumulate_batch_metrics(
    rt: WorkerRuntime,
    cfg: dict,
    output_dir: str,
    save_plots: bool,
    batch_real_indices: list,
    samples: BatchSamples,
    inf: BatchInference,
    denorm: dict,
    all_metrics_stats: dict,
    sample_logs: list,
) -> None:
    """Phase 5b: 逐样本指标计算 + 日志条目 +（可选）绘图。"""
    if denorm["gt_denorm_np"] is None:
        return

    understander_states, generator_states = None, None
    if rt.infer_generate:
        understander_states, generator_states = (
            state.detach().to(device="cpu", dtype=torch.float64).numpy()
            if isinstance(state, torch.Tensor) and state.ndim == 2 else None
            for state in (inf.b_understander_state, inf.b_generator_state)
        )

    for sample_offset, real_idx in enumerate(batch_real_indices):
        if inf.action_targets is not None and not inf.action_targets[sample_offset]:
            continue

        predicted_understander_goal = (
            inf.predicted_goals[sample_offset] if sample_offset < len(inf.predicted_goals) else None
        )
        gt_goal_str = samples.gt_goal_strs[sample_offset]
        instruction = samples.instructions[sample_offset]
        gt_summary = (extract_summary_text(gt_goal_str) or "") if cfg.get("enable_summary", False) else ""
        generated_summary = (
            (extract_summary_text(predicted_understander_goal) or "") if cfg.get("enable_summary", False) else ""
        )

        log_entry, pred_abs_path, gt_abs_path = _compute_sample_metrics(
            rt,
            all_metrics_stats,
            denorm,
            sample_offset,
            real_idx=real_idx,
            instruction=instruction,
            predicted_understander_goal=predicted_understander_goal,
            gt_goal_str=gt_goal_str,
            gt_summary=gt_summary,
            generated_summary=generated_summary,
            understander_state=understander_states[sample_offset] if understander_states is not None else None,
            generator_state=generator_states[sample_offset] if generator_states is not None else None,
        )
        sample_logs.append(log_entry)

        # ---- 可选绘图 ----
        if save_plots:
            _plot_batch_sample(
                rt,
                cfg,
                output_dir,
                sample_offset,
                real_idx,
                samples,
                inf,
                pred_abs_path=pred_abs_path,
                gt_abs_path=gt_abs_path,
                predicted_understander_goal=predicted_understander_goal,
                gt_goal_str=gt_goal_str,
                instruction=instruction,
                gt_summary=gt_summary,
                generated_summary=generated_summary,
            )


def _compute_sample_metrics(
    rt: WorkerRuntime,
    all_metrics_stats: dict,
    denorm: dict,
    sample_offset: int,
    *,
    real_idx: int,
    instruction: str,
    predicted_understander_goal: str | None,
    gt_goal_str: str | None,
    gt_summary: str,
    generated_summary: str,
    understander_state: np.ndarray | None = None,
    generator_state: np.ndarray | None = None,
) -> tuple[dict, np.ndarray, np.ndarray]:
    """Adapt one batch item to the canonical open-loop metric contract."""
    pred_traj_np = denorm["pred_denorm_np"][sample_offset]
    gt_traj_np = denorm["gt_denorm_np"][sample_offset]
    discrete_action_pred_np = denorm["discrete_action_pred_np"]
    discrete_action_gt_np = denorm["discrete_action_gt_np"]

    if (
        discrete_action_pred_np is not None
        and discrete_action_gt_np is not None
        and sample_offset < len(discrete_action_pred_np)
        and sample_offset < len(discrete_action_gt_np)
    ):
        pred_action = int(discrete_action_pred_np[sample_offset])
        gt_action = int(discrete_action_gt_np[sample_offset])
        record_discrete_action_metric(all_metrics_stats, pred_action, gt_action)

    metrics = compute_open_loop_sample_metrics(
        pred_traj=pred_traj_np,
        gt_traj=gt_traj_np,
        trajectory_representation=rt.trajectory_representation,
        predicted_goal_text=predicted_understander_goal,
        gt_goal_text=gt_goal_str,
        instruction=instruction,
        sample_id=real_idx,
        enable_text_metrics=rt.infer_generate,
        understander_state=understander_state,
        generator_state=generator_state,
    )
    record_open_loop_sample_metrics(all_metrics_stats, metrics, enable_text_metrics=rt.infer_generate)

    log_entry = {
        "real_idx": real_idx,
        "instruction": instruction,
        "predicted_understander_goal": predicted_understander_goal,
        "gt_goal_str": gt_goal_str,
        "goal_reference_valid": metrics.gt_goal_pt is not None,
        "goal_dist_error": metrics.goal_dist_error,
        "goal_angle_diff": metrics.goal_angle_diff,
        "ade_score": metrics.ade_score,
        "fde_score": metrics.fde_score,
        "ade_half_score": metrics.ade_half_score,
        "fde_half_score": metrics.fde_half_score,
        "midpoint_step": metrics.midpoint_step,
        "horizon": int(len(metrics.displacement_errors)),
        "length_ratio": metrics.length_ratio,
        "pred_length": metrics.pred_length,
        "gt_length": metrics.gt_length,
        "dist_pred_to_goal": metrics.dist_pred_to_goal,
        "dist_teacher_to_goal": metrics.dist_teacher_to_goal,
        "is_goal_success": metrics.is_goal_success,
        "is_dir_success": metrics.is_dir_success,
        "is_traj_success": metrics.is_traj_success,
        "is_traj_success_half": metrics.is_traj_success_half,
        "is_strict_understander_success": metrics.is_strict_understander_success,
        "is_traj_reach_goal": metrics.is_traj_reach_goal,
        "is_better_than_teacher": metrics.is_better_than_teacher,
        "pred_abs_path": metrics.pred_abs_path.tolist(),
        "gt_abs_path": metrics.gt_abs_path.tolist(),
        "gt_summary": gt_summary,
        "generated_summary": generated_summary,
        "geometry_bucket": metrics.geometry_bucket,
    }
    return log_entry, metrics.pred_abs_path, metrics.gt_abs_path
