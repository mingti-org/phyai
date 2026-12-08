import os
import sys
import json
import warnings
import logging
import argparse
import numpy as np
import torch
import torch.multiprocessing as mp
from multiprocessing.connection import Listener
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from uuid import uuid4
from enactive.core.common.file_lock import FileLock
from enactive.core.common.json_utils import atomic_write_path, atomic_write_text
from enactive.training.sft.collator_deferred import prepare_deferred_collation
from enactive.evaluation.open_loop.artifacts import (
    DETAILED_METRICS_FILENAME,
    EVAL_INDICES_FILENAME,
    clear_open_loop_results,
)
from enactive.evaluation.open_loop.dataset_resolution import load_eval_dataset_config
from enactive.evaluation.open_loop.config import OpenLoopEvalConfig
from enactive.evaluation.open_loop.action_space import (
    OpenLoopActionSpace,
    resolve_checkpoint_open_loop_action_space,
)
from enactive.evaluation.open_loop.metrics import (
    DIRECTION_ANGLE_THRESHOLD,
    SUCCESS_DIST_THRESHOLD,
    format_geometry_bucket_report,
    format_open_loop_mean,
    new_open_loop_metrics,
)
from enactive.evaluation.open_loop.batch import (
    _accumulate_batch_metrics,
    build_batch_prompts,
    build_batch_worker_dataloader,
    denormalize_batch_outputs,
    load_batch_worker_model,
    prepare_batch_samples,
    run_batch_inference,
)
from enactive.evaluation.open_loop.single.settings import resolve_single_eval_settings
from enactive.evaluation.open_loop.single.inference import (
    _single_eval_summary_quality,
    _single_get_action,
    _single_record_inference_debug,
)
from enactive.evaluation.open_loop.single.inputs import _single_build_prompt, _single_prepare_sample
from enactive.evaluation.open_loop.single.metrics import (
    _single_compute_metrics,
    _single_write_final_summary,
    _single_write_sample_log,
)
from enactive.evaluation.open_loop.single.plotting import _single_plot_sample
from enactive.evaluation.open_loop.single.runtime import (
    _single_build_dataloader,
    _single_init_metrics,
    single_load_model,
    _single_select_test_loader,
)
from enactive.evaluation.open_loop.metrics_plot import (
    compute_summary_f1,
    format_discrete_action_section,
)
from enactive.evaluation.open_loop.runtime import (
    patch_eval_config_with_checkpoint_normalization,
)
from enactive.evaluation.open_loop.physical import run_joint_position_open_loop
from enactive.core.prompt.config import load_prompt_adapter, prompt_has_summary

# scripts/entrypoints/eval/eval_trained_data.py → repo root 上溯 3 层
REPO_ROOT = Path(__file__).resolve().parents[3]

logger = logging.getLogger("enactive_traindata_inference")


# ============================================================================
# Optional batch / multi-GPU evaluation mode.
# ============================================================================
# Run with:
#   uv run python scripts/entrypoints/eval/eval_trained_data.py --batch_eval
#   uv run python scripts/entrypoints/eval/eval_trained_data.py --batch_eval --num_gpus 4 --batch_size 8

MEMORY_SIZE = 8
MEMORY_STEP = 4
GOAL_STEP = 60

INJECT_REL_POSE_GENERATOR_OVERRIDE = None
KEEP_GT_GOAL_TEXTS_FOR_EVAL = True


def _resolve_configured_action_space(eval_config: OpenLoopEvalConfig, metadata_path: str) -> OpenLoopActionSpace:
    action_space = resolve_checkpoint_open_loop_action_space(
        eval_config.model_path,
        metadata_path,
        fallback_action_dim=eval_config.action_dim,
    )
    if not action_space.is_joint_position:
        eval_config.validate_navigation_options()
    return action_space


def _check_dataloader_ipc(num_workers: int) -> None:
    if num_workers <= 0 or mp.get_sharing_strategy() != "file_descriptor":
        return
    try:
        with Listener(family="AF_UNIX"):
            return
    except OSError as exc:
        raise RuntimeError(
            f"DataLoader workers cannot create a local UNIX socket: {exc}. "
            "Use a short writable TMPDIR or --workers 0."
        ) from exc


# ============================================================
# Worker 主函数
# ============================================================


def _write_batch_shard(path: Path, payload: dict) -> None:
    with atomic_write_path(path) as staged, staged.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, allow_nan=False)


def _batch_eval_worker(rank: int, world_size: int, all_indices: list[int], cfg: dict) -> None:
    """每块 GPU 运行一个 worker，处理 all_indices[rank::world_size]。

    纯编排：模型加载 → dataloader → 逐 batch（预处理 → prompt → 推理 →
    反归一化 → 指标/绘图）→ partial 结果落盘。各阶段见同名 _worker_*/_batch_* 函数。
    """
    device = f"cuda:{rank}"
    torch_dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32
    action_dim = cfg["action_dim"]
    output_dir = cfg["output_dir"]
    save_plots = cfg["save_plots"]
    warnings.simplefilter("ignore", UserWarning)
    if cfg.get("pi_init_mode"):
        os.environ["ENACTIVE_PI_INFERENCE_INIT_MODE"] = str(cfg["pi_init_mode"])

    # ---------- 日志 ----------
    log_fmt = f"[GPU{rank}] %(levelname)s %(message)s"
    logging.basicConfig(level=logging.INFO, format=log_fmt)
    logger = logging.getLogger(f"enactive_rank{rank}")

    my_indices = all_indices[rank::world_size]
    logger.info(f"Assigned {len(my_indices)} samples (of {len(all_indices)} total)")

    # ---------- 模型 + processor 加载 ----------
    rt = load_batch_worker_model(
        cfg,
        device,
        logger,
        torch_dtype=torch_dtype,
        action_dim=action_dim,
    )
    expected_representation = str(cfg["trajectory_representation"])
    if rt.trajectory_representation != expected_representation:
        raise ValueError(
            "Batch runtime and checkpoint action representations differ: "
            f"runtime={rt.trajectory_representation!r}, checkpoint={expected_representation!r}"
        )

    # ---------- Dataloader 构建 ----------
    test_loader, prompt_mod = build_batch_worker_dataloader(
        cfg,
        rt,
        rank,
        world_size,
        my_indices,
        torch_dtype=torch_dtype,
        memory_size=MEMORY_SIZE,
        memory_step=MEMORY_STEP,
        goal_step=GOAL_STEP,
    )

    all_metrics_stats = new_open_loop_metrics(enable_text_metrics=True)
    sample_logs: list[dict] = []

    sample_cursor = 0
    partial_path = Path(output_dir) / f"partial_{rank}.json"
    partial = {
        "metrics_stats": all_metrics_stats,
        "sample_logs": sample_logs,
        "visual_memory_history_resolution": rt.visual_memory_history_resolution,
    }

    torch.manual_seed((cfg["seed"] + rank) % (1 << 64))
    with torch.inference_mode():
        for batch in test_loader:
            batch = prepare_deferred_collation(batch, collator=rt.data_collator, device=rt.device)
            cur_batch_size = batch["input_ids"].shape[0]

            # ---- 确定本 batch 的实际样本数（处理末尾不完整 batch） ----
            actual_bs = min(cur_batch_size, len(my_indices) - sample_cursor)
            if actual_bs <= 0:
                break
            batch_real_indices = my_indices[sample_cursor : sample_cursor + actual_bs]

            # Phase 1: 为 batch 中每个样本准备 PIL 图像和元信息（CPU）
            samples = prepare_batch_samples(batch, actual_bs, cur_batch_size)

            # Phase 2+3: 构建 VLM 会话 + 单次 batched processor 调用
            num_understander_frames = batch["understander_images"].shape[1]
            vlm_inputs, visual_memory_inputs, visual_modes = build_batch_prompts(
                rt, cfg, prompt_mod, batch, samples, actual_bs, num_understander_frames
            )

            # Phase 4: 单次 batched 模型推理
            inf = run_batch_inference(
                rt,
                cfg,
                prompt_mod,
                batch,
                samples,
                vlm_inputs,
                visual_memory_inputs,
                visual_modes,
                actual_bs,
                num_inference_steps=cfg["num_inference_steps"],
                action_dim=action_dim,
            )

            # Phase 5: batch 反归一化 + 逐样本指标计算（纯 numpy，快）
            denorm = denormalize_batch_outputs(rt, inf, action_dim=action_dim)
            _accumulate_batch_metrics(
                rt,
                cfg,
                output_dir,
                save_plots,
                batch_real_indices,
                samples,
                inf,
                denorm,
                all_metrics_stats,
                sample_logs,
            )

            sample_cursor += actual_bs
            if sample_cursor % 20 < actual_bs or sample_cursor == len(my_indices):
                fde_values, ade_values = all_metrics_stats["fde"], all_metrics_stats["ade"]
                latest_fde = f"{fde_values[-1]:.4f}m" if fde_values else "N/A"
                latest_ade = f"{ade_values[-1]:.4f}m" if ade_values else "N/A"
                logger.info(
                    "Progress: %s/%s | latest FDE=%s  ADE=%s",
                    sample_cursor, len(my_indices), latest_fde, latest_ade,
                )

            if sample_cursor < len(my_indices) and sample_cursor % 50 < actual_bs:
                _write_batch_shard(partial_path, partial)

    if sample_cursor != len(my_indices):
        raise RuntimeError(
            f"Batch eval worker {rank} stopped after processing {sample_cursor} of {len(my_indices)} assigned samples"
        )

    _write_batch_shard(partial_path, {**partial, "completed_run_id": cfg["run_id"]})
    logger.info(f"Partial results saved to {partial_path}")


# ============================================================
# 主函数：生成索引、启动 workers、合并结果
# ============================================================


def _batch_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Multi-GPU eval for Enactive trained data")
    parser.add_argument(
        "--num_gpus", type=int, help="Number of GPUs to use (default: all available)"
    )
    parser.add_argument("--num_samples", type=int)
    parser.add_argument(
        "--batch_size", type=int, default=4, help="Batch size per GPU (default 4; VLM+DiT full batch inference)"
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="DataLoader workers per GPU process (default 0 for spawn compatibility)",
    )
    parser.add_argument("--save_plots", dest="save_plots", action="store_true", default=True)
    parser.add_argument("--no_save_plots", dest="save_plots", action="store_false")
    parser.add_argument("--seed", type=int)
    return parser


def _batch_eval_main(eval_config: OpenLoopEvalConfig, args: argparse.Namespace) -> None:
    metadata_path, metadata_config_path = eval_config.resolve_metadata_paths()
    action_space = _resolve_configured_action_space(eval_config, metadata_path)
    if action_space.is_joint_position:
        raise ValueError(
            "Multi-GPU --batch eval currently supports navigation pose checkpoints only. "
            "Joint-position checkpoints use the model-owned physical evaluator; omit --batch "
            "to save per-joint plots and registered-FK skeleton animations."
        )

    if eval_config.pi_init_mode:
        os.environ["ENACTIVE_PI_INFERENCE_INIT_MODE"] = eval_config.pi_init_mode

    if args.num_gpus is not None and args.num_gpus <= 0:
        raise ValueError("Batch evaluation requires a positive --gpus value")
    visible_gpus = torch.cuda.device_count()
    if not visible_gpus:
        raise RuntimeError("Batch evaluation requires at least one available CUDA GPU")
    num_gpus = visible_gpus if args.num_gpus is None else min(args.num_gpus, visible_gpus)
    num_samples = eval_config.num_test_samples if args.num_samples is None else args.num_samples
    seed = eval_config.seed if args.seed is None else args.seed

    logger = logging.getLogger("enactive_main")

    output_dir = str(eval_config.batch_output_directory(metadata_config_path))
    os.makedirs(output_dir, exist_ok=True)
    prompt_adapter = load_prompt_adapter(eval_config.prompt_path)
    enable_summary = prompt_has_summary(eval_config.prompt_path)

    logger.info(f"Output dir: {output_dir}")
    logger.info(f"Launching {num_gpus} GPU workers, {num_samples} samples total")
    logger.info(f"PROMPT_PATH={eval_config.prompt_path} (source={eval_config.prompt_source})")
    logger.info(f"ENABLE_SUMMARY={enable_summary} (input={os.path.basename(eval_config.prompt_path)})")
    logger.info(
        "Pi/FM inference: init_mode=%s num_samples=%s smooth_sigma=%s chunk_ensemble=%s act_lambda=%s",
        eval_config.pi_init_mode or "(checkpoint/default)",
        eval_config.pi_num_samples,
        eval_config.pi_smooth_sigma,
        eval_config.pi_chunk_ensemble,
        eval_config.pi_act_lambda,
    )

    # 生成样本索引。map trajectory 支持随机索引；sharded trajectory 是流式 IterableDataset。
    from enactive.core.config.visual_memory import resolve_visual_history_num_frames
    from enactive.data.vla import build_vla_data, load_vla_transform_metadata
    from enactive.data.common.dataloaders import is_streaming_vla_dataset

    from enactive.runtime.inference.common.checkpoint import resolve_visual_memory_config
    from enactive.runtime.inference.navigation.normalization import uses_task_normalization

    metadata = (
        None
        if eval_config.normalization_path or uses_task_normalization(eval_config.model_path)
        else load_vla_transform_metadata(metadata_path)
    )
    batch_eval_config = patch_eval_config_with_checkpoint_normalization(
        load_eval_dataset_config(
            metadata_config_path,
            repo_root=eval_config.repo_root,
            dataset_path=eval_config.dataset_path,
            dataset_config=eval_config.data_config,
            dataset_backend=eval_config.dataset_backend,
        ),
        eval_config.model_path,
        normalization_path=eval_config.normalization_path,
        normalization_task=eval_config.normalization_task,
    )[0]
    visual_memory = resolve_visual_memory_config(eval_config.model_path)
    eval_data_args = SimpleNamespace(
        visual_memory_config=visual_memory,
        memory_size=MEMORY_SIZE,
        understander_memory_size=resolve_visual_history_num_frames(visual_memory),
        memory_step=MEMORY_STEP,
        goal_step=GOAL_STEP,
        group_by_vla_length=False,
    )
    eval_training_args = SimpleNamespace(
        eval_strategy="no",
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        world_size=1,
        process_index=0,
        seed=seed,
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
    )
    tmp_build = build_vla_data(
        config_path=metadata_config_path,
        config_data=batch_eval_config,
        requested_backend=eval_config.dataset_backend,
        data_args=eval_data_args,
        training_args=eval_training_args,
        traj_repr=action_space.trajectory_representation,
        resolved_inject_rel_pose_generator=False,
        world_size=1,
        rank=0,
        is_main_process=True,
        transform_metadata=metadata,
        eval_mode=True,
        inspect_sample=False,
    )
    streaming_dataset = is_streaming_vla_dataset(tmp_build.train_dataset)
    total_len = len(tmp_build.train_dataset)
    logger.info("Dataset kind=%s, size=%s", tmp_build.data_kind, total_len)
    del tmp_build

    from enactive.evaluation.open_loop.config import select_eval_sample_indices

    all_indices = select_eval_sample_indices(
        total_len=total_len,
        num_samples=num_samples,
        seed=seed,
        sample_indices=eval_config.sample_indices,
        streaming_dataset=streaming_dataset,
    )
    if eval_config.sample_indices:
        logger.info("Selected %s explicit sample indices", len(all_indices))
    elif streaming_dataset:
        logger.info("Selected first %s streaming samples", len(all_indices))
    else:
        logger.info("Selected %s random indices (seed=%s)", len(all_indices), seed)
    if all_indices:
        _check_dataloader_ipc(args.num_workers)

    # Worker 配置
    cfg = {
        "model_path": eval_config.model_path,
        "normalization_path": eval_config.normalization_path,
        "normalization_task": eval_config.normalization_task,
        "metadata_path": metadata_path,
        "metadata_config_path": metadata_config_path,
        "resolved_dataset_config": batch_eval_config,
        "dataset_backend": eval_config.dataset_backend,
        "streaming_dataset": streaming_dataset,
        "prompt_path": eval_config.prompt_path,
        "output_dir": output_dir,
        "save_plots": args.save_plots,
        "batch_size_per_gpu": args.batch_size,
        "dataloader_num_workers": args.num_workers,
        "keep_gt_goal_texts": KEEP_GT_GOAL_TEXTS_FOR_EVAL and prompt_adapter.allow_goal_text_labels,
        "enable_summary": enable_summary,
        "inject_rel_pose_generator_override": INJECT_REL_POSE_GENERATOR_OVERRIDE,
        "context_mix_override": eval_config.context_mix_override,
        "pi_init_mode": eval_config.pi_init_mode,
        "pi_num_samples": eval_config.pi_num_samples,
        "pi_smooth_sigma": eval_config.pi_smooth_sigma,
        "pi_chunk_ensemble": eval_config.pi_chunk_ensemble,
        "pi_act_lambda": eval_config.pi_act_lambda,
        "trajectory_representation": action_space.trajectory_representation,
        "action_dim": eval_config.action_dim,
        "num_inference_steps": eval_config.num_inference_steps,
    }

    with (
        FileLock(Path(output_dir) / ".open_loop.lock"),
        TemporaryDirectory(prefix=".batch-report-", dir=output_dir) as report_dir,
    ):
        _run_batch_workers(
            cfg, all_indices, num_gpus=num_gpus, seed=seed,
            staged_report=Path(report_dir) / "report.txt", logger=logger,
        )


def _run_batch_workers(
    cfg: dict,
    all_indices: list[int],
    *,
    num_gpus: int,
    seed: int,
    staged_report: Path,
    logger: logging.Logger,
) -> None:
    output_dir = Path(cfg["output_dir"])
    run_id = uuid4().hex
    cfg = {**cfg, "run_id": run_id, "seed": seed}
    metrics_log_path = output_dir / DETAILED_METRICS_FILENAME
    clear_open_loop_results(output_dir)

    # 保存使用的索引（便于复现）
    atomic_write_text(output_dir / EVAL_INDICES_FILENAME, json.dumps({"seed": seed, "indices": all_indices}))

    # 启动 mp.spawn
    logger.info(f"Spawning {num_gpus} workers...")
    mp.spawn(
        _batch_eval_worker,
        args=(num_gpus, all_indices, cfg),
        nprocs=num_gpus,
        join=True,
    )
    logger.info("All workers finished. Merging results...")

    # ---- 合并 partial 结果 ----
    stats = new_open_loop_metrics(enable_text_metrics=True)
    all_sample_logs = []
    history_resolution = None
    for rank in range(num_gpus):
        partial_path = output_dir / f"partial_{rank}.json"
        if not partial_path.is_file():
            raise RuntimeError(f"Batch eval worker {rank} did not finish: missing {partial_path}")
        partial = json.loads(partial_path.read_text(encoding="utf-8"))
        if partial.get("completed_run_id") != run_id:
            raise RuntimeError(f"Batch eval worker {rank} did not finish for this run: {partial_path}")
        if history_resolution is None:
            history_resolution = partial.get("visual_memory_history_resolution")
        elif (
            partial.get("visual_memory_history_resolution") is not None
            and partial["visual_memory_history_resolution"] != history_resolution
        ):
            raise ValueError("Batch eval workers used different visual memory history contracts")
        for key in stats:
            stats[key].extend(partial["metrics_stats"].get(key, []))
        all_sample_logs.extend(partial["sample_logs"])

    # ---- 写详细日志 ----
    # 排序保证 sample_idx 顺序一致
    all_sample_logs.sort(key=lambda x: x["real_idx"])
    with open(staged_report, "w", encoding="utf-8") as f:
        f.write("Inference Detailed Metrics Log (Batch Multi-GPU)\n")
        f.write(f"Model: {cfg['model_path']}\n")
        f.write(f"Total Samples: {len(all_sample_logs)}\n")
        f.write(f"Visual memory history resolution: {json.dumps(history_resolution or {}, sort_keys=True)}\n")
        f.write(
            f"Parameters:\n  - Goal Distance Threshold: {SUCCESS_DIST_THRESHOLD} m\n"
            f"  - Direction Similarity Angle: {DIRECTION_ANGLE_THRESHOLD} degrees\n"
        )
        f.write(
            "  - Pi/FM init mode:             "
            f"{cfg['pi_init_mode'] or '(checkpoint/default)'}\n"
            f"  - Pi/FM num samples:           {cfg['pi_num_samples']}\n"
            f"  - Pi/FM smooth sigma:          {cfg['pi_smooth_sigma']}\n"
            f"  - Pi/FM chunk ensemble:        {cfg['pi_chunk_ensemble']}\n"
            f"  - Pi/FM ACT lambda:            {cfg['pi_act_lambda']}\n"
        )
        f.write("=" * 60 + "\n\n")
        for log in all_sample_logs:
            idx = log["real_idx"]
            f.write(f"Sample {idx}:\n")
            f.write(f"  Instruction: {log['instruction']}\n")
            f.write(f"  Predicted Understander Goal Text: {log['predicted_understander_goal'] or 'N/A'}\n")
            f.write(f"  GT Understander Goal Text:        {log['gt_goal_str'] or 'N/A'}\n")
            if log["goal_dist_error"] is not None:
                f.write(f"  Goal Distance Error:       {log['goal_dist_error']:.4f} m\n")
                f.write(f"  Goal Direction Difference: {log['goal_angle_diff']:.2f} deg\n")
            elif log["goal_reference_valid"]:
                f.write("  Goal Distance Error:       N/A (Parse Fail)\n")
            f.write(f"  Average Displacement Error:{log['ade_score']:.4f} m\n")
            f.write(f"  Final Displacement Error:  {log['fde_score']:.4f} m\n")
            midpoint_step = int(log.get("midpoint_step") or max(1, len(log.get("pred_abs_path", [])) // 2))
            horizon = int(log.get("horizon") or len(log.get("pred_abs_path", [])))
            f.write(f"  First-Half ADE ({midpoint_step}/{horizon} steps): {log['ade_half_score']:.4f} m\n")
            f.write(f"  Midpoint FDE (Step {midpoint_step}):    {log['fde_half_score']:.4f} m\n")
            f.write(
                f"  Pred/GT Length Ratio:      {log['length_ratio']:.2f} "
                f"(Pred:{log['pred_length']:.2f}m / GT:{log['gt_length']:.2f}m)\n"
            )
            if log["dist_pred_to_goal"] is not None:
                f.write(f"  [Intent] Pred Endpoint to Goal:   {log['dist_pred_to_goal']:.4f} m\n")
                f.write(f"  [Intent] Teacher Endpoint to Goal: {log['dist_teacher_to_goal']:.4f} m\n")
            f.write("\n  [Trajectory Dump (X, Y, Yaw)]\n")
            f.write("  Step | Pred_Trajectory (m, m, deg)   | GT_Trajectory (m, m, deg)\n")
            pred_abs = np.array(log["pred_abs_path"])
            gt_abs = np.array(log["gt_abs_path"])
            for step_idx in range(len(pred_abs)):
                px, py, _, pyaw = pred_abs[step_idx]
                gx, gy, _, gyaw = gt_abs[step_idx]
                f.write(
                    f"  {step_idx:4d} | ({px:6.3f}, {py:6.3f}, {pyaw:7.2f}) | ({gx:6.3f}, {gy:6.3f}, {gyaw:7.2f})\n"
                )
            if log["goal_reference_valid"]:
                f.write(f"  > Goal Success (<20cm):    {'YES' if log['is_goal_success'] else 'NO'}\n")
                f.write(
                    f"  > Direction Match (<{int(DIRECTION_ANGLE_THRESHOLD)}deg): "
                    f"{'YES' if log['is_dir_success'] else 'NO'}\n"
                )
                f.write(
                    f"  > Strict Understander Succ:        {'YES' if log['is_strict_understander_success'] else 'NO'}\n"
                )
            if log["dist_pred_to_goal"] is not None:
                f.write(f"  > Task Reach Goal (<20cm): {'YES' if log['is_traj_reach_goal'] else 'NO'}\n")
                f.write(f"  > Better/Equal to Teacher:  {'YES' if log['is_better_than_teacher'] else 'NO'}\n")
            f.write(f"  > Trajectory Success:      {'YES' if log['is_traj_success'] else 'NO'}\n")
            f.write(f"  > Midpoint Traj Success:   {'YES' if log['is_traj_success_half'] else 'NO'}\n")
            if log.get("gt_summary") or log.get("generated_summary"):
                gt_summary = log.get("gt_summary") or ""
                generated_summary = log.get("generated_summary") or ""
                f.write(f"  > Summary GT:  {gt_summary or '(empty/no <summary> tag)'}\n")
                f.write(f"  > Summary Gen:  {generated_summary or '(empty/no <summary> tag)'}\n")
                if gt_summary and generated_summary:
                    f.write(f"  > Summary F1:  {compute_summary_f1(generated_summary, gt_summary):.3f}\n")
            f.write("-" * 70 + "\n")

    # ---- 汇总统计 ----
    total_samples = len(stats["traj_success_20cm"])
    goal_references = len(stats["goal_success_20cm"])
    valid_goal_samples = len(stats["goal_dist"])

    def _avg(values, format_spec=".4f", unit=" m"):
        return format_open_loop_mean(values, format_spec, unit)

    def _pct(values):
        return format_open_loop_mean(values, ".2%")

    geometry_bucket_records = [
        log["geometry_bucket"] for log in all_sample_logs if isinstance(log.get("geometry_bucket"), dict)
    ]
    geometry_bucket_section = format_geometry_bucket_report(geometry_bucket_records) if geometry_bucket_records else ""
    summary_midpoint_step = int(all_sample_logs[0].get("midpoint_step") or 0) if all_sample_logs else 0
    summary_horizon = int(all_sample_logs[0].get("horizon") or 0) if all_sample_logs else 0
    first_half_label = f" ({summary_midpoint_step}/{summary_horizon} steps)" if summary_horizon else ""
    midpoint_label = f" (Step {summary_midpoint_step})" if summary_midpoint_step else ""
    midpoint_threshold = f"Error at Step {summary_midpoint_step}" if summary_midpoint_step else "Midpoint error"
    length_ratios = stats["length_ratio"]
    median_length_ratio = f"{np.median(length_ratios):.2f}" if length_ratios else "N/A"

    discrete_action_section = format_discrete_action_section(stats, np.mean)

    summary_text = (
        f"\n\n{'=' * 60}\n"
        f"FINAL EVALUATION SUMMARY (Multi-GPU Batch)\n"
        f"{'=' * 60}\n"
        f"Total Samples Tested: {total_samples}\n"
        f"Goal References:      {goal_references}\n"
        f"Valid Goal Parses:    {valid_goal_samples}\n"
        f"Projectable Goals:    {len(stats['pred_to_goal_dist'])}\n"
        f"------------------------------------------------------------\n"
        f"1. QUANTITATIVE ERRORS (Lower is Better)\n"
        f"   - Average Goal Distance Error:       {_avg(stats['goal_dist'])}\n"
        f"   - Average Displacement Error (ADE):  {_avg(stats['ade'])}\n"
        f"   - Final Displacement Error (FDE):    {_avg(stats['fde'])}\n"
        f"   - Average First-Half ADE{first_half_label}: {_avg(stats['ade_half'])}\n"
        f"   - Average Midpoint FDE{midpoint_label}:    {_avg(stats['fde_half'])}\n"
        f"   - Average Length Ratio (Pred/GT):    {_avg(length_ratios, '.2f', '')} (≈1.0 is ideal)\n"
        f"   - Median  Length Ratio (Pred/GT):    {median_length_ratio}\n"
        f"   - [TASK] Avg Pred Endpoint to Goal:  {_avg(stats['pred_to_goal_dist'])}\n"
        f"   - [TASK] Avg Teacher Endpoint to Goal:{_avg(stats['teacher_to_goal_dist'])}\n"
        f"\n"
        f"2. SUCCESS RATES (Higher is Better)\n"
        f"   - Goal Prediction Success Rate:      {_pct(stats['goal_success_20cm'])} (Distance < 20cm)\n"
        f"   - Strict Understander Prediction Success:    {_pct(stats['strict_understander_success'])}"
        " (Dist < 20cm AND Angle < 30°)\n"
        f"   - Goal Direction Alignment Rate:     {_pct(stats['goal_dir_success'])}"
        f" (Angle < {int(DIRECTION_ANGLE_THRESHOLD)} deg)\n"
        f"   - Trajectory Endpoint Success Rate:  {_pct(stats['traj_success_20cm'])} (FDE vs Teacher < 20cm)\n"
        f"   - Midpoint Trajectory Success Rate:  {_pct(stats['traj_success_half_20cm'])}"
        f" ({midpoint_threshold} < 20cm)\n"
        f"   - [TASK] Actual Goal Reaching Rate:  {_pct(stats['traj_reach_goal_20cm'])} (Pred Endpoint to Goal < 20cm)\n"
        f"   - [TASK] Better or Equal to Teacher:  {_pct(stats['traj_better_than_teacher'])}\n"
        f"{discrete_action_section}"
        f"{geometry_bucket_section}"
        f"{'=' * 60}\n"
    )
    with staged_report.open("a", encoding="utf-8") as report:
        report.write(summary_text)
    staged_report.replace(metrics_log_path)
    print(summary_text)

    logger.info(f"Full metrics saved to: {metrics_log_path}")
    logger.info("Batch multi-GPU evaluation completed!")


def _single_argument_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(
        usage="%(prog)s [--batch_eval] [batch options]",
        description="Evaluate trained Enactive checkpoints.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "modes:\n"
            "  default       single-process evaluation, configured by EVAL_* environment variables\n"
            "  --batch_eval  multi-GPU assessment; use --batch_eval --help for batch options"
        ),
    )


# ============================================================
# 单进程 eval：编排器 + 阶段函数。
# 与 batch 路径（_worker_*/_batch_*）结构对应，但实现独立：单进程路径带
# 逐样本 debug 输出、teacher-forcing / Pi 平滑推理 kwargs、文本指标按
# infer_generate 条件化、summary 生成质量评测与 metadata 同步校验。
# ============================================================


def _single_eval_main(eval_config: OpenLoopEvalConfig) -> None:
    """单进程逐样本 eval 主入口：纯编排，各阶段见同名 _single_* 函数。"""
    st = resolve_single_eval_settings(eval_config, logger=logger)
    action_space = _resolve_configured_action_space(eval_config, st.metadata_path)
    if action_space.is_joint_position:
        run_joint_position_open_loop(eval_config, st, action_space, logger=logger)
        return
    rt, output_dir = single_load_model(st)
    if rt.trajectory_representation != action_space.trajectory_representation:
        raise ValueError(
            "Navigation runtime and checkpoint action representations differ: "
            f"runtime={rt.trajectory_representation!r}, "
            f"checkpoint={action_space.trajectory_representation!r}"
        )
    vla_dataloader = _single_build_dataloader(st, rt)

    logger.info(f"\n{'=' * 80}")
    logger.info("Starting single-process inference on selected samples...")
    logger.info(f"{'=' * 80}\n")

    indices, test_loader = _single_select_test_loader(st, vla_dataloader)
    if indices:
        _check_dataloader_ipc(st.num_workers)
    output_path = Path(output_dir)
    metrics_log_path = output_path / DETAILED_METRICS_FILENAME
    with (
        FileLock(output_path / ".open_loop.lock"),
        TemporaryDirectory(prefix=".single-report-", dir=output_path) as report_dir,
    ):
        clear_open_loop_results(output_path)

        _run_single_samples(st, rt, indices, test_loader, report_dir)
        staged_output = Path(report_dir)
        for plot_path in staged_output.glob("sample_*.png"):
            plot_path.replace(output_path / plot_path.name)
        (staged_output / DETAILED_METRICS_FILENAME).replace(metrics_log_path)
        logger.info("Published metrics to: %s", metrics_log_path)

    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def _run_single_samples(st, rt, indices: list[int], test_loader, report_dir: str) -> None:
    metrics_log_path, all_metrics_stats, summary_stats, has_text_metrics = _single_init_metrics(
        st,
        rt,
        report_dir,
        sample_count=len(indices),
    )
    geometry_bucket_records: list = []

    processed = 0
    with torch.no_grad():
        for processed, (real_idx, batch) in enumerate(zip(indices, test_loader), start=1):
            batch = prepare_deferred_collation(batch, collator=rt.data_collator, device=rt.device)

            logger.info(f"\n{'=' * 80}")
            logger.info("Sample %s (Progress: %s/%s)", real_idx, processed, len(indices))

            # Phase A: batch 张量上 device + GT goal/state 解析 + PIL 图像转换
            sample = _single_prepare_sample(st, batch)

            # Phase B: prompt 构建（含 teacher forcing 拼接）+ processor 编码 + 输入 debug
            prompt_mod, vlm_inputs, visual_memory_inputs, visual_modes, eval_user_text = _single_build_prompt(
                rt, st, batch, sample
            )

            # Phase C: 模型推理（teacher forcing / 端到端两分支）
            inf = _single_get_action(rt, st, batch, sample, prompt_mod, vlm_inputs, visual_memory_inputs, visual_modes)

            # Phase D: 离散动作头指标记录 + 推理结果 debug 输出
            _single_record_inference_debug(st, all_metrics_stats, sample, inf)

            # Phase E: summary 生成质量评估（仅 summary prompt 版本）
            gt_summary, generated_summary = _single_eval_summary_quality(
                rt, st, vlm_inputs, sample, real_idx, summary_stats
            )

            # Phase F: 反归一化 + 指标计算（None = 无 GT action）
            m = _single_compute_metrics(
                rt, st, all_metrics_stats, geometry_bucket_records, sample, inf, real_idx, has_text_metrics
            )
            if m is None:
                continue

            # Phase G: 逐样本详细日志 + 可视化
            _single_write_sample_log(
                st, metrics_log_path, real_idx, sample, inf, m, has_text_metrics, gt_summary, generated_summary
            )
            if st.save_plots:
                _single_plot_sample(
                    rt, st, report_dir, real_idx, sample, inf, m, eval_user_text, gt_summary, generated_summary
                )

    if processed != len(indices):
        raise RuntimeError(
            f"Navigation open-loop stopped after processing {processed} of {len(indices)} selected samples"
        )

    # Phase H: 最终汇总计算 (全名 & 百分比)
    _single_write_final_summary(
        rt, st, all_metrics_stats, geometry_bucket_records, summary_stats, metrics_log_path, has_text_metrics
    )


def main(argv: list[str] | None = None) -> None:
    arguments = sys.argv[1:] if argv is None else argv
    batch_args = None
    if "--batch_eval" in arguments:
        batch_args = _batch_argument_parser().parse_args([arg for arg in arguments if arg != "--batch_eval"])
    else:
        _single_argument_parser().parse_args(arguments)

    warnings.simplefilter("ignore", UserWarning)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    logging.basicConfig(level=logging.INFO)
    eval_config = OpenLoopEvalConfig.from_env(REPO_ROOT)
    if batch_args is None:
        torch.manual_seed(eval_config.seed % (1 << 64))
        _single_eval_main(eval_config)
    else:
        _batch_eval_main(eval_config, batch_args)


if __name__ == "__main__":
    main()
