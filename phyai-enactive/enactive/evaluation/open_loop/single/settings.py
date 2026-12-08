from __future__ import annotations

import os

import torch
import yaml

from enactive.evaluation.open_loop.config import OpenLoopEvalConfig
from enactive.evaluation.open_loop.types import SingleEvalSettings
from enactive.core.prompt.config import load_prompt_adapter, prompt_has_summary


def primary_dataset_path_from_config(config_path: str) -> str | None:
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config_data = yaml.safe_load(f) or {}
        datasets = config_data.get("datasets") or []
        if datasets and isinstance(datasets[0], dict):
            return str(datasets[0].get("path") or "") or None
    except Exception:
        return None
    return None


def resolve_single_eval_settings(cfg: OpenLoopEvalConfig, *, logger) -> SingleEvalSettings:
    """Resolve single-process open-loop eval settings from the frozen env config."""
    model_path = cfg.model_path
    metadata_path, metadata_config_path = cfg.resolve_metadata_paths()

    eval_dataset_path = cfg.dataset_path
    vla_primary_dataset_path = eval_dataset_path or primary_dataset_path_from_config(metadata_config_path)

    prompt_path, prompt_source = cfg.prompt_path, cfg.prompt_source
    logger.info("PROMPT_PATH=%s (source=%s)", prompt_path, prompt_source)
    if cfg.pi_init_mode:
        os.environ["ENACTIVE_PI_INFERENCE_INIT_MODE"] = cfg.pi_init_mode
        logger.info("Pi/FM inference init mode override: %s", cfg.pi_init_mode)

    prompt_adapter = load_prompt_adapter(prompt_path)
    enable_summary = prompt_has_summary(prompt_path)
    logger.info("ENABLE_SUMMARY=%s (auto-detected from %s)", enable_summary, os.path.basename(prompt_path))
    logger.info("EVAL_SUMMARY_GENERATION=%s", cfg.summary_generation)

    device = cfg.device
    torch_dtype = (
        torch.bfloat16
        if device.startswith("cuda") and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else torch.float32
    )

    settings = SingleEvalSettings(
        repo_root=cfg.repo_root,
        model_path=model_path,
        metadata_path=metadata_path,
        metadata_config_path=metadata_config_path,
        dataset_backend=cfg.dataset_backend,
        eval_dataset_path=eval_dataset_path,
        eval_data_config=cfg.data_config,
        eval_output_base=cfg.eval_output_base,
        output_is_exact=cfg.output_is_exact,
        vla_primary_dataset_path=vla_primary_dataset_path,
        prompt_path=prompt_path,
        enable_summary=enable_summary,
        summary_generation=cfg.summary_generation,
        num_test_samples=cfg.num_test_samples,
        num_inference_steps=cfg.num_inference_steps,
        action_dim=cfg.action_dim,
        num_workers=cfg.num_workers,
        sample_indices=list(cfg.sample_indices) if cfg.sample_indices is not None else None,
        seed=cfg.seed,
        pi_num_samples=cfg.pi_num_samples,
        pi_smooth_sigma=cfg.pi_smooth_sigma,
        pi_chunk_ensemble=cfg.pi_chunk_ensemble,
        pi_act_lambda=cfg.pi_act_lambda,
        device=device,
        torch_dtype=torch_dtype,
        save_plots=True,
        inject_rel_pose_generator_override=None,
        context_mix_override=cfg.context_mix_override,
        keep_gt_goal_texts=bool(prompt_adapter.allow_goal_text_labels),
        normalization_path=cfg.normalization_path,
        normalization_task=cfg.normalization_task,
    )

    logger.info("Using device=%s, dtype=%s", settings.device, settings.torch_dtype)
    logger.info(
        "Pi/FM inference: init_mode=%s num_samples=%s smooth_sigma=%s chunk_ensemble=%s act_lambda=%s",
        cfg.pi_init_mode or "(checkpoint/default)",
        settings.pi_num_samples,
        settings.pi_smooth_sigma,
        settings.pi_chunk_ensemble,
        settings.pi_act_lambda,
    )
    if settings.device == "cpu":
        logger.info("Running on CPU with float32. Inference will be slow.")
    return settings
