#!/usr/bin/env python3
"""
推理时 generator 注意力分析：评估 context_mix 模式下 generator 对 understanding 各部分的注意力分布。
在 eval_trained_data.py 的推理管线上运行，提取 Pi-like prefix/suffix attention 权重，
按 image/video、hist_action、instruction_text 分段统计，
关联注意力模式与轨迹质量，检测注意力逸散或异常集中。
运行: cd <repo> && uv run python tools/model_interpretability/enactive_analyze_eval_attention.py --checkpoint <ckpt_path> --data-config <yaml> [--sample_ids 569877,692139]
"""

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from enactive.modeling.models.common.state_input import uses_gen_state
import yaml
from torch.utils.data import DataLoader, Subset
from transformers import AutoProcessor, BatchFeature
from enactive.core.checkpoint.metadata import find_checkpoint_metadata_paths
from enactive.evaluation.open_loop.runtime import patch_eval_config_with_checkpoint_normalization
from enactive.runtime.inference.navigation.checkpoint_runtime import resolve_reduce_action_horizon_stats
from enactive.runtime.inference.navigation.history_bounds import history_action_bounds_from_normalizer
from enactive.core.checkpoint.loading import resolve_prompt_path as resolve_checkpoint_prompt_path
from enactive.core.prompt.config import prompt_has_summary, resolve_num_understander_images

# ── paths ──────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs/model_analysis/enactive_analyze_eval_attention")

# Backward-compatible defaults used by older analysis scripts. The runtime
# segmenter below still prefers processor/tokenizer-provided ids when present.
IMAGE_TOKEN_ID = 151655
VIDEO_TOKEN_ID = 151656


def resolve_metadata_path(checkpoint_path: str, metadata_arg: str | None) -> str:
    if metadata_arg:
        return metadata_arg if os.path.isabs(metadata_arg) else os.path.join(PROJECT_ROOT, metadata_arg)
    metadata_path, _ = find_checkpoint_metadata_paths(checkpoint_path)
    if metadata_path:
        return metadata_path
    raise FileNotFoundError(
        f"No vla_metadata.json found near checkpoint {checkpoint_path}. Pass --metadata explicitly."
    )


def resolve_dataset_config_path(checkpoint_path: str, dataset_config_arg: str | None) -> str:
    """Resolve the eval dataset config used by interpretability tools.

    Dataset configuration is external experiment input, not checkpoint state.
    """
    if not dataset_config_arg:
        raise ValueError("--data-config is required; checkpoints do not contain dataset configuration")
    candidate = (
        dataset_config_arg if os.path.isabs(dataset_config_arg) else os.path.join(PROJECT_ROOT, dataset_config_arg)
    )
    if not os.path.isfile(candidate):
        raise FileNotFoundError(f"Dataset config does not exist: {candidate}")
    return candidate


def resolve_prompt_path(checkpoint_path: str, prompt_path: str | None) -> str:
    resolved, _ = resolve_checkpoint_prompt_path(
        checkpoint_path,
        prompt_path=prompt_path,
        env_var=None,
        repo_root=PROJECT_ROOT,
    )
    return resolved


def parse_args():
    p = argparse.ArgumentParser(description="Eval-time generator attention analysis for context_mix")
    p.add_argument("--checkpoint", type=str, required=True, help="Checkpoint path")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--num_samples", type=int, default=10, help="Number of samples (ignored if --sample_ids)")
    p.add_argument(
        "--sample_ids", type=str, default=None, help="Comma-separated sample IDs from dataset (e.g. 569877,692139)"
    )
    p.add_argument("--output_dir", type=str, default=OUTPUT_DIR)
    p.add_argument(
        "--layers", type=str, default="0,6,13,20,27", help="Comma-separated layer indices for attention extraction"
    )
    p.add_argument(
        "--denoise_steps",
        type=str,
        default="0,3",
        help="Which denoising steps to analyze (0=noisiest t=1.0, last=cleanest)",
    )
    p.add_argument("--num_inference_steps", type=int, default=4)
    p.add_argument("--save_plots", action="store_true", help="Save attention heatmap plots")
    p.add_argument(
        "--data-config",
        dest="dataset_config",
        type=str,
        required=True,
        help="External dataset YAML used to reproduce the evaluation input pipeline.",
    )
    p.add_argument("--dataset_backend", type=str, default="auto")
    p.add_argument(
        "--eval_dataset_path",
        type=str,
        default="",
        help="Optional single dataset path override, mirroring EVAL_DATASET_PATH.",
    )
    p.add_argument(
        "--eval_data_config",
        type=str,
        default="",
        help="Optional dataset config override for --eval_dataset_path, mirroring EVAL_DATA_CONFIG.",
    )
    p.add_argument("--prompt_path", type=str, default=None)
    p.add_argument("--metadata", type=str, default="")
    p.add_argument(
        "--context_mix",
        type=str,
        default=os.environ.get("EVAL_CONTEXT_MIX", "cot_fut=1.0"),
        help="Eval context mode using training vocabulary; must contain one positive mode.",
    )
    return p.parse_args()


# =====================================================================
# Model & Data Loading
# =====================================================================


def load_model(checkpoint_path: str, device: str):
    from enactive.modeling.models.common.registry import load_enactive_model

    dtype = torch.bfloat16 if "cuda" in device else torch.float32
    print(f"[load] Loading model from: {checkpoint_path}")
    model = load_enactive_model(checkpoint_path, torch_dtype=dtype)
    model.to(device)
    model.eval()
    print(f"[load] Model type: {type(model).__name__}, device={device}, dtype={dtype}")
    return model, dtype


def _eval_dataset_config_override(config_path: str, metadata_path: str, args) -> dict | None:
    eval_dataset_path = str(getattr(args, "eval_dataset_path", "") or "").strip()
    if not eval_dataset_path:
        return None

    with open(config_path, "r", encoding="utf-8") as f:
        raw_cfg = yaml.safe_load(f) or {}
    raw_cfg = patch_eval_config_with_checkpoint_normalization(
        raw_cfg,
        getattr(args, "checkpoint", None) or "",
    )[0]
    datasets = raw_cfg.get("datasets") or []
    if not datasets:
        raise ValueError(f"No datasets found in dataset config: {config_path}")

    eval_path = Path(eval_dataset_path).expanduser()
    try:
        eval_path_resolved = eval_path.resolve()
    except Exception:
        eval_path_resolved = eval_path

    def _entry_matches(entry: dict) -> bool:
        entry_path_raw = str(entry.get("path") or "").strip()
        if not entry_path_raw:
            return False
        entry_path = Path(entry_path_raw).expanduser()
        if not entry_path.is_absolute():
            entry_path = Path(PROJECT_ROOT) / entry_path
        try:
            entry_path = entry_path.resolve()
        except Exception:
            pass
        return entry_path == eval_path_resolved

    matched_entry = next((dict(e) for e in datasets if isinstance(e, dict) and _entry_matches(e)), None)
    override_entry = matched_entry or dict(datasets[0])
    override_entry["path"] = eval_dataset_path
    eval_data_config = str(getattr(args, "eval_data_config", "") or "").strip()
    if eval_data_config:
        from enactive.data.vla import (
            apply_dataset_config_override,
            resolve_dataset_kind,
        )

        requested_backend = resolve_dataset_kind(
            eval_data_config,
            requested_backend=getattr(args, "dataset_backend", "auto"),
            configured_kind=override_entry.get("kind"),
        )
        override_entry = apply_dataset_config_override(
            override_entry,
            config_name=eval_data_config,
            kind=requested_backend,
        )
    override_entry["weight"] = 1.0

    override_cfg = json.loads(json.dumps(raw_cfg))
    align_m = override_cfg.get("traj_align_length_m")
    uses_canonical = False
    try:
        uses_canonical = align_m is not None and float(align_m) >= 0
    except Exception:
        uses_canonical = False
    uses_canonical = uses_canonical or bool(override_cfg.get("enable_canonical_action", False))
    if uses_canonical:
        try:
            with open(metadata_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            q99 = meta.get("drone", {}).get("statistics", {}).get("action", {}).get("delta_pose", {}).get("q99")
            if isinstance(q99, list) and q99:
                target = abs(float(q99[0])) * int(raw_cfg.get("action_horizon", 16))
                canonical = dict(override_cfg.get("canonical_action") or {})
                canonical["enabled"] = True
                canonical["target_path_length_m"] = target
                override_cfg["canonical_action"] = canonical
                print(f"[load] pinned canonical target_path_length_m={target:.4f} from checkpoint metadata")
        except Exception as exc:
            print(f"[warn] failed to pin canonical target from metadata: {exc}")

    override_cfg["datasets"] = [override_entry]
    print(
        "[load] eval dataset override: "
        f"path={eval_dataset_path}, config={override_entry.get('config') or override_entry.get('dataset_type')}"
    )
    return override_cfg


def load_eval_dataloader(model, checkpoint_path, args):
    """Mirror eval_trained_data.py's data pipeline, including action tokenizer setup."""
    from enactive.data.trajectory.map.schema import DatasetMetadata
    from enactive.data.vla import build_vla_data
    from enactive.training.sft.vla_collator import VLACoTrainDataCollator
    from enactive.runtime.inference.navigation.normalization import MetadataNormalizer
    from enactive.core.prompt.context_mix import resolve_context_mix_for_inference
    from enactive.modeling.models.common.state_input import normalize_state_input_mode
    from enactive.modeling.components.visual_memory import resolve_visual_memory_type
    from enactive.modeling.components.geometry_memory import normalize_geometry_memory_config

    processor = AutoProcessor.from_pretrained(checkpoint_path, fix_mistral_regex=True)

    cfg = model.config
    context_mix_mode, context_sub_mode, generator_prompt_only, _ = resolve_context_mix_for_inference(args.context_mix)
    runtime_context_mix = f"{context_mix_mode}=1.0"

    tok_cfg_path = os.path.join(checkpoint_path, "action_tokenizer_config.json")
    if not os.path.exists(tok_cfg_path):
        tok_cfg_path = os.path.join(os.path.dirname(checkpoint_path), "action_tokenizer_config.json")
    if os.path.exists(tok_cfg_path):
        from enactive.modeling.components.fast_tokenizer import load_action_tokenizer

        action_tok = load_action_tokenizer(tok_cfg_path)
        num_added = action_tok.add_tokens_to_tokenizer(processor.tokenizer)
        if num_added > 0:
            model.understander.resize_token_embeddings(len(processor.tokenizer))
        model.set_action_tokenizer(action_tok)
        print(f"[load] action tokenizer loaded for {runtime_context_mix} (+{num_added} tokens)")
    else:
        raise FileNotFoundError(f"action_tokenizer_config.json not found near {checkpoint_path}")

    metadata_path = resolve_metadata_path(checkpoint_path, args.metadata)
    config_path = resolve_dataset_config_path(checkpoint_path, getattr(args, "dataset_config", None))
    args.dataset_config = config_path
    if not getattr(args, "checkpoint", None):
        args.checkpoint = checkpoint_path
    reduce_action_horizon_stats = resolve_reduce_action_horizon_stats(checkpoint_path)
    normalizer = MetadataNormalizer(
        metadata_path,
        device="cpu",
        dtype=torch.float32,
        reduce_action_horizon_stats=reduce_action_horizon_stats,
    )
    history_action_min, history_action_max = history_action_bounds_from_normalizer(normalizer, action_dim=4)
    ah = model.generator.flow_model
    for name, value in (("action_min", history_action_min), ("action_max", history_action_max)):
        buffers = getattr(ah, "_buffers", {})
        if name in buffers:
            buffers[name] = value
        elif hasattr(ah, name):
            setattr(ah, name, value)
        else:
            ah.register_buffer(name, value)
    print("[load] history action_min/max restored from normalizer q01/q99")

    metadata_path = resolve_metadata_path(checkpoint_path, args.metadata)
    config_data = _eval_dataset_config_override(config_path, metadata_path, args)
    if config_data is None:
        with open(config_path, "r", encoding="utf-8") as f:
            config_data = yaml.safe_load(f) or {}
        config_data = patch_eval_config_with_checkpoint_normalization(config_data, checkpoint_path)[0]
    with open(metadata_path, "r") as f:
        metadatas = json.load(f)

    # understander_memory_size: 从 prompt config 推断（与 eval_trained_data.py / 训练脚本一致）
    prompt_path = resolve_prompt_path(checkpoint_path, getattr(args, "prompt_path", None))
    args.prompt_path = prompt_path
    understander_mem = resolve_num_understander_images(
        prompt_path,
        default=getattr(cfg, "understander_memory_size", 2),
    )
    enable_summary = prompt_has_summary(prompt_path)
    print(f"[load] understander_memory_size={understander_mem} (from prompt config)")
    print(f"[load] prompt_path={prompt_path}")
    print(f"[load] enable_summary={enable_summary}")
    if resolve_visual_memory_type(getattr(cfg, "visual_memory", None)) == "video_vit":
        if hasattr(model, "prepare_understander_processor_for_visual_memory"):
            model.prepare_understander_processor_for_visual_memory(
                processor,
                visual_memory=getattr(cfg, "visual_memory", None),
                num_frames=understander_mem,
            )
        print(f"[load] video_vit processor aligned for {understander_mem} frames")

    metadata_key = list(metadatas.keys())[0]
    metadata = DatasetMetadata.model_validate(metadatas[metadata_key])
    data_args = SimpleNamespace(
        memory_size=getattr(cfg, "memory_size", 8),
        understander_memory_size=understander_mem,
        memory_step=getattr(cfg, "memory_step", 4),
        goal_step=getattr(cfg, "goal_step", 60),
        group_by_vla_length=False,
    )
    training_args = SimpleNamespace(
        eval_strategy="no",
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        world_size=1,
        process_index=0,
        seed=42,
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
    )
    traj_repr = getattr(model.config, "trajectory_representation", "step_delta")
    dit_cfg = getattr(model.config, "dit_config", None)
    if isinstance(dit_cfg, dict):
        traj_repr = dit_cfg.get("trajectory_representation", traj_repr)
    vla_build = build_vla_data(
        config_path=config_path,
        config_data=config_data,
        requested_backend=getattr(args, "dataset_backend", "auto"),
        data_args=data_args,
        training_args=training_args,
        traj_repr=str(traj_repr).strip().lower(),
        resolved_inject_rel_pose_generator=bool(getattr(cfg, "inject_rel_pose_generator", True)),
        world_size=1,
        rank=0,
        is_main_process=True,
        transform_metadata=metadata,
        eval_mode=True,
        inspect_sample=False,
    )
    vla_dataset = vla_build.train_dataset

    geometry_memory_cfg = normalize_geometry_memory_config(getattr(cfg, "geometry_memory", None))
    collator = VLACoTrainDataCollator(
        processor,
        target_dtype=torch.bfloat16 if "cuda" in args.device else torch.float32,
        include_goal_text_labels=True,
        prompt_path=prompt_path,
        enable_prompt_only_branch_training=bool(generator_prompt_only),
        context_mix=runtime_context_mix,
        enable_summary=enable_summary,
        state_input_mode=normalize_state_input_mode(getattr(cfg, "state_input_mode", "gen")),
        current_image_only_when_video_mode=(
            resolve_visual_memory_type(getattr(cfg, "visual_memory", None)) == "video_vit"
        ),
        enable_geometry_memory=bool(geometry_memory_cfg.get("enabled", False)),
        geometry_current_image_only=bool(geometry_memory_cfg.get("vlm_current_image_only", True)),
    )

    # Wire action tokenizer + norm stats to collator
    action_tokenizer = model.get_action_tokenizer() if hasattr(model, "get_action_tokenizer") else None
    if action_tokenizer is not None:
        collator.set_action_tokenizer(action_tokenizer)
        ah = model.generator.flow_model
        if hasattr(ah, "action_min") and ah.action_min is not None:
            collator.set_action_norm_stats(
                action_min=history_action_min.tolist(),
                action_max=history_action_max.tolist(),
            )
        print("[load] action tokenizer + norm stats wired to collator")

    return vla_dataset, collator, processor


# =====================================================================
# Understanding Token Segmentation (adapted for full_cot_hist_act)
# =====================================================================


def segment_und_tokens_hist(input_ids: torch.Tensor, processor) -> dict:
    """
    将 understanding input_ids 分段标注，支持 hist_action tokens。

    Segments:
    - image/video: VLM-specific visual placeholder token ids
    - hist_action: tokens between <|traj_history_start|> and <|traj_history_end|>
    - cot: tokens between <|cot_start|> and <|cot_end|>
    - text: everything else (system prompt, instruction, special tokens)
    """
    tokenizer = processor.tokenizer
    ids = input_ids[0].tolist()

    # Get special token IDs for hist boundaries
    hist_start_id = tokenizer.convert_tokens_to_ids("<|traj_history_start|>")
    hist_end_id = tokenizer.convert_tokens_to_ids("<|traj_history_end|>")
    cot_start_id = tokenizer.convert_tokens_to_ids("<|cot_start|>")
    cot_end_id = tokenizer.convert_tokens_to_ids("<|cot_end|>")
    image_token_id = getattr(processor, "image_token_id", None)
    video_token_id = getattr(processor, "video_token_id", None)
    if image_token_id is None:
        image_token_id = getattr(getattr(processor, "tokenizer", None), "image_token_id", None)
    if video_token_id is None:
        video_token_id = getattr(getattr(processor, "tokenizer", None), "video_token_id", None)
    image_ids = {int(image_token_id)} if image_token_id is not None else {151655}
    video_ids = {int(video_token_id)} if video_token_id is not None else {151656}

    segments = {}
    in_hist = False
    in_cot = False

    for i, tok_id in enumerate(ids):
        if tok_id in image_ids:
            segments[i] = "image"
        elif tok_id in video_ids:
            segments[i] = "video"
        elif tok_id == hist_start_id:
            in_hist = True
            segments[i] = "hist_action"
        elif tok_id == hist_end_id:
            segments[i] = "hist_action"
            in_hist = False
        elif tok_id == cot_start_id:
            in_cot = True
            segments[i] = "cot"
        elif tok_id == cot_end_id:
            segments[i] = "cot"
            in_cot = False
        elif in_hist:
            segments[i] = "hist_action"
        elif in_cot:
            segments[i] = "cot"
        else:
            segments[i] = "text"

    return segments


# =====================================================================
# Attention Extraction (cached inference path)
# =====================================================================


def extract_attention_cached_inference(
    flow_model,
    und_context: BatchFeature,
    state: torch.Tensor,
    num_inference_steps: int,
    target_layers: list[int],
    target_denoise_steps: list[int],
) -> dict:
    """
    在推理 denoising loop 中提取 generator attention weights。
    复制 get_action() 的逻辑，但在 target_denoise_steps 对 target_layers 手动计算 attention。

    Returns:
        dict[denoise_step][layer_idx] -> attention_weights [B, heads, gen_len, und_len+gen_len]
        以及 "action_pred" -> final predicted actions
    """

    und_model = flow_model._ensure_bound()
    und_tokens = und_context["inputs_embeds"]
    und_context["und_pad_mask"]
    batch_size = state.shape[0]
    device = state.device
    dtype = und_tokens.dtype

    # Build understanding cache (same as get_action)
    und_cache, _, fa2_unmasked_eligible = flow_model._encode_prefix(und_context)
    und_len = und_tokens.shape[1]

    # Init noisy actions
    actions = torch.randn(
        size=(batch_size, flow_model.config.action_horizon, flow_model.config.action_dim),
        dtype=dtype,
        device=device,
    )

    dt = torch.tensor(-1.0 / num_inference_steps, dtype=torch.float32, device=device)
    time = torch.tensor(1.0, dtype=torch.float32, device=device)

    # Build generation attention mask (constant across steps).
    # generation -> understanding: attend to all non-padded understanding positions.
    # generation -> generation: bidirectional except position 0 is block boundary.

    attn_results = {}
    step_idx = 0

    while time.item() >= (-dt / 2).item():
        clamped_time = float(max(0.0, min(1.0, time.item())))
        time_tensor = torch.full((batch_size,), clamped_time, device=device, dtype=torch.float32)

        action_features, adarms_cond = flow_model._build_action_gen(actions, time_tensor)
        gen_tokens, gen_input_mask, gen_position_ids = flow_model._build_gen_tokens(
            und_context=und_context,
            state=state,
            action_features=action_features,
        )
        gen_len = gen_tokens.shape[1]

        if step_idx in target_denoise_steps:
            # Manual forward with attention extraction
            weights_this_step = _forward_gen_with_attention(
                flow_model,
                und_model,
                und_context,
                und_cache,
                gen_tokens,
                gen_input_mask,
                gen_position_ids,
                adarms_cond,
                target_layers,
            )
            attn_results[step_idx] = {
                "weights": weights_this_step,
                "time": clamped_time,
                "und_len": und_len,
                "gen_len": gen_len,
            }
            # Still need to get gen_output for velocity prediction
            gen_output = _get_gen_output_from_manual_forward(
                flow_model,
                und_model,
                und_context,
                und_cache,
                gen_tokens,
                gen_input_mask,
                gen_position_ids,
                adarms_cond,
                fa2_unmasked_eligible,
            )
        else:
            # Standard cached forward
            gen_output = flow_model._read_suffix(
                und_context=und_context,
                und_cache=und_cache,
                gen_tokens=gen_tokens,
                gen_input_mask=gen_input_mask,
                gen_position_ids=gen_position_ids,
                adarms_cond=adarms_cond,
                fa2_unmasked_eligible=fa2_unmasked_eligible,
            )

        action_start = 1 if uses_gen_state(getattr(flow_model.config, "state_input_mode", "gen")) else 0
        pred_velocity = flow_model._project_action_output(gen_output[:, action_start:, :])
        actions = actions + dt * pred_velocity
        time += dt
        step_idx += 1

    attn_results["action_pred"] = actions
    return attn_results


def _forward_gen_with_attention(
    flow_model,
    und_model,
    und_context,
    und_cache,
    gen_tokens,
    gen_input_mask,
    gen_position_ids,
    adarms_cond,
    target_layers,
) -> dict:
    """Run generation forward with manual attention for target layers, return attention weights."""
    from enactive.modeling.models.layerwise.action_flow.flow_matching_generator import make_attn_mask, repeat_kv

    und_pad_mask = und_context["und_pad_mask"]
    und_pad_mask.shape[1]
    gen_len = gen_tokens.shape[1]

    # Build attention mask
    und_attn_mask = und_pad_mask[:, None, :].expand(-1, gen_len, -1).clone()
    gen_ar = torch.zeros_like(gen_input_mask)
    gen_ar[:, 0] = 1
    gen_attn_mask = make_attn_mask(gen_input_mask, gen_ar)
    full_mask = torch.cat([und_attn_mask, gen_attn_mask], dim=-1)

    decoder = flow_model._decoder()
    gen_position_embeddings = decoder.rotary_embeddings(
        flow_model.generator_model,
        gen_tokens,
        gen_position_ids,
    )
    gen_hidden = gen_tokens

    attn_weights_dict = {}

    for layer_idx, (gen_layer, (und_k, und_v)) in enumerate(
        zip(decoder.layers(flow_model.generator_model), und_cache, strict=True)
    ):
        gen_residual = gen_hidden
        use_split_adarms = flow_model._use_split_adarms()
        if use_split_adarms:
            if flow_model.adarms_input_proj is None or flow_model.adarms_post_proj is None:
                raise RuntimeError("adarms_layout='split_per_norm' requires split adarms projections.")
            gen_normed, gate_attn = flow_model._apply_split_adarms(
                gen_hidden,
                flow_model.adarms_input_proj[layer_idx](adarms_cond),
                eps=flow_model._split_norm_eps(gen_layer),
            )
            q_s, k_s, v_s = decoder.compute_qkv_from_normed(
                gen_layer,
                gen_normed,
                gen_position_embeddings,
            )
            scale_ffn = shift_ffn = gate_ffn = None
        else:
            scale_attn, shift_attn, gate_attn, scale_ffn, shift_ffn, gate_ffn = flow_model._fused_adarms_chunks(
                layer_idx, adarms_cond
            )
            q_s, k_s, v_s = flow_model._compute_qkv(
                gen_layer,
                gen_hidden,
                gen_position_embeddings,
                adarms_scale=scale_attn,
                adarms_shift=shift_attn,
            )

        k_all = torch.cat([und_k, k_s], dim=2)
        v_all = torch.cat([und_v, v_s], dim=2)

        num_key_value_groups = flow_model._decoder().num_key_value_groups(gen_layer)
        k_expanded = repeat_kv(k_all, num_key_value_groups)
        v_expanded = repeat_kv(v_all, num_key_value_groups)

        if layer_idx in target_layers:
            # Manual attention computation
            scale = 1.0 / math.sqrt(q_s.shape[-1])
            scores = torch.matmul(q_s, k_expanded.transpose(-2, -1)) * scale
            attn_bias = torch.zeros_like(scores)
            attn_bias.masked_fill_(~full_mask[:, None, :, :], torch.finfo(scores.dtype).min)
            scores = scores + attn_bias
            weights = torch.softmax(scores.float(), dim=-1).to(scores.dtype)
            attn_weights_dict[layer_idx] = weights.detach().cpu()

            attn_output = torch.matmul(weights, v_expanded)
            attn_output = attn_output.transpose(1, 2).contiguous()
        else:
            attn_output = flow_model._suffix_attention(gen_layer, q_s, k_all, v_all, full_mask)

        attn_output = attn_output.reshape(gen_hidden.shape[0], gen_len, -1)
        if use_split_adarms:
            gen_hidden = gen_residual + gate_attn.unsqueeze(1) * decoder.raw_attention_output(gen_layer, attn_output)
            residual2 = gen_hidden
            pre_ffn, gate_ffn_split = flow_model._apply_split_adarms(
                gen_hidden,
                flow_model.adarms_post_proj[layer_idx](adarms_cond),
                eps=flow_model._split_norm_eps(gen_layer),
            )
            gen_hidden = residual2 + gate_ffn_split.unsqueeze(1) * decoder.raw_mlp(gen_layer, pre_ffn)
        else:
            gen_hidden = gen_residual + gate_attn.unsqueeze(1) * decoder.attention_output(gen_layer, attn_output)
            pre_ffn = decoder.post_attention_norm(gen_layer, gen_hidden)
            pre_ffn = pre_ffn * (1 + scale_ffn.unsqueeze(1)) + shift_ffn.unsqueeze(1)
            gen_hidden = gen_hidden + gate_ffn.unsqueeze(1) * decoder.mlp(gen_layer, pre_ffn)

    return attn_weights_dict


def _get_gen_output_from_manual_forward(
    flow_model,
    und_model,
    und_context,
    und_cache,
    gen_tokens,
    gen_input_mask,
    gen_position_ids,
    adarms_cond,
    fa2_unmasked_eligible,
) -> torch.Tensor:
    """Run generation forward without attention extraction (for velocity prediction)."""
    return flow_model._read_suffix(
        und_context=und_context,
        und_cache=und_cache,
        gen_tokens=gen_tokens,
        gen_input_mask=gen_input_mask,
        gen_position_ids=gen_position_ids,
        adarms_cond=adarms_cond,
        fa2_unmasked_eligible=fa2_unmasked_eligible,
    )


# =====================================================================
# Attention Analysis
# =====================================================================


def analyze_attention_by_segment(
    attn_weights: torch.Tensor,
    segments: dict[int, str],
    und_len: int,
    gen_len: int,
) -> dict:
    """按 segment 类型聚合 attention weights，支持 hist_action 段。"""
    avg_weights = attn_weights.float().mean(dim=(0, 1))  # [gen_len, total_len]

    und_attn = avg_weights[:, :und_len]
    gen_attn = avg_weights[:, und_len:]

    segment_types = ["image", "video", "hist_action", "cot", "text"]
    segment_attn = {}
    segment_counts = {}

    for seg_type in segment_types:
        positions = [p for p, t in segments.items() if t == seg_type and p < und_len]
        if positions:
            mask = torch.tensor(positions, dtype=torch.long)
            seg_weight = und_attn[:, mask].sum(dim=-1).mean().item()
            segment_attn[seg_type] = seg_weight
            segment_counts[seg_type] = len(positions)
        else:
            segment_attn[seg_type] = 0.0
            segment_counts[seg_type] = 0

    self_attn_total = gen_attn.sum(dim=-1).mean().item()
    cross_attn_total = und_attn.sum(dim=-1).mean().item()

    # Per-token attention
    segment_attn_per_token = {}
    for seg_type in segment_types:
        if segment_counts[seg_type] > 0:
            segment_attn_per_token[seg_type] = segment_attn[seg_type] / segment_counts[seg_type]
        else:
            segment_attn_per_token[seg_type] = 0.0

    # Attention entropy (per generation token) measures dispersion.
    # Higher entropy = more dispersed, lower = more concentrated
    eps = 1e-10
    und_attn_clamped = und_attn.clamp(min=eps)
    entropy_per_gen = -(und_attn_clamped * und_attn_clamped.log()).sum(dim=-1)
    mean_entropy = entropy_per_gen.mean().item()
    max_possible_entropy = math.log(und_len) if und_len > 0 else 1.0
    normalized_entropy = mean_entropy / max_possible_entropy  # 0=fully concentrated, 1=uniform

    # Per-action-step attention: generation=[state, act0, act1, ..., act31]
    # Check if later action tokens attend differently from earlier ones
    action_attn_by_step = {}
    for step_i in range(gen_len):
        step_und_attn = avg_weights[step_i, :und_len]
        step_attn_by_seg = {}
        for seg_type in segment_types:
            positions = [p for p, t in segments.items() if t == seg_type and p < und_len]
            if positions:
                step_attn_by_seg[seg_type] = step_und_attn[positions].sum().item()
            else:
                step_attn_by_seg[seg_type] = 0.0
        action_attn_by_step[step_i] = step_attn_by_seg

    return {
        "segment_attn_total": segment_attn,
        "segment_counts": segment_counts,
        "segment_attn_per_token": segment_attn_per_token,
        "self_attn_total": self_attn_total,
        "cross_attn_total": cross_attn_total,
        "attention_entropy": mean_entropy,
        "normalized_entropy": normalized_entropy,
        "action_attn_by_step": action_attn_by_step,
        "und_len": und_len,
        "gen_len": gen_len,
    }


def compute_trajectory_metrics(pred_actions, gt_actions) -> dict:
    """计算轨迹质量指标（与 eval_trained_data.py 一致，使用 body-to-world 变换）。"""
    from enactive.core.geometry.action import relative_action_to_trajectory

    if gt_actions is None:
        return {"fde": None, "ade": None, "yaw_err_last16": None}

    pred = pred_actions[0].float().cpu().numpy()  # [H, D]
    gt = gt_actions[0].float().cpu().numpy()

    H = min(pred.shape[0], gt.shape[0])
    pred, gt = pred[:H], gt[:H]

    # Body-to-world trajectory (accounts for yaw rotation)
    init_pose = np.array([0, 0, 0, 0], dtype=np.float64)
    pred_traj = relative_action_to_trajectory(init_pose, pred[:, :4], degree=True)  # [H, 4]
    gt_traj = relative_action_to_trajectory(init_pose, gt[:, :4], degree=True)

    displacements = np.linalg.norm(pred_traj[:, :2] - gt_traj[:, :2], axis=1)
    ade = float(np.mean(displacements))
    fde = float(displacements[-1])

    # Yaw error (last 16 steps)
    yaw_err = np.abs(pred_traj[:, 3] - gt_traj[:, 3])
    yaw_err_last16 = float(np.mean(yaw_err[max(0, H - 16) :]))

    return {"fde": fde, "ade": ade, "yaw_err_last16": yaw_err_last16}


def classify_sample(metrics: dict) -> str:
    """Classify sample quality based on FDE."""
    fde = metrics.get("fde")
    if fde is None:
        return "unknown"
    if fde < 0.3:
        return "good"
    elif fde < 0.6:
        return "medium"
    else:
        return "bad"


# =====================================================================
# Reporting & Visualization
# =====================================================================


def print_report(all_results: list[dict], target_layers: list[int]):
    """打印汇总报告"""
    print("\n" + "=" * 90)
    print("Eval-Time generator Attention Analysis Report")
    print("=" * 90)

    # Group by quality
    groups = defaultdict(list)
    for r in all_results:
        groups[r["quality"]].append(r)

    print(f"\n样本分布: {len(all_results)} total")
    for q in ["good", "medium", "bad", "unknown"]:
        if q in groups:
            print(f"  {q}: {len(groups[q])} samples")

    for denoise_step in sorted(set(s for r in all_results for s in r["attention"].keys())):
        print(f"\n{'=' * 80}")
        print(f"Denoising Step {denoise_step} (t={all_results[0]['attention'][denoise_step]['time']:.2f})")
        print(f"{'=' * 80}")

        for layer_idx in target_layers:
            print(f"\n  --- Layer {layer_idx} ---")

            # Compare good vs bad
            for quality in ["good", "medium", "bad"]:
                samples = groups.get(quality, [])
                if not samples:
                    continue

                layer_results = []
                for s in samples:
                    step_data = s["attention"].get(denoise_step, {})
                    analysis = step_data.get("analysis", {})
                    if layer_idx in analysis:
                        layer_results.append(analysis[layer_idx])

                if not layer_results:
                    continue

                n = len(layer_results)
                avg_seg = defaultdict(float)
                avg_per_tok = defaultdict(float)
                avg_entropy = 0.0
                avg_self = 0.0
                avg_cross = 0.0

                for r in layer_results:
                    for k, v in r["segment_attn_total"].items():
                        avg_seg[k] += v
                    for k, v in r["segment_attn_per_token"].items():
                        avg_per_tok[k] += v
                    avg_entropy += r["normalized_entropy"]
                    avg_self += r["self_attn_total"]
                    avg_cross += r["cross_attn_total"]

                for k in avg_seg:
                    avg_seg[k] /= n
                    avg_per_tok[k] /= n
                avg_entropy /= n
                avg_self /= n
                avg_cross /= n

                total = avg_self + avg_cross
                print(f"\n    [{quality.upper()}] ({n} samples) | entropy={avg_entropy:.3f}")
                print(f"    Cross->und: {avg_cross / total * 100:.1f}% | Self: {avg_self / total * 100:.1f}%")
                print(f"    {'Segment':<14} {'Tokens':>6} {'%Cross':>8} {'PerToken':>10}")
                print(f"    {'-' * 40}")
                for seg_type in sorted(avg_seg, key=lambda x: -avg_seg[x]):
                    if avg_seg[seg_type] == 0:
                        continue
                    pct = avg_seg[seg_type] / avg_cross * 100 if avg_cross > 0 else 0
                    print(f"    {seg_type:<14} {'-':>6} {pct:>7.1f}% {avg_per_tok[seg_type]:>10.6f}")

    # Attention trend by action step (for bad samples)
    print(f"\n{'=' * 80}")
    print("Action Step Attention Trend (bad samples, last layer)")
    print(f"{'=' * 80}")
    bad_samples = groups.get("bad", [])
    if bad_samples and target_layers:
        last_layer = target_layers[-1]
        first_denoise = sorted(set(s for r in all_results for s in r["attention"].keys()))[0]
        _print_action_step_trend(bad_samples, first_denoise, last_layer)

    # Anomaly detection
    print(f"\n{'=' * 80}")
    print("Anomaly Detection")
    print(f"{'=' * 80}")
    _detect_anomalies(all_results, target_layers)


def _print_action_step_trend(samples, denoise_step, layer_idx):
    """打印 bad 样本中各 action step 的注意力变化趋势。"""
    all_step_data = []
    for s in samples:
        step_data = s["attention"].get(denoise_step, {})
        analysis = step_data.get("analysis", {})
        if layer_idx in analysis:
            all_step_data.append(analysis[layer_idx]["action_attn_by_step"])

    if not all_step_data:
        print("  No data available")
        return

    # Average across samples
    gen_len = max(max(d.keys()) for d in all_step_data) + 1
    seg_types = ["image", "video", "hist_action", "text"]

    print(f"  Step | {'image':>8} {'video':>8} {'hist_act':>8} {'text':>8}")
    print(f"  {'-' * 45}")

    for step_i in [0, 7, 15, 23, 31]:
        if step_i >= gen_len:
            continue
        avg_by_seg = defaultdict(float)
        count = 0
        for d in all_step_data:
            if step_i in d:
                for k, v in d[step_i].items():
                    avg_by_seg[k] += v
                count += 1
        if count == 0:
            continue
        for k in avg_by_seg:
            avg_by_seg[k] /= count
        label = "state" if step_i == 0 else f"act_{step_i - 1:02d}"
        vals = [f"{avg_by_seg.get(s, 0):.4f}" for s in seg_types]
        print(f"  {label:<6}| {'  '.join(vals)}")


def _detect_anomalies(all_results, target_layers):
    """检测注意力异常模式。"""
    anomalies = []

    for r in all_results:
        sample_id = r["sample_id"]
        for denoise_step, step_data in r["attention"].items():
            for layer_idx, analysis in step_data.get("analysis", {}).items():
                # 1. Entropy too low (abnormal concentration)
                if analysis["normalized_entropy"] < 0.3:
                    anomalies.append(
                        f"  [LOW_ENTROPY] Sample {sample_id}, step {denoise_step}, layer {layer_idx}: "
                        f"entropy={analysis['normalized_entropy']:.3f} — attention 异常集中"
                    )

                # 2. Entropy too high (dispersed/uniform)
                if analysis["normalized_entropy"] > 0.85:
                    anomalies.append(
                        f"  [HIGH_ENTROPY] Sample {sample_id}, step {denoise_step}, layer {layer_idx}: "
                        f"entropy={analysis['normalized_entropy']:.3f} — attention 过于分散"
                    )

                # 3. hist_action attention is zero (model ignoring history)
                hist_pct = 0
                cross = analysis["cross_attn_total"]
                if cross > 0:
                    hist_pct = analysis["segment_attn_total"].get("hist_action", 0) / cross * 100
                if analysis["segment_counts"].get("hist_action", 0) > 0 and hist_pct < 1.0:
                    anomalies.append(
                        f"  [HIST_IGNORED] Sample {sample_id}, step {denoise_step}, layer {layer_idx}: "
                        f"hist_action attention={hist_pct:.1f}% — 历史动作被忽略"
                    )

                # 4. Self-attention dominates (generator not using understanding context)
                total = analysis["self_attn_total"] + analysis["cross_attn_total"]
                if total > 0 and analysis["self_attn_total"] / total > 0.8:
                    anomalies.append(
                        f"  [SELF_DOMINANT] Sample {sample_id}, step {denoise_step}, layer {layer_idx}: "
                        f"self_attn={analysis['self_attn_total'] / total * 100:.1f}% — generator 过度依赖自身"
                    )

    if anomalies:
        for a in anomalies:
            print(a)
    else:
        print("  No anomalies detected.")


def save_attention_heatmap(attn_weights, segments, und_len, gen_len, layer_idx, denoise_step, sample_id, output_dir):
    """保存 attention heatmap。"""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[warn] matplotlib not available, skipping plots")
        return

    avg = attn_weights[0].float().mean(dim=0).numpy()  # [gen_len, total_len]
    und_attn = avg[:, :und_len]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 8), gridspec_kw={"height_ratios": [3, 1]})

    # Top: heatmap
    im = ax1.imshow(und_attn, aspect="auto", cmap="hot", interpolation="nearest")
    ax1.set_ylabel("Generation Token (state + act_0..31)")
    ax1.set_title(f"Sample {sample_id} | Layer {layer_idx} | Denoise Step {denoise_step}")
    plt.colorbar(im, ax=ax1, label="Attention Weight")

    # Color segments on x-axis
    seg_colors = {"image": "blue", "video": "cyan", "hist_action": "orange", "cot": "green", "text": "gray"}
    for pos, seg_type in segments.items():
        if pos < und_len:
            ax1.axvline(x=pos, color=seg_colors.get(seg_type, "gray"), alpha=0.03, linewidth=0.5)

    # Bottom: per-segment attention mass by action step
    seg_types_plot = [
        s for s in ["image", "video", "hist_action", "cot", "text"] if any(v == s for v in segments.values())
    ]
    for seg_type in seg_types_plot:
        positions = [p for p, t in segments.items() if t == seg_type and p < und_len]
        if positions:
            step_attn = [und_attn[i, positions].sum() for i in range(gen_len)]
            ax2.plot(step_attn, label=seg_type, color=seg_colors[seg_type])

    ax2.set_xlabel("Generation Token Index")
    ax2.set_ylabel("Attention Mass")
    ax2.legend(fontsize=8)
    ax2.set_title("Per-Segment Attention by Action Step")

    plt.tight_layout()
    path = os.path.join(output_dir, f"attn_s{sample_id}_L{layer_idx}_d{denoise_step}.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  [plot] Saved: {path}")


# =====================================================================
# Main
# =====================================================================


def main():
    args = parse_args()
    target_layers = [int(x) for x in args.layers.split(",")]
    target_denoise_steps = [int(x) for x in args.denoise_steps.split(",")]
    os.makedirs(args.output_dir, exist_ok=True)

    # Load model
    model, dtype = load_model(args.checkpoint, args.device)
    flow_model = model.generator.flow_model

    # Load data
    vla_dataset, collator, processor = load_eval_dataloader(model, args.checkpoint, args)
    from enactive.runtime.inference.navigation.normalization import MetadataNormalizer

    normalizer = MetadataNormalizer(
        resolve_metadata_path(args.checkpoint, args.metadata),
        device=args.device,
        dtype=torch.bfloat16 if "cuda" in args.device else torch.float32,
        trajectory_representation=getattr(model.config, "trajectory_representation", "step_delta"),
        reduce_action_horizon_stats=resolve_reduce_action_horizon_stats(
            args.checkpoint,
        ),
    )

    # Determine which samples to analyze
    from enactive.data.common.dataloaders import is_streaming_vla_dataset

    streaming_dataset = is_streaming_vla_dataset(vla_dataset)
    if streaming_dataset:
        if args.sample_ids:
            print("[warn] --sample_ids ignored for streaming sharded trajectory; taking samples sequentially.")
        indices = list(range(min(args.num_samples, len(vla_dataset))))
    elif args.sample_ids:
        indices = [int(x) for x in args.sample_ids.split(",")]
    else:
        np.random.seed(42)
        indices = np.random.choice(
            len(vla_dataset), size=min(args.num_samples, len(vla_dataset)), replace=False
        ).tolist()

    print(f"\n[info] Analyzing {len(indices)} samples: {indices}")
    print(f"[info] Target layers: {target_layers}")
    print(f"[info] Target denoise steps: {target_denoise_steps}")
    print(f"[info] Num inference steps: {args.num_inference_steps}")

    if streaming_dataset:
        test_loader = DataLoader(vla_dataset, batch_size=1, shuffle=False, collate_fn=collator, num_workers=0)
    else:
        test_subset = Subset(vla_dataset, indices)
        test_loader = DataLoader(test_subset, batch_size=1, shuffle=False, collate_fn=collator, num_workers=0)

    all_results = []

    for i, batch in enumerate(test_loader):
        if i >= len(indices):
            break
        sample_id = indices[i]
        print(f"\n{'=' * 70}")
        print(f"Sample {sample_id} ({i + 1}/{len(indices)})")
        print(f"{'=' * 70}")

        device = args.device

        # Move to device
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        pixel_values = batch.get("pixel_values")
        if pixel_values is not None:
            pixel_values = pixel_values.to(device=device, dtype=dtype)
        pixel_values_videos = batch.get("pixel_values_videos")
        if pixel_values_videos is not None:
            pixel_values_videos = pixel_values_videos.to(device=device, dtype=dtype)
        image_grid_thw = batch.get("image_grid_thw")
        if image_grid_thw is not None:
            image_grid_thw = image_grid_thw.to(device)
        video_grid_thw = batch.get("video_grid_thw")
        if video_grid_thw is not None:
            video_grid_thw = video_grid_thw.to(device)

        action_input = batch.get("action_input", {})
        action_input_device = {}
        for k, v in action_input.items():
            if isinstance(v, torch.Tensor):
                action_input_device[k] = v.to(device)
            else:
                action_input_device[k] = v
        action_input = BatchFeature(action_input_device)

        gt_actions = action_input.get("action")
        past_actions = action_input.get("past_actions")

        instruction = batch.get("instruction", [""])[0]
        print(f"  Instruction: {instruction}")

        # Segment understanding tokens before embedding.
        segments = segment_und_tokens_hist(input_ids, processor)
        seg_counts = defaultdict(int)
        for s in segments.values():
            seg_counts[s] += 1
        print(f"  Understanding length: {input_ids.shape[1]}")
        for seg_type, count in sorted(seg_counts.items(), key=lambda x: -x[1]):
            print(f"    {seg_type}: {count} tokens")

        # Build understanding context: replicate build_understander_condition logic for
        # full_cot_hist_act so we get both the context and final input_ids.
        with torch.no_grad():
            condition_result = model.build_understander_condition(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw,
                past_actions=past_actions,
            )
            nav_emb = condition_result["understander_condition"]
            # nav_emb is already a BatchFeature from the understander runtime.
            if isinstance(nav_emb, BatchFeature):
                und_context = nav_emb
            elif isinstance(nav_emb, dict):
                und_context = BatchFeature(nav_emb)
            else:
                und_context = flow_model._get_und_context(nav_emb)

        actual_und_len = und_context["inputs_embeds"].shape[1]
        print(f"  Actual understanding length (after hist injection): {actual_und_len}")

        # Re-segment if hist tokens were injected into the understanding stream.
        if actual_und_len != len(segments):
            orig_len = len(segments)
            new_segments = {}
            vision_end_id = processor.tokenizer.convert_tokens_to_ids("<|vision_end|>")
            ids_list = input_ids[0].tolist()
            positions = [j for j, tid in enumerate(ids_list) if tid == vision_end_id]
            inject_pos = positions[-1] + 1 if positions else 0
            num_hist = actual_und_len - orig_len

            for pos, seg in segments.items():
                if pos < inject_pos:
                    new_segments[pos] = seg
                else:
                    new_segments[pos + num_hist] = seg
            for h in range(num_hist):
                new_segments[inject_pos + h] = "hist_action"
            segments = new_segments
            seg_counts = defaultdict(int)
            for s in segments.values():
                seg_counts[s] += 1
            print("  Segments after hist injection:")
            for seg_type, count in sorted(seg_counts.items(), key=lambda x: -x[1]):
                print(f"    {seg_type}: {count} tokens")

        # Build state for generator
        state = action_input.get("state")
        if state is None:
            # Fallback: build zero state
            state_dim = flow_model.state_proj.in_features
            state = torch.zeros(1, 1, state_dim, device=device, dtype=dtype)
        elif state.ndim == 2:
            state = state.unsqueeze(0)
        state = state.to(device=device, dtype=dtype)

        # Extract attention during inference
        print(f"  Extracting attention (layers={target_layers}, denoise_steps={target_denoise_steps})...")
        with torch.no_grad():
            results = extract_attention_cached_inference(
                flow_model,
                und_context,
                state,
                num_inference_steps=args.num_inference_steps,
                target_layers=target_layers,
                target_denoise_steps=target_denoise_steps,
            )

        # Analyze attention per denoise step & layer
        sample_attention = {}
        for denoise_step, step_data in results.items():
            if denoise_step == "action_pred":
                continue
            analysis = {}
            for layer_idx, weights in step_data["weights"].items():
                a = analyze_attention_by_segment(
                    weights,
                    segments,
                    step_data["und_len"],
                    step_data["gen_len"],
                )
                analysis[layer_idx] = a

                if args.save_plots:
                    save_attention_heatmap(
                        weights,
                        segments,
                        step_data["und_len"],
                        step_data["gen_len"],
                        layer_idx,
                        denoise_step,
                        sample_id,
                        args.output_dir,
                    )

            sample_attention[denoise_step] = {
                "time": step_data["time"],
                "analysis": analysis,
            }

        # Trajectory metrics
        action_pred = results["action_pred"]
        action_pred_eval = normalizer.denormalize_action_pred(action_pred[..., :4])
        gt_actions_eval = normalizer.denormalize_action_pred(gt_actions[..., :4]) if gt_actions is not None else None
        traj_metrics = compute_trajectory_metrics(action_pred_eval, gt_actions_eval)
        quality = classify_sample(traj_metrics)
        print(
            f"  FDE={traj_metrics['fde']:.4f}, ADE={traj_metrics['ade']:.4f}, "
            f"yaw_err_last16={traj_metrics.get('yaw_err_last16', 'N/A')}, quality={quality}"
        )

        all_results.append(
            {
                "sample_id": sample_id,
                "instruction": instruction,
                "traj_metrics": traj_metrics,
                "quality": quality,
                "attention": sample_attention,
            }
        )

    # Print report
    print_report(all_results, target_layers)

    # Save results (JSON-serializable subset)
    results_path = os.path.join(args.output_dir, "eval_attention_analysis.json")
    serializable = []
    for r in all_results:
        entry = {
            "sample_id": r["sample_id"],
            "instruction": r["instruction"],
            "traj_metrics": r["traj_metrics"],
            "quality": r["quality"],
        }
        attn_summary = {}
        for ds, step_data in r["attention"].items():
            layer_summaries = {}
            for li, analysis in step_data.get("analysis", {}).items():
                layer_summaries[str(li)] = {
                    "segment_attn_total": analysis["segment_attn_total"],
                    "segment_counts": analysis["segment_counts"],
                    "segment_attn_per_token": analysis["segment_attn_per_token"],
                    "self_attn_total": analysis["self_attn_total"],
                    "cross_attn_total": analysis["cross_attn_total"],
                    "normalized_entropy": analysis["normalized_entropy"],
                }
            attn_summary[str(ds)] = {"time": step_data["time"], "layers": layer_summaries}
        entry["attention"] = attn_summary
        serializable.append(entry)

    with open(results_path, "w") as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False)
    print(f"\n[save] Results saved to: {results_path}")


if __name__ == "__main__":
    main()
