#!/usr/bin/env python3
"""
分析 action-flow generator 在 prefix/suffix attention 中对 understanding 各部分（图像/CoT/坐标/prompt）的注意力分布。
运行: cd <repo> && uv run python tools/model_interpretability/enactive_action_flow_analyze_attention.py --checkpoint <ckpt_path>
"""

import argparse
import ast
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from transformers import AutoProcessor, BatchFeature
from enactive.core.checkpoint.metadata import find_checkpoint_metadata_paths

# ── paths ──────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.dirname(__file__))

from enactive.core.prompt.context_mix import resolve_context_mix_for_inference
from enactive.runtime.inference.navigation.checkpoint_runtime import resolve_reduce_action_horizon_stats
from enactive.runtime.inference.navigation.history_bounds import history_action_bounds_from_normalizer
from enactive.runtime.inference.navigation.normalization import MetadataNormalizer
from enactive.modeling.models.common.state_input import (
    normalize_state_input_mode,
    uses_und_state,
)
from enactive.core.prompt.state import format_discrete_state_prompt
from enactive.modeling.components.visual_memory import resolve_visual_memory_type
from enactive_analyze_eval_attention import resolve_prompt_path, segment_und_tokens_hist
from enactive_visualize_generator_attention import _build_clean_vlm_inputs
from sample_sources import (
    closed_loop_frame_paths as _closed_loop_frame_paths,
    parse_snapshot_scalar as _parse_scalar_field,
    select_closed_loop_snapshot_paths as _pick_closed_loop_txt_paths,
    snapshot_episode_id as _episode_id_from_snapshot_dir,
)

VLA_DATASET_PATH = os.path.join(PROJECT_ROOT, "datasets/InternData-N1/exp/VLN-CE-r2r")
PROMPT_PATH = os.path.join(PROJECT_ROOT, "scripts/configs/prompts/cot_8img.py")
VLA_DATA_CONFIG_NAME = "enactive_ce"
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs/model_analysis/action_flow_attention_analysis")

# Qwen3-VL special token IDs
IMAGE_TOKEN_ID = 151655  # <|image_pad|>
VIDEO_TOKEN_ID = 151656  # <|video_pad|>


def parse_args():
    p = argparse.ArgumentParser(description="Analyze generator attention patterns in Pi-like prefix/suffix attention")
    p.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint")
    p.add_argument("--device", type=str, default="cpu", help="Device (cpu or cuda)")
    p.add_argument(
        "--source",
        choices=("dataset", "closed_loop"),
        default="dataset",
        help="dataset uses the archived dataset loader; closed_loop reads saved eval_canary snapshots.",
    )
    p.add_argument("--closed_loop_dir", type=str, default="", help="Required when --source closed_loop.")
    p.add_argument("--steps", default="auto", help="closed_loop only: auto or episode:step / infer_*.txt list.")
    p.add_argument("--num_samples", type=int, default=5, help="Number of samples to analyze")
    p.add_argument("--output_dir", type=str, default=OUTPUT_DIR)
    p.add_argument(
        "--layers",
        type=str,
        default="0,6,13,20,27",
        help="Comma-separated layer indices to visualize (default: 0,6,13,20,27)",
    )
    p.add_argument("--save_plots", action="store_true", help="Save attention heatmap plots")
    p.add_argument(
        "--context_mix",
        type=str,
        default=os.environ.get("UNDERSTANDER_CONTEXT_MIX", "cot_only=1.0"),
        help="Analysis context using training/eval vocabulary; exactly one mode must be positive.",
    )
    return p.parse_args()


def _parse_list_field(text: str, key: str) -> list | None:
    match = re.search(rf"^{re.escape(key)}:\s*(\[.*?\])\s*$", text, flags=re.MULTILINE)
    if not match:
        return None
    try:
        value = ast.literal_eval(match.group(1))
    except (SyntaxError, ValueError):
        return None
    return value if isinstance(value, list) else None


def _parse_table_block(text: str, key: str) -> list[list[float]]:
    marker = f"[{key}]"
    if marker not in text:
        return []
    tail = text.split(marker, 1)[1].split("\n[", 1)[0]
    rows: list[list[float]] = []
    for line in tail.splitlines()[1:]:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        try:
            rows.append([float(v) for v in parts[1:5]])
        except ValueError:
            continue
    return rows


def _find_action_tokenizer_config(checkpoint_path: str) -> str | None:
    for candidate in (
        Path(checkpoint_path) / "action_tokenizer_config.json",
        Path(checkpoint_path).parent / "action_tokenizer_config.json",
    ):
        if candidate.exists():
            return str(candidate)
    return None


def _restore_history_action_bounds(model, checkpoint_path: str, dtype: torch.dtype, device: str) -> None:
    metadata_path, _ = find_checkpoint_metadata_paths(checkpoint_path)
    if not metadata_path:
        return
    normalizer = MetadataNormalizer(
        metadata_path,
        device=device,
        dtype=torch.float32 if device == "cpu" else dtype,
        reduce_action_horizon_stats=resolve_reduce_action_horizon_stats(checkpoint_path),
    )
    flow_model = getattr(getattr(model, "generator", None), "flow_model", None)
    action_dim = int(getattr(flow_model, "action_dim", 4) or 4)
    action_min, action_max = history_action_bounds_from_normalizer(normalizer, action_dim=action_dim)
    if flow_model is None:
        return
    try:
        target_device = next(flow_model.parameters()).device
    except StopIteration:
        target_device = torch.device(device)
    action_min = action_min.to(device=target_device)
    action_max = action_max.to(device=target_device)
    for name, value in (("action_min", action_min), ("action_max", action_max)):
        buffers = getattr(flow_model, "_buffers", {})
        if name in buffers:
            buffers[name] = value
        elif hasattr(flow_model, name):
            setattr(flow_model, name, value)
        else:
            flow_model.register_buffer(name, value)


def _attach_action_tokenizer_if_available(
    model, processor, checkpoint_path: str, dtype: torch.dtype, device: str
) -> None:
    tok_cfg_path = _find_action_tokenizer_config(checkpoint_path)
    if not tok_cfg_path:
        return
    from enactive.modeling.components.fast_tokenizer import load_action_tokenizer

    action_tok = load_action_tokenizer(tok_cfg_path)
    num_added = action_tok.add_tokens_to_tokenizer(processor.tokenizer)
    understander_processor = getattr(model, "understander_processor", None)
    if understander_processor is not None and getattr(understander_processor, "tokenizer", None) is not None:
        num_added = max(num_added, action_tok.add_tokens_to_tokenizer(understander_processor.tokenizer))
    if num_added > 0 and hasattr(model, "understander"):
        model.understander.resize_token_embeddings(len(processor.tokenizer))
    model.set_action_tokenizer(action_tok)
    _restore_history_action_bounds(model, checkpoint_path, dtype=dtype, device=device)
    print(f"[load] action tokenizer loaded for closed_loop attention (+{num_added} tokens)")


def _load_closed_loop_samples(args, flow_model, dtype):
    if not args.closed_loop_dir:
        raise ValueError("--source closed_loop requires --closed_loop_dir")
    paths = _pick_closed_loop_txt_paths(args.closed_loop_dir, args.steps, args.num_samples)
    samples = []
    device = args.device
    for i, txt_path in enumerate(paths):
        text = txt_path.read_text(errors="ignore")
        instruction = _parse_scalar_field(text, "instruction")
        episode = _parse_scalar_field(text, "episode_id") or _episode_id_from_snapshot_dir(txt_path.parent)
        step_s = _parse_scalar_field(text, "step_id")
        step = int(step_s) if step_s.isdigit() else i
        understander_indices = [
            int(x)
            for x in (_parse_list_field(text, "understander_indices") or [])
            if str(x).strip().lstrip("-").isdigit()
        ]
        frame_paths = _closed_loop_frame_paths(txt_path, understander_indices)
        if not frame_paths:
            print(
                f"[warn] skip closed-loop snapshot without real understander frames: {txt_path}. "
                "Rerun closed-loop after the frame-saving patch."
            )
            continue
        state_dim = flow_model.state_proj.in_features
        state = torch.zeros(1, 1, state_dim, device=device, dtype=dtype)
        state_norm = _parse_list_field(text, "state_norm") or []
        for j, value in enumerate(state_norm[: min(4, state_dim)]):
            state[0, 0, j] = float(value)
        past_rows = _parse_table_block(text, "past_actions_interp_16")
        past_actions = torch.tensor(past_rows, device=device, dtype=dtype).unsqueeze(0) if past_rows else None
        if understander_indices:
            gaps = np.asarray(understander_indices, dtype=np.int64) - int(understander_indices[-1])
        else:
            gaps = np.arange(len(frame_paths), dtype=np.int64) - int(len(frame_paths) - 1)
        samples.append(
            {
                "sample_id": f"cl_ep{episode}_step{step:05d}",
                "instruction": instruction,
                "pil_images": [Image.open(path).convert("RGB") for path in frame_paths],
                "state": state,
                "past_actions": past_actions,
                "visual_memory_pose_delta": torch.zeros((1, len(frame_paths), 4), dtype=torch.float32),
                "visual_memory_frame_gaps": torch.from_numpy(gaps).long().unsqueeze(0),
                "source_path": str(txt_path),
            }
        )
    if not samples:
        raise RuntimeError(
            f"No usable closed-loop samples with real understander frames under {args.closed_loop_dir}. "
            "Do not use old outputs where only infer_*.png exists."
        )
    return samples


def load_model(checkpoint_path: str, device: str):
    from enactive.modeling.models.common.registry import load_enactive_model

    dtype = torch.bfloat16 if device != "cpu" else torch.float32
    print(f"[load] Loading model from: {checkpoint_path}")
    model = load_enactive_model(checkpoint_path, torch_dtype=dtype)
    model.to(device)
    if device == "cpu":
        model = model.float()
    model.eval()
    print(f"[load] Model type: {type(model).__name__}, device={device}")
    return model, dtype


def load_dataloader(model, checkpoint_path: str, device: str, dtype, context_mix: str):
    from enactive.data.trajectory.map.dataset import LeRobotSingleDataset, EmbodimentTag
    from enactive.data.trajectory.profiles import get_profile_implementation
    from enactive.training.sft.vla_collator import VLACoTrainDataCollator
    from enactive.data.trajectory.map.schema import DatasetMetadata

    processor = AutoProcessor.from_pretrained(checkpoint_path, fix_mistral_regex=True)

    vla_config_cls = get_profile_implementation(VLA_DATA_CONFIG_NAME, provider="canonical_map")
    vla_data_config = vla_config_cls()

    metadata_path, _ = find_checkpoint_metadata_paths(checkpoint_path)
    if not metadata_path:
        raise FileNotFoundError(f"No vla_metadata.json found near checkpoint {checkpoint_path}")
    with open(metadata_path, "r") as f:
        metadatas = json.load(f)
    metadata = DatasetMetadata.model_validate(metadatas["drone"])

    vla_data_config.set_metadata(
        {
            "memory_size": 8,
            "understander_memory_size": 8,
            "generator_memory_size": 1,
            "memory_step": 1,
            "understander_goal_step": 32,
            "image_size": 224,
            "inject_rel_pose_generator": False,
        }
    )

    vla_dataset = LeRobotSingleDataset(
        dataset_path=VLA_DATASET_PATH,
        modality_configs=vla_data_config.modality_configs,
        embodiment_tag=EmbodimentTag.DRONE,
        video_backend="decord",
        transforms=vla_data_config.transforms,
    )
    vla_dataset.transforms.set_metadata(metadata)

    _, _, resolved_prompt_only, _ = resolve_context_mix_for_inference(context_mix)
    vla_collator = VLACoTrainDataCollator(
        processor,
        target_dtype=dtype,
        include_goal_text_labels=True,
        prompt_path=PROMPT_PATH,
        enable_prompt_only_branch_training=resolved_prompt_only,
    )

    dataloader = DataLoader(
        vla_dataset,
        batch_size=1,
        shuffle=True,
        collate_fn=vla_collator,
        num_workers=0,
    )
    return dataloader, processor


def segment_und_tokens(
    input_ids: torch.Tensor,
    processor,
    prompt_len: int | None = None,
) -> dict:
    """
    将 understanding input_ids 分段标注为不同类型。

    Args:
        input_ids: [1, seq_len] 完整序列
        processor: Qwen3-VL processor
        prompt_len: prompt 边界位置。如果提供，则 prompt 之后的 token
            用 tag 和关键词匹配分为 cot / coords；prompt 内的文字一律标记为 text。

    返回 dict: position -> segment_type
    """
    tokenizer = processor.tokenizer
    ids = input_ids[0].tolist()  # [seq_len]

    segments = {}
    # Decode tokens to find segments
    for i, tok_id in enumerate(ids):
        if tok_id == IMAGE_TOKEN_ID:
            segments[i] = "image"
        elif tok_id == VIDEO_TOKEN_ID:
            segments[i] = "video"
        else:
            segments[i] = "text"

    # Try to find CoT / coordinate regions by decoding
    try:
        tokens_str = [tokenizer.decode([t], skip_special_tokens=False) for t in ids]

        coord_keywords = ["forward", "backward", "left", "right", "up", "down", "cm", "degree"]
        in_reason_tag = False
        in_coord_region = False

        for i, tok_str in enumerate(tokens_str):
            # prompt 内的 text token 不做进一步分类
            if prompt_len is not None and i < prompt_len:
                continue

            tok_lower = tok_str.lower().strip()
            if "<reason>" in tok_str or "<|reason|>" in tok_str:
                in_reason_tag = True
                segments[i] = "cot"
                continue
            if "</reason>" in tok_str or "<|/reason|>" in tok_str:
                in_reason_tag = False
                segments[i] = "cot"
                continue
            if "<coords>" in tok_str or "<|coords|>" in tok_str:
                in_coord_region = True
                segments[i] = "coords"
                continue
            if "</coords>" in tok_str or "<|/coords|>" in tok_str:
                in_coord_region = False
                segments[i] = "coords"
                continue

            if segments[i] == "text":
                if in_coord_region or any(kw in tok_lower for kw in coord_keywords):
                    segments[i] = "coords"
                elif in_reason_tag:
                    segments[i] = "cot"
    except Exception:
        pass  # If decoding fails, just use basic image/text segmentation

    return segments


def extract_attention_weights_manual(
    flow_model,
    und_context: BatchFeature,
    gen_tokens: torch.Tensor,
    gen_input_mask: torch.Tensor,
    gen_position_ids: torch.Tensor,
    adarms_cond: torch.Tensor,
    target_layers: list[int],
    und_ar_mask: torch.Tensor | None = None,
) -> dict[int, torch.Tensor]:
    """
    手动计算 Pi-like prefix/suffix attention 权重（不用 SDPA，直接 matmul）。
    只对 target_layers 中的层计算并保存 attention weights。

    Args:
        und_ar_mask: T/T 模式的 per-sample understanding-LM mask。
            prompt 位置=0 (bidirectional)，coords 位置=1 (causal)。
            None 时使用全 bidirectional（F/T 模式）。

    Returns:
        dict[layer_idx] -> attention_weights [B, num_heads, gen_len, und_len+gen_len]
    """
    from enactive.modeling.models.layerwise.action_flow.flow_matching_generator import make_attn_mask, repeat_kv

    und_model = flow_model._ensure_bound()
    decoder = flow_model._decoder()
    und_tokens = und_context["inputs_embeds"]
    und_pad_mask = und_context["und_pad_mask"]

    combined_input_mask = torch.cat([und_pad_mask, gen_input_mask], dim=1)
    if und_ar_mask is not None:
        und_ar = und_ar_mask
    else:
        und_ar = torch.zeros_like(und_pad_mask)
    combined_ar_mask = torch.cat([und_ar, torch.ones_like(gen_input_mask)], dim=1)
    full_mask = make_attn_mask(combined_input_mask, combined_ar_mask)

    # T/T mode: generation stream cannot attend to coords positions
    if und_ar_mask is not None:
        und_len_total = und_tokens.shape[1]
        coords_mask = und_ar_mask.bool()
        full_mask[:, und_len_total:, :und_len_total] &= ~coords_mask[:, None, :]

    und_position_embeddings = decoder.rotary_embeddings(und_model, und_tokens, und_context["position_ids"])
    gen_position_embeddings = decoder.rotary_embeddings(flow_model.generator_model, gen_tokens, gen_position_ids)

    und_hidden = und_tokens
    gen_hidden = gen_tokens
    und_len = und_tokens.shape[1]

    # Pre-process deepstack
    _ds_embeds_raw = und_context.get("deepstack_visual_embeds")
    _ds_mask_raw = und_context.get("visual_pos_masks")
    if _ds_embeds_raw is not None and _ds_mask_raw is not None:
        _ds_mask = _ds_mask_raw.to(device=und_tokens.device)
        _ds_embeds = [e.to(device=und_tokens.device, dtype=und_tokens.dtype) for e in _ds_embeds_raw]
    else:
        _ds_mask = None
        _ds_embeds = None

    attn_weights_dict = {}

    for layer_idx, (und_layer, gen_layer) in enumerate(
        zip(und_model.layers, flow_model.generator_model.layers, strict=True)
    ):
        und_residual = und_hidden
        gen_residual = gen_hidden
        use_split_adarms = bool(flow_model._use_split_adarms())
        if use_split_adarms:
            if flow_model.adarms_input_proj is None or flow_model.adarms_post_proj is None:
                raise RuntimeError("adarms_layout='split_per_norm' requires split adarms projections.")
            gen_normed, gate_attn = flow_model._apply_split_adarms(
                gen_hidden,
                flow_model.adarms_input_proj[layer_idx](adarms_cond),
                eps=flow_model._split_norm_eps(gen_layer),
            )
            scale_attn = shift_attn = scale_ffn = shift_ffn = gate_ffn = None
        else:
            scale_attn, shift_attn, gate_attn, scale_ffn, shift_ffn, gate_ffn = flow_model._fused_adarms_chunks(
                layer_idx, adarms_cond
            )

        q_p, k_p, v_p = flow_model._compute_qkv(und_layer, und_hidden, und_position_embeddings)
        if use_split_adarms:
            q_s, k_s, v_s = decoder.compute_qkv_from_normed(
                gen_layer,
                gen_normed,
                gen_position_embeddings,
            )
        else:
            q_s, k_s, v_s = flow_model._compute_qkv(
                gen_layer,
                gen_hidden,
                gen_position_embeddings,
                adarms_scale=scale_attn,
                adarms_shift=shift_attn,
            )

        q_all = torch.cat([q_p, q_s], dim=2)
        k_all = torch.cat([k_p, k_s], dim=2)
        v_all = torch.cat([v_p, v_s], dim=2)

        # Expand KV for GQA
        attn_module = und_layer.self_attn
        k_expanded = repeat_kv(k_all, decoder.num_key_value_groups(und_layer))
        v_expanded = repeat_kv(v_all, decoder.num_key_value_groups(und_layer))

        if layer_idx in target_layers:
            # Manual attention computation for target layers
            # Only compute for generation queries (we only care about what generator attends to)
            q_gen = q_all[:, :, und_len:, :]  # [B, heads, gen_len, head_dim]
            scale = getattr(attn_module, "scaling", None)
            if scale is None:
                scale = 1.0 / math.sqrt(q_gen.shape[-1])
            scores = torch.matmul(q_gen, k_expanded.transpose(-2, -1)) * scale  # [B, heads, gen_len, total_len]

            # Apply mask for generation positions
            gen_mask = full_mask[:, und_len:, :]  # [B, gen_len, total_len]
            attn_bias = torch.zeros_like(scores)
            attn_bias.masked_fill_(~gen_mask[:, None, :, :], torch.finfo(scores.dtype).min)
            scores = scores + attn_bias

            weights = torch.softmax(scores.float(), dim=-1).to(scores.dtype)
            attn_weights_dict[layer_idx] = weights.detach().cpu()  # [B, heads, gen_len, total_len]

            # Compute output using manual weights
            gen_attn_out = torch.matmul(weights, v_expanded)

            # Also need understanding output (use SDPA for efficiency)
            q_und = q_all[:, :, :und_len, :]
            und_attn_out = F.scaled_dot_product_attention(
                q_und,
                k_expanded,
                v_expanded,
                attn_mask=torch.zeros(
                    full_mask.shape[0], 1, und_len, full_mask.shape[-1], dtype=q_und.dtype, device=q_und.device
                ).masked_fill_(~full_mask[:, :und_len, :][:, None, :, :], torch.finfo(q_und.dtype).min),
                dropout_p=0.0,
            )
            attn_output = torch.cat([und_attn_out, gen_attn_out], dim=2)
            attn_output = attn_output.transpose(1, 2).contiguous()
        else:
            # Use SDPA for non-target layers (faster)
            attn_output = flow_model._prefix_suffix_attention(
                und_layer,
                gen_layer,
                q_p,
                q_s,
                k_p,
                v_p,
                k_s,
                v_s,
                full_mask,
                und_len,
            )

        und_attn_output = attn_output[:, :und_len, :].reshape(und_hidden.shape[0], und_len, -1)
        gen_attn_output = attn_output[:, und_len:, :].reshape(gen_hidden.shape[0], gen_hidden.shape[1], -1)

        und_hidden = und_residual + decoder.attention_output(und_layer, und_attn_output)
        und_hidden = und_hidden + decoder.mlp(und_layer, decoder.post_attention_norm(und_layer, und_hidden))
        ds_embed_layer = _ds_embeds[layer_idx] if _ds_embeds is not None and layer_idx < len(_ds_embeds) else None
        und_hidden = flow_model._apply_und_deepstack(und_hidden, _ds_mask, ds_embed_layer)

        if use_split_adarms:
            gen_hidden = gen_residual + gate_attn.unsqueeze(1) * decoder.raw_attention_output(
                gen_layer,
                gen_attn_output,
            )
            gen_residual_2 = gen_hidden
            pre_ffn, gate_ffn_split = flow_model._apply_split_adarms(
                gen_hidden,
                flow_model.adarms_post_proj[layer_idx](adarms_cond),
                eps=flow_model._split_norm_eps(gen_layer),
            )
            gen_hidden = gen_residual_2 + gate_ffn_split.unsqueeze(1) * decoder.raw_mlp(gen_layer, pre_ffn)
        else:
            gen_hidden = gen_residual + gate_attn.unsqueeze(1) * decoder.attention_output(
                gen_layer,
                gen_attn_output,
            )
            pre_ffn = decoder.post_attention_norm(gen_layer, gen_hidden)
            pre_ffn = pre_ffn * (1 + scale_ffn.unsqueeze(1)) + shift_ffn.unsqueeze(1)
            gen_hidden = gen_hidden + gate_ffn.unsqueeze(1) * decoder.mlp(gen_layer, pre_ffn)

    return attn_weights_dict


def analyze_attention_by_segment(
    attn_weights: torch.Tensor,
    segments: dict[int, str],
    und_len: int,
    gen_len: int,
) -> dict:
    """
    将 attention weights 按 segment 类型聚合。

    attn_weights: [B, heads, gen_len, total_len]
    segments: position -> type (only for understanding positions)

    Returns:
        dict with per-segment attention statistics
    """
    # Average over batch and heads → [gen_len, total_len]
    avg_weights = attn_weights.float().mean(dim=(0, 1))

    # Split into understanding and generation attention
    und_attn = avg_weights[:, :und_len]  # [gen_len, und_len]
    gen_attn = avg_weights[:, und_len:]  # [gen_len, gen_len]

    # Aggregate understanding attention by segment type
    segment_types = ["image", "video", "hist_action", "cot", "coords", "text"]
    segment_attn = {}
    segment_counts = {}

    for seg_type in segment_types:
        positions = [p for p, t in segments.items() if t == seg_type and p < und_len]
        if positions:
            mask = torch.tensor(positions, dtype=torch.long)
            seg_weight = und_attn[:, mask].sum(dim=-1).mean().item()  # avg over generation positions
            segment_attn[seg_type] = seg_weight
            segment_counts[seg_type] = len(positions)
        else:
            segment_attn[seg_type] = 0.0
            segment_counts[seg_type] = 0

    # Self-attention (generation -> generation)
    self_attn_total = gen_attn.sum(dim=-1).mean().item()
    # Cross-attention (generation -> understanding)
    cross_attn_total = und_attn.sum(dim=-1).mean().item()

    # Normalize by token count to get per-token attention
    segment_attn_per_token = {}
    for seg_type in segment_types:
        if segment_counts[seg_type] > 0:
            segment_attn_per_token[seg_type] = segment_attn[seg_type] / segment_counts[seg_type]
        else:
            segment_attn_per_token[seg_type] = 0.0

    return {
        "segment_attn_total": segment_attn,
        "segment_counts": segment_counts,
        "segment_attn_per_token": segment_attn_per_token,
        "self_attn_total": self_attn_total,
        "cross_attn_total": cross_attn_total,
        "und_len": und_len,
        "gen_len": gen_len,
    }


def print_attention_report(all_results: list[dict], target_layers: list[int]):
    """打印汇总报告"""
    print("\n" + "=" * 80)
    print("generator Attention Analysis Report")
    print("=" * 80)

    for layer_idx in target_layers:
        layer_results = [r[layer_idx] for r in all_results if layer_idx in r]
        if not layer_results:
            continue

        print(f"\n--- Layer {layer_idx} ---")

        # Average across samples
        avg_seg_total = {}
        avg_seg_per_tok = {}
        avg_counts = {}
        avg_self = 0.0
        avg_cross = 0.0

        for r in layer_results:
            for k, v in r["segment_attn_total"].items():
                avg_seg_total[k] = avg_seg_total.get(k, 0) + v
            for k, v in r["segment_attn_per_token"].items():
                avg_seg_per_tok[k] = avg_seg_per_tok.get(k, 0) + v
            for k, v in r["segment_counts"].items():
                avg_counts[k] = avg_counts.get(k, 0) + v
            avg_self += r["self_attn_total"]
            avg_cross += r["cross_attn_total"]

        n = len(layer_results)
        for k in avg_seg_total:
            avg_seg_total[k] /= n
            avg_seg_per_tok[k] /= n
            avg_counts[k] /= n
        avg_self /= n
        avg_cross /= n

        # Cross vs Self attention
        total = avg_self + avg_cross
        print(f"  Cross-attn (gen->und): {avg_cross:.4f} ({avg_cross / total * 100:.1f}%)")
        print(f"  Self-attn  (gen->gen): {avg_self:.4f} ({avg_self / total * 100:.1f}%)")

        # Per-segment breakdown (total attention mass)
        print("\n  Attention mass by segment (% of cross-attention):")
        print(f"  {'Segment':<12} {'Tokens':>8} {'Total Attn':>12} {'% Cross':>10} {'Per-Token':>12}")
        print(f"  {'-' * 54}")

        sorted_segs = sorted(avg_seg_total.items(), key=lambda x: -x[1])
        for seg_type, total_attn in sorted_segs:
            count = avg_counts.get(seg_type, 0)
            if count == 0:
                continue
            pct = total_attn / avg_cross * 100 if avg_cross > 0 else 0
            per_tok = avg_seg_per_tok.get(seg_type, 0)
            print(f"  {seg_type:<12} {count:>8.0f} {total_attn:>12.4f} {pct:>9.1f}% {per_tok:>12.6f}")

        # Per-token attention (normalized) — shows which tokens are INDIVIDUALLY important
        print("\n  Per-token attention (which individual tokens matter most):")
        sorted_per_tok = sorted(avg_seg_per_tok.items(), key=lambda x: -x[1])
        max_per_tok = (
            max(v for v in avg_seg_per_tok.values() if v > 0) if any(v > 0 for v in avg_seg_per_tok.values()) else 1
        )
        for seg_type, per_tok in sorted_per_tok:
            if avg_counts.get(seg_type, 0) == 0:
                continue
            bar_len = int(per_tok / max_per_tok * 30) if max_per_tok > 0 else 0
            bar = "█" * bar_len
            print(f"  {seg_type:<12} {per_tok:.6f}  {bar}")


def save_attention_heatmap(
    attn_weights: torch.Tensor, segments: dict, und_len: int, layer_idx: int, sample_idx: int, output_dir: str
):
    """保存 attention heatmap 图片"""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[warn] matplotlib not available, skipping plots")
        return

    # Average over heads: [gen_len, total_len]
    avg = attn_weights[0].float().mean(dim=0).numpy()
    und_attn = avg[:, :und_len]

    fig, ax = plt.subplots(figsize=(16, 4))

    # Color-code understanding positions by segment type
    im = ax.imshow(und_attn, aspect="auto", cmap="hot", interpolation="nearest")

    # Add segment color bar on top
    seg_colors = {
        "image": "blue",
        "video": "cyan",
        "hist_action": "orange",
        "cot": "green",
        "coords": "red",
        "text": "gray",
    }
    for pos, seg_type in segments.items():
        if pos < und_len:
            ax.axvline(x=pos, color=seg_colors.get(seg_type, "gray"), alpha=0.05, linewidth=0.5)

    ax.set_xlabel("Understanding Position")
    ax.set_ylabel("Generation Token (state + action_0..31)")
    ax.set_title(f"Layer {layer_idx} - generator -> Understanding Attention (Sample {sample_idx})")
    plt.colorbar(im, ax=ax, label="Attention Weight")

    # Add legend
    from matplotlib.patches import Patch

    legend_elements = [
        Patch(facecolor=c, label=t) for t, c in seg_colors.items() if any(s == t for s in segments.values())
    ]
    ax.legend(handles=legend_elements, loc="upper right", fontsize=8)

    plt.tight_layout()
    path = os.path.join(output_dir, f"attn_layer{layer_idx}_sample{sample_idx}.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  [plot] Saved: {path}")


def _shift_segments_for_hist_injection(
    *,
    input_ids: torch.Tensor,
    processor,
    base_segments: dict[int, str],
    actual_und_len: int,
) -> dict[int, str]:
    """Align input-id token segments with nav embeddings after history injection."""
    if actual_und_len == len(base_segments):
        return dict(base_segments)

    new_segments: dict[int, str] = {}
    vision_end_id = processor.tokenizer.convert_tokens_to_ids("<|vision_end|>")
    ids_list = input_ids[0].tolist()
    positions = [idx for idx, tid in enumerate(ids_list) if tid == vision_end_id]
    inject_pos = positions[-1] + 1 if positions else 0
    hist_shift = actual_und_len - len(base_segments)

    for pos, seg in base_segments.items():
        if pos < inject_pos:
            new_segments[pos] = seg
        else:
            new_segments[pos + hist_shift] = seg
    for offset in range(max(0, hist_shift)):
        new_segments[inject_pos + offset] = "hist_action"
    return new_segments


def _build_attention_gen(
    flow_model, und_context: BatchFeature, state_tensor: torch.Tensor, action_tensor: torch.Tensor | None, device: str
):
    """Build action-flow generator generation tokens for attention probing.

    Dataset samples use their supervised action as the midpoint anchor. Closed-loop
    snapshots have no GT action, so they use zeros at t=0.5; this probes the
    same generation/action-token routing without pretending to have a target.
    """
    with torch.no_grad():
        embed_dtype = und_context["inputs_embeds"].dtype
        ah = int(flow_model.action_horizon)
        ad = int(flow_model.action_dim)

        if action_tensor is None:
            action_tensor = torch.zeros(1, ah, ad, device=device, dtype=embed_dtype)
        else:
            action_tensor = action_tensor.to(device=device, dtype=embed_dtype)
            if action_tensor.ndim == 2:
                action_tensor = action_tensor.unsqueeze(0)
            if action_tensor.shape[-1] > ad:
                action_tensor = action_tensor[..., :ad]
            if action_tensor.shape[-1] < ad:
                pad = torch.zeros(
                    action_tensor.shape[0],
                    action_tensor.shape[1],
                    ad - action_tensor.shape[-1],
                    device=device,
                    dtype=embed_dtype,
                )
                action_tensor = torch.cat([action_tensor, pad], dim=-1)
            if action_tensor.shape[1] > ah:
                action_tensor = action_tensor[:, :ah, :]
            elif action_tensor.shape[1] < ah:
                pad = torch.zeros(
                    action_tensor.shape[0],
                    ah - action_tensor.shape[1],
                    ad,
                    device=device,
                    dtype=embed_dtype,
                )
                action_tensor = torch.cat([action_tensor, pad], dim=1)

        batch_size = action_tensor.shape[0]
        state_tensor = state_tensor.to(device=device, dtype=embed_dtype)
        if state_tensor.ndim == 2:
            state_tensor = state_tensor.unsqueeze(0)
        state_proj_in_dim = flow_model.state_proj.in_features
        if state_tensor.shape[-1] >= state_proj_in_dim:
            state_features = state_tensor[:, :1, :state_proj_in_dim]
        else:
            state_features = torch.zeros(batch_size, 1, state_proj_in_dim, device=device, dtype=embed_dtype)
            state_features[:, :, : state_tensor.shape[-1]] = state_tensor[:, :1, :]

        t = torch.tensor([0.5], device=device, dtype=embed_dtype).expand(batch_size)
        noise = torch.randn_like(action_tensor)
        x_t = (1 - t[:, None, None]) * noise + t[:, None, None] * action_tensor
        action_embed, adarms_cond = flow_model._build_action_gen(x_t, t)
        gen_tokens, gen_input_mask, gen_position_ids = flow_model._build_gen_tokens(
            und_context,
            state_features,
            action_embed,
        )
    return gen_tokens, gen_input_mask, gen_position_ids, adarms_cond


def _plot_or_store_attention(
    *,
    args,
    flow_model,
    und_context: BatchFeature,
    gen_tokens: torch.Tensor,
    gen_input_mask: torch.Tensor,
    gen_position_ids: torch.Tensor,
    adarms_cond: torch.Tensor,
    segments: dict[int, str],
    target_layers: list[int],
    sample_idx: int,
    sample_label: str,
    und_ar_mask_for_analysis: torch.Tensor | None = None,
) -> dict:
    und_len = und_context["inputs_embeds"].shape[1]
    gen_len = gen_tokens.shape[1]
    mode_str = "masked-und" if und_ar_mask_for_analysis is not None else "full-und"
    print(f"  Extracting attention for layers {target_layers} (mode={mode_str}, sample={sample_label})...")
    with torch.no_grad():
        attn_weights_dict = extract_attention_weights_manual(
            flow_model,
            und_context,
            gen_tokens,
            gen_input_mask,
            gen_position_ids,
            adarms_cond,
            target_layers,
            und_ar_mask=und_ar_mask_for_analysis,
        )

    sample_results = {}
    for layer_idx, weights in attn_weights_dict.items():
        result = analyze_attention_by_segment(weights, segments, und_len, gen_len)
        result["sample_label"] = sample_label
        sample_results[layer_idx] = result
        if args.save_plots:
            save_attention_heatmap(weights, segments, und_len, layer_idx, sample_idx, args.output_dir)
    return sample_results


def _run_closed_loop_attention(args, model, dtype, flow_model, target_layers: list[int]) -> list[dict]:
    processor = AutoProcessor.from_pretrained(args.checkpoint, fix_mistral_regex=True)
    _attach_action_tokenizer_if_available(model, processor, args.checkpoint, dtype=dtype, device=args.device)
    prompt_path = resolve_prompt_path(args.checkpoint, None)
    state_input_mode = normalize_state_input_mode(getattr(model.config, "state_input_mode", "gen"))
    visual_memory_type = resolve_visual_memory_type(getattr(model.config, "visual_memory", None))
    current_image_only = bool(visual_memory_type == "video_vit")
    samples = _load_closed_loop_samples(args, flow_model, dtype)
    print(
        f"[info] closed_loop samples={len(samples)}, prompt_path={prompt_path}, "
        f"state_input_mode={state_input_mode}, visual_memory_type={visual_memory_type}"
    )

    results = []
    for sample_idx, sample in enumerate(samples):
        label = str(sample["sample_id"])
        print(f"\n{'=' * 60}\nSample {sample_idx + 1}/{len(samples)} {label}\n{'=' * 60}")
        instruction = sample["instruction"]
        state_context = ""
        if uses_und_state(state_input_mode):
            state_context = format_discrete_state_prompt(sample["state"][0, -1, :4])
            print(f"  State ctx: {state_context}")

        vlm_inputs, _, full_user_text = _build_clean_vlm_inputs(
            processor,
            sample["pil_images"],
            instruction,
            prompt_path,
            args.device,
            summary_context="",
            state_context=state_context,
            current_image_only=current_image_only,
        )
        input_ids = vlm_inputs["input_ids"]
        base_segments = segment_und_tokens_hist(input_ids, processor)

        with torch.no_grad():
            condition_result = model.build_understander_condition(
                input_ids=input_ids,
                attention_mask=vlm_inputs["attention_mask"],
                pixel_values=vlm_inputs.get("pixel_values"),
                image_grid_thw=vlm_inputs.get("image_grid_thw"),
                pixel_values_videos=vlm_inputs.get("pixel_values_videos"),
                video_grid_thw=vlm_inputs.get("video_grid_thw"),
                visual_memory_pixel_values_videos=vlm_inputs.get("visual_memory_pixel_values_videos"),
                visual_memory_video_grid_thw=vlm_inputs.get("visual_memory_video_grid_thw"),
                visual_memory_pose_delta=sample.get("visual_memory_pose_delta").to(args.device)
                if isinstance(sample.get("visual_memory_pose_delta"), torch.Tensor)
                else None,
                visual_memory_frame_gaps=sample.get("visual_memory_frame_gaps").to(args.device)
                if isinstance(sample.get("visual_memory_frame_gaps"), torch.Tensor)
                else None,
                past_actions=sample.get("past_actions"),
            )
            understander_condition = condition_result["understander_condition"]
            if isinstance(understander_condition, BatchFeature):
                und_context = understander_condition
            elif isinstance(understander_condition, dict):
                und_context = BatchFeature(understander_condition)
            else:
                und_context = flow_model._get_und_context(understander_condition)

        und_len = und_context["inputs_embeds"].shape[1]
        segments = _shift_segments_for_hist_injection(
            input_ids=input_ids,
            processor=processor,
            base_segments=base_segments,
            actual_und_len=und_len,
        )
        seg_counts = {}
        for seg in segments.values():
            seg_counts[seg] = seg_counts.get(seg, 0) + 1
        print(f"  Instruction: {instruction[:180]}")
        print(f"  User text: {full_user_text[:180]}")
        print(f"  Understanding length: {und_len} | " + " | ".join(f"{k}:{v}" for k, v in sorted(seg_counts.items())))

        gen_pack = _build_attention_gen(
            flow_model,
            und_context,
            state_tensor=sample["state"],
            action_tensor=None,
            device=args.device,
        )
        sample_result = _plot_or_store_attention(
            args=args,
            flow_model=flow_model,
            und_context=und_context,
            gen_tokens=gen_pack[0],
            gen_input_mask=gen_pack[1],
            gen_position_ids=gen_pack[2],
            adarms_cond=gen_pack[3],
            segments=segments,
            target_layers=target_layers,
            sample_idx=sample_idx,
            sample_label=label,
        )
        results.append(sample_result)
    return results


def main():
    args = parse_args()
    target_layers = [int(x) for x in args.layers.split(",")]
    os.makedirs(args.output_dir, exist_ok=True)

    # Load model
    model, dtype = load_model(args.checkpoint, args.device)
    flow_model = model.generator.flow_model

    if args.source == "closed_loop":
        all_sample_results = _run_closed_loop_attention(args, model, dtype, flow_model, target_layers)

        print_attention_report(all_sample_results, target_layers)

        results_path = os.path.join(args.output_dir, "attention_analysis.json")
        serializable = []
        for sr in all_sample_results:
            entry = {}
            for layer_idx, data in sr.items():
                entry[str(layer_idx)] = {k: v for k, v in data.items() if not isinstance(v, torch.Tensor)}
            serializable.append(entry)

        with open(results_path, "w", encoding="utf-8") as f:
            json.dump(serializable, f, indent=2, ensure_ascii=False)
        print(f"\n[save] Results saved to: {results_path}")
        return

    # Load data
    dataloader, processor = load_dataloader(model, args.checkpoint, args.device, dtype, args.context_mix)
    _, _, prompt_only, _ = resolve_context_mix_for_inference(args.context_mix)

    all_sample_results = []

    for sample_idx, batch in enumerate(dataloader):
        if sample_idx >= args.num_samples:
            break

        print(f"\n{'=' * 60}")
        print(f"Sample {sample_idx + 1}/{args.num_samples}")
        print(f"{'=' * 60}")

        device = args.device

        # Move batch to device
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        pixel_values = batch.get("pixel_values")
        if pixel_values is not None:
            pixel_values = pixel_values.to(device=device, dtype=dtype if device != "cpu" else torch.float32)
        image_grid_thw = batch.get("image_grid_thw")
        if image_grid_thw is not None:
            image_grid_thw = image_grid_thw.to(device)
        pixel_values_videos = batch.get("pixel_values_videos")
        if pixel_values_videos is not None:
            pixel_values_videos = pixel_values_videos.to(
                device=device, dtype=dtype if device != "cpu" else torch.float32
            )
        video_grid_thw = batch.get("video_grid_thw")
        if video_grid_thw is not None:
            video_grid_thw = video_grid_thw.to(device)

        # Get action input (BatchFeature with 'state', 'action', 'action_mask')
        action_input_data = batch.get("action_input")
        if action_input_data is None:
            print(f"  [skip] No action_input in sample {sample_idx}")
            continue

        # T/T mode: VLM processes FULL sequence (prompt + coords),
        # generator only attends to prompt positions via und_ar_mask + generation-to-coords blocking.
        # F/T mode: VLM processes full sequence, generator sees everything.
        ctx_input_ids = input_ids
        ctx_attention_mask = attention_mask

        # Build per-sample und_ar_mask for T/T mode
        und_ar_mask_for_analysis = None
        if prompt_only and "prompt_attention_mask" in batch:
            prompt_attention_mask = batch["prompt_attention_mask"].to(device)
            prompt_lens = prompt_attention_mask.sum(dim=1)  # [B]
            seq_positions = torch.arange(input_ids.shape[1], device=device)
            und_ar_mask_for_analysis = (seq_positions[None, :] >= prompt_lens[:, None]).long()

        # Segment the understanding tokens (full sequence for T/T)
        # prompt_len 用于区分 prompt 内的方向性文字和真正的 coords/cot
        prompt_len_for_seg = None
        if prompt_only and "prompt_attention_mask" in batch:
            prompt_len_for_seg = int(batch["prompt_attention_mask"].sum(dim=1)[0].item())
        segments = segment_und_tokens(ctx_input_ids, processor, prompt_len=prompt_len_for_seg)

        # Count segments
        seg_counts = {}
        for s in segments.values():
            seg_counts[s] = seg_counts.get(s, 0) + 1
        print(f"  Understanding length: {ctx_input_ids.shape[1]}")
        for seg_type, count in sorted(seg_counts.items(), key=lambda x: -x[1]):
            print(f"    {seg_type}: {count} tokens")

        # Build understanding context
        with torch.no_grad():
            und_context = model.understander_runtime.build_context(
                input_ids=ctx_input_ids,
                attention_mask=ctx_attention_mask,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw,
            )

        # Build generation tokens (state + noisy action at t=0.5)
        with torch.no_grad():
            embed_dtype = und_context["inputs_embeds"].dtype

            # Extract action tensor from BatchFeature
            action_tensor = action_input_data["action"].to(device=device, dtype=embed_dtype)
            if action_tensor.ndim == 2:
                action_tensor = action_tensor.unsqueeze(0)

            # Extract state
            state_tensor = action_input_data["state"].to(device=device, dtype=embed_dtype)
            if state_tensor.ndim == 2:
                state_tensor = state_tensor.unsqueeze(0)

            # Truncate/pad action to action_horizon
            ah = flow_model.action_horizon
            ad = flow_model.action_dim
            # action shape: [B, horizon, action_dim*something] — extract first action_dim
            if action_tensor.shape[-1] > ad:
                action_tensor = action_tensor[..., :ad]
            if action_tensor.shape[1] > ah:
                action_tensor = action_tensor[:, :ah, :]
            elif action_tensor.shape[1] < ah:
                pad = torch.zeros(
                    action_tensor.shape[0],
                    ah - action_tensor.shape[1],
                    action_tensor.shape[2],
                    device=device,
                    dtype=embed_dtype,
                )
                action_tensor = torch.cat([action_tensor, pad], dim=1)

            # State projection — state_proj input dim = state_tensor last dim
            batch_size = action_tensor.shape[0]
            state_proj_in_dim = flow_model.state_proj.in_features
            if state_tensor.shape[-1] >= state_proj_in_dim:
                state_features = state_tensor[:, :1, :state_proj_in_dim]
            else:
                state_features = torch.zeros(batch_size, 1, state_proj_in_dim, device=device, dtype=embed_dtype)
                state_features[:, :, : state_tensor.shape[-1]] = state_tensor[:, :1, :]
            flow_model.state_proj(state_features)

            # Create noisy action at t=0.5 (midpoint of flow matching)
            t = torch.tensor([0.5], device=device, dtype=embed_dtype).expand(batch_size)
            noise = torch.randn_like(action_tensor)
            x_t = (1 - t[:, None, None]) * noise + t[:, None, None] * action_tensor

            # _build_action_gen returns (action_features, adarms_cond)
            action_embed, adarms_cond = flow_model._build_action_gen(x_t, t)

            # _build_gen_tokens constructs [state_embed, action_embed] with position ids
            gen_tokens, gen_input_mask, gen_position_ids = flow_model._build_gen_tokens(
                und_context,
                state_features,
                action_embed,
            )

        sample_results = _plot_or_store_attention(
            args=args,
            flow_model=flow_model,
            und_context=und_context,
            gen_tokens=gen_tokens,
            gen_input_mask=gen_input_mask,
            gen_position_ids=gen_position_ids,
            adarms_cond=adarms_cond,
            segments=segments,
            target_layers=target_layers,
            sample_idx=sample_idx,
            sample_label=str(sample_idx),
            und_ar_mask_for_analysis=und_ar_mask_for_analysis,
        )

        all_sample_results.append(sample_results)

    # Print summary report
    print_attention_report(all_sample_results, target_layers)

    # Save raw results
    results_path = os.path.join(args.output_dir, "attention_analysis.json")
    serializable = []
    for sr in all_sample_results:
        entry = {}
        for layer_idx, data in sr.items():
            entry[str(layer_idx)] = {k: v for k, v in data.items() if not isinstance(v, torch.Tensor)}
        serializable.append(entry)

    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False)
    print(f"\n[save] Results saved to: {results_path}")


if __name__ == "__main__":
    main()
