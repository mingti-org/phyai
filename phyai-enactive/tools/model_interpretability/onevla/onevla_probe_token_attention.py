#!/usr/bin/env python3
"""Probe OneVLA Qwen-VL and DiT attention on Enactive closed-loop snapshots."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from onevla_replay_common import (
    DEFAULT_REFERENCE_ROOT,
    ONEVLA_CHECKPOINT_HELP,
    _load_images,
    _patch_onevla_qwen_runtime,
    _resolve_path,
    load_source_rows,
    resolve_onevla_checkpoint,
    validate_onevla_checkpoint_layout,
)


IMAGE_TOKEN_INDEX = 151655


def _mask_sum(weights: torch.Tensor, mask: torch.Tensor) -> float:
    if mask.numel() == 0 or not bool(mask.any()):
        return 0.0
    return float(weights[..., mask].sum().detach().cpu().item())


def _token_masks(
    *,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    tokenizer: Any,
    action_start_token_id: int,
) -> dict[str, torch.Tensor]:
    ids = input_ids.detach().cpu()
    if attention_mask is None:
        valid = torch.ones_like(ids, dtype=torch.bool)
    else:
        valid = attention_mask.detach().cpu().bool()
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    special = torch.tensor([int(x) in special_ids for x in ids.tolist()], dtype=torch.bool)
    image = ids == IMAGE_TOKEN_INDEX
    action_marker = ids == int(action_start_token_id)
    text = valid & ~image & ~action_marker & ~special
    other_special = valid & special & ~image & ~action_marker
    return {
        "valid": valid,
        "image": image & valid,
        "text": text,
        "action_marker": action_marker & valid,
        "other_special": other_special,
    }


def _qwen_attention_summary(
    *,
    model: Any,
    qwen_inputs: dict[str, torch.Tensor],
    layers: list[int],
    max_tokens: int,
) -> dict[str, Any]:
    input_ids = qwen_inputs["input_ids"][0].detach().cpu()
    attention_mask = qwen_inputs.get("attention_mask")
    attention_mask_0 = attention_mask[0].detach().cpu() if attention_mask is not None else None
    masks = _token_masks(
        input_ids=input_ids,
        attention_mask=attention_mask_0,
        tokenizer=model.qwen_vl_interface.processor.tokenizer,
        action_start_token_id=model.action_start_token_id,
    )
    action_positions = torch.nonzero(masks["action_marker"], as_tuple=False).flatten()
    valid_positions = torch.nonzero(masks["valid"], as_tuple=False).flatten()
    query_pos = int(action_positions[-1].item()) if action_positions.numel() else int(valid_positions[-1].item())

    summary: dict[str, Any] = {
        "seq_len": int(input_ids.numel()),
        "query_pos": query_pos,
        "num_image_tokens": int(masks["image"].sum().item()),
        "num_text_tokens": int(masks["text"].sum().item()),
        "num_action_marker_tokens": int(masks["action_marker"].sum().item()),
        "num_other_special_tokens": int(masks["other_special"].sum().item()),
        "layers": [],
    }
    if input_ids.numel() > max_tokens:
        summary["skipped"] = f"seq_len>{max_tokens}"
        return summary

    with torch.no_grad():
        outputs = model.qwen_vl_interface(
            **qwen_inputs,
            output_attentions=True,
            output_hidden_states=True,
            return_dict=True,
        )
    attentions = getattr(outputs, "attentions", None)
    if not attentions:
        summary["skipped"] = "model returned no attentions"
        return summary

    num_layers = len(attentions)
    resolved_layers = []
    for layer in layers:
        resolved_layers.append(layer if layer >= 0 else num_layers + layer)
    for layer in resolved_layers:
        if layer < 0 or layer >= num_layers:
            continue
        attn = attentions[layer][0].detach().float().mean(dim=0).cpu()
        row = attn[query_pos]
        total = float(row[masks["valid"]].sum().item())
        summary["layers"].append(
            {
                "layer": int(layer),
                "valid_sum": total,
                "image": _mask_sum(row, masks["image"]),
                "text": _mask_sum(row, masks["text"]),
                "action_marker": _mask_sum(row, masks["action_marker"]),
                "other_special": _mask_sum(row, masks["other_special"]),
            }
        )
    return summary


def _reshape_heads(x: torch.Tensor, heads: int) -> torch.Tensor:
    bsz, tokens, width = x.shape
    head_dim = width // heads
    return x.view(bsz, tokens, heads, head_dim).transpose(1, 2)


def _dit_attention_records(
    *,
    model: Any,
    action_features: torch.Tensor,
    token_masks: dict[str, torch.Tensor],
    seed: int,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    call_count: dict[int, int] = defaultdict(int)
    action_horizon = int(model.action_model.action_horizon)
    future_len = int(model.action_model.future_tokens.num_embeddings)

    def make_hook(block_idx: int):
        def hook(module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            hidden_states = args[0] if args else kwargs["hidden_states"]
            encoder_hidden_states = kwargs.get("encoder_hidden_states")
            is_cross = encoder_hidden_states is not None
            key_states = encoder_hidden_states if is_cross else hidden_states
            step = call_count[block_idx]
            call_count[block_idx] += 1

            with torch.no_grad():
                query = module.to_q(hidden_states)
                key = module.to_k(key_states)
                heads = int(getattr(module, "heads", model.action_model.model.config.num_attention_heads))
                q = _reshape_heads(query, heads).float()
                k = _reshape_heads(key, heads).float()
                scale = float(getattr(module, "scale", 1.0 / math.sqrt(q.shape[-1])))
                probs = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * scale, dim=-1)
                action_query = probs[:, :, -action_horizon:, :].mean(dim=(0, 1, 2)).detach().cpu()

            if is_cross:
                record = {
                    "kind": "cross",
                    "step": int(step),
                    "block": int(block_idx),
                    "image": _mask_sum(action_query, token_masks["image"]),
                    "text": _mask_sum(action_query, token_masks["text"]),
                    "action_marker": _mask_sum(action_query, token_masks["action_marker"]),
                    "other_special": _mask_sum(action_query, token_masks["other_special"]),
                    "valid_sum": _mask_sum(action_query, token_masks["valid"]),
                }
            else:
                key_len = int(action_query.numel())
                future = torch.zeros(key_len, dtype=torch.bool)
                future[: min(future_len, key_len)] = True
                action = torch.zeros(key_len, dtype=torch.bool)
                action[max(0, key_len - action_horizon) :] = True
                record = {
                    "kind": "self",
                    "step": int(step),
                    "block": int(block_idx),
                    "future_tokens": _mask_sum(action_query, future),
                    "action_tokens": _mask_sum(action_query, action),
                    "other_tokens": float(
                        max(0.0, 1.0 - _mask_sum(action_query, future) - _mask_sum(action_query, action))
                    ),
                }
            records.append(record)

        return hook

    handles = []
    for idx, block in enumerate(model.action_model.model.transformer_blocks):
        handles.append(block.attn1.register_forward_pre_hook(make_hook(idx), with_kwargs=True))
    try:
        torch.manual_seed(seed)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float32):
            actions = model.action_model.predict_action(action_features, None)
    finally:
        for handle in handles:
            handle.remove()
    return actions.detach().cpu().numpy(), records


def _aggregate_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for kind in ("cross", "self"):
        group = [r for r in records if r["kind"] == kind]
        if not group:
            continue
        keys = [k for k in group[0].keys() if k not in {"kind", "step", "block"}]
        out[kind] = {
            key: float(np.mean([float(r[key]) for r in group]))
            for key in keys
        }
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "OneVLA token-attention diagnostic. Pass exactly one explicit source: "
            "--source dataset with --dataset_config/--data-checkpoint, or "
            "--source closed_loop with --closed_loop_dir."
        )
    )
    p.add_argument("--output-dir", required=True)
    p.add_argument("--reference-root", default=DEFAULT_REFERENCE_ROOT)
    p.add_argument("--checkpoint", default="", help=ONEVLA_CHECKPOINT_HELP)
    p.add_argument("--qwen-model-path", required=True)
    p.add_argument("--attn-implementation", default="eager")
    p.add_argument("--device", default="cuda:0")
    from sample_sources import add_interpretability_source_args

    add_interpretability_source_args(
        p,
        checkpoint_help=(
            "Enactive checkpoint used only when --source dataset to build dataset samples "
            "with Enactive's processor/metadata/prompt layout."
        ),
    )
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--qwen-layers", default="0,-1")
    p.add_argument("--max-qwen-attention-tokens", type=int, default=2048)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(_resolve_path(args.reference_root)))
    restore = _patch_onevla_qwen_runtime(_resolve_path(args.qwen_model_path), args.attn_implementation)
    from OneVLA.model.framework.base_framework import baseframework

    try:
        checkpoint = resolve_onevla_checkpoint(args.reference_root, args.checkpoint)
        validate_onevla_checkpoint_layout(checkpoint)
        model = baseframework.from_pretrained(str(checkpoint)).to(args.device).eval()
    finally:
        if restore is not None:
            restore()

    layers = [int(x) for x in args.qwen_layers.split(",") if x.strip()]
    rows = load_source_rows(args)
    if not rows:
        raise ValueError(f"no samples found for source={args.source}")
    jsonl_path = output_dir / "onevla_attention_probe.jsonl"
    result_rows = []
    with jsonl_path.open("w", encoding="utf-8") as f:
        for idx, row in enumerate(rows):
            images = [img.copy() for img in row["images"]] if "images" in row else _load_images(row["frame_paths"], args.image_size)
            instruction = row["instruction"]
            action_prompts = [f"{instruction} {model.action_start_token}"]
            qwen_inputs = model.qwen_vl_interface.build_qwenvl_inputs(images=[images], instructions=action_prompts)
            input_ids = qwen_inputs["input_ids"][0].detach().cpu()
            attention_mask = qwen_inputs.get("attention_mask")
            attention_mask_0 = attention_mask[0].detach().cpu() if attention_mask is not None else None
            masks = _token_masks(
                input_ids=input_ids,
                attention_mask=attention_mask_0,
                tokenizer=model.qwen_vl_interface.processor.tokenizer,
                action_start_token_id=model.action_start_token_id,
            )

            qwen_summary = _qwen_attention_summary(
                model=model,
                qwen_inputs=qwen_inputs,
                layers=layers,
                max_tokens=args.max_qwen_attention_tokens,
            )
            with torch.no_grad():
                outputs = model.qwen_vl_interface(
                    **qwen_inputs,
                    output_attentions=False,
                    output_hidden_states=True,
                    return_dict=True,
                )
            last_hidden = outputs.hidden_states[-1]
            action_features = model._extract_action_features(
                last_hidden,
                qwen_inputs["input_ids"],
                model.action_start_token_id,
            )
            actions, dit_records = _dit_attention_records(
                model=model,
                action_features=action_features,
                token_masks=masks,
                seed=args.seed + idx,
            )
            out = {
                "sample_id": row["sample_id"],
                "episode_id": row.get("episode_id"),
                "step": row.get("step"),
                "instruction": instruction,
                "qwen_attention": qwen_summary,
                "dit_attention": {
                    "aggregate": _aggregate_records(dit_records),
                    "records": dit_records,
                },
                "normalized_actions_shape": list(actions.shape),
                "first_action_r2r_3_7": actions[0, 0, 3:7].tolist() if actions.shape[-1] >= 7 else actions[0, 0, :4].tolist(),
            }
            result_rows.append(out)
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            print(
                f"[sample] {row['sample_id']} "
                f"seq={qwen_summary['seq_len']} "
                f"dit_cross={out['dit_attention']['aggregate'].get('cross', {})}"
            )

    summary = {
        "num_samples": len(result_rows),
        "qwen_attention_available": [
            bool(r["qwen_attention"].get("layers")) for r in result_rows
        ],
        "dit_cross_mean": {},
        "dit_self_mean": {},
    }
    for key in ("image", "text", "action_marker", "other_special", "valid_sum"):
        vals = [
            r["dit_attention"]["aggregate"].get("cross", {}).get(key)
            for r in result_rows
            if key in r["dit_attention"]["aggregate"].get("cross", {})
        ]
        if vals:
            summary["dit_cross_mean"][key] = float(np.mean(vals))
    for key in ("future_tokens", "action_tokens", "other_tokens"):
        vals = [
            r["dit_attention"]["aggregate"].get("self", {}).get(key)
            for r in result_rows
            if key in r["dit_attention"]["aggregate"].get("self", {})
        ]
        if vals:
            summary["dit_self_mean"][key] = float(np.mean(vals))
    summary_path = output_dir / "onevla_attention_probe_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {jsonl_path}")
    print(f"wrote {summary_path}")


if __name__ == "__main__":
    main()
