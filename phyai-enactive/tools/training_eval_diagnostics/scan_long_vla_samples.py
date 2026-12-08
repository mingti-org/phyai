#!/usr/bin/env python3
"""Scan real Enactive dataset+collator batches for overlong VLM samples.

This is an offline diagnostic companion to ``VLACoTrainDataCollator``'s
runtime long-sample guard. It does not load model weights; it builds the real
dataset backend and processor/collator path, then ranks samples by
post-processor token length and image-grid token count.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from torch.utils.data import DataLoader
from transformers import AutoProcessor

REPO_ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger("scan_long_vla_samples")


def _training_options(args: argparse.Namespace) -> argparse.Namespace:
    from enactive.training.sft.cli_config import expand_yaml_config_args, parse_training_options

    return parse_training_options(expand_yaml_config_args([
        "--model-config-path", str(args.model_config),
        "--train-runtime-config-path", str(args.runtime_config),
        "--vla-dataset-config-path", str(args.data_config),
    ]))


def _grid_rows_by_counts(rows: Any, counts: list[int]) -> list[list[Any]]:
    if isinstance(rows, torch.Tensor):
        row_list = rows.detach().cpu().tolist()
    elif rows is None:
        row_list = []
    else:
        row_list = list(rows)
    out = []
    offset = 0
    for count in counts:
        count = max(0, int(count))
        out.append(row_list[offset : offset + count])
        offset += count
    return out


def _grid_tokens(rows: list[Any]) -> int:
    total = 0
    for row in rows:
        try:
            values = list(row)
            if len(values) >= 3:
                total += int(values[0]) * int(values[1]) * int(values[2])
        except (TypeError, ValueError):
            continue
    return int(total)


def _json_safe(value: Any, *, max_list: int = 64):
    if isinstance(value, dict):
        return {str(k): _json_safe(v, max_list=max_list) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v, max_list=max_list) for v in list(value)[:max_list]]
    if isinstance(value, torch.Tensor):
        tensor = value.detach()
        if tensor.device.type != "cpu":
            tensor = tensor.cpu()
        flat = tensor.reshape(-1)
        return {"shape": list(tensor.shape), "dtype": str(tensor.dtype), "values": flat[:max_list].tolist()}
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _shape_summary(meta: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for key in ("understander_images", "understander_current_view_images", "generator_images"):
        value = meta.get(key)
        if value is not None:
            out[key] = _json_safe(value, max_list=0)
    return out


def _build_collator(options, action_spec, args: argparse.Namespace):
    from enactive.modeling.components.fast_tokenizer import create_action_tokenizer
    from enactive.modeling.components.visual_memory.processor import align_video_processor_to_image_processor
    from enactive.modeling.components.visual_memory import resolve_visual_memory_type
    from enactive.modeling.models.common.state_input import normalize_state_input_mode
    from enactive.core.prompt.config import load_prompt_adapter
    from enactive.core.prompt.context_mix import (
        context_mix_requires_cot_label,
        context_mix_requires_future_tokens,
        context_mix_requires_generator_label_context,
        context_mix_uses_only_none,
        parse_context_mix,
    )
    from enactive.training.sft.vla_collator import VLACoTrainDataCollator
    from enactive.training.sft.model_wiring import build_geometry_memory_config

    processor = AutoProcessor.from_pretrained(str(args.processor), trust_remote_code=True, fix_mistral_regex=True)
    prompt_adapter = load_prompt_adapter(options.prompt_path)
    context_mix = prompt_adapter.select_context_mix(options.context_mix)
    parsed_context_mix = parse_context_mix(context_mix)
    needs_action_tokenizer = bool(
        context_mix_requires_future_tokens(parsed_context_mix)
        or (prompt_adapter.uses_action_tokenizer and parsed_context_mix)
    )
    visual_memory_cfg = options.visual_memory_config
    visual_memory_type = resolve_visual_memory_type(visual_memory_cfg)
    if visual_memory_type == "video_vit":
        align_video_processor_to_image_processor(
            processor,
            num_frames=options.understander_memory_size,
            logger=logger,
        )
    action_tokenizer = None
    if needs_action_tokenizer:
        action_tokenizer = create_action_tokenizer(
            options.fast_tokenizer_type,
            num_bins=options.fast_num_bins,
            action_dim=options.action_dim,
            bpe_dir=options.fast_bpe_dir,
            K_hist=action_spec.action_horizon,
            H_fut=action_spec.action_horizon,
            with_summary=options.enable_summary,
        )
        action_tokenizer.add_tokens_to_tokenizer(processor.tokenizer)

    geometry_cfg = build_geometry_memory_config(options)
    collator = VLACoTrainDataCollator(
        processor,
        target_dtype=torch.float32,
        include_goal_text_labels=context_mix_requires_cot_label(parsed_context_mix),
        prompt_path=options.prompt_path,
        enable_prompt_only_branch_training=bool(
            prompt_adapter.allow_prompt_only_branch_training
            and parsed_context_mix
            and not context_mix_uses_only_none(parsed_context_mix)
            and not context_mix_requires_generator_label_context(parsed_context_mix)
        ),
        context_mix=context_mix,
        enable_summary=options.enable_summary,
        state_input_mode=normalize_state_input_mode(options.state_input_mode),
        current_image_only_when_video_mode=(
            visual_memory_type == "video_vit"
            and str(visual_memory_cfg.get("output_mode", "current_only")) == "current_only"
        ),
        enable_geometry_memory=bool(geometry_cfg.get("enabled", False)),
        geometry_current_image_only=bool(geometry_cfg.get("vlm_current_image_only", True)),
        long_sample_policy="warn",
        long_sample_max_tokens=int(args.max_tokens),
        long_sample_max_image_grid_tokens=int(args.max_image_grid_tokens),
        long_sample_dump_dir=str(args.output.parent / "long_sample_jsonl"),
    )
    if action_tokenizer is not None:
        collator.set_action_tokenizer(action_tokenizer)
    return collator


def scan(args: argparse.Namespace) -> dict:
    from enactive.data.vla import build_vla_data
    from enactive.training.sft.batch_contract import resolve_training_batch_size
    from enactive.training.sft.model_wiring import (
        apply_action_dataset_spec_to_args,
        build_visual_memory_config,
        resolve_action_dataset_spec,
        resolve_requested_action_dim,
        sync_prompt_image_slots,
    )

    options = _training_options(args)
    sync_prompt_image_slots(options, logger=logger, is_main_process=True)
    action_spec = resolve_action_dataset_spec(options, model_action_dim=resolve_requested_action_dim(options))
    apply_action_dataset_spec_to_args(options, action_spec)
    options.visual_memory_config = build_visual_memory_config(options)
    if args.batch_size is not None:
        options.per_device_train_batch_size = args.batch_size
    resolve_training_batch_size(options, expected_global_batch_size=options.expected_global_batch_size, world_size=1)
    training_args = SimpleNamespace(
        eval_strategy="no",
        per_device_train_batch_size=options.per_device_train_batch_size,
        per_device_eval_batch_size=options.per_device_train_batch_size,
        world_size=1,
        process_index=0,
        seed=options.seed,
        dataloader_num_workers=args.workers,
        dataloader_pin_memory=False,
        output_dir=str(args.output.parent),
    )
    collator = _build_collator(options, action_spec, args)
    vla_build = build_vla_data(
        config_path=args.data_config,
        config_data=action_spec.raw_config,
        requested_backend=options.dataset_backend,
        data_args=options,
        training_args=training_args,
        traj_repr=action_spec.trajectory_representation,
        resolved_inject_rel_pose_generator=bool(options.inject_rel_pose_generator),
        world_size=1,
        rank=0,
        is_main_process=True,
        inspect_sample=False,
    )
    loader = DataLoader(
        vla_build.train_dataset,
        batch_size=int(training_args.per_device_train_batch_size),
        shuffle=False,
        collate_fn=collator,
        num_workers=int(args.workers),
        pin_memory=False,
        drop_last=False,
    )

    rows = []
    processed_batches = 0
    processed_samples = 0
    for batch_idx, batch in enumerate(loader):
        input_ids = batch.get("input_ids")
        if not isinstance(input_ids, torch.Tensor):
            continue
        attention_mask = batch.get("attention_mask")
        meta = batch.get("sample_meta") or []
        counts = batch.get("visual_memory_image_counts_per_sample")
        if isinstance(counts, torch.Tensor):
            image_counts = [int(v) for v in counts.detach().cpu().tolist()]
        else:
            image_counts = [1] * int(input_ids.shape[0])
        grid_rows = _grid_rows_by_counts(batch.get("image_grid_thw"), image_counts)
        for i in range(int(input_ids.shape[0])):
            if isinstance(attention_mask, torch.Tensor):
                token_len = int(attention_mask[i].detach().sum().item())
            else:
                token_len = int(input_ids[i].numel())
            sample_meta = meta[i] if isinstance(meta, list) and i < len(meta) else {}
            rows.append(
                {
                    "batch_index": int(batch_idx),
                    "sample_index": int(i),
                    "input_tokens": token_len,
                    "image_grid_tokens": _grid_tokens(grid_rows[i] if i < len(grid_rows) else []),
                    "image_grid_thw": grid_rows[i] if i < len(grid_rows) else [],
                    "source": sample_meta.get("source") if isinstance(sample_meta, dict) else None,
                    "sample_meta": sample_meta,
                    "feature_shapes": _shape_summary(sample_meta) if isinstance(sample_meta, dict) else {},
                }
            )
        processed_batches += 1
        processed_samples += int(input_ids.shape[0])
        if processed_batches >= int(args.max_batches):
            break

    rows_by_tokens = sorted(rows, key=lambda row: int(row["input_tokens"]), reverse=True)
    rows_by_grid = sorted(rows, key=lambda row: int(row["image_grid_tokens"]), reverse=True)
    overlong = [
        row
        for row in rows
        if int(row["input_tokens"]) > int(args.max_tokens)
        or (int(args.max_image_grid_tokens) > 0 and int(row["image_grid_tokens"]) > int(args.max_image_grid_tokens))
    ]
    return {
        "meta": {
            "model_config": str(args.model_config),
            "data_config": str(args.data_config),
            "runtime_config": str(args.runtime_config),
            "processor": str(args.processor),
            "batch_size": int(training_args.per_device_train_batch_size),
            "max_batches": int(args.max_batches),
            "processed_batches": processed_batches,
            "processed_samples": processed_samples,
            "max_tokens": int(args.max_tokens),
            "max_image_grid_tokens": int(args.max_image_grid_tokens),
        },
        "summary": {
            "overlong_count": len(overlong),
            "max_input_tokens": int(rows_by_tokens[0]["input_tokens"]) if rows_by_tokens else 0,
            "max_image_grid_tokens": int(rows_by_grid[0]["image_grid_tokens"]) if rows_by_grid else 0,
        },
        "top_by_input_tokens": rows_by_tokens[: int(args.top_k)],
        "top_by_image_grid_tokens": rows_by_grid[: int(args.top_k)],
        "overlong": overlong[: int(args.top_k) * 4],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--model-config", required=True, type=Path)
    parser.add_argument("--data-config", required=True, type=Path)
    parser.add_argument("--runtime-config", required=True, type=Path)
    parser.add_argument("--processor", type=Path, default=Path("output/policy-ovon-h16-tv1-nodiscrete-init"))
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-batches", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=200000)
    parser.add_argument("--max-image-grid-tokens", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("outputs/data/analysis/long_vla_samples/scan.json"))
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    os.chdir(REPO_ROOT)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    args = parse_args()
    random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))
    result = scan(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(_json_safe(result), f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    print(f"wrote {args.output}")
    return 1 if result["summary"]["overlong_count"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
