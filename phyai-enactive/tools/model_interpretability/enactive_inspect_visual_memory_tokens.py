#!/usr/bin/env python3
"""Inspect visual tokens passed to the LLM/und builder for video_vit checkpoints."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader, Subset
from transformers import BatchFeature
from enactive.core.prompt.config import load_prompt_adapter

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

from enactive_analyze_eval_attention import (
    IMAGE_TOKEN_ID,
    VIDEO_TOKEN_ID,
    load_eval_dataloader,
    load_model,
    resolve_prompt_path,
    segment_und_tokens_hist,
)
from enactive_visualize_generator_attention import _to_pil_safe
from enactive_prove_visual_info_transfer import make_ablated_images


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dataset_config", required=True)
    p.add_argument("--prompt_path", default=None)
    p.add_argument("--metadata", default="")
    p.add_argument("--context_mix", default="none=1.0")
    p.add_argument("--num_samples", type=int, default=3)
    p.add_argument("--sample_ids", default="")
    p.add_argument("--output_dir", default="outputs/model_analysis/visual_memory_token_inspection")
    return p.parse_args()


def shape_of(value):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return list(value.shape)
    return str(type(value))


def grid_token_count(grid_thw, merge_size=2):
    if grid_thw is None:
        return []
    return (grid_thw.prod(-1) // (merge_size**2)).detach().cpu().tolist()


def count_segments(segments: dict[int, str]) -> dict[str, int]:
    return dict(Counter(segments.values()))


def build_und(
    model,
    processor,
    prompt_adapter,
    instruction,
    pil_images,
    past_actions_t,
    device,
):
    use_video_mode = len(pil_images) >= 3
    current_image_only = bool(model.config.visual_memory.get("type") == "video_vit" and use_video_mode)
    rendered = prompt_adapter.render_sample(
        processor=processor,
        instruction=instruction,
        frames=pil_images,
        use_video_mode=use_video_mode,
        current_image_only=current_image_only,
        summary_context="",
        sub_mode=3,
        inference=True,
    )
    processor_images = rendered.images
    processor_videos = rendered.videos
    user_content = rendered.conversation[-1]["content"]
    formatted = rendered.prompt_text
    vlm_inputs = processor(
        text=[formatted],
        images=[processor_images] if processor_images else None,
        videos=processor_videos if processor_videos else None,
        return_tensors="pt",
        padding=True,
        truncation=True,
    )
    vlm_inputs = {k: v.to(device) for k, v in vlm_inputs.items()}

    visual_memory_inputs = {}
    if current_image_only:
        visual_memory_inputs = processor(
            text=[""],
            videos=[pil_images],
            return_tensors="pt",
            padding=True,
        )
        visual_memory_inputs = {k: v.to(device) for k, v in visual_memory_inputs.items()}

    with torch.no_grad():
        condition_result = model.build_understander_condition(
            input_ids=vlm_inputs["input_ids"],
            attention_mask=vlm_inputs.get("attention_mask"),
            pixel_values=vlm_inputs.get("pixel_values"),
            image_grid_thw=vlm_inputs.get("image_grid_thw"),
            pixel_values_videos=vlm_inputs.get("pixel_values_videos"),
            video_grid_thw=vlm_inputs.get("video_grid_thw"),
            visual_memory_pixel_values_videos=visual_memory_inputs.get("pixel_values_videos"),
            visual_memory_video_grid_thw=visual_memory_inputs.get("video_grid_thw"),
            past_actions=past_actions_t,
        )
    und = condition_result["understander_condition"]
    if isinstance(und, dict):
        und = BatchFeature(und)
    return und, vlm_inputs, visual_memory_inputs, user_content, processor_images, processor_videos


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, _ = load_model(args.checkpoint, args.device)
    prompt_path = resolve_prompt_path(args.checkpoint, args.prompt_path)
    prompt_adapter = load_prompt_adapter(prompt_path)

    loader_args = SimpleNamespace(
        device=args.device,
        dataset_config=args.dataset_config,
        dataset_backend="auto",
        prompt_path=prompt_path,
        metadata=args.metadata,
        context_mix=args.context_mix,
    )
    dataset, collator, processor = load_eval_dataloader(model, args.checkpoint, loader_args)

    if args.sample_ids:
        indices = [int(x.strip()) for x in args.sample_ids.split(",") if x.strip()]
    else:
        indices = list(range(min(args.num_samples, len(dataset))))

    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=1,
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
    )

    rows = []
    for i, batch in enumerate(loader):
        sample_id = indices[i]
        action_input = batch.get("action_input", {})
        action_input_dev = {
            k: v.to(args.device) if isinstance(v, torch.Tensor) else v
            for k, v in action_input.items()
        }
        action_input_dev = BatchFeature(action_input_dev)
        past_actions_t = action_input_dev.get("past_actions")

        instruction = batch.get("instruction", [""])[0]
        understander_images = batch.get("understander_images")
        pil_images = [_to_pil_safe(understander_images[0, f]) for f in range(understander_images.shape[1])]
        use_video_mode = len(pil_images) >= 3
        current_image_only = bool(model.config.visual_memory.get("type") == "video_vit" and use_video_mode)

        und, vlm_inputs, visual_memory_inputs, user_content, processor_images, processor_videos = build_und(
            model,
            processor,
            prompt_adapter,
            instruction,
            pil_images,
            past_actions_t,
            args.device,
        )

        input_ids = vlm_inputs["input_ids"]
        ids = input_ids[0]
        placeholder_counts = {
            "input_image_pad_tokens": int((ids == IMAGE_TOKEN_ID).sum().item()),
            "input_video_pad_tokens": int((ids == VIDEO_TOKEN_ID).sum().item()),
        }

        segments_before = segment_und_tokens_hist(input_ids, processor)

        und_len = int(und["inputs_embeds"].shape[1])
        input_len = int(input_ids.shape[1])
        hist_injected = und_len - input_len

        hist_gray_images = make_ablated_images(pil_images[:-1], "gray") + [pil_images[-1]]
        und_hist_gray, _, _, _, _, _ = build_und(
            model,
            processor,
            prompt_adapter,
            instruction,
            hist_gray_images,
            past_actions_t,
            args.device,
        )
        visual_mask = und["visual_pos_masks"]
        visual_delta = (
            und["inputs_embeds"][0, visual_mask[0]]
            - und_hist_gray["inputs_embeds"][0, und_hist_gray["visual_pos_masks"][0]]
        ).float()
        all_delta = (und["inputs_embeds"] - und_hist_gray["inputs_embeds"]).float()

        segments_after = dict(segments_before)
        if hist_injected:
            vision_end_id = processor.tokenizer.convert_tokens_to_ids("<|vision_end|>")
            ids_list = input_ids[0].tolist()
            positions = [j for j, tid in enumerate(ids_list) if tid == vision_end_id]
            inject_pos = positions[-1] + 1 if positions else 0
            new_segments = {}
            for pos, seg in segments_after.items():
                new_segments[pos if pos < inject_pos else pos + hist_injected] = seg
            for h in range(hist_injected):
                new_segments[inject_pos + h] = "hist_action"
            segments_after = new_segments

        image_grid = vlm_inputs.get("image_grid_thw")
        video_grid = vlm_inputs.get("video_grid_thw")
        memory_grid = visual_memory_inputs.get("video_grid_thw")
        row = {
            "sample_id": sample_id,
            "instruction": instruction,
            "visual_memory_config": model.config.visual_memory,
            "num_pil_frames": len(pil_images),
            "use_video_mode": use_video_mode,
            "current_image_only": current_image_only,
            "user_content_types": [item.get("type") for item in user_content],
            "processor_images_len": len(processor_images or []),
            "processor_videos_len": len(processor_videos or []),
            "input_ids_shape": shape_of(input_ids),
            **placeholder_counts,
            "image_grid_thw": image_grid.detach().cpu().tolist() if image_grid is not None else None,
            "video_grid_thw": video_grid.detach().cpu().tolist() if video_grid is not None else None,
            "image_placeholder_feature_counts": grid_token_count(image_grid),
            "video_placeholder_feature_counts": grid_token_count(video_grid),
            "pixel_values_shape": shape_of(vlm_inputs.get("pixel_values")),
            "pixel_values_videos_shape": shape_of(vlm_inputs.get("pixel_values_videos")),
            "visual_memory_pixel_values_videos_shape": shape_of(visual_memory_inputs.get("pixel_values_videos")),
            "visual_memory_video_grid_thw": memory_grid.detach().cpu().tolist() if memory_grid is not None else None,
            "visual_memory_feature_counts_total": grid_token_count(memory_grid),
            "visual_memory_frames": int(memory_grid[:, 0].sum().item()) if memory_grid is not None else 0,
            "und_len_after_build_understander_condition": und_len,
            "hist_tokens_injected": hist_injected,
            "segments_before": count_segments(segments_before),
            "segments_after": count_segments(segments_after),
            "visual_pos_mask_count": int(und["visual_pos_masks"].sum().item()) if und.get("visual_pos_masks") is not None else None,
            "deepstack_shapes": [shape_of(x) for x in (und.get("deepstack_visual_embeds") or [])],
            "history_gray_current_visual_embed_l2_mean": float(visual_delta.norm(dim=-1).mean().item()),
            "history_gray_current_visual_embed_cos_dist_mean": float(
                (1.0 - torch.nn.functional.cosine_similarity(
                    und["inputs_embeds"][0, visual_mask[0]].float(),
                    und_hist_gray["inputs_embeds"][0, und_hist_gray["visual_pos_masks"][0]].float(),
                    dim=-1,
                )).mean().item()
            ),
            "history_gray_current_all_und_l2_mean": float(all_delta.norm(dim=-1).mean().item()),
        }
        rows.append(row)

        print(f"\n=== sample {sample_id} ===")
        print(json.dumps(row, ensure_ascii=False, indent=2)[:6000])

    summary = {
        "checkpoint": args.checkpoint,
        "prompt_path": prompt_path,
        "n": len(rows),
        "rows": rows,
    }
    (out_dir / "visual_token_inspection.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    lines = [
        "# Visual Memory Token Inspection",
        "",
        f"Checkpoint: `{args.checkpoint}`",
        f"Prompt: `{prompt_path}`",
        "",
        "| sample | frames | content | input image tokens | input video tokens | memory grid | und segments after | visual mask | hist-gray visual L2 | hist-gray visual cos dist |",
        "|---:|---:|---|---:|---:|---|---|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['sample_id']} | {row['num_pil_frames']} | `{row['user_content_types']}` | "
            f"{row['input_image_pad_tokens']} | {row['input_video_pad_tokens']} | "
            f"`{row['visual_memory_video_grid_thw']}` | `{row['segments_after']}` | "
            f"{row['visual_pos_mask_count']} | "
            f"{row['history_gray_current_visual_embed_l2_mean']:.4f} | "
            f"{row['history_gray_current_visual_embed_cos_dist_mean']:.4f} |"
        )
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[saved] {out_dir / 'summary.md'}")
    print(f"[saved] {out_dir / 'visual_token_inspection.json'}")


if __name__ == "__main__":
    main()
