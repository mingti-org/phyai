#!/usr/bin/env python3
"""Run offline perturbation on Enactive VLN-CE closed-loop visual snapshots through OneVLA perturbation probes.

This is a temporary bridge for external VLN-CE policies. It mirrors the
portable parts of Enactive's interpretability pack: text shuffle, image shuffle,
full-image ablations, current-frame patch occlusion, and strict visual
interventions such as current-frame replacement, history shuffle, and
current-only closed-loop snapshot test.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import logging.config
import math
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sample_sources import add_interpretability_source_args, load_visual_instruction_samples


ACTION_IDX_TO_ENV = {0: 1, 1: 2, 2: 3, 3: 0}
ACTION_IDX_TO_NAME = {0: "forward", 1: "left", 2: "right", 3: "stop"}
DEFAULT_REFERENCE_ROOT = "../reference/OneVLA"
DEFAULT_CHECKPOINT_RELATIVE_PATH = "checkpoints/onevla-checkpoint.pt"
ONEVLA_CHECKPOINT_HELP = (
    "OneVLA .pt checkpoint path. Defaults to "
    "<reference-root>/checkpoints/onevla-checkpoint.pt. "
    "The official OneVLA loader also requires config.yaml and "
    "dataset_statistics.json in the checkpoint run directory."
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _resolve_path(path: str | Path) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    return (_repo_root() / p).resolve()


def resolve_onevla_checkpoint(reference_root: str | Path, checkpoint: str | Path | None = None) -> Path:
    if checkpoint:
        return _resolve_path(checkpoint)
    return (_resolve_path(reference_root) / DEFAULT_CHECKPOINT_RELATIVE_PATH).resolve()


def validate_onevla_checkpoint_layout(checkpoint: Path) -> None:
    run_dir = checkpoint.parents[1] if len(checkpoint.parents) > 1 else checkpoint.parent
    required = [
        checkpoint,
        run_dir / "config.yaml",
        run_dir / "dataset_statistics.json",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "missing OneVLA checkpoint layout required by official loader:\n"
            + "\n".join(f"  - {path}" for path in missing)
            + "\nExpected layout: <run_dir>/config.yaml, "
            "<run_dir>/dataset_statistics.json, <run_dir>/checkpoints/*.pt"
        )


def _load_images(paths: list[str], image_size: int | None) -> list[Image.Image]:
    images: list[Image.Image] = []
    for item in paths:
        img = Image.open(_resolve_path(item)).convert("RGB")
        if image_size is not None and image_size > 0:
            img = img.resize((image_size, image_size))
        images.append(img)
    return images


def _resize_images(images: list[Image.Image], image_size: int | None) -> list[Image.Image]:
    out: list[Image.Image] = []
    for img in images:
        cur = img.convert("RGB")
        if image_size is not None and image_size > 0:
            cur = cur.resize((image_size, image_size))
        out.append(cur)
    return out


def load_source_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for sample in load_visual_instruction_samples(args):
        rows.append(
            {
                "sample_id": sample.sample_id,
                "source": sample.source_kind,
                "episode_id": sample.episode_id,
                "step": sample.step_id,
                "instruction": sample.instruction,
                "images": _resize_images(sample.images, args.image_size),
                "frame_paths": [],
                "source_path": sample.source_path,
                "understander_indices": sample.understander_indices,
            }
        )
    return rows


def _shuffle_words(text: str, rng: random.Random) -> str:
    words = text.split()
    if len(words) <= 1:
        return text
    shuffled = words[:]
    rng.shuffle(shuffled)
    return " ".join(shuffled)


def _opposite_left_right_instruction(text: str) -> str:
    """Swap left/right direction words while preserving a readable instruction."""
    placeholders = {
        "left": "__ENACTIVE_DIR_LEFT__",
        "right": "__ENACTIVE_DIR_RIGHT__",
    }

    def replace_with_placeholder(match: re.Match[str]) -> str:
        word = match.group(0)
        return placeholders[word.lower()]

    swapped = re.sub(r"\b(left|right)\b", replace_with_placeholder, text, flags=re.IGNORECASE)
    swapped = swapped.replace(placeholders["left"], "right")
    swapped = swapped.replace(placeholders["right"], "left")
    return swapped


def _generic_navigation_instruction() -> str:
    return "Navigate to the goal and stop when you arrive."


def _gray_images(images: list[Image.Image]) -> list[Image.Image]:
    return [Image.new("RGB", img.size, (128, 128, 128)) for img in images]


def _noise_images(images: list[Image.Image], rng: np.random.Generator) -> list[Image.Image]:
    out = []
    for img in images:
        arr = rng.integers(0, 256, size=(img.height, img.width, 3), dtype=np.uint8)
        out.append(Image.fromarray(arr, mode="RGB"))
    return out


def _shuffle_images(images: list[Image.Image], rng: random.Random) -> list[Image.Image]:
    if len(images) <= 1:
        return images[:]
    idxs = list(range(len(images)))
    rng.shuffle(idxs)
    return [images[i] for i in idxs]


def _shuffle_history_keep_current(images: list[Image.Image], rng: random.Random) -> list[Image.Image]:
    if len(images) <= 2:
        return images[:]
    idxs = list(range(len(images) - 1))
    rng.shuffle(idxs)
    return [images[i] for i in idxs] + [images[-1]]


def _reverse_history_keep_current(images: list[Image.Image]) -> list[Image.Image]:
    if len(images) <= 2:
        return images[:]
    return list(reversed(images[:-1])) + [images[-1]]


def _gray_history_keep_current(images: list[Image.Image]) -> list[Image.Image]:
    if len(images) <= 1:
        return images[:]
    return [Image.new("RGB", img.size, (128, 128, 128)) for img in images[:-1]] + [images[-1]]


def _current_only(images: list[Image.Image]) -> list[Image.Image]:
    return [images[-1]] if images else []


def _replace_current_with(images: list[Image.Image], replacement: Image.Image) -> list[Image.Image]:
    if not images:
        return []
    out = [img.copy() for img in images]
    out[-1] = replacement.copy().resize(out[-1].size)
    return out


def _patch_gray_current(images: list[Image.Image], row: int, col: int, grid: int) -> list[Image.Image]:
    out = [img.copy() for img in images]
    if not out:
        return out
    img = out[-1].copy()
    arr = np.asarray(img).copy()
    h, w = arr.shape[:2]
    y0 = round(row * h / grid)
    y1 = round((row + 1) * h / grid)
    x0 = round(col * w / grid)
    x1 = round((col + 1) * w / grid)
    arr[y0:y1, x0:x1, :] = 128
    out[-1] = Image.fromarray(arr, mode="RGB")
    return out


def _patch_region_current(images: list[Image.Image], box: tuple[float, float, float, float]) -> list[Image.Image]:
    out = [img.copy() for img in images]
    if not out:
        return out
    img = out[-1].copy()
    arr = np.asarray(img).copy()
    h, w = arr.shape[:2]
    x0, y0, x1, y1 = box
    px0 = int(round(max(0.0, min(1.0, x0)) * w))
    px1 = int(round(max(0.0, min(1.0, x1)) * w))
    py0 = int(round(max(0.0, min(1.0, y0)) * h))
    py1 = int(round(max(0.0, min(1.0, y1)) * h))
    arr[py0:py1, px0:px1, :] = 128
    out[-1] = Image.fromarray(arr, mode="RGB")
    return out


def _semantic_proxy_regions() -> dict[str, tuple[float, float, float, float]]:
    return {
        "semantic_proxy_center_doorway": (0.32, 0.18, 0.68, 0.78),
        "semantic_proxy_left_exit": (0.00, 0.16, 0.48, 0.86),
        "semantic_proxy_right_exit": (0.52, 0.16, 1.00, 0.86),
        "semantic_proxy_far_center": (0.24, 0.00, 0.76, 0.52),
        "semantic_proxy_floor_path": (0.22, 0.48, 0.78, 1.00),
    }


def _hamming_distance(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    return sum(1 for i in range(n) if a[i] != b[i]) + abs(len(a) - len(b))


def _stable_action_seed(sample_id: Any, base_seed: int) -> int:
    text = str(sample_id)
    return int(base_seed + sum((idx + 1) * ord(ch) for idx, ch in enumerate(text))) % (2**31 - 1)


def _install_onevla_logging_fallback() -> Any | None:
    """Let OneVLA import without rich; this only downgrades its console logger."""
    if importlib.util.find_spec("rich") is not None:
        return None

    original_dict_config = logging.config.dictConfig

    def patched_dict_config(config: Any) -> Any:
        if not isinstance(config, dict):
            return original_dict_config(config)
        patched = copy.deepcopy(config)
        for handler in patched.get("handlers", {}).values():
            if handler.get("class") == "rich.logging.RichHandler":
                handler["class"] = "logging.StreamHandler"
                for key in (
                    "rich_tracebacks",
                    "show_path",
                    "markup",
                    "omit_repeated_times",
                    "show_time",
                    "show_level",
                ):
                    handler.pop(key, None)
        return original_dict_config(patched)

    logging.config.dictConfig = patched_dict_config
    return original_dict_config


def _patch_onevla_qwen_runtime(qwen_model_path: Path | None, attn_implementation: str | None) -> Any | None:
    """Patch OneVLA's hard-coded Qwen processor/cache choices for local offline test."""
    if qwen_model_path is None and attn_implementation is None:
        return None

    import transformers

    original_processor = transformers.AutoProcessor.from_pretrained
    from transformers import Qwen2_5_VLForConditionalGeneration

    original_qwen_loader = Qwen2_5_VLForConditionalGeneration.from_pretrained

    def should_redirect(model_id: Any) -> bool:
        model_text = str(model_id)
        return "Qwen2.5-VL-3B-Instruct" in model_text or model_text.startswith("/root/.cache/")

    def patched_processor_from_pretrained(cls: Any, model_id: Any, *args: Any, **kwargs: Any) -> Any:
        if qwen_model_path is not None and should_redirect(model_id):
            model_id = str(qwen_model_path)
            kwargs.pop("cache_dir", None)
            kwargs.pop("local_files_only", None)
        return original_processor(model_id, *args, **kwargs)

    def patched_qwen_from_pretrained(cls: Any, model_id: Any, *args: Any, **kwargs: Any) -> Any:
        if qwen_model_path is not None and should_redirect(model_id):
            model_id = str(qwen_model_path)
            kwargs.pop("cache_dir", None)
            kwargs["local_files_only"] = True
        if attn_implementation:
            kwargs["attn_implementation"] = attn_implementation
        return original_qwen_loader(model_id, *args, **kwargs)

    transformers.AutoProcessor.from_pretrained = classmethod(patched_processor_from_pretrained)
    Qwen2_5_VLForConditionalGeneration.from_pretrained = classmethod(patched_qwen_from_pretrained)

    def restore() -> None:
        transformers.AutoProcessor.from_pretrained = original_processor
        Qwen2_5_VLForConditionalGeneration.from_pretrained = original_qwen_loader

    return restore


def _plot_sample(
    *,
    sample_id: str,
    current_image: Image.Image,
    metrics: dict[str, dict[str, Any]],
    occlusion_grid: np.ndarray | None,
    semantic_regions: dict[str, tuple[float, float, float, float]] | None,
    output_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [k for k in metrics.keys() if k != "baseline" and k != "occlusion"]
    values = [float(metrics[k].get("first_r2r_l2", 0.0)) for k in names]

    if occlusion_grid is not None and occlusion_grid.size:
        fig, axes = plt.subplots(1, 4, figsize=(19, 4))
    else:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        axes = list(axes)

    axes[0].imshow(current_image)
    axes[0].set_title("current frame")
    axes[0].axis("off")

    axes[1].imshow(current_image)
    if semantic_regions:
        w, h = current_image.size
        for name, (x0, y0, x1, y1) in semantic_regions.items():
            axes[1].add_patch(
                plt.Rectangle(
                    (x0 * w, y0 * h),
                    (x1 - x0) * w,
                    (y1 - y0) * h,
                    fill=False,
                    edgecolor="red",
                    linewidth=1.2,
                )
            )
            axes[1].text(x0 * w, y0 * h, name.replace("semantic_proxy_", ""), color="yellow", fontsize=6)
    axes[1].set_title("semantic-proxy boxes")
    axes[1].axis("off")

    axes[2].bar(range(len(names)), values, color="#4C78A8")
    axes[2].set_xticks(range(len(names)))
    axes[2].set_xticklabels(names, rotation=35, ha="right", fontsize=7)
    axes[2].set_ylabel("L2 vs baseline first R2R logits")
    axes[2].set_title("perturbations")

    if occlusion_grid is not None and occlusion_grid.size:
        im = axes[3].imshow(occlusion_grid, cmap="magma")
        axes[3].set_title("current-frame occlusion")
        fig.colorbar(im, ax=axes[3], fraction=0.046, pad=0.04)

    fig.suptitle(sample_id)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


@dataclass
class PolicyOutput:
    raw: dict[str, Any]
    normalized_actions: np.ndarray
    r2r_actions: np.ndarray
    action_ids: list[int]
    action_names: list[str]

    @property
    def first_r2r(self) -> np.ndarray:
        return self.r2r_actions[0] if len(self.r2r_actions) else np.zeros((4,), dtype=np.float32)


class MockPolicy:
    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)

    def predict(self, images: list[Image.Image], instruction: str, action_seed: int | None = None) -> PolicyOutput:
        # Deterministic enough for pipeline smoke tests, not for conclusions.
        key = sum(ord(c) for c in instruction) + len(images) * 17 + int(action_seed or 0)
        rng = np.random.default_rng(key)
        r2r = rng.normal(size=(4, 4)).astype(np.float32)
        action_ids = [ACTION_IDX_TO_ENV[int(np.argmax(row))] for row in r2r]
        return PolicyOutput(
            raw={"backend": "mock"},
            normalized_actions=r2r,
            r2r_actions=r2r,
            action_ids=action_ids,
            action_names=[ACTION_IDX_TO_NAME[{1: 0, 2: 1, 3: 2, 0: 3}[a]] for a in action_ids],
        )


class OneVLAPolicy:
    def __init__(
        self,
        *,
        reference_root: Path,
        checkpoint: Path,
        device: str,
        r2r_action_start: int,
        r2r_action_end: int,
        qwen_model_path: Path | None,
        attn_implementation: str | None,
    ):
        if not reference_root.exists():
            raise FileNotFoundError(f"missing reference root: {reference_root}")
        validate_onevla_checkpoint_layout(checkpoint)
        sys.path.insert(0, str(reference_root))
        original_dict_config = _install_onevla_logging_fallback()
        try:
            from OneVLA.model.framework.base_framework import baseframework
        except ModuleNotFoundError as exc:
            if exc.name == "qwen_vl_utils":
                raise ModuleNotFoundError(
                    "OneVLA requires qwen-vl-utils in the Python environment "
                    "for Qwen-VL visual preprocessing."
                ) from exc
            raise
        finally:
            if original_dict_config is not None:
                logging.config.dictConfig = original_dict_config

        import torch

        self.torch = torch
        restore_qwen_runtime = _patch_onevla_qwen_runtime(qwen_model_path, attn_implementation)
        try:
            self.model = baseframework.from_pretrained(str(checkpoint))
        except ModuleNotFoundError as exc:
            if exc.name == "qwen_vl_utils":
                raise ModuleNotFoundError(
                    "OneVLA requires qwen-vl-utils in the Python environment "
                    "for Qwen-VL visual preprocessing."
                ) from exc
            raise
        finally:
            if restore_qwen_runtime is not None:
                restore_qwen_runtime()
        self.model = self.model.to(device)
        self.model.eval()
        self.device = device
        self.r2r_action_start = int(r2r_action_start)
        self.r2r_action_end = int(r2r_action_end)

    def _slice_r2r(self, actions: np.ndarray) -> np.ndarray:
        if actions.ndim == 1:
            actions = actions[None, :]
        if actions.shape[-1] >= self.r2r_action_end:
            return actions[:, self.r2r_action_start : self.r2r_action_end]
        return actions[:, :4]

    @staticmethod
    def _to_action_ids(r2r_actions: np.ndarray) -> list[int]:
        ids: list[int] = []
        for row in r2r_actions:
            idx = int(np.argmax(row))
            ids.append(ACTION_IDX_TO_ENV.get(idx, 1))
        return ids

    def predict(self, images: list[Image.Image], instruction: str, action_seed: int | None = None) -> PolicyOutput:
        if action_seed is not None:
            self.torch.manual_seed(int(action_seed))
            if self.torch.cuda.is_available():
                self.torch.cuda.manual_seed_all(int(action_seed))
        with self.torch.no_grad():
            result = self.model.predict_action(
                batch_images=[images],
                instructions=[instruction],
                state=None,
                generate_text=False,
            )
        normalized = np.asarray(result.get("normalized_actions"), dtype=np.float32)
        if normalized.ndim == 3:
            normalized = normalized[0]
        r2r = self._slice_r2r(normalized)
        action_ids = self._to_action_ids(r2r)
        inv = {1: 0, 2: 1, 3: 2, 0: 3}
        return PolicyOutput(
            raw={k: v for k, v in result.items() if k != "normalized_actions"},
            normalized_actions=normalized,
            r2r_actions=r2r,
            action_ids=action_ids,
            action_names=[ACTION_IDX_TO_NAME[inv[a]] for a in action_ids],
        )


def _compare(base: PolicyOutput, cur: PolicyOutput) -> dict[str, Any]:
    first_delta = cur.first_r2r - base.first_r2r
    full_len = min(len(base.r2r_actions), len(cur.r2r_actions))
    if full_len:
        full_delta = cur.r2r_actions[:full_len] - base.r2r_actions[:full_len]
        full_l2 = float(np.linalg.norm(full_delta) / math.sqrt(full_delta.size))
    else:
        full_l2 = 0.0
    return {
        "first_r2r_l2": float(np.linalg.norm(first_delta)),
        "chunk_r2r_rmse": full_l2,
        "first_action_changed": bool(cur.action_ids[:1] != base.action_ids[:1]),
        "action_hamming": int(_hamming_distance(base.action_ids, cur.action_ids)),
        "action_ids": cur.action_ids,
        "action_names": cur.action_names,
        "first_r2r": cur.first_r2r.tolist(),
    }


TEXT_VARIANTS = {
    "text_shuffle",
    "text_empty",
    "text_generic",
    "opposite_instruction",
}
IMAGE_VARIANTS = {"image_shuffle", "gray_image", "noise_image"}
TEMPORAL_VARIANTS = {
    "current_gray",
    "current_noise",
    "current_from_early_history",
    "history_shuffle_keep_current",
    "history_reverse_keep_current",
    "history_gray_keep_current",
    "current_only_single_frame",
}
SEMANTIC_VARIANTS = set(_semantic_proxy_regions().keys())
OCCLUSION_VARIANTS = {"occlusion"}
ALL_VARIANTS = TEXT_VARIANTS | IMAGE_VARIANTS | TEMPORAL_VARIANTS | SEMANTIC_VARIANTS | OCCLUSION_VARIANTS


def _build_variant_inputs(
    *,
    images: list[Image.Image],
    instruction: str,
    requested_variants: set[str],
    rng: random.Random,
    np_rng: np.random.Generator,
) -> tuple[dict[str, tuple[list[Image.Image], str]], dict[str, str]]:
    variants: dict[str, tuple[list[Image.Image], str]] = {}
    if "text_shuffle" in requested_variants:
        variants["text_shuffle"] = (images, _shuffle_words(instruction, rng))
    if "text_empty" in requested_variants:
        variants["text_empty"] = (images, "")
    if "text_generic" in requested_variants:
        variants["text_generic"] = (images, _generic_navigation_instruction())
    if "opposite_instruction" in requested_variants:
        variants["opposite_instruction"] = (images, _opposite_left_right_instruction(instruction))
    if "image_shuffle" in requested_variants:
        variants["image_shuffle"] = (_shuffle_images(images, rng), instruction)
    if "gray_image" in requested_variants:
        variants["gray_image"] = (_gray_images(images), instruction)
    if "noise_image" in requested_variants:
        variants["noise_image"] = (_noise_images(images, np_rng), instruction)
    if "current_only_single_frame" in requested_variants:
        variants["current_only_single_frame"] = (_current_only(images), instruction)

    if len(images) > 1:
        if "current_gray" in requested_variants:
            variants["current_gray"] = (
                _replace_current_with(images, Image.new("RGB", images[-1].size, (128, 128, 128))),
                instruction,
            )
        if "current_noise" in requested_variants:
            variants["current_noise"] = (_replace_current_with(images, _noise_images([images[-1]], np_rng)[0]), instruction)
        if "current_from_early_history" in requested_variants:
            variants["current_from_early_history"] = (_replace_current_with(images, images[0]), instruction)
        if "history_shuffle_keep_current" in requested_variants:
            variants["history_shuffle_keep_current"] = (_shuffle_history_keep_current(images, rng), instruction)
        if "history_reverse_keep_current" in requested_variants:
            variants["history_reverse_keep_current"] = (_reverse_history_keep_current(images), instruction)
        if "history_gray_keep_current" in requested_variants:
            variants["history_gray_keep_current"] = (_gray_history_keep_current(images), instruction)

    for name, box in _semantic_proxy_regions().items():
        if name in requested_variants:
            variants[name] = (_patch_region_current(images, box), instruction)

    variant_instructions = {
        name: variant_instruction
        for name, (_, variant_instruction) in variants.items()
        if variant_instruction != instruction
    }
    return variants, variant_instructions


def _run_one_sample(
    *,
    row: dict[str, Any],
    policy: Any,
    args: argparse.Namespace,
    rng: random.Random,
    np_rng: np.random.Generator,
    output_dir: Path,
    requested_variants: set[str] | None = None,
    output_stem: str = "onevla_replay",
) -> dict[str, Any]:
    requested_variants = set(requested_variants or ALL_VARIANTS)
    if "images" in row:
        images = [img.copy() for img in row["images"]]
    else:
        images = _load_images(row["frame_paths"], image_size=args.image_size)
    instruction = row["instruction"]
    action_seed = _stable_action_seed(row["sample_id"], args.seed)

    baseline = policy.predict(images, instruction, action_seed=action_seed)
    metrics: dict[str, dict[str, Any]] = {
        "baseline": {
            "action_seed": action_seed,
            "action_ids": baseline.action_ids,
            "action_names": baseline.action_names,
            "first_r2r": baseline.first_r2r.tolist(),
            "chunk_shape": list(baseline.r2r_actions.shape),
        }
    }

    variants, variant_instructions = _build_variant_inputs(
        images=images,
        instruction=instruction,
        requested_variants=requested_variants,
        rng=rng,
        np_rng=np_rng,
    )

    for name, (variant_images, variant_instruction) in variants.items():
        pred = policy.predict(variant_images, variant_instruction, action_seed=action_seed)
        metrics[name] = _compare(baseline, pred)

    occ_grid = None
    if "occlusion" in requested_variants and args.occlusion_grid and args.occlusion_grid > 0:
        grid = int(args.occlusion_grid)
        occ_grid = np.zeros((grid, grid), dtype=np.float32)
        occ_cells = []
        for r in range(grid):
            for c in range(grid):
                pred = policy.predict(
                    _patch_gray_current(images, r, c, grid),
                    instruction,
                    action_seed=action_seed,
                )
                cmp = _compare(baseline, pred)
                occ_grid[r, c] = float(cmp["first_r2r_l2"])
                occ_cells.append({"row": r, "col": c, **cmp})
        metrics["occlusion"] = {
            "grid_size": grid,
            "max_first_r2r_l2": float(occ_grid.max()) if occ_grid.size else 0.0,
            "mean_first_r2r_l2": float(occ_grid.mean()) if occ_grid.size else 0.0,
            "cells": occ_cells,
        }

    if not args.no_plots and images:
        _plot_sample(
            sample_id=str(row["sample_id"]),
            current_image=images[-1],
            metrics=metrics,
            occlusion_grid=occ_grid,
            semantic_regions=_semantic_proxy_regions(),
            output_path=output_dir / f"{row['sample_id']}_{output_stem}.png",
        )

    return {
        "sample_id": row["sample_id"],
        "episode_id": row.get("episode_id"),
        "step": row.get("step"),
        "instruction": instruction,
        "variant_instructions": variant_instructions,
        "frame_paths": row.get("frame_paths", []),
        "source_path": row.get("source_path", ""),
        "metrics": metrics,
    }


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    variant_names = [
        "text_shuffle",
        "text_empty",
        "text_generic",
        "opposite_instruction",
        "image_shuffle",
        "gray_image",
        "noise_image",
        "current_gray",
        "current_noise",
        "current_from_early_history",
        "history_shuffle_keep_current",
        "history_reverse_keep_current",
        "history_gray_keep_current",
        "current_only_single_frame",
        *_semantic_proxy_regions().keys(),
    ]
    summary: dict[str, Any] = {"num_samples": len(rows), "variants": {}}
    for name in variant_names:
        vals = []
        changed = 0
        for row in rows:
            m = row["metrics"].get(name)
            if not m:
                continue
            vals.append(float(m.get("first_r2r_l2", 0.0)))
            changed += int(bool(m.get("first_action_changed", False)))
        summary["variants"][name] = {
            "mean_first_r2r_l2": float(np.mean(vals)) if vals else 0.0,
            "max_first_r2r_l2": float(np.max(vals)) if vals else 0.0,
            "first_action_changed_rate": float(changed / len(vals)) if vals else 0.0,
        }
    occ_vals = []
    for row in rows:
        occ = row["metrics"].get("occlusion")
        if occ:
            occ_vals.append(float(occ.get("max_first_r2r_l2", 0.0)))
    summary["occlusion"] = {
        "mean_max_first_r2r_l2": float(np.mean(occ_vals)) if occ_vals else 0.0,
        "max_first_r2r_l2": float(np.max(occ_vals)) if occ_vals else 0.0,
    }
    groups = {
        "instruction_perturbation": [
            "text_shuffle",
            "text_empty",
            "text_generic",
            "opposite_instruction",
        ],
        "semantic_occlusion": list(_semantic_proxy_regions().keys()),
        "current_frame_replacement": ["current_gray", "current_noise", "current_from_early_history"],
        "history_order_or_removal": [
            "history_shuffle_keep_current",
            "history_reverse_keep_current",
            "history_gray_keep_current",
        ],
        "current_only": ["current_only_single_frame"],
    }
    summary["groups"] = {}
    for group, names in groups.items():
        vals = [
            float(summary["variants"].get(name, {}).get("mean_first_r2r_l2", 0.0))
            for name in names
            if name in summary["variants"]
        ]
        changed_rates = [
            float(summary["variants"].get(name, {}).get("first_action_changed_rate", 0.0))
            for name in names
            if name in summary["variants"]
        ]
        summary["groups"][group] = {
            "variants": names,
            "mean_first_r2r_l2_over_variants": float(np.mean(vals)) if vals else None,
            "mean_first_action_changed_rate": float(np.mean(changed_rates)) if changed_rates else None,
        }
    return summary


def _build_policy(args: argparse.Namespace) -> Any:
    if args.backend == "mock":
        return MockPolicy(seed=args.seed)
    checkpoint = resolve_onevla_checkpoint(args.reference_root, args.checkpoint)
    return OneVLAPolicy(
        reference_root=_resolve_path(args.reference_root),
        checkpoint=checkpoint,
        device=args.device,
        r2r_action_start=args.r2r_action_start,
        r2r_action_end=args.r2r_action_end,
        qwen_model_path=_resolve_path(args.qwen_model_path) if args.qwen_model_path else None,
        attn_implementation=args.attn_implementation or None,
    )


def run_replay_analysis(
    *,
    args: argparse.Namespace,
    requested_variants: set[str],
    output_stem: str,
) -> None:
    requested_variants = set(requested_variants)
    unknown = requested_variants - ALL_VARIANTS
    if unknown:
        raise ValueError(f"unknown OneVLA closed-loop snapshot variants: {sorted(unknown)}")

    rows = load_source_rows(args)
    if not rows:
        raise ValueError(f"no samples found for source={args.source}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    policy = _build_policy(args)
    rng = random.Random(args.seed)
    np_rng = np.random.default_rng(args.seed)
    result_rows = []
    jsonl_path = output_dir / f"{output_stem}_metrics.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in rows:
            result = _run_one_sample(
                row=row,
                policy=policy,
                args=args,
                rng=rng,
                np_rng=np_rng,
                output_dir=output_dir,
                requested_variants=requested_variants,
                output_stem=output_stem,
            )
            result_rows.append(result)
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
            print(
                f"[sample] {result['sample_id']} "
                f"baseline={result['metrics']['baseline']['action_names'][:4]}"
            )

    summary = _summarize(result_rows)
    summary["backend"] = args.backend
    summary["source"] = args.source
    summary["dataset_config"] = getattr(args, "dataset_config", "")
    summary["closed_loop_dir"] = getattr(args, "closed_loop_dir", "")
    summary["reference_root"] = args.reference_root
    summary["checkpoint"] = args.checkpoint
    summary["resolved_checkpoint"] = str(resolve_onevla_checkpoint(args.reference_root, args.checkpoint))
    summary["requested_variants"] = sorted(requested_variants)
    summary_path = output_dir / f"{output_stem}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote metrics: {jsonl_path}")
    print(f"wrote summary: {summary_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "OneVLA perturbation diagnostic. Pass exactly one explicit source: "
            "--source dataset with --dataset_config/--data-checkpoint, or "
            "--source closed_loop with --closed_loop_dir."
        )
    )
    p.add_argument("--output-dir", required=True)
    p.add_argument("--backend", choices=["onevla", "mock"], default="onevla")
    p.add_argument("--reference-root", default=DEFAULT_REFERENCE_ROOT)
    p.add_argument("--checkpoint", default="", help=ONEVLA_CHECKPOINT_HELP)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--qwen-model-path", default="", help="Local Qwen2.5-VL-3B-Instruct directory.")
    p.add_argument("--attn-implementation", default="", help="Override Qwen attention implementation, e.g. eager.")
    add_interpretability_source_args(
        p,
        checkpoint_help=(
            "Enactive checkpoint used only when --source dataset to build dataset samples "
            "with Enactive's processor/metadata/prompt layout."
        ),
    )
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--occlusion-grid", type=int, default=3)
    p.add_argument("--r2r-action-start", type=int, default=3)
    p.add_argument("--r2r-action-end", type=int, default=7)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-plots", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_replay_analysis(args=args, requested_variants=ALL_VARIANTS, output_stem="onevla_replay_perturbations")


if __name__ == "__main__":
    main()
