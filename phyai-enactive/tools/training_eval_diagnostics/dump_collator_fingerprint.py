#!/usr/bin/env python
"""Step-0 golden batch fingerprint（盯炉第 0 层：数据/Prompt/Collator 契约指纹）.

固定一组确定性样本，走【真实训练数据管线】(dataset backend → VLACoTrainDataCollator)，
不加载模型权重（CPU-only），输出一个紧凑 JSON 指纹。后续 run 带 --reference 与
历史指纹比对，能在 step-0 就拦截静默的数据 / prompt / tokenizer / collator 漂移，
而不是训了几天才发现。

    uv run python tools/training_eval_diagnostics/dump_collator_fingerprint.py \
        output/<run>/checkpoint-XXXX \
        --data-config scripts/configs/data/<experiment>.yaml \
        [--num-samples 8] [--seed 0] \
        [--output outputs/training_analysis/collator_fingerprint/<name>.json] \
        [--reference <previous.json>]

退出码：0 = 正常（无 --reference，或与 reference 一致）；1 = 检测到漂移。

确定性策略（重跑必须逐位一致）：
- 数据配置强制 shuffle=false、seed=--seed（sharded trajectory 调度器/混采全部走 seeded rng）；
- 训练增广（VideoColorJitter/VideoCrop）内部用【无种子】np.random.default_rng()，
  本工具在进程内补丁 np.random.default_rng：无参调用返回 (seed + 调用计数) 派生的
  generator，带参调用原样透传 —— 调度器种子行为不受影响；
- collator 的 context-mix 子模式采样用 python random：collate 前 random.seed(seed)；
- 单进程零 worker 迭代数据集，直接调用 collator，不经 DataLoader。
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import logging
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from enactive.core.checkpoint.schema import CHECKPOINT_MANIFEST_FILENAME
from enactive.evaluation.open_loop.runtime import patch_eval_config_with_checkpoint_normalization

TOOL_VERSION = "collator_fingerprint_v1"
REPO_ROOT = Path(__file__).resolve().parents[2]

logging.basicConfig(level=logging.INFO, format="[fingerprint] %(levelname)s %(message)s")
logger = logging.getLogger("collator_fingerprint")

# meta 里参与漂移比对的字段（其余 meta 字段仅作记录，如绝对路径/时间无关项）。
COMPARED_META_KEYS = (
    "tool_version",
    "num_samples",
    "seed",
    "context_mix",
    "data_config_md5",
    "prompt_md5",
    "processor_class",
    "tokenizer_class",
    "collator_kwargs",
)


# ---------------------------------------------------------------------------
# Determinism shims
# ---------------------------------------------------------------------------


def install_deterministic_rng(seed: int) -> None:
    """Make unseeded np.random.default_rng() calls deterministic.

    sharded trajectory 的训练增广 (VideoColorJitterTransform / VideoCropTransform) 在
    __call__ 内用 ``np.random.default_rng()``（OS 熵），任何种子都拦不住。这里
    把无参调用替换成 (seed + 调用序号) 派生的 generator；带参调用原样透传，
    不影响 scheduler / mixture 的 seeded rng 行为。
    """
    original = np.random.default_rng
    counter = itertools.count()

    def _default_rng(seed_arg=None, *args, **kwargs):
        if seed_arg is None and not args and not kwargs:
            return original(seed + 7919 * (1 + next(counter)))
        return original(seed_arg, *args, **kwargs)

    np.random.default_rng = _default_rng


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Checkpoint-derived runtime (processor / prompt / tokenizer; NO model weights)
# ---------------------------------------------------------------------------


def _md5_file(path: str | Path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def _md5_text(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def _find_checkpoint_file(ckpt_dir: Path, name: str) -> Path:
    for base in (ckpt_dir, ckpt_dir.parent):
        candidate = base / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"{name} not found in {ckpt_dir} or its parent")


def _register_policy_auto_config() -> None:
    """Register the brand-neutral checkpoint config for AutoProcessor."""
    try:
        from transformers import AutoConfig

        from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig

        AutoConfig.register(ActionFlowConfig.model_type, ActionFlowConfig, exist_ok=True)
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("Policy AutoConfig registration skipped: %s", exc)


def build_runtime(ckpt_dir: Path, data_config_override: str | None) -> dict:
    """Resolve checkpoint runtime state plus an explicitly supplied data config.

    模型权重相关的 collator 口径（visual memory 类型 / geometry memory / state 输入
    模式 / enable_summary）全部从 checkpoint 的 config.json 读取，不加载 weights。
    """
    from transformers import AutoProcessor

    from enactive.runtime.inference.navigation.checkpoint_runtime import (
        resolve_reduce_action_horizon_stats,
        resolve_trajectory_representation,
    )
    from enactive.core.checkpoint.loading import (
        find_action_tokenizer_config,
        resolve_prompt_path,
        safe_load_json,
    )
    from enactive.runtime.inference.common.model_modes import geometry_memory_enabled, visual_memory_type_from_config
    from enactive.modeling.components.visual_memory.processor import align_video_processor_to_image_processor
    from enactive.core.prompt.config import resolve_num_understander_images

    _register_policy_auto_config()

    model_cfg_dict = safe_load_json(ckpt_dir / "config.json") or {}
    # model_modes helpers expect attribute access (model.config style); wrap the dict.
    model_cfg = SimpleNamespace(**model_cfg_dict)

    if not data_config_override:
        raise ValueError(
            "--data-config is required: dataset configuration is an external input and is not stored in checkpoints"
        )
    data_config_path = Path(data_config_override).expanduser()
    if not data_config_path.is_file():
        raise FileNotFoundError(f"Data config does not exist: {data_config_path}")
    metadata_path = _find_checkpoint_file(ckpt_dir, "vla_metadata.json")
    manifest_path = _find_checkpoint_file(ckpt_dir, CHECKPOINT_MANIFEST_FILENAME)
    manifest_payload = safe_load_json(manifest_path) or {}
    manifest = manifest_payload.get("runtime") or {}
    if not isinstance(manifest, dict):
        raise ValueError(f"Invalid runtime object in {manifest_path}")

    prompt_path, prompt_source = resolve_prompt_path(ckpt_dir)
    if not os.path.exists(prompt_path):
        raise FileNotFoundError(f"Resolved prompt path does not exist: {prompt_path} ({prompt_source})")

    processor = AutoProcessor.from_pretrained(str(ckpt_dir), fix_mistral_regex=True)

    visual_memory_cfg = model_cfg_dict.get("visual_memory")
    visual_memory_type = visual_memory_type_from_config(model_cfg)
    understander_memory_size = int(
        resolve_num_understander_images(prompt_path, default=manifest.get("understander_memory_size") or 2) or 2
    )
    # 训练在 collator 编码前对齐 video/image processor 的 spatial grid（video_vit 必需）。
    # qwen3_vl 的实现只需要 processor，不需要模型，直接调用底层 helper。
    if visual_memory_type == "video_vit":
        align_video_processor_to_image_processor(processor, num_frames=understander_memory_size, logger=logger)

    tok_cfg_path = find_action_tokenizer_config(ckpt_dir)

    return {
        "model_cfg_dict": model_cfg_dict,
        "model_cfg": model_cfg,
        "data_config_path": data_config_path,
        "metadata_path": metadata_path,
        "manifest": manifest,
        "prompt_path": prompt_path,
        "prompt_source": prompt_source,
        "processor": processor,
        "tok_cfg_path": tok_cfg_path,
        "visual_memory_cfg": visual_memory_cfg,
        "visual_memory_type": visual_memory_type,
        "geometry_memory_enabled": geometry_memory_enabled(model_cfg),
        "understander_memory_size": understander_memory_size,
        "trajectory_representation": resolve_trajectory_representation(ckpt_dir),
        "reduce_action_horizon_stats": resolve_reduce_action_horizon_stats(ckpt_dir),
    }


def _patch_config_for_fingerprint(raw_cfg: dict, ckpt_dir: Path, seed: int) -> dict:
    """Force determinism + checkpoint-local norm stats onto the data config.

    - shuffle=false / seed=--seed：dataset 调度器、length-group、混采全部
      seeded，关 shuffle 后样本流完全由 seed 决定；
    - 数据合同支持时，顶层 premerged_norm_stats_path 指向 checkpoint 的 normalization.json，避免重算 stats。
    """
    cfg = patch_eval_config_with_checkpoint_normalization(raw_cfg, ckpt_dir)[0]
    cfg["shuffle"] = False
    cfg["seed"] = int(seed)
    return cfg


def collect_samples(rt: dict, args: argparse.Namespace) -> list[dict]:
    """Build the real training dataset pipeline and take the first N samples."""
    from enactive.data.vla import build_vla_data, read_dataset_config

    raw_cfg = read_dataset_config(rt["data_config_path"])
    patched_cfg = _patch_config_for_fingerprint(raw_cfg, args.checkpoint_dir, args.seed)

    manifest = rt["manifest"]
    data_args = SimpleNamespace(
        memory_size=int(manifest.get("memory_size") or 8),
        understander_memory_size=rt["understander_memory_size"],
        memory_step=int(manifest.get("memory_step") or 4),
        goal_step=int(manifest.get("goal_step") or 60),
        group_by_vla_length=False,
    )
    training_args = SimpleNamespace(
        eval_strategy="no",
        per_device_train_batch_size=args.num_samples,
        per_device_eval_batch_size=args.num_samples,
        world_size=1,
        process_index=0,
        seed=args.seed,
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        output_dir=None,
    )
    vla_build = build_vla_data(
        config_path=rt["data_config_path"],
        config_data=patched_cfg,
        requested_backend="auto",
        data_args=data_args,
        training_args=training_args,
        traj_repr=rt["trajectory_representation"],
        resolved_inject_rel_pose_generator=bool(rt["model_cfg_dict"].get("inject_rel_pose_generator", False)),
        world_size=1,
        rank=0,
        is_main_process=True,
        transform_metadata=None,
        inspect_sample=False,
    )
    dataset = vla_build.train_dataset

    samples: list[dict] = []
    for sample in dataset:
        samples.append(sample)
        if len(samples) >= args.num_samples:
            break
    if len(samples) < args.num_samples:
        raise RuntimeError(f"Dataset yielded only {len(samples)}/{args.num_samples} samples")
    return samples


def build_collator(rt: dict, context_mix: str):
    """Construct VLACoTrainDataCollator with training-parity kwargs, sans model."""
    from enactive.modeling.components.fast_tokenizer import load_action_tokenizer
    from enactive.runtime.inference.navigation.normalization import MetadataNormalizer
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

    model_cfg_dict = rt["model_cfg_dict"]
    visual_memory_cfg = rt["visual_memory_cfg"] or {}
    enable_summary = bool(model_cfg_dict.get("enable_summary", False))
    prompt_adapter = load_prompt_adapter(rt["prompt_path"])
    parsed_context_mix = parse_context_mix(context_mix or "")
    needs_action_tokenizer = bool(
        context_mix_requires_future_tokens(parsed_context_mix)
        or (
            prompt_adapter.uses_action_tokenizer
            and parsed_context_mix
            and not context_mix_uses_only_none(parsed_context_mix)
        )
    )

    collator_kwargs = {
        "include_goal_text_labels": context_mix_requires_cot_label(parsed_context_mix),
        "enable_prompt_only_branch_training": bool(
            parsed_context_mix
            and not context_mix_uses_only_none(parsed_context_mix)
            and not context_mix_requires_generator_label_context(parsed_context_mix)
        ),
        "context_mix": context_mix,
        "enable_summary": enable_summary,
        "state_input_mode": normalize_state_input_mode(model_cfg_dict.get("state_input_mode") or "gen"),
        "current_image_only_when_video_mode": (
            rt["visual_memory_type"] == "video_vit"
            and str(visual_memory_cfg.get("output_mode", "current_only")) == "current_only"
        ),
        "enable_geometry_memory": bool(rt["geometry_memory_enabled"]),
        "geometry_current_image_only": bool(
            (model_cfg_dict.get("geometry_memory") or {}).get("vlm_current_image_only", True)
        ),
    }
    collator = VLACoTrainDataCollator(
        rt["processor"],
        target_dtype=torch.float32,  # CPU-only tool; stats are computed in fp32 regardless
        prompt_path=rt["prompt_path"],
        **collator_kwargs,
    )
    if needs_action_tokenizer:
        tok_cfg_path = rt["tok_cfg_path"]
        if tok_cfg_path is None:
            raise FileNotFoundError(
                f"context_mix={context_mix!r} requires action_tokenizer_config.json near the checkpoint"
            )
        action_tokenizer = load_action_tokenizer(str(tok_cfg_path))
        num_added = action_tokenizer.add_tokens_to_tokenizer(rt["processor"].tokenizer)
        logger.info("Action tokenizer loaded from %s (%d new tokens)", tok_cfg_path, num_added)
        collator.set_action_tokenizer(action_tokenizer)

    # 训练从 generator 的 action_min/max buffer 取 history 量化界；无权重时与
    # eval 一致地从 checkpoint normalizer 的 q01/q99 还原（CPU、fp32）。
    normalizer = MetadataNormalizer(
        rt["metadata_path"],
        device="cpu",
        dtype=torch.float32,
        trajectory_representation=rt["trajectory_representation"],
        reduce_action_horizon_stats=rt["reduce_action_horizon_stats"],
    )
    q01 = normalizer.action_q01.detach().to(dtype=torch.float32)
    q99 = normalizer.action_q99.detach().to(dtype=torch.float32)
    if q01.ndim > 1:
        q01 = q01.amin(dim=0)
    if q99.ndim > 1:
        q99 = q99.abs().amax(dim=0)
    action_dim = 4
    collator.set_action_norm_stats(action_min=q01[:action_dim].tolist(), action_max=q99[:action_dim].tolist())
    return collator, collator_kwargs


# ---------------------------------------------------------------------------
# Fingerprint extraction
# ---------------------------------------------------------------------------


def _round_floats(values, ndigits: int):
    return [round(float(v), ndigits) for v in values]


def _tensor_global_stats(t: torch.Tensor, ndigits: int = 4) -> dict:
    f = t.detach().float()
    return {
        "shape": list(t.shape),
        "mean": round(float(f.mean()), ndigits),
        "std": round(float(f.std(unbiased=False)), ndigits),
    }


def _per_dim_stats(mat: torch.Tensor, ndigits: int = 6, with_min_max: bool = True) -> dict:
    """mat: (steps, dims) → per-dim mean/std(/min/max)."""
    f = mat.detach().float().reshape(-1, mat.shape[-1])
    out = {
        "mean": _round_floats(f.mean(dim=0), ndigits),
        "std": _round_floats(f.std(dim=0, unbiased=False), ndigits),
    }
    if with_min_max:
        out["min"] = _round_floats(f.amin(dim=0), ndigits)
        out["max"] = _round_floats(f.amax(dim=0), ndigits)
    return out


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def build_fingerprint(batch: dict, rt: dict, args: argparse.Namespace, collator_kwargs: dict) -> dict:
    tokenizer = rt["processor"].tokenizer
    num_samples = int(batch["input_ids"].shape[0])

    input_ids = batch["input_ids"]
    attention_mask = batch.get("attention_mask")
    labels = batch.get("labels")
    action_input = batch.get("action_input") or {}
    action = action_input.get("action")
    action_mask = action_input.get("action_mask")
    state = action_input.get("state")
    generator_images = batch.get("generator_images")
    understander_images = batch.get("understander_images")
    context_sub_mode = batch.get("context_sub_mode")
    instructions = batch.get("instruction")
    sample_meta = batch.get("sample_meta")

    samples = []
    for i in range(num_samples):
        ids_row = input_ids[i]
        if attention_mask is not None:
            valid_ids = ids_row[attention_mask[i].bool()].tolist()
        else:
            valid_ids = ids_row.tolist()
        decoded_text = tokenizer.decode(valid_ids, skip_special_tokens=False)

        entry: dict = {
            "tokens": {
                "input_ids_len": len(valid_ids),
                "input_ids_md5": _md5_text(json.dumps(valid_ids)),
                "decoded_text_md5": _md5_text(decoded_text),
            }
        }
        if labels is not None:
            supervised = (labels[i] != -100).nonzero(as_tuple=True)[0]
            entry["labels"] = {
                "supervised_count": int(supervised.numel()),
                "first_supervised_index": int(supervised[0]) if supervised.numel() else None,
                "last_supervised_index": int(supervised[-1]) if supervised.numel() else None,
            }
        else:
            entry["labels"] = None
        if isinstance(action, torch.Tensor):
            entry["action"] = {"shape": list(action[i].shape), **_per_dim_stats(action[i], ndigits=6)}
        else:
            entry["action"] = None
        if isinstance(action_mask, torch.Tensor):
            entry["action_mask_valid_ratio"] = round(float(action_mask[i].float().mean()), 6)
        else:
            entry["action_mask_valid_ratio"] = None
        if isinstance(state, torch.Tensor):
            entry["state"] = {
                "shape": list(state[i].shape),
                **_per_dim_stats(state[i].reshape(-1, state[i].shape[-1]), ndigits=6, with_min_max=False),
            }
        else:
            entry["state"] = None
        entry["images"] = {
            "generator": _tensor_global_stats(generator_images[i])
            if isinstance(generator_images, torch.Tensor)
            else None,
            "understander": _tensor_global_stats(understander_images[i])
            if isinstance(understander_images, torch.Tensor)
            else None,
        }
        # context-mix realized sub-mode：collator 暴露在 batch["context_sub_mode"]；
        # 不存在（无 context_mix）时记 null。
        if isinstance(context_sub_mode, torch.Tensor):
            entry["context_sub_mode"] = int(context_sub_mode[i])
        else:
            entry["context_sub_mode"] = None
        if isinstance(instructions, (list, tuple)) and i < len(instructions):
            entry["instruction_md5"] = _md5_text(str(instructions[i]))
        if isinstance(sample_meta, list) and i < len(sample_meta):
            entry["sample_meta"] = _json_safe(sample_meta[i])
        samples.append(entry)

    aggregate: dict = {
        "batch_keys": sorted(k for k in batch.keys()),
        "input_ids_shape": list(input_ids.shape),
    }
    for key in ("pixel_values", "pixel_values_videos", "visual_memory_pixel_values_videos"):
        value = batch.get(key)
        aggregate[key] = _tensor_global_stats(value) if isinstance(value, torch.Tensor) else None
    for key in ("image_grid_thw", "video_grid_thw", "visual_memory_video_grid_thw"):
        value = batch.get(key)
        aggregate[key] = value.tolist() if isinstance(value, torch.Tensor) else None
    if labels is not None:
        aggregate["total_supervised_tokens"] = int((labels != -100).sum())

    processor = rt["processor"]
    meta = {
        "tool_version": TOOL_VERSION,
        "checkpoint": str(args.checkpoint_dir),
        "num_samples": num_samples,
        "seed": int(args.seed),
        "context_mix": str(args.context_mix),
        "data_config_path": str(rt["data_config_path"]),
        "data_config_md5": _md5_file(rt["data_config_path"]),
        "prompt_path": str(rt["prompt_path"]),
        "prompt_source": rt["prompt_source"],
        "prompt_md5": _md5_file(rt["prompt_path"]),
        "processor_class": type(processor).__name__,
        "tokenizer_class": type(processor.tokenizer).__name__,
        "action_tokenizer_config": (
            str(rt["tok_cfg_path"]) if rt["tok_cfg_path"] is not None else None
        ),
        "collator_kwargs": _json_safe(collator_kwargs),
        "determinism_note": (
            "shuffle forced off; data-config seed = --seed; unseeded np.random.default_rng() "
            "(train-time image augmentation) patched to a seed+counter stream; "
            "random.seed(seed) before collation for context-mix sampling"
        ),
    }
    return {"meta": meta, "samples": samples, "aggregate": aggregate}


# ---------------------------------------------------------------------------
# Reference comparison
# ---------------------------------------------------------------------------


def _compare_node(ref, new, path: str, atol: float, diffs: list[str]) -> None:
    if isinstance(ref, dict) and isinstance(new, dict):
        for key in sorted(set(ref) | set(new)):
            if key not in ref:
                diffs.append(f"{path}.{key}: missing in reference (new value present)")
            elif key not in new:
                diffs.append(f"{path}.{key}: missing in new fingerprint")
            else:
                _compare_node(ref[key], new[key], f"{path}.{key}", atol, diffs)
        return
    if isinstance(ref, list) and isinstance(new, list):
        if len(ref) != len(new):
            diffs.append(f"{path}: length {len(ref)} != {len(new)}")
            return
        for idx, (r, n) in enumerate(zip(ref, new)):
            _compare_node(r, n, f"{path}[{idx}]", atol, diffs)
        return
    # bool 是 int 子类，先于数值分支精确比较
    if isinstance(ref, bool) or isinstance(new, bool):
        if ref != new:
            diffs.append(f"{path}: {ref!r} != {new!r}")
        return
    if isinstance(ref, float) or isinstance(new, float):
        if not (isinstance(ref, (int, float)) and isinstance(new, (int, float))):
            diffs.append(f"{path}: type mismatch {ref!r} vs {new!r}")
        elif abs(float(ref) - float(new)) > atol:
            diffs.append(f"{path}: |{ref} - {new}| > atol({atol})")
        return
    if ref != new:
        diffs.append(f"{path}: {ref!r} != {new!r}")


def compare_fingerprints(reference: dict, new: dict, atol: float) -> list[str]:
    diffs: list[str] = []
    ref_meta = {k: reference.get("meta", {}).get(k) for k in COMPARED_META_KEYS}
    new_meta = {k: new.get("meta", {}).get(k) for k in COMPARED_META_KEYS}
    _compare_node(ref_meta, new_meta, "meta", atol, diffs)
    _compare_node(reference.get("samples"), new.get("samples"), "samples", atol, diffs)
    _compare_node(reference.get("aggregate"), new.get("aggregate"), "aggregate", atol, diffs)
    return diffs


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint_dir", type=Path, help="HF checkpoint dir (model, processor, and neutral sidecars)")
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON path (default: outputs/training_analysis/collator_fingerprint/<ckpt>_seed<seed>_n<num>.json)",
    )
    parser.add_argument("--reference", type=Path, default=None, help="Previous fingerprint JSON; exit 1 on drift")
    parser.add_argument(
        "--data-config",
        type=str,
        required=True,
        help="External dataset YAML used to reconstruct the training collator.",
    )
    parser.add_argument(
        "--context-mix",
        type=str,
        default="none=1.0",
        help="Collator context mix, for example none=1.0 or cot_fut_gen=1.0.",
    )
    parser.add_argument("--atol", type=float, default=1e-4, help="Tolerance for float stats in --reference comparison")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    os.chdir(REPO_ROOT)  # data config / prompt paths are repo-root relative
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    args.checkpoint_dir = args.checkpoint_dir.resolve()
    if not args.checkpoint_dir.is_dir():
        logger.error("checkpoint_dir does not exist: %s", args.checkpoint_dir)
        return 2

    install_deterministic_rng(args.seed)
    seed_everything(args.seed)

    rt = build_runtime(args.checkpoint_dir, args.data_config)
    logger.info(
        "prompt=%s (%s) | visual_memory=%s | understander_memory_size=%d | data_config=%s",
        rt["prompt_path"],
        rt["prompt_source"],
        rt["visual_memory_type"],
        rt["understander_memory_size"],
        rt["data_config_path"],
    )

    samples = collect_samples(rt, args)
    collator, collator_kwargs = build_collator(rt, args.context_mix)

    # context-mix 子模式采样走 python random —— collate 前重置种子保证 realized 模式可复现
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    batch = collator(samples)

    fingerprint = build_fingerprint(batch, rt, args, collator_kwargs)

    ckpt_name = f"{args.checkpoint_dir.parent.name}_{args.checkpoint_dir.name}"
    output_path = args.output or (
        REPO_ROOT
        / "outputs/training_analysis/collator_fingerprint"
        / f"{ckpt_name}_seed{args.seed}_n{args.num_samples}.json"
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(fingerprint, f, indent=1, ensure_ascii=False)
    logger.info("Fingerprint written to %s", output_path)

    if args.reference is None:
        return 0

    with open(args.reference, "r", encoding="utf-8") as f:
        reference = json.load(f)
    diffs = compare_fingerprints(reference, fingerprint, args.atol)
    print("=" * 72)
    if not diffs:
        print(f"FINGERPRINT MATCH: identical to reference {args.reference} (atol={args.atol})")
        print("=" * 72)
        return 0
    print(f"FINGERPRINT DRIFT DETECTED vs {args.reference}: {len(diffs)} mismatched field(s)")
    print("-" * 72)
    for line in diffs:
        print(f"  DIFF {line}")
    print("=" * 72)
    return 1


if __name__ == "__main__":
    sys.exit(main())
