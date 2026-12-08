#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Verify map execution and sharded trajectory align before DataLoader.

This intentionally follows the dataset-building path used by scripts/train_enactive.py:
YAML -> build_vla_data(...) -> VLADataBuildResult.train_dataset.

It does not construct a DataLoader. The contract checked here is that both
backends expose the same sample schema before the collator/DataLoader boundary.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from transformers import BatchFeature, TrainingArguments, set_seed

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

from enactive.data.vla import build_vla_data, read_dataset_config  # noqa: E402
from enactive.data.adapters import get_dataset_adapter  # noqa: E402
from enactive.core.prompt.config import resolve_num_understander_images  # noqa: E402


DEFAULT_GR00T_CONFIG = PROJECT_ROOT / "scripts/configs/data/gr00t__ce_r2r__h32.yaml"
DEFAULT_ENACTIVE_CONFIG = PROJECT_ROOT / "scripts/configs/data/enactive__ce_r2r__h32.yaml"
DEFAULT_PROMPT = PROJECT_ROOT / "scripts/configs/prompts/cot_summary_4img.py"

EXPECTED_SAMPLE_PATHS = {
    "action_input",
    "action_input.action",
    "action_input.action_mask",
    "action_input.embodiment_id",
    "action_input.past_actions",
    "action_input.state",
    "cot",
    "cot_summary",
    "cot_summary_context",
    "instruction",
    "generator_images",
    "understander_goal",
    "understander_images",
    "world_state_m",
    "world_state_m.generator_state",
    "world_state_m.understander_state",
}


@dataclass
class TrainLikeDataArgs:
    vla_dataset_config_path: str
    memory_size: int = 8
    understander_memory_size: int = 4
    memory_step: int = 4
    goal_step: int = 60
    prompt_path: str | None = str(DEFAULT_PROMPT)
    group_by_vla_length: bool = False
    dataset_backend: str = "auto"


def _require_dataset_files(config_path: Path) -> None:
    cfg = read_dataset_config(config_path)
    missing: list[str] = []
    for item in cfg.get("datasets", []):
        path = PROJECT_ROOT / item["path"]
        if not path.exists():
            missing.append(str(path))
            continue
        execution = get_dataset_adapter(item["adapter"]).execution
        if execution == "sharded":
            for rel in ("meta/info.json", "meta/episodes.jsonl"):
                candidate = path / rel
                if not candidate.exists():
                    missing.append(str(candidate))
        elif execution == "map":
            meta = path / "meta"
            if not meta.exists():
                missing.append(str(meta))
    if missing:
        raise FileNotFoundError(
            f"{config_path} local test data is incomplete:\n  - "
            + "\n  - ".join(missing)
        )


def _make_training_args(output_dir: str, batch_size: int, seed: int) -> TrainingArguments:
    return TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=1,
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        eval_strategy="no",
        seed=seed,
        remove_unused_columns=False,
        report_to=[],
    )


def _build(config_path: Path, batch_size: int, seed: int, trajectory_representation: str):
    _require_dataset_files(config_path)
    data_args = TrainLikeDataArgs(vla_dataset_config_path=str(config_path))
    prompt_understander_images = resolve_num_understander_images(data_args.prompt_path, default=None)
    if prompt_understander_images is not None:
        data_args.understander_memory_size = int(prompt_understander_images)
    training_args = _make_training_args(
        output_dir=tempfile.mkdtemp(),
        batch_size=batch_size,
        seed=seed,
    )
    set_seed(training_args.seed)
    return build_vla_data(
        config_path=data_args.vla_dataset_config_path,
        requested_backend=data_args.dataset_backend,
        data_args=data_args,
        training_args=training_args,
        traj_repr=trajectory_representation,
        resolved_inject_rel_pose_generator=False,
        world_size=1,
        rank=0,
        is_main_process=True,
        inspect_sample=False,
    )


def _first_sample(dataset: Any) -> Any:
    if isinstance(dataset, torch.utils.data.IterableDataset):
        return next(iter(dataset))
    return dataset[0]


def _iter_paths(value: Any, path_base: str = ""):
    if isinstance(value, BatchFeature):
        value = dict(value)
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = f"{path_base}.{key}" if path_base else str(key)
            yield child_path, child
            yield from _iter_paths(child, child_path)


def _schema(sample: Any) -> dict[str, tuple[str, tuple[int, ...] | None, str | None]]:
    schema = {}
    for path, value in _iter_paths(sample):
        if isinstance(value, torch.Tensor):
            schema[path] = ("tensor", tuple(value.shape), str(value.dtype))
        elif isinstance(value, str):
            schema[path] = ("str", None, None)
        elif isinstance(value, (int, float, bool)):
            schema[path] = (type(value).__name__, None, None)
        elif isinstance(value, (dict, BatchFeature)):
            schema[path] = ("mapping", None, None)
        else:
            schema[path] = (type(value).__name__, None, None)
    return schema


def _shape_compatible(path: str, left: tuple[str, tuple[int, ...] | None, str | None], right):
    if left[0] != right[0]:
        return False, f"type {left[0]} != {right[0]}"
    if left[0] != "tensor":
        return True, ""
    left_shape, right_shape = left[1], right[1]
    left_dtype, right_dtype = left[2], right[2]
    if left_dtype != right_dtype:
        return False, f"dtype {left_dtype} != {right_dtype}"
    if left_shape == right_shape:
        return True, ""
    # Backend samples may include a different leading singleton layout, but the
    # model-facing dimensions after that must match.
    if left_shape and right_shape and left_shape[-len(right_shape):] == right_shape:
        return True, ""
    if left_shape and right_shape and right_shape[-len(left_shape):] == left_shape:
        return True, ""
    return False, f"shape {left_shape} != {right_shape}"


def _compare_samples(gr00t_sample: Any, enactive_sample: Any) -> None:
    gr00t_schema = _schema(gr00t_sample)
    enactive_schema = _schema(enactive_sample)

    missing_from_gr00t = sorted(EXPECTED_SAMPLE_PATHS - set(gr00t_schema))
    missing_from_enactive = sorted(EXPECTED_SAMPLE_PATHS - set(enactive_schema))
    if missing_from_gr00t or missing_from_enactive:
        raise AssertionError(
            "Missing expected pre-DataLoader sample fields:\n"
            f"  gr00t missing: {missing_from_gr00t}\n"
            f"  enactive missing: {missing_from_enactive}"
        )

    common_paths = sorted(EXPECTED_SAMPLE_PATHS)
    mismatches = []
    for path in common_paths:
        ok, reason = _shape_compatible(path, gr00t_schema[path], enactive_schema[path])
        if not ok:
            mismatches.append(f"{path}: {reason}")

    if mismatches:
        details = "\n  - ".join(mismatches)
        raise AssertionError(f"Pre-DataLoader schema mismatch:\n  - {details}")

    print("sample schema aligned before DataLoader")
    for path in common_paths:
        print(f"  {path}: gr00t={gr00t_schema[path]} enactive={enactive_schema[path]}")


def _compare_build_results(gr00t_build, enactive_build) -> None:
    assert gr00t_build.data_kind == "trajectory", gr00t_build.data_kind
    assert enactive_build.data_kind == "trajectory", enactive_build.data_kind
    assert gr00t_build.train_dataset is not None
    assert enactive_build.train_dataset is not None
    assert gr00t_build.eval_dataset is None
    assert enactive_build.eval_dataset is None

    gr00t_stats = set((gr00t_build.norm_stats or {}).keys())
    enactive_stats = set((enactive_build.norm_stats or {}).keys())
    required_stats = {"action"}
    if not required_stats <= gr00t_stats:
        raise AssertionError(f"gr00t norm_stats missing {required_stats - gr00t_stats}")
    if not required_stats <= enactive_stats:
        raise AssertionError(f"enactive norm_stats missing {required_stats - enactive_stats}")

    print("build_vla_data output contract aligned before DataLoader")
    print(f"  map data kind: {gr00t_build.data_kind}, dataset={type(gr00t_build.train_dataset).__name__}")
    print(f"  sharded data kind: {enactive_build.data_kind}, dataset={type(enactive_build.train_dataset).__name__}")
    print(f"  gr00t norm_stats keys: {sorted(gr00t_stats)}")
    print(f"  enactive  norm_stats keys: {sorted(enactive_stats)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gr00t_config", default=str(DEFAULT_GR00T_CONFIG))
    parser.add_argument("--enactive_config", default=str(DEFAULT_ENACTIVE_CONFIG))
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--trajectory_representation",
        choices=("step_delta", "chunk_anchor", "both"),
        default="both",
    )
    args = parser.parse_args()

    gr00t_config = Path(args.gr00t_config)
    enactive_config = Path(args.enactive_config)

    modes = (
        ("step_delta", "chunk_anchor")
        if args.trajectory_representation == "both"
        else (args.trajectory_representation,)
    )
    for mode in modes:
        print(f"\n=== trajectory_representation={mode} ===")
        gr00t_build = _build(
            gr00t_config,
            batch_size=args.batch_size,
            seed=args.seed,
            trajectory_representation=mode,
        )
        enactive_build = _build(
            enactive_config,
            batch_size=args.batch_size,
            seed=args.seed,
            trajectory_representation=mode,
        )

        _compare_build_results(gr00t_build, enactive_build)
        _compare_samples(
            _first_sample(gr00t_build.train_dataset),
            _first_sample(enactive_build.train_dataset),
        )


if __name__ == "__main__":
    main()
