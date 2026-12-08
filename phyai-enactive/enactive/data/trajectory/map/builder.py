# -*- coding: utf-8 -*-
"""Map trajectory builder.

Translates a normalized map_trajectory config into LeRobot single/mixture
datasets with norm stats, optional DAgger replay mixing, and the train/eval
split plus samplers expected by the trainer.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from torch.utils.data.distributed import DistributedSampler

from enactive.data.adapters import (
    get_adapter_implementation,
    get_dataset_adapter,
    list_dataset_adapters,
    source_frame_block_size,
)
from enactive.data.common.frame_sampling import FrameBlockSampler
from enactive.data.trajectory.map.dataset import EmbodimentTag, LeRobotSingleDataset
from enactive.data.trajectory.map.norm_stats import (
    build_norm_stats_from_dataset,
    ensure_relpose_stats_for_dataset,
)
from enactive.data.common.metadata import (
    _install_understander_image_metadata,
    _install_understander_multiview_metadata,
)
from enactive.data.common.canonical import (
    NAVIGATION_STATE_LAYOUT,
    canonical_action_config_from_traj_align,
    resolved_canonical_history_target_path_length_m,
    resolved_canonical_sampling_rule,
)
from enactive.data.common.mixtures import (
    DeterministicFractionDataset,
    DistributedLengthGroupedBatchSampler,
    FiniteMixtureDataset,
    estimate_vla_sample_length,
    source_sample_fraction,
)
from enactive.data.common.result import (
    StateLayout,
    VLADataBuildResult,
    merge_canonical_history_target_values,
    merge_canonical_sampling_rules,
)
from enactive.data.dagger.dataset import DaggerVLADataset
from enactive.data.trajectory.map.transform.concat import ConcatTransform
from enactive.data.trajectory.map.transform.prepare_g1 import G1_STATE_ORDER, PrepareEnactiveG1Transform

logger = logging.getLogger(__name__)


def build_goal_conditioned_generator_data(
    *,
    dataset_paths: list[str],
    data_config_name: str,
    metadata: dict,
    action_horizon: int,
    trajectory_representation: str,
    seed: int,
) -> VLADataBuildResult:
    """Build the goal-conditioned generator sample contract through map execution."""

    try:
        data_config_cls = get_adapter_implementation(data_config_name, builder="canonical_map")
    except ValueError as exc:
        raise ValueError(
            f"Unknown map trajectory adapter {data_config_name!r}. "
            f"Available: {list_dataset_adapters()}"
        ) from exc
    if not dataset_paths:
        raise ValueError("goal-conditioned generator training requires at least one dataset path")

    datasets = []
    for path in dataset_paths:
        config_obj = data_config_cls()
        if hasattr(config_obj, "action_horizon"):
            config_obj.action_horizon = int(action_horizon)
        config_obj.set_metadata(
            {
                **dict(metadata),
                "action_horizon": int(action_horizon),
                "trajectory_representation": str(trajectory_representation),
                "use_absolute_trajectory": str(trajectory_representation) != "step_delta",
            }
        )
        datasets.append(
            LeRobotSingleDataset(
                dataset_path=path,
                modality_configs=config_obj.modality_configs,
                embodiment_tag=getattr(config_obj, "embodiment_tag", EmbodimentTag.DRONE),
                transforms=config_obj.transforms,
                seed=int(seed),
            )
        )

    if len(datasets) == 1:
        dataset = datasets[0]
    else:
        from enactive.data.trajectory.map.dataset import LeRobotMixtureDataset

        dataset = LeRobotMixtureDataset(
            datasets=datasets,
            mode="train",
            seed=int(seed),
        )
    action_key = "abs_pose" if str(trajectory_representation) != "step_delta" else "delta_pose"
    norm_stats = build_norm_stats_from_dataset(
        dataset,
        require_state=False,
        action_key=action_key,
        action_horizon=int(action_horizon),
    )
    return VLADataBuildResult(
        data_kind="trajectory",
        train_dataset=dataset,
        eval_dataset=None,
        norm_stats=norm_stats,
        sample_contract="goal_conditioned_generator_v1",
    )


def _map_state_layout(dataset: LeRobotSingleDataset) -> StateLayout:
    for transform in getattr(getattr(dataset, "transforms", None), "transforms", ()):
        if isinstance(transform, ConcatTransform) and transform.state_concat_order:
            return tuple((key, transform.state_dims[key]) for key in transform.state_concat_order)
        if isinstance(transform, PrepareEnactiveG1Transform):
            return tuple(
                (f"state.{name}", dataset.metadata.modalities.state[name].shape[-1])
                for name in G1_STATE_ORDER
            )
    return ()


def _available_video_keys_from_modality(dataset_path: str | os.PathLike[str]) -> set[str]:
    modality_path = Path(dataset_path) / "meta" / "modality.json"
    if not modality_path.exists():
        return set()
    try:
        with open(modality_path, "r", encoding="utf-8") as f:
            modality = json.load(f)
    except Exception:
        return set()
    video = modality.get("video") if isinstance(modality, dict) else None
    if not isinstance(video, dict):
        return set()
    keys: set[str] = set()
    for name, meta in video.items():
        keys.add(f"video.{name}")
        if isinstance(meta, dict) and meta.get("original_key"):
            keys.add(str(meta["original_key"]))
    return keys


def _apply_map_trajectory_runtime_options(
    dataset,
    *,
    transform_metadata=None,
    eval_mode: bool = False,
) -> None:
    transforms = getattr(dataset, "transforms", None)
    if transforms is None:
        return
    if eval_mode:
        for transform in getattr(transforms, "transforms", []):
            if hasattr(transform, "training"):
                transform.training = False
    if transform_metadata is not None and hasattr(transforms, "set_metadata"):
        transforms.set_metadata(transform_metadata)


def _resolve_map_canonical_action_config(
    raw_dataset_list: list[dict],
    *,
    base_metadata: dict,
    action_horizon: int,
    is_main_process: bool,
) -> dict | None:
    canonical_cfg = base_metadata.get("canonical_action")
    if not isinstance(canonical_cfg, dict) or not bool(canonical_cfg.get("enabled", False)):
        return canonical_cfg if isinstance(canonical_cfg, dict) else None

    resolved = dict(canonical_cfg)
    if resolved.get("target_path_length_m") is not None:
        resolved["target_path_length_m"] = float(resolved["target_path_length_m"])
        return resolved

    max_samples = int(resolved.get("auto_max_samples", 5000))
    seed = int(resolved.get("auto_seed", 42))
    num_workers = int(resolved.get("auto_num_workers", 0))
    medians: list[float] = []
    dataset_summaries: list[str] = []
    for item in raw_dataset_list:
        item_type = str(item.get("type", "")).strip().lower()
        d_config_key = item.get("config")
        if item_type == "dagger_jsonl" or str(d_config_key).strip().lower() == "dagger_jsonl":
            continue
        d_path = item.get("path")
        if not d_path or not os.path.exists(d_path):
            continue
        from enactive.data.trajectory.map.post_transform_action_stats import (
            get_or_compute_post_transform_action_stats_for_config,
            post_transform_path_length_median,
        )

        post_stats = get_or_compute_post_transform_action_stats_for_config(
            dataset_path=d_path,
            config_name=str(d_config_key),
            action_horizon=int(action_horizon),
            key_action_horizon=item.get("key_action_horizon"),
            max_samples=max_samples,
            seed=seed,
            num_workers=num_workers,
        )
        median_m = post_transform_path_length_median(post_stats)
        medians.append(float(median_m))
        dataset_summaries.append(f"{Path(str(d_path)).name}:{median_m:.4f}m")

    if not medians:
        raise ValueError("enable_canonical_action=true but no datasets were available to infer target_path_length_m")

    target = float(np.median(np.asarray(medians, dtype=np.float64)))
    resolved["target_path_length_m"] = target
    resolved["target_path_length_source"] = "auto_post_transform_horizon_path_median"
    resolved["target_path_length_dataset_medians"] = dataset_summaries
    if is_main_process:
        logger.info(
            "✓ canonical_action auto target_path_length_m=%.4fm from per-dataset h%d local medians: %s",
            target,
            int(action_horizon),
            ", ".join(dataset_summaries),
        )
    return resolved


def build_map_trajectory_data(
    *,
    raw_dataset_list: list[dict],
    data_args,
    training_args,
    traj_repr: str,
    action_horizon: int,
    resolved_inject_rel_pose_generator: bool | None = None,
    world_size: int,
    rank: int,
    is_main_process: bool,
    transform_metadata=None,
    canonical_action_config: dict | None = None,
    canonical_sampling_rule: str = "arc_length_v1",
    understander_sampling_config: dict | str | None = None,
    understander_image_resolution=None,
    understander_multiview_config=None,
    exclude_base_trajectory: bool = False,
    sampling_mode: str = "exhaustive",
    shuffle: bool = True,
    distributed_sampler_seed: int = 0,
    emit_discrete_action_target: bool = False,
    eval_mode: bool = False,
    inspect_sample: bool = True,
) -> VLADataBuildResult:
    block_frames = source_frame_block_size(raw_dataset_list)
    if block_frames is not None and data_args.group_by_vla_length:
        raise ValueError("shuffle_block_frames and group_by_vla_length select competing batch orders")
    if resolved_inject_rel_pose_generator is None:
        resolved_inject_rel_pose_generator = False
    understander_memory_size = getattr(data_args, "understander_memory_size", None)
    if understander_memory_size is None:
        raise AttributeError("data_args.understander_memory_size is required")
    generator_memory_size = getattr(data_args, "generator_memory_size", data_args.memory_size)
    valid_dataset_params = []
    dagger_dataset_params = []
    canonical_history_targets: list[float | None] = []
    canonical_sampling_rules: list[dict | None] = []
    total_memory_size = generator_memory_size + understander_memory_size
    metadata_params = {
        "memory_size": total_memory_size,
        "understander_memory_size": understander_memory_size,
        "generator_memory_size": generator_memory_size,
        "memory_step": data_args.memory_step,
        "understander_goal_step": data_args.goal_step,
        "image_size": 224,
        "inject_rel_pose_generator": bool(resolved_inject_rel_pose_generator),
        "trajectory_representation": traj_repr,
        "action_horizon": int(action_horizon),
    }
    _install_understander_image_metadata(metadata_params, understander_image_resolution)
    _install_understander_multiview_metadata(metadata_params, understander_multiview_config)
    if understander_sampling_config is not None:
        metadata_params["understander_sampling"] = understander_sampling_config
    if isinstance(canonical_action_config, dict):
        metadata_params["canonical_action"] = dict(canonical_action_config)

    resolved_canonical_action_config = _resolve_map_canonical_action_config(
        raw_dataset_list,
        base_metadata=metadata_params,
        action_horizon=action_horizon,
        is_main_process=is_main_process,
    )
    if resolved_canonical_action_config is not None:
        metadata_params["canonical_action"] = resolved_canonical_action_config

    for item in raw_dataset_list:
        d_path = item.get("path")
        d_config_key = item.get("config")
        item_type = str(item.get("type", "")).strip().lower()
        if item_type == "dagger_jsonl" or str(d_config_key).strip().lower() == "dagger_jsonl":
            if not os.path.exists(d_path):
                if exclude_base_trajectory:
                    raise FileNotFoundError(f"Configured replay source does not exist: {d_path}")
                if is_main_process:
                    logger.warning(f"⚠️ DAgger path not found, skipping: {d_path}")
                continue
            dagger_dataset_params.append({
                "path": d_path,
                "correction_only": bool(item.get("correction_only", False)),
                "sample_fraction": source_sample_fraction(item),
            })
            continue
        if not os.path.exists(d_path):
            if is_main_process:
                logger.warning(f"⚠️ Dataset path not found, skipping: {d_path}")
            continue
        try:
            config_cls = get_adapter_implementation(d_config_key, builder="canonical_map")
        except ValueError as exc:
            raise ValueError(f"Unknown map trajectory profile {d_config_key!r}") from exc

        config_obj = config_cls()
        item_key_action_horizon = item.get("key_action_horizon")
        if hasattr(config_obj, "action_horizon"):
            config_obj.action_horizon = int(action_horizon)
        item_metadata = dict(metadata_params)
        if item_metadata.get("understander_multiview"):
            item_metadata["understander_multiview_available_video_keys"] = _available_video_keys_from_modality(d_path)
        if item.get("traj_align_length_m") is not None:
            item_align = canonical_action_config_from_traj_align(item.get("traj_align_length_m"))
            if item_align is None:
                item_metadata.pop("canonical_action", None)
            else:
                item_cfg = dict(resolved_canonical_action_config or {})
                item_cfg.update(item_align)
                from enactive.core.common.spatial_sampling import resolve_sampling_rule
                item_cfg.setdefault("sampling_rule", resolve_sampling_rule(canonical_sampling_rule))
                # explicit per-ds target wins; otherwise inherit resolved (auto) target
                if item_align.get("target_path_length_m") is None:
                    item_cfg.pop("target_path_length_m", None)
                    if isinstance(resolved_canonical_action_config, dict):
                        item_cfg["target_path_length_m"] = resolved_canonical_action_config.get("target_path_length_m")
                item_metadata["canonical_action"] = item_cfg
        if item_key_action_horizon is not None:
            item_metadata["key_action_horizon"] = int(item_key_action_horizon)
            if hasattr(config_obj, "key_action_horizon"):
                config_obj.key_action_horizon = int(item_key_action_horizon)
        config_obj.set_metadata(item_metadata)
        canonical_sampling_rules.append(resolved_canonical_sampling_rule(item_metadata.get("canonical_action")))
        canonical_history_targets.append(
            resolved_canonical_history_target_path_length_m(
                item_metadata.get("canonical_action")
            )
        )
        valid_dataset_params.append({
            "path": d_path,
            "config_obj": config_obj,
            "key_name": d_config_key,
            "embodiment_tag": getattr(config_obj, "embodiment_tag", EmbodimentTag.DRONE),
            "emit_discrete_action_target": (
                emit_discrete_action_target and get_dataset_adapter(d_config_key).supports_discrete_action_target
            ),
            "sample_fraction": source_sample_fraction(item),
        })

    if not valid_dataset_params:
        raise RuntimeError("No valid datasets found in the configuration!")

    def _make_single_dataset(params):
        ds = LeRobotSingleDataset(
            dataset_path=params["path"],
            modality_configs=params["config_obj"].modality_configs,
            embodiment_tag=params.get("embodiment_tag", EmbodimentTag.DRONE),
            video_backend="decord",
            transforms=params["config_obj"].transforms,
            emit_discrete_action_target=bool(params.get("emit_discrete_action_target", False)),
            seed=int(training_args.seed),
        )
        _apply_map_trajectory_runtime_options(
            ds,
            transform_metadata=transform_metadata,
            eval_mode=eval_mode,
        )
        if resolved_inject_rel_pose_generator:
            ensure_relpose_stats_for_dataset(
                ds,
                is_main_process=is_main_process,
                rank=rank,
                world_size=world_size,
            )
        return ds

    if (
        len(valid_dataset_params) == 1
        and valid_dataset_params[0]["sample_fraction"] == 1.0
    ):
        params = valid_dataset_params[0]
        if is_main_process:
            logger.info(f"✓ Loading Single Dataset: {params['path']} (Config: {params['key_name']})")
        full_dataset = _make_single_dataset(params)
    else:
        if is_main_process:
            logger.info(f"✓ Preparing Mixture Dataset with {len(valid_dataset_params)} components...")
        mixture_datasets = []
        for params in valid_dataset_params:
            if is_main_process:
                logger.info(f"  - Adding: {params['path']} (Config: {params['key_name']})")
            dataset = _make_single_dataset(params)
            mixture_datasets.append(dataset)
        from enactive.data.trajectory.map.dataset import LeRobotMixtureDataset

        full_dataset = LeRobotMixtureDataset(
            datasets=mixture_datasets,
            mode="train",
            seed=training_args.seed,
            sampling_mode=sampling_mode,
            sample_fractions=[
                params["sample_fraction"] for params in valid_dataset_params
            ],
            shuffle_indices=block_frames is None or training_args.eval_strategy != "no",
        )

    if is_main_process:
        logger.info(f"✓ Final VLA Dataset created. Total samples: {len(full_dataset)}")
        sampling_contract = getattr(full_dataset, "sampling_contract", None)
        if callable(sampling_contract):
            logger.info("✓ Data sampling contract: %s", sampling_contract())
    if is_main_process and inspect_sample:
        from enactive.data.common.data_inspect import inspect_data

        inspect_data(full_dataset[1], name="with Enactive transform")

    norm_action_key = "abs_pose" if traj_repr != "step_delta" else "delta_pose"
    norm_stats = build_norm_stats_from_dataset(
        full_dataset,
        action_key=norm_action_key,
        action_horizon=action_horizon,
    )
    state_layouts = tuple(_map_state_layout(dataset) for dataset in getattr(full_dataset, "datasets", [full_dataset]))

    if dagger_dataset_params:
        components: list[tuple[Dataset, str]] = []
        if not exclude_base_trajectory:
            components.append((full_dataset, "map_base"))
        else:
            state_layouts = ()
        state_layouts += (NAVIGATION_STATE_LAYOUT,)
        for component_index, params in enumerate(dagger_dataset_params):
            dagger_dataset = DaggerVLADataset(
                params["path"],
                trajectory_representation=traj_repr,
                action_stats=norm_stats["action"],
                state_stats=norm_stats.get("state", norm_stats["action"]),
                action_horizon=action_horizon,
                valid_action_dim=4,
                understander_memory_size=understander_memory_size,
                correction_only=params["correction_only"],
                understander_image_size=(
                    int(metadata_params.get("understander_image_width", 480)),
                    int(metadata_params.get("understander_image_height", 270)),
                ),
            )
            if params["sample_fraction"] < 1.0:
                dagger_dataset = DeterministicFractionDataset(
                    dagger_dataset,
                    sample_fraction=params["sample_fraction"],
                    seed=training_args.seed + component_index,
                )
            components.append((dagger_dataset, f"dagger_jsonl:{params['path']}"))
        full_dataset = FiniteMixtureDataset(
            components,
            seed=training_args.seed,
            sampling_mode=sampling_mode,
        )
        if is_main_process:
            logger.info(
                "✓ Added DAgger JSONL mixture after computing base norm_stats: "
                f"{full_dataset.component_summary()}"
            )

    if training_args.eval_strategy == "no":
        train_dataset = full_dataset
        eval_dataset = None
        if is_main_process:
            logger.info(f"✓ EVAL_STRATEGY='no': Using FULL dataset for training (Size: {len(train_dataset)}), Skipping Eval Split.")
    else:
        train_size = int(0.95 * len(full_dataset))
        eval_size = len(full_dataset) - train_size
        train_dataset, eval_dataset = torch.utils.data.random_split(
            full_dataset,
            [train_size, eval_size],
            generator=torch.Generator().manual_seed(42),
        )
        if block_frames is not None:
            train_dataset.indices.sort()
        max_eval_samples = 2048 * training_args.per_device_train_batch_size
        if len(eval_dataset) > max_eval_samples:
            if is_main_process:
                logger.info(f"⚠️ Limiting VLA Eval Dataset from {len(eval_dataset)} to {max_eval_samples} samples for speed.")
            eval_dataset, _ = torch.utils.data.random_split(
                eval_dataset,
                [max_eval_samples, len(eval_dataset) - max_eval_samples],
                generator=torch.Generator().manual_seed(42),
            )
        if is_main_process:
            logger.info(f"✓ VLA Dataset split: Train={len(train_dataset)}, Eval={len(eval_dataset)}")

    train_sampler = None
    train_batch_sampler = None
    if block_frames is not None:
        train_sampler = FrameBlockSampler(
            len(train_dataset), block_frames=block_frames, world_size=world_size, rank=rank,
            seed=distributed_sampler_seed, shuffle=shuffle, drop_last=getattr(training_args, "dataloader_drop_last", False),
        )
    elif data_args.group_by_vla_length:
        train_batch_sampler = DistributedLengthGroupedBatchSampler(
            train_dataset,
            per_device_batch_size=training_args.per_device_train_batch_size,
            num_replicas=training_args.world_size,
            rank=training_args.process_index,
            seed=training_args.seed,
            bucket_count=50,
            drop_last=False,
        )
        if is_main_process:
            sample_n = min(len(train_dataset), 2000)
            sample_lengths = [
                estimate_vla_sample_length(train_dataset, i, 0)
                for i in range(sample_n)
            ]
            sample_lengths.sort()
            p50 = sample_lengths[int(0.50 * (sample_n - 1))]
            p90 = sample_lengths[int(0.90 * (sample_n - 1))]
            p99 = sample_lengths[int(0.99 * (sample_n - 1))]
            logger.info(
                "✓ VLA length grouping enabled: bucket_count=50, "
                f"global_batch_size={training_args.per_device_train_batch_size * training_args.world_size}, "
                f"sample_length p50/p90/p99/max={p50}/{p90}/{p99}/{sample_lengths[-1]}"
            )
    else:
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
        )

    return VLADataBuildResult(
        data_kind="trajectory",
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        norm_stats=norm_stats,
        state_layouts=state_layouts,
        train_sampler=train_sampler,
        train_batch_sampler=train_batch_sampler,
        canonical_history_target_path_length_m=merge_canonical_history_target_values(canonical_history_targets),
        canonical_sampling_rule=merge_canonical_sampling_rules(canonical_sampling_rules),
    )
