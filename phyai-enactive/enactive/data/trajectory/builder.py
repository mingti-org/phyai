"""Unified builder for robot trajectory datasets."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from torch.utils.data.distributed import DistributedSampler

from enactive.core.common.understander_image_resolution import resolve_understander_image_size
from enactive.data.dagger.dataset import DaggerVLADataset, load_dagger_normalization_stats
from enactive.data.trajectory.sharded.builder import build_sharded_trajectory_data
from enactive.data.common.metadata import _positive_int_or_none
from enactive.data.common.canonical import (
    NAVIGATION_STATE_LAYOUT,
    _canonical_action_config_from_dataset_cfg,
    resolved_canonical_history_target_path_length_m,
    resolved_canonical_sampling_rule,
)
from enactive.data.common.mixtures import (
    DeterministicFractionDataset,
    FiniteMixtureDataset,
    IterableMixtureDataset,
    dagger_base_exclusion_error,
    normalize_sampling_mode,
    source_sample_fraction,
)
from enactive.data.common.norm_stats import merge_component_norm_stats
from enactive.data.common.result import (
    VLADataBuildResult,
    merge_canonical_history_targets,
    merge_canonical_sampling_rules,
)
from enactive.data.adapters import (
    get_adapter_implementation,
    get_dataset_adapter,
)


def _provider_config(config: dict, provider: str, entries: list[dict]) -> dict:
    converted = []
    for entry in entries:
        item = dict(entry)
        adapter = get_dataset_adapter(item.get("adapter"))
        if provider == "physical_map":
            converted.append(item)
            continue
        for key in ("kind", "storage", "execution"):
            item.pop(key, None)
        if provider == "canonical_map":
            item.pop("profile", None)
            item["config"] = str(adapter.implementation_key)
        elif provider == "canonical_sharded":
            item["profile"] = str(adapter.implementation_key)
        elif provider == "dagger_replay":
            item.pop("profile", None)
            item["type"] = "dagger_jsonl"
            item["config"] = "dagger_jsonl"
        converted.append(item)
    child = dict(config)
    child["datasets"] = converted
    return child


def _build_provider(
    *,
    provider: str,
    config: dict,
    data_args,
    training_args,
    traj_repr: str,
    action_horizon: int,
    resolved_inject_rel_pose_generator: bool,
    require_trajectory_stats: bool,
    emit_discrete_action_target: bool,
    world_size: int,
    rank: int,
    is_main_process: bool,
    transform_metadata,
    eval_mode: bool,
    inspect_sample: bool,
) -> VLADataBuildResult:
    if provider == "physical_map":
        entries = config.get("datasets", [])
        if not entries:
            raise ValueError("physical_map requires at least one trajectory source")
        adapter = get_dataset_adapter(entries[0].get("adapter"))
        incompatible = [
            entry.get("adapter")
            for entry in entries[1:]
            if get_dataset_adapter(entry.get("adapter")).implementation_key
            != adapter.implementation_key
        ]
        if incompatible:
            raise ValueError(
                "physical_map sources must use the same adapter implementation; "
                f"got {adapter.name!r} and {incompatible!r}"
            )
        builder = get_adapter_implementation(adapter.name, builder=provider)
        return builder(
            config=config,
            data_args=data_args,
            training_args=training_args,
            action_horizon=action_horizon,
            world_size=world_size,
            rank=rank,
            is_main_process=is_main_process,
            traj_repr=traj_repr,
            inspect_sample=inspect_sample,
        )
    if provider == "canonical_sharded":
        return build_sharded_trajectory_data(
            config=config,
            world_size=world_size,
            rank=rank,
            is_main_process=is_main_process,
            traj_repr=traj_repr,
            action_horizon=action_horizon,
            require_trajectory_stats=require_trajectory_stats,
            emit_discrete_action_target=emit_discrete_action_target,
            output_dir=getattr(training_args, "output_dir", None),
            generator_memory_size=_positive_int_or_none(getattr(data_args, "memory_size", None)),
            understander_memory_size=_positive_int_or_none(
                getattr(data_args, "understander_memory_size", None)
            ),
            understander_sampling_config=(data_args.visual_memory_config.get("history") or {}).get("sampling"),
            local_batch_size=_positive_int_or_none(
                getattr(training_args, "per_device_train_batch_size", None)
            ),
            transform_metadata=transform_metadata,
            eval_mode=eval_mode,
            inspect_sample=inspect_sample,
        )
    if provider == "canonical_map":
        from enactive.data.trajectory.map.builder import build_map_trajectory_data

        return build_map_trajectory_data(
            raw_dataset_list=config["datasets"],
            data_args=data_args,
            training_args=training_args,
            traj_repr=traj_repr,
            action_horizon=action_horizon,
            resolved_inject_rel_pose_generator=resolved_inject_rel_pose_generator,
            world_size=world_size,
            rank=rank,
            is_main_process=is_main_process,
            transform_metadata=transform_metadata,
            canonical_action_config=_canonical_action_config_from_dataset_cfg(config),
            canonical_sampling_rule=config.get("canonical_sampling_rule", "arc_length_v1"),
            understander_sampling_config=(data_args.visual_memory_config.get("history") or {}).get("sampling"),
            understander_image_resolution=config.get("understander_image_resolution"),
            understander_multiview_config=config.get("understander_multiview"),
            exclude_base_trajectory=config.get("dagger_exclude_base_trajectory", False),
            sampling_mode=normalize_sampling_mode(config.get("sampling")),
            shuffle=bool(config.get("shuffle", True)),
            distributed_sampler_seed=int(config.get("distributed_sampler_seed", 0)),
            emit_discrete_action_target=emit_discrete_action_target,
            eval_mode=eval_mode,
            inspect_sample=inspect_sample,
        )
    raise ValueError(f"Trajectory provider {provider!r} cannot be built without a base dataset")


def _build_replay_only(
    *,
    config: dict,
    replay_entries: list[dict],
    data_args,
    training_args,
    action_horizon: int,
    traj_repr: str,
    world_size: int,
    rank: int,
) -> VLADataBuildResult:
    normalization_path = config.get("premerged_norm_stats_path")
    navigation = config.get("_navigation_normalization")
    if navigation is None and not normalization_path:
        raise ValueError(
            "DAgger-only trajectory data requires top-level premerged_norm_stats_path "
            "from the policy checkpoint or its base training data"
        )
    valid_action_dim = int(config.get("valid_action_dim", 4))
    if valid_action_dim != 4:
        raise ValueError(
            f"dagger_jsonl requires valid_action_dim=4, got {valid_action_dim}"
        )
    if navigation is not None:
        norm_stats = checkpoint_norm_stats = navigation
    else:
        norm_stats, checkpoint_norm_stats = load_dagger_normalization_stats(
            normalization_path, valid_action_dim=valid_action_dim,
        )
    understander_memory_size = data_args.visual_memory_config["history"]["num_frames"]
    understander_height, understander_width = resolve_understander_image_size(
        config.get("understander_image_resolution")
    )

    components = []
    for entry_index, entry in enumerate(replay_entries):
        replay_stats = norm_stats
        selected_task = entry.get("navigation_task")
        if navigation is not None:
            from enactive.core.common.navigation_normalization import NavigationNormalization
            selection = config.get("_navigation_selections", {}).get(selected_task)
            selected_task = selection["normalization_task"] if selection else selected_task
            replay_stats = NavigationNormalization.from_dict(navigation)[selected_task].data_statistics()
        dataset = DaggerVLADataset(
            entry["path"],
            trajectory_representation=traj_repr,
            action_stats=replay_stats["action"],
            state_stats=replay_stats["state"],
            navigation_task=entry.get("navigation_task") if navigation is not None else None,
            normalization_task=selected_task if navigation is not None else None,
            action_horizon=action_horizon,
            valid_action_dim=valid_action_dim,
            understander_memory_size=understander_memory_size,
            correction_only=bool(entry.get("correction_only", False)),
            understander_image_size=(understander_width, understander_height),
        )
        sample_fraction = source_sample_fraction(entry)
        if sample_fraction < 1.0:
            dataset = DeterministicFractionDataset(
                dataset,
                sample_fraction=sample_fraction,
                seed=int(config.get("seed", getattr(training_args, "seed", 42)))
                + entry_index,
            )
        components.append(
            (
                dataset,
                f"dagger_jsonl:{entry['path']}",
            )
        )

    execution = str(replay_entries[0]["execution"])
    seed = int(config.get("seed", getattr(training_args, "seed", 42)))
    if execution == "map":
        train_dataset = FiniteMixtureDataset(
            components,
            seed=seed,
            sampling_mode=normalize_sampling_mode(config.get("sampling")),
        )
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=seed,
        )
    elif execution == "sharded":
        train_dataset = IterableMixtureDataset(
            components,
            seed=seed,
            rank=rank,
            world_size=world_size,
            local_batch_size=(
                _positive_int_or_none(
                    getattr(training_args, "per_device_train_batch_size", None)
                )
                or 0
            ),
            sampling_mode=normalize_sampling_mode(config.get("sampling")),
        )
        train_sampler = None
    else:
        raise ValueError(f"Unsupported DAgger-only execution: {execution!r}")

    return VLADataBuildResult(
        data_kind="trajectory",
        train_dataset=train_dataset,
        eval_dataset=None,
        norm_stats=norm_stats,
        state_layouts=(NAVIGATION_STATE_LAYOUT,),
        train_sampler=train_sampler,
        checkpoint_norm_stats=checkpoint_norm_stats,
        navigation_training_tasks=tuple(sorted({entry["navigation_task"] for entry in replay_entries})) if navigation is not None else (),
        navigation_normalization_sources=config.get("_navigation_normalization_sources"),
        reduce_action_horizon_stats=True,
        canonical_sampling_rule=resolved_canonical_sampling_rule(_canonical_action_config_from_dataset_cfg(config)),
        canonical_history_target_path_length_m=(
            resolved_canonical_history_target_path_length_m(
                _canonical_action_config_from_dataset_cfg(config)
            )
        ),
    )


def build_trajectory_data(
    *,
    config: dict[str, Any],
    data_args,
    training_args,
    traj_repr: str,
    action_horizon: int,
    resolved_inject_rel_pose_generator: bool,
    require_trajectory_stats: bool = False,
    emit_discrete_action_target: bool = False,
    world_size: int,
    rank: int,
    is_main_process: bool,
    transform_metadata=None,
    eval_mode: bool = False,
    inspect_sample: bool = True,
) -> VLADataBuildResult:
    grouped: dict[str, list[dict]] = defaultdict(list)
    replay_entries: dict[str, list[dict]] = defaultdict(list)
    for entry in config.get("datasets", []):
        adapter = get_dataset_adapter(entry.get("adapter"))
        if adapter.builder == "dagger_replay":
            replay_entries[str(entry["execution"])].append(entry)
        else:
            grouped[adapter.builder].append(entry)
    base_exclusion_error = dagger_base_exclusion_error(
        config.get("dagger_exclude_base_trajectory", False), has_base=bool(grouped), has_replay=bool(replay_entries),
    )
    if base_exclusion_error is not None:
        raise ValueError(base_exclusion_error)

    if replay_entries and config.get("canonical_sampling_rule", "arc_length_v1") == "event_spatial_v1":
        raise ValueError("Event canonical sampling requires raw pose trajectories; DAgger replay retains its recorded teacher contract")
    if not grouped:
        executions = {execution for execution, entries in replay_entries.items() if entries}
        if len(executions) != 1:
            raise ValueError(
                "DAgger-only trajectory data requires exactly one execution, got "
                f"{sorted(executions)}"
            )
        entries = replay_entries[next(iter(executions))]
        return _build_replay_only(
            config=config,
            replay_entries=entries,
            data_args=data_args,
            training_args=training_args,
            action_horizon=action_horizon,
            traj_repr=traj_repr,
            world_size=world_size,
            rank=rank,
        )
    if "physical_map" in grouped and (len(grouped) > 1 or replay_entries):
        raise ValueError(
            "physical joint samples cannot be mixed with canonical trajectory samples"
        )

    # Replay follows the execution strategy of its base provider, preserving the
    # existing map/sharded replay semantics without making JSONL a sample kind.
    results: list[VLADataBuildResult] = []
    components = []
    for provider, entries in grouped.items():
        executions = {str(entry["execution"]) for entry in entries}
        if len(executions) != 1:
            raise ValueError(f"Trajectory provider {provider!r} has mixed executions: {sorted(executions)}")
        execution = executions.pop()
        child_entries = list(entries) + replay_entries.pop(execution, [])
        child_config = _provider_config(config, provider, child_entries)
        result = _build_provider(
            provider=provider,
            config=child_config,
            data_args=data_args,
            training_args=training_args,
            traj_repr=traj_repr,
            action_horizon=action_horizon,
            resolved_inject_rel_pose_generator=resolved_inject_rel_pose_generator,
            require_trajectory_stats=bool(require_trajectory_stats),
            emit_discrete_action_target=emit_discrete_action_target,
            world_size=world_size,
            rank=rank,
            is_main_process=is_main_process,
            transform_metadata=transform_metadata,
            eval_mode=eval_mode,
            inspect_sample=inspect_sample if len(grouped) == 1 else False,
        )
        results.append(result)
        components.append(
            (
                result.train_dataset,
                provider,
            )
        )

    if replay_entries:
        unresolved = ", ".join(sorted(replay_entries))
        raise ValueError(f"DAgger replay has no base trajectory source for execution: {unresolved}")

    if len(results) == 1:
        result = results[0]
        result.data_kind = "trajectory"
        return result

    train_dataset = IterableMixtureDataset(
        components,
        seed=int(config.get("seed", getattr(training_args, "seed", 42))),
        rank=rank,
        world_size=world_size,
        local_batch_size=(
            _positive_int_or_none(getattr(training_args, "per_device_train_batch_size", None)) or 0
        ),
        sampling_mode=normalize_sampling_mode(config.get("sampling")),
    )
    checkpoint_result = next(
        (result for result in results if result.checkpoint_norm_stats is not None),
        None,
    )
    return VLADataBuildResult(
        data_kind="trajectory",
        train_dataset=train_dataset,
        eval_dataset=None,
        norm_stats=merge_component_norm_stats(results, action_horizon),
        state_layouts=tuple(layout for result in results for layout in (result.state_layouts or ((),))),
        checkpoint_norm_stats=(
            checkpoint_result.checkpoint_norm_stats if checkpoint_result is not None else None
        ),
        reduce_action_horizon_stats=(
            checkpoint_result.reduce_action_horizon_stats
            if checkpoint_result is not None
            else any(result.reduce_action_horizon_stats for result in results)
        ),
        canonical_sampling_rule=merge_canonical_sampling_rules([result.canonical_sampling_rule for result in results]),
        canonical_history_target_path_length_m=merge_canonical_history_targets(
            results
        ),
    )


__all__ = ["build_trajectory_data"]
