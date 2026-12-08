# -*- coding: utf-8 -*-
"""VLA dataset config normalization and construction facade.

Robot trajectories use one direct construction path. VQA is an alternate sample
contract and is only selected for VQA-only or explicitly mixed configurations.
Training, evaluation, and tools should use this facade instead of importing a
storage execution directly.
"""

from __future__ import annotations

from collections import defaultdict
import json
import logging
from pathlib import Path
from typing import Any

import yaml

from enactive.core.common.understander_image_resolution import resolve_understander_image_size
from enactive.core.config.visual_memory import (
    normalize_visual_memory_config,
    validate_physical_history_config,
    validate_visual_history_views,
)
from enactive.data.common.understander_multiview import normalize_understander_multiview_config
from enactive.core.config.environment import expand_config_environment
from enactive.data.common.metadata import _positive_int_or_none
from enactive.data.common.mixtures import (
    IterableMixtureDataset,
    dagger_base_exclusion_error,
    normalize_sampling_mode,
    sharded_sampler_option_errors,
    source_sample_fraction,
)
from enactive.data.common.norm_stats import merge_component_norm_stats
from enactive.data.common.result import VLADataBuildResult
from enactive.data.adapters import (
    ACTION_TARGET,
    DATA_ACTION_WIDTH_FIELDS,
    DATA_CONFIG_ALLOWED_FIELDS,
    VQA_CONFIG_ALLOWED_FIELDS,
    get_dataset_adapter,
    source_frame_block_size,
    validate_data_joint_coordinates,
    validate_dataset_source,
)

logger = logging.getLogger(__name__)

TRAJECTORY_KIND = "trajectory"

_RESOLVED_NAVIGATION_FIELDS = frozenset({
    "_navigation_normalization",
    "_navigation_normalization_sources",
    "_navigation_selections",
})


class _ResolvedNavigationConfig(dict):
    """In-memory Data config produced by an explicit normalization binding."""


def _reject_resolved_navigation_fields(config: dict) -> None:
    fields = sorted(_RESOLVED_NAVIGATION_FIELDS.intersection(config))
    if fields:
        raise ValueError(f"Remove resolved navigation fields {fields} from source Data config")


def with_resolved_navigation_config(
    config: dict,
    *,
    table: dict,
    sources: dict | None = None,
    selections: dict | None = None,
) -> dict:
    """Bind task statistics from a training or checkpoint owner to raw Data options."""
    _reject_resolved_navigation_fields(config)
    resolved = _ResolvedNavigationConfig(config, _navigation_normalization=table)
    if sources is not None:
        resolved["_navigation_normalization_sources"] = sources
    if selections is not None:
        resolved["_navigation_selections"] = selections
    return resolved


_DATASET_STORAGE_MARKERS = {
    "map": Path("meta/modality.json"),
    "sharded": Path("meta/episodes.jsonl"),
}


def trajectory_storage_executions() -> tuple[str, ...]:
    """Loading executions with a detectable on-disk dataset layout."""

    return tuple(sorted(_DATASET_STORAGE_MARKERS))


def detect_trajectory_storage_execution(path: str | Path | None) -> str | None:
    """Best-effort trajectory execution detection owned by the data subsystem."""

    if path is None:
        return None
    candidate = Path(path)
    if candidate.is_file() and candidate.suffix in {".yaml", ".yml", ".json"}:
        try:
            raw = yaml.safe_load(candidate.read_text(encoding="utf-8")) or {}
        except (OSError, UnicodeError, yaml.YAMLError):
            raw = {}
        if isinstance(raw, dict):
            executions = {
                str(get_dataset_adapter(item.get("adapter")).execution or "").strip().lower()
                for item in raw.get("datasets", [])
                if isinstance(item, dict) and item.get("adapter")
            }
            if len(executions) == 1 and next(iter(executions)) in _DATASET_STORAGE_MARKERS:
                return next(iter(executions))
    root = candidate if candidate.is_dir() else candidate.parent
    matches = [
        execution
        for execution, marker in _DATASET_STORAGE_MARKERS.items()
        if (root / marker).exists()
    ]
    return matches[0] if len(matches) == 1 else None


def build_goal_conditioned_generator_data(
    *,
    dataset_paths: list[str],
    data_config_name: str,
    metadata: dict,
    action_horizon: int,
    trajectory_representation: str,
    seed: int,
    requested_backend: str = TRAJECTORY_KIND,
) -> VLADataBuildResult:
    """Build component-training samples through the public dataset facade."""

    data_kind = normalize_data_kind(requested_backend)
    if data_kind != TRAJECTORY_KIND:
        raise ValueError(
            "goal_conditioned_generator_v1 requires trajectory samples; "
            f"got {requested_backend!r}"
        )
    from enactive.data.trajectory.map.builder import build_goal_conditioned_generator_data

    return build_goal_conditioned_generator_data(
        dataset_paths=list(dataset_paths),
        data_config_name=str(data_config_name),
        metadata=dict(metadata),
        action_horizon=int(action_horizon),
        trajectory_representation=str(trajectory_representation),
        seed=int(seed),
    )


def load_vla_transform_metadata(
    metadata_path: str | Path,
    *,
    embodiment: str = "drone",
):
    """Load transform metadata through the data facade, not an execution schema import."""

    path = Path(metadata_path).expanduser()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get(embodiment), dict):
        raise ValueError(f"VLA metadata must contain embodiment {embodiment!r}: {path}")
    from enactive.data.trajectory.map.schema import DatasetMetadata

    return DatasetMetadata.model_validate(payload[embodiment])


def resolve_dataset_kind(
    config_name: str,
    *,
    requested_backend: str,
    configured_kind: str | None,
) -> str:
    """Resolve a named config through the facade-owned source catalogs."""

    requested = str(requested_backend).strip().lower()
    if requested != "auto":
        return str(normalize_data_kind(requested))
    try:
        get_dataset_adapter(config_name)
    except ValueError:
        pass
    else:
        return TRAJECTORY_KIND
    normalized = normalize_data_kind(configured_kind)
    return normalized or "auto"


def apply_dataset_config_override(
    entry: dict[str, Any],
    *,
    config_name: str,
    kind: str,
) -> dict[str, Any]:
    """Apply a named dataset config using the selected source schema."""

    updated = dict(entry)
    normalized = (
        "auto"
        if str(kind).strip().lower() == "auto"
        else normalize_data_kind(kind)
    )
    if normalized == TRAJECTORY_KIND:
        adapter = get_dataset_adapter(config_name)
        if adapter.kind != normalized:
            raise ValueError(
                f"Dataset adapter {adapter.name!r} produces kind={adapter.kind!r}, not {normalized!r}"
            )
        updated["adapter"] = adapter.name
        updated.pop("config", None)
        updated.pop("dataset_type", None)
    else:
        updated["config"] = config_name
    return updated


def dataset_config_accepts_checkpoint_normalization(config: dict[str, Any]) -> bool:
    """Whether this data config can consume one premerged normalization sidecar."""

    datasets = config.get("datasets") or []
    return any(
        isinstance(item, dict)
        and item.get("adapter")
        and get_dataset_adapter(item["adapter"]).execution == "sharded"
        for item in datasets
    )


def dataset_config_requires_post_transform_stats_sync(config: dict[str, Any]) -> bool:
    """Whether eval should compare per-source post-transform statistics."""

    return not dataset_config_accepts_checkpoint_normalization(config)


def read_dataset_config(config_path: str | Path) -> dict:
    from enactive.core.config.yaml_io import read_yaml_mapping

    config = read_yaml_mapping(config_path)
    _reject_resolved_navigation_fields(config)
    return config


def normalize_data_kind(value: object) -> str | None:
    if value is None:
        return None
    aliases = {
        "trajectory": "trajectory",
        "trajectory_dataset": "trajectory",
        "vqa": "vqa",
        "vqa_dataset": "vqa",
        "mixed": "mixed",
    }
    raw = str(value).strip().lower()
    try:
        return aliases[raw]
    except KeyError as exc:
        raise ValueError("Data kind must be one of: trajectory, vqa, mixed") from exc


def resolve_action_horizon_from_config(raw_cfg: dict) -> int:
    """Resolve the model/dataloader action horizon from a VLA dataset config."""
    value = raw_cfg.get("action_horizon", raw_cfg.get("target_action_horizon", 32))
    try:
        horizon = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"action_horizon must be a positive integer, got {value!r}") from exc
    if horizon <= 0:
        raise ValueError(f"action_horizon must be a positive integer, got {horizon}")
    return horizon


def resolve_trajectory_representation_from_config(raw_cfg: dict) -> str:
    """Resolve the public action reference frame for a dataset config."""

    from enactive.core.common.action_representation import STEP_DELTA, normalize_action_representation
    from enactive.data.adapters import get_dataset_adapter

    value = raw_cfg.get("trajectory_representation", STEP_DELTA)
    representation = normalize_action_representation(value)
    adapters = [
        get_dataset_adapter(item.get("adapter"))
        for item in raw_cfg.get("datasets", [])
        if isinstance(item, dict) and item.get("adapter")
    ]
    allowed_sets = [
        adapter.action_representations
        for adapter in adapters
        if adapter.action_representations is not None
    ]
    if allowed_sets:
        allowed = set(allowed_sets[0])
        for values in allowed_sets[1:]:
            allowed.intersection_update(values)
    else:
        allowed = set()
    if allowed_sets and not allowed:
        raise ValueError(
            "Dataset sources have no common trajectory_representation: "
            + ", ".join(adapter.name for adapter in adapters)
        )
    if allowed and representation not in allowed:
        raise ValueError(
            f"trajectory_representation={representation!r} is incompatible with "
            f"datasets {', '.join(adapter.name for adapter in adapters)}; "
            f"allowed={sorted(allowed)}"
        )
    return representation


def resolve_key_action_horizon_from_config(raw_cfg: dict, default: int | None = None) -> int | None:
    """Resolve optional raw key-action count for CE/seg_ce style interpolation."""
    value = raw_cfg.get("key_action_horizon", raw_cfg.get("source_action_horizon", default))
    if value is None:
        return None
    try:
        horizon = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"key_action_horizon must be a positive integer, got {value!r}") from exc
    if horizon <= 0:
        raise ValueError(f"key_action_horizon must be a positive integer, got {horizon}")
    return horizon


def resolve_valid_action_dim_from_config(raw_cfg: dict) -> int | None:
    """Return the registered action target width, or None for language-only data."""
    root_widths = sorted(DATA_ACTION_WIDTH_FIELDS.intersection(raw_cfg))
    if root_widths:
        raise ValueError(f"Remove Data field(s) {root_widths}. Registered adapters determine action width")
    dims: list[tuple[str, int]] = []

    datasets = raw_cfg.get("datasets", [])
    if not isinstance(datasets, list) or not datasets:
        raise ValueError("Dataset config file is empty or missing 'datasets' key.")

    for idx, entry in enumerate(datasets):
        if not isinstance(entry, dict):
            raise ValueError(f"Dataset entry must be a mapping: {entry!r}")
        entry_source = f"datasets[{idx}]"
        source_widths = sorted(DATA_ACTION_WIDTH_FIELDS.intersection(entry))
        if source_widths:
            raise ValueError(f"Remove {entry_source} field(s) {source_widths}. The adapter determines action width")
        adapter = get_dataset_adapter(entry.get("adapter"))
        if ACTION_TARGET not in adapter.targets:
            continue
        if adapter.action_dim is None:
            raise ValueError(f"Adapter {adapter.name!r} must declare its action target width")
        dims.append((entry_source, adapter.action_dim))

    unique_dims = {dim for _, dim in dims}
    if not unique_dims:
        return None
    if len(unique_dims) != 1:
        detail = ", ".join(f"{source}={dim}" for source, dim in dims)
        raise ValueError(f"Mixed valid_action_dim values are not supported in one run: {detail}")
    return unique_dims.pop()


def _normalize_requested_data_kind(value: object) -> str:
    requested = str(value).strip().lower()
    if requested == "auto":
        return "auto"
    data_kind = normalize_data_kind(requested)
    if data_kind is None:
        return "auto"
    return data_kind


def _entry_kind(entry: dict, idx: int) -> str:
    try:
        return get_dataset_adapter(entry.get("adapter")).kind
    except ValueError as exc:
        raise ValueError(f"datasets[{idx}] requires a registered adapter") from exc


def derive_data_kind(entries: list[dict]) -> str:
    """Derive the build route from the concrete source kinds in a config."""

    kinds = {_entry_kind(entry, idx) for idx, entry in enumerate(entries)}
    if not kinds:
        raise ValueError("Dataset config requires at least one source entry")
    return next(iter(kinds)) if len(kinds) == 1 else "mixed"


def _validate_normalized_dataset_entry(entry: dict, kind: str) -> None:
    if kind == TRAJECTORY_KIND:
        if not entry.get("path") or not entry.get("adapter"):
            raise ValueError(f"Invalid normalized trajectory source: {entry}")
        return

    if kind == "vqa":
        if not entry.get("path"):
            raise ValueError(f"VQA entries require 'path': {entry}")
        return

    raise ValueError(f"Unsupported data source kind: {kind!r}")


def _validate_nested_dataset_options(config: dict[str, Any]) -> None:
    """Validate semantic options before any dataset reader is constructed."""

    resolve_understander_image_size(config.get("understander_image_resolution"))
    normalize_understander_multiview_config(config.get("understander_multiview"))

    vqa = config.get("vqa")
    if vqa is None:
        return
    if not isinstance(vqa, dict):
        raise TypeError(f"vqa must be a mapping, got {type(vqa).__name__}")
    unknown = sorted(set(vqa) - VQA_CONFIG_ALLOWED_FIELDS)
    if unknown:
        raise ValueError(f"vqa contains unsupported field(s): {unknown}")
    for key in (
        "max_images",
        "max_question_chars",
        "max_answer_chars",
        "max_text_chars",
        "max_text_retries",
    ):
        if key in vqa:
            value = vqa[key]
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"vqa.{key} must be a positive integer, got {value!r}")
    if "allow_missing_images" in vqa and not isinstance(vqa["allow_missing_images"], bool):
        raise TypeError("vqa.allow_missing_images must be a boolean")
    if "image_roots" in vqa:
        roots = vqa["image_roots"]
        if not (
            isinstance(roots, str)
            or (
                isinstance(roots, (list, tuple))
                and all(isinstance(root, str) for root in roots)
            )
        ):
            raise TypeError("vqa.image_roots must be a string or list of strings")


def normalize_dataset_config(raw_cfg: dict, requested_backend: str = "auto") -> tuple[dict, str]:
    if isinstance(raw_cfg, _ResolvedNavigationConfig):
        navigation = {key: raw_cfg[key] for key in sorted(_RESOLVED_NAVIGATION_FIELDS) if key in raw_cfg}
        raw_cfg = {key: value for key, value in raw_cfg.items() if key not in _RESOLVED_NAVIGATION_FIELDS}
    else:
        _reject_resolved_navigation_fields(raw_cfg)
        navigation = {}
    raw_cfg = expand_config_environment(raw_cfg)
    if "understander_sampling" in raw_cfg:
        raise ValueError("data.understander_sampling is retired; declare model.visual_memory.history.sampling")
    if "batch_memory_budget" in raw_cfg:
        raise ValueError(
            "data.batch_memory_budget is not part of the data contract; "
            "configure active batch memory limits in runtime"
        )
    if "max_steps" in raw_cfg:
        raise ValueError(
            "data.max_steps is retired; epoch length is derived from source sizes. "
            "Use runtime training.max_steps for an explicit short run."
        )
    recognized_retired_fields = {"forward_keep_rate", "kind", "sample_kind"}
    unknown_fields = sorted(set(raw_cfg) - DATA_CONFIG_ALLOWED_FIELDS - recognized_retired_fields)
    if unknown_fields:
        raise ValueError(
            f"Data config contains unsupported field(s) {unknown_fields}; "
            "fix the field name or extend the public data contract"
        )
    _validate_nested_dataset_options(raw_cfg)
    raw_datasets = raw_cfg.get("datasets", [])
    if not isinstance(raw_datasets, list) or not raw_datasets:
        raise ValueError("Dataset config file is empty or missing 'datasets' key.")

    requested = _normalize_requested_data_kind(requested_backend)
    if "sample_kind" in raw_cfg:
        raise ValueError(
            "Top-level sample_kind is retired; datasets[].adapter determines routing"
        )
    if "kind" in raw_cfg:
        raise ValueError("Top-level kind is retired; datasets[].adapter determines routing")

    action_horizon = resolve_action_horizon_from_config(raw_cfg)
    top_key_action_horizon = resolve_key_action_horizon_from_config(raw_cfg)
    sampling_mode = normalize_sampling_mode(raw_cfg.get("sampling"))

    from enactive.data.trajectory.sharded.sequence import parse_sequence_config
    sequence = parse_sequence_config(raw_cfg.get("sequence"))
    normalized_datasets = []
    has_sharded_reader = False
    for idx, entry in enumerate(raw_datasets):
        if not isinstance(entry, dict):
            raise ValueError(f"Dataset entry must be a mapping: {entry!r}")

        adapter = validate_dataset_source(entry)
        validate_data_joint_coordinates(raw_cfg, entry, adapter)
        entry_kind = adapter.kind
        if adapter.builder == "canonical_sharded":
            has_sharded_reader = True
        if sequence is not None:
            if adapter.builder != "canonical_sharded":
                raise ValueError("trajectory sequence mode requires canonical sharded adapters")
            if entry.get("step_index_path") is not None:
                raise ValueError("trajectory sequence mode does not support step_index_path")
            if entry.get("step_selection", "all") != "all":
                raise ValueError("trajectory sequence mode requires step_selection='all'")
        normalized = dict(entry)
        normalized["kind"] = entry_kind
        normalized["storage"] = adapter.storage
        if adapter.execution is not None:
            normalized["execution"] = adapter.execution
        if "sample_fraction" in entry:
            normalized["sample_fraction"] = source_sample_fraction(entry)
        if adapter.implementation_key is not None:
            normalized["profile"] = adapter.implementation_key
        entry_key_action_horizon = resolve_key_action_horizon_from_config(
            entry,
            default=top_key_action_horizon,
        )
        if entry_key_action_horizon is not None:
            normalized["key_action_horizon"] = entry_key_action_horizon
        _validate_normalized_dataset_entry(normalized, entry_kind)
        normalized_datasets.append(normalized)

    sharded_errors = sharded_sampler_option_errors(raw_cfg, has_sharded_reader=has_sharded_reader)
    if sharded_errors:
        raise ValueError("; ".join(sharded_errors.values()))

    source_frame_block_size(normalized_datasets)
    base_executions = {
        str(entry["execution"])
        for entry in normalized_datasets
        if get_dataset_adapter(entry["adapter"]).builder != "dagger_replay"
        and get_dataset_adapter(entry["adapter"]).kind == TRAJECTORY_KIND
    }
    has_replay = False
    for normalized in normalized_datasets:
        if get_dataset_adapter(normalized["adapter"]).builder != "dagger_replay":
            continue
        has_replay = True
        if len(base_executions) > 1:
            raise ValueError(
                "dagger_replay requires base sources with one execution strategy; "
                f"got {sorted(base_executions)}"
            )
        normalized["execution"] = next(iter(base_executions), "map")
    base_exclusion_error = dagger_base_exclusion_error(
        raw_cfg.get("dagger_exclude_base_trajectory", False),
        has_base=bool(base_executions),
        has_replay=has_replay,
    )
    if base_exclusion_error is not None:
        raise ValueError(base_exclusion_error)

    data_kind = derive_data_kind(normalized_datasets)

    if requested != "auto" and requested != data_kind:
        raise ValueError(
            f"--dataset_backend={requested_backend} conflicts with derived data kind={data_kind}"
        )

    normalized_cfg = {**raw_cfg, **navigation}
    normalized_cfg["datasets"] = normalized_datasets
    normalized_cfg["sampling"] = {"mode": sampling_mode}
    normalized_cfg["action_horizon"] = action_horizon
    if top_key_action_horizon is not None:
        normalized_cfg["key_action_horizon"] = top_key_action_horizon

    return normalized_cfg, data_kind


def append_trajectory_replay_source(
    raw_cfg: dict,
    *,
    path: str | Path,
    correction_only: bool,
    exclude_base_trajectory: bool = False,
) -> dict:
    """Add DAgger replay to the trajectory component, preserving optional VQA sources."""

    normalized, dataset_kind = normalize_dataset_config(raw_cfg)
    if dataset_kind == "vqa":
        raise ValueError("DAgger replay requires at least one trajectory source in the base data config")
    base_exclusion_error = dagger_base_exclusion_error(
        exclude_base_trajectory,
        has_base=any(
            entry["kind"] == TRAJECTORY_KIND and get_dataset_adapter(entry["adapter"]).builder != "dagger_replay"
            for entry in normalized["datasets"]
        ),
        has_replay=True,
    )
    if base_exclusion_error is not None:
        raise ValueError(base_exclusion_error)
    updated = dict(raw_cfg)
    if exclude_base_trajectory:
        updated["dagger_exclude_base_trajectory"] = True
    updated["datasets"] = [
        *list(raw_cfg.get("datasets") or []),
        {
            "adapter": "dagger_replay",
            "path": str(path),
            "correction_only": bool(correction_only),
        },
    ]
    return updated


def _split_dataset_cfg_by_kind(dataset_cfg: dict) -> dict[str, dict]:
    grouped_entries: dict[str, list[dict]] = defaultdict(list)
    for entry in dataset_cfg.get("datasets", []):
        kind = normalize_data_kind(entry.get("kind"))
        if kind is None or kind == "mixed":
            raise ValueError(f"Mixed entries require a concrete kind, got {kind!r}: {entry}")
        child_entry = dict(entry)
        child_entry.pop("kind", None)
        grouped_entries[kind].append(child_entry)

    grouped_cfgs = {}
    for kind, entries in grouped_entries.items():
        child_cfg = dict(dataset_cfg)
        child_cfg["datasets"] = entries
        grouped_cfgs[kind] = child_cfg
    return grouped_cfgs


def _build_mixed_vla_data(
    *,
    dataset_cfg: dict,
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
    transform_metadata=None,
    eval_mode: bool = False,
    inspect_sample: bool = True,
) -> VLADataBuildResult:
    grouped_cfgs = _split_dataset_cfg_by_kind(dataset_cfg)
    source_results: list[VLADataBuildResult] = []
    components = []
    trajectory_result: VLADataBuildResult | None = None
    # Backend-level inspection can consume streaming state, so mixed construction
    # leaves sample validation to the first train batch.
    source_inspect_sample = False

    trajectory_cfg = grouped_cfgs.get(TRAJECTORY_KIND)
    if trajectory_cfg is not None:
        if is_main_process:
            print("[vla] mixed: before trajectory samples", flush=True)
        from enactive.data.trajectory.builder import build_trajectory_data

        trajectory_result = build_trajectory_data(
            config=trajectory_cfg,
            data_args=data_args,
            training_args=training_args,
            traj_repr=traj_repr,
            action_horizon=action_horizon,
            resolved_inject_rel_pose_generator=bool(resolved_inject_rel_pose_generator),
            require_trajectory_stats=bool(require_trajectory_stats),
            emit_discrete_action_target=emit_discrete_action_target,
            world_size=world_size,
            rank=rank,
            is_main_process=is_main_process,
            transform_metadata=transform_metadata,
            eval_mode=eval_mode,
            inspect_sample=source_inspect_sample,
        )
        if is_main_process:
            print("[vla] mixed: after trajectory samples", flush=True)
        source_results.append(trajectory_result)
        components.append((
            trajectory_result.train_dataset,
            TRAJECTORY_KIND,
        ))

    vqa_cfg = grouped_cfgs.get("vqa")
    if vqa_cfg is not None:
        if is_main_process:
            print("[vla] mixed: before VQA samples", flush=True)
        from enactive.data.vqa import build_vqa_data

        vqa_result = build_vqa_data(
            config=vqa_cfg,
            data_args=data_args,
            training_args=training_args,
            world_size=world_size,
            rank=rank,
            is_main_process=is_main_process,
        )
        if is_main_process:
            print("[vla] mixed: after VQA samples", flush=True)
        source_results.append(vqa_result)
        components.append((
            vqa_result.train_dataset,
            "vqa",
        ))

    if len(components) != 2:
        raise RuntimeError(
            "Derived mixed data must contain both trajectory and VQA components"
        )

    train_dataset = IterableMixtureDataset(
        components,
        seed=int(dataset_cfg.get("seed", getattr(training_args, "seed", 42))),
        rank=rank,
        world_size=world_size,
        local_batch_size=_positive_int_or_none(getattr(training_args, "per_device_train_batch_size", None)) or 0,
        sampling_mode=normalize_sampling_mode(dataset_cfg.get("sampling")),
    )
    norm_stats = merge_component_norm_stats(source_results, action_horizon)
    checkpoint_result = next(
        (result for result in source_results if result.checkpoint_norm_stats is not None),
        None,
    )
    checkpoint_norm_stats = (
        checkpoint_result.checkpoint_norm_stats
        if checkpoint_result is not None
        else None
    )

    if is_main_process:
        logger.info("✓ Mixed VLA Dataset created: %s", train_dataset.component_summary())
        logger.info("✓ Eval disabled for mixed IterableDataset.")

    return VLADataBuildResult(
        data_kind="mixed",
        train_dataset=train_dataset,
        eval_dataset=None,
        norm_stats=norm_stats,
        state_layouts=trajectory_result.state_layouts if trajectory_result else (),
        navigation_training_tasks=trajectory_result.navigation_training_tasks if trajectory_result else (),
        navigation_normalization_sources=trajectory_result.navigation_normalization_sources if trajectory_result else None,
        checkpoint_norm_stats=checkpoint_norm_stats,
        reduce_action_horizon_stats=(
            checkpoint_result.reduce_action_horizon_stats
            if checkpoint_result is not None
            else any(result.reduce_action_horizon_stats for result in source_results)
        ),
        canonical_sampling_rule=trajectory_result.canonical_sampling_rule if trajectory_result else None,
        canonical_history_target_path_length_m=(
            trajectory_result.canonical_history_target_path_length_m
            if trajectory_result is not None
            else None
        ),
    )


def resolve_visual_history_data_config(config: dict, data_args) -> dict:
    """Project the model input contract onto existing dataset reader arguments.

    Canonical trajectory readers expose time on their understander image axis;
    physical readers expose named current cameras and materialize time separately.
    Keep that distinction at the registered data-provider boundary.
    """
    resolved = dict(config)
    if "understander_sampling" in resolved:
        raise ValueError("data.understander_sampling is retired; declare model.visual_memory.history.sampling")
    memory = normalize_visual_memory_config(getattr(data_args, "visual_memory_config", None))
    history = memory.get("history")
    entries = [
        entry for entry in resolved.get("datasets", [])
        if get_dataset_adapter(entry.get("adapter")).kind == TRAJECTORY_KIND
    ]
    canonical_entries = [
        entry for entry in entries
        if get_dataset_adapter(entry.get("adapter")).uses_frame_history
    ]
    if history is not None:
        for entry in entries:
            if get_dataset_adapter(entry.get("adapter")).uses_frame_history:
                continue
            validate_physical_history_config(memory)
            image_views = entry.get("image_views")
            if isinstance(image_views, dict):
                validate_visual_history_views(memory, current_views=tuple(image_views))
    if not canonical_entries:
        return resolved

    if history is None:
        raise ValueError("Canonical trajectory readers require explicit model.visual_memory.history")
    multiview = normalize_understander_multiview_config(resolved.get("understander_multiview"))
    current_views = multiview["view_order"] if multiview["enabled"] else ("front",)
    validate_visual_history_views(memory, current_views=current_views, history_views=("front",))
    sampling = dict(history.get("sampling") or {"mode": "timestamp"})
    if sampling["mode"] == "timestamp":
        raise ValueError("Canonical trajectory readers require frame/arc history sampling; timestamp observations are unavailable")
    data_args.understander_memory_size = history["num_frames"]
    return resolved


def build_vla_data(
    *,
    config_path: str | Path,
    config_data: dict | None = None,
    requested_backend: str = "auto",
    data_args,
    training_args,
    traj_repr: str,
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
    raw_cfg = read_dataset_config(config_path) if config_data is None else config_data
    dataset_cfg, data_kind = normalize_dataset_config(raw_cfg, requested_backend)
    dataset_cfg = resolve_visual_history_data_config(dataset_cfg, data_args)
    action_horizon = int(dataset_cfg["action_horizon"])
    understander_image_resolution = dataset_cfg.get("understander_image_resolution")
    understander_image_height, understander_image_width = resolve_understander_image_size(understander_image_resolution)
    if is_main_process:
        logger.info(
            f"✓ Dataset kind: {data_kind}, "
            f"action_horizon={action_horizon}, "
            f"understander_image={understander_image_height}x{understander_image_width}"
        )

    if data_kind == "mixed":
        return _build_mixed_vla_data(
            dataset_cfg=dataset_cfg,
            data_args=data_args,
            training_args=training_args,
            traj_repr=traj_repr,
            action_horizon=action_horizon,
            resolved_inject_rel_pose_generator=bool(resolved_inject_rel_pose_generator),
            require_trajectory_stats=bool(require_trajectory_stats),
            emit_discrete_action_target=emit_discrete_action_target,
            world_size=world_size,
            rank=rank,
            is_main_process=is_main_process,
            transform_metadata=transform_metadata,
            eval_mode=eval_mode,
            inspect_sample=inspect_sample,
        )

    if data_kind == "vqa":
        from enactive.data.vqa import build_vqa_data

        return build_vqa_data(
            config=dataset_cfg,
            data_args=data_args,
            training_args=training_args,
            world_size=world_size,
            rank=rank,
            is_main_process=is_main_process,
        )

    from enactive.data.trajectory.builder import build_trajectory_data

    return build_trajectory_data(
        config=dataset_cfg,
        data_args=data_args,
        training_args=training_args,
        traj_repr=traj_repr,
        action_horizon=action_horizon,
        resolved_inject_rel_pose_generator=bool(resolved_inject_rel_pose_generator),
        require_trajectory_stats=bool(require_trajectory_stats),
        emit_discrete_action_target=emit_discrete_action_target,
        world_size=world_size,
        rank=rank,
        is_main_process=is_main_process,
        transform_metadata=transform_metadata,
        eval_mode=eval_mode,
        inspect_sample=inspect_sample,
    )
