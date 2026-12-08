"""Canonical registry for dataset source adapters.

An adapter describes how one raw source becomes an Enactive sample and which
training targets it can expose. Human-authored data configs select only the
adapter and the source path; storage and execution details are implementation
metadata owned here.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import importlib
from typing import Any

from enactive.core.common.action_representation import (
    ABSOLUTE_TARGET,
    CHUNK_ANCHOR,
    JOINT_POSITION_ACTION_REPRESENTATIONS,
    NAVIGATION_ACTION_REPRESENTATIONS,
    STEP_DELTA,
)
from enactive.core.common.quantiles import NORMALIZATION_ARITHMETICS

JOINT_POSITION_ACTION_CONTRACT = "joint_position"
CONTROL_COMMAND_ACTION_CONTRACT = "control_command"

ACTION_TARGET = "action"
LANGUAGE_TARGET = "language"
HIGH_POLICY_TEXT_TARGET = "high_policy_text"
DATASET_TARGETS = frozenset({ACTION_TARGET, LANGUAGE_TARGET, HIGH_POLICY_TEXT_TARGET})

# Versioned public data-config surface.  Keep these sets next to the adapter
# registry so validation and runtime normalization cannot drift apart.
DATA_CONFIG_ALLOWED_FIELDS = frozenset(
    {
        "action_horizon",
        "batch_mixing",
        "canonical_sampling_rule",
        "cot_source_key",
        "dagger_exclude_base_trajectory",
        "datasets",
        "decel_zone_m",
        "distributed_sampler_seed",
        "group_by_length",
        "key_action_horizon",
        "joint_action_coordinates",
        "length_group_bucket_count",
        "premerged_norm_stats_path",
        "navigation_normalization",
        "sampling",
        "sequence",
        "seed",
        "shard_size",
        "shuffle",
        "traj_align_length_m",
        "trajectory_representation",
        "understander_image_resolution",
        "understander_multiview",
        "vqa",
    }
)
DATA_ACTION_WIDTH_FIELDS = frozenset(
    {"actual_action_dim", "effective_action_dim", "policy_action_dim", "valid_action_dim"}
)
_COMMON_SOURCE_FIELDS = frozenset({"adapter", "path", "sample_fraction"})
_VQA_SOURCE_FIELDS = frozenset({"exclude", "image_roots", "include", "name"})
_SHARDED_SOURCE_FIELDS = frozenset(
    {
        "cot_source_key",
        "decel_zone_m",
        "default_instruction",
        "step_index_path",
        "step_selection",
    }
)
DATASET_SOURCE_ALLOWED_FIELDS = frozenset(
    {
        "action_reference_frame",
        "correction_only",
        "data_file_cache_size",
        "delta_action_mask",
        "episode_cache_size",
        "image_views",
        "instruction_override",
        "key_action_horizon",
        "norm_stats_path",
        "normalization_arithmetic",
        "supervise_repeated_action_tail",
        "navigation_task",
        "require_all_episodes",
        "shuffle_block_frames",
        "traj_align_length_m",
        "video_decode_threads",
        "video_file_cache_size",
    }
) | _COMMON_SOURCE_FIELDS | _VQA_SOURCE_FIELDS | _SHARDED_SOURCE_FIELDS
VQA_CONFIG_ALLOWED_FIELDS = frozenset(
    {
        "allow_missing_images",
        "image_roots",
        "index_cache_dir",
        "max_answer_chars",
        "max_images",
        "max_question_chars",
        "max_text_chars",
        "max_text_retries",
    }
)


@dataclass(frozen=True)
class DatasetAdapterSpec:
    name: str
    kind: str
    builder: str
    storage: str
    execution: str | None
    targets: frozenset[str]
    action_dim: int | None = None
    # Physical semantics are independent of the adapter's routing name.
    action_contract: str | None = None
    normalized_gripper_indices: tuple[int, ...] = ()
    uses_frame_history: bool = False
    supports_discrete_action_target: bool = False
    action_representations: frozenset[str] | None = None
    implementation_key: str | None = None
    implementation: Any = None
    implementation_loader: str | None = None
    supports_frame_blocks: bool = False
    supports_partial_episodes: bool = False


_ADAPTERS: dict[str, DatasetAdapterSpec] = {}
_SHARDED_ADAPTERS_LOADED = False
_SHARDED_ADAPTERS_LOADING = False


def register_dataset_adapter(spec: DatasetAdapterSpec) -> None:
    key = spec.name.strip().lower()
    if not key:
        raise ValueError("Dataset adapter name must be non-empty")
    if spec.kind not in {"trajectory", "vqa"}:
        raise ValueError(f"Unsupported dataset kind for {spec.name!r}: {spec.kind!r}")
    if not spec.targets or not spec.targets.issubset(DATASET_TARGETS):
        raise ValueError(f"Unsupported targets for {spec.name!r}: {sorted(spec.targets)}")
    if spec.action_dim is not None and int(spec.action_dim) <= 0:
        raise ValueError(f"action_dim must be positive for {spec.name!r}")
    if spec.action_dim is not None and not spec.action_representations:
        raise ValueError(f"action_representations are required for {spec.name!r}")
    if spec.action_contract not in {None, JOINT_POSITION_ACTION_CONTRACT, CONTROL_COMMAND_ACTION_CONTRACT}:
        raise ValueError(f"Unsupported action contract for {spec.name!r}: {spec.action_contract!r}")
    if spec.normalized_gripper_indices and (
        spec.action_contract != JOINT_POSITION_ACTION_CONTRACT
        or spec.action_dim is None
        or any(type(index) is not int or not 0 <= index < spec.action_dim for index in spec.normalized_gripper_indices)
    ):
        raise ValueError(f"Invalid normalized gripper indices for {spec.name!r}")
    if key in _ADAPTERS:
        raise ValueError(f"Dataset adapter already registered: {spec.name!r}")
    _ADAPTERS[key] = spec


def _register_builtin_adapters() -> None:
    map_adapters = {
        "enactive_dit_n1": (
            "enactive_dit_n1_data_config:EnactiveDiTN1DataConfig",
            4,
            NAVIGATION_ACTION_REPRESENTATIONS,
            False,
            True,
        ),
        "enactive_n1": (
            "enactive_n1_data_config:EnactiveN1DataConfig",
            4,
            NAVIGATION_ACTION_REPRESENTATIONS,
            False,
            True,
        ),
        "enactive_n1_minti": (
            "enactive_n1_minti_data_config:EnactiveN1MintiDataConfig",
            4,
            NAVIGATION_ACTION_REPRESENTATIONS,
            False,
            True,
        ),
        "enactive_ce": (
            "enactive_ce_data_config:EnactiveCEDataConfig",
            4,
            NAVIGATION_ACTION_REPRESENTATIONS,
            True,
            True,
        ),
        "enactive_seg_ce": (
            "enactive_seg_ce_data_config:EnactiveSegCEDataConfig",
            4,
            NAVIGATION_ACTION_REPRESENTATIONS,
            True,
            True,
        ),
        "enactive_g1": ("enactive_g1_data_config:EnactiveG1DataConfig", 35, frozenset({ABSOLUTE_TARGET}), False, True),
        "droid": (
            "droid_data_config:DROIDDataConfig",
            8,
            frozenset({CHUNK_ANCHOR}),
            False,
            False,
        ),
    }
    for name, (loader, action_dim, representations, discrete_target, frame_history) in map_adapters.items():
        register_dataset_adapter(
            DatasetAdapterSpec(
                name=name,
                kind="trajectory",
                builder="canonical_map",
                supports_frame_blocks=True,
                storage="lerobot",
                execution="map",
                targets=frozenset({ACTION_TARGET}),
                action_dim=action_dim,
                action_representations=representations,
                supports_discrete_action_target=discrete_target,
                uses_frame_history=frame_history,
                implementation_key=name,
                implementation_loader="enactive.data.trajectory.map.data_configs." + loader,
            )
        )

    for name, implementation_key, action_dim, targets, discrete_target in (
        ("vln_ce_pose", "VLN_CE", 4, {ACTION_TARGET}, False),
        (
            "habitat_discrete_pose",
            "HABITAT_POSE_ONLY",
            4,
            {ACTION_TARGET, HIGH_POLICY_TEXT_TARGET},
            True,
        ),
        ("continuous_pose", "CONTINUOUS_POSE_ONLY", 4, {ACTION_TARGET}, False),
        ("isaac_matrix_pose", "ISAAC_MATRIX_POSE", 4, {ACTION_TARGET}, False),
        ("point_goal_pose", "POINT_NAV_POSE_ONLY", 4, {ACTION_TARGET}, True),
    ):
        register_dataset_adapter(
            DatasetAdapterSpec(
                name=name,
                kind="trajectory",
                builder="canonical_sharded",
                uses_frame_history=True,
                storage="lerobot",
                execution="sharded",
                targets=frozenset(targets),
                action_dim=action_dim,
                action_representations=NAVIGATION_ACTION_REPRESENTATIONS,
                supports_discrete_action_target=discrete_target,
                implementation_key=implementation_key,
            )
        )

    for name, action_dim, loader, representations, action_contract, gripper_indices, partial_episodes in (
        (
            "libero_joint_action",
            7,
            "enactive.data.trajectory.libero:build_libero_trajectory_data",
            frozenset({STEP_DELTA}),
            None,
            (),
            True,
        ),
        (
            "maniskill_joint_action",
            8,
            "enactive.data.trajectory.maniskill:build_maniskill_trajectory_data",
            frozenset({STEP_DELTA}),
            CONTROL_COMMAND_ACTION_CONTRACT,
            (),
            True,
        ),
        (
            "manufacet_eef_action",
            7,
            "enactive.data.trajectory.manufacet_builder:build_manufacet_trajectory_data",
            frozenset({ABSOLUTE_TARGET}),
            CONTROL_COMMAND_ACTION_CONTRACT,
            (),
            False,
        ),
        (
            "joint_position",
            14,
            "enactive.data.trajectory.joint_position:build_joint_position_trajectory_data",
            JOINT_POSITION_ACTION_REPRESENTATIONS,
            JOINT_POSITION_ACTION_CONTRACT,
            (),
            True,
        ),
        (
            "joint_position_15d",
            15,
            "enactive.data.trajectory.joint_position:build_joint_position_trajectory_data",
            JOINT_POSITION_ACTION_REPRESENTATIONS,
            JOINT_POSITION_ACTION_CONTRACT,
            (7, 14),
            True,
        ),
        (
            "joint_position_20d",
            20,
            "enactive.data.trajectory.joint_position:build_joint_position_trajectory_data",
            JOINT_POSITION_ACTION_REPRESENTATIONS,
            JOINT_POSITION_ACTION_CONTRACT,
            (),
            True,
        ),
        (
            "joint_position_7d",
            7,
            "enactive.data.trajectory.joint_position:build_joint_position_trajectory_data",
            JOINT_POSITION_ACTION_REPRESENTATIONS,
            JOINT_POSITION_ACTION_CONTRACT,
            (6,),
            True,
        ),
    ):
        register_dataset_adapter(
            DatasetAdapterSpec(
                name=name,
                kind="trajectory",
                builder="physical_map",
                supports_frame_blocks=True,
                supports_partial_episodes=partial_episodes,
                storage="lerobot",
                execution="map",
                targets=frozenset({ACTION_TARGET}),
                action_dim=action_dim,
                action_representations=representations,
                action_contract=action_contract,
                normalized_gripper_indices=gripper_indices,
                implementation_key=name,
                implementation_loader=loader,
            )
        )

    register_dataset_adapter(
        DatasetAdapterSpec(
            name="dagger_replay",
            kind="trajectory",
            builder="dagger_replay",
            uses_frame_history=True,
            storage="jsonl",
            execution=None,
            targets=frozenset({ACTION_TARGET}),
            action_dim=4,
            action_representations=NAVIGATION_ACTION_REPRESENTATIONS,
            implementation_key="dagger_jsonl",
        )
    )
    register_dataset_adapter(
        DatasetAdapterSpec(
            name="vqa_jsonl",
            kind="vqa",
            builder="vqa",
            storage="jsonl",
            execution="map",
            targets=frozenset({LANGUAGE_TARGET}),
            action_dim=None,
        )
    )
    register_dataset_adapter(
        DatasetAdapterSpec(
            name="smoke_navigation",
            kind="trajectory",
            builder="fixture",
            storage="jsonl",
            execution="map",
            targets=frozenset({ACTION_TARGET}),
            action_dim=4,
            action_representations=NAVIGATION_ACTION_REPRESENTATIONS,
        )
    )


def _ensure_sharded_adapters_loaded() -> None:
    global _SHARDED_ADAPTERS_LOADED, _SHARDED_ADAPTERS_LOADING
    if _SHARDED_ADAPTERS_LOADED or _SHARDED_ADAPTERS_LOADING:
        return
    _SHARDED_ADAPTERS_LOADING = True
    try:
        importlib.import_module("enactive.data.trajectory.sharded.data_types")
        _SHARDED_ADAPTERS_LOADED = True
    finally:
        _SHARDED_ADAPTERS_LOADING = False


def list_dataset_adapters() -> tuple[str, ...]:
    return tuple(sorted(spec.name for spec in _ADAPTERS.values()))


def get_dataset_adapter(name: object) -> DatasetAdapterSpec:
    key = str(name).strip().lower()
    try:
        return _ADAPTERS[key]
    except KeyError as exc:
        raise ValueError(f"Unknown dataset adapter {name!r}. Available: {', '.join(list_dataset_adapters())}") from exc


def _adapter_for_implementation_key(name: object) -> DatasetAdapterSpec:
    key = str(name).strip().lower()
    matches = [spec for spec in _ADAPTERS.values() if str(spec.implementation_key or "").strip().lower() == key]
    if len(matches) != 1:
        raise ValueError(f"Unknown or ambiguous dataset implementation key {name!r}")
    return matches[0]


def get_adapter_implementation(name: object, *, builder: str):
    try:
        spec = get_dataset_adapter(name)
    except ValueError:
        spec = _adapter_for_implementation_key(name)
    if spec.builder != builder:
        raise ValueError(f"Dataset adapter {spec.name!r} uses builder={spec.builder!r}, not {builder!r}")
    if spec.implementation is None and spec.implementation_loader:
        module_name, attribute = spec.implementation_loader.split(":", 1)
        implementation = getattr(importlib.import_module(module_name), attribute)
        _ADAPTERS[spec.name.lower()] = replace(spec, implementation=implementation)
    elif spec.implementation is None and spec.builder == "canonical_sharded":
        _ensure_sharded_adapters_loaded()
    resolved = get_dataset_adapter(spec.name)
    if resolved.implementation is None:
        raise ValueError(f"Dataset adapter {resolved.name!r} has no registered implementation")
    return resolved.implementation


def register_adapter_implementation(implementation_key: str, implementation: Any) -> None:
    spec = _adapter_for_implementation_key(implementation_key)
    if spec.implementation is not None:
        raise ValueError(f"Dataset adapter implementation already registered: {spec.name!r}")
    _ADAPTERS[spec.name.lower()] = replace(spec, implementation=implementation)


def validate_dataset_source(entry: dict) -> DatasetAdapterSpec:
    width_fields = sorted(DATA_ACTION_WIDTH_FIELDS.intersection(entry))
    if width_fields:
        raise ValueError(f"Remove source field(s) {width_fields}. The registered adapter determines action width")
    retired = {"glob": "include", "metadata": None, "hist_action_horizon": None, "forward_keep_rate": None}
    for field, replacement in retired.items():
        if field in entry:
            migration = f"use {replacement}" if replacement else "remove it from the source"
            raise ValueError(f"datasets[].{field} is retired. Please {migration}")
    forbidden = {
        "kind",
        "profile",
        "storage",
        "execution",
        "supervision",
        "type",
        "weight",
        "interleave_weight",
        "sampling_weight",
        "sample_kind",
    }
    present = sorted(forbidden.intersection(entry))
    if present:
        raise ValueError(
            "Dataset source contains retired implementation fields "
            f"{present}; use only adapter/path plus semantic source options"
        )
    unknown = sorted(set(entry) - DATASET_SOURCE_ALLOWED_FIELDS)
    if unknown:
        raise ValueError(
            f"Dataset source contains unsupported field(s) {unknown}; "
            "fix the field name or extend the registered source contract"
        )
    if not entry.get("path"):
        raise ValueError(f"Dataset sources require 'path': {entry}")
    adapter = get_dataset_adapter(entry.get("adapter"))
    if adapter.kind == "vqa":
        inactive = set(entry) - _COMMON_SOURCE_FIELDS - _VQA_SOURCE_FIELDS
    else:
        inactive = set(entry) & _VQA_SOURCE_FIELDS
        if adapter.builder != "canonical_sharded":
            inactive.update(_SHARDED_SOURCE_FIELDS.intersection(entry))
        if adapter.builder != "dagger_replay" and "correction_only" in entry:
            inactive.add("correction_only")
        if not adapter.supports_partial_episodes and "require_all_episodes" in entry:
            inactive.add("require_all_episodes")
    if inactive:
        raise ValueError(f"Adapter {adapter.name!r} does not consume source field(s) {sorted(inactive)}")
    if "require_all_episodes" in entry and type(entry["require_all_episodes"]) is not bool:
        raise ValueError("require_all_episodes must be a boolean")
    if "action_reference_frame" in entry and (
        adapter.action_contract != JOINT_POSITION_ACTION_CONTRACT or entry["action_reference_frame"] not in ("robot", "master")
    ):
        raise ValueError("datasets[].action_reference_frame requires a joint-position adapter and robot or master")
    if "shuffle_block_frames" in entry and (
        not adapter.supports_frame_blocks
        or type(entry["shuffle_block_frames"]) is not int
        or entry["shuffle_block_frames"] < 1
    ):
        raise ValueError("shuffle_block_frames requires a positive integer and a frame-indexed map source")
    capability_fields = {"normalization_arithmetic", "supervise_repeated_action_tail"}
    if capability_fields.intersection(entry) and adapter.action_contract != CONTROL_COMMAND_ACTION_CONTRACT:
        raise ValueError(
            "Explicit normalization arithmetic and repeated-tail supervision require a control-command adapter"
        )
    if "normalization_arithmetic" in entry and entry["normalization_arithmetic"] not in NORMALIZATION_ARITHMETICS:
        raise ValueError(f"normalization_arithmetic must be {' or '.join(NORMALIZATION_ARITHMETICS)}")
    if "supervise_repeated_action_tail" in entry and type(entry["supervise_repeated_action_tail"]) is not bool:
        raise ValueError("supervise_repeated_action_tail must be a boolean")
    if adapter.action_contract == CONTROL_COMMAND_ACTION_CONTRACT:
        if "delta_action_mask" in entry:
            raise ValueError("Recorded controller commands do not accept an additional delta_action_mask")
    return adapter


def validate_data_joint_coordinates(config: dict, entry: dict, adapter: DatasetAdapterSpec) -> None:
    if "joint_action_coordinates" not in config:
        return
    from enactive.core.common.joint_action import openpi_bimanual_joint_delta_mask, validate_joint_coordinate_axes

    if adapter.action_contract != JOINT_POSITION_ACTION_CONTRACT or adapter.action_dim is None:
        raise ValueError("joint_action_coordinates requires joint-position Data sources")
    mask = None
    if config.get("trajectory_representation") == CHUNK_ANCHOR:
        mask = entry.get("delta_action_mask")
        if mask is None:
            mask = openpi_bimanual_joint_delta_mask(adapter.action_dim)
    validate_joint_coordinate_axes(config["joint_action_coordinates"], action_dim=adapter.action_dim,
                                   reference_frame=entry.get("action_reference_frame"), delta_mask=mask)


def source_frame_block_size(entries: list[dict]) -> int | None:
    """Return the selected block size for the shared epoch order."""
    size = entries[0].get("shuffle_block_frames") if entries else None
    if any(entry.get("shuffle_block_frames") != size for entry in entries):
        raise ValueError("All sources sharing a frame sampler must specify the same shuffle_block_frames")
    return size


def source_target_capabilities(entry: dict) -> frozenset[str]:
    return get_dataset_adapter(entry.get("adapter")).targets


_register_builtin_adapters()


__all__ = [
    "ACTION_TARGET",
    "DATA_CONFIG_ALLOWED_FIELDS",
    "DATASET_SOURCE_ALLOWED_FIELDS",
    "DATASET_TARGETS",
    "VQA_CONFIG_ALLOWED_FIELDS",
    "DatasetAdapterSpec",
    "HIGH_POLICY_TEXT_TARGET",
    "LANGUAGE_TARGET",
    "JOINT_POSITION_ACTION_CONTRACT",
    "CONTROL_COMMAND_ACTION_CONTRACT",
    "get_adapter_implementation",
    "get_dataset_adapter",
    "list_dataset_adapters",
    "register_adapter_implementation",
    "register_dataset_adapter",
    "source_target_capabilities",
    "source_frame_block_size",
    "validate_dataset_source",
]
