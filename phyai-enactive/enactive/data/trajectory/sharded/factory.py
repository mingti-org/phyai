"""Build the sharded implementation selected by public dataset adapters.

Human-authored configs use ``datasets[].adapter + path``. This module resolves
the adapter's private implementation key and builds a finite, exhaustive epoch.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from enactive.core.common.understander_image_resolution import understander_image_metadata
from enactive.core.config.yaml_io import read_yaml_mapping
from enactive.data.common.canonical import canonical_action_config_from_traj_align
from enactive.data.common.understander_multiview import understander_multiview_metadata
from enactive.data.adapters import get_dataset_adapter
from enactive.core.common.spatial_sampling import resolve_sampling_rule
from enactive.data.common.mixtures import (
    normalize_sampling_mode,
    sharded_sampler_option_errors,
    source_sample_fraction,
)

from .dataset import MixtureDataset, ShardedEpisodeDataset
from .embodiments import EmbodimentId, parse_embodiment
from .episode_loader import LeRobotEpisodeLoader
from .registry import get_dataset_type
from .sequence import TrajectorySequenceConfig, parse_sequence_config
from .transforms.base import Transform

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config dataclasses
# ---------------------------------------------------------------------------


@dataclass
class DatasetConfig:
    """单个数据集条目的配置。"""
    path: str
    adapter: str
    dataset_type: str
    step_selection: str = "all"
    step_index_path: str | None = None
    norm_stats_path: str | None = None
    navigation_task: str | None = None
    key_action_horizon: int | None = None
    # Per-dataset trajectory-alignment override (meters). None=inherit global.
    #   <0 = off; 0 = auto target; >0 = align to that length.
    traj_align_length_m: float | None = None
    # Per-dataset instruction override. When set, the language instruction is
    # force-replaced with this sentence (e.g. exploration data without a goal).
    default_instruction: str | None = None
    # Per-dataset assistant reasoning column override. None=inherit global.
    cot_source_key: str | None = None
    # Per-dataset decel zone override (meters; 0=uniform). None=inherit global.
    decel_zone_m: float | None = None
    # Per-dataset forward-subsample keep rate (0..1; 1=keep all=off). None=inherit global.
    forward_keep_rate: float | None = None
    sample_fraction: float = 1.0


@dataclass
class MixtureConfig:
    """完整的数据集混合配置。"""
    datasets: list[DatasetConfig]
    shard_size: int = 2048
    shuffle: bool = True
    seed: int = 42
    group_by_length: bool = False
    length_group_bucket_count: int = 64
    # Interleave samples from child datasets before DataLoader batching. Enabled
    # by default to avoid source-pure/same-episode local batches.
    batch_mixing: dict[str, Any] | bool | None = True
    canonical_sampling_rule: str = "arc_length_v1"
    # Global trajectory-alignment target (meters): <0 off, 0 auto, >0 explicit.
    traj_align_length_m: float | None = None
    # Within decel_zone_m of the goal the forward step decelerates toward ~0
    # (smooth stop, Qwen-RobotNav style); uniform cruising beyond. Default 1.5m ON
    # (== one canonical window); set ``decel_zone_m: 0`` to opt out (uniform
    # baseline). Mid-episode unchanged.
    decel_zone_m: float = 1.5
    # understander image width/resolution. 480 keeps the current 270x480 path.
    understander_image_resolution: int | str | dict | list | tuple | None = None
    # Optional current multi-view prompt images for understander/VLM input.
    understander_multiview: dict | bool | None = None
    # Raw LeRobot extra column used as the assistant CoT/reasoning target.
    # Defaults to extra.cot; set to extra.cot2 for structured COT ablations.
    cot_source_key: str = "extra.cot"
    # Forward-action subsampling: keep only this fraction of samples whose
    # IMMEDIATE action is FORWARD, to rebalance the action distribution toward
    # STOP/turn (Qwen-RobotNav §4.2.1). 1.0 = off (no-op, keep all); paper 0.45.
    # Exhaustive epochs require 1.0 so length and consumed sample counts match.
    forward_keep_rate: float = 1.0
    sampling_mode: str = "exhaustive"
    sequence: TrajectorySequenceConfig | None = None


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------


def load_config(source: str | Path | dict) -> MixtureConfig:
    """从 yaml/json 文件路径或 dict 加载配置。

    Args:
        source: yaml 文件路径、json 文件路径、或已解析的 dict。

    Returns:
        MixtureConfig 实例。
    """
    if isinstance(source, dict):
        raw = source
    else:
        path = Path(source)
        raw = json.loads(path.read_text(encoding="utf-8")) if path.suffix == ".json" else read_yaml_mapping(path)

    return _parse_config(raw)


def _parse_config(raw: dict[str, Any]) -> MixtureConfig:
    """将 dict 解析为 MixtureConfig。"""
    if "datasets" not in raw:
        raise ValueError("Config must contain 'datasets' key")
    if "max_steps" in raw:
        raise ValueError(
            "data.max_steps is retired; epoch length is derived from source sizes. "
            "Use runtime training.max_steps for an explicit short run."
        )

    sharded_errors = sharded_sampler_option_errors(raw, has_sharded_reader=True)
    if sharded_errors:
        raise ValueError("; ".join(sharded_errors.values()))
    sampling_mode = normalize_sampling_mode(raw.get("sampling"))
    sequence = parse_sequence_config(raw.get("sequence"))
    datasets = []
    for entry in raw["datasets"]:
        if "forward_keep_rate" in entry:
            raise ValueError("datasets[].forward_keep_rate is retired. Exhaustive epochs include all forward steps")
        adapter = get_dataset_adapter(entry.get("adapter"))
        if adapter.builder != "canonical_sharded" or adapter.implementation_key is None:
            raise ValueError(
                f"Sharded trajectory source requires a canonical_sharded adapter: {entry}"
            )
        ds_type = str(adapter.implementation_key)
        step_selection = str(entry.get("step_selection", "all")).strip().lower()
        if step_selection not in {"all", "stop"}:
            raise ValueError(
                f"Unsupported step_selection={step_selection!r}; expected 'all' or 'stop'"
            )
        step_index_path = entry.get("step_index_path")
        if "step_index_path" in entry:
            if not isinstance(step_index_path, str) or not step_index_path.strip():
                raise ValueError("step_index_path must be a nonempty path")
            if step_selection != "all" or source_sample_fraction(entry) != 1.0:
                raise ValueError("step_index requires step_selection=all and sample_fraction=1")
        if sequence is not None:
            if step_selection != "all":
                raise ValueError("trajectory sequence mode requires step_selection='all'")
            if entry.get("step_index_path") is not None:
                raise ValueError("trajectory sequence mode does not support step_index_path")
        datasets.append(DatasetConfig(
            path=entry["path"],
            adapter=adapter.name,
            dataset_type=ds_type,
            step_selection=step_selection,
            step_index_path=step_index_path,
            norm_stats_path=entry.get("norm_stats_path"),
            navigation_task=entry.get("navigation_task"),
            key_action_horizon=(
                int(entry["key_action_horizon"])
                if entry.get("key_action_horizon") is not None
                else None
            ),
            traj_align_length_m=(
                float(entry["traj_align_length_m"])
                if entry.get("traj_align_length_m") is not None
                else None
            ),
            default_instruction=(
                str(entry["default_instruction"])
                if entry.get("default_instruction") is not None
                else None
            ),
            cot_source_key=(
                str(entry["cot_source_key"])
                if entry.get("cot_source_key") is not None
                else None
            ),
            decel_zone_m=(
                float(entry["decel_zone_m"])
                if entry.get("decel_zone_m") is not None
                else None
            ),
            sample_fraction=source_sample_fraction(entry),
        ))

    return MixtureConfig(
        datasets=datasets,
        shard_size=raw.get("shard_size", 2048),
        shuffle=bool(raw.get("shuffle", True)),
        seed=int(raw.get("seed", 42)),
        group_by_length=raw.get("group_by_length", False),
        length_group_bucket_count=raw.get("length_group_bucket_count", 64),
        batch_mixing=raw.get("batch_mixing", True),
        traj_align_length_m=(
            float(raw["traj_align_length_m"])
            if raw.get("traj_align_length_m") is not None
            else None
        ),
        understander_image_resolution=raw.get("understander_image_resolution"),
        understander_multiview=raw.get("understander_multiview"),
        cot_source_key=str(raw.get("cot_source_key", "extra.cot")),
        decel_zone_m=float(raw.get("decel_zone_m", 1.5)),
        canonical_sampling_rule=resolve_sampling_rule(raw.get("canonical_sampling_rule", "arc_length_v1"))["version"],
        sampling_mode=sampling_mode,
        sequence=sequence,
    )


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def build_dataset(
    config: MixtureConfig | str | Path | dict,
    rank: int = 0,
    world_size: int = 1,
    transform_metadata: dict[str, Any] | None = None,
    group_by_length: bool | None = None,
    length_group_bucket_count: int | None = None,
    *,
    emit_discrete_action_target: bool = False,
    local_batch_size: int = 0,
    eval_mode: bool = False,
) -> MixtureDataset:
    """从配置一行构建 MixtureDataset。

    Args:
        config: MixtureConfig、yaml/json 文件路径、或 dict。
        rank: DDP rank。
        world_size: DDP world size。
        transform_metadata: runtime metadata injected into Transform instances.
        local_batch_size: DataLoader batch size used for worker partitioning.
        eval_mode: use deterministic evaluation behavior for source transforms.

    Returns:
        可直接用于 DataLoader 的 MixtureDataset。
    """
    if not isinstance(config, MixtureConfig):
        config = load_config(config)
    if group_by_length is not None:
        config.group_by_length = bool(group_by_length)
    if length_group_bucket_count is not None:
        config.length_group_bucket_count = max(1, int(length_group_bucket_count))

    _tm = dict(transform_metadata or {})
    _tm.setdefault("canonical_sampling_rule", config.canonical_sampling_rule)
    _tm.setdefault("decel_zone_m", config.decel_zone_m)
    for key, value in understander_image_metadata(config.understander_image_resolution).items():
        if config.understander_image_resolution is None:
            _tm.setdefault(key, value)
        else:
            _tm[key] = value
    if config.understander_multiview is not None:
        _tm.update(understander_multiview_metadata(config.understander_multiview))
    if config.cot_source_key:
        _tm["cot_source_key"] = str(config.cot_source_key)
    transform_metadata = _tm

    # Standalone desugar of the global traj_align_length_m knob. The training
    # The VLA data facade injects a fully resolved canonical_action (including auto
    # target); only fill it here when absent so we never clobber that.
    if config.traj_align_length_m is not None:
        if "canonical_action" not in _tm:
            v = float(config.traj_align_length_m)
            if v >= 0:
                ca: dict[str, Any] = {"enabled": True}
                if v > 0:
                    ca["target_path_length_m"] = v
                ca["decel_zone_m"] = float(config.decel_zone_m)
                ca["sampling_rule"] = resolve_sampling_rule(config.canonical_sampling_rule)
                _tm["canonical_action"] = ca
                transform_metadata = _tm

    datasets: list[ShardedEpisodeDataset] = []

    for i, ds_cfg in enumerate(config.datasets):
        item_metadata = _per_dataset_transform_metadata(ds_cfg, transform_metadata)
        ds_type_config = _resolve_dataset_type_config(
            ds_cfg, transform_metadata, emit_discrete_action_target=emit_discrete_action_target,
        )

        loader = LeRobotEpisodeLoader(ds_cfg.path)

        # auto-detect norm_stats_path: {dataset_path}/meta/enactive_norm_stats.json
        norm_stats_path = ds_cfg.norm_stats_path
        if item_metadata.get("navigation_normalization") is not None:
            from enactive.core.common.navigation_normalization import NavigationNormalization
            table = NavigationNormalization.from_dict(item_metadata["navigation_normalization"])
            selection = item_metadata.get("navigation_selections", {}).get(ds_cfg.navigation_task)
            selected_task = selection["normalization_task"] if selection else ds_cfg.navigation_task
            item_metadata["normalization_task"] = selected_task
            item_metadata["norm_stats"] = table[selected_task].data_statistics()
            norm_stats_path = None
        elif norm_stats_path is None:
            auto_path = Path(ds_cfg.path) / "meta" / "enactive_norm_stats.json"
            if auto_path.exists():
                norm_stats_path = str(auto_path)
                logger.debug(f"Auto-detected norm_stats: {norm_stats_path}")

        forward_keep_rate = (
            ds_cfg.forward_keep_rate
            if ds_cfg.forward_keep_rate is not None
            else config.forward_keep_rate
        )
        if float(forward_keep_rate) != 1.0:
            raise ValueError(
                "forward_keep_rate is incompatible with exhaustive epochs; "
                "use 1.0 so dataset length and consumed samples stay exact"
            )

        ds = ShardedEpisodeDataset(
            loader=loader,
            step_extractor=ds_type_config.train_extractor,
            embodiment_id=ds_type_config.embodiment_id,
            transforms=ds_type_config.train_transforms,
            norm_stats_path=norm_stats_path,
            shard_size=config.shard_size,
            shuffle=config.shuffle,
            seed=config.seed + i,
            rank=rank,
            world_size=world_size,
            group_by_length=config.group_by_length,
            length_group_bucket_count=config.length_group_bucket_count,
            step_selection=ds_cfg.step_selection,
            step_index_path=ds_cfg.step_index_path,
            sequence_config=config.sequence,
            sample_fraction=ds_cfg.sample_fraction,
            transform_metadata=item_metadata,
            forward_keep_rate=float(forward_keep_rate),
            local_batch_size=local_batch_size,
        )
        if eval_mode:
            for transform in ds.transforms:
                if isinstance(transform, Transform):
                    transform.training = False
        datasets.append(ds)

        logger.debug(
            f"Built dataset [{i}]: path={ds_cfg.path}, "
            f"type={ds_cfg.dataset_type}, "
            f"episodes={loader.num_episodes}, "
            f"steps={int(loader.episode_lengths.sum())}, "
            f"sample_fraction={ds_cfg.sample_fraction}, "
            f"step_selection={ds_cfg.step_selection}, "
            f"group_by_length={config.group_by_length}"
        )

    mixture = MixtureDataset(
        datasets=datasets,
        seed=config.seed,
        batch_mixing=config.batch_mixing,
        local_batch_size=local_batch_size,
        sampling_mode=config.sampling_mode,
    )

    logger.info(
        f"Built MixtureDataset: {len(datasets)} datasets, "
        f"per_rank_epoch_samples={len(mixture)}, "
        f"sampling={mixture.sampling_contract()}"
    )
    return mixture


def _per_dataset_transform_metadata(ds_cfg: DatasetConfig, transform_metadata: dict[str, Any] | None) -> dict[str, Any]:
    """Apply per-dataset ``traj_align_length_m`` override onto the global metadata.

    ds_cfg.traj_align_length_m: None=inherit global; <0=disable alignment for this
    dataset (TrajectoryInterpolate, no arc-length truncation); 0=align with the
    inherited (globally auto-resolved) target; >0=align to that explicit length.
    Desugars to the internal ``canonical_action`` dict consumed downstream.
    """
    metadata = dict(transform_metadata or {})
    if metadata.get("navigation_normalization") is not None:
        metadata["navigation_task"] = ds_cfg.navigation_task
    if ds_cfg.cot_source_key is not None:
        metadata["cot_source_key"] = str(ds_cfg.cot_source_key)
    canonical = dict(metadata.get("canonical_action") or {})
    if ds_cfg.traj_align_length_m is not None:
        override = canonical_action_config_from_traj_align(ds_cfg.traj_align_length_m)
        if override is None:
            metadata.pop("canonical_action", None)
            return metadata
        canonical.update(override)
        if "sampling_rule" not in canonical:
            canonical["sampling_rule"] = resolve_sampling_rule(metadata.get("canonical_sampling_rule", "arc_length_v1"))
    if canonical.get("enabled"):
        if ds_cfg.decel_zone_m is not None:
            canonical["decel_zone_m"] = float(ds_cfg.decel_zone_m)
        elif "decel_zone_m" in metadata:
            canonical.setdefault("decel_zone_m", metadata["decel_zone_m"])
        metadata["canonical_action"] = canonical
    return metadata


def _resolve_dataset_type_config(
    ds_cfg: DatasetConfig, transform_metadata: dict[str, Any] | None, *,
    emit_discrete_action_target: bool = False,
):
    return _resolve_base_dataset_type_config(
        ds_cfg, transform_metadata, emit_discrete_action_target=emit_discrete_action_target,
    )


def _resolve_base_dataset_type_config(
    ds_cfg: DatasetConfig,
    transform_metadata: dict[str, Any] | None,
    *,
    emit_discrete_action_target: bool = False,
):
    """Return a dataset type config, applying runtime overrides where supported."""
    metadata = _per_dataset_transform_metadata(ds_cfg, transform_metadata)
    action_horizon = metadata.get("action_horizon")
    understander_memory_size = metadata.get("understander_memory_size")
    understander_sampling = metadata.get("understander_sampling")
    key_action_horizon = ds_cfg.key_action_horizon

    if ds_cfg.dataset_type == "VLN_CE" and (
        action_horizon is not None
        or key_action_horizon is not None
        or understander_memory_size is not None
        or understander_sampling is not None
        or metadata.get("understander_multiview") is not None
    ):
        from .data_types.vln_ce import make_vln_ce_dataset_type_config

        return make_vln_ce_dataset_type_config(
            action_horizon=int(action_horizon or 32),
            key_action_horizon=int(key_action_horizon or 8),
            understander_memory_size=int(understander_memory_size or 4),
            understander_sampling=understander_sampling,
            transform_metadata=metadata,
        )
    pose_only_natures = {
        "HABITAT_POSE_ONLY": "discrete",
        "CONTINUOUS_POSE_ONLY": "continuous",
        "ISAAC_MATRIX_POSE": "continuous",
        "POINT_NAV_POSE_ONLY": "point_nav",
    }
    emit_discrete_action_target = (
        emit_discrete_action_target and get_dataset_adapter(ds_cfg.adapter).supports_discrete_action_target
    )
    if ds_cfg.dataset_type in pose_only_natures and (
        emit_discrete_action_target
        or action_horizon is not None
        or key_action_horizon is not None
        or understander_memory_size is not None
        or understander_sampling is not None
        or metadata.get("canonical_action") is not None
        or metadata.get("understander_multiview") is not None
        or ds_cfg.default_instruction is not None
    ):
        from .data_types._pose_common import make_pose_only_dataset_type_config
        from .data_types.point_nav_pose_only import make_point_nav_pose_only_dataset_type_config

        # Trajectory alignment (canonical) drives the dynamic look-ahead window:
        # when aligning to a fixed arc length, extend the raw window adaptively;
        # when off, the nature decides the align-off fallback (discrete=interpolate,
        # continuous=raw frames).
        canonical_enabled = bool(
            isinstance(metadata.get("canonical_action"), dict)
            and metadata["canonical_action"].get("enabled", False)
        )
        common_kwargs = {
            "action_horizon": int(action_horizon or 32),
            "key_action_horizon": int(key_action_horizon or 8),
            "dynamic_pose_window": canonical_enabled,
            "understander_memory_size": int(understander_memory_size or 4),
            "understander_sampling": understander_sampling,
            "transform_metadata": metadata,
        }
        if ds_cfg.dataset_type == "POINT_NAV_POSE_ONLY":
            return make_point_nav_pose_only_dataset_type_config(
                emit_discrete_action_target=emit_discrete_action_target, **common_kwargs,
            )
        if ds_cfg.dataset_type == "ISAAC_MATRIX_POSE":
            from .data_types.isaac_matrix_pose import make_isaac_matrix_pose_config
            return make_isaac_matrix_pose_config(default_instruction=ds_cfg.default_instruction, **common_kwargs)
        return make_pose_only_dataset_type_config(
            nature=pose_only_natures[ds_cfg.dataset_type],
            emit_discrete_action_target=emit_discrete_action_target,
            default_instruction=ds_cfg.default_instruction,
            **common_kwargs,
        )

    return get_dataset_type(ds_cfg.dataset_type)


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import os
    import tempfile
    import time

    import yaml

    # 触发注册
    from enactive.data.trajectory.sharded import data_types as _data_types  # noqa: F401

    DATA_PATH = os.environ.get("ENACTIVE_SMOKE_DATA_PATH")
    if not DATA_PATH:
        raise SystemExit("Set ENACTIVE_SMOKE_DATA_PATH to a LeRobot VLN-CE dataset root.")

    # --- 1. 从 dict 构建 ---
    print("--- build_dataset from dict ---")
    config_dict = {
        "datasets": [
            {
                "path": DATA_PATH,
                "adapter": "vln_ce_pose",
            },
        ],
        "shard_size": 256,
    }
    ds = build_dataset(config_dict)
    t0 = time.time()
    count = 0
    for step in ds:
        count += 1
        if count == 1:
            print(f"  keys: {list(step.keys())}")
            print(f"  embodiment_id: {step['embodiment_id']}")
    elapsed = time.time() - t0
    print(f"  {count} steps in {elapsed:.2f}s")
    assert count == len(ds)

    # --- 2. 从 yaml 文件构建 ---
    print("\n--- build_dataset from yaml ---")
    yaml_content = {
        "datasets": [
            {
                "path": DATA_PATH,
                "adapter": "vln_ce_pose",
            },
            {
                "path": DATA_PATH,
                "adapter": "vln_ce_pose",
            },
        ],
        "shard_size": 256,
        "seed": 0,
    }
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", delete=False
    ) as f:
        yaml.dump(yaml_content, f)
        yaml_path = f.name
    ds2 = build_dataset(yaml_path)
    t0 = time.time()
    count = 0
    for step in ds2:
        count += 1
    elapsed = time.time() - t0
    print(f"  {count} steps in {elapsed:.2f}s")
    assert count == len(ds2)

    # --- 3. load_config ---
    print("\n--- load_config ---")
    cfg = load_config(config_dict)
    print(f"  datasets: {len(cfg.datasets)}")
    print(f"  adapter: {cfg.datasets[0].adapter}")

    # --- 4. 第二个 adapter config ---
    print("\n--- second adapter config ---")
    second_dict = {
        "datasets": [
            {"path": DATA_PATH, "adapter": "vln_ce_pose"},
        ],
        "shard_size": 256,
    }
    cfg_second = load_config(second_dict)
    assert cfg_second.datasets[0].adapter == "vln_ce_pose"
    ds3 = build_dataset(second_dict)
    count = sum(1 for _ in ds3)
    assert count == len(ds3)
    print(f"  {count} steps: PASS")

    # --- 5. parse_embodiment ---
    print("\n--- parse_embodiment ---")
    assert parse_embodiment("DRONE") == EmbodimentId.DRONE
    assert parse_embodiment(0) == EmbodimentId.DRONE
    assert parse_embodiment(EmbodimentId.DRONE) == EmbodimentId.DRONE
    print("  PASS")

    print("\n=== All smoke tests passed ===")
