"""Shared builders for pose-only LeRobot dataset types (split by data *nature*).

This module is a leading-underscore helper, so the data_types auto-scan skips it
(it registers nothing). The two concrete types live in their own files and call
``make_pose_only_dataset_type_config(nature=...)`` here:
- ``habitat_pose_only.py``    -> ``HABITAT_POSE_ONLY`` (nature="discrete")
- ``continuous_pose_only.py`` -> ``CONTINUOUS_POSE_ONLY`` (nature="continuous")

All datasets under ``datasets/upload`` expose a 7D world pose
``observation.state`` plus one or more RGB videos; the model target is derived
from the state trajectory. Two natures need different *align-off* handling:

- ``HABITAT_POSE_ONLY`` (discrete: VLN-CE / GOAT / Habitat-Web / OVON): grid-like
  discrete actions. With alignment off, a ``key_action_horizon`` raw window is
  upsampled to ``action_horizon`` via ``TrajectoryInterpolate`` (8->16 smoothing).
- ``CONTINUOUS_POSE_ONLY`` (continuous real: recon / sacson / sekai / tartan /
  aria): already-smooth trajectories. With alignment off, the raw
  ``action_horizon`` frames are taken directly (no interpolation), preserving
  native detail and length.

Orthogonal config axes (not encoded in dataset_type):
- trajectory alignment -> ``traj_align_length_m`` (desugared to canonical_action
  + dynamic_pose_window). When on, BOTH natures use the same canonical arc-length
  resampling, so the nature only matters when alignment is off.
- instruction handling -> ``default_instruction`` (per-dataset). When set, the
  language instruction is force-replaced with that sentence.
"""

from __future__ import annotations

from dataclasses import dataclass

from enactive.core.common.spatial_sampling import spatial_window_bounds
from enactive.data.common.canonical import (
    resolved_canonical_history_target_path_length_m,
    resolved_canonical_sampling_rule,
)

from ..embodiments import EmbodimentId
from ..episode_loader import EpisodeData
from ..registry import DatasetTypeConfig
from ..step_extractor import FieldExtractor, FieldSpec, IndicesFn, offset, understander_sampling_indices
from ..transforms import (
    AssembleCurrentViewImagesTransform,
    AssembleCollatorTransform,
    CanonicalSpatialTrajectoryTransform,
    ComputeDiscreteActionTargetTransform,
    DefaultInstructionTransform,
    HighPolicyTargetTransform,
    JsonTaskInstructionTransform,
    NormalizeTransform,
    PoseConversionTransform,
    RelativePoseTransform,
    SaveRawFieldsTransform,
    TrajectoryInterpolateTransform,
    TrajectoryRepresentationTransform,
    VisualMemoryPoseTransform,
    VideoColorJitterTransform,
    VideoCropTransform,
    VideoResizeTransform,
)
from enactive.data.common.discrete_action import (
    discrete_action_forward_threshold_m,
    discrete_action_positive_yaw_action,
    discrete_action_turn_threshold_deg,
)
from enactive.data.common.understander_multiview import (
    normalize_understander_multiview_config,
    understander_current_view_field_name,
    understander_primary_view_source,
)


DEFAULT_EXPLORATION_INSTRUCTION = "Explore the environment autonomously without a specified target."

DISCRETE = "discrete"
CONTINUOUS = "continuous"


def _validate_nature(nature: str) -> str:
    if nature not in (DISCRETE, CONTINUOUS):
        raise ValueError(f"nature must be {DISCRETE!r} or {CONTINUOUS!r}, got {nature!r}")
    return nature


def _align_off_window(nature: str, *, action_horizon: int, key_action_horizon: int) -> int:
    """Raw window length (in steps) used when trajectory alignment is off.

    discrete   -> key_action_horizon frames, later interpolated up to action_horizon.
    continuous -> action_horizon frames taken directly (no interpolation).
    """
    return int(action_horizon if nature == CONTINUOUS else key_action_horizon)


def make_pose_only_fields(
    *,
    nature: str,
    action_horizon: int = 32,
    key_action_horizon: int = 8,
    dynamic_pose_window: bool = False,
    dynamic_target_path_length_m: float | None = None,
    dynamic_max_window_frames: int = 128,
    understander_memory_size: int = 4,
    understander_sampling: dict | str | None = None,
    video_key: str = "video.front",
    understander_multiview: dict | None = None,
    cot_source_key: str = "extra.cot",
    emit_discrete_action_target: bool = False,
) -> list[FieldSpec]:
    _validate_nature(nature)
    mv_cfg = normalize_understander_multiview_config(understander_multiview)
    video_key = understander_primary_view_source(mv_cfg, default=video_key)
    understander_indices_fn = understander_sampling_indices(understander_memory_size, config=understander_sampling)
    if dynamic_pose_window:
        if dynamic_target_path_length_m is None:
            raise ValueError(
                "dynamic pose windows require a resolved target_path_length_m"
            )
        action_indices = dynamic_pose_window_indices(
            direction="future",
            target_path_length_m=dynamic_target_path_length_m,
            max_window_frames=dynamic_max_window_frames,
        )
        past_action_indices = dynamic_pose_window_indices(
            direction="history",
            target_path_length_m=dynamic_target_path_length_m,
            max_window_frames=dynamic_max_window_frames,
        )
    else:
        win = _align_off_window(nature, action_horizon=action_horizon, key_action_horizon=key_action_horizon)
        action_indices = offset(list(range(0, win + 1)))
        past_action_indices = offset(list(range(-win, 1)))
    fields = [
        FieldSpec(
            "generator_images",
            video_key,
            offset([-7, -6, -5, -4, -3, -2, -1, 0]),
            pad_mode="boundary",
        ),
        FieldSpec("understander_images", video_key, understander_indices_fn, pad_mode="boundary"),
        FieldSpec(
            "understander_state_raw",
            "observation.state",
            understander_indices_fn,
            columns=slice(0, 7),
            pad_mode="boundary",
        ),
        FieldSpec("state", "observation.state", offset([0]), columns=slice(0, 7)),
        FieldSpec("goal_state", "observation.state", _last_frame_index, columns=slice(0, 7), pad_mode="boundary"),
        FieldSpec(
            "action",
            "observation.state",
            action_indices,
            columns=slice(0, 7),
            pad_mode="boundary",
        ),
        FieldSpec(
            "past_action",
            "observation.state",
            past_action_indices,
            columns=slice(0, 7),
            pad_mode="boundary",
        ),
        FieldSpec("instruction", "task", offset([0])),
        FieldSpec("cot", cot_source_key, offset([0])),
    ]
    if emit_discrete_action_target:
        fields.append(
            FieldSpec(
                "discrete_action_pose_window",
                "observation.state",
                offset([0, 1]),
                columns=slice(0, 7),
                pad_mode="boundary",
            )
        )
    if mv_cfg.get("enabled", False):
        view_keys = dict(mv_cfg.get("view_keys") or {})
        for view_name in mv_cfg.get("view_order", ()):
            source_key = view_keys.get(view_name)
            if not source_key:
                continue
            fields.append(
                FieldSpec(
                    understander_current_view_field_name(view_name),
                    source_key,
                    offset([0]),
                    pad_mode="boundary",
                )
            )
    return fields


@dataclass(frozen=True)
class _DynamicPoseWindow:
    direction: str
    target_path_length_m: float
    max_frames: int
    state_key: str

    def indices(self, step_index: int, L: int, episode: EpisodeData | None = None) -> list[int]:
        if L <= 0:
            return [0]
        last = int(L) - 1
        current = max(0, min(int(step_index), last))
        if self.direction == "future":
            indices = list(range(current, min(last, current + self.max_frames) + 1))
        else:
            indices = list(range(max(0, current - self.max_frames), current + 1))
        if episode is None:
            return indices

        states = episode.frames(self.state_key, indices)
        start, end = spatial_window_bounds(
            states, self.target_path_length_m, direction=self.direction, max_transitions=self.max_frames,
        )
        return indices[start:end + 1]


def dynamic_pose_window_indices(
    *,
    direction: str,
    target_path_length_m: float,
    max_window_frames: int = 128,
    state_key: str = "observation.state",
) -> IndicesFn:
    """Select a variable raw pose window for non-fixed-cadence uploads."""

    target = max(float(target_path_length_m), 0.0)
    max_frames = max(int(max_window_frames), 1)
    if direction not in {"future", "history"}:
        raise ValueError(f"direction must be 'future' or 'history', got {direction!r}")

    return _DynamicPoseWindow(direction, target, max_frames, state_key).indices


def _last_frame_index(step_index: int, L: int) -> list[int]:
    """Indices fn selecting the episode's final frame (the navigation goal)."""
    return [max(0, int(L) - 1)]


def make_pose_only_stats_fields(
    *,
    nature: str,
    action_horizon: int = 32,
    key_action_horizon: int = 8,
    dynamic_pose_window: bool = False,
    dynamic_target_path_length_m: float | None = None,
    dynamic_max_window_frames: int = 128,
) -> list[FieldSpec]:
    _validate_nature(nature)
    if dynamic_pose_window:
        if dynamic_target_path_length_m is None:
            raise ValueError(
                "dynamic pose windows require a resolved target_path_length_m"
            )
        action_indices = dynamic_pose_window_indices(
            direction="future",
            target_path_length_m=dynamic_target_path_length_m,
            max_window_frames=dynamic_max_window_frames,
        )
    else:
        win = _align_off_window(nature, action_horizon=action_horizon, key_action_horizon=key_action_horizon)
        action_indices = offset(list(range(0, win + 1)))
    return [
        FieldSpec("state", "observation.state", offset([0]), columns=slice(0, 7)),
        FieldSpec("goal_state", "observation.state", _last_frame_index, columns=slice(0, 7), pad_mode="boundary"),
        FieldSpec(
            "action",
            "observation.state",
            action_indices,
            columns=slice(0, 7),
            pad_mode="boundary",
        ),
    ]


def _canonical_enabled(metadata: dict | None) -> bool:
    if not isinstance(metadata, dict):
        return False
    cfg = metadata.get("canonical_action")
    return isinstance(cfg, dict) and bool(cfg.get("enabled", False))


def _canonical_target_path_length_m(metadata: dict | None) -> float | None:
    cfg = metadata.get("canonical_action") if isinstance(metadata, dict) else None
    return resolved_canonical_history_target_path_length_m(cfg)


def _canonical_decel_zone(metadata: dict | None) -> float:
    """Read ``decel_zone_m`` from canonical_action (meters; 0 = uniform/off).

    Defaults to 1.5 (decel ON, == one canonical window) when canonical alignment
    is enabled but the key is absent; an explicit ``decel_zone_m: 0`` reproduces
    the original uniform arc-length resampling exactly.
    """
    if not isinstance(metadata, dict):
        return 1.5
    cfg = metadata.get("canonical_action")
    if not isinstance(cfg, dict):
        return 1.5
    zone = cfg.get("decel_zone_m")
    return float(zone) if zone is not None else 1.5


def _understander_image_size(metadata: dict | None) -> tuple[int, int]:
    if not isinstance(metadata, dict):
        return 270, 480
    return int(metadata.get("understander_image_height", 270)), int(metadata.get("understander_image_width", 480))


def make_pose_only_stats_transforms(
    *,
    nature: str,
    action_horizon: int = 32,
    transform_metadata: dict | None = None,
) -> list:
    _validate_nature(nature)
    transforms = [
        RelativePoseTransform(trajectory_key="action", reference_key="state"),
        PoseConversionTransform(
            ["action", "state"], from_repr="xyz_quat_xyzw", to_repr="xyz_yaw_deg"
        ),
    ]
    if _canonical_enabled(transform_metadata):
        # alignment on: arc-length resample (identical for both natures)
        transforms.append(
            CanonicalSpatialTrajectoryTransform(
                action_key="action",
                past_action_key=None,
                action_horizon=action_horizon,
                target_path_length_m=_canonical_target_path_length_m(transform_metadata),
                decel_zone_m=_canonical_decel_zone(transform_metadata),
                sampling_rule=resolved_canonical_sampling_rule((transform_metadata or {}).get("canonical_action")),
            )
        )
    elif nature == DISCRETE:
        # discrete align-off: upsample key window -> action_horizon (smoothing)
        transforms.extend(
            [
                TrajectoryInterpolateTransform(keys=["action"], target_points=action_horizon + 1),
                TrajectoryRepresentationTransform(key="action", repr="xyz_yaw_deg", trajectory_representation="step_delta"),
            ]
        )
    else:
        # continuous align-off: window already action_horizon frames, no interpolation
        transforms.append(TrajectoryRepresentationTransform(
            key="action", repr="xyz_yaw_deg", trajectory_representation="step_delta",
        ))
    return transforms


def make_pose_only_train_transforms(
    *,
    nature: str,
    action_horizon: int = 32,
    default_instruction: str | None = None,
    transform_metadata: dict | None = None,
    emit_discrete_action_target: bool = False,
) -> list:
    _validate_nature(nature)
    understander_image_height, understander_image_width = _understander_image_size(transform_metadata)
    mv_cfg = normalize_understander_multiview_config(
        transform_metadata.get("understander_multiview") if isinstance(transform_metadata, dict) else None
    )
    current_view_fields: dict[str, str] = {}
    current_view_field_names: list[str] = []
    if mv_cfg.get("enabled", False):
        current_view_fields = {
            str(name): understander_current_view_field_name(str(name))
            for name in mv_cfg.get("view_order", ())
        }
        current_view_field_names = list(current_view_fields.values())
    transforms = [
        VisualMemoryPoseTransform(
            state_key="understander_state_raw",
            frame_index_key="understander_frame_indices",
            repr="xyz_quat_xyzw",
        ),
        RelativePoseTransform(trajectory_key="action", reference_key="state"),
        RelativePoseTransform(trajectory_key="past_action", reference_key="state"),
        PoseConversionTransform(
            ["action", "past_action", "state"],
            from_repr="xyz_quat_xyzw",
            to_repr="xyz_yaw_deg",
        ),
    ]
    if _canonical_enabled(transform_metadata):
        # alignment on: arc-length resample (identical for both natures)
        transforms.append(
            CanonicalSpatialTrajectoryTransform(
                action_key="action",
                past_action_key="past_action",
                action_horizon=action_horizon,
                target_path_length_m=_canonical_target_path_length_m(transform_metadata),
                decel_zone_m=_canonical_decel_zone(transform_metadata),
                sampling_rule=resolved_canonical_sampling_rule((transform_metadata or {}).get("canonical_action")),
            )
        )
    elif nature == DISCRETE:
        # discrete align-off: upsample key window -> action_horizon (smoothing)
        transforms.extend(
            [
                TrajectoryInterpolateTransform(
                    keys=["action", "past_action"], target_points=action_horizon + 1
                ),
                TrajectoryRepresentationTransform(key="action", repr="xyz_yaw_deg"),
                TrajectoryRepresentationTransform(key="past_action", repr="xyz_yaw_deg", trajectory_representation="step_delta"),
            ]
        )
    else:
        # continuous align-off: take raw action_horizon frames as-is (no interpolation)
        transforms.extend(
            [
                TrajectoryRepresentationTransform(key="action", repr="xyz_yaw_deg"),
                TrajectoryRepresentationTransform(key="past_action", repr="xyz_yaw_deg", trajectory_representation="step_delta"),
            ]
        )

    transforms.extend(
        [
            VideoResizeTransform(["generator_images"], height=270, width=480),
            VideoResizeTransform(
                ["understander_images", *current_view_field_names],
                height=understander_image_height,
                width=understander_image_width,
            ),
            VideoColorJitterTransform(
                ["generator_images", "understander_images", *current_view_field_names],
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            *(
                [
                    AssembleCurrentViewImagesTransform(
                        current_view_fields,
                        view_order=tuple(mv_cfg.get("view_order", ())),
                        missing_view_strategy=str(mv_cfg.get("missing_view_strategy", "front")),
                    )
                ]
                if mv_cfg.get("enabled", False)
                else []
            ),
            VideoCropTransform(["generator_images"], scale=0.95, height=270, width=480),
            VideoResizeTransform(["generator_images"], height=224, width=224),
        ]
    )
    if default_instruction:
        transforms.append(
            DefaultInstructionTransform(
                default_instruction=str(default_instruction),
                override_nonempty=True,
            )
        )
    else:
        transforms.append(
            HighPolicyTargetTransform()
            if nature == DISCRETE
            else JsonTaskInstructionTransform()
        )
    transforms.append(
        SaveRawFieldsTransform({"state": "state_raw", "past_action": "past_action_raw"}),
    )
    if emit_discrete_action_target:
        transforms.append(
            ComputeDiscreteActionTargetTransform(
                forward_threshold_m=discrete_action_forward_threshold_m(),
                turn_threshold_deg=discrete_action_turn_threshold_deg(),
                positive_yaw_action=discrete_action_positive_yaw_action(),
            )
        )
    transforms.extend(
        [
            NormalizeTransform(
                ["state", "action"],
                mode={"state": "min_max", "action": "q99"},
                reduce_horizon_stats={"action": True},
            ),
            AssembleCollatorTransform(
                max_state_dim=64,
                max_action_dim=32,
                action_horizon=action_horizon,
                generator_memory_size=8,
            ),
        ]
    )
    return transforms


def make_pose_only_dataset_type_config(
    *,
    nature: str,
    action_horizon: int = 32,
    key_action_horizon: int = 8,
    dynamic_pose_window: bool = False,
    dynamic_max_window_frames: int = 128,
    understander_memory_size: int = 4,
    understander_sampling: dict | str | None = None,
    default_instruction: str | None = None,
    transform_metadata: dict | None = None,
    emit_discrete_action_target: bool = False,
) -> DatasetTypeConfig:
    _validate_nature(nature)
    understander_indices_fn = understander_sampling_indices(understander_memory_size, config=understander_sampling)
    dynamic_target_path_length_m = _canonical_target_path_length_m(transform_metadata)
    mv_cfg = normalize_understander_multiview_config(
        transform_metadata.get("understander_multiview") if isinstance(transform_metadata, dict) else None
    )
    cot_source_key = (
        str(transform_metadata.get("cot_source_key", "extra.cot"))
        if isinstance(transform_metadata, dict)
        else "extra.cot"
    )
    return DatasetTypeConfig(
        embodiment_id=EmbodimentId.DRONE,
        stats_extractor=FieldExtractor(
            make_pose_only_stats_fields(
                nature=nature,
                action_horizon=action_horizon,
                key_action_horizon=key_action_horizon,
                dynamic_pose_window=dynamic_pose_window,
                dynamic_target_path_length_m=dynamic_target_path_length_m,
                dynamic_max_window_frames=dynamic_max_window_frames,
            )
        ),
        stats_transforms=make_pose_only_stats_transforms(
            nature=nature,
            action_horizon=action_horizon,
            transform_metadata=transform_metadata,
        ),
        train_extractor=FieldExtractor(
            make_pose_only_fields(
                nature=nature,
                action_horizon=action_horizon,
                key_action_horizon=key_action_horizon,
                dynamic_pose_window=dynamic_pose_window,
                dynamic_target_path_length_m=dynamic_target_path_length_m,
                dynamic_max_window_frames=dynamic_max_window_frames,
                understander_memory_size=understander_memory_size,
                understander_sampling=understander_sampling,
                understander_multiview=mv_cfg,
                cot_source_key=cot_source_key,
                emit_discrete_action_target=emit_discrete_action_target,
            ),
            index_fields={"understander_frame_indices": understander_indices_fn},
        ),
        train_transforms=make_pose_only_train_transforms(
            nature=nature,
            action_horizon=action_horizon,
            default_instruction=default_instruction,
            transform_metadata=transform_metadata,
            emit_discrete_action_target=emit_discrete_action_target,
        ),
    )
