"""VLN-CE (Vision-Language Navigation - Continuous Environment) 数据集类型定义。

数据格式: LeRobot v2.1
数据源: <VLN-CE LeRobot dataset root>

Pipeline: key_action_horizon+1 帧位姿 → RelativePose → PoseConversion(4D)
         → CubicSpline 插值(action_horizon+1 点)
         → ConsecutiveDelta(action_horizon 步) → 视频变换 → 归一化 → Collator组装
"""

from ..embodiments import EmbodimentId
from ..transforms import (
    AssembleCurrentViewImagesTransform,
    AssembleCollatorTransform,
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
from ..registry import DatasetTypeConfig, register_dataset_type
from ..step_extractor import FieldExtractor, FieldSpec, offset, understander_sampling_indices
from enactive.data.common.understander_multiview import (
    normalize_understander_multiview_config,
    understander_current_view_field_name,
    understander_primary_view_source,
)


# ---------------------------------------------------------------------------
# Factory helpers
# ---------------------------------------------------------------------------

def make_vln_ce_fields(
    *,
    key_action_horizon: int = 8,
    understander_memory_size: int = 4,
    understander_sampling: dict | str | None = None,
    understander_multiview: dict | None = None,
    cot_source_key: str = "extra.cot",
) -> list[FieldSpec]:
    """Build VLN-CE train fields with configurable raw key-action count."""
    mv_cfg = normalize_understander_multiview_config(understander_multiview)
    video_key = understander_primary_view_source(mv_cfg)
    understander_indices_fn = understander_sampling_indices(understander_memory_size, config=understander_sampling)
    fields = [
        FieldSpec("generator_images", video_key,
                  offset([-7, -6, -5, -4, -3, -2, -1, 0]),
                  pad_mode="boundary"),
        FieldSpec("understander_images", video_key,
                  understander_indices_fn,
                  pad_mode="boundary"),
        FieldSpec("understander_state_raw", "observation.state",
                  understander_indices_fn, columns=slice(0, 7),
                  pad_mode="boundary"),
        FieldSpec("state", "observation.state",
                  offset([0]), columns=slice(0, 7)),
        FieldSpec("action", "observation.state",
                  offset(list(range(0, key_action_horizon + 1))), columns=slice(0, 7),
                  pad_mode="boundary"),
        FieldSpec("past_action", "observation.state",
                  offset(list(range(-key_action_horizon, 1))), columns=slice(0, 7),
                  pad_mode="boundary"),
        FieldSpec("goal_pose", "action",
                  offset([0]), columns=slice(7, 14)),
        FieldSpec("instruction", "task", offset([0])),
        FieldSpec("cot", cot_source_key, offset([0])),
    ]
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


def make_vln_ce_stats_fields(*, key_action_horizon: int = 8) -> list[FieldSpec]:
    """Build VLN-CE stats fields aligned with the train action horizon source."""
    return [
        FieldSpec("state", "observation.state",
                  offset([0]), columns=slice(0, 7)),
        FieldSpec("action", "observation.state",
                  offset(list(range(0, key_action_horizon + 1))), columns=slice(0, 7),
                  pad_mode="boundary"),
    ]


def make_vln_ce_stats_transforms(*, action_horizon: int = 32) -> list:
    return [
        RelativePoseTransform(trajectory_key="action", reference_key="state"),
        PoseConversionTransform(["action", "state"],
                                from_repr="xyz_quat_xyzw", to_repr="xyz_yaw_deg"),
        TrajectoryInterpolateTransform(keys=["action"], target_points=action_horizon + 1),
        TrajectoryRepresentationTransform(key="action", repr="xyz_yaw_deg", trajectory_representation="step_delta"),
    ]


def _understander_image_size(metadata: dict | None) -> tuple[int, int]:
    if not isinstance(metadata, dict):
        return 270, 480
    return int(metadata.get("understander_image_height", 270)), int(metadata.get("understander_image_width", 480))


def make_vln_ce_train_transforms(
    *,
    action_horizon: int = 32,
    transform_metadata: dict | None = None,
) -> list:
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
    return [
        VisualMemoryPoseTransform(
            state_key="understander_state_raw",
            frame_index_key="understander_frame_indices",
            repr="xyz_quat_xyzw",
        ),

        # A: 相对位姿（7D quat 空间）— goal_pose 不需要，数据集已是相对坐标
        RelativePoseTransform(trajectory_key="action", reference_key="state"),
        RelativePoseTransform(trajectory_key="past_action", reference_key="state"),

        # B: 7D → 4D
        PoseConversionTransform(["action", "past_action"],
                                from_repr="xyz_quat_xyzw", to_repr="xyz_yaw_deg"),
        PoseConversionTransform(["state", "goal_pose"],
                                from_repr="xyz_quat_xyzw", to_repr="xyz_yaw_deg"),

        # C: 插值平滑 (key_action_horizon+1,4) → (action_horizon+1,4)
        TrajectoryInterpolateTransform(keys=["action", "past_action"],
                                       target_points=action_horizon + 1),

        # D: action 根据 trajectory_representation 分叉；past_action 始终为历史增量
        TrajectoryRepresentationTransform(key="action", repr="xyz_yaw_deg"),
        TrajectoryRepresentationTransform(key="past_action", repr="xyz_yaw_deg", trajectory_representation="step_delta"),

        # 视频变换
        VideoResizeTransform(["generator_images"], height=270, width=480),
        VideoResizeTransform(["understander_images", *current_view_field_names], height=understander_image_height, width=understander_image_width),
        VideoColorJitterTransform(["generator_images", "understander_images", *current_view_field_names],
                                  brightness=0.3, contrast=0.4,
                                  saturation=0.5, hue=0.08),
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

        # 保存未归一化数据
        SaveRawFieldsTransform({"state": "state_raw", "past_action": "past_action_raw"}),

        # 归一化
        NormalizeTransform(["state", "action"],
                           mode={"state": "min_max", "action": "q99"}),

        # 最终组装
        AssembleCollatorTransform(
            max_state_dim=64, max_action_dim=32,
            action_horizon=action_horizon, generator_memory_size=8,
        ),
    ]


def make_vln_ce_dataset_type_config(
    *,
    action_horizon: int = 32,
    key_action_horizon: int = 8,
    understander_memory_size: int = 4,
    understander_sampling: dict | str | None = None,
    transform_metadata: dict | None = None,
) -> DatasetTypeConfig:
    understander_indices_fn = understander_sampling_indices(understander_memory_size, config=understander_sampling)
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
        stats_extractor=FieldExtractor(make_vln_ce_stats_fields(key_action_horizon=key_action_horizon)),
        stats_transforms=make_vln_ce_stats_transforms(action_horizon=action_horizon),
        train_extractor=FieldExtractor(
            make_vln_ce_fields(
                key_action_horizon=key_action_horizon,
                understander_memory_size=understander_memory_size,
                understander_sampling=understander_sampling,
                understander_multiview=mv_cfg,
                cot_source_key=cot_source_key,
            ),
            index_fields={"understander_frame_indices": understander_indices_fn},
        ),
        train_transforms=make_vln_ce_train_transforms(
            action_horizon=action_horizon,
            transform_metadata=transform_metadata,
        ),
    )


# ---------------------------------------------------------------------------
# 默认 32/8 注册，保持旧行为
# ---------------------------------------------------------------------------

VLN_CE_FIELDS: list[FieldSpec] = make_vln_ce_fields(key_action_horizon=8)

# ---------------------------------------------------------------------------
# 计算 norm stats 时使用（只含需要统计的数值字段）
# ---------------------------------------------------------------------------

VLN_CE_STATS_FIELDS: list[FieldSpec] = make_vln_ce_stats_fields(key_action_horizon=8)

# ---------------------------------------------------------------------------
# Stats transforms（与训练 pipeline 的几何变换一致）
# ---------------------------------------------------------------------------

VLN_CE_STATS_TRANSFORMS = make_vln_ce_stats_transforms(action_horizon=32)

# ---------------------------------------------------------------------------
# 训练时的 transforms
# ---------------------------------------------------------------------------

VLN_CE_TRAIN_TRANSFORMS = make_vln_ce_train_transforms(action_horizon=32)

# ---------------------------------------------------------------------------
# 注册
# ---------------------------------------------------------------------------

register_dataset_type(
    "VLN_CE",
    make_vln_ce_dataset_type_config(action_horizon=32, key_action_horizon=8),
)
