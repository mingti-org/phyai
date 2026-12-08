"""Source-neutral data contract for the trajectory studio."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .semantics import semantic_dimension_labels


STUDIO_SCHEMA_VERSION = 15


@dataclass(frozen=True)
class SupportFrame:
    """Episode-local FLU frame and its rigid transform back to source coordinates."""

    source_origin: tuple[float, float, float]
    source_from_robot: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ]
    meters_per_source_unit: float
    kind: str
    label: str
    origin_quality: str
    motion_quality: str
    heading_quality: str
    scale_quality: str
    source_track_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["source_origin"] = list(self.source_origin)
        payload["source_from_robot"] = [list(row) for row in self.source_from_robot]
        payload["source_track_ids"] = list(self.source_track_ids)
        payload["convention"] = "x_forward_y_left_z_up"
        payload["unit"] = "m"
        return payload


@dataclass(frozen=True)
class CameraCalibration:
    """Independently observable camera pose and field-of-view components."""

    positions: list[list[float]]
    forward_vectors: list[list[float]]
    up_vectors: list[list[float]]
    frame_indices: list[int]
    horizontal_fov_deg: float | None
    vertical_fov_deg: float | None
    position_quality: str
    orientation_quality: str
    fov_quality: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CameraChannel:
    id: str
    key: str
    label: str
    source_kind: str
    image_size: tuple[int, int] | None = None
    calibration: CameraCalibration | None = None
    native_video: bool = False
    video_start_seconds: float = 0.0
    attachment_role: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["image_size"] = list(self.image_size) if self.image_size else None
        payload["calibration"] = self.calibration.to_dict() if self.calibration else None
        return payload


@dataclass(frozen=True)
class TrajectoryChannel:
    id: str
    key: str
    label: str
    role: str
    source_type: str
    category: str
    comparison_group: str
    positions: list[list[float]]
    frame_indices: list[int]
    directions: list[list[float]] = field(default_factory=list)
    source_shape: tuple[int, ...] = ()
    position_indices: tuple[int, int, int] = (0, 1, 2)
    orientation_format: str = "none"
    gripper_openings: list[float] = field(default_factory=list)
    gripper_axes: list[list[float]] = field(default_factory=list)
    gripper_opening_unit: str = "m"
    gripper_opening_quality: str = "unavailable"
    articulation_points: list[list[list[float]]] = field(default_factory=list)
    articulation_edges: list[list[int]] = field(default_factory=list)
    articulation_labels: list[str] = field(default_factory=list)
    articulation_attachment_roles: list[str] = field(default_factory=list)
    line_style: str = "solid"

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["source_shape"] = list(self.source_shape)
        payload["position_indices"] = list(self.position_indices)
        return payload


@dataclass(frozen=True)
class SignalChannel:
    id: str
    key: str
    label: str
    values: list[list[float]]
    frame_indices: list[int]
    dimension_labels: list[str]
    dimension_display_labels: list[str] = field(default_factory=list)
    source_shape: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["source_shape"] = list(self.source_shape)
        payload["dimension_display_labels"] = (
            list(self.dimension_display_labels)
            if self.dimension_display_labels
            else semantic_dimension_labels(self.dimension_labels)
        )
        return payload


@dataclass(frozen=True)
class RawField:
    key: str
    dtype: str
    shape: tuple[int, ...]
    detected_as: str
    axis_labels: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["shape"] = list(self.shape)
        payload["axis_labels"] = list(self.axis_labels)
        return payload


@dataclass(frozen=True)
class EpisodeView:
    source_id: str
    episode_index: int
    episode_id: str
    instruction: str
    task_type: str
    robot_type: str
    frame_count: int
    fps: float
    support_frame: SupportFrame
    cameras: list[CameraChannel]
    trajectories: list[TrajectoryChannel]
    signals: list[SignalChannel]
    raw_fields: list[RawField]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": STUDIO_SCHEMA_VERSION,
            "source_id": self.source_id,
            "episode_index": self.episode_index,
            "episode_id": self.episode_id,
            "instruction": self.instruction,
            "task_type": self.task_type,
            "robot_type": self.robot_type,
            "frame_count": self.frame_count,
            "fps": self.fps,
            "support_frame": self.support_frame.to_dict(),
            "cameras": [channel.to_dict() for channel in self.cameras],
            "trajectories": [channel.to_dict() for channel in self.trajectories],
            "signals": [channel.to_dict() for channel in self.signals],
            "raw_fields": [field.to_dict() for field in self.raw_fields],
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class SourceSummary:
    id: str
    label: str
    path: str
    profile: str
    robot_type: str
    episode_count: int
    camera_count: int
    task_type: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


__all__ = [
    "CameraCalibration",
    "CameraChannel",
    "EpisodeView",
    "RawField",
    "SupportFrame",
    "STUDIO_SCHEMA_VERSION",
    "SignalChannel",
    "SourceSummary",
    "TrajectoryChannel",
]
