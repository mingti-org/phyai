"""sharded trajectory — lightweight, IO-efficient VLA trajectory dataset."""

from .embodiments import EmbodimentId, parse_embodiment
from .dataset import MixtureDataset, ShardedEpisodeDataset
from .episode_loader import (
    EpisodeData,
    EpisodeLoader,
    LeRobotEpisodeData,
    LeRobotEpisodeLoader,
)
from .factory import DatasetConfig, MixtureConfig, build_dataset, load_config
from .registry import (
    DatasetTypeConfig,
    get_dataset_type,
    list_dataset_types,
    register_dataset_type,
)
from .scheduler import ShardScheduler
from .stats import RunningStats, load_norm_stats, save_norm_stats
from .transforms import (
    CanonicalSpatialTrajectoryTransform,
    DefaultInstructionTransform,
    Transform,
    NormalizeTransform,
    RelativePoseTransform,
    TrajectoryRepresentationTransform,
    PoseConversionTransform,
    VideoResizeTransform,
    VideoColorJitterTransform,
    VideoCropTransform,
    SaveRawFieldsTransform,
    AssembleCollatorTransform,
    TrajectoryInterpolateTransform,
)
from .step_extractor import (
    FieldExtractor,
    FieldSpec,
    IndicesFn,
    StepExtractor,
    ebbinghaus,
    offset,
    understander_sampling_indices,
)

# 自动扫描并注册 data_types/ 目录内的所有数据集类型
from . import data_types as _data_types  # noqa: F401

__all__ = [
    # embodiments
    "EmbodimentId",
    "parse_embodiment",
    # dataset
    "ShardedEpisodeDataset",
    "MixtureDataset",
    # episode loader
    "EpisodeData",
    "EpisodeLoader",
    "LeRobotEpisodeData",
    "LeRobotEpisodeLoader",
    # factory
    "DatasetConfig",
    "MixtureConfig",
    "build_dataset",
    "load_config",
    # registry
    "DatasetTypeConfig",
    "register_dataset_type",
    "get_dataset_type",
    "list_dataset_types",
    # scheduler
    "ShardScheduler",
    # stats
    "RunningStats",
    "save_norm_stats",
    "load_norm_stats",
    # transforms
    "Transform",
    "CanonicalSpatialTrajectoryTransform",
    "DefaultInstructionTransform",
    "NormalizeTransform",
    "RelativePoseTransform",
    "TrajectoryRepresentationTransform",
    "PoseConversionTransform",
    "TrajectoryInterpolateTransform",
    "VideoResizeTransform",
    "VideoColorJitterTransform",
    "VideoCropTransform",
    "SaveRawFieldsTransform",
    "AssembleCollatorTransform",
    # step extractor
    "StepExtractor",
    "FieldExtractor",
    "FieldSpec",
    "IndicesFn",
    "offset",
    "ebbinghaus",
    "understander_sampling_indices",
]
