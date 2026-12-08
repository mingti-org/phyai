"""数据集类型注册表。

每种数据集类型注册以下配置：
  - embodiment_id: EmbodimentId 枚举
  - stats_extractor: 计算统计量时的 StepExtractor
  - stats_transforms: 计算统计量时的 transforms
  - train_extractor: 训练时的 StepExtractor
  - train_transforms: 训练时的 transforms

用法::

    # 查询已注册的数据集类型
    config = get_dataset_type("VLN_CE")
    # config.train_extractor / config.stats_extractor 是 StepExtractor 实例

    # 注册新类型（可以用 FieldExtractor，也可以用自定义 StepExtractor）
    register_dataset_type("MY_ROBOT", DatasetTypeConfig(
        embodiment_id=EmbodimentId.MY_ROBOT,
        stats_extractor=FieldExtractor([...]),
        train_extractor=MyCustomExtractor(),
    ))
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from enactive.data.adapters import (
    get_adapter_implementation,
    get_dataset_adapter,
    list_dataset_adapters,
    register_adapter_implementation,
)

from .embodiments import EmbodimentId
from .step_extractor import StepExtractor


@dataclass
class DatasetTypeConfig:
    """一种数据集类型的完整配置。"""

    embodiment_id: EmbodimentId

    # 计算 norm stats 时使用的 StepExtractor（通常只提取需要统计的数值字段）
    stats_extractor: StepExtractor
    # 训练时使用的 StepExtractor（包含所有字段）
    train_extractor: StepExtractor

    stats_transforms: list[Callable[[dict], dict]] = field(default_factory=list)
    train_transforms: list[Callable[[dict], dict]] = field(default_factory=list)


def register_dataset_type(name: str, config: DatasetTypeConfig) -> None:
    """Register a sharded implementation in the canonical adapter registry."""

    register_adapter_implementation(name, config)


def get_dataset_type(name: str) -> DatasetTypeConfig:
    """Return the sharded implementation for a dataset adapter."""

    implementation = get_adapter_implementation(name, builder="canonical_sharded")
    if not isinstance(implementation, DatasetTypeConfig):
        raise KeyError(f"Dataset adapter {name!r} is not a sharded trajectory adapter")
    return implementation


def list_dataset_types() -> list[str]:
    """Return the sharded adapter implementation keys."""

    return [
        str(get_dataset_adapter(name).implementation_key)
        for name in list_dataset_adapters()
        if get_dataset_adapter(name).builder == "canonical_sharded"
    ]
