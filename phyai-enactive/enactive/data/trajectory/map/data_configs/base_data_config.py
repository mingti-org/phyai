from abc import ABC, abstractmethod
from typing import Dict, Any

from enactive.data.trajectory.map.dataset import ModalityConfig
from enactive.data.trajectory.map.transform.base import ComposedModalityTransform


class DataConfig(ABC):
    def __init__(self, **kwargs):
        self.metadata: Dict[str, Any] = kwargs

    def set_metadata(self, metadata: Dict[str, Any]):
        self.metadata = metadata

    @property
    @abstractmethod
    def modality_configs(self) -> Dict[str, ModalityConfig]:
        pass

    @property
    @abstractmethod
    def transforms(self) -> ComposedModalityTransform:
        pass
