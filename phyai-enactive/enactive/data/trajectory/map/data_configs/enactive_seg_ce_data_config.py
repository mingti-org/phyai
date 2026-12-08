from enactive.data.trajectory.map.data_configs.enactive_ce_data_config import EnactiveCEDataConfig
from enactive.data.trajectory.map.transform.base import ComposedModalityTransform
from enactive.data.trajectory.map.transform.segment_utils import select_segmented_instruction


class EnactiveSegCEDataConfig(EnactiveCEDataConfig):
    @property
    def transforms(self) -> ComposedModalityTransform:
        return self._build_transforms(canonical_action=True, instruction_parser=select_segmented_instruction)
