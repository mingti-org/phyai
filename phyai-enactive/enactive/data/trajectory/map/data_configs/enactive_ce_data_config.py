from collections.abc import Callable
from typing import Any, Dict


from enactive.data.common.canonical import resolved_canonical_history_target_path_length_m
from enactive.data.trajectory.map.data_configs.base_data_config import DataConfig
from enactive.data.trajectory.map.data_configs.navigation_transforms import build_navigation_transforms
from enactive.data.trajectory.map.dataset import ModalityConfig
from enactive.data.trajectory.map.transform.base import ComposedModalityTransform
from enactive.data.common.understander_multiview import (
    available_multiview_load_keys,
    normalize_understander_multiview_config,
)

from enactive.data.trajectory.map.transform import (
    PostTransformActionNormalizer,
    CanonicalActionTransform,
)
from enactive.data.trajectory.map.transform import (
    ActionInterpolateTransform,
    EnactiveSelectImages,
    PointGoalIndices,
    SelectActions,
)


class EnactiveCEDataConfig(DataConfig):
    action_horizon: int = 32
    key_action_horizon: int = 8

    @property
    def modality_configs(self) -> Dict[str, ModalityConfig]:
        memory_size = self.metadata.get("memory_size", 10)
        understander_goal_step = self.metadata.get("understander_goal_step", 35)
        understander_memory_size = self.metadata.get("understander_memory_size", 2)
        generator_memory_size = self.metadata.get("generator_memory_size", 8)
        understander_sampling = self.metadata.get("understander_sampling") or {"mode": "frame_ebbinghaus"}
        mv_cfg = normalize_understander_multiview_config(self.metadata.get("understander_multiview"))
        available_video_keys = self.metadata.get("understander_multiview_available_video_keys")
        video_keys = available_multiview_load_keys(
            mv_cfg,
            available_video_keys=set(available_video_keys) if available_video_keys else None,
        )

        generator_vision_end_idx = memory_size

        return {
            "video": ModalityConfig(
                delta_indices=EnactiveSelectImages(
                    generator_vision_end_idx=generator_vision_end_idx,
                    memory_size=memory_size,
                    understander_memory_size=understander_memory_size,
                    generator_memory_size=generator_memory_size,
                    understander_sampling=understander_sampling,
                ),
                modality_keys=video_keys,
            ),
            "state": ModalityConfig(
                delta_indices=PointGoalIndices(
                    state_indices=[0],
                    memory_size=memory_size,
                    understander_goal_step=understander_goal_step,
                ),
                modality_keys=["state.drone"],
            ),
            "action": ModalityConfig(
                delta_indices=SelectActions(
                    key_action_horizon=self.key_action_horizon,
                    memory_size=memory_size,
                    hist_action_horizon=self.key_action_horizon,
                ),
                modality_keys=["action.delta_pose", "action.farthest_point"],
            ),
            "language": ModalityConfig(
                delta_indices=[0],
                modality_keys=[
                    "annotation.human.action.task_description",
                    "extra.cot",
                    "extra.cot2",
                    "extra.cot_summary",
                ],
                optional_keys=["extra.cot", "extra.cot2", "extra.cot_summary"],
            ),
        }

    @property
    def transforms(self) -> ComposedModalityTransform:
        return self._build_transforms()

    def _build_transforms(
        self, *, canonical_action: bool = False, instruction_parser: Callable[[Any, int], str] | None = None,
    ) -> ComposedModalityTransform:
        modalities = self.modality_configs
        action_key = "action.abs_pose" if str(self.metadata.get("trajectory_representation", "step_delta")).strip().lower() == "chunk_anchor" else "action.delta_pose"
        canonical = (self.metadata.get("canonical_action") or {}) if canonical_action else {}
        use_canonical = bool(canonical.get("enabled", False))
        target_length = resolved_canonical_history_target_path_length_m(canonical)
        if use_canonical and action_key == "action.abs_pose":
            raise ValueError("canonical_action currently emits relative delta_pose only")
        action_transform = CanonicalActionTransform(
            apply_to=modalities["action"].modality_keys, action_horizon=self.action_horizon,
            target_path_length_m=target_length, sampling_rule=canonical.get("sampling_rule", "arc_length_v1"),
            decel_zone_m=float(canonical.get("decel_zone_m", 0.0)),
        ) if use_canonical else ActionInterpolateTransform(
            apply_to=modalities["action"].modality_keys, action_horizon=self.action_horizon,
            hist_action_horizon=self.key_action_horizon, use_absolute_trajectory=action_key == "action.abs_pose",
        )
        return build_navigation_transforms(
            modalities, self.metadata, action_horizon=self.action_horizon, action_key=action_key,
            action_transforms=[action_transform],
            action_normalizer=PostTransformActionNormalizer(
                apply_to=[action_key], normalization_modes={action_key: "q99"},
                action_horizon=self.action_horizon, key_action_horizon=self.key_action_horizon,
                canonical_action_enabled=use_canonical, canonical_target_path_length_m=target_length,
                canonical_sampling_rule=canonical.get("sampling_rule", "arc_length_v1"),
                canonical_decel_zone_m=float(canonical.get("decel_zone_m", 0.0)),
            ),
            instruction_parser=instruction_parser,
        )
