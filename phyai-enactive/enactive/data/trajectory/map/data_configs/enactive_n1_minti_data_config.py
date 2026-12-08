from enactive.data.trajectory.map.data_configs.navigation_transforms import build_navigation_transforms
import math

import numpy as np
from pydantic import Field

from enactive.data.trajectory.map.transform.base import (
    ComposedModalityTransform,
    InvertibleModalityTransform,
)
from enactive.data.trajectory.map.transform.state_action import (
    StateActionTransform,
)

from enactive.data.trajectory.map.data_configs.enactive_n1_data_config import (
    SeparateHistActionsTransform,
    EnactiveN1DataConfig,
)
from enactive.data.trajectory.map.transform.canonical_action import RelativeToAbsoluteActionTransform
from enactive.data.trajectory.map.transform import (
    CanonicalActionTransform,
    PostTransformActionNormalizer,
)
from enactive.data.common.canonical import (
    resolved_canonical_history_target_path_length_m,
)


class AutoPointGoalInstructionTransform(InvertibleModalityTransform):
    """Render a point-goal instruction from the episode terminal state.

    DataEngine `minti-*` datasets ship empty `tasks.jsonl`, so the
    annotation.human.action.task_description channel is the empty string for
    every frame. This transform computes the local-frame xy offset of the
    *episode terminal* state relative to the current frame, then renders a
    natural-language instruction that fills that channel before downstream
    prompt assembly.

    Note: targets the whole-trajectory endpoint (traj_df.iloc[-1]), not the
    future-window endpoint — that matches the point-goal task definition.
    """

    state_column: str = Field(
        default="observation.state",
        description="Parquet column holding 4D pose [x, y, z, yaw_deg].",
    )
    overwrite_nonempty: bool = Field(
        default=False,
        description="If True, overwrite even when an existing instruction is non-empty.",
    )

    def apply(self, data: dict, **kwargs) -> dict:
        dataset = kwargs.get("dataset")
        if dataset is None:
            return data
        traj_df = getattr(dataset, "curr_traj_data", None)
        if traj_df is None or self.state_column not in traj_df.columns:
            return data

        base_index = int(kwargs.get("base_index", 0))
        traj_len = len(traj_df)
        if traj_len < 1:
            return data
        base_index = max(0, min(base_index, traj_len - 1))

        cur = np.asarray(traj_df[self.state_column].iloc[base_index], dtype=np.float64)
        goal = np.asarray(traj_df[self.state_column].iloc[-1], dtype=np.float64)
        if cur.size < 4 or goal.size < 4:
            return data

        cur_x, cur_y, _cur_z, cur_yaw_deg = cur[:4]
        goal_x, goal_y, _goal_z, _goal_yaw_deg = goal[:4]
        dx = goal_x - cur_x
        dy = goal_y - cur_y
        cur_yaw_rad = math.radians(float(cur_yaw_deg))
        cos_a = math.cos(-cur_yaw_rad)
        sin_a = math.sin(-cur_yaw_rad)
        local_x = dx * cos_a - dy * sin_a
        local_y = dx * sin_a + dy * cos_a

        text = f"Go to ({local_x:.2f}, {local_y:.2f})"

        for key in self.apply_to:
            if not self.overwrite_nonempty:
                existing = data.get(key)
                if isinstance(existing, (list, tuple)) and len(existing) > 0:
                    if any(isinstance(e, str) and e.strip() for e in existing):
                        continue
                elif isinstance(existing, str) and existing.strip():
                    continue
            data[key] = [text]

        return data

    def unapply(self, data, **kwargs):
        return data


class EnactiveN1MintiDataConfig(EnactiveN1DataConfig):
    """Point-goal instructions with pre-crop resizing and optional canonical actions."""

    action_horizon: int = 32

    @property
    def transforms(self) -> ComposedModalityTransform:
        modalities = self.modality_configs
        action_key = "action.abs_pose" if str(self.metadata.get("trajectory_representation", "step_delta")).strip().lower() == "chunk_anchor" else "action.delta_pose"
        canonical = self.metadata.get("canonical_action") or {}
        use_canonical = bool(canonical.get("enabled", False))
        target_length = resolved_canonical_history_target_path_length_m(canonical)
        if use_canonical and action_key == "action.abs_pose":
            raise ValueError("canonical_action currently emits step_delta only")
        action_transforms = [CanonicalActionTransform(
            apply_to=modalities["action"].modality_keys, action_horizon=self.action_horizon,
            target_path_length_m=target_length, sampling_rule=canonical.get("sampling_rule", "arc_length_v1"),
            decel_zone_m=float(canonical.get("decel_zone_m", 0.0)),
        )] if use_canonical else [
            SeparateHistActionsTransform(apply_to=modalities["action"].modality_keys, hist_action_horizon=self.action_horizon),
            RelativeToAbsoluteActionTransform(apply_to=modalities["action"].modality_keys, preserve_anchor=True),
        ]
        normalizer = PostTransformActionNormalizer(
            apply_to=[action_key], normalization_modes={action_key: "q99"},
            action_horizon=self.action_horizon, key_action_horizon=self.action_horizon,
            canonical_action_enabled=True, canonical_target_path_length_m=target_length,
            canonical_sampling_rule=canonical.get("sampling_rule", "arc_length_v1"),
            canonical_decel_zone_m=float(canonical.get("decel_zone_m", 0.0)),
        ) if use_canonical else StateActionTransform(apply_to=[action_key], normalization_modes={action_key: "q99"})
        return build_navigation_transforms(
            modalities, self.metadata, action_horizon=self.action_horizon, action_key=action_key,
            instruction_transforms=[AutoPointGoalInstructionTransform(apply_to=["annotation.human.action.task_description"])],
            action_transforms=action_transforms, action_normalizer=normalizer,
        )
