# -*- coding: utf-8 -*-
"""Final data preparation transform for Enactive (CE, N1, seg CE)."""

from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F
from pydantic import Field
from transformers import BatchFeature

from enactive.core.common.decoded_images import DeferredImageTensor

from enactive.data.trajectory.map.embodiment_tags import EMBODIMENT_TAG_MAPPING, EmbodimentTag
from enactive.data.trajectory.map.relative_pose_stats import RELPOSE_KEY, relative_pose_local_4d
from enactive.data.trajectory.map.schema import DatasetMetadata
from enactive.data.trajectory.map.transform.base import InvertibleModalityTransform
from enactive.core.common.understander_sampling import build_understander_sample


class PrepareEnactiveTransform(InvertibleModalityTransform):
    apply_to: list[str] = Field(default_factory=list, description="Unused.")
    max_state_dim: int = Field(64, description="Maximum state dimension.")
    max_action_dim: int = Field(32, description="Maximum action dimension.")
    action_horizon: int = Field(32, description="Action horizon.")
    generator_memory_size: int = Field(8, description="Generator memory size.")
    # video_vit P1: memory sizes used by the understander sampler. These must match the
    # values passed to EnactiveSelectImages so the recomputed indices here are
    # bit-identical to the ones used to load images.
    memory_size: int = Field(10, description="Total per-sample sliding window length used by understander sampler.")
    understander_memory_size: int = Field(2, description="Number of understander frames sampled by Ebbinghaus.")
    understander_sampling_mode: str = Field(
        "frame_ebbinghaus",
        description=(
            "Understander index reconstruction mode for visual memory pose deltas. "
            "Defaults to frame_ebbinghaus for backward compatibility."
        ),
    )
    understander_sampling: Any = Field(default=None, description="Full understander sampling config dict.")
    inject_rel_pose_generator: bool = Field(False, description="Inject normalized rel pose into state[4:8].")
    state_min_4: Any = Field(default=None, description="Cached min stats for rel pose normalization.")
    state_max_4: Any = Field(default=None, description="Cached max stats for rel pose normalization.")
    instruction_parser: Optional[Callable[[Any, int], str]] = Field(
        default=None,
        description="Optional callable(raw_instruction, base_index) -> str. "
        "If None, uses default behavior (take first element if list).",
    )
    instruction_keys: list[str] = Field(
        default_factory=lambda: ["annotation.human.action.task_description"],
        description="Ordered raw instruction keys. The first non-empty value is used.",
    )
    extract_understander_goal_from_action_tail: bool = Field(
        True,
        description="Whether action[-1, 4:8] is a separate understander goal instead of an action target.",
    )
    cot_source_key: str = Field(
        "extra.cot",
        description=(
            "Raw data key used as the assistant CoT/reasoning target. "
            "Set to extra.cot2 to train on a parallel structured COT column "
            "without overwriting extra.cot."
        ),
    )

    embodiment_tag_mapping: dict[str, int] = Field(default=EMBODIMENT_TAG_MAPPING)
    embodiment_tag: EmbodimentTag | None = Field(EmbodimentTag.DRONE)

    def set_metadata(self, dataset_metadata: DatasetMetadata):
        super().set_metadata(dataset_metadata)
        self.embodiment_tag = dataset_metadata.embodiment_tag
        self.state_min_4 = None
        self.state_max_4 = None
        try:
            state_stats = getattr(dataset_metadata, "statistics", None)
            state_stats = getattr(state_stats, "state", None)
            drone_stats = None
            if isinstance(state_stats, dict):
                drone_stats = state_stats.get(RELPOSE_KEY)
            if drone_stats is not None:
                min_v = getattr(drone_stats, "min", None)
                max_v = getattr(drone_stats, "max", None)
                if min_v is not None and max_v is not None and len(min_v) >= 4 and len(max_v) >= 4:
                    self.state_min_4 = torch.as_tensor(min_v[:4], dtype=torch.float32)
                    self.state_max_4 = torch.as_tensor(max_v[:4], dtype=torch.float32)
        except Exception:
            self.state_min_4 = None
            self.state_max_4 = None
        return self

    def get_embodiment_tag(self) -> int:
        assert self.embodiment_tag is not None, "Embodiment tag not set."
        return self.embodiment_tag_mapping[self.embodiment_tag.value]

    @staticmethod
    def _first_text(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        if isinstance(value, np.ndarray):
            if value.size == 0:
                return ""
            value = value.reshape(-1)[0]
        if isinstance(value, (list, tuple)):
            if len(value) == 0:
                return ""
            value = value[0]
            if isinstance(value, (list, tuple, np.ndarray)):
                return PrepareEnactiveTransform._first_text(value)
        return str(value)

    def _select_instruction(self, data: dict, base_index: int) -> str:
        raw = ""
        for key in self.instruction_keys:
            candidate = self._first_text(data.get(key))
            if candidate.strip():
                raw = candidate
                break
        if self.instruction_parser is not None:
            return self.instruction_parser(raw, base_index)
        return raw

    @staticmethod
    def _video_to_channel_first(video: Any) -> torch.Tensor:
        """Convert video to TCHW or TVCHW while preserving a multi-view axis."""
        video = DeferredImageTensor.from_value(video)
        if video.ndim == 5:
            if video.shape[1] == 1:
                video = video.squeeze(1)
                if video.shape[-1] == 3:
                    return video.permute(0, 3, 1, 2)
                return video
            if video.shape[-1] == 3:
                return video.permute(0, 1, 4, 2, 3)
            if video.shape[2] == 3:
                return video
        if video.ndim == 4 and video.shape[-1] == 3:
            return video.permute(0, 3, 1, 2)
        return video

    def _compute_understander_indices(self, base_index: int, states: np.ndarray | None = None) -> np.ndarray:
        from enactive.data.trajectory.map.transform.sampling import compute_understander_indices

        cfg = (
            self.understander_sampling
            if self.understander_sampling is not None
            else {"mode": self.understander_sampling_mode}
        )
        return compute_understander_indices(
            base_index=int(base_index),
            memory_size=int(self.memory_size),
            understander_memory_size=int(self.understander_memory_size),
            states=states,
            understander_sampling=cfg,
        )

    def _normalize_relative_pose(self, rel_pose_4d: torch.Tensor) -> torch.Tensor:
        if self.state_min_4 is None or self.state_max_4 is None:
            return rel_pose_4d
        min_t = self.state_min_4.to(device=rel_pose_4d.device, dtype=rel_pose_4d.dtype)
        max_t = self.state_max_4.to(device=rel_pose_4d.device, dtype=rel_pose_4d.dtype)
        diff = max_t - min_t
        valid = diff.abs() > 1e-6
        safe_diff = torch.where(valid, diff, torch.ones_like(diff))
        normalized = (rel_pose_4d - min_t) / safe_diff * 2.0 - 1.0
        normalized = torch.where(valid, normalized, torch.zeros_like(normalized))
        return normalized

    def apply(self, data: dict, **kwargs) -> dict:
        MAX_STATE_DIM = self.max_state_dim
        MAX_ACTION_DIM = self.max_action_dim
        generator_memory_size = self.generator_memory_size

        video = self._video_to_channel_first(data["video"])
        images = video.unsqueeze(0).float()

        generator_images = images[:, -generator_memory_size:, ...]
        if "understander_images" in data:
            understander_video = self._video_to_channel_first(data["understander_images"])
            understander_images = understander_video.unsqueeze(0).float()
        else:
            understander_images = images[:, :-generator_memory_size, ...]
            if understander_images.shape[1] == 0:
                understander_images = images[:, :1, ...]

        state = data["state"]
        if not isinstance(state, torch.Tensor):
            state = torch.as_tensor(state)
        state_dim = state.shape[-1]
        if state_dim < MAX_STATE_DIM:
            state = F.pad(state, (0, MAX_STATE_DIM - state_dim), "constant", 0.0)
        assert state.dim() == 2 and state.shape[1] == MAX_STATE_DIM

        inject_rel_pose = bool(self.inject_rel_pose_generator)
        if inject_rel_pose and ("generator_state" in data) and ("understander_state" in data):
            generator_state = data["generator_state"]
            understander_state = data["understander_state"]
            if not isinstance(generator_state, torch.Tensor):
                generator_state = torch.as_tensor(generator_state, dtype=state.dtype)
            else:
                generator_state = generator_state.to(dtype=state.dtype)
            if not isinstance(understander_state, torch.Tensor):
                understander_state = torch.as_tensor(understander_state, dtype=state.dtype)
            else:
                understander_state = understander_state.to(dtype=state.dtype)
            if generator_state.numel() >= 4 and understander_state.numel() >= 4:
                rel_pose_4d = relative_pose_local_4d(generator_state.view(-1), understander_state.view(-1))
                rel_pose_4d = self._normalize_relative_pose(rel_pose_4d)
                inject_dim = min(4, state.shape[-1] - 4)
                if inject_dim > 0:
                    state[:, 4 : 4 + inject_dim] = rel_pose_4d[:inject_dim].unsqueeze(0)

        state = state.unsqueeze(0).float()

        action_arr = data["action"]
        if not isinstance(action_arr, torch.Tensor):
            action_arr = torch.as_tensor(action_arr)
        if self.extract_understander_goal_from_action_tail and action_arr.shape[-1] >= 8:
            action = action_arr[:-1, :4]
            understander_fastest_goal = action_arr[-1, 4:8]
        else:
            action_arr = action_arr[:-1, :]
            action = action_arr
            understander_fastest_goal = None

        action_dim = action.shape[-1]
        if action_dim < MAX_ACTION_DIM:
            action = F.pad(action, (0, MAX_ACTION_DIM - action_dim), "constant", 0.0)
        assert action.shape[0] == self.action_horizon
        action = action.unsqueeze(0).float()

        action_mask = torch.zeros_like(action)
        action_mask[..., :action_dim] = 1.0

        embodiment_id = torch.tensor([self.get_embodiment_tag()], dtype=torch.long)

        action_input = BatchFeature(
            {
                "state": state,
                "action": action,
                "action_mask": action_mask,
                "embodiment_id": embodiment_id,
            }
        )

        discrete_action_target = data.get("discrete_action_target")
        if discrete_action_target is not None:
            action_input["discrete_action_target"] = torch.as_tensor(discrete_action_target, dtype=torch.long).reshape(
                1
            )

        past_actions_raw = data.get("past_actions_raw")
        if past_actions_raw is not None:
            pa = past_actions_raw
            if not isinstance(pa, torch.Tensor):
                pa = torch.as_tensor(pa)
            action_input["past_actions"] = pa.float().unsqueeze(0)

        generator_world_state = data["generator_state"]
        if not isinstance(generator_world_state, torch.Tensor):
            generator_world_state = torch.as_tensor(generator_world_state)
        understander_world_state = data["understander_state"]
        if not isinstance(understander_world_state, torch.Tensor):
            understander_world_state = torch.as_tensor(understander_world_state)
        world_state_m = BatchFeature(
            {
                "generator_state": generator_world_state.float(),
                "understander_state": understander_world_state.float(),
            }
        )

        cot_raw = data.get(self.cot_source_key, [""])
        cot = cot_raw[0] if isinstance(cot_raw, list) else (cot_raw or "")

        cot_summary_raw = data.get("extra.cot_summary", [""])
        cot_summary = cot_summary_raw[0] if isinstance(cot_summary_raw, list) else (cot_summary_raw or "")

        dataset = kwargs.get("dataset")
        base_index = kwargs.get("base_index", 0)

        _raw_inst = self._select_instruction(data, base_index)

        cot_summary_context = ""
        if dataset is not None and hasattr(dataset, "curr_traj_data") and dataset.curr_traj_data is not None:
            traj_df = dataset.curr_traj_data
            if "extra.cot_summary" in traj_df.columns and base_index > 0:
                for prev_idx in range(base_index - 1, -1, -1):
                    if (
                        self.instruction_parser is not None
                        and "annotation.human.action.task_description" in traj_df.columns
                    ):
                        prev_inst = self.instruction_parser(
                            traj_df["annotation.human.action.task_description"].iloc[prev_idx],
                            prev_idx,
                        )
                        if prev_inst != _raw_inst:
                            break
                    prev_val = traj_df["extra.cot_summary"].iloc[prev_idx]
                    if prev_val and isinstance(prev_val, str) and prev_val.strip():
                        cot_summary_context = prev_val
                        break

        result_dict = {
            "instruction": _raw_inst,
            "cot": cot,
            "cot_summary": cot_summary,
            "cot_summary_context": cot_summary_context,
            "generator_images": generator_images,
            "understander_images": understander_images,
            "action_input": action_input,
            "world_state_m": world_state_m,
        }
        if "understander_current_view_images" in data:
            current_views = self._video_to_channel_first(data["understander_current_view_images"])
            current_view_images = current_views.unsqueeze(0).float()
            result_dict["understander_current_view_images"] = current_view_images

        # video_vit P1: per-understander-frame pose delta + frame gap, computed with
        # the SAME shared Ebbinghaus understander indices used to sample the video.
        understander_pose_delta_t: Optional[torch.Tensor] = None
        understander_frame_gaps_t: Optional[torch.Tensor] = None
        if dataset is not None and getattr(dataset, "curr_traj_data", None) is not None:
            state_columns = ("observation.state", "state.drone")
            state_col_name = next(
                (name for name in state_columns if name in dataset.curr_traj_data.columns),
                None,
            )
            if int(self.understander_memory_size) >= 1:
                if state_col_name is None:
                    raise ValueError(
                        "understander pose/frame-gap inputs require one of "
                        f"{state_columns}, but trajectory {getattr(dataset, 'curr_traj_id', '?')} "
                        "does not provide one"
                    )
                state_col = dataset.curr_traj_data[state_col_name]
                max_len = len(state_col)
                if max_len <= 0:
                    raise ValueError("understander pose/frame-gap inputs require a non-empty state trajectory")
                try:
                    full_states = np.stack(
                        [np.asarray(x, dtype=np.float32)[:4] for x in state_col],
                        axis=0,
                    )
                    sample = build_understander_sample(
                        current_index=int(base_index),
                        max_length=max_len,
                        states=full_states,
                        config=(
                            self.understander_sampling
                            if self.understander_sampling is not None
                            else {"mode": self.understander_sampling_mode}
                        ),
                        num_frames=int(self.understander_memory_size),
                    )
                except (IndexError, TypeError, ValueError) as exc:
                    raise ValueError(
                        "failed to build understander pose/frame-gap inputs for "
                        f"trajectory {getattr(dataset, 'curr_traj_id', '?')} "
                        f"at frame {base_index}: {exc}"
                    ) from exc
                pose_delta_np = sample.pose_delta
                if pose_delta_np is None:
                    raise ValueError("understander pose/frame-gap builder returned no pose_delta")
                understander_pose_delta_t = torch.from_numpy(pose_delta_np).float().unsqueeze(0)
                gaps = sample.frame_gaps
                understander_frame_gaps_t = torch.from_numpy(gaps).long().unsqueeze(0)
        if understander_pose_delta_t is not None:
            result_dict["visual_memory_pose_delta"] = understander_pose_delta_t
        if understander_frame_gaps_t is not None:
            result_dict["visual_memory_frame_gaps"] = understander_frame_gaps_t

        if understander_fastest_goal is not None:
            data["understander_goal"] = understander_fastest_goal
            result_dict["understander_goal"] = understander_fastest_goal
        elif "understander_goal_re" in data:
            data["understander_goal"] = data["understander_goal_re"]
            result_dict["understander_goal"] = data["understander_goal_re"]
        if "fps" in data:
            result_dict["fps"] = data["fps"]

        return BatchFeature(result_dict)

    def unapply(self, data, **kwargs):
        return data
