"""Collator assembly transforms: instruction helpers + final BatchFeature."""

from __future__ import annotations

import json
import math
import re
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import BatchFeature

from enactive.core.common.decoded_images import DeferredImageTensor

from .base import Transform


# ---------------------------------------------------------------------------
# SaveRawFieldsTransform
# ---------------------------------------------------------------------------


class SaveRawFieldsTransform(Transform):
    """Copy specified fields before normalization, storing under new keys.

    Args:
        key_mapping: ``{source_key: dest_key}``.
    """

    def __init__(self, key_mapping: dict[str, str]):
        super().__init__()
        self.key_mapping = key_mapping

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        for src, dst in self.key_mapping.items():
            if src in sample:
                v = sample[src]
                sample[dst] = v.copy() if isinstance(v, np.ndarray) else v
        return sample


# ---------------------------------------------------------------------------
# DefaultInstructionTransform
# ---------------------------------------------------------------------------


class DefaultInstructionTransform(Transform):
    """Fill or replace empty language instructions with a fixed sentence."""

    def __init__(
        self,
        keys: list[str] | None = None,
        default_instruction: str = "Explore the environment autonomously without a specified target.",
        override_nonempty: bool = False,
    ):
        super().__init__()
        self.keys = keys or ["instruction"]
        self.default_instruction = default_instruction
        self.override_nonempty = bool(override_nonempty)

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        for key in self.keys:
            value = sample.get(key)
            if self.override_nonempty:
                if isinstance(value, list):
                    sample[key] = [self.default_instruction for _ in value] or [self.default_instruction]
                else:
                    sample[key] = self.default_instruction
                continue

            if isinstance(value, list):
                if not value or not any(str(item or "").strip() for item in value):
                    sample[key] = [self.default_instruction]
                else:
                    sample[key] = [
                        str(item).strip() if str(item or "").strip() else self.default_instruction for item in value
                    ]
            elif value is None or not str(value).strip():
                sample[key] = self.default_instruction
        return sample


class JsonTaskInstructionTransform(Transform):
    """Extract the top-level ``task`` field from JSON-encoded instructions.

    Some uploaded Habitat/VLN datasets store ``tasks.jsonl`` entries as a JSON
    string like ``{"task": "...", "sub_tasks": [...]}``. The model prompt
    should receive the natural-language task, not the serialized payload.
    Non-JSON text is left unchanged.
    """

    def __init__(self, keys: list[str] | None = None):
        super().__init__()
        self.keys = keys or ["instruction"]

    @staticmethod
    def _parse_one(value: Any) -> str:
        if value is None:
            return ""
        if not isinstance(value, str):
            return str(value)
        text = value.strip()
        if not text or text[0] not in "{[":
            return text
        try:
            payload = json.loads(text)
        except Exception:
            return text
        if isinstance(payload, dict):
            task = payload.get("task")
            if isinstance(task, str) and task.strip():
                return task.strip()
        return text

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        for key in self.keys:
            value = sample.get(key)
            if isinstance(value, list):
                sample[key] = [self._parse_one(item) for item in value]
            else:
                sample[key] = self._parse_one(value)
        return sample


class HighPolicyTargetTransform(Transform):
    """Expose time-conditioned high-policy targets from VLN JSON subtasks.

    Input ``instruction`` may be a JSON string with ``task`` and ``sub_tasks``.
    The transform keeps the top-level task as the model input instruction and
    writes optional annotations under ``training_targets``. It never selects an
    objective or overwrites the source CoT fields; the runtime collator decides
    whether ``high_policy_text`` is trained.

    ``ENACTIVE_INSTRUCTION`` is the natural-language command intended for Enactive.
    ``HIGH_STATE`` is structured carry-forward state for high-policy only.
    """

    def __init__(
        self,
        instruction_key: str = "instruction",
        targets_key: str = "training_targets",
    ):
        super().__init__()
        self.instruction_key = instruction_key
        self.targets_key = targets_key

    @staticmethod
    def _as_text(value: Any) -> str:
        if isinstance(value, list):
            value = value[0] if value else ""
        if value is None:
            return ""
        return str(value).strip()

    @classmethod
    def _parse_task_payload(cls, value: Any) -> tuple[str, list[dict[str, Any]]]:
        text = cls._as_text(value)
        if not text or text[0] not in "{[":
            return text, []
        try:
            payload = json.loads(text)
        except Exception:
            return text, []
        if not isinstance(payload, dict):
            return text, []

        task = payload.get("task")
        top_task = task.strip() if isinstance(task, str) and task.strip() else text
        raw_subtasks = payload.get("sub_tasks")
        subtasks: list[dict[str, Any]] = []
        if isinstance(raw_subtasks, list):
            for item in raw_subtasks:
                if not isinstance(item, dict):
                    continue
                subtask = item.get("task")
                range_value = item.get("range")
                if not isinstance(subtask, str) or not subtask.strip():
                    continue
                if (
                    not isinstance(range_value, list)
                    or len(range_value) < 2
                    or range_value[0] is None
                    or range_value[1] is None
                ):
                    continue
                try:
                    start = int(range_value[0])
                    end = int(range_value[1])
                except Exception:
                    continue
                if end < start:
                    start, end = end, start
                subtasks.append({"task": subtask.strip(), "start": start, "end": end})
        return top_task, subtasks

    @staticmethod
    def _sample_step(sample: dict[str, Any]) -> int:
        meta = sample.get("sample_meta")
        if isinstance(meta, dict) and meta.get("step_index") is not None:
            return int(meta["step_index"])
        if sample.get("step_index") is not None:
            return int(sample["step_index"])
        raise KeyError("HighPolicyTargetTransform requires sample_meta.step_index or step_index.")

    @staticmethod
    def _sample_episode_length(sample: dict[str, Any]) -> int | None:
        meta = sample.get("sample_meta")
        if isinstance(meta, dict) and meta.get("episode_length") is not None:
            return int(meta["episode_length"])
        if sample.get("episode_length") is not None:
            return int(sample["episode_length"])
        return None

    @staticmethod
    def _select_subtask(
        subtasks: list[dict[str, Any]],
        step_index: int,
    ) -> tuple[int, dict[str, Any] | None]:
        if not subtasks:
            return -1, None
        if step_index < int(subtasks[0]["start"]):
            return 0, subtasks[0]
        selected_idx = 0
        for idx, item in enumerate(subtasks):
            if int(item["start"]) > step_index:
                break
            selected_idx = idx
        return selected_idx, subtasks[selected_idx]

    @staticmethod
    def _progress(step_index: int, start: int, end: int) -> tuple[str, float, bool]:
        denom = max(int(end) - int(start), 1)
        ratio = (int(step_index) - int(start) + 1) / float(denom)
        ratio = max(0.0, min(1.0, ratio))
        if ratio >= 0.95:
            return "stop_ready", ratio, True
        if ratio >= 0.75:
            return "late", ratio, False
        if ratio >= 0.25:
            return "middle", ratio, False
        return "early", ratio, False

    @staticmethod
    def _coarse_motion(text: str) -> str:
        lowered = text.lower()
        parts = []
        if "stairs" in lowered or "stair" in lowered or "steps" in lowered:
            if "down" in lowered:
                parts.append("down")
            elif "up" in lowered:
                parts.append("up")
        if "turn left" in lowered or "left" in lowered:
            parts.append("left")
        if "turn right" in lowered or "right" in lowered:
            parts.append("right")
        if any(word in lowered for word in ("forward", "walk", "go", "move", "continue", "head")):
            parts.insert(0, "forward")
        return "_".join(dict.fromkeys(parts)) if parts else "navigate"

    @staticmethod
    def _landmark_from_text(text: str) -> str:
        def _clean_candidate(value: str) -> str:
            value = value.strip(" .,:;")
            trailing_clause_re = (
                r",\s+and\s+|"
                r"\s+and\s+(?:turn|walk|move|go|head|continue|stop)\b|"
                r"\s+to\s+(?:enter|exit|continue|turn|walk|move|go|head)\b"
            )
            value = re.split(
                trailing_clause_re,
                value,
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0]
            return value.strip(" .,:;")

        stripped = text.strip().rstrip(".")
        lowered = stripped.lower()
        stop_markers = [
            "stop at ",
            "stop near ",
            "wait at ",
            "wait near ",
        ]
        for marker in stop_markers:
            pos = lowered.rfind(marker)
            if pos < 0:
                continue
            candidate = _clean_candidate(stripped[pos + len(marker) :])
            if candidate:
                return candidate

        spatial_markers = [
            "toward ",
            "towards ",
            "beside ",
            "next to ",
            "in front of ",
            "near ",
            "at ",
        ]
        matches = [(lowered.find(marker), marker) for marker in spatial_markers if lowered.find(marker) >= 0]
        for pos, marker in sorted(matches, key=lambda item: item[0]):
            candidate = _clean_candidate(stripped[pos + len(marker) :])
            if candidate:
                return candidate
        return stripped

    @classmethod
    def _enactive_instruction(
        cls,
        subtask_text: str,
        landmark: str,
        progress: str,
    ) -> str:
        stage_goal = subtask_text.strip().rstrip(".")
        if progress == "early":
            return f"Begin this stage: {stage_goal}. Do not stop yet."
        if progress == "middle":
            return f"Continue this stage: {stage_goal}. Do not stop yet."
        if progress == "late":
            return f"You are close to completing this stage: {stage_goal}. Move carefully and prepare to stop."
        return f"Transition carefully at the target for this stage: {landmark}."

    @staticmethod
    def _state_text(
        *,
        stage_id: int,
        progress: str,
        progress_ratio: float,
        coarse_motion: str,
        next_landmark: str,
        stop_ready: bool,
    ) -> str:
        return (
            f"stage_id={stage_id}; "
            f"progress={progress}; "
            f"progress_ratio={progress_ratio:.2f}; "
            f"coarse_motion={coarse_motion}; "
            f"next_landmark={next_landmark}; "
            f"stop_ready={str(bool(stop_ready)).lower()}."
        )

    def _state_for_step(
        self,
        *,
        top_task: str,
        subtasks: list[dict[str, Any]],
        step_index: int,
        episode_length: int | None,
    ) -> tuple[int, str, str, str, bool, str, bool]:
        stage_id, subtask = self._select_subtask(subtasks, step_index)
        if subtask is None:
            text = top_task.strip().rstrip(".") or "Navigate to the goal"
            landmark = self._landmark_from_text(text)
            fallback_end = max(int(episode_length or 0), step_index + 1)
            progress, ratio, stop_ready = self._progress(step_index, 0, fallback_end)
            state = self._state_text(
                stage_id=-1,
                progress=progress,
                progress_ratio=ratio,
                coarse_motion=self._coarse_motion(text),
                next_landmark=landmark,
                stop_ready=stop_ready,
            )
            return -1, text, landmark, progress, stop_ready, state, True

        start = int(subtask["start"])
        end = int(subtask["end"])
        subtask_text = str(subtask["task"]).strip()
        landmark = self._landmark_from_text(subtask_text)
        is_final_stage = stage_id == len(subtasks) - 1
        effective_end = end
        if is_final_stage and episode_length is not None:
            effective_end = min(end, max(start + 1, int(episode_length)))
        progress, ratio, stop_ready = self._progress(step_index, start, effective_end)
        state = self._state_text(
            stage_id=stage_id,
            progress=progress,
            progress_ratio=ratio,
            coarse_motion=self._coarse_motion(subtask_text),
            next_landmark=landmark,
            stop_ready=stop_ready,
        )
        return stage_id, subtask_text, landmark, progress, stop_ready, state, is_final_stage

    def _render_for_step(
        self,
        *,
        top_task: str,
        subtasks: list[dict[str, Any]],
        step_index: int,
        episode_length: int | None,
    ) -> tuple[str, str, str]:
        stage_id, stage_text, landmark, progress, stop_ready, state, is_final_stage = self._state_for_step(
            top_task=top_task,
            subtasks=subtasks,
            step_index=step_index,
            episode_length=episode_length,
        )
        if stage_id == -1:
            if stop_ready:
                enactive_instruction = f"Stop at the target for this task: {landmark}."
            elif progress == "late":
                enactive_instruction = (
                    f"You are close to completing the task: {stage_text}. Move carefully and prepare to stop."
                )
            else:
                enactive_instruction = f"Continue the task: {stage_text}. Do not stop yet."
        elif progress == "stop_ready" and is_final_stage:
            enactive_instruction = f"Stop at the target for this task: {landmark}."
        else:
            enactive_instruction = self._enactive_instruction(stage_text, landmark, progress)

        if step_index <= 0:
            prev_state = self._state_text(
                stage_id=-1,
                progress="start",
                progress_ratio=0.0,
                coarse_motion="navigate",
                next_landmark=landmark,
                stop_ready=False,
            )
        else:
            _prev_stage_id, _prev_text, _prev_landmark, _prev_progress, _prev_stop_ready, prev_state, _ = (
                self._state_for_step(
                    top_task=top_task,
                    subtasks=subtasks,
                    step_index=step_index - 1,
                    episode_length=episode_length,
                )
            )
        return enactive_instruction, state, prev_state

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        top_task, subtasks = self._parse_task_payload(sample.get(self.instruction_key))
        step_index = self._sample_step(sample)
        episode_length = self._sample_episode_length(sample)
        enactive_instruction, state, prev_state = self._render_for_step(
            top_task=top_task,
            subtasks=subtasks,
            step_index=step_index,
            episode_length=episode_length,
        )

        sample[self.instruction_key] = top_task
        targets = sample.get(self.targets_key)
        if targets is None:
            targets = {}
        elif not isinstance(targets, dict):
            raise TypeError(f"{self.targets_key} must be a mapping")
        sample[self.targets_key] = {
            **targets,
            "high_policy_text": (f"ENACTIVE_INSTRUCTION: {enactive_instruction}\nHIGH_STATE: {state}"),
            "high_policy_summary": state,
            "high_policy_summary_context": prev_state,
        }
        return sample


class PointGoalInstructionTransform(Transform):
    """Render a point-goal instruction from current pose to episode goal pose.

    Coordinates are expressed in meters in the current local frame.
    """

    def __init__(
        self,
        keys: list[str] | None = None,
        state_key: str = "state",
        goal_state_key: str = "goal_state",
        override_nonempty: bool = True,
    ):
        super().__init__()
        self.keys = keys or ["instruction"]
        self.state_key = state_key
        self.goal_state_key = goal_state_key
        self.override_nonempty = bool(override_nonempty)

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        if self.state_key not in sample or self.goal_state_key not in sample:
            return sample

        cur = np.asarray(sample[self.state_key], dtype=np.float64).reshape(-1)
        goal = np.asarray(sample[self.goal_state_key], dtype=np.float64).reshape(-1)
        if cur.size < 4 or goal.size < 4:
            return sample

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

        for key in self.keys:
            value = sample.get(key)
            if not self.override_nonempty:
                if isinstance(value, list) and any(str(item or "").strip() for item in value):
                    continue
                if not isinstance(value, list) and str(value or "").strip():
                    continue
            if isinstance(value, list):
                sample[key] = [text]
            else:
                sample[key] = text
        return sample


# ---------------------------------------------------------------------------
# AssembleCollatorTransform
# ---------------------------------------------------------------------------


class AssembleCollatorTransform(Transform):
    """Assemble the final BatchFeature expected by VLACoTrainDataCollator.

    Reads ``sample["embodiment_id"]`` (injected by Dataset) for the
    embodiment tag — no hardcoded default.

    Args:
        max_state_dim: Zero-pad state to this size.
        max_action_dim: Zero-pad action to this size.
        action_horizon: Expected action sequence length.
        generator_memory_size: Number of generator frames.
    """

    def __init__(
        self,
        max_state_dim: int = 64,
        max_action_dim: int = 32,
        action_horizon: int = 32,
        generator_memory_size: int = 8,
    ):
        super().__init__()
        self.max_state_dim = max_state_dim
        self.max_action_dim = max_action_dim
        self.action_horizon = action_horizon
        self.generator_memory_size = generator_memory_size

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        # --- State: (1, 4) → (1, 1, 64) ---
        state = torch.as_tensor(sample["state"], dtype=torch.float32)
        if state.ndim == 1:
            state = state.unsqueeze(0)
        state_dim = state.shape[-1]
        if state_dim < self.max_state_dim:
            state = F.pad(state, (0, self.max_state_dim - state_dim))
        state = state.unsqueeze(0)  # (1, 1, 64)

        # --- Action: (32, 4) → (1, 32, 32) ---
        action = torch.as_tensor(sample["action"], dtype=torch.float32)
        action_dim = action.shape[-1]
        if action_dim < self.max_action_dim:
            action = F.pad(action, (0, self.max_action_dim - action_dim))
        action = action.unsqueeze(0)  # (1, 32, 32)

        # --- Action mask ---
        action_mask = torch.zeros_like(action)
        action_mask[..., :action_dim] = 1.0

        # --- Embodiment ID (from sample, injected by Dataset) ---
        emb_id = sample.get("embodiment_id", 0)
        embodiment_id = torch.tensor([int(emb_id)], dtype=torch.long)

        # --- Past actions (raw, not normalized): (32, 4) → (1, 32, 4) ---
        past_action_raw = sample.get("past_action_raw")
        if past_action_raw is not None:
            pa = torch.as_tensor(past_action_raw, dtype=torch.float32)
            past_actions = pa.unsqueeze(0)
        else:
            past_actions = torch.zeros(1, self.action_horizon, action_dim, dtype=torch.float32)

        action_input = BatchFeature(
            {
                "state": state,
                "action": action,
                "action_mask": action_mask,
                "embodiment_id": embodiment_id,
                "past_actions": past_actions,
            }
        )

        discrete_action_target = sample.get("discrete_action_target")
        if self._metadata.get("navigation_normalization") is not None:
            action_input["navigation_task"] = [self._metadata["navigation_task"]]
            action_input["normalization_task"] = [self._metadata["normalization_task"]]
        if discrete_action_target is not None:
            action_input["discrete_action_target"] = torch.as_tensor(discrete_action_target, dtype=torch.long).reshape(
                1
            )

        # --- World state (raw, not normalized) ---
        state_raw = sample.get("state_raw")
        if state_raw is not None:
            state_4d = torch.as_tensor(state_raw, dtype=torch.float32).view(-1)
        else:
            state_4d = torch.zeros(4, dtype=torch.float32)

        world_state_m = BatchFeature(
            {
                "generator_state": state_4d,
                "understander_state": state_4d.clone(),
            }
        )

        # --- understander_goal: (1, 4) → (4,) ---
        goal = sample.get("goal_pose")
        if goal is not None:
            understander_goal = torch.as_tensor(goal, dtype=torch.float32).view(-1)
        else:
            understander_goal = torch.zeros(4, dtype=torch.float32)

        # --- Images: (T, H, W, C) uint8 -> (1, T, C, H, W) float ---
        def _to_batched_video(value):
            video = DeferredImageTensor.from_value(value)
            if video.shape[-1] == 3:
                video = video.permute(0, 3, 1, 2)
            return video.unsqueeze(0).float()

        generator_images = None
        if "generator_images" in sample:
            generator_images = _to_batched_video(sample["generator_images"])

        if "understander_images" not in sample:
            raise KeyError(
                "understander_images is required by the VLA data collator. "
                "Check the dataset video keys / meta/modality.json or meta/info.json."
            )
        understander_images = _to_batched_video(sample["understander_images"])
        understander_current_view_images = None
        if "understander_current_view_images" in sample:
            understander_current_view_images = _to_batched_video(sample["understander_current_view_images"])

        # --- Language ---
        inst = sample.get("instruction", [""])
        instruction = inst[0] if isinstance(inst, list) else (inst or "")

        cot_raw = sample.get("cot", [""])
        cot = cot_raw[0] if isinstance(cot_raw, list) else (cot_raw or "")

        cot_summary_raw = sample.get("cot_summary", [""])
        cot_summary = cot_summary_raw[0] if isinstance(cot_summary_raw, list) else (cot_summary_raw or "")

        cot_summary_context_raw = sample.get("cot_summary_context", [""])
        cot_summary_context = (
            cot_summary_context_raw[0] if isinstance(cot_summary_context_raw, list) else (cot_summary_context_raw or "")
        )

        result = {
            "instruction": instruction,
            "cot": cot,
            "cot_summary": cot_summary,
            "cot_summary_context": cot_summary_context,
            "understander_images": understander_images,
            "action_input": action_input,
            "world_state_m": world_state_m,
            "understander_goal": understander_goal,
        }
        if understander_current_view_images is not None:
            result["understander_current_view_images"] = understander_current_view_images
        if generator_images is not None:
            result["generator_images"] = generator_images

        vm_pose = sample.get("visual_memory_pose_delta")
        if vm_pose is not None:
            result["visual_memory_pose_delta"] = torch.as_tensor(vm_pose, dtype=torch.float32).unsqueeze(0)
        vm_gaps = sample.get("visual_memory_frame_gaps")
        if vm_gaps is not None:
            result["visual_memory_frame_gaps"] = torch.as_tensor(vm_gaps, dtype=torch.long).unsqueeze(0)

        if "fps" in sample:
            result["fps"] = sample["fps"]
        if "embodiment_id" in sample:
            result["embodiment_id"] = sample["embodiment_id"]
        if isinstance(sample.get("sample_meta"), dict):
            result["sample_meta"] = dict(sample["sample_meta"])

        return BatchFeature(result)
