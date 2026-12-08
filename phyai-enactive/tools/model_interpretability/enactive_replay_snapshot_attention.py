#!/usr/bin/env python3
"""Replay saved navigation snapshots and extract exact generator attention."""

from __future__ import annotations

import argparse
import ast
import json
import logging
import os
import re
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, BatchFeature

from enactive.core.common.trajectory_ops import compute_understander_pose_delta_local
from enactive.modeling.components.fast_tokenizer import load_action_tokenizer
from enactive.runtime.inference.navigation.action_execution import build_model_action_plan
from enactive.runtime.inference.navigation.action_history_tokens import (
    format_hist_token_debug,
    past_actions_to_hist_abs,
)
from enactive.runtime.inference.navigation.checkpoint_runtime import (
    resolve_embodiment_id,
    resolve_reduce_action_horizon_stats,
    resolve_trajectory_representation,
    resolve_understander_image_size_from_checkpoint,
    resolve_valid_action_dim,
)
from enactive.runtime.inference.navigation.history_bounds import restore_history_action_bounds
from enactive.runtime.inference.common.stateful_policy import supports_stateful_policy
from enactive.runtime.inference.navigation.normalization import MetadataNormalizer, NavigationNormalizers, uses_task_normalization
from enactive.runtime.inference.navigation.realworld_explain import (
    RealworldExplainConfig,
    dump_realworld_explain_step,
    policy_memory_replay_factory,
)
from enactive.runtime.inference.common.action_noise import initial_noise_sha256
from enactive.core.checkpoint.loading import (
    find_action_tokenizer_config,
    resolve_prompt_path,
)
from enactive.runtime.inference.common.checkpoint import (
    resolve_num_inference_steps,
    resolve_state_input_mode,
    resolve_visual_memory_config,
)
from enactive.runtime.inference.common.model_modes import resolve_visual_memory_modes
from enactive.modeling.models.common.registry import load_enactive_model
from enactive.core.prompt.config import load_prompt_adapter, load_prompt_module


LOGGER = logging.getLogger("snapshot_attention")

CurrentViewTransform = Callable[
    [tuple[str, ...], list[Image.Image]],
    list[Image.Image],
]
HistoryTransform = Callable[[list[Image.Image]], list[Image.Image]]


def _parse_scalar(text: str, key: str) -> str:
    match = re.search(rf"^{re.escape(key)}:\s*(.*?)\s*$", text, flags=re.MULTILINE)
    return match.group(1).strip() if match else ""


def _parse_literal(text: str, key: str, default: Any = None) -> Any:
    raw = _parse_scalar(text, key)
    if not raw:
        return default
    try:
        return ast.literal_eval(raw)
    except (SyntaxError, ValueError):
        return default


def _parse_table(text: str, key: str) -> list[list[float]]:
    marker = f"[{key}]"
    if marker not in text:
        return []
    tail = text.split(marker, 1)[1]
    rows: list[list[float]] = []
    in_table = False
    for line in tail.splitlines():
        stripped = line.strip()
        if not stripped:
            if in_table:
                break
            continue
        if stripped.startswith("[") and in_table:
            break
        if stripped.startswith("step,"):
            in_table = True
            continue
        if not in_table:
            continue
        fields = [field.strip() for field in stripped.split(",")]
        if len(fields) < 5:
            break
        try:
            rows.append([float(value) for value in fields[1:5]])
        except ValueError:
            break
    return rows


def _atomic_write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(f"{path.suffix}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _snapshot_step(path: Path) -> int:
    text = path.read_text(encoding="utf-8", errors="replace")
    raw = _parse_scalar(text, "step_id")
    if not raw.isdigit():
        raise ValueError(f"snapshot has no integer step_id: {path}")
    return int(raw)


def _episode_payload(episode_dir: Path) -> dict[str, Any]:
    payloads = sorted(
        (episode_dir / "enactive_prompts").glob(
            "step_*/enactive_prompt_payload.json"
        )
    )
    if not payloads:
        raise ValueError(f"episode has no prompt payloads: {episode_dir}")
    return json.loads(payloads[0].read_text(encoding="utf-8"))


def _discover_episodes(snapshot_root: Path, requested: set[str]) -> list[Path]:
    episodes = []
    for directory in sorted(snapshot_root.iterdir()):
        if not directory.is_dir() or not list(directory.glob("infer_*.txt")):
            continue
        episode_id = str(_episode_payload(directory).get("episode_id", "")).strip()
        if not episode_id:
            raise ValueError(f"prompt payload has no episode_id: {directory}")
        if not requested or episode_id in requested:
            episodes.append(directory)
    if requested:
        found = {str(_episode_payload(path)["episode_id"]) for path in episodes}
        missing = sorted(requested - found)
        if missing:
            raise ValueError(f"requested episode IDs not found: {missing}")
    return episodes


class SnapshotAttentionRuntime:
    def __init__(self, checkpoint: Path, device: str) -> None:
        self.checkpoint = checkpoint.resolve(strict=True)
        self.device = torch.device(device)
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.model = load_enactive_model(self.checkpoint, torch_dtype="auto")
        self.processor = AutoProcessor.from_pretrained(
            self.checkpoint,
            fix_mistral_regex=True,
        )
        self.prompt_path, _ = resolve_prompt_path(self.checkpoint)
        self.prompt_adapter = load_prompt_adapter(self.prompt_path)
        self.prompt_module = load_prompt_module(self.prompt_path)
        self.prompt_runtime = self.prompt_adapter.resolve_runtime(
            None,
            recipe_name=Path(self.prompt_path).stem,
        )
        self.visual_memory_config = resolve_visual_memory_config(self.checkpoint)
        self.state_input_mode = resolve_state_input_mode(self.checkpoint)
        self.action_dim = resolve_valid_action_dim(self.checkpoint)
        self.trajectory_representation = resolve_trajectory_representation(
            self.checkpoint
        )
        self.num_inference_steps = resolve_num_inference_steps(self.checkpoint)
        self.embodiment_id = resolve_embodiment_id(self.checkpoint)
        self.image_height, self.image_width = (
            resolve_understander_image_size_from_checkpoint(self.checkpoint)
        )
        self.task_normalizers = NavigationNormalizers(self.checkpoint) if uses_task_normalization(self.checkpoint) else None
        self.normalizer = None if self.task_normalizers is not None else MetadataNormalizer(
            self.checkpoint / "vla_metadata.json",
            device=str(self.device),
            dtype=torch.float64,
            trajectory_representation=self.trajectory_representation,
            reduce_action_horizon_stats=resolve_reduce_action_horizon_stats(
                self.checkpoint
            ),
        )
        frame_count = int(getattr(self.prompt_module, "NUM_UNDERSTANDER_IMAGES", 10))
        if hasattr(self.model, "prepare_understander_processor_for_visual_memory"):
            self.model.prepare_understander_processor_for_visual_memory(
                self.processor,
                visual_memory=self.visual_memory_config,
                num_frames=frame_count,
                logger=LOGGER,
            )
        if hasattr(self.model, "set_state_input_mode"):
            self.model.set_state_input_mode(self.state_input_mode)
        if hasattr(self.model, "set_visual_memory_config"):
            self.model.set_visual_memory_config(self.visual_memory_config)
        if bool(getattr(self.model.config, "inject_rel_pose_generator", False)):
            raise ValueError(
                "snapshot attention replay does not support inject_rel_pose_generator"
            )
        self.model = self.model.to(self.device)
        self.model.eval()
        if self.prompt_adapter.uses_action_tokenizer:
            tokenizer_path = find_action_tokenizer_config(self.checkpoint)
            if tokenizer_path is None:
                raise FileNotFoundError(
                    f"action_tokenizer_config.json not found near {self.checkpoint}"
                )
            action_tokenizer = load_action_tokenizer(str(tokenizer_path))
            added = action_tokenizer.add_tokens_to_tokenizer(
                self.processor.tokenizer
            )
            if added > 0:
                self.model.understander.resize_token_embeddings(
                    len(self.processor.tokenizer)
                )
            self.model.set_action_tokenizer(action_tokenizer)
            if self.normalizer is not None:
                restore_history_action_bounds(
                    self.model, self.normalizer, action_dim=self.action_dim, logger=LOGGER,
                )
        self.explain_config = RealworldExplainConfig(
            enabled=True,
            save_replay=False,
            save_images=False,
            save_activations=False,
            save_attention=True,
            save_attention_weights=False,
            attention_layers="last",
            denoise_steps="last",
            save_gradient=False,
            save_und_embeds=False,
        )

    def _normalizer_for_snapshot(self, payload):
        normalizer = self.normalizer
        if self.task_normalizers is not None:
            provenance = payload.get("normalization") or {}
            task = provenance.get("navigation_task")
            if not task:
                raise ValueError("task-normalized snapshot requires normalization provenance")
            normalizer = self.task_normalizers.for_task(task, device=str(self.device))
            expected = normalizer.selection.to_dict()
            for key in ("navigation_task", "normalization_task", "state", "action"):
                if provenance.get(key) != expected[key]:
                    raise ValueError(f"snapshot normalization differs from checkpoint: {key}")
        return normalizer

    def _prepare_inputs(
        self,
        snapshot_path: Path,
        text: str,
        payload: dict[str, Any],
        history_states: list[np.ndarray],
        *,
        instruction_override: str | None = None,
        current_view_transform: CurrentViewTransform | None = None,
        history_transform: HistoryTransform | None = None,
    ) -> dict[str, Any]:
        normalizer = self._normalizer_for_snapshot(payload)
        if self.task_normalizers is not None and self.prompt_adapter.uses_action_tokenizer:
            restore_history_action_bounds(self.model, normalizer, action_dim=self.action_dim, logger=LOGGER)
        frame_dir_raw = _parse_scalar(text, "frame_dir")
        if not frame_dir_raw:
            raise ValueError(f"snapshot has no frame_dir: {snapshot_path}")
        frame_dir = (snapshot_path.parent / frame_dir_raw).resolve(strict=True)
        understander_paths = sorted(
            frame_dir.glob("understander_*.png"),
            key=lambda path: int(path.stem.rsplit("_", 1)[-1]),
        )
        pil_videos = [
            Image.open(path).convert("RGB").resize(
                (self.image_width, self.image_height),
                Image.Resampling.BILINEAR,
            )
            for path in understander_paths
        ]
        if history_transform is not None:
            pil_videos = history_transform(pil_videos)
        current_view_names = tuple(payload.get("current_view_names") or ())
        current_view_images = [
            Image.open(frame_dir / f"current_{name}.png").convert("RGB")
            for name in current_view_names
        ]
        if current_view_transform is not None:
            current_view_images = current_view_transform(
                current_view_names,
                current_view_images,
            )
        if len(pil_videos) != int(payload.get("num_understander_frames", -1)):
            raise ValueError(
                f"understander frame count mismatch in {snapshot_path}: "
                f"images={len(pil_videos)} payload={payload.get('num_understander_frames')}"
            )
        if len(current_view_images) != len(current_view_names):
            raise ValueError(
                f"current-view transform changed the view count in {snapshot_path}: "
                f"images={len(current_view_images)} names={len(current_view_names)}"
            )
        visual_modes = resolve_visual_memory_modes(
            self.model.config,
            num_understander_frames=len(pil_videos),
        )
        rendered = self.prompt_adapter.render_sample(
            processor=self.processor,
            instruction=(
                str(instruction_override)
                if instruction_override is not None
                else str(payload["instruction"])
            ),
            frames=pil_videos,
            use_video_mode=visual_modes.use_video_mode,
            current_image_only=(
                visual_modes.visual_memory_type == "video_vit"
                or visual_modes.geometry_current_image_only
            ),
            summary_context=str(payload.get("summary_context") or ""),
            geometry_tokens_enabled=visual_modes.geometry_memory_enabled,
            cognitive_map_tokens_enabled=visual_modes.cognitive_map_enabled,
            sub_mode=self.prompt_runtime.context_sub_mode,
            current_view_images=current_view_images,
            current_view_names=current_view_names,
            inference=True,
        )
        vlm_inputs = self.processor(
            text=[rendered.prompt_text],
            images=[rendered.images] if rendered.images else None,
            videos=rendered.videos if rendered.videos else None,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        vlm_inputs = {key: value.to(self.device) for key, value in vlm_inputs.items()}
        visual_memory_inputs: dict[str, torch.Tensor] = {}
        if visual_modes.use_video_vit_memory:
            memory_inputs = self.processor(
                text=[""],
                videos=[pil_videos],
                return_tensors="pt",
                padding=True,
            )
            visual_memory_inputs = {
                key: value.to(self.device) for key, value in memory_inputs.items()
            }

        state_norm = _parse_literal(text, "state_norm", [])
        if not isinstance(state_norm, list) or len(state_norm) < 4:
            raise ValueError(f"snapshot has no complete state_norm: {snapshot_path}")
        state = torch.zeros(
            (1, 1, 64),
            device=self.device,
            dtype=self.dtype,
        )
        state[0, 0, :4] = torch.tensor(
            state_norm[:4],
            device=self.device,
            dtype=self.dtype,
        )
        action_input = BatchFeature(
            {
                "state": state,
                "embodiment_id": torch.tensor(
                    [self.embodiment_id],
                    device=self.device,
                    dtype=torch.long,
                ),
            }
        )
        past_rows = _parse_table(text, "past_actions_interp_16")
        if not past_rows:
            raise ValueError(f"snapshot has no past_actions_interp_16: {snapshot_path}")
        past_actions = torch.tensor(
            past_rows,
            device=self.device,
            dtype=torch.float32,
        ).unsqueeze(0)

        understander_indices = _parse_literal(text, "understander_indices", [])
        if not isinstance(understander_indices, list) or len(understander_indices) != len(
            pil_videos
        ):
            raise ValueError(
                f"invalid understander_indices in {snapshot_path}: {understander_indices}"
            )
        indices = np.asarray(understander_indices, dtype=np.int64)
        scheduler = payload.get("history_scheduler") or {}
        if int(scheduler.get("appended_history_frames", -1)) != 1:
            raise ValueError(
                f"cannot exactly reconstruct multi-frame history append: {snapshot_path}"
            )
        if indices.size and (indices.min() < 0 or indices.max() >= len(history_states)):
            raise ValueError(
                f"understander indices exceed reconstructed history in {snapshot_path}"
            )
        selected_states = np.stack([history_states[int(index)] for index in indices])
        pose_delta = torch.from_numpy(
            compute_understander_pose_delta_local(selected_states)
        ).float().unsqueeze(0).to(self.device)
        frame_gaps = torch.from_numpy(indices - int(indices[-1])).long().unsqueeze(0)
        frame_gaps = frame_gaps.to(self.device)

        noise_metadata = payload.get("action_noise") or {}
        shape = tuple(int(value) for value in noise_metadata.get("shape") or ())
        seed = int(noise_metadata["seed"])
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        cpu_noise = torch.randn(
            shape,
            generator=generator,
            dtype=torch.float32,
            device="cpu",
        )
        std = float(noise_metadata.get("std", 1.0))
        if std != 1.0:
            cpu_noise.mul_(std)
        noise_hash = initial_noise_sha256(cpu_noise)
        expected_noise_hash = str(noise_metadata.get("initial_noise_sha256", ""))
        return {
            "normalizer": normalizer,
            "frame_dir": frame_dir,
            "pil_videos": pil_videos,
            "current_view_names": current_view_names,
            "current_view_images": current_view_images,
            "vlm_inputs": vlm_inputs,
            "visual_memory_inputs": visual_memory_inputs,
            "action_input": action_input,
            "past_actions": past_actions,
            "pose_delta": pose_delta,
            "frame_gaps": frame_gaps,
            "initial_noise": cpu_noise.to(self.device),
            "noise_hash": noise_hash,
            "expected_noise_hash": expected_noise_hash,
            "formatted_prompt": rendered.prompt_text,
        }

    def infer_prepared(
        self,
        prepared: dict[str, Any],
        *,
        return_intermediates: bool,
        policy_state=None,
    ) -> tuple[dict[str, Any], Any]:
        """Run one prepared snapshot input and build its canonical action plan."""
        state_kwargs = {}
        if supports_stateful_policy(self.model.get_stream_capabilities()):
            if policy_state is None:
                raise ValueError("Pi-TTT snapshot replay requires the original in-memory policy_state; saved snapshots contain no fast state")
            state_kwargs["policy_state"] = policy_state
        elif policy_state is not None:
            raise ValueError("policy_state is only supported for stateful models")
        normalizer = prepared["normalizer"]
        with torch.no_grad(), torch.autocast(
            device_type=self.device.type,
            dtype=self.dtype,
            enabled=self.dtype != torch.float32,
        ):
            result = self.model.get_action(
                input_ids=prepared["vlm_inputs"].get("input_ids"),
                attention_mask=prepared["vlm_inputs"].get("attention_mask"),
                prompt_input_ids=prepared["vlm_inputs"].get("input_ids"),
                prompt_attention_mask=prepared["vlm_inputs"].get("attention_mask"),
                pixel_values=prepared["vlm_inputs"].get("pixel_values"),
                pixel_values_videos=prepared["vlm_inputs"].get("pixel_values_videos"),
                image_grid_thw=prepared["vlm_inputs"].get("image_grid_thw"),
                video_grid_thw=prepared["vlm_inputs"].get("video_grid_thw"),
                visual_memory_pixel_values_videos=prepared["visual_memory_inputs"].get(
                    "pixel_values_videos"
                ),
                visual_memory_video_grid_thw=prepared["visual_memory_inputs"].get(
                    "video_grid_thw"
                ),
                visual_memory_pose_delta=prepared["pose_delta"],
                visual_memory_frame_gaps=prepared["frame_gaps"],
                generator_images=None,
                action_input=prepared["action_input"],
                initial_noise=prepared["initial_noise"],
                num_inference_steps=self.num_inference_steps,
                action_dim=self.action_dim,
                inject_rel_pose_generator=False,
                normalizer=normalizer,
                past_actions=prepared["past_actions"],
                generator_prompt_only=self.prompt_runtime.generator_prompt_only,
                infer_generate=self.prompt_runtime.infer_generate,
                return_intermediates=return_intermediates,
                **state_kwargs,
            )
        denormalized = normalizer.denormalize_action_pred(
            result["action_pred"][..., : self.action_dim]
        )
        action_plan = build_model_action_plan(
            denormalized[0].detach().float().cpu().numpy(),
            trajectory_representation=self.trajectory_representation,
            nominal_execute_horizon=8,
            single_step_student=False,
        )
        return result, action_plan

    def replay_step(
        self,
        *,
        snapshot_root: Path,
        snapshot_path: Path,
        payload: dict[str, Any],
        history_states: list[np.ndarray],
        output_root: Path,
        tolerance: float,
        policy_state=None,
    ) -> dict[str, Any]:
        text = snapshot_path.read_text(encoding="utf-8", errors="replace")
        step_id = int(_parse_scalar(text, "step_id"))
        episode_id = str(payload["episode_id"])
        prepared = self._prepare_inputs(
            snapshot_path,
            text,
            payload,
            history_states,
        )
        saved_prompt = (
            snapshot_path.parent
            / "enactive_prompts"
            / f"step_{step_id:05d}"
            / "enactive_formatted_prompt.txt"
        ).read_text(encoding="utf-8")
        prompt_match = prepared["formatted_prompt"] == saved_prompt
        result, action_plan = self.infer_prepared(
            prepared,
            return_intermediates=True,
            policy_state=policy_state,
        )
        recorded = torch.tensor(
            _parse_table(text, "action_pred_normalized"),
            dtype=torch.float32,
        )
        replayed = result["action_pred"][0, :, : self.action_dim].detach().float().cpu()
        if recorded.shape != replayed.shape:
            raise ValueError(
                f"recorded/replayed action shape mismatch in {snapshot_path}: "
                f"{tuple(recorded.shape)} vs {tuple(replayed.shape)}"
            )
        action_error = float((recorded - replayed).abs().max().item())
        noise_match = prepared["noise_hash"] == prepared["expected_noise_hash"]
        validation = {
            "exact_replay": False,
            "prompt_exact_match": prompt_match,
            "noise_sha256_match": noise_match,
            "noise_sha256": prepared["noise_hash"],
            "expected_noise_sha256": prepared["expected_noise_hash"],
            "action_max_abs_error": action_error,
            "attention_action_max_abs_error": None,
            "tolerance": float(tolerance),
            "source_snapshot": str(snapshot_path),
            "source_snapshot_relative": str(snapshot_path.relative_to(snapshot_root)),
        }
        hist_abs = past_actions_to_hist_abs(prepared["past_actions"])
        hist_tokens = format_hist_token_debug(
            self.model,
            self.processor.tokenizer,
            prepared["past_actions"],
        )
        decision = {
            "response_extra": {
                "trajectory": action_plan.full_trajectory.tolist(),
                "stop": bool(_parse_literal(text, "stop_predicted", False)),
                "stop_endpoint_threshold_m": _parse_literal(
                    text,
                    "stop_endpoint_threshold_m",
                    None,
                ),
            },
            "stop_reason": _parse_scalar(text, "stop_reason"),
            "replay_validation": validation,
        }
        explain_dir = dump_realworld_explain_step(
            model=self.model,
            processor=self.processor,
            config=self.explain_config,
            debug_base_dir=output_root / "episodes",
            folder_name=episode_id,
            sim_obs=SimpleNamespace(
                episode_id=episode_id,
                scene_id=str(payload.get("scene_id", "")),
            ),
            step_id=step_id,
            act_call_index=int(
                (payload.get("history_scheduler") or {}).get(
                    "act_call_index",
                    step_id,
                )
            ),
            num_inference_steps=self.num_inference_steps,
            action_dim=self.action_dim,
            result=result,
            vlm_inputs=prepared["vlm_inputs"],
            visual_memory_inputs=prepared["visual_memory_inputs"],
            action_input=prepared["action_input"],
            past_actions_t=prepared["past_actions"],
            hist_abs_path=hist_abs,
            hist_token_text=hist_tokens,
            vm_pose_delta_t=prepared["pose_delta"],
            vm_frame_gaps_t=prepared["frame_gaps"],
            geometry_token_spans=None,
            generator_images=None,
            pil_videos=prepared["pil_videos"],
            formatted_prompt=prepared["formatted_prompt"],
            prompt_payload={
                **payload,
                "source_snapshot": validation["source_snapshot_relative"],
            },
            decision_payload=decision,
            initial_noise=prepared["initial_noise"],
            generator_memory_context_factory=(
                policy_memory_replay_factory(self.model, policy_state, action_dim=self.action_dim)
                if policy_state is not None else None
            ),
            logger=LOGGER,
        )
        if explain_dir is None:
            raise RuntimeError(f"attention dump was not created for {snapshot_path}")
        current_views_dir = explain_dir / "current_views"
        current_views_dir.mkdir(parents=True, exist_ok=True)
        for name, image in zip(
            prepared["current_view_names"],
            prepared["current_view_images"],
            strict=True,
        ):
            image.save(current_views_dir / f"{name}.jpg", quality=92)
        metadata_path = explain_dir / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        attention_error = (metadata.get("attention_summary") or {}).get(
            "action_replay_max_abs_error"
        )
        validation["attention_action_max_abs_error"] = attention_error
        validation["exact_replay"] = bool(
            prompt_match
            and noise_match
            and action_error <= tolerance
            and isinstance(attention_error, (int, float))
            and float(attention_error) <= tolerance
            and not (metadata.get("attention_summary") or {}).get("error")
        )
        metadata["replay_validation"] = validation
        metadata["decision"]["replay_validation"] = validation
        _atomic_write_json(metadata_path, metadata)
        return validation


def _episode_snapshots(episode_dir: Path) -> list[Path]:
    return sorted(episode_dir.glob("infer_*.txt"), key=_snapshot_step)


def _history_states(paths: list[Path]) -> list[np.ndarray]:
    states = []
    for path in paths:
        text = path.read_text(encoding="utf-8", errors="replace")
        value = _parse_literal(text, "state_global_raw", None)
        if not isinstance(value, list) or len(value) < 4:
            raise ValueError(f"snapshot has no state_global_raw: {path}")
        states.append(np.asarray(value[:4], dtype=np.float32))
    return states


def _progress_path(output_root: Path, shard_index: int) -> Path:
    path = output_root / "progress" / f"shard_{shard_index:03d}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _completed_validation(
    output_root: Path,
    episode_id: str,
    step_id: int,
    tolerance: float,
) -> dict[str, Any] | None:
    metadata_path = (
        output_root
        / "episodes"
        / episode_id
        / "enactive_explain"
        / f"sample_{step_id:06d}"
        / "metadata.json"
    )
    if not metadata_path.is_file():
        return None
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    validation = metadata.get("replay_validation")
    attention_summary = metadata.get("attention_summary") or {}
    attention_path = metadata_path.parent / "attention_average_per_token.npy"
    token_importance_path = metadata_path.parent / "token_importance.json"
    if (
        isinstance(validation, dict)
        and validation.get("exact_replay") is True
        and validation.get("prompt_exact_match") is True
        and validation.get("noise_sha256_match") is True
        and isinstance(validation.get("action_max_abs_error"), (int, float))
        and float(validation["action_max_abs_error"]) <= tolerance
        and isinstance(
            validation.get("attention_action_max_abs_error"),
            (int, float),
        )
        and float(validation["attention_action_max_abs_error"]) <= tolerance
        and not attention_summary.get("error")
        and attention_summary.get("captured_denoise_steps")
        and attention_path.is_file()
        and token_importance_path.is_file()
    ):
        token_importance = json.loads(
            token_importance_path.read_text(encoding="utf-8")
        )
        attention_average = (token_importance.get("segment_summary") or {}).get(
            "attention_average"
        )
        per_token = np.load(attention_path, mmap_mode="r")
        if (
            isinstance(attention_average, dict)
            and attention_average
            and per_token.size > 0
            and np.isfinite(per_token).all()
        ):
            return validation
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--snapshot-root",
        type=Path,
        required=True,
        help="Directory containing completed episode snapshot directories.",
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--episodes",
        default="",
        help="Optional comma-separated exact episode IDs.",
    )
    parser.add_argument("--max-episodes", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    snapshot_root = args.snapshot_root.resolve(strict=True)
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    if args.num_shards <= 0 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("shard-index must be in [0, num-shards)")
    requested = {
        value.strip() for value in str(args.episodes).split(",") if value.strip()
    }
    episodes = _discover_episodes(snapshot_root, requested)
    if args.max_episodes > 0:
        episodes = episodes[: args.max_episodes]
    episodes = episodes[args.shard_index :: args.num_shards]
    if not episodes:
        raise ValueError("no snapshot episodes selected for this shard")
    runtime = SnapshotAttentionRuntime(args.checkpoint, args.device)
    completed_steps = 0
    failures: list[dict[str, str]] = []
    total_steps = sum(len(_episode_snapshots(path)) for path in episodes)
    progress_path = _progress_path(output_root, args.shard_index)
    for episode_index, episode_dir in enumerate(episodes, start=1):
        payload_by_step = {
            int(payload["step_id"]): payload
            for payload_path in sorted(
                (episode_dir / "enactive_prompts").glob(
                    "step_*/enactive_prompt_payload.json"
                )
            )
            for payload in [json.loads(payload_path.read_text(encoding="utf-8"))]
        }
        snapshots = _episode_snapshots(episode_dir)
        states = _history_states(snapshots)
        episode_id = str(_episode_payload(episode_dir)["episode_id"])
        LOGGER.info(
            "episode %d/%d %s steps=%d",
            episode_index,
            len(episodes),
            episode_id,
            len(snapshots),
        )
        for snapshot_index, snapshot_path in enumerate(snapshots):
            step_id = _snapshot_step(snapshot_path)
            try:
                validation = _completed_validation(
                    output_root,
                    episode_id,
                    step_id,
                    args.tolerance,
                )
                if validation is None:
                    validation = runtime.replay_step(
                        snapshot_root=snapshot_root,
                        snapshot_path=snapshot_path,
                        payload=payload_by_step[step_id],
                        history_states=states[: snapshot_index + 1],
                        output_root=output_root,
                        tolerance=args.tolerance,
                    )
                if not validation["exact_replay"]:
                    raise RuntimeError(
                        "exact replay validation failed: "
                        + json.dumps(validation, sort_keys=True)
                    )
                completed_steps += 1
            except Exception as exc:
                LOGGER.exception("failed %s step=%d", episode_id, step_id)
                failures.append(
                    {
                        "episode_id": episode_id,
                        "step_id": str(step_id),
                        "error": repr(exc),
                    }
                )
            _atomic_write_json(
                progress_path,
                {
                    "schema": "enactive_snapshot_attention_progress",
                    "schema_version": 1,
                    "checkpoint": str(runtime.checkpoint),
                    "snapshot_root": str(snapshot_root),
                    "output_root": str(output_root),
                    "shard_index": args.shard_index,
                    "num_shards": args.num_shards,
                    "episodes_total": len(episodes),
                    "episode_index": episode_index,
                    "episode_id": episode_id,
                    "steps_total": total_steps,
                    "steps_completed": completed_steps,
                    "failures": failures,
                    "attention_config": asdict(runtime.explain_config),
                },
            )
    if failures:
        raise SystemExit(
            f"snapshot attention completed with {len(failures)} failed steps; "
            f"see {progress_path}"
        )
    LOGGER.info("completed exact attention replay: %d steps", completed_steps)


if __name__ == "__main__":
    main()
