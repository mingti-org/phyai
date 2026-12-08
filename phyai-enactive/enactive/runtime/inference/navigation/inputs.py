"""Canonical navigation-policy input materialization."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from transformers import BatchFeature

from enactive.runtime.inference.navigation.visual import (
    ablate_visual_history_frames,
    rgb_mapping_quality,
)
from enactive.core.common.image_processing import resize_uint8_image, resize_linear_image, to_image_tensor


@dataclass
class NavigationInputBundle:
    generator_images: torch.Tensor | None
    action_input: BatchFeature
    image_frames: list[torch.Tensor]
    raw_rgb_np: np.ndarray
    instruction: str
    obs: dict
    history_scheduler_debug: dict
    action_state_source: str
    action_state_raw: np.ndarray


@dataclass
class NavigationHistoryAppend:
    raw_rgb_np: np.ndarray
    instruction: str
    obs: dict
    history_scheduler_debug: dict


def append_sim_history(
    sim_obs,
    *,
    history,
    selected_understander_sampling: dict,
    history_scheduler_debug: dict,
    logger,
    skip_append: bool = False,
) -> NavigationHistoryAppend:
    """Append one simulator observation without materializing model inputs."""
    instruction = sim_obs.instruction
    rgb = sim_obs.rgb
    obs = sim_obs.raw
    state_vec = sim_obs.state_xyzyaw
    history_samples = list(getattr(sim_obs, "history_samples", []) or [])
    logger.info("Instruction: %s", instruction)
    rgb_mean = rgb.mean(axis=(0, 1))
    rgb_black_frac = float((rgb < 5).all(axis=2).mean())
    logger.info(
        "RGB stats: shape=%s dtype=%s min=%d max=%d mean=[%.1f, %.1f, %.1f] black_frac=%.4f",
        rgb.shape,
        rgb.dtype,
        int(rgb.min()),
        int(rgb.max()),
        float(rgb_mean[0]),
        float(rgb_mean[1]),
        float(rgb_mean[2]),
        rgb_black_frac,
    )
    if rgb_black_frac > 0.95:
        logger.warning("Received an almost-black RGB frame from simulator/client; model inputs will also be black.")
    mapping_ok, mapping_quality = rgb_mapping_quality(rgb)
    if not mapping_ok:
        logger.warning("RGB frame excluded from slow-planner mapping input: %s", mapping_quality)

    history.understander_sampling = dict(selected_understander_sampling)
    appended_history = 0
    if not skip_append:
        for sample in history_samples:
            sample_rgb = sample.get("rgb")
            sample_state = sample.get("state_xyzyaw")
            if sample_rgb is None or sample_state is None:
                continue
            history.update(sample_rgb, sample_state, instruction=instruction)
            appended_history += 1
        if appended_history <= 0:
            history.update(rgb, state_vec, instruction=instruction)
            appended_history = 1
    elif not getattr(history, "understander_raw_frames", None):
        raise ValueError("cannot reuse a segment observation before history is initialized")
    debug = {
        **history_scheduler_debug,
        "client_history_samples": int(len(history_samples)),
        "appended_history_frames": int(appended_history),
        "history_buffer_frames": int(len(getattr(history, "understander_raw_frames", []) or [])),
        "segment_replan_reused_observation": bool(skip_append),
    }
    logger.info("state_history last frame: %s", state_vec.tolist())
    logger.info(
        "History scheduler: mode=%s reason=%s selected=%s client_history=%d appended=%d buffer=%d",
        debug.get("mode"),
        debug.get("reason"),
        selected_understander_sampling,
        int(len(history_samples)),
        int(appended_history),
        int(len(getattr(history, "understander_raw_frames", []) or [])),
    )
    return NavigationHistoryAppend(
        raw_rgb_np=rgb,
        instruction=instruction,
        obs=obs,
        history_scheduler_debug=debug,
    )


def materialize_sim_inputs(
    history_append: NavigationHistoryAppend,
    *,
    history,
    cfg,
    device: str,
    dtype: torch.dtype,
    uses_generator_images: bool,
    selected_understander_sampling: dict,
    history_scheduler_debug: dict | None = None,
    logger,
) -> NavigationInputBundle:
    """Materialize low-policy tensors using the final history profile for this act."""
    history.understander_sampling = dict(selected_understander_sampling)
    debug = dict(history_scheduler_debug or history_append.history_scheduler_debug)

    relative_states = history.get_generator_states_np()
    action_state_source = (
        str(getattr(cfg, "action_state_source", "episode_relative") or "episode_relative").strip().lower()
    )
    if action_state_source == "adapter_state":
        adapter_state = history.get_current_global_state()
        if adapter_state is None:
            raise ValueError("adapter_state requested before simulator state was initialized")
        action_state_raw = np.asarray(adapter_state, dtype=np.float32).reshape(4)
    elif action_state_source == "zero":
        action_state_raw = np.zeros(4, dtype=np.float32)
    elif action_state_source == "episode_relative":
        action_state_raw = np.asarray(relative_states[-1], dtype=np.float32).reshape(4)
    else:
        raise ValueError(f"unsupported action_state_source: {action_state_source!r}")
    generator_images = None
    if uses_generator_images:
        # Retain both legacy resize stages when a non-default history size is
        # configured; collapsing them changes the sampled pixels.
        generator_images = (
            torch.stack(
                [
                    resize_linear_image(
                        resize_linear_image(to_image_tensor(frame, device=device), (history.H, history.W)),
                        (224, 224),
                    )
                    for frame in history.get_generator_frames()
                ]
            )
            .unsqueeze(0)
            .to(dtype=dtype)
        )

    state_tensor = torch.zeros(1, 1, 64, device=device, dtype=torch.float64)
    state_tensor[..., :4] = (
        torch.from_numpy(action_state_raw)
        .reshape(1, 1, 4)
        .to(
            device=device,
            dtype=torch.float64,
        )
    )

    action_input = BatchFeature(
        {
            "state": state_tensor,
            "embodiment_id": torch.tensor([cfg.embodiment_id], dtype=torch.long, device=device),
        }
    )

    vlm_frames_np = history.get_understander_input()
    if debug.get("mode") == "visual_diverse":
        debug = {
            **debug,
            "visual_diverse_pool": dict(getattr(history, "visual_diverse_last_debug", {}) or {}),
        }
    image_frames = []
    for frame_np in vlm_frames_np:
        frame_tensor = to_image_tensor(frame_np, device=device)
        if frame_tensor.dtype.is_floating_point:
            frame_tensor = frame_tensor.clamp(0, 255)
        frame_uint8 = frame_tensor.to(torch.uint8)
        image_frames.append(
            resize_uint8_image(frame_uint8, (cfg.understander_image_height, cfg.understander_image_width))
        )
    if cfg.visual_history_ablation_mode != "none":
        logger.info(
            "Applying visual history ablation: mode=%s frames=%d",
            cfg.visual_history_ablation_mode,
            len(image_frames),
        )
        image_frames = ablate_visual_history_frames(image_frames, mode=cfg.visual_history_ablation_mode)

    return NavigationInputBundle(
        generator_images=generator_images,
        action_input=action_input,
        image_frames=image_frames,
        raw_rgb_np=history_append.raw_rgb_np,
        instruction=history_append.instruction,
        obs=history_append.obs,
        history_scheduler_debug=debug,
        action_state_source=action_state_source,
        action_state_raw=action_state_raw.copy(),
    )
