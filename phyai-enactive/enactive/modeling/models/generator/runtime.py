"""Generator-family loading and online policy runtime."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

from enactive.core.common.image_processing import to_image_tensor, resize_area_image
import torch._dynamo

from enactive.core.checkpoint.loading import resolve_prompt_path


torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 800)


DROID_VIEW_KEYS = (
    "video.exterior_image_1_left",
    "video.exterior_image_2_left",
    "video.wrist_image_left",
)
DROID_POLICY_IMAGE_HW = (176, 320)


def _resolve_tokenizer_path(model: Any, checkpoint: str | Path) -> str:
    configured = str(getattr(model.input_normalizer, "tokenizer_path", "") or "").strip()
    if configured and configured != "google/umt5-xxl":
        return configured
    root = Path(checkpoint).expanduser().resolve()
    if (root / "tokenizer.json").is_file():
        return str(root)
    return configured or "google/umt5-xxl"


def configure_generator_runtime(
    model: Any,
    *,
    checkpoint: str | Path,
    embodiment: str | None = None,
    prompt_path: str | None = None,
) -> None:
    """Configure checkpoint-local prompt/tokenizer assets on a loaded model."""

    resolved_prompt, _ = resolve_prompt_path(
        checkpoint,
        prompt_path=prompt_path,
        repo_root=Path(__file__).resolve().parents[4],
        require_checkpoint=False,
    )
    resolved_embodiment = str(
        embodiment
        or os.getenv("ENACTIVE_POLICY_EMBODIMENT", "")
        or getattr(model.config, "embodiment_tag", "")
        or "oxe_droid"
    )
    model.input_normalizer.configure(
        prompt_path=resolved_prompt,
        tokenizer_path=_resolve_tokenizer_path(model, checkpoint),
        embodiment=resolved_embodiment,
    )
    if not bool(getattr(model, "_generator_post_initialized", False)):
        model.post_initialize()
        model._generator_post_initialized = True


def _load_droid_policy_stats(checkpoint: str | Path, embodiment: str) -> dict[str, np.ndarray]:
    path = Path(checkpoint).expanduser().resolve() / "experiment_cfg" / "metadata.json"
    if not path.is_file():
        raise FileNotFoundError(f"Generator policy metadata not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    try:
        stats = payload[embodiment]["statistics"]
        selected = {
            "state_joint_q01": stats["state"]["joint_position"]["q01"],
            "state_joint_q99": stats["state"]["joint_position"]["q99"],
            "state_gripper_q01": stats["state"]["gripper_position"]["q01"],
            "state_gripper_q99": stats["state"]["gripper_position"]["q99"],
            "action_joint_q01": stats["action"]["joint_position"]["q01"],
            "action_joint_q99": stats["action"]["joint_position"]["q99"],
            "action_gripper_q01": stats["action"]["gripper_position"]["q01"],
            "action_gripper_q99": stats["action"]["gripper_position"]["q99"],
        }
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Generator policy metadata is missing {embodiment} q01/q99 statistics") from exc
    result = {key: np.asarray(value, dtype=np.float64) for key, value in selected.items()}
    for prefix in ("state_joint", "state_gripper", "action_joint", "action_gripper"):
        if not np.all(result[f"{prefix}_q99"] > result[f"{prefix}_q01"]):
            raise ValueError(f"Generator {prefix} q99 must be greater than q01")
    return result


def _q99_normalize(value: np.ndarray, q01: np.ndarray, q99: np.ndarray) -> np.ndarray:
    return 2.0 * (value - q01) / (q99 - q01) - 1.0


def _q99_denormalize(value: np.ndarray, q01: np.ndarray, q99: np.ndarray) -> np.ndarray:
    return (value + 1.0) / 2.0 * (q99 - q01) + q01


def _checkpoint_action_horizon(model: Any) -> int:
    action_horizon = getattr(model, "action_horizon", None)
    if action_horizon is None or int(action_horizon) <= 0:
        raise ValueError(
            "Generator checkpoint does not record a positive action_horizon; re-export it from a Data YAML"
        )
    return int(action_horizon)


def configure_generator_policy_input_runtime(
    model: Any,
    *,
    checkpoint: str | Path,
    manifest: dict[str, Any],
    num_inference_steps: int,
) -> dict[str, Any]:
    del num_inference_steps
    if manifest.get("model_family") != "generator":
        raise ValueError("Generator policy runtime requires a Generator checkpoint")
    configure_generator_runtime(model, checkpoint=checkpoint)
    embodiment = str(model.input_normalizer.embodiment)
    model._generator_policy_stats = _load_droid_policy_stats(checkpoint, embodiment)
    model._generator_policy_image_hw = DROID_POLICY_IMAGE_HW
    action_horizon = _checkpoint_action_horizon(model)
    return {
        "model_action_horizon": action_horizon,
        "model_action_dim": int(model.action_dim or 32),
        "policy_action_horizon": action_horizon,
        "policy_action_dim": 8,
        "embodiment": embodiment,
    }


def build_generator_policy_inputs(
    model: Any,
    *,
    instruction: str,
    rgb_views: dict[str, np.ndarray],
    proprio_state: np.ndarray | None,
    device: torch.device,
) -> dict[str, Any]:
    stats = getattr(model, "_generator_policy_stats", None)
    if stats is None:
        raise RuntimeError("Generator online policy runtime is not configured")
    missing = [name for name in ("base", "left_wrist") if name not in rgb_views]
    if missing:
        raise ValueError(f"Generator policy input is missing image views: {missing}")
    state = np.asarray(proprio_state, dtype=np.float64).reshape(-1)
    if state.shape != (8,) or not np.all(np.isfinite(state)):
        raise ValueError(f"Generator DROID proprio_state must be finite shape (8,), got {state.shape}")
    joint, gripper = state[:7], state[7:8]
    joint_n = _q99_normalize(joint, stats["state_joint_q01"], stats["state_joint_q99"])
    gripper_n = _q99_normalize(gripper, stats["state_gripper_q01"], stats["state_gripper_q99"])
    height, width = model._generator_policy_image_hw

    def resize(image: Any) -> torch.Tensor:
        pixels = to_image_tensor(image, device=device).to(torch.uint8)
        return resize_area_image(pixels, (height, width)).permute(1, 2, 0).contiguous()

    base = resize(rgb_views["base"])
    secondary = resize(rgb_views.get("secondary", base))
    wrist = resize(rgb_views["left_wrist"])
    return {
        "video.exterior_image_1_left": base[None],
        "video.exterior_image_2_left": secondary[None],
        "video.wrist_image_left": wrist[None],
        "state.joint_position": joint_n[None].astype(np.float32),
        "state.gripper_position": gripper_n[None].astype(np.float32),
        "annotation.language.language_instruction": str(instruction),
    }


def infer_generator_policy(model: Any, inputs: dict[str, Any]) -> dict[str, Any]:
    return dict(model.lazy_joint_video_action(inputs))


def decode_generator_policy_actions(
    model: Any,
    output: dict[str, Any],
    *,
    proprio_state: np.ndarray | None,
) -> np.ndarray:
    prediction = output.get("action_pred")
    if prediction is None:
        raise ValueError("Generator policy output is missing action_pred")
    if isinstance(prediction, torch.Tensor):
        prediction = prediction.detach().to(dtype=torch.float32).cpu().numpy()
    normalized = np.asarray(prediction, dtype=np.float64)
    if normalized.ndim == 3 and normalized.shape[0] == 1:
        normalized = normalized[0]
    if normalized.ndim != 2 or normalized.shape[1] < 8:
        raise ValueError(f"Generator action_pred must be [horizon, >=8], got {normalized.shape}")
    state = np.asarray(proprio_state, dtype=np.float64).reshape(-1)
    if state.shape != (8,):
        raise ValueError(f"Generator DROID proprio_state must have shape (8,), got {state.shape}")
    stats = model._generator_policy_stats
    joint_rel = _q99_denormalize(
        normalized[:, :7],
        stats["action_joint_q01"],
        stats["action_joint_q99"],
    )
    joint_abs = joint_rel + state[None, :7]
    gripper = _q99_denormalize(
        normalized[:, 7:8],
        stats["action_gripper_q01"],
        stats["action_gripper_q99"],
    )
    return np.ascontiguousarray(np.concatenate((joint_abs, gripper), axis=-1), dtype=np.float32)


__all__ = [
    "DROID_POLICY_IMAGE_HW",
    "DROID_VIEW_KEYS",
    "build_generator_policy_inputs",
    "configure_generator_policy_input_runtime",
    "configure_generator_runtime",
    "decode_generator_policy_actions",
    "infer_generator_policy",
]
