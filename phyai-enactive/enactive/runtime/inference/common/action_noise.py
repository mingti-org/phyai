"""Request-stable initial noise for stochastic action generators."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping

import torch


ACTION_NOISE_MODES = frozenset({"auto", "stable", "random"})
DEFAULT_ACTION_NOISE_NAMESPACE = "enactive"


@dataclass(frozen=True)
class PreparedActionNoise:
    initial_noise: torch.Tensor | None
    metadata: dict[str, Any]


def normalize_action_noise_mode(value: str | None) -> str:
    mode = str(value or "auto").strip().lower() or "auto"
    if mode not in ACTION_NOISE_MODES:
        choices = ", ".join(sorted(ACTION_NOISE_MODES))
        raise ValueError(f"Unsupported action-noise mode {mode!r}; expected one of: {choices}")
    return mode


def normalize_action_noise_namespace(value: str | None) -> str:
    """Return a path-independent namespace for reproducible paired evaluation."""

    return str(value or "").strip() or DEFAULT_ACTION_NOISE_NAMESPACE


def _mapping_candidates(mapping: Mapping[str, Any] | None):
    if not isinstance(mapping, Mapping):
        return
    yield mapping
    for key in ("observation", "run_metadata", "policy_context"):
        nested = mapping.get(key)
        if isinstance(nested, Mapping):
            yield nested
            run_metadata = nested.get("run_metadata")
            if isinstance(run_metadata, Mapping):
                yield run_metadata


def resolve_rollout_index(*mappings: Mapping[str, Any] | None) -> tuple[int, str]:
    """Resolve the rollout discriminator carried by benchmark/RL requests."""

    for mapping in mappings:
        for candidate in _mapping_candidates(mapping):
            for key in ("rollout_index", "group_rollout_index"):
                if key not in candidate:
                    continue
                value = candidate.get(key)
                if isinstance(value, bool):
                    continue
                try:
                    return int(value), key
                except (TypeError, ValueError, OverflowError):
                    continue
    return 0, "default"


def stable_action_noise_seed(identity: Mapping[str, Any]) -> tuple[int, str]:
    canonical = json.dumps(
        dict(identity),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        default=str,
    ).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()
    # Keep the high bit clear because manual_seed accepts signed 64-bit values
    # consistently across the supported torch builds.
    return int(digest[:16], 16) & 0x7FFF_FFFF_FFFF_FFFF, digest


def initial_noise_sha256(initial_noise: torch.Tensor) -> str:
    canonical = initial_noise.detach().to(device="cpu", dtype=torch.float32).contiguous()
    return hashlib.sha256(canonical.numpy().tobytes(order="C")).hexdigest()


def _supports_explicit_initial_noise(model: Any) -> bool:
    return "initial_noise" in model.get_stream_capabilities().generator_sampling_keys


def _action_noise_shape(model: Any, action_input: Mapping[str, Any]) -> tuple[int, int, int]:
    state = action_input.get("state") if isinstance(action_input, Mapping) else None
    if not torch.is_tensor(state) or state.ndim < 1:
        raise ValueError("stable action noise requires action_input['state'] with a batch dimension")

    try:
        shape = (int(state.shape[0]), int(model.config.action_horizon), int(model.resolve_action_dim()))
    except (TypeError, ValueError) as exc:
        raise ValueError("unable to resolve full action horizon/dimension for stable noise") from exc
    if any(size <= 0 for size in shape):
        raise ValueError(f"invalid stable action-noise shape: {shape}")
    return shape


def prepare_action_noise(
    *,
    model: Any,
    action_input: Mapping[str, Any],
    mode: str,
    base_seed: int,
    namespace: str | None,
    simulator: str,
    task_type: str,
    split: str,
    episode_id: str,
    scene_id: str,
    rollout_index: int,
    rollout_index_source: str,
    decision_index: int,
    environment_step: int | None,
    std: float = 1.0,
) -> PreparedActionNoise:
    """Build one order-independent Gaussian latent for a policy decision."""

    requested_mode = normalize_action_noise_mode(mode)
    namespace = normalize_action_noise_namespace(namespace)
    supports_stable = _supports_explicit_initial_noise(model)
    metadata: dict[str, Any] = {
        "requested_mode": requested_mode,
        "effective_mode": "model_managed",
        "supports_explicit_initial_noise": supports_stable,
        "namespace": str(namespace),
        "base_seed": int(base_seed),
        "rollout_index": int(rollout_index),
        "rollout_index_source": str(rollout_index_source),
        "decision_index": int(decision_index),
        "environment_step": None if environment_step is None else int(environment_step),
    }
    if requested_mode == "random":
        return PreparedActionNoise(None, metadata)
    if not supports_stable:
        if requested_mode == "stable":
            raise TypeError(
                f"{type(model).__name__} does not declare initial_noise sampling support"
            )
        metadata["fallback_reason"] = "model_does_not_support_explicit_initial_noise"
        return PreparedActionNoise(None, metadata)
    if not (float(std) > 0.0):
        raise ValueError("stable action-noise std must be positive")

    identity = {
        "schema": "enactive_action_noise_v1",
        "base_seed": int(base_seed),
        "namespace": str(namespace),
        "simulator": str(simulator),
        "task_type": str(task_type),
        "split": str(split),
        "episode_id": str(episode_id),
        "scene_id": str(scene_id),
        "rollout_index": int(rollout_index),
        "decision_index": int(decision_index),
        "environment_step": None if environment_step is None else int(environment_step),
    }
    seed, identity_sha256 = stable_action_noise_seed(identity)
    shape = _action_noise_shape(model, action_input)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    cpu_noise = torch.randn(shape, generator=generator, dtype=torch.float32, device="cpu")
    if float(std) != 1.0:
        cpu_noise.mul_(float(std))

    state = action_input["state"]
    initial_noise = cpu_noise.to(device=state.device)
    metadata.update(
        {
            "effective_mode": "stable_gaussian",
            "std": float(std),
            "seed": int(seed),
            "identity_sha256": identity_sha256,
            "initial_noise_sha256": initial_noise_sha256(cpu_noise),
            "shape": list(shape),
            "source_dtype": "torch.float32",
            "identity": identity,
        }
    )
    return PreparedActionNoise(initial_noise, metadata)
