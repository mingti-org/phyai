from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import torch


_OPENPI_ACTIONS_EXPERT_PREFIX = "paligemma_with_expert.gemma_expert.model."
_OPENPI_PALIGEMMA_PREFIX = "paligemma_with_expert.paligemma."
_ACTION_PROJECTION_KEYS = {
    "action_in_proj.weight": "action_in_proj.weight",
    "action_in_proj.bias": "action_in_proj.bias",
    "action_out_proj.weight": "action_out_proj.weight",
    "action_out_proj.bias": "action_out_proj.bias",
    # OpenPI pi0.5 names these time_mlp_*, Enactive reuses the pi0 field names.
    "time_mlp_in.weight": "action_time_mlp_in.weight",
    "time_mlp_in.bias": "action_time_mlp_in.bias",
    "time_mlp_out.weight": "action_time_mlp_out.weight",
    "time_mlp_out.bias": "action_time_mlp_out.bias",
}


@dataclass(frozen=True)
class OpenPiPi05MappingReport:
    mapped: dict[str, str]
    unmapped: tuple[str, ...]


def _with_prefix(target_prefix: str, key: str) -> str:
    if not target_prefix:
        return key
    return f"{target_prefix.rstrip('.')}.{key}"


def openpi_pi05_key_to_enactive_generator_key(key: str, *, target_prefix: str = "") -> str | None:
    """Map one OpenPI PyTorch pi0.5 state-dict key to layerwise action-flow generator key.

    The returned key is relative to ``LayerwiseFlowMatchingGenerator`` by default. Set
    ``target_prefix='generator.flow_model'`` when mapping into a full
    ``LayerwiseModel`` state dict.
    """

    if key in _ACTION_PROJECTION_KEYS:
        return _with_prefix(target_prefix, _ACTION_PROJECTION_KEYS[key])

    match = re.fullmatch(
        r"paligemma_with_expert\.gemma_expert\.model\.layers\.(\d+)\."
        r"(input_layernorm|post_attention_layernorm)\.dense\.(weight|bias)",
        key,
    )
    if match:
        layer_idx, norm_name, param_name = match.groups()
        proj_name = "adarms_input_proj" if norm_name == "input_layernorm" else "adarms_post_proj"
        return _with_prefix(target_prefix, f"{proj_name}.{layer_idx}.{param_name}")

    match = re.fullmatch(
        r"paligemma_with_expert\.gemma_expert\.model\.norm\.dense\.(weight|bias)",
        key,
    )
    if match:
        return _with_prefix(target_prefix, f"adarms_final_proj.{match.group(1)}")

    if key.startswith(_OPENPI_ACTIONS_EXPERT_PREFIX):
        return _with_prefix(target_prefix, "generator_model." + key[len(_OPENPI_ACTIONS_EXPERT_PREFIX):])

    return None


def openpi_pi05_key_to_enactive_full_key(
    key: str,
    *,
    generator_prefix: str = "generator.flow_model",
    understander_key_base: str = "understander",
) -> str | None:
    """Map one OpenPI PyTorch pi0.5 key into a full ``LayerwiseModel`` state dict.

    OpenPI stores the understanding-side PaliGemma module under
    ``paligemma_with_expert.paligemma``; Enactive stores the same module under
    ``understander``. The action/generator stack is delegated to
    :func:`openpi_pi05_key_to_enactive_generator_key`.
    """

    action_key = openpi_pi05_key_to_enactive_generator_key(key, target_prefix=generator_prefix)
    if action_key is not None:
        return action_key

    if key.startswith(_OPENPI_PALIGEMMA_PREFIX):
        return _with_prefix(understander_key_base, key[len(_OPENPI_PALIGEMMA_PREFIX):])

    return None


def map_openpi_pi05_generator_state_dict(
    openpi_state_dict: Mapping[str, torch.Tensor],
    *,
    target_prefix: str = "",
    strict_unmapped: bool = False,
) -> tuple[dict[str, torch.Tensor], OpenPiPi05MappingReport]:
    """Map OpenPI PyTorch pi0.5 action/generator weights to layerwise action-flow keys.

    This covers the OpenPI action projection stack and the Gemma source module,
    including the exact pi0.5 adaptive RMSNorm dense mapping:

    - ``layers.N.input_layernorm.dense`` -> ``adarms_input_proj.N``
    - ``layers.N.post_attention_layernorm.dense`` -> ``adarms_post_proj.N``
    - ``model.norm.dense`` -> ``adarms_final_proj``
    """

    mapped_state: dict[str, torch.Tensor] = {}
    mapped_keys: dict[str, str] = {}
    unmapped: list[str] = []

    for source_key, value in openpi_state_dict.items():
        target_key = openpi_pi05_key_to_enactive_generator_key(source_key, target_prefix=target_prefix)
        if target_key is None:
            unmapped.append(source_key)
            continue
        mapped_state[target_key] = value.detach().clone() if isinstance(value, torch.Tensor) else value
        mapped_keys[source_key] = target_key

    if strict_unmapped and unmapped:
        raise KeyError(f"Unmapped OpenPI pi0.5 keys: {unmapped[:20]}{'...' if len(unmapped) > 20 else ''}")

    return mapped_state, OpenPiPi05MappingReport(mapped=mapped_keys, unmapped=tuple(unmapped))


def map_openpi_pi05_full_state_dict(
    openpi_state_dict: Mapping[str, torch.Tensor],
    *,
    generator_prefix: str = "generator.flow_model",
    understander_key_base: str = "understander",
    strict_unmapped: bool = False,
) -> tuple[dict[str, torch.Tensor], OpenPiPi05MappingReport]:
    """Map OpenPI PyTorch pi0.5 weights to full ``LayerwiseModel`` keys.

    This maps:

    - PaliGemma understander: ``paligemma_with_expert.paligemma.*`` -> ``understander.*``
    - action projection/time MLP stack -> ``generator.flow_model.*``
    - OpenPI Gemma source module -> ``generator.flow_model.generator_model.*``
    - pi0.5 adaRMS dense projections -> Enactive split adaRMS projections
    """

    mapped_state: dict[str, torch.Tensor] = {}
    mapped_keys: dict[str, str] = {}
    unmapped: list[str] = []

    for source_key, value in openpi_state_dict.items():
        target_key = openpi_pi05_key_to_enactive_full_key(
            source_key,
            generator_prefix=generator_prefix,
            understander_key_base=understander_key_base,
        )
        if target_key is None:
            unmapped.append(source_key)
            continue
        mapped_state[target_key] = value.detach().clone() if isinstance(value, torch.Tensor) else value
        mapped_keys[source_key] = target_key

        # Some safetensors exports omit the tied PaliGemma input embedding and
        # store only lm_head.weight. Enactive's HF PaliGemma module still expects
        # both state-dict entries at load time, so populate the alias explicitly.
        if source_key == f"{_OPENPI_PALIGEMMA_PREFIX}lm_head.weight":
            alias_key = _with_prefix(understander_key_base, "model.language_model.embed_tokens.weight")
            mapped_state[alias_key] = value.detach().clone() if isinstance(value, torch.Tensor) else value
            mapped_keys[f"{source_key}#tied_embed_tokens"] = alias_key

    if strict_unmapped and unmapped:
        raise KeyError(f"Unmapped OpenPI pi0.5 keys: {unmapped[:20]}{'...' if len(unmapped) > 20 else ''}")

    return mapped_state, OpenPiPi05MappingReport(mapped=mapped_keys, unmapped=tuple(unmapped))


def load_openpi_pi05_generator_state_dict(path: str | Path) -> dict[str, torch.Tensor]:
    """Load an OpenPI PyTorch state dict from a file or directory.

    Directories are expected to contain ``model.safetensors`` or
    ``pytorch_model.bin``. This helper intentionally does not download anything;
    callers can use their own proxy/cache setup before invoking it.
    """

    path = Path(path).expanduser()
    if path.is_dir():
        safetensors_path = path / "model.safetensors"
        torch_path = path / "pytorch_model.bin"
        if safetensors_path.exists():
            path = safetensors_path
        elif torch_path.exists():
            path = torch_path
        else:
            raise FileNotFoundError(f"No model.safetensors or pytorch_model.bin found under {path}")

    if path.suffix == ".safetensors":
        try:
            from safetensors.torch import load_file
        except ImportError as exc:  # pragma: no cover - depends on optional package
            raise ImportError("Install safetensors to load .safetensors OpenPI checkpoints.") from exc
        return load_file(str(path), device="cpu")

    loaded = torch.load(str(path), map_location="cpu")
    if isinstance(loaded, dict) and "state_dict" in loaded and isinstance(loaded["state_dict"], dict):
        loaded = loaded["state_dict"]
    if not isinstance(loaded, dict):
        raise TypeError(f"Expected a state_dict mapping from {path}, got {type(loaded).__name__}")
    return loaded
