from __future__ import annotations

import json
from pathlib import Path
from safetensors import safe_open
import torch


def resolve_action_tensor_file(path: str | Path) -> Path:
    source = Path(path).expanduser().resolve()
    if source.is_file():
        return source
    candidate = source / "action_header.safetensors"
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(f"Expected a safetensors file or action_header.safetensors under {source}")


def tensor_files(path: str | Path) -> list[Path]:
    root = Path(path).expanduser().resolve()
    if root.is_file() and root.suffix == ".safetensors":
        return [root]
    index = root / "model.safetensors.index.json"
    if index.is_file():
        payload = json.loads(index.read_text(encoding="utf-8"))
        return sorted({root / name for name in payload["weight_map"].values()})
    files = sorted(root.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No safetensors weights found under {root}")
    return files


def tensor_index(path: str | Path) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for file_path in tensor_files(path):
        with safe_open(file_path, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if key in result:
                    raise ValueError(f"Duplicate tensor key {key!r} in {path}")
                result[key] = file_path
    return result


def read_tensor(index: dict[str, Path], key: str) -> torch.Tensor:
    with safe_open(index[key], framework="pt", device="cpu") as handle:
        return handle.get_tensor(key)


def expected_mapping(
    *,
    vlm_checkpoint: str | Path | None = None,
    action_checkpoint: str | Path | None = None,
    combined_checkpoint: str | Path | None = None,
) -> dict[str, tuple[str, Path, str]]:
    mapping: dict[str, tuple[str, Path, str]] = {}
    if combined_checkpoint is not None:
        if vlm_checkpoint is not None or action_checkpoint is not None:
            raise ValueError(
                "combined_checkpoint cannot be combined with separate VLM/action checkpoints"
            )
        for source_key, file_path in tensor_index(combined_checkpoint).items():
            if source_key.startswith("vlm_model."):
                target_key = f"understander.{source_key.removeprefix('vlm_model.')}"
                source_group = "vlm"
            elif source_key.startswith("action_header."):
                target_key = (
                    "generator.flow_model."
                    f"{source_key.removeprefix('action_header.')}"
                )
                source_group = "action_header"
            else:
                raise ValueError(
                    f"Unsupported combined policy tensor namespace: {source_key!r}"
                )
            mapping[target_key] = (source_group, file_path, source_key)
        return mapping
    if vlm_checkpoint is None or action_checkpoint is None:
        raise ValueError("Separate tensor mapping requires both VLM and action checkpoints")
    for source_key, file_path in tensor_index(vlm_checkpoint).items():
        mapping[f"understander.{source_key}"] = ("vlm", file_path, source_key)
    action_file = resolve_action_tensor_file(action_checkpoint)
    for source_key, file_path in tensor_index(action_file).items():
        mapping[f"generator.flow_model.{source_key}"] = (
            "action_header",
            file_path,
            source_key,
        )
    return mapping


def _chunked_max_abs(left: torch.Tensor, right: torch.Tensor) -> float:
    maximum = 0.0
    left = left.reshape(-1)
    right = right.reshape(-1)
    for start in range(0, left.numel(), 1_048_576):
        stop = min(left.numel(), start + 1_048_576)
        value = left[start:stop].float().sub(right[start:stop].float()).abs().max().item()
        maximum = max(maximum, float(value))
    return maximum


def verify_converted_checkpoint(
    *,
    vlm_checkpoint: str | Path | None = None,
    action_checkpoint: str | Path | None = None,
    combined_checkpoint: str | Path | None = None,
    enactive_checkpoint: str | Path,
    verify_values: bool = True,
) -> dict:
    expected = expected_mapping(
        vlm_checkpoint=vlm_checkpoint,
        action_checkpoint=action_checkpoint,
        combined_checkpoint=combined_checkpoint,
    )
    target_index = tensor_index(enactive_checkpoint)
    expected_keys = set(expected)
    target_keys = set(target_index)
    missing = sorted(expected_keys - target_keys)
    unexpected = sorted(target_keys - expected_keys)
    records = []
    failures = []
    for target_key in sorted(expected_keys & target_keys):
        source_group, source_file, source_key = expected[target_key]
        source = read_tensor({source_key: source_file}, source_key)
        target = read_tensor(target_index, target_key)
        shape_equal = tuple(source.shape) == tuple(target.shape)
        dtype_equal = source.dtype == target.dtype
        value_equal = None
        max_abs = None
        if verify_values and shape_equal and dtype_equal:
            value_equal = bool(torch.equal(source, target))
            max_abs = 0.0 if value_equal else _chunked_max_abs(source, target)
        record = {
            "source_group": source_group,
            "source_file": source_file.name,
            "source_key": source_key,
            "target_key": target_key,
            "shape": list(source.shape),
            "source_dtype": str(source.dtype),
            "target_dtype": str(target.dtype),
            "shape_equal": shape_equal,
            "dtype_equal": dtype_equal,
            "value_equal": value_equal,
            "max_abs": max_abs,
        }
        records.append(record)
        if not shape_equal or not dtype_equal or value_equal is False:
            failures.append(record)
        del source, target
    return {
        "schema": "psi0_to_conditioned_tensor_mapping",
        "version": 1,
        "source_tensor_count": len(expected),
        "target_tensor_count": len(target_index),
        "missing_target_keys": missing,
        "unexpected_target_keys": unexpected,
        "failed_tensors": failures,
        "verified_values": bool(verify_values),
        "ok": not missing and not unexpected and not failures,
        "tensors": records,
    }


__all__ = [
    "expected_mapping",
    "resolve_action_tensor_file",
    "tensor_files",
    "tensor_index",
    "verify_converted_checkpoint",
]
