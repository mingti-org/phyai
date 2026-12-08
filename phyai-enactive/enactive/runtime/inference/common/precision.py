from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from enactive.core.config.precision import normalize_precision
from enactive.core.config.yaml_io import read_yaml_mapping


_TORCH_DTYPES = {
    "fp32": torch.float32,
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
}
_INFERENCE_COMPILE_MODES = {"none", "default", "reduce-overhead"}


def _normalize_inference_dtype(value: str, *, field: str) -> str:
    name = normalize_precision(value)
    if name not in _TORCH_DTYPES:
        raise ValueError(f"inference.{field} does not support {name}; expected fp32, bf16, or fp16")
    return name


@dataclass(frozen=True)
class InferencePrecision:
    """Inference compute precision; parameter dtype comes from the checkpoint."""

    compute_precision: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "compute_precision",
            _normalize_inference_dtype(self.compute_precision, field="compute_precision"),
        )

    @property
    def compute_dtype(self) -> torch.dtype:
        return _TORCH_DTYPES[self.compute_precision]

    def autocast(self, device: torch.device):
        """Scope compute dtype without changing checkpoint-owned storage."""
        return torch.autocast(
            device_type=device.type,
            dtype=self.compute_dtype,
            enabled=self.compute_dtype != torch.float32,
        )

    def validate_device(self, device: torch.device) -> None:
        if device.type == "cuda" and self.compute_precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise ValueError("inference.compute_precision=bf16 requires a BF16-capable CUDA device")
        if device.type == "cpu" and self.compute_precision == "fp16":
            raise ValueError("inference.compute_precision=fp16 is not supported on CPU")

    def validate_model(self, model: torch.nn.Module) -> None:
        """Check compute support without changing checkpoint-owned tensor dtypes."""
        validate_compute = getattr(model, "validate_compute_precision", None)
        if callable(validate_compute):
            validate_compute(self.compute_precision)
        if self.compute_precision != "fp32":
            return
        mismatched = {
            f"parameter {name}": str(parameter.dtype)
            for name, parameter in model.named_parameters()
            if parameter.is_floating_point() and parameter.dtype != torch.float32
        }
        # Integer indices and specialized FP64 numeric buffers are valid. Low-
        # precision floating buffers can silently reintroduce BF16/FP16 compute.
        mismatched.update({
            f"buffer {name}": str(buffer.dtype)
            for name, buffer in model.named_buffers()
            if buffer.dtype in (torch.bfloat16, torch.float16)
        })
        if mismatched:
            raise ValueError(
                "inference.compute_precision=fp32 requires FP32 model parameters "
                "and no BF16/FP16 floating buffers. Use an FP32-exported checkpoint "
                "or select bf16/fp16 compute; inference does not recast checkpoint tensors. "
                f"mismatched={len(mismatched)}, examples={dict(list(mismatched.items())[:8])}"
            )

    def as_dict(self) -> dict[str, str]:
        return {"compute_precision": self.compute_precision}


@dataclass(frozen=True)
class InferenceRuntime:
    """Model-server runtime selected independently from clients and simulators."""

    precision: InferencePrecision
    compile_mode: str = "none"

    def __post_init__(self) -> None:
        mode = str(self.compile_mode).strip().lower()
        if mode not in _INFERENCE_COMPILE_MODES:
            raise ValueError(
                "inference.compile_mode must be one of none, default, reduce-overhead; "
                f"got {self.compile_mode!r}"
            )
        object.__setattr__(self, "compile_mode", mode)

    def as_dict(self) -> dict[str, str]:
        result = self.precision.as_dict()
        if self.compile_mode != "none":
            result["compile_mode"] = self.compile_mode
        return result


def load_inference_runtime(
    path: str | Path | None = None,
    *,
    compute_precision: str | None = None,
    compile_mode: str | None = None,
) -> InferenceRuntime:
    """Read the deployment preset, applying explicit overrides to their own fields."""
    if path is None:
        inference = {"compute_precision": "bf16"}
    else:
        payload = read_yaml_mapping(Path(path).expanduser())
        inference = payload.get("inference")
        if not isinstance(inference, dict):
            raise ValueError(f"Inference runtime must contain an inference mapping: {path}")
        extra = [str(key) for key in payload if key != "inference"]
        extra.extend(f"inference.{key}" for key in inference if key not in {"compute_precision", "compile_mode"})
        if extra:
            raise ValueError(
                f"Inference runtime cannot select client/simulator/model contracts or unknown fields: {sorted(extra)}. "
                "Expected only inference.compute_precision and inference.compile_mode."
            )
    compute = inference.get("compute_precision") if compute_precision is None else compute_precision
    if compute is None:
        raise ValueError("Inference runtime requires inference.compute_precision")
    return InferenceRuntime(
        precision=InferencePrecision(compute),
        compile_mode=inference.get("compile_mode", "none") if compile_mode is None else compile_mode,
    )


__all__ = [
    "InferencePrecision",
    "InferenceRuntime",
    "load_inference_runtime",
]
