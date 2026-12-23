"""Merge versioned GEN attention adapters into a single-rank Cosmos3 policy."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

import torch
from safetensors import safe_open


class Cosmos3LoRAUpdate:
    """Receive complete Diffusers-named A/B pairs; merge each version from its checkpoint."""

    def __init__(
        self, transformer: torch.nn.Module, checkpoint: Path, rank: int, alpha: float
    ):
        self.transformer = transformer
        self.rank = rank
        self.scale = alpha / rank
        self.checkpoint = checkpoint
        self._pending: dict[str, torch.Tensor] | None = None

    def _targets(self) -> dict[str, torch.Tensor]:
        targets = {}
        for index, layer in enumerate(self.transformer.gen_layers):
            attention = layer.cross_attention
            qkv = attention.qkv_proj
            # Rebuild views after offload, which can replace parameter storage.
            parts = qkv.weight.split(qkv.output_partition_sizes, dim=0)
            leaves = ("add_q_proj", "add_k_proj", "add_v_proj", "to_add_out")
            for leaf, target in zip(
                leaves, (*parts, attention.to_out.weight), strict=True
            ):
                targets[f"layers.{index}.self_attn.{leaf}"] = target
        return targets

    def begin(self) -> None:
        if self._pending is not None:
            raise RuntimeError("A Cosmos3 LoRA update is already active")
        self._pending = {}

    def apply(
        self, weights: Mapping[str, torch.Tensor] | Iterable[tuple[str, torch.Tensor]]
    ) -> None:
        if self._pending is None:
            raise RuntimeError("Begin the LoRA update before sending weights")
        items = weights.items() if isinstance(weights, Mapping) else weights
        for key, value in items:
            if key in self._pending:
                raise ValueError(f"Duplicate LoRA tensor {key}")
            if not key.endswith((".lora_A.weight", ".lora_B.weight")):
                raise ValueError(f"Expected a LoRA matrix, got {key}")
            if (
                not isinstance(value, torch.Tensor)
                or not value.is_floating_point()
                or value.ndim != 2
            ):
                raise ValueError(f"Expected a floating-point matrix for {key}")
            self._pending[key] = value.detach().to(device="cpu", copy=True)

    @torch.no_grad()
    def finish(self) -> dict[str, int]:
        pending = self._pending
        if pending is None:
            raise RuntimeError("No active LoRA update to finish")
        self._pending = None
        targets = self._targets()
        expected = {
            f"{name}.lora_{leg}.weight" for name in targets for leg in ("A", "B")
        }
        if expected != pending.keys():
            raise ValueError(
                f"Incomplete Cosmos3 LoRA update: missing={sorted(expected - pending.keys())}, unexpected={sorted(pending.keys() - expected)}"
            )
        for name, target in targets.items():
            a, b = pending[f"{name}.lora_A.weight"], pending[f"{name}.lora_B.weight"]
            if a.shape != (self.rank, target.shape[1]) or b.shape != (
                target.shape[0],
                self.rank,
            ):
                raise ValueError(
                    f"LoRA matrices for {name} do not match rank {self.rank} and target {tuple(target.shape)}"
                )

        # Mapped checkpoint pages supply the immutable base without keeping a second model.
        required = {name + ".weight": name for name in targets}
        bases = {}
        for shard in sorted(self.checkpoint.glob("*.safetensors")):
            with safe_open(shard, framework="pt", device="cpu") as reader:
                for key in required.keys() & set(reader.keys()):
                    name = required[key]
                    if name in bases:
                        raise ValueError(f"Duplicate checkpoint projection {key}")
                    base = reader.get_tensor(key)
                    if base.shape != targets[name].shape:
                        raise ValueError(
                            f"Checkpoint projection {key} does not match {tuple(targets[name].shape)}"
                        )
                    bases[name] = base
        if missing := targets.keys() - bases.keys():
            raise ValueError(
                f"Missing base projections in Cosmos3 safetensors: {sorted(missing)}"
            )

        for name, target in targets.items():
            a = pending[f"{name}.lora_A.weight"].float()
            b = pending[f"{name}.lora_B.weight"].float()
            for start in range(0, target.shape[0], 1024):
                rows = slice(start, start + 1024)
                block = bases[name][rows].to(target.dtype).float()
                target[rows].copy_(block + self.scale * (b[rows] @ a))
        return {"tensors": len(pending), "projections": len(targets)}

    def abort(self) -> None:
        self._pending = None
