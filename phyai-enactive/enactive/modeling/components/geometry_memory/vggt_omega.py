from __future__ import annotations

import math
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from enactive.modeling.components.geometry_memory.base import GeometryMemoryEncoder, GeometryMemoryOutput
from enactive.modeling.components.geometry_memory.config import (
    VGGT_OMEGA_256_TEXT_CHECKPOINT,
    VGGT_OMEGA_IMAGE_RESOLUTION,
    normalize_geometry_memory_config,
)
from enactive.modeling.models.common.runtime_dtype import resolve_runtime_compute_dtype


def _cast_alignment_norm_input(
    module: torch.nn.LayerNorm,
    inputs: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, ...]:
    # The pinned upstream head unconditionally upcasts tokens before token_norm.
    # Match its live parameters here; the caller still owns operator autocast.
    return (inputs[0].to(dtype=module.weight.dtype), *inputs[1:])


class VGGTOmegaGeometryMemoryEncoder(GeometryMemoryEncoder):
    """Adapter for the optional, installed VGGT-Omega package.

    The model is constructed before distributed wrapping so all parameters
    participate in checkpoint and precision handling.

    Locked to the 256 text-aligned VGGT-Omega variant. The model is loaded
    with ``enable_alignment=True`` and the language-aligned scene readout is
    consumed by default; toggling ``use_text_alignment_embedding=False`` only
    skips the head call for register-only ablations.
    """

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__()
        self.config = normalize_geometry_memory_config(config)
        self.model_path = self.config.get("model_path")
        self.checkpoint_filename = self.config.get("checkpoint_filename")
        self.local_files_only = bool(self.config.get("local_files_only", False))
        self.frozen = bool(self.config.get("frozen", True))
        self.image_resolution = int(self.config.get("image_resolution", VGGT_OMEGA_IMAGE_RESOLUTION))
        # README of facebookresearch/vggt-omega recommends reading
        # ``predictions['text_alignment_embedding']`` for the 256-text checkpoint.
        # Defaulted on; flip off only for register-only ablations.
        self.use_text_alignment_embedding = bool(self.config.get("use_text_alignment_embedding", True))
        # Eager-load VGGT-Omega so its parameters are registered as child-module
        # state *before* the parent model is wrapped by DeepSpeed. With lazy
        # loading the 1B frozen params only appear on the first forward, after
        # DeepSpeed has already snapshotted named_parameters() and frozen
        # tracking, which causes _get_zero_frozen_param_attributes to raise
        # "failed to find frozen Parameter in named params" at save_checkpoint.
        self._model = self._load_model()

    @property
    def model(self):
        return self._model

    def _load_model(self):
        try:
            from vggt_omega.models import VGGTOmega
        except ImportError as exc:  # pragma: no cover - depends on optional package
            raise ImportError(
                "geometry_memory.type='vggt_omega' requires the installed VGGT-Omega package "
                "and its dependencies. See docs/architecture/geometry_memory.md for installation."
            ) from exc

        checkpoint = self._resolve_checkpoint_path()
        model = VGGTOmega(enable_alignment=True)
        state = torch.load(checkpoint, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state)
        if self.frozen:
            model.eval()
            for param in model.parameters():
                param.requires_grad_(False)
        # Disable unused VGGT heads. Enactive consumes aggregator tokens and, for
        # the 256 text-aligned checkpoint, optionally the text-alignment readout
        # that upstream exposes for language-alignment diagnostics. Camera/depth
        # heads remain disabled in training because they are only needed for
        # analysis tools.
        model.camera_head = None
        model.dense_head = None
        if not self.use_text_alignment_embedding:
            model.text_alignment_head = None
        else:
            model.text_alignment_head.token_norm.register_forward_pre_hook(_cast_alignment_norm_input)
        return model

    def _prepare_images(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim == 4:
            images = images.unsqueeze(0)
        images = images.float()
        if float(images.detach().amax().item()) > 2.0:
            images = images / 255.0
        images = images.clamp(0.0, 1.0)
        batch, frames, channels, height, width = images.shape
        if channels != 3:
            raise ValueError(f"VGGT-Omega expects RGB images, got channels={channels}")

        target = int(self.image_resolution)
        if target <= 0:
            return images

        # Paper-aligned balanced preprocessing (vggt_omega/utils/load_fn.py
        # _balanced_target_shape). Keeps total token count ≈ (target/patch)^2
        # while preserving aspect ratio instead of forcing a square crop. For
        # Enactive understander_images at 270x480 with image_resolution=256, this yields
        # 192×336 (252 tokens) — vs the prior 256×256 force-resize (256 tokens
        # but stretched into a square that does not match the navigation
        # camera's 16:9 landscape view).
        patch_size = 16
        aspect_ratio = float(height) / max(float(width), 1.0)
        aspect_ratio = max(1e-6, aspect_ratio)
        token_number = (target // patch_size) ** 2
        w_patches = max(1, int(round(math.sqrt(token_number / aspect_ratio))))
        h_patches = max(1, int(round(token_number / w_patches)))
        target_h = h_patches * patch_size
        target_w = w_patches * patch_size

        if height != target_h or width != target_w:
            flat = images.reshape(batch * frames, channels, height, width)
            flat = F.interpolate(flat, size=(target_h, target_w), mode="bilinear", align_corners=False)
            images = flat.reshape(batch, frames, channels, target_h, target_w)
        return images

    def forward(
        self,
        images: torch.Tensor | None = None,
        *,
        pose_delta: torch.Tensor | None = None,
        frame_gaps: torch.Tensor | None = None,
        arc_gap_m: torch.Tensor | None = None,
        intrinsics: torch.Tensor | None = None,
    ) -> GeometryMemoryOutput:
        del pose_delta, frame_gaps, arc_gap_m, intrinsics
        if images is None:
            return GeometryMemoryOutput()
        if images.ndim not in (4, 5):
            raise ValueError(f"VGGT-Omega expects images [T,C,H,W] or [B,T,C,H,W], got shape={tuple(images.shape)}")

        model = self._model
        parameter = next(model.aggregator.parameters(), None)
        if parameter is not None:
            images = images.to(device=parameter.device)
        images = self._prepare_images(images)
        images = images.to(dtype=resolve_runtime_compute_dtype(images, module=model.aggregator))
        # Frozen features still feed a trainable projector, so use ordinary
        # no-grad tensors rather than inference tensors that cannot be saved.
        context = torch.no_grad() if self.frozen else nullcontext()
        with context:
            aggregated_tokens_list, patch_token_start = model.aggregator(images)

        final_tokens = aggregated_tokens_list[-1]
        if final_tokens is None:
            raise ValueError("VGGT-Omega aggregator did not cache the final layer.")

        # final_tokens layout: [B, frames, 1 + num_register_tokens + P, 2*embed_dim]
        # with patch_token_start = 1 + num_register_tokens (default 17).
        # The paper's VLA recommendation is "registers"; we read [:, :, 1:17]
        # exactly like the official README example.
        registers = final_tokens[:, :, 1:patch_token_start]
        batch, frames, per_frame, dim = registers.shape
        tokens = registers.reshape(batch, frames * per_frame, dim)

        text_alignment_embedding: torch.Tensor | None = None
        if self.use_text_alignment_embedding and getattr(model, "text_alignment_head", None) is not None:
            with context:
                alignment = model.text_alignment_head(
                    aggregated_tokens_list,
                    patch_token_start=patch_token_start,
                )
            text_alignment_embedding = alignment["text_alignment_embedding"].to(
                device=final_tokens.device,
                dtype=final_tokens.dtype,
            )

        if text_alignment_embedding is not None:
            # Prepend the single language-aligned scene readout (README:
            # "read predictions['text_alignment_embedding']").
            tokens = torch.cat([text_alignment_embedding.unsqueeze(1), tokens], dim=1)

        token_mask = torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
        return GeometryMemoryOutput(
            tokens=tokens,
            token_mask=token_mask,
            diagnostics={
                "vggt_frames": float(frames),
                "vggt_per_frame_tokens": float(per_frame),
                "vggt_tokens": float(tokens.shape[1]),
                "vggt_text_alignment": float(text_alignment_embedding is not None),
            },
        )

    def _resolve_checkpoint_path(self) -> Path:
        model_ref = str(self.model_path or "").strip()
        if not model_ref:
            raise ValueError("VGGT-Omega model_path is empty after config normalization.")

        local_path = Path(model_ref).expanduser()
        if local_path.exists():
            if local_path.is_file():
                return local_path
            return self._resolve_checkpoint_from_directory(local_path)

        if self._looks_like_local_path(model_ref):
            raise FileNotFoundError(
                f"VGGT-Omega model path does not exist: {local_path}. "
                "Set geometry_memory.model_path to an existing checkpoint file, a directory containing "
                f"{self._preferred_checkpoint_filename()!r}, or a Hugging Face repo id."
            )

        return self._download_checkpoint_from_hub(model_ref)

    def _resolve_checkpoint_from_directory(self, directory: Path) -> Path:
        names = [self._preferred_checkpoint_filename()]
        for name in (VGGT_OMEGA_256_TEXT_CHECKPOINT, "model.pt", "pytorch_model.bin"):
            if name and name not in names:
                names.append(name)

        tried: list[Path] = []
        for name in names:
            candidate = directory / name
            tried.append(candidate)
            if candidate.is_file():
                return candidate

        for pattern in ("*.pt", "*.bin", "*.pth"):
            matches = sorted(path for path in directory.glob(pattern) if path.is_file())
            if matches:
                return matches[0]

        tried_text = ", ".join(str(path) for path in tried)
        raise FileNotFoundError(
            f"VGGT-Omega checkpoint directory has no supported weight file: {directory}. "
            f"Tried: {tried_text}. You can set geometry_memory.checkpoint_filename explicitly."
        )

    def _download_checkpoint_from_hub(self, repo_id: str) -> Path:
        try:
            from huggingface_hub import hf_hub_download
        except Exception as exc:  # pragma: no cover - optional dependency path
            raise ImportError(
                "geometry_memory.type='vggt_omega' with a Hugging Face repo id requires huggingface_hub. "
                "Install it or set geometry_memory.model_path to a local checkpoint file/directory."
            ) from exc

        filename = self._preferred_checkpoint_filename()
        try:
            checkpoint = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                local_files_only=self.local_files_only,
            )
        except Exception as exc:
            mode = "local cache lookup" if self.local_files_only else "download/cache lookup"
            raise RuntimeError(
                f"Failed to resolve VGGT-Omega checkpoint via Hugging Face {mode}: "
                f"repo_id={repo_id!r}, filename={filename!r}. "
                "VGGT-Omega weights are gated; run `huggingface-cli login` after access is approved, "
                "or set geometry_memory.model_path to a local file/directory and optionally "
                "geometry_memory.checkpoint_filename to the desired weight file."
            ) from exc
        return Path(checkpoint)

    def _preferred_checkpoint_filename(self) -> str:
        filename = str(self.checkpoint_filename or "").strip()
        return filename or VGGT_OMEGA_256_TEXT_CHECKPOINT

    @staticmethod
    def _looks_like_local_path(value: str) -> bool:
        path = Path(value)
        first_part = path.parts[0] if path.parts else ""
        common_local_roots = {
            "checkpoint",
            "checkpoints",
            "ckpt",
            "ckpts",
            "model",
            "models",
            "output",
            "outputs",
            "pretrained",
            "pretrained_models",
            "weights",
        }
        return (
            value.startswith((".", "/", "~"))
            or "\\" in value
            or value.count("/") > 1
            or path.suffix.lower() in {".pt", ".pth", ".bin", ".safetensors"}
            or first_part in common_local_roots
        )
