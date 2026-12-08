"""Process-local SAM3 perception owned by the Codex Harness provider."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import importlib.util
from pathlib import Path
import threading
from typing import Any

import numpy as np

from enactive.core.common.profiling import profiled, span


@dataclass(frozen=True)
class Sam3Segment:
    """One top-ranked local SAM3 segmentation result."""

    found: bool
    mask: np.ndarray | None = None
    score: float | None = None
    box: list[float] | None = None
    reason: str | None = None


class LocalSam3Runtime:
    """Load and run SAM3 lazily inside the canonical policy process."""

    def __init__(self, checkpoint: str, *, device: str = "cuda") -> None:
        self._checkpoint = str(checkpoint or "").strip()
        self._device = str(device or "cuda").strip().lower()
        self._lock = threading.Lock()
        self._closed = False
        self._model: Any | None = None
        self._processor: Any | None = None
        self._torch: Any | None = None
        self._load_error = ""
        self._image_fingerprint: tuple[Any, ...] | None = None
        self._image_state: dict[str, Any] | None = None

    def close(self) -> None:
        """Wait for segmentation and release the model and cached image state."""
        with self._lock:
            self._closed = True
            self._image_state = None
            self._image_fingerprint = None
            self._processor = None
            self._model = None
            self._torch = None

    @property
    def checkpoint_path(self) -> Path | None:
        if not self._checkpoint:
            return None
        return Path(self._checkpoint).expanduser().resolve()

    @property
    def configured(self) -> bool:
        return self.checkpoint_path is not None

    @property
    def available(self) -> bool:
        path = self.checkpoint_path
        return bool(
            not self._closed
            and path is not None
            and path.is_file()
            and self._dependency_available()
            and self._device_available()
            and not self._load_error
        )

    def status(self) -> dict[str, Any]:
        path = self.checkpoint_path
        return {
            "sam3_configured": self.configured,
            "sam3_available": self.available,
            "sam3_loaded": self._model is not None,
            "sam3_checkpoint_available": bool(path is not None and path.is_file()),
            "sam3_dependency_available": self._dependency_available(),
            "sam3_device_available": self._device_available(),
            "sam3_device": self._device,
            "sam3_error": self._load_error or None,
        }

    @staticmethod
    def _dependency_available() -> bool:
        try:
            return importlib.util.find_spec("sam3") is not None
        except (ImportError, ValueError):
            return False

    def _device_available(self) -> bool:
        if self._device == "cpu":
            return True
        try:
            import torch
        except ImportError:
            return False
        return bool(torch.cuda.is_available())

    @profiled("sam3.segment")
    def segment(
        self,
        image: np.ndarray,
        *,
        text_prompt: str | None,
        point: list[int] | None,
        min_score: float,
    ) -> Sam3Segment:
        with self._lock:
            if self._closed:
                raise RuntimeError("Local SAM3 runtime is closed")
            self._ensure_loaded()
            state = self._state_for_image(image)
            if text_prompt is not None:
                with span("sam3.text_prompt"), self._inference_context():
                    output = self._processor.set_text_prompt(prompt=text_prompt, state=state)
                return self._select_top(
                    masks=output.get("masks"),
                    scores=output.get("scores"),
                    boxes=output.get("boxes"),
                    min_score=min_score,
                )

            assert point is not None
            row, col = (int(point[0]), int(point[1]))
            height = int(state["original_height"])
            width = int(state["original_width"])
            if row < 0 or col < 0 or row >= height or col >= width:
                raise ValueError(f"point [row, col] {[row, col]} is outside image shape [{height}, {width}]")
            if getattr(self._model, "inst_interactive_predictor", None) is None:
                raise RuntimeError("SAM3 instance interactivity is not enabled")
            with span("sam3.point_prompt"), self._inference_context():
                masks, scores, _ = self._model.predict_inst(
                    state,
                    point_coords=np.asarray([[col, row]], dtype=np.float32),
                    point_labels=np.asarray([1], dtype=np.int64),
                    multimask_output=True,
                )
            return self._select_top(
                masks=masks,
                scores=scores,
                boxes=None,
                min_score=min_score,
            )

    @profiled("sam3.ensure_loaded")
    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        if self._load_error:
            raise RuntimeError(self._load_error)
        path = self.checkpoint_path
        if path is None:
            raise RuntimeError("SAM3 is not configured; set codex_harness.sam3_checkpoint")
        if not path.is_file():
            raise FileNotFoundError(f"SAM3 checkpoint not found: {path}")
        try:
            import torch
            from sam3.model.sam3_image_processor import Sam3Processor
            from sam3.model_builder import build_sam3_image_model

            if self._device.startswith("cuda") and not torch.cuda.is_available():
                raise RuntimeError("SAM3 requires CUDA for the configured device")
            model = build_sam3_image_model(
                device=self._device,
                checkpoint_path=str(path),
                load_from_HF=False,
                enable_inst_interactivity=True,
            )
            processor = Sam3Processor(model, device=self._device, confidence_threshold=0.0)
        except Exception as exc:
            self._load_error = f"could not load local SAM3 checkpoint {path}: {exc}"
            raise RuntimeError(self._load_error) from exc
        self._torch = torch
        self._model = model
        self._processor = processor

    def _state_for_image(self, image: np.ndarray) -> dict[str, Any]:
        array = np.asarray(image, dtype=np.uint8)
        if array.ndim != 3 or array.shape[2] < 3:
            raise ValueError(f"SAM3 image must have shape [H,W,3], got {array.shape}")
        array = np.ascontiguousarray(array[..., :3])
        fingerprint = (
            array.shape,
            array.dtype.str,
            hashlib.sha256(memoryview(array)).digest(),
        )
        if fingerprint != self._image_fingerprint or self._image_state is None:
            with span("sam3.image_encode"), self._inference_context():
                # SAM3's processor applies its resize/normalization after
                # moving tensor input to ``self._device``. Passing CHW pixels
                # avoids a PIL image round-trip at the model boundary while
                # preserving the original RGB uint8 values and dimensions.
                image = self._torch.from_numpy(array).permute(2, 0, 1).contiguous()
                image = image.to(self._device)
                self._image_state = self._processor.set_image(image)
            self._image_fingerprint = fingerprint
        return self._image_state

    def _inference_context(self):
        if self._torch is None or not self._device.startswith("cuda"):
            return nullcontext()
        return self._torch.autocast("cuda", dtype=self._torch.bfloat16)

    @staticmethod
    def _as_numpy(value: Any) -> np.ndarray:
        if isinstance(value, np.ndarray):
            return value
        return value.detach().float().cpu().numpy()

    @classmethod
    def _select_top(
        cls,
        *,
        masks: Any,
        scores: Any,
        boxes: Any,
        min_score: float,
    ) -> Sam3Segment:
        if masks is None or scores is None:
            return Sam3Segment(found=False, reason="SAM3 returned no candidate")
        masks_array = cls._as_numpy(masks)
        scores_array = cls._as_numpy(scores).reshape(-1)
        if masks_array.size == 0 or scores_array.size == 0:
            return Sam3Segment(found=False, reason="SAM3 returned no candidate")
        if masks_array.ndim == 4 and masks_array.shape[1] == 1:
            masks_array = masks_array[:, 0]
        if masks_array.ndim == 2:
            masks_array = masks_array[None]
        if masks_array.ndim != 3 or masks_array.shape[0] != scores_array.shape[0]:
            raise RuntimeError(
                f"unexpected SAM3 candidate shapes: masks={masks_array.shape}, scores={scores_array.shape}"
            )
        index = int(np.argmax(scores_array))
        score = float(scores_array[index])
        box = None
        if boxes is not None:
            boxes_array = cls._as_numpy(boxes)
            if boxes_array.ndim >= 2 and index < boxes_array.shape[0]:
                box = [float(value) for value in boxes_array[index].reshape(-1)[:4]]
        if score < min_score:
            return Sam3Segment(
                found=False,
                score=score,
                box=box,
                reason=f"top score {score:.3f} is below min_score {min_score:.3f}",
            )
        mask = np.asarray(masks_array[index]) > 0
        if mask.ndim != 2 or not mask.any():
            return Sam3Segment(found=False, score=score, box=box, reason="SAM3 returned an empty mask")
        return Sam3Segment(found=True, mask=mask, score=score, box=box)


__all__ = ["LocalSam3Runtime", "Sam3Segment"]
