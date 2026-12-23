"""Camera layouts, text inputs and state/action normalization for StarWAM."""

import json
from typing import Any
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.nn import functional as F

from phyai_utils_tools.processing.pipeline import ProcessorPipeline
from phyai_utils_tools.processing.base_processor import BaseModelProcessor

PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"


def rgb_image(image: Any) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, Tensor):
        image = image.detach().cpu().permute(1, 2, 0).numpy()
    if (
        not isinstance(image, np.ndarray)
        or image.ndim != 3
        or image.shape[2] != 3
        or image.dtype != np.uint8
    ):
        raise ValueError("Expected a PIL image, uint8 HWC array or uint8 CHW tensor")
    return Image.fromarray(image)


def rgb_tensor(image: Image.Image) -> Tensor:
    return torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).float()


class StarWAMProcessor(BaseModelProcessor):
    """Accept upright RGB views in policy order and either a text cache or an instruction."""

    def __init__(
        self,
        *,
        benchmark: str = "libero",
        tokenizer=None,
        stats_path: str | Path | None = None,
        text_length: int = 128,
        libero_view_size: int = 224,
    ):
        if benchmark not in {"libero", "robotwin"}:
            raise ValueError("Expected libero or robotwin")
        self.libero = benchmark == "libero"
        self.tokenizer = tokenizer
        self.text_length = text_length
        self.libero_view_size = libero_view_size
        self.affine = {}
        if stats_path is not None:
            stats = json.loads(Path(stats_path).read_text(encoding="utf-8"))
            for key in ("state", "action"):
                values = stats[key]
                self.affine[key] = self.normalization(values)
        super().__init__()

    def normalization(self, values: dict) -> tuple[Tensor, Tensor]:
        def get(key):
            return torch.as_tensor(values[key], dtype=torch.float32)

        if not self.libero:
            std = get("std")
            std = std.clamp_min(1e-6)
            return std.reciprocal(), -get("mean") / std
        minimum = get("min")
        span = get("max") - minimum
        scale = 2 / span.clamp_min(1e-6)
        return scale, -1 - scale * minimum

    def resize(self, image: Any, height: int, width: int) -> Tensor:
        image = rgb_image(image)
        if not self.libero:
            return F.interpolate(
                rgb_tensor(image)[None],
                (height, width),
                mode="bilinear",
                align_corners=False,
            )[0]
        return rgb_tensor(image.resize((width, height), Image.Resampling.BILINEAR))

    def compose(self, images: list) -> Tensor:
        if self.libero:
            if len(images) != 2:
                raise ValueError("LIBERO requires front and wrist views")
            size = self.libero_view_size
            image = torch.cat(
                [self.resize(view, size, size) for view in images], dim=-1
            )
        else:
            if len(images) != 3:
                raise ValueError(
                    "RoboTwin requires head, left wrist and right wrist views"
                )
            head = self.resize(images[0], 256, 320)
            wrists = torch.cat(
                [self.resize(view, 128, 160) for view in images[1:]], dim=-1
            )
            image = torch.cat((head, wrists), dim=-2)
        return image[None] * (2.0 / 255.0) - 1.0

    def prepare(self, raw: dict[str, Any]) -> dict[str, Tensor]:
        inputs = {"input_image": self.compose(raw["images"])}
        if raw.get("state") is not None:
            state = torch.as_tensor(raw["state"], dtype=torch.float32)
            if state.ndim != 1:
                raise ValueError("Expected one state vector")
            if "state" in self.affine:
                scale, offset = self.affine["state"]
                state = (state * scale + offset).clamp(-5, 5)
            inputs["proprio"] = state[None]
        if "context" in raw:
            context = torch.as_tensor(raw["context"])
            if context.ndim != 2:
                raise ValueError("Expected cached text [tokens, text_dim]")
            inputs["context"] = context[None]
            mask = raw.get("context_mask", raw.get("mask"))
            if mask is not None:
                inputs["context_mask"] = torch.as_tensor(mask, dtype=torch.bool)[None]
        else:
            if self.tokenizer is None:
                raise ValueError("An instruction requires a tokenizer")
            prompt = PROMPT.format(task=raw["instruction"])
            encoded = self.tokenizer(
                [prompt],
                max_length=self.text_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            inputs["input_ids"] = encoded["input_ids"]
            inputs["context_mask"] = encoded["attention_mask"].bool()
        return inputs

    def finish(self, action: Tensor) -> Tensor:
        action = action.detach().float().cpu()
        if "action" in self.affine:
            scale, offset = self.affine["action"]
            if self.libero:
                action = action.clamp(-1, 1)
            action = (action - offset) / scale
        return action

    def build_preprocessor(self) -> ProcessorPipeline:
        return ProcessorPipeline(name="wam_preprocessor", to_transition=self.prepare)

    def build_postprocessor(self) -> ProcessorPipeline:
        return ProcessorPipeline(name="wam_postprocessor", to_transition=self.finish)
