"""Prompt packing, visual code blocks and RGB conversion for Xiaomi U1 ScanAR."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from phyai_utils_tools.models.xiaomi_u1.prompts import build_prompt
from phyai_utils_tools.models.xiaomi_u1.tokenizer import (
    BOI_ID,
    BSS_ID,
    EOI_ID,
    EOL_ID,
    EOS_ID,
    ESS_ID,
    IMG_ID,
    VISUAL_OFFSET,
    VISUAL_VOCAB_SIZE,
    U1Tokenizer,
)
from phyai_utils_tools.processing.base_processor import BaseModelProcessor
from phyai_utils_tools.processing.pipeline import ProcessorPipeline


def reference_pixels(
    images: Sequence[Image.Image | str | Path], *, task: str, area: int = 512**2
) -> list[torch.Tensor]:
    """Prepare each input view as one normalized NCHW tensor for the IBQ encoder."""
    if task not in ("scene_edit", "x2i") or not images:
        raise ValueError("Pass reference views for x2i or scene_edit.")
    if task == "scene_edit" and len(images) > 8:
        raise ValueError("scene_edit accepts at most eight views.")
    if area <= 0:
        raise ValueError("Input image area must be positive.")
    first_size = None
    pixels = []
    for image in images:
        if isinstance(image, (Path, str)):
            with Image.open(image) as source:
                image = source.copy()
        if first_size is None:
            first_size = image.size
        if task == "scene_edit" and image.size != first_size:
            image = image.resize(first_size, Image.Resampling.BICUBIC)
        ratio = image.width / image.height
        h = int((area / ratio) ** 0.5)
        w = int(h * ratio)
        size = (max(1, (w + 8) // 16) * 16, max(1, (h + 8) // 16) * 16)
        image = image.convert("RGB").resize(size, Image.Resampling.BICUBIC)
        rgb = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
        pixels.append(torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0))
    return pixels


def image_from_pixels(pixels: torch.Tensor) -> Image.Image:
    """Convert one IBQ decoder result to an 8-bit RGB image."""
    if pixels.ndim != 4 or pixels.shape[:2] != (1, 3) or not pixels.numel():
        raise ValueError("Expected one RGB image of shape (1, 3, H, W).")
    array = pixels.detach().float().cpu()[0].clamp(-1, 1).permute(1, 2, 0).numpy()
    return Image.fromarray(((array + 1.0) * 127.5).round().astype(np.uint8))


class U1Processor(BaseModelProcessor):
    """Build ScanAR requests from task text, robot state, and encoded reference views."""

    def __init__(self, checkpoint_dir: str | Path) -> None:
        self.tokenizer = U1Tokenizer(checkpoint_dir)
        super().__init__()

    def image_ids(self, grid: torch.Tensor) -> list[int]:
        if grid.ndim != 2 or grid.dtype != torch.int64 or not grid.numel():
            raise ValueError("A reference grid must have shape (H, W) and dtype int64.")
        grid = grid.detach().cpu()
        if ((grid < 0) | (grid >= VISUAL_VOCAB_SIZE)).any():
            raise ValueError("Reference codes are outside the U1 visual vocabulary.")
        h, w = grid.shape
        ids = [BOI_ID, *self.tokenizer.encode(f"{h}*{w}"), IMG_ID]
        for row in (grid + VISUAL_OFFSET).tolist():
            ids.extend(row)
            ids.append(EOL_ID)
        ids[-1] = EOI_ID
        return ids

    def encode_request(self, raw: dict[str, Any]) -> dict[str, Any]:
        grids = raw.get("grids", ())
        prompt = build_prompt(
            raw["task"],
            raw["text"],
            len(grids),
            arm_type=raw.get("arm_type", "AgiBot G1"),
            proprio=raw.get("proprio"),
            seed=raw.get("seed"),
            aspect_ratio=raw.get("aspect_ratio", "1:1"),
            image_area=raw.get("image_area", 1024**2),
        )
        leading = prompt.prefix + prompt.instruction
        if grids:
            ids = self.tokenizer.encode(leading)
            for grid in grids:
                ids.extend(self.image_ids(grid))
            ids.extend(self.tokenizer.encode(prompt.suffix))
        else:
            ids = self.tokenizer.encode(leading + prompt.suffix)
        # Keep the task prefix, visual blocks and supervision marker at their
        # conditional positions when removing the instruction for guidance.
        cursor = len(self.tokenizer.encode(prompt.prefix))
        keep = list(range(cursor))
        stop = ids.index(BSS_ID)
        while cursor < stop:
            try:
                start = ids.index(BOI_ID, cursor, stop)
            except ValueError:
                break
            cursor = ids.index(EOI_ID, start + 1, stop) + 1
            keep.extend(range(start, cursor))
        keep.append(stop)
        input_ids = torch.tensor(ids, dtype=torch.int64)
        positions = torch.tensor(keep, dtype=torch.int64)
        return {
            "input_ids": input_ids,
            "unconditional_ids": input_ids[positions],
            "unconditional_position_ids": positions,
            "image_size": prompt.image_size,
            "max_images": prompt.max_images,
            "max_new_tokens": prompt.max_new_tokens,
            "seed": raw.get("seed"),
        }

    def split_output(self, generated_ids: torch.Tensor) -> dict[str, Any]:
        """Extract complete variable-size IBQ grids and text outside image blocks."""
        if generated_ids.ndim != 1 or generated_ids.dtype != torch.int64:
            raise ValueError("Expected a one-dimensional int64 generated_ids tensor.")
        ids = generated_ids.detach().cpu().tolist()
        text_ids = []
        grids = []
        pos = 0
        while pos < len(ids):
            token = ids[pos]
            pos += 1
            if token != BOI_ID:
                if token not in (ESS_ID, EOS_ID):
                    text_ids.append(token)
                continue
            try:
                header_end = ids.index(IMG_ID, pos)
                image_end = ids.index(EOI_ID, header_end + 1)
            except ValueError:
                break  # An output token budget can truncate the final image.
            header = self.tokenizer.decode(ids[pos:header_end])
            height, _, width = header.partition("*")
            if not (
                height.isdecimal()
                and width.isdecimal()
                and min(int(height), int(width)) > 0
            ):
                raise ValueError(f"Malformed U1 image dimensions {header!r}.")
            h, w = int(height), int(width)
            block = ids[header_end + 1 : image_end + 1]
            if len(block) != h * (w + 1):
                raise ValueError(
                    "Generated token count does not match the image header."
                )
            rows = torch.tensor(block, dtype=torch.int64).view(h, w + 1)
            codes = rows[:, :w] - VISUAL_OFFSET
            if (
                not (rows[:-1, -1] == EOL_ID).all()
                or ((codes < 0) | (codes >= VISUAL_VOCAB_SIZE)).any()
            ):
                raise ValueError("Malformed U1 visual codes or row delimiters.")
            grids.append(codes)
            pos = image_end + 1
        return {"grids": grids, "text": self.tokenizer.decode(text_ids)}

    def build_preprocessor(self) -> ProcessorPipeline:
        return ProcessorPipeline(
            name="xiaomi_u1_preprocessor", to_output=self.encode_request
        )

    def build_postprocessor(self) -> ProcessorPipeline:
        return ProcessorPipeline(
            name="xiaomi_u1_postprocessor", to_output=self.split_output
        )
