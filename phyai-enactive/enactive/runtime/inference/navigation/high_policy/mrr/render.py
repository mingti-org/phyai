from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from enactive.runtime.inference.navigation.high_policy.mrr.grid import (
    FREE,
    OCCUPIED,
    UNKNOWN,
    CandidatePoint,
    LocalGridMap,
)


def _display_rc(local: LocalGridMap, xy: tuple[float, float] | np.ndarray) -> tuple[int, int]:
    row, col = local.world_to_grid(xy)
    return int(local.grid.shape[0] - 1 - row), int(col)


def render_topdown_candidates(
    *,
    local: LocalGridMap,
    agent_xy: tuple[float, float],
    candidates: list[CandidatePoint],
    paths: dict[str, list[tuple[float, float]]],
    output_path: str | Path | None = None,
) -> Image.Image:
    colors = {
        UNKNOWN: (36, 36, 36),
        FREE: (230, 230, 230),
        OCCUPIED: (40, 40, 40),
    }
    h, w = local.grid.shape
    img = np.zeros((h, w, 3), dtype=np.uint8)
    for value, color in colors.items():
        img[local.grid == value] = color

    palette = [(220, 60, 60), (60, 150, 230), (80, 180, 90), (230, 170, 40), (170, 90, 220)]
    img = cv2.flip(img, 0)
    for idx, cand in enumerate(candidates):
        color = palette[idx % len(palette)]
        path = paths.get(cand.candidate_id) or []
        if len(path) >= 2:
            pts = []
            for xy in path:
                row, col = _display_rc(local, xy)
                pts.append([col, row])
            cv2.polylines(img, [np.asarray(pts, dtype=np.int32)], False, color, 2)
        row, col = _display_rc(local, cand.xy)
        cv2.circle(img, (col, row), 5, color, thickness=-1)
        cv2.putText(img, cand.candidate_id, (col + 6, row - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

    ar, ac = _display_rc(local, agent_xy)
    cv2.circle(img, (ac, ar), 6, (255, 255, 255), thickness=-1)
    cv2.circle(img, (ac, ar), 6, (0, 0, 0), thickness=1)
    pil = Image.fromarray(img).resize((512, 512), Image.NEAREST)
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        pil.save(output_path)
    return pil


def render_candidate_path_images(
    *,
    local: LocalGridMap,
    agent_xy: tuple[float, float],
    candidates: list[CandidatePoint],
    paths: dict[str, list[tuple[float, float]]],
    output_dir: str | Path | None = None,
) -> list[Image.Image]:
    images: list[Image.Image] = []
    for idx, candidate in enumerate(candidates):
        image = _render_single_candidate_path(
            local=local,
            agent_xy=agent_xy,
            candidate=candidate,
            path=paths.get(candidate.candidate_id) or [],
            color=_candidate_color(idx),
        )
        if output_dir is not None:
            out = Path(output_dir) / f"candidate_render_{candidate.candidate_id}.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            image.save(out)
        images.append(image)
    return images


def _render_single_candidate_path(
    *,
    local: LocalGridMap,
    agent_xy: tuple[float, float],
    candidate: CandidatePoint,
    path: list[tuple[float, float]],
    color: tuple[int, int, int],
) -> Image.Image:
    h, w = local.grid.shape
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[local.grid == UNKNOWN] = (30, 30, 30)
    img[local.grid == FREE] = (225, 225, 225)
    img[local.grid == OCCUPIED] = (45, 45, 45)

    img = cv2.flip(img, 0)
    if len(path) >= 2:
        pts = []
        for xy in path:
            row, col = _display_rc(local, xy)
            pts.append([col, row])
        cv2.polylines(img, [np.asarray(pts, dtype=np.int32)], False, color, 3)

    row, col = _display_rc(local, candidate.xy)
    cv2.circle(img, (col, row), 7, color, thickness=-1)
    cv2.putText(img, candidate.candidate_id, (col + 8, row - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    ar, ac = _display_rc(local, agent_xy)
    cv2.circle(img, (ac, ar), 7, (255, 255, 255), thickness=-1)
    cv2.circle(img, (ac, ar), 7, (0, 0, 0), thickness=1)
    cv2.putText(img, "agent", (ac + 8, ar + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    return Image.fromarray(img).resize((512, 512), Image.NEAREST)


def _candidate_color(idx: int) -> tuple[int, int, int]:
    palette = [(220, 60, 60), (60, 150, 230), (80, 180, 90), (230, 170, 40), (170, 90, 220)]
    return palette[idx % len(palette)]
