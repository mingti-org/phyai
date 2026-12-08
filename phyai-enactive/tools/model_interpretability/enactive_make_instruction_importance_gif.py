#!/usr/bin/env python3
"""Make a GIF/MP4 that overlays route-progress instruction saliency.

The tool consumes artifacts produced by enactive_visualize_generator_attention.py:

- sample_*/token_importance.json
- a real closed-loop first-person episode video, usually episode_video_*.mp4

It does not run the model. It visualizes per-word gradient saliency, which means
"how much the action output locally changes with this token embedding"; it is
not raw attention and not a causal text ablation.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from enactive.core.common.video_codec import transcode_mp4_to_h264


MAX_AUTO_CLAUSES = 5

CLAUSE_COLORS = [
    (67, 126, 196),
    (80, 160, 110),
    (225, 161, 42),
    (178, 104, 205),
    (215, 72, 76),
]


def _load_font(candidates: list[str], size: int) -> ImageFont.ImageFont:
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
]
BOLD_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
]


def _step_from_path(path: Path) -> int:
    match = re.search(r"step(\d+)", str(path))
    if not match:
        raise ValueError(f"Cannot parse step from {path}")
    return int(match.group(1))


def _find_episode_video(snapshot_dir: Path) -> Path:
    videos = sorted(snapshot_dir.glob("episode_video_*.mp4"))
    if not videos:
        raise FileNotFoundError(f"No episode_video_*.mp4 under {snapshot_dir}")
    return videos[-1]


def _read_video_frames(video_path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise RuntimeError(f"No frames read from video: {video_path}")
    return frames


def _clause_color(index: int) -> tuple[int, int, int]:
    return CLAUSE_COLORS[index % len(CLAUSE_COLORS)]


def _clean_token_word(word: str) -> str:
    return word.replace("Instruction:\n", "").replace("\n", " ").strip()


def _is_clause_end(text: str, *, split_commas: bool = False) -> bool:
    pattern = r"[.!?;]"
    if split_commas:
        pattern = r"[.!?;,]"
    return bool(re.search(pattern + r"[\"')\]]*$", text.strip()))


def _short_clause_desc(tokens: list[str], max_chars: int = 38) -> str:
    text = " ".join(tokens)
    text = re.sub(r"\s+", " ", text).strip(" ,")
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip(" ,") + "..."


def _build_clauses_from_words(
    words: list[dict],
    *,
    max_clauses: int = MAX_AUTO_CLAUSES,
) -> list[tuple[str, int, int, str]]:
    """Build clause ranges from the current instruction tokens.

    token_importance.json keeps original token indices.  The ranges returned here
    are index-inclusive/exclusive so _clause_means can aggregate saliency without
    depending on rendered text wrapping.
    """

    def _split(split_commas: bool) -> list[tuple[int, int, list[str]]]:
        raw: list[tuple[int, int, list[str]]] = []
        start_idx: int | None = None
        current_tokens: list[str] = []

        for item in words:
            idx = int(item["index"])
            text = _clean_token_word(str(item.get("word", "")))
            if not text:
                continue
            if start_idx is None:
                start_idx = idx
            current_tokens.append(text)
            if _is_clause_end(text, split_commas=split_commas):
                raw.append((start_idx, idx + 1, current_tokens))
                start_idx = None
                current_tokens = []

        if start_idx is not None and current_tokens:
            last_idx = int(words[-1]["index"]) if words else start_idx
            raw.append((start_idx, last_idx + 1, current_tokens))
        return raw

    raw_clauses = _split(split_commas=False)
    if len(raw_clauses) <= 2:
        comma_clauses = _split(split_commas=True)
        if len(comma_clauses) > len(raw_clauses):
            raw_clauses = comma_clauses

    if not raw_clauses and words:
        indices = [int(w["index"]) for w in words]
        tokens = [_clean_token_word(str(w.get("word", ""))) for w in words]
        tokens = [t for t in tokens if t]
        raw_clauses = [(min(indices), max(indices) + 1, tokens)]

    if len(raw_clauses) > max_clauses:
        merged_tail_tokens: list[str] = []
        tail_start = raw_clauses[max_clauses - 1][0]
        tail_end = raw_clauses[-1][1]
        for _, _, tokens in raw_clauses[max_clauses - 1 :]:
            merged_tail_tokens.extend(tokens)
        raw_clauses = raw_clauses[: max_clauses - 1] + [(tail_start, tail_end, merged_tail_tokens)]

    clauses = []
    for i, (start, end, tokens) in enumerate(raw_clauses):
        clauses.append((f"C{i + 1}", start, end, _short_clause_desc(tokens)))
    return clauses


def _saliency_color(value: float, lo: float, hi: float) -> tuple[int, int, int]:
    if hi <= lo:
        t = 0.0
    else:
        t = max(0.0, min(1.0, (value - lo) / (hi - lo)))
    if t < 0.5:
        u = t / 0.5
        c0 = np.array([120, 120, 120])
        c1 = np.array([235, 155, 38])
        color = c0 * (1 - u) + c1 * u
    else:
        u = (t - 0.5) / 0.5
        c0 = np.array([235, 155, 38])
        c1 = np.array([205, 35, 45])
        color = c0 * (1 - u) + c1 * u
    return tuple(int(v) for v in color)


def _clause_means(words: list[dict], clauses: list[tuple[str, int, int, str]]) -> list[float]:
    values = []
    for _, start, end, _ in clauses:
        xs = [float(w["value"]) for w in words if start <= int(w["index"]) < end]
        values.append(sum(xs) / len(xs) if xs else 0.0)
    return values


def _draw_colored_words(
    draw: ImageDraw.ImageDraw,
    words: list[dict],
    *,
    x0: int,
    y0: int,
    width: int,
    line_h: int,
    font_word: ImageFont.ImageFont,
    font_word_bold: ImageFont.ImageFont,
) -> None:
    values = np.array([float(w["value"]) for w in words], dtype=float)
    lo = float(np.percentile(values, 20)) if len(values) else 0.0
    hi = float(np.percentile(values, 92)) if len(values) else 1.0
    top_threshold = float(np.percentile(values, 88)) if len(values) else float("inf")
    x, y = x0, y0
    for item in words:
        raw = item["word"].replace("Instruction:\n", "").replace("\n", " ").strip()
        if not raw:
            continue
        text = raw + " "
        value = float(item["value"])
        font = font_word_bold if value >= top_threshold else font_word
        bbox = draw.textbbox((0, 0), text, font=font)
        text_w = bbox[2] - bbox[0]
        if x + text_w > x0 + width:
            x = x0
            y += line_h
        draw.text((x, y), text, font=font, fill=_saliency_color(value, lo, hi))
        x += text_w


def _make_canvas(
    rgb: np.ndarray,
    *,
    rec_idx: int,
    total: int,
    step: int,
    records: list[tuple[int, dict, list[dict]]],
    words: list[dict],
    clauses: list[tuple[str, int, int, str]],
    fonts: dict[str, ImageFont.ImageFont],
) -> Image.Image:
    canvas_w, canvas_h = 1500, 820
    canvas = Image.new("RGB", (canvas_w, canvas_h), (250, 250, 248))
    draw = ImageDraw.Draw(canvas)

    draw.text(
        (32, 22),
        "First-person view + instruction importance over route progress",
        font=fonts["title"],
        fill=(25, 25, 25),
    )
    draw.text(
        (32, 58),
        "Color = per-word action saliency; darker red means this word locally changes the predicted action more.",
        font=fonts["subtitle"],
        fill=(80, 80, 80),
    )

    img = Image.fromarray(rgb).resize((640, 480), Image.Resampling.BILINEAR)
    img_x, img_y = 32, 105
    canvas.paste(img, (img_x, img_y))
    draw.rectangle([img_x, img_y, img_x + 640, img_y + 480], outline=(30, 30, 30), width=2)
    draw.text(
        (img_x, img_y - 28),
        f"Actual first-person closed-loop video | frame {rec_idx + 1}/{total} | env step {step}",
        font=fonts["small_bold"],
        fill=(30, 30, 30),
    )

    panel_x, panel_y = 715, 105
    draw.rounded_rectangle(
        [panel_x - 18, panel_y - 18, canvas_w - 32, 625],
        radius=12,
        fill=(255, 255, 255),
        outline=(220, 220, 220),
        width=1,
    )
    draw.text(
        (panel_x, panel_y - 6),
        "Instruction saliency by trajectory progress",
        font=fonts["small_bold"],
        fill=(35, 35, 35),
    )
    _draw_colored_words(
        draw,
        words,
        x0=panel_x,
        y0=panel_y + 30,
        width=canvas_w - panel_x - 62,
        line_h=34,
        font_word=fonts["word"],
        font_word_bold=fonts["word_bold"],
    )

    values = _clause_means(words, clauses)
    peak = max(range(len(values)), key=lambda i: values[i])
    max_value = max(values) if max(values) > 0 else 1.0
    bar_x, bar_y = panel_x, 492
    draw.text(
        (bar_x, bar_y - 28),
        f"Current strongest clause: {clauses[peak][0]}  {clauses[peak][3]}",
        font=fonts["small_bold"],
        fill=_clause_color(peak),
    )
    for i, (label, _, _, desc) in enumerate(clauses):
        y = bar_y + i * 24
        color = _clause_color(i)
        draw.text((bar_x, y - 2), label, font=fonts["bar"], fill=color)
        draw.text((bar_x + 36, y - 2), desc, font=fonts["bar"], fill=(75, 75, 75))
        bx = bar_x + 245
        bw = int(330 * values[i] / max_value)
        draw.rounded_rectangle([bx, y, bx + 330, y + 13], radius=5, fill=(236, 236, 236))
        draw.rounded_rectangle([bx, y, bx + bw, y + 13], radius=5, fill=color)
        draw.text((bx + 340, y - 3), f"{values[i]:.3f}", font=fonts["bar"], fill=(70, 70, 70))

    prog_x, prog_y, prog_w = 32, 660, canvas_w - 64
    draw.text(
        (prog_x, prog_y - 28),
        "Route progress and dominant instruction clause",
        font=fonts["small_bold"],
        fill=(35, 35, 35),
    )
    draw.rounded_rectangle([prog_x, prog_y, prog_x + prog_w, prog_y + 18], radius=8, fill=(230, 230, 230))
    min_step, max_step = records[0][0], records[-1][0]
    for st, _, ws in records:
        cx = prog_x + int((st - min_step) / (max_step - min_step) * prog_w) if max_step > min_step else prog_x
        cvals = _clause_means(ws, clauses)
        cpeak = max(range(len(cvals)), key=lambda i: cvals[i])
        draw.line([cx, prog_y - 4, cx, prog_y + 22], fill=_clause_color(cpeak), width=3)
    cur_x = prog_x + int((step - min_step) / (max_step - min_step) * prog_w) if max_step > min_step else prog_x
    draw.ellipse([cur_x - 8, prog_y - 9, cur_x + 8, prog_y + 27], fill=(20, 20, 20), outline=(255, 255, 255), width=2)
    draw.text((prog_x, prog_y + 32), f"step {min_step}", font=fonts["small"], fill=(90, 90, 90))
    draw.text((prog_x + prog_w - 70, prog_y + 32), f"step {max_step}", font=fonts["small"], fill=(90, 90, 90))
    legend_x = prog_x + 180
    for i, (label, _, _, desc) in enumerate(clauses):
        lx = legend_x + i * 245
        draw.rectangle([lx, prog_y + 36, lx + 16, prog_y + 52], fill=_clause_color(i))
        draw.text((lx + 22, prog_y + 33), f"{label}: {desc}", font=fonts["small"], fill=(70, 70, 70))

    return canvas


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "把闭环真实第一视角视频和 Enactive token_importance.json 的 instruction "
            "gradient saliency 合成为 GIF/MP4。"
        )
    )
    parser.add_argument("--analysis-dir", required=True, help="包含 sample_*/token_importance.json 的目录。")
    parser.add_argument("--episode-video", help="真实第一视角 episode_video_*.mp4。未指定时从 --snapshot-dir 自动找。")
    parser.add_argument("--snapshot-dir", help="闭环 episode 的 enactive_server_snapshots/<episode> 目录。")
    parser.add_argument("--output-gif", help="输出 GIF 路径，默认写到 analysis-dir。")
    parser.add_argument("--output-mp4", help="输出 MP4 路径，默认写到 analysis-dir。")
    parser.add_argument("--duration-ms", type=int, default=850, help="GIF 每帧时长。")
    parser.add_argument("--mp4-fps", type=float, default=1.2, help="MP4 帧率。")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    analysis_dir = Path(args.analysis_dir)
    if not analysis_dir.exists():
        raise FileNotFoundError(analysis_dir)
    if args.episode_video:
        video_path = Path(args.episode_video)
    elif args.snapshot_dir:
        video_path = _find_episode_video(Path(args.snapshot_dir))
    else:
        raise ValueError("Pass either --episode-video or --snapshot-dir")

    output_gif = Path(args.output_gif) if args.output_gif else analysis_dir / "instruction_importance_progress.gif"
    output_mp4 = Path(args.output_mp4) if args.output_mp4 else analysis_dir / "instruction_importance_progress.mp4"
    output_gif.parent.mkdir(parents=True, exist_ok=True)
    output_mp4.parent.mkdir(parents=True, exist_ok=True)

    token_paths = sorted(analysis_dir.glob("sample_*/token_importance.json"), key=_step_from_path)
    if not token_paths:
        raise FileNotFoundError(f"No sample_*/token_importance.json under {analysis_dir}")

    records = []
    for path in token_paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        records.append((_step_from_path(path), data, data["text"]["gradient_saliency"]))
    clauses = _build_clauses_from_words(records[0][2])
    print("[clauses] " + "; ".join(f"{label}={desc}" for label, _, _, desc in clauses))

    video_frames = _read_video_frames(video_path)
    if len(video_frames) != len(records):
        print(f"[warn] video frames={len(video_frames)} token records={len(records)}; using min count")
    count = min(len(video_frames), len(records))
    video_frames = video_frames[:count]
    records = records[:count]

    fonts = {
        "title": _load_font(BOLD_CANDIDATES, 28),
        "subtitle": _load_font(FONT_CANDIDATES, 18),
        "word": _load_font(FONT_CANDIDATES, 22),
        "word_bold": _load_font(BOLD_CANDIDATES, 22),
        "small": _load_font(FONT_CANDIDATES, 16),
        "small_bold": _load_font(BOLD_CANDIDATES, 16),
        "bar": _load_font(FONT_CANDIDATES, 15),
    }

    canvases = []
    for idx, (rgb, (step, data, words)) in enumerate(zip(video_frames, records)):
        canvases.append(
            _make_canvas(
                rgb,
                rec_idx=idx,
                total=count,
                step=step,
                records=records,
                words=words,
                clauses=clauses,
                fonts=fonts,
            )
        )

    canvases[0].save(
        output_gif,
        save_all=True,
        append_images=canvases[1:],
        duration=args.duration_ms,
        loop=0,
    )
    print(f"[saved] {output_gif}")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_mp4), fourcc, args.mp4_fps, (canvases[0].width, canvases[0].height))
    for canvas in canvases:
        writer.write(cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR))
    writer.release()
    transcode_mp4_to_h264(output_mp4)
    print(f"[saved] {output_mp4}")


if __name__ == "__main__":
    main()
