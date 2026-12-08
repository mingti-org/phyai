#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from enactive.core.common.video_codec import transcode_mp4_to_h264


ACTION_NAMES = {0: "stop", 1: "forward", 2: "turn_left", 3: "turn_right"}
PUNCT = {"，", ",", ".", "。", ":", ":\n", "\\n"}


@dataclass
class TokenStep:
    episode_id: str
    instruction: str
    step_id: int
    sample_dir: Path
    pred: str
    stop: bool
    endpoint_x: float
    endpoint_y: float
    endpoint_dist: float
    endpoint_yaw_deg: float
    text_grad_pct: float
    image_grad_pct: float
    hist_grad_pct: float
    tokens: list[dict[str, Any]]


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_pt(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu")
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


def _instruction(meta: dict[str, Any]) -> str:
    prompt = meta.get("prompt") or {}
    return str(prompt.get("original_instruction") or prompt.get("instruction") or "")


def _response_extra(meta: dict[str, Any]) -> dict[str, Any]:
    decision = meta.get("decision") or {}
    extra = decision.get("response_extra")
    return extra if isinstance(extra, dict) else {}


def _trajectory(meta: dict[str, Any]) -> list[list[float]]:
    extra = _response_extra(meta)
    traj = extra.get("trajectory")
    if isinstance(traj, list):
        return traj
    decision = meta.get("decision") or {}
    traj = decision.get("trajectory")
    return traj if isinstance(traj, list) else []


def _endpoint(meta: dict[str, Any]) -> tuple[float, float, float, float]:
    traj = _trajectory(meta)
    if not traj:
        return (float("nan"), float("nan"), float("nan"), float("nan"))
    end = traj[-1]
    x = float(end[0]) if len(end) > 0 else float("nan")
    y = float(end[1]) if len(end) > 1 else float("nan")
    yaw = float(end[3]) if len(end) > 3 else float("nan")
    return x, y, float(math.hypot(x, y)), yaw


def _pred(sample_dir: Path) -> str:
    path = sample_dir / "discrete_action_pred.pt"
    if not path.exists():
        return "unknown"
    obj = _load_pt(path)
    if torch.is_tensor(obj) and obj.numel():
        return ACTION_NAMES.get(int(obj.flatten()[0].item()), str(int(obj.flatten()[0].item())))
    return "unknown"


def _segment_pct(tokens: list[dict[str, Any]], values: np.ndarray) -> dict[str, float]:
    sums: dict[str, float] = defaultdict(float)
    total = 0.0
    for tok in tokens:
        idx = int(tok.get("index", -1))
        if 0 <= idx < len(values):
            val = float(values[idx])
            sums[str(tok.get("segment") or "unknown")] += val
            total += val
    if total <= 0:
        return {}
    return {k: 100.0 * v / total for k, v in sums.items()}


def _instruction_tokens(tokens_json: dict[str, Any], grad: np.ndarray, attn: np.ndarray) -> list[dict[str, Any]]:
    toks = tokens_json.get("tokens") or []
    start = None
    end = None
    for i, tok in enumerate(toks):
        if tok.get("segment") == "text" and str(tok.get("text")) == "Instruction":
            start = i + 1
            break
    if start is None:
        return []
    # Skip ":" / ":\n" after "Instruction".
    while start < len(toks) and str(toks[start].get("text")) in {":", ":\n", "\\n"}:
        start += 1
    for i in range(start, len(toks)):
        if str(toks[i].get("text")) == "<|im_end|>":
            end = i
            break
    if end is None:
        end = len(toks)
    out = []
    for tok in toks[start:end]:
        if tok.get("segment") != "text":
            continue
        idx = int(tok.get("index", -1))
        if idx < 0:
            continue
        text = str(tok.get("text") or tok.get("token") or "")
        out.append(
            {
                "index": idx,
                "text": text,
                "grad": float(grad[idx]) if idx < len(grad) else float("nan"),
                "attn": float(attn[idx]) if idx < len(attn) else float("nan"),
            }
        )
    return out


def _collect(root: Path) -> list[TokenStep]:
    rows: list[TokenStep] = []
    for meta_path in sorted(root.glob("go2_live_*/enactive_explain/sample_*/metadata.json")):
        sample_dir = meta_path.parent
        token_path = sample_dir / "tokens.json"
        grad_path = sample_dir / "gradient_saliency_per_token.npy"
        attn_path = sample_dir / "attention_average_per_token.npy"
        if not token_path.exists() or not grad_path.exists() or not attn_path.exists():
            continue
        meta = _load_json(meta_path)
        tokens_json = _load_json(token_path)
        grad = np.load(grad_path)
        attn = np.load(attn_path)
        tokens = tokens_json.get("tokens") or []
        seg = _segment_pct(tokens, grad)
        x, y, dist, yaw = _endpoint(meta)
        rows.append(
            TokenStep(
                episode_id=str(meta.get("episode_id") or meta_path.parents[2].name),
                instruction=_instruction(meta),
                step_id=int(meta.get("step_id") or 0),
                sample_dir=sample_dir,
                pred=_pred(sample_dir),
                stop=bool(_response_extra(meta).get("stop", False)),
                endpoint_x=x,
                endpoint_y=y,
                endpoint_dist=dist,
                endpoint_yaw_deg=yaw,
                text_grad_pct=float(seg.get("text", 0.0)),
                image_grad_pct=float(seg.get("image", 0.0)),
                hist_grad_pct=float(seg.get("hist_action", 0.0)),
                tokens=_instruction_tokens(tokens_json, grad, attn),
            )
        )
    rows.sort(key=lambda r: (r.episode_id, r.step_id))
    return rows


def _norm_token(text: str) -> str:
    return text.replace("\n", "\\n")


def _safe_name(text: str, fallback: str = "episode") -> str:
    text = str(text or "").strip()
    if not text:
        text = fallback
    text = re.sub(r"[^\w\u4e00-\u9fff.-]+", "_", text, flags=re.UNICODE)
    return text[:120] or fallback


def _load_font(size: int, *, bold: bool = False) -> ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> tuple[int, int]:
    box = draw.textbbox((0, 0), text, font=font)
    return box[2] - box[0], box[3] - box[1]


def _heat_color(value: float, lo: float, hi: float) -> tuple[int, int, int]:
    if not math.isfinite(value):
        value = 0.0
    if hi <= lo:
        t = 0.0
    else:
        t = max(0.0, min(1.0, (float(value) - lo) / (hi - lo)))
    if t < 0.5:
        u = t / 0.5
        c0 = np.array([245, 245, 245], dtype=np.float32)
        c1 = np.array([244, 169, 59], dtype=np.float32)
    else:
        u = (t - 0.5) / 0.5
        c0 = np.array([244, 169, 59], dtype=np.float32)
        c1 = np.array([190, 40, 45], dtype=np.float32)
    color = c0 * (1.0 - u) + c1 * u
    return tuple(int(x) for x in color)


def _episode_groups(rows: list[TokenStep]) -> dict[str, list[TokenStep]]:
    by_ep: dict[str, list[TokenStep]] = defaultdict(list)
    for row in rows:
        by_ep[row.episode_id].append(row)
    for ep_rows in by_ep.values():
        ep_rows.sort(key=lambda r: r.step_id)
    return dict(by_ep)


def _episode_output_dir(output_dir: Path, episode_id: str, instruction: str) -> Path:
    return output_dir / f"{episode_id}_{_safe_name(instruction, 'no_instruction')}"


def _token_labels(ep_rows: list[TokenStep]) -> list[str]:
    best = max(ep_rows, key=lambda r: len(r.tokens), default=None)
    if best is None:
        return []
    labels = []
    for tok in best.tokens:
        text = _norm_token(str(tok.get("text", ""))).strip()
        if text:
            labels.append(text)
    return labels


def _token_values_by_position(row: TokenStep, key: str, n: int) -> list[float]:
    values = [0.0] * n
    for idx, tok in enumerate(row.tokens[:n]):
        try:
            values[idx] = float(tok.get(key, 0.0))
        except Exception:
            values[idx] = 0.0
    return values


def _episode_value_range(ep_rows: list[TokenStep], key: str = "grad") -> tuple[float, float]:
    vals = []
    for row in ep_rows:
        for tok in row.tokens:
            val = tok.get(key)
            try:
                val_f = float(val)
            except Exception:
                continue
            if math.isfinite(val_f):
                vals.append(val_f)
    if not vals:
        return 0.0, 1.0
    arr = np.array(vals, dtype=np.float32)
    lo = float(np.percentile(arr, 5))
    hi = float(np.percentile(arr, 95))
    if hi <= lo:
        lo, hi = float(np.min(arr)), float(np.max(arr))
    if hi <= lo:
        hi = lo + 1.0
    return lo, hi


def _write_instruction_timeline(ep_rows: list[TokenStep], out_path: Path) -> None:
    labels = _token_labels(ep_rows)
    if not labels:
        return
    lo, hi = _episode_value_range(ep_rows, "grad")
    font_small = _load_font(12)
    font_bold = _load_font(16, bold=True)
    cell_w = max(34, min(72, 540 // max(1, len(labels))))
    cell_h = 26
    left_w = 300
    top_h = 108
    right_w = 220
    width = left_w + right_w + cell_w * len(labels) + 36
    height = top_h + cell_h * len(ep_rows) + 62
    img = Image.new("RGB", (width, height), (250, 250, 248))
    draw = ImageDraw.Draw(img)
    draw.text((18, 16), f"{ep_rows[0].episode_id}  {ep_rows[0].instruction}", font=font_bold, fill=(25, 25, 25))
    draw.text(
        (18, 46),
        "Instruction token gradient saliency per /act call. Color is episode-normalized local action sensitivity.",
        font=font_small,
        fill=(80, 80, 80),
    )
    x0 = left_w
    y0 = top_h
    for j, label in enumerate(labels):
        x = x0 + j * cell_w
        short = label if len(label) <= 6 else label[:5] + "..."
        draw.text((x + 2, 78), short, font=font_small, fill=(30, 30, 30))
    draw.text((18, y0 - 24), "step/action/end", font=font_small, fill=(70, 70, 70))
    for i, row in enumerate(ep_rows):
        y = y0 + i * cell_h
        row_label = (
            f"{row.step_id:03d} {row.pred:<10} "
            f"y={row.endpoint_y:+.2f} yaw={row.endpoint_yaw_deg:+.1f} d={row.endpoint_dist:.2f}"
        )
        draw.text((18, y + 5), row_label, font=font_small, fill=(35, 35, 35))
        vals = _token_values_by_position(row, "grad", len(labels))
        attn_vals = _token_values_by_position(row, "attn", len(labels))
        attn_peak = max(attn_vals) if attn_vals else 0.0
        for j, val in enumerate(vals):
            x = x0 + j * cell_w
            color = _heat_color(val, lo, hi)
            draw.rectangle([x, y, x + cell_w - 2, y + cell_h - 2], fill=color, outline=(215, 215, 215))
            if attn_peak > 0:
                attn_h = int((cell_h - 5) * max(0.0, min(1.0, attn_vals[j] / attn_peak)))
                draw.rectangle([x + cell_w - 7, y + cell_h - 3 - attn_h, x + cell_w - 4, y + cell_h - 3], fill=(35, 35, 35))
        top = _top_tokens_for_row(row, k=3)
        draw.text((x0 + len(labels) * cell_w + 16, y + 5), ", ".join(top), font=font_small, fill=(45, 45, 45))
    legend_x = 18
    legend_y = height - 40
    draw.text((legend_x, legend_y), f"grad range p5-p95: {lo:.3g}..{hi:.3g}; black tick inside cells = relative attention", font=font_small, fill=(70, 70, 70))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, quality=95)


def _current_frame(row: TokenStep) -> Image.Image:
    frames = sorted((row.sample_dir / "frames").glob("understander_*.jpg"))
    if not frames:
        return Image.new("RGB", (480, 270), (20, 20, 20))
    try:
        return Image.open(frames[-1]).convert("RGB")
    except Exception:
        return Image.new("RGB", (480, 270), (20, 20, 20))


def _draw_token_video_frame(
    row: TokenStep,
    ep_rows: list[TokenStep],
    labels: list[str],
    *,
    rec_idx: int,
    lo: float,
    hi: float,
    fonts: dict[str, ImageFont.ImageFont],
) -> Image.Image:
    canvas = Image.new("RGB", (1500, 820), (248, 248, 246))
    draw = ImageDraw.Draw(canvas)
    draw.text((32, 22), f"{row.episode_id}  instruction token importance", font=fonts["title"], fill=(20, 20, 20))
    draw.text((32, 60), row.instruction, font=fonts["subtitle"], fill=(55, 55, 55))

    view = _current_frame(row).resize((640, 360), Image.Resampling.BILINEAR)
    canvas.paste(view, (32, 112))
    draw.rectangle([32, 112, 672, 472], outline=(35, 35, 35), width=2)
    draw.text(
        (32, 486),
        f"step {row.step_id}  pred={row.pred}  end: x={row.endpoint_x:.2f}, y={row.endpoint_y:.2f}, yaw={row.endpoint_yaw_deg:.1f}, dist={row.endpoint_dist:.2f}  stop={row.stop}",
        font=fonts["small_bold"],
        fill=(35, 35, 35),
    )
    draw.text(
        (32, 516),
        f"segment grad: text={row.text_grad_pct:.1f}% image={row.image_grad_pct:.1f}% hist_action={row.hist_grad_pct:.1f}%",
        font=fonts["small"],
        fill=(75, 75, 75),
    )

    panel_x, panel_y = 720, 112
    draw.text((panel_x, panel_y - 34), "Current instruction tokens", font=fonts["small_bold"], fill=(35, 35, 35))
    vals = _token_values_by_position(row, "grad", len(labels))
    attn_vals = _token_values_by_position(row, "attn", len(labels))
    attn_peak = max(attn_vals) if attn_vals else 0.0
    max_bar_w = 440
    bar_h = 28
    gap = 10
    for j, label in enumerate(labels[:16]):
        y = panel_y + j * (bar_h + gap)
        color = _heat_color(vals[j], lo, hi)
        text = label if len(label) <= 26 else label[:23] + "..."
        draw.text((panel_x, y + 4), text, font=fonts["word"], fill=(25, 25, 25))
        bx = panel_x + 190
        bw = int(max_bar_w * max(0.0, min(1.0, (vals[j] - lo) / (hi - lo)))) if hi > lo else 0
        draw.rectangle([bx, y, bx + max_bar_w, y + bar_h], fill=(232, 232, 232))
        draw.rectangle([bx, y, bx + bw, y + bar_h], fill=color)
        if attn_peak > 0:
            aw = int(max_bar_w * max(0.0, min(1.0, attn_vals[j] / attn_peak)))
            draw.rectangle([bx, y + bar_h - 5, bx + aw, y + bar_h - 1], fill=(30, 30, 30))
        draw.text((bx + max_bar_w + 12, y + 4), f"{vals[j]:.3g}", font=fonts["small"], fill=(45, 45, 45))
    if len(labels) > 16:
        draw.text((panel_x, panel_y + 16 * (bar_h + gap) + 5), f"+ {len(labels) - 16} more tokens in timeline PNG", font=fonts["small"], fill=(80, 80, 80))

    prog_x, prog_y, prog_w = 32, 620, 1436
    draw.text((prog_x, prog_y - 28), "Episode timeline: dominant token per act call", font=fonts["small_bold"], fill=(35, 35, 35))
    draw.rectangle([prog_x, prog_y, prog_x + prog_w, prog_y + 24], fill=(226, 226, 226))
    for i, other in enumerate(ep_rows):
        vals_i = _token_values_by_position(other, "grad", len(labels))
        best = int(np.argmax(vals_i)) if vals_i else 0
        x = prog_x + int(i / max(1, len(ep_rows) - 1) * prog_w)
        color = _heat_color(max(vals_i) if vals_i else 0.0, lo, hi)
        draw.line([x, prog_y - 3, x, prog_y + 27], fill=color, width=4)
        if i == rec_idx:
            draw.ellipse([x - 9, prog_y - 10, x + 9, prog_y + 34], fill=(20, 20, 20), outline=(255, 255, 255), width=2)
        if len(ep_rows) <= 28 or i % max(1, len(ep_rows) // 16) == 0:
            draw.text((x - 10, prog_y + 34), str(other.step_id), font=fonts["tiny"], fill=(80, 80, 80))
        if i == rec_idx:
            token = labels[best] if best < len(labels) else ""
            draw.text((prog_x, prog_y + 62), f"current strongest token: {token}  grad={max(vals_i) if vals_i else 0.0:.3g}", font=fonts["small_bold"], fill=(35, 35, 35))

    return canvas


def _write_instruction_video(ep_rows: list[TokenStep], out_path: Path) -> bool:
    labels = _token_labels(ep_rows)
    if not labels or not ep_rows:
        return False
    lo, hi = _episode_value_range(ep_rows, "grad")
    fonts = {
        "title": _load_font(28, bold=True),
        "subtitle": _load_font(22),
        "word": _load_font(19),
        "small": _load_font(16),
        "small_bold": _load_font(16, bold=True),
        "tiny": _load_font(12),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), 1.5, (1500, 820))
    if not writer.isOpened():
        return False
    for i, row in enumerate(ep_rows):
        frame = _draw_token_video_frame(row, ep_rows, labels, rec_idx=i, lo=lo, hi=hi, fonts=fonts)
        writer.write(cv2.cvtColor(np.asarray(frame), cv2.COLOR_RGB2BGR))
    writer.release()
    transcode_mp4_to_h264(out_path)
    return True


def _write_per_episode_visuals(rows: list[TokenStep], output_dir: Path) -> dict[str, dict[str, str]]:
    outputs: dict[str, dict[str, str]] = {}
    for episode_id, ep_rows in _episode_groups(rows).items():
        if not ep_rows:
            continue
        ep_out = _episode_output_dir(output_dir, episode_id, ep_rows[0].instruction)
        ep_out.mkdir(parents=True, exist_ok=True)
        timeline_path = ep_out / "instruction_token_timeline.png"
        video_path = ep_out / "instruction_token_video.mp4"
        _write_instruction_timeline(ep_rows, timeline_path)
        video_ok = _write_instruction_video(ep_rows, video_path)
        outputs[episode_id] = {
            "timeline_png": str(timeline_path),
            "video_mp4": str(video_path) if video_ok else "",
        }
    return outputs


def _token_rows(rows: list[TokenStep], token_pattern: str) -> list[tuple[TokenStep, dict[str, Any]]]:
    out = []
    pat = token_pattern.lower()
    for row in rows:
        for tok in row.tokens:
            text = _norm_token(str(tok["text"]))
            if pat in text.lower():
                out.append((row, tok))
    return out


def _quantile_split(items: list[tuple[TokenStep, dict[str, Any]]]) -> tuple[list, list]:
    if not items:
        return [], []
    vals = np.array([float(tok["grad"]) for _, tok in items], dtype=np.float32)
    hi = float(np.quantile(vals, 0.67))
    lo = float(np.quantile(vals, 0.33))
    high = [(row, tok) for row, tok in items if float(tok["grad"]) >= hi]
    low = [(row, tok) for row, tok in items if float(tok["grad"]) <= lo]
    return high, low


def _mean(items: list[float]) -> float:
    return float(np.mean(items)) if items else float("nan")


def _token_effect(rows: list[TokenStep], token_pattern: str) -> dict[str, Any]:
    items = _token_rows(rows, token_pattern)
    high, low = _quantile_split(items)
    def pack(group: list[tuple[TokenStep, dict[str, Any]]]) -> dict[str, Any]:
        return {
            "n": len(group),
            "grad_mean": _mean([float(tok["grad"]) for _, tok in group]),
            "attn_mean": _mean([float(tok["attn"]) for _, tok in group]),
            "endpoint_y_mean": _mean([row.endpoint_y for row, _ in group]),
            "endpoint_abs_yaw_mean": _mean([abs(row.endpoint_yaw_deg) for row, _ in group]),
            "endpoint_dist_mean": _mean([row.endpoint_dist for row, _ in group]),
            "stop_rate": _mean([1.0 if row.stop else 0.0 for row, _ in group]),
            "actions": dict(Counter(row.pred for row, _ in group)),
        }
    return {
        "token": token_pattern,
        "overall": pack(items),
        "high_grad_top_third": pack(high),
        "low_grad_bottom_third": pack(low),
    }


def _top_tokens_for_row(row: TokenStep, k: int = 5) -> list[str]:
    toks = [t for t in row.tokens if _norm_token(str(t["text"])) not in PUNCT]
    toks.sort(key=lambda x: float(x["grad"]), reverse=True)
    return [f"{_norm_token(str(t['text']))}:{float(t['grad']):.2f}" for t in toks[:k]]


def _semantic_label(row: TokenStep) -> str:
    if row.stop:
        return "STOP"
    if row.endpoint_y > 0.08:
        return "leftward"
    if row.endpoint_y < -0.08:
        return "rightward"
    return "straightish"


def _episode_markdown(rows: list[TokenStep]) -> str:
    lines = []
    by_ep: dict[str, list[TokenStep]] = defaultdict(list)
    for row in rows:
        by_ep[row.episode_id].append(row)
    for episode_id, ep_rows in sorted(by_ep.items(), key=lambda kv: kv[0]):
        instr = ep_rows[0].instruction if ep_rows else ""
        lines.append(f"## {episode_id} - {instr}")
        lines.append("")
        lines.append("| step | pred | endpoint y/yaw/dist | condition | text/img/hist grad | top instruction tokens |")
        lines.append("|---:|---|---|---|---|---|")
        for row in ep_rows:
            lines.append(
                "| {step} | {pred} | y={y:.2f}, yaw={yaw:.1f}, d={dist:.2f} | {cond} | "
                "text={text:.1f}%, img={img:.1f}%, hist={hist:.1f}% | {tokens} |".format(
                    step=row.step_id,
                    pred=row.pred,
                    y=row.endpoint_y,
                    yaw=row.endpoint_yaw_deg,
                    dist=row.endpoint_dist,
                    cond=_semantic_label(row),
                    text=row.text_grad_pct,
                    img=row.image_grad_pct,
                    hist=row.hist_grad_pct,
                    tokens=", ".join(_top_tokens_for_row(row)),
                )
            )
        lines.append("")
    return "\n".join(lines)


def _interpret_effect(effect: dict[str, Any], expected: str) -> str:
    hi = effect["high_grad_top_third"]
    lo = effect["low_grad_bottom_third"]
    token = effect["token"]
    if hi["n"] == 0:
        return f"- `{token}`: not observed."
    msg = (
        f"- `{token}` high-gradient steps: n={hi['n']}, actions={hi['actions']}, "
        f"mean_y={hi['endpoint_y_mean']:.3f}, mean_abs_yaw={hi['endpoint_abs_yaw_mean']:.1f}, "
        f"stop_rate={hi['stop_rate']:.2f}; low-gradient mean_y={lo['endpoint_y_mean']:.3f}, "
        f"mean_abs_yaw={lo['endpoint_abs_yaw_mean']:.1f}. Expected: {expected}."
    )
    return msg


def _write_outputs(rows: list[TokenStep], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    per_episode_visuals = _write_per_episode_visuals(rows, output_dir)
    interesting = [
        ("左", "positive y / leftward trajectory"),
        ("右", "negative y / rightward trajectory"),
        ("掉", "large absolute yaw for turn-around"),
        ("头", "large absolute yaw for turn-around"),
        ("门", "door-related progress or stop near the door"),
        ("进去", "forward progress through doorway"),
        ("进门", "forward progress through doorway"),
        ("停止", "STOP or short endpoint"),
        ("stop", "STOP or short endpoint"),
        ("前方", "front-corridor direction"),
        ("走廊", "corridor traversal"),
        ("穿过", "cross/pass-through progress"),
        ("left", "positive y / leftward trajectory"),
        ("right", "negative y / rightward trajectory"),
        ("around", "large absolute yaw for turn-around"),
        ("door", "door-related progress"),
    ]
    effects = {tok: _token_effect(rows, tok) for tok, _ in interesting}
    serial_rows = [
        {
            "episode_id": r.episode_id,
            "instruction": r.instruction,
            "step_id": r.step_id,
            "pred": r.pred,
            "stop": r.stop,
            "endpoint_y": r.endpoint_y,
            "endpoint_yaw_deg": r.endpoint_yaw_deg,
            "endpoint_dist": r.endpoint_dist,
            "text_grad_pct": r.text_grad_pct,
            "image_grad_pct": r.image_grad_pct,
            "hist_grad_pct": r.hist_grad_pct,
            "top_instruction_tokens": _top_tokens_for_row(r, k=8),
            "tokens": r.tokens,
        }
        for r in rows
    ]
    with (output_dir / "instruction_token_diagnosis.json").open("w", encoding="utf-8") as f:
        json.dump({"effects": effects, "steps": serial_rows, "per_episode_visuals": per_episode_visuals}, f, ensure_ascii=False, indent=2)

    lines = [
        "# Instruction Token Diagnosis",
        "",
        f"Analyzed {len(set(r.episode_id for r in rows))} episodes / {len(rows)} act calls.",
        "",
        "This report only uses tokens after the literal `Instruction:` field. "
        "Gradient means local sensitivity of the saved action output to that token embedding; "
        "attention is the saved generator attention average. These are not full causal ablations.",
        "",
        "Per-trajectory visualizations were written next to each episode report:",
        "`instruction_token_timeline.png` is a step-by-token heatmap and "
        "`instruction_token_video.mp4` overlays the current model frame, token bars, and episode timeline.",
        "",
        "## Token-Level Findings",
        "",
    ]
    for tok, expected in interesting:
        effect = effects[tok]
        if effect["overall"]["n"] > 0:
            lines.append(_interpret_effect(effect, expected))
    lines.extend(
        [
            "",
            "## What This Means",
            "",
            "- Direction words are salient but weakly controlling. `左` and `右` often have high gradient, but the endpoint sign still flips or collapses to near-straight in many steps.",
            "- `掉/头` are usually among the highest-gradient tokens in turn-around commands, yet high-gradient turn-around steps do not reliably produce large yaw. The model is sensitive to the phrase but does not execute the full phase.",
            "- `门/进去/穿过/走廊` tokens tend to stay salient as generic navigation intent, not as grounded evidence that the visual doorway/corridor is centered or reached.",
            "- `停止/stop` is not the main STOP mechanism in these runs. STOP mostly appears when the trajectory endpoint becomes short, so a high stop token is not sufficient and a low stop token can still stop through endpoint gating.",
            "",
            "## Per-Step Token Evidence",
            "",
            _episode_markdown(rows),
        ]
    )
    (output_dir / "INSTRUCTION_TOKEN_DIAGNOSIS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("output/live_go2_server"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/realworld/analysis/realworld_go2_full_20260701"))
    args = parser.parse_args()
    rows = _collect(args.root.resolve())
    _write_outputs(rows, args.output_dir.resolve())
    print(args.output_dir.resolve() / "INSTRUCTION_TOKEN_DIAGNOSIS.md")


if __name__ == "__main__":
    main()
