from __future__ import annotations

import os
import re


COMPLETION_SUMMARY_RE = re.compile(
    r"\b(reached|arrived|stopped|waiting|waited|finished|completed|done)\b"
    r"|at\s+the\s+(goal|destination|target)"
    r"|\b(entered|made it to|got to)\b.*\b(entrance|doorway|other room|target|destination)\b"
    r"|\b(in|inside|at|near)\s+the\s+(entrance|doorway)\b"
    r"|\bin\s+the\s+other\s+room\b",
    re.IGNORECASE,
)


def is_completion_summary(summary: str | None, pattern=COMPLETION_SUMMARY_RE) -> bool:
    if not summary:
        return False
    return bool(pattern.search(str(summary)))


def progress_field(text: str, label: str) -> str:
    labels = r"Progress so far|Remaining task|Stop allowed now"
    match = re.search(
        rf"(?:^|\n)\s*{re.escape(label)}\s*:\s*(.*?)(?=\n\s*(?:{labels})\s*:|\Z)",
        text or "",
        re.DOTALL | re.IGNORECASE,
    )
    return match.group(1).strip() if match else ""


def progress_bool(text: str) -> bool | None:
    raw = progress_field(text, "Stop allowed now")
    raw = raw.strip().lower()
    match = re.search(r"\b(1|true|yes|y|0|false|no|n)\b", raw)
    if not match:
        return None
    return match.group(1) in {"1", "true", "yes", "y"}


def format_progress_state(done: str, todo: str, stop_allowed: bool) -> str:
    done = str(done or "").strip() or "none"
    todo = str(todo or "").strip() or "continue following the instruction"
    stop = "yes" if stop_allowed else "no"
    return (
        "Progress state:\n"
        f"Progress so far: {done}\n"
        f"Remaining task: {todo}\n"
        f"Stop allowed now: {stop}"
    )


def progress_stop_permission(*texts: str | None) -> bool | None:
    for text in texts:
        parsed = progress_bool(str(text or ""))
        if parsed is not None:
            return parsed
    return None


def instruction_clauses(instruction: str) -> list[str]:
    text = re.sub(r"\s+", " ", str(instruction or "")).strip()
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+|\b(?:then|next|after that)\b", text, flags=re.IGNORECASE)
    clauses = [p.strip(" ,.;") for p in parts if p and p.strip(" ,.;")]
    return clauses or [text]


def lookup_gt_like_stage(
    spec: dict | None,
    *,
    episode_id: str = "",
    instruction: str = "",
    step_id: int | None = None,
) -> str:
    step_i = 0 if step_id is None else max(int(step_id), 0)
    spec = spec if isinstance(spec, dict) else {}

    stages = None
    episodes = spec.get("episodes") if isinstance(spec.get("episodes"), dict) else {}
    instructions = spec.get("instructions") if isinstance(spec.get("instructions"), dict) else {}
    if episode_id and episode_id in episodes:
        stages = episodes[episode_id]
    elif instruction in instructions:
        stages = instructions[instruction]

    if isinstance(stages, list) and stages:
        active = stages[0]
        for stage in stages:
            if not isinstance(stage, dict):
                continue
            from_step = int(stage.get("from_step", stage.get("min_step", 0)) or 0)
            if step_i >= from_step:
                active = stage
            else:
                break
        if isinstance(active, dict):
            return format_progress_state(
                active.get("done", "none"),
                active.get("todo", instruction),
                bool(active.get("stop_allowed", False)),
            )

    clauses = instruction_clauses(instruction)
    if not clauses:
        return ""
    default_cfg = spec.get("default") if isinstance(spec.get("default"), dict) else {}
    steps_per_clause = int(default_cfg.get("steps_per_clause", os.getenv("ENACTIVE_SIM_GT_PROGRESS_STEPS_PER_CLAUSE", "32")) or 32)
    steps_per_clause = max(1, steps_per_clause)
    idx = min(step_i // steps_per_clause, max(len(clauses) - 1, 0))
    done = ". ".join(clauses[:idx]) if idx > 0 else "none"
    todo = ". ".join(clauses[idx:]) if idx < len(clauses) else clauses[-1]
    stop_extra = int(default_cfg.get("stop_extra_steps", os.getenv("ENACTIVE_SIM_GT_PROGRESS_STOP_EXTRA_STEPS", "12")) or 12)
    stop_allowed = idx >= len(clauses) - 1 and step_i >= (len(clauses) - 1) * steps_per_clause + stop_extra
    return format_progress_state(done, todo, stop_allowed)
