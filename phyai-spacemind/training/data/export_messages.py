"""Export SpaceMind recording calls.jsonl into framework-agnostic OpenAI Multimodal Messages JSONL.

Kept strictly pure Python (stdlib only) so offline data filtering and DAgger dataset preparation
never pull heavy training framework dependencies (verl / deepspeed / torch) into inference envs.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

# Pure-stdlib mirror of the zero-privileged-leak guard so SFT/DAgger datasets never ingest leaked prompts.
PRIVILEGED_LEAK_RE = re.compile(
    r"policy_task_state|evaluation_score|\bscore\s*=|milestones?\s*=|"
    r"CAPTURE_LOCKED|HANDOFF_READY|LOCK_ENGAGED|CAPTURE_DONE|PLUG_ALIGNED",
    re.IGNORECASE,
)


def _contains_privileged_leak(*texts: str) -> bool:
    return any(PRIVILEGED_LEAK_RE.search(t) for t in texts if t)


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def export_recording_to_messages(
    recording_dir: Union[str, Path],
    output_jsonl: Union[str, Path],
    *,
    roles: Optional[Sequence[str]] = None,
    actors: Optional[Sequence[str]] = None,
    only_ok: bool = True,
    only_intervened: bool = False,
    reject_privileged_leaks: bool = True,
) -> Dict[str, int]:
    """Convert one recording directory's ``calls.jsonl`` to OpenAI multimodal messages JSONL."""
    rec_path = Path(recording_dir).resolve()
    calls = _load_jsonl(rec_path / "calls.jsonl")
    role_filter = {r.strip().lower() for r in roles} if roles else None
    actor_filter = {a.strip().lower() for a in actors} if actors else None

    exported = 0
    skipped = 0
    rejected_leaks = 0
    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as handle:
        for row in calls:
            role = str(row.get("role") or "").strip().lower()
            if role_filter is not None and role not in role_filter:
                skipped += 1
                continue
            if only_ok and not bool(row.get("ok")):
                skipped += 1
                continue
            routing = row.get("routing") or {}
            actor = str(routing.get("actor") or "").strip().lower()
            if actor_filter is not None and actor not in actor_filter:
                skipped += 1
                continue
            if only_intervened and not bool(routing.get("intervened")):
                skipped += 1
                continue

            prompt_text = str(row.get("prompt") or "")
            system_text = str(row.get("system") or "").strip()
            assistant_text = str(row.get("reply_text") or "")
            if not assistant_text and row.get("reply_json") is not None:
                assistant_text = json.dumps(row["reply_json"], ensure_ascii=False)
            if reject_privileged_leaks and _contains_privileged_leak(
                system_text, prompt_text
            ):
                rejected_leaks += 1
                skipped += 1
                continue

            images = [
                str(rec_path / "images" / name)
                for name in (row.get("images") or [])
                if name
            ]
            user_content: List[Dict[str, Any]] = [{"type": "text", "text": prompt_text}]
            for image_path in images:
                user_content.append({"type": "image", "image": image_path})

            messages: List[Dict[str, Any]] = []
            if system_text:
                messages.append({"role": "system", "content": system_text})
            messages.append({"role": "user", "content": user_content})
            messages.append({"role": "assistant", "content": assistant_text})

            record = {
                "messages": messages,
                "images": images,
                "metadata": {
                    "recording": str(rec_path),
                    "call_n": row.get("n"),
                    "role": role,
                    "subgoal": row.get("subgoal"),
                    "cycle": row.get("cycle"),
                    "routing": routing,
                },
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            exported += 1

    return {
        "total": len(calls),
        "exported": exported,
        "skipped": skipped,
        "rejected_leaks": rejected_leaks,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export recording calls.jsonl to OpenAI multimodal messages JSONL."
    )
    parser.add_argument(
        "recording_dir", help="Path to one recording directory containing calls.jsonl"
    )
    parser.add_argument("output_jsonl", help="Destination JSONL file path")
    parser.add_argument(
        "--roles",
        nargs="+",
        default=None,
        help="Filter by VLM roles (e.g. planner executor)",
    )
    parser.add_argument(
        "--actors",
        nargs="+",
        default=None,
        help="Filter by routing actors (e.g. student teacher)",
    )
    parser.add_argument(
        "--only-intervened",
        action="store_true",
        help="Keep only teacher-intervened calls",
    )
    parser.add_argument(
        "--include-errors", action="store_true", help="Include calls where ok=false"
    )
    args = parser.parse_args(argv)
    stats = export_recording_to_messages(
        args.recording_dir,
        args.output_jsonl,
        roles=args.roles,
        actors=args.actors,
        only_ok=not args.include_errors,
        only_intervened=bool(args.only_intervened),
    )
    print(json.dumps(stats, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
