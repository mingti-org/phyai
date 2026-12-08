"""Working-memory summarizer consuming thread-safe EvidenceLog snapshots (L4c, fixes P1-1)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

from pydantic import ValidationError

from src.contracts.deliberation import MemoryNote
from src.contracts.evidence import EvidenceLog
from src.core.execution.telemetry import assert_clean_prompt_text


@dataclass(frozen=True)
class NoteResult:
    note: Optional[MemoryNote]
    error: str = ""

    @property
    def ok(self) -> bool:
        return self.note is not None and not self.error


def render_note(note: Optional[MemoryNote]) -> str:
    if note is None:
        return ""
    lines = [f"MEMORY SUMMARY: {note.summary}"] if note.summary else []
    if note.facts:
        lines.append("FACTS: " + "; ".join(note.facts))
    if note.failures:
        lines.append("FAILURES: " + "; ".join(note.failures))
    if note.advice:
        lines.append("ADVICE: " + "; ".join(note.advice))
    return "\n".join(lines)


class MemorySummarizer:
    """Distills non-note EvidenceLog rows into a concise verified MemoryNote."""

    def __init__(self, vlm_client: Any, memory_prompts: Mapping[str, Any]) -> None:
        self.client = vlm_client
        self.prompts = dict(memory_prompts)

    def summarize(self, task: str, evidence: EvidenceLog) -> NoteResult:
        rows = evidence.snapshot_for_summarizer()
        if not rows:
            return NoteResult(note=MemoryNote())
        cfg = self.prompts.get("summarize") or {}
        system = str(cfg.get("system") or "")
        tmpl = str(cfg.get("text") or "TASK\n{task}\nEVIDENCE\n{evidence}")
        prompt = tmpl.format(task=task, evidence=evidence.render(rows[-20:]))
        assert_clean_prompt_text(system)
        assert_clean_prompt_text(prompt)
        reply = self.client.ask_json(prompt, images=(), system=system)
        if not reply.ok or not isinstance(reply.data, dict):
            return NoteResult(note=None, error=reply.error or "invalid memory JSON")
        try:
            note = MemoryNote.model_validate(reply.data)
            evidence.record("note", "", note.summary, note.model_dump())
            return NoteResult(note=note)
        except ValidationError as exc:
            return NoteResult(note=None, error=str(exc))
