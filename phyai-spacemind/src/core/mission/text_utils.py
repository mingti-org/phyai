"""Generic lexical utilities for subgoal deduplication and printed-label filtering (L4c)."""

from __future__ import annotations

import re
from typing import List, Sequence, Set

from src.contracts.deliberation import Subgoal

_SMALL = frozenset(
    {
        "the",
        "a",
        "an",
        "of",
        "with",
        "on",
        "in",
        "its",
        "it",
        "and",
        "to",
        "that",
        "this",
        "at",
        "by",
        "for",
        "is",
        "are",
        "from",
        "near",
        "beside",
        "next",
    }
)
_JAW_NOUN = ("jaw", "jaws", "gripper", "grippers", "finger", "fingers", "grip")
_JAW_VERB = (
    "open",
    "opens",
    "opened",
    "close",
    "closes",
    "closed",
    "shut",
    "release",
    "releases",
    "releasing",
)
_MOTION_STEMS = (
    "mov",
    "reach",
    "descen",
    "lower",
    "rais",
    "lift",
    "pull",
    "push",
    "turn",
    "rotat",
    "insert",
    "align",
    "swing",
    "retract",
    "locat",
    "find",
    "grasp",
    "grab",
    "pick",
    "approach",
    "position",
    "center",
    "extract",
    "unscrew",
    "screw",
    "fold",
    "captur",
)
_QUOTED = re.compile(r"['\"‘“]([^'\"‘’“”]{2,}?)['\"’”](?![A-Za-z])")


def _tokens(text: str) -> List[str]:
    return re.findall(r"[a-z']+", str(text or "").lower())


def content_words(text: str) -> Set[str]:
    return {tok for tok in _tokens(text) if tok not in _SMALL}


def foreign_labels(target: str, task: str) -> List[str]:
    task_words = content_words(task)
    if not task_words:
        return []
    out: List[str] = []
    for match in _QUOTED.finditer(str(target or "")):
        label = match.group(1).strip()
        words = [w for w in _tokens(label) if w not in _SMALL]
        if words and words[-1] not in task_words:
            out.append(label)
    return out


def without_labels(target: str, labels: Sequence[str]) -> str:
    wanted = {str(lbl).strip() for lbl in labels}
    text = str(target or "")
    for match in list(_QUOTED.finditer(text)):
        if match.group(1).strip() in wanted:
            text = text.replace(match.group(0), "")
    return " ".join(text.split()).strip(" ,.;:")


def derive_gripper_only(subgoal: str, criterion: str = "") -> bool:
    said = _tokens(subgoal)
    if not any(w in said for w in _JAW_NOUN) or not any(w in said for w in _JAW_VERB):
        return False
    combined = said + _tokens(criterion)
    return not any(tok.startswith(stem) for tok in combined for stem in _MOTION_STEMS)


def unique_subgoal_names(subgoals: Sequence[Subgoal]) -> List[Subgoal]:
    seen: dict[str, int] = {}
    out: List[Subgoal] = []
    for sg in subgoals:
        base = sg.name.strip() or "step"
        count = seen.get(base, 0) + 1
        seen[base] = count
        name = base if count == 1 else f"{base}_{count}"
        out.append(
            sg.model_copy(
                update={
                    "name": name,
                    "gripper_only": derive_gripper_only(sg.subgoal, sg.criterion),
                }
            )
        )
    return out
