# -*- coding: utf-8 -*-
"""Segmented instruction utilities for VLN-CE datasets with sub-tasks."""
from typing import Any
import json


def select_segmented_instruction(raw_instruction: Any, base_index: int) -> str:
    """Parse JSON-structured instructions with sub_tasks/range fields.

    Selects the sub-task whose range contains the current base_index.
    Falls back to top-level "task" or raw text.
    """
    if isinstance(raw_instruction, (list, tuple)):
        raw_instruction = raw_instruction[0] if len(raw_instruction) > 0 else ""

    if not isinstance(raw_instruction, str):
        return str(raw_instruction)

    text = raw_instruction.strip()
    if not text.startswith("{"):
        return text

    try:
        payload = json.loads(text)
    except Exception:
        return text

    if not isinstance(payload, dict):
        return text

    sub_tasks = payload.get("sub_tasks", [])
    if isinstance(sub_tasks, list):
        for item in sub_tasks:
            if not isinstance(item, dict):
                continue
            task = item.get("task")
            rng = item.get("range")
            if (
                isinstance(task, str)
                and isinstance(rng, list)
                and len(rng) == 2
                and all(isinstance(v, int) for v in rng)
                and rng[0] <= int(base_index) <= rng[1]
            ):
                return task.strip()

    top_task = payload.get("task")
    if isinstance(top_task, str) and top_task.strip():
        return top_task.strip()

    return text
