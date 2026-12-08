from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from enactive.runtime.inference.common.openai_responses import image_data_url


TASK_MODES = ["vln", "objnav", "pointnav", "recovery", "verification"]


def build_agent_tools(history_profiles: list[str]) -> list[dict[str, Any]]:
    profile_names = history_profiles or ["checkpoint_default"]
    observation_schema = {
        "type": "object",
        "properties": {
            "claim": {"type": "string"},
            "keyframe_ids": {"type": "array", "items": {"type": "string"}},
            "confidence": {"type": "number"},
        },
        "required": ["claim", "keyframe_ids", "confidence"],
        "additionalProperties": False,
    }
    return [
        {
            "type": "function",
            "name": "write_notebook",
            "description": (
                "Write source-indexed evidence from the completed navigation segment into the "
                "local structured notebook. Call this before the next navigation decision when "
                "the observations establish useful progress or disconfirm a hypothesis."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "outcome": {
                        "type": "string",
                        "enum": ["progress", "reached", "stalled", "blocked", "unknown"],
                    },
                    "current_location": {"type": "string"},
                    "progress_summary": {"type": "string"},
                    "observations": {"type": "array", "items": observation_schema},
                    "completed_subgoals": {"type": "array", "items": {"type": "string"}},
                    "landmarks": {"type": "array", "items": {"type": "string"}},
                    "searched_regions": {"type": "array", "items": {"type": "string"}},
                    "candidate_targets": {"type": "array", "items": {"type": "string"}},
                    "rejected_hypotheses": {"type": "array", "items": {"type": "string"}},
                },
                "required": [
                    "outcome",
                    "current_location",
                    "progress_summary",
                    "observations",
                    "completed_subgoals",
                    "landmarks",
                    "searched_regions",
                    "candidate_targets",
                    "rejected_hypotheses",
                ],
                "additionalProperties": False,
            },
            "strict": True,
        },
        {
            "type": "function",
            "name": "recall_keyframes",
            "description": (
                "Request stored source images when the compact notebook is insufficient. "
                "Only request keyframe IDs present in the supplied catalog."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "keyframe_ids": {"type": "array", "items": {"type": "string"}},
                    "reason": {"type": "string"},
                },
                "required": ["keyframe_ids", "reason"],
                "additionalProperties": False,
            },
            "strict": True,
        },
        {
            "type": "function",
            "name": "navigate_enactive",
            "description": (
                "Dispatch one bounded natural-language navigation segment to the trained Enactive "
                "low policy. The history profile must be selected from the checkpoint whitelist."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "instruction": {"type": "string"},
                    "task_mode": {"type": "string", "enum": TASK_MODES},
                    "history_profile": {"type": "string", "enum": profile_names},
                    "confidence": {"type": "number"},
                    "reason_code": {"type": "string"},
                },
                "required": [
                    "instruction",
                    "task_mode",
                    "history_profile",
                    "confidence",
                    "reason_code",
                ],
                "additionalProperties": False,
            },
            "strict": True,
        },
        {
            "type": "function",
            "name": "finish_navigation",
            "description": (
                "Request task completion only when visual evidence supports stopping at the "
                "current location. The local runtime will still apply its normal stop gate."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {"type": "string"},
                    "confidence": {"type": "number"},
                    "keyframe_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["reason", "confidence", "keyframe_ids"],
                "additionalProperties": False,
            },
            "strict": True,
        },
    ]


def planner_instructions() -> str:
    return (
        "You are the low-frequency high-level planner for Enactive. The trained Enactive model is the "
        "only motion executor. The request's model_contract states its fixed front-history frame "
        "count, current views, visual-memory mode, and action trajectory contract. You cannot "
        "change any of those values or provide raw frame indices. You may only select a named "
        "history profile supplied in the request.\n\n"
        "Use source-indexed visual evidence and the structured notebook. Do not invent a map, "
        "goal coordinates, completed progress, or objects that are not visible. Treat task_mode "
        "as planner metadata: the low policy receives only your exact natural-language segment "
        "instruction. Prefer route_coverage for normal navigation, recent_context for local "
        "turning/recovery/verification, global_recall for long-horizon landmark recall, and "
        "sparse_replan only when dense client history is explicitly available. The request's "
        "segment_outcome is produced by the local lifecycle and is authoritative for whether and "
        "why the previous segment ended. Your write_notebook outcome is a semantic assessment; "
        "it must not override or contradict the local termination status, reason, or source.\n\n"
        "When useful evidence exists, call write_notebook. If stored text is insufficient, call "
        "recall_keyframes. End each planner turn with exactly one terminal call: navigate_enactive or "
        "finish_navigation. Keep navigation instructions short, executable, and limited to the "
        "next segment. Never request finish because of API uncertainty or missing evidence."
    )


def build_initial_input(
    request_payload: dict[str, Any],
    image_items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = [
        {
            "type": "input_text",
            "text": f"{planner_instructions()}\n\nPlanner request JSON:\n"
            + json.dumps(request_payload, indent=2, ensure_ascii=False),
        }
    ]
    for item in image_items:
        content.append(
            {
                "type": "input_text",
                "text": f"Keyframe {item['id']}: {item.get('label', '')}",
            }
        )
        content.append({"type": "input_image", "image_url": image_data_url(Path(item["path"]))})
    return [{"role": "user", "content": content}]


def build_recall_input(
    *,
    function_outputs: list[dict[str, Any]],
    recalled_items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    items = list(function_outputs)
    if recalled_items:
        content: list[dict[str, Any]] = [
            {
                "type": "input_text",
                "text": "Visual recall results. Use them before choosing the terminal action.",
            }
        ]
        for item in recalled_items:
            content.append(
                {
                    "type": "input_text",
                    "text": f"Recalled keyframe {item['id']}: {item.get('label', '')}",
                }
            )
            content.append(
                {"type": "input_image", "image_url": image_data_url(Path(item["path"]))}
            )
        items.append({"role": "user", "content": content})
    return items
