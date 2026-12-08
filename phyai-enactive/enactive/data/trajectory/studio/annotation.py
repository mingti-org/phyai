"""Source-neutral editable annotation contract for Trajectory Studio."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import re
from typing import Any

from .contract import EpisodeView


ANNOTATION_SCHEMA_VERSION = 1
ANNOTATION_KINDS = frozenset({"event", "text", "bool", "number", "vec3", "point", "bbox", "mask"})
OUTCOME_STATUSES = frozenset({"success", "execution_failure", "skipped", "not_applicable"})
FAILURE_MODES = frozenset(
    {
        "position_deviation",
        "orientation_deviation",
        "grasping_error",
        "wrong_target_object",
        "timing_error",
        "step_omission",
    }
)
_COLOR = re.compile(r"^#[0-9a-fA-F]{6}$")
_PALETTE = ("#247d70", "#d46b45", "#4f7fc4", "#b65e86", "#8a6bb8", "#7a913d", "#ba8a24", "#4f929f")


class AnnotationValidationError(ValueError):
    """Raised when an annotation document violates the Studio contract."""


def default_annotation_document(
    source_id: str,
    episode_index: int,
    episode: EpisodeView,
) -> dict[str, Any]:
    """Build the initial non-destructive annotation overlay for one episode."""
    end_frame = max(0, int(episode.frame_count) - 1)
    return {
        "schema_version": ANNOTATION_SCHEMA_VERSION,
        "revision": 0,
        "source": {
            "id": str(source_id),
            "episode_index": int(episode_index),
            "episode_id": str(episode.episode_id),
            "frame_count": int(episode.frame_count),
        },
        "task": str(episode.instruction or ""),
        "ordering": "sequential",
        "crop": {"start_frame": 0, "end_frame": end_frame},
        "subtasks": [],
        "segments": [],
        "tags": {},
        "notes": [],
        "boxes": [],
        "annotations": [],
        "subtask_records": {},
        "segment_outcomes": {},
        "provenance": {"source": "human", "annotator": "", "model": ""},
        "updated_at": None,
    }


def normalize_annotation_document(
    value: dict[str, Any],
    *,
    source_id: str,
    episode_index: int,
    episode: EpisodeView,
    read_legacy_version: bool = False,
) -> dict[str, Any]:
    """Validate and normalize an annotation overlay against its source episode."""
    if not isinstance(value, dict):
        raise AnnotationValidationError("Annotation document must be a JSON object")
    document = deepcopy(value)
    version = document.get("schema_version")
    if read_legacy_version:
        try:
            version = int(version)
        except (TypeError, ValueError, OverflowError):
            pass
    if type(version) is not int or version != ANNOTATION_SCHEMA_VERSION:
        raise AnnotationValidationError(
            f"Unsupported annotation schema_version {document.get('schema_version')!r}; "
            f"expected {ANNOTATION_SCHEMA_VERSION}"
        )
    document["schema_version"] = version
    source = _mapping(document.get("source"), "source")
    expected_source = {
        "id": str(source_id),
        "episode_index": int(episode_index),
        "episode_id": str(episode.episode_id),
        "frame_count": int(episode.frame_count),
    }
    if source != expected_source:
        raise AnnotationValidationError(
            "Annotation source identity does not match the loaded episode"
        )
    document["source"] = expected_source
    document["revision"] = validate_annotation_revision(document.get("revision", 0))
    document["task"] = _text(document.get("task", ""), "task", maximum=20_000)
    ordering = _text(document.get("ordering", "sequential"), "ordering", maximum=32)
    if ordering not in {"sequential", "permutable"}:
        raise AnnotationValidationError("ordering must be sequential or permutable")
    document["ordering"] = ordering

    last_frame = max(0, episode.frame_count - 1)
    crop = _mapping(document.get("crop"), "crop")
    crop_start = _frame(crop.get("start_frame"), "crop.start_frame", last_frame)
    crop_end = _frame(crop.get("end_frame"), "crop.end_frame", last_frame)
    if crop_start > crop_end:
        raise AnnotationValidationError("crop.start_frame must not exceed crop.end_frame")
    document["crop"] = {"start_frame": crop_start, "end_frame": crop_end}

    subtasks = _list(document.get("subtasks", []), "subtasks")
    normalized_subtasks = []
    subtask_ids: set[str] = set()
    for index, item in enumerate(subtasks):
        item = _mapping(item, f"subtasks[{index}]")
        item_id = _identifier(item.get("id"), f"subtasks[{index}].id")
        if item_id in subtask_ids:
            raise AnnotationValidationError(f"Duplicate subtask id {item_id!r}")
        subtask_ids.add(item_id)
        normalized_subtasks.append(
            {
                "id": item_id,
                "label": _text(item.get("label", ""), f"subtasks[{index}].label", maximum=2_000),
                "color": _color(item.get("color"), index),
            }
        )
    document["subtasks"] = normalized_subtasks

    segments = _list(document.get("segments", []), "segments")
    normalized_segments = []
    segment_ids: set[str] = set()
    for index, item in enumerate(segments):
        item = _mapping(item, f"segments[{index}]")
        item_id = _identifier(item.get("id"), f"segments[{index}].id")
        track_id = _identifier(item.get("track_id"), f"segments[{index}].track_id")
        if item_id in segment_ids:
            raise AnnotationValidationError(f"Duplicate segment id {item_id!r}")
        if track_id not in subtask_ids:
            raise AnnotationValidationError(f"Segment {item_id!r} refers to unknown subtask {track_id!r}")
        segment_ids.add(item_id)
        start = _frame(item.get("start_frame"), f"segments[{index}].start_frame", last_frame)
        end = _frame(item.get("end_frame"), f"segments[{index}].end_frame", last_frame)
        if start > end:
            raise AnnotationValidationError(f"Segment {item_id!r} starts after it ends")
        if start < crop_start or end > crop_end:
            raise AnnotationValidationError(
                f"Segment {item_id!r} must stay inside crop [{crop_start}, {crop_end}]"
            )
        normalized_segments.append(
            {
                "id": item_id,
                "track_id": track_id,
                "start_frame": start,
                "end_frame": end,
                "label": _text(item.get("label", ""), f"segments[{index}].label", maximum=2_000),
                "tags": _json_mapping(item.get("tags", {}), f"segments[{index}].tags"),
            }
        )
    ordered_segments = sorted(
        normalized_segments,
        key=lambda item: (item["start_frame"], item["end_frame"], item["id"]),
    )
    for previous, current in zip(ordered_segments, ordered_segments[1:], strict=False):
        if current["start_frame"] <= previous["end_frame"]:
            raise AnnotationValidationError(
                f"Segments {previous['id']!r} and {current['id']!r} overlap"
            )
    document["segments"] = normalized_segments
    document["tags"] = _json_mapping(document.get("tags", {}), "tags")
    document["subtask_records"] = _normalize_outcome_records(
        document.get("subtask_records", {}),
        name="subtask_records",
        valid_ids=subtask_ids,
        allowed_statuses=OUTCOME_STATUSES,
    )
    document["segment_outcomes"] = _normalize_outcome_records(
        document.get("segment_outcomes", {}),
        name="segment_outcomes",
        valid_ids=segment_ids,
        allowed_statuses=frozenset({"success", "execution_failure"}),
    )

    document["notes"] = _normalize_frame_records(
        document.get("notes", []),
        name="notes",
        last_frame=last_frame,
        payload=lambda item, path: {"text": _text(item.get("text", ""), f"{path}.text", maximum=20_000)},
    )
    camera_ids = {camera.id for camera in episode.cameras}
    document["boxes"] = _normalize_frame_records(
        document.get("boxes", []),
        name="boxes",
        last_frame=last_frame,
        payload=lambda item, path: _normalize_box(item, path, camera_ids),
    )
    document["annotations"] = _normalize_annotations(
        document.get("annotations", []), last_frame=last_frame, camera_ids=camera_ids
    )

    provenance = _mapping(document.get("provenance", {}), "provenance")
    source_kind = _text(provenance.get("source", "human"), "provenance.source", maximum=32)
    if source_kind not in {"human", "vlm", "imported"}:
        raise AnnotationValidationError("provenance.source must be human, vlm, or imported")
    document["provenance"] = {
        "source": source_kind,
        "annotator": _text(provenance.get("annotator", ""), "provenance.annotator", maximum=256),
        "model": _text(provenance.get("model", ""), "provenance.model", maximum=512),
    }
    updated_at = document.get("updated_at")
    document["updated_at"] = None if updated_at is None else _text(updated_at, "updated_at", maximum=128)
    return document


def stamp_updated(document: dict[str, Any]) -> dict[str, Any]:
    updated = deepcopy(document)
    updated["updated_at"] = datetime.now(timezone.utc).isoformat()
    return updated


def _normalize_frame_records(value: Any, *, name: str, last_frame: int, payload) -> list[dict[str, Any]]:
    items = _list(value, name)
    normalized = []
    ids: set[str] = set()
    for index, raw in enumerate(items):
        path = f"{name}[{index}]"
        item = _mapping(raw, path)
        item_id = _identifier(item.get("id"), f"{path}.id")
        if item_id in ids:
            raise AnnotationValidationError(f"Duplicate {name} id {item_id!r}")
        ids.add(item_id)
        normalized.append(
            {
                "id": item_id,
                "frame": _frame(item.get("frame"), f"{path}.frame", last_frame),
                **payload(item, path),
            }
        )
    return normalized


def _normalize_box(item: dict[str, Any], path: str, camera_ids: set[str]) -> dict[str, Any]:
    camera_id = _identifier(item.get("camera_id"), f"{path}.camera_id")
    if camera_id not in camera_ids:
        raise AnnotationValidationError(f"{path}.camera_id refers to an unknown camera")
    box = {
        key: _number(item.get(key), f"{path}.{key}", minimum=0.0, maximum=1.0)
        for key in ("x", "y", "width", "height")
    }
    if box["x"] + box["width"] > 1.000001 or box["y"] + box["height"] > 1.000001:
        raise AnnotationValidationError(f"{path} extends beyond normalized image bounds")
    return {
        "camera_id": camera_id,
        **box,
        "label": _text(item.get("label", ""), f"{path}.label", maximum=2_000),
        "color": _color(item.get("color"), 0),
    }


def _normalize_annotations(value: Any, *, last_frame: int, camera_ids: set[str]) -> list[dict[str, Any]]:
    items = _list(value, "annotations")
    normalized = []
    ids: set[str] = set()
    for index, raw in enumerate(items):
        path = f"annotations[{index}]"
        item = _mapping(raw, path)
        item_id = _identifier(item.get("id"), f"{path}.id")
        if item_id in ids:
            raise AnnotationValidationError(f"Duplicate annotation id {item_id!r}")
        ids.add(item_id)
        kind = _text(item.get("kind", "event"), f"{path}.kind", maximum=32)
        if kind not in ANNOTATION_KINDS:
            raise AnnotationValidationError(f"Unsupported annotation kind {kind!r}")
        frame = _frame(item.get("frame"), f"{path}.frame", last_frame)
        end_frame = _frame(item.get("end_frame", frame), f"{path}.end_frame", last_frame)
        if frame > end_frame:
            raise AnnotationValidationError(f"{path}.frame must not exceed end_frame")
        camera_id = item.get("camera_id")
        if camera_id is not None and camera_id not in camera_ids:
            raise AnnotationValidationError(f"{path}.camera_id refers to an unknown camera")
        normalized.append(
            {
                "id": item_id,
                "kind": kind,
                "frame": frame,
                "end_frame": end_frame,
                "camera_id": camera_id,
                "label": _text(item.get("label", ""), f"{path}.label", maximum=2_000),
                "value": deepcopy(item.get("value")),
                "source": _text(item.get("source", "human"), f"{path}.source", maximum=64),
            }
        )
    return normalized


def _normalize_outcome_records(
    value: Any,
    *,
    name: str,
    valid_ids: set[str],
    allowed_statuses: frozenset[str],
) -> dict[str, dict[str, Any]]:
    records = _mapping(value, name)
    normalized = {}
    for raw_id, raw_record in records.items():
        item_id = _identifier(raw_id, f"{name} key")
        if item_id not in valid_ids:
            raise AnnotationValidationError(f"{name} refers to unknown id {item_id!r}")
        path = f"{name}.{item_id}"
        record = _mapping(raw_record, path)
        raw_status = record.get("status")
        status = None if raw_status is None else _text(raw_status, f"{path}.status", maximum=32)
        if status is not None and status not in allowed_statuses:
            raise AnnotationValidationError(
                f"{path}.status must be one of {sorted(allowed_statuses)}"
            )
        raw_modes = record.get("failure_modes")
        if raw_modes is None and record.get("failure_mode") is not None:
            raw_modes = [record["failure_mode"]]
        modes = []
        for index, raw_mode in enumerate(_list(raw_modes or [], f"{path}.failure_modes")):
            mode = _text(raw_mode, f"{path}.failure_modes[{index}]", maximum=64)
            if mode not in FAILURE_MODES:
                raise AnnotationValidationError(f"Unsupported failure mode {mode!r}")
            if mode not in modes:
                modes.append(mode)
        goal_met_elsewhere = record.get("goal_met_elsewhere")
        if goal_met_elsewhere is not None and not isinstance(goal_met_elsewhere, bool):
            raise AnnotationValidationError(f"{path}.goal_met_elsewhere must be boolean or null")
        confidence = record.get("confidence")
        if confidence is not None:
            confidence = _text(confidence, f"{path}.confidence", maximum=16)
            if confidence not in {"low", "medium", "high"}:
                raise AnnotationValidationError(f"{path}.confidence must be low, medium, or high")
        source = _text(record.get("source", "human"), f"{path}.source", maximum=32)
        if source not in {"human", "vlm", "imported"}:
            raise AnnotationValidationError(f"{path}.source must be human, vlm, or imported")
        normalized[item_id] = {
            "status": status,
            "failure_modes": modes,
            "goal_met_elsewhere": goal_met_elsewhere,
            "predicate": _optional_text(record.get("predicate"), f"{path}.predicate", maximum=2_000),
            "lesson": _optional_text(record.get("lesson"), f"{path}.lesson", maximum=20_000),
            "confidence": confidence,
            "source": source,
        }
    return normalized


def _mapping(value: Any, path: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise AnnotationValidationError(f"{path} must be an object")
    return value


def _json_mapping(value: Any, path: str) -> dict[str, Any]:
    return deepcopy(_mapping(value, path))


def _list(value: Any, path: str) -> list[Any]:
    if not isinstance(value, list):
        raise AnnotationValidationError(f"{path} must be an array")
    return value


def _text(value: Any, path: str, *, maximum: int) -> str:
    if not isinstance(value, str):
        raise AnnotationValidationError(f"{path} must be a string")
    if len(value) > maximum:
        raise AnnotationValidationError(f"{path} exceeds {maximum} characters")
    return value


def _optional_text(value: Any, path: str, *, maximum: int) -> str | None:
    if value is None:
        return None
    return _text(value, path, maximum=maximum)


def _identifier(value: Any, path: str) -> str:
    text = _text(value, path, maximum=256).strip()
    if not text or not re.fullmatch(r"[A-Za-z0-9._:-]+", text):
        raise AnnotationValidationError(f"{path} must be a non-empty stable identifier")
    return text


def _integer(value: Any, path: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise AnnotationValidationError(f"{path} must be an integer")
    if value < minimum:
        raise AnnotationValidationError(f"{path} must be at least {minimum}")
    return value


def validate_annotation_revision(value: Any) -> int:
    return _integer(value, "revision", minimum=0)


def _frame(value: Any, path: str, last_frame: int) -> int:
    frame = _integer(value, path, minimum=0)
    if frame > last_frame:
        raise AnnotationValidationError(f"{path} exceeds final frame {last_frame}")
    return frame


def _number(value: Any, path: str, *, minimum: float, maximum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AnnotationValidationError(f"{path} must be numeric")
    number = float(value)
    if not minimum <= number <= maximum:
        raise AnnotationValidationError(f"{path} must be between {minimum} and {maximum}")
    return number


def _color(value: Any, index: int) -> str:
    if value is None or value == "":
        return _PALETTE[index % len(_PALETTE)]
    if not isinstance(value, str) or _COLOR.fullmatch(value) is None:
        raise AnnotationValidationError("Colors must use #RRGGBB")
    return value.lower()


__all__ = [
    "ANNOTATION_KINDS",
    "ANNOTATION_SCHEMA_VERSION",
    "FAILURE_MODES",
    "OUTCOME_STATUSES",
    "AnnotationValidationError",
    "default_annotation_document",
    "normalize_annotation_document",
    "stamp_updated",
    "validate_annotation_revision",
]
