from __future__ import annotations

import inspect
from types import ModuleType
from typing import Any, Dict, List, Tuple


DEFAULT_GEOMETRY_TOKEN_MARKER = "\n<geometry>\n"
DEFAULT_COGNITIVE_MAP_TOKEN_MARKER = "\n<cognitive_map>\n"

_LAYOUT_FIELDS = {
    "text": {"source", "text"},
    "hist_tokens": set(),
    "geometry_tokens": set(),
    "cognitive_map_tokens": set(),
    "image": {"source"},
    "images": {"source"},
    "video": {"source"},
    "videos": {"source"},
    "labeled_images": {"source", "labels", "text"},
    "current_views": {"source", "text", "min_items", "max_items", "fallback_source"},
}


def _names(value: Any, field: str) -> tuple[str, ...]:
    if (not isinstance(value, (list, tuple)) or not value
            or not all(isinstance(item, str) and item.strip() for item in value)
            or len(set(value)) != len(value)):
        raise ValueError(f"{field} must contain distinct non-empty names")
    return tuple(value)


def normalize_prompt_layout(prompt_mod: ModuleType) -> tuple[dict[str, Any], ...]:
    """Validate owned slot mappings and canonicalize the legacy kind spelling."""
    layout = prompt_mod.USER_CONTENT_LAYOUT
    if not isinstance(layout, (list, tuple)):
        raise TypeError("Prompt recipe USER_CONTENT_LAYOUT must be a list or tuple")
    view_names = getattr(prompt_mod, "CURRENT_VIEW_NAMES", None)
    if view_names is not None:
        view_names = _names(view_names, "CURRENT_VIEW_NAMES")
    slots = []
    for index, item in enumerate(layout):
        field = f"USER_CONTENT_LAYOUT[{index}]"
        if isinstance(item, str):
            item = {"type": item, "optional": True}
        if not isinstance(item, dict):
            raise TypeError(f"{field} must be a mapping or a slot type string")
        slot = dict(item)
        alias = slot.pop("kind", None)
        kind = slot.get("type", alias)
        if alias is not None and alias != kind:
            raise ValueError(f"{field}.type and .kind disagree")
        if not isinstance(kind, str) or kind not in _LAYOUT_FIELDS:
            raise ValueError(f"{field}.type has an unsupported slot type: {kind!r}")
        unknown = set(slot) - (_LAYOUT_FIELDS[kind] | {"type", "optional"})
        if unknown:
            raise ValueError(f"{field} has unknown fields: {', '.join(sorted(map(str, unknown)))}")
        optional = slot.get("optional", False)
        if type(optional) is not bool:
            raise TypeError(f"{field}.optional must be a bool")
        for name in ("source", "fallback_source"):
            if name in slot and (not isinstance(slot[name], str) or not slot[name].strip()):
                raise ValueError(f"{field}.{name} must be a non-empty string")
        template = slot.get("text")
        if template is not None and not isinstance(template, str):
            raise TypeError(f"{field}.text must be a string")
        if kind == "labeled_images":
            slot["labels"] = _names(slot.get("labels"), f"{field}.labels")
        elif kind == "current_views":
            minimum, maximum = slot.get("min_items", 1), slot.get("max_items")
            if type(minimum) is not int or minimum < 1:
                raise ValueError(f"{field}.min_items must be a positive integer")
            if maximum is not None and (type(maximum) is not int or maximum < minimum):
                raise ValueError(f"{field}.max_items must be an integer at least min_items")
            if view_names is not None and max(minimum, maximum or 0) > len(view_names):
                raise ValueError(f"{field} view count exceeds CURRENT_VIEW_NAMES")
        if kind in {"labeled_images", "current_views"} and template:
            try:
                template.format(name="camera")
            except (AttributeError, IndexError, KeyError, ValueError) as exc:
                raise ValueError(f"{field}.text must format with the view name") from exc
        slot.update(type=kind, optional=optional)
        slots.append(slot)
    return tuple(slots)


def resolve_prompt_image_slots(
    prompt_mod: ModuleType, layout: tuple[dict[str, Any], ...],
) -> int | None:
    declared = getattr(prompt_mod, "NUM_UNDERSTANDER_IMAGES", None)
    if declared is not None and (type(declared) is not int or declared < 1):
        raise ValueError("NUM_UNDERSTANDER_IMAGES must be a positive integer")
    count = 0
    for slot in layout:
        kind = slot["type"]
        if kind in {"images", "current_views"} or (
            slot["optional"] and kind in {"image", "labeled_images"}
        ):
            return declared
        if kind == "image":
            count += 1
        elif kind == "labeled_images":
            count += len(slot["labels"])
    if count and declared is not None and count != declared:
        raise ValueError("NUM_UNDERSTANDER_IMAGES disagrees with the fixed image slots in USER_CONTENT_LAYOUT")
    return count or declared


def _call_builder(builder, values: Dict[str, Any]):
    sig = inspect.signature(builder)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return builder(**values)
    return builder(**{k: v for k, v in values.items() if k in params})


def _split_frames(
    frames: List[Any] | None,
    use_video_mode: bool | None,
    *,
    full_video_mode: bool = False,
    current_image_only: bool = False,
) -> Dict[str, Any]:
    frames = list(frames or [])
    if use_video_mode is None:
        use_video_mode = len(frames) >= 3
    if use_video_mode and current_image_only:
        history_video = None
        current_image = frames[-1] if frames else None
        image_frames = []
    elif use_video_mode and full_video_mode:
        history_video = frames
        current_image = None
        image_frames = []
    elif use_video_mode:
        history_video = frames[:-1]
        current_image = frames[-1] if frames else None
        image_frames = []
    else:
        history_video = None
        current_image = None
        image_frames = frames
    return {
        "image_frames": image_frames,
        "images": image_frames,
        "history_video": history_video,
        "video": history_video,
        "videos": [history_video] if history_video is not None else [],
        "current_image": current_image,
    }


def _render_layout(layout, values: Dict[str, Any]) -> List[Dict[str, Any]]:
    content: List[Dict[str, Any]] = []

    def add_text(value):
        if value is not None and str(value) != "":
            content.append({"type": "text", "text": str(value)})

    def add_media(kind, value, optional=False):
        if value is None:
            if optional:
                return
            raise ValueError(f"USER_CONTENT_LAYOUT requested {kind} source that is not available")
        content.append({"type": kind, kind: value})

    for item in layout:
        kind = item["type"]
        source = item.get("source", kind)
        optional = item["optional"]
        template = item.get("text")

        if kind == "text":
            if template is not None:
                try:
                    add_text(str(template).format(**values))
                except Exception:
                    add_text(template)
            else:
                add_text(values.get(source, ""))
        elif kind == "hist_tokens":
            add_text(values.get("hist_tokens", ""))
        elif kind == "geometry_tokens":
            enabled = bool(values.get("geometry_tokens_enabled", False))
            if not enabled:
                if optional:
                    continue
                raise ValueError("USER_CONTENT_LAYOUT requested geometry_tokens but geometry memory is disabled")
            add_text(values.get("geometry_token_marker") or DEFAULT_GEOMETRY_TOKEN_MARKER)
        elif kind == "cognitive_map_tokens":
            enabled = bool(values.get("cognitive_map_tokens_enabled", False))
            if not enabled:
                if optional:
                    continue
                raise ValueError("USER_CONTENT_LAYOUT requested cognitive_map_tokens but cognitive_map is disabled")
            add_text(values.get("cognitive_map_token_marker") or DEFAULT_COGNITIVE_MAP_TOKEN_MARKER)
        elif kind in ("image", "video"):
            add_media(kind, values.get(source), optional=optional)
        elif kind in ("images", "videos"):
            media_kind = kind[:-1]
            items = values.get(source) or []
            if not items and not optional:
                raise ValueError(f"USER_CONTENT_LAYOUT requested {kind} but none are available")
            for value in items:
                add_media(media_kind, value, optional=optional)
        elif kind == "labeled_images":
            images = list(values.get(source) or [])
            labels = item["labels"]
            if len(images) != len(labels):
                if optional and not images:
                    continue
                raise ValueError(
                    "USER_CONTENT_LAYOUT labeled_images requires one label per image: "
                    f"images={len(images)} labels={len(labels)}"
                )
            label_template = template or "{name}:"
            for name, value in zip(labels, images, strict=True):
                label = str(label_template).format(name=str(name))
                if content and content[-1].get("type") == "text":
                    content[-1]["text"] = str(content[-1].get("text", "")) + label
                else:
                    add_text(label)
                add_media("image", value, optional=False)
        elif kind == "current_views":
            current_views = values.get(source) or values.get("current_views") or []
            min_items = item.get("min_items", 1)
            max_items = item.get("max_items")
            if len(current_views) < min_items:
                fallback_source = item.get("fallback_source")
                fallback = values.get(fallback_source) if fallback_source else None
                if fallback is not None:
                    add_media("image", fallback, optional=False)
                    continue
                if optional:
                    continue
                raise ValueError("USER_CONTENT_LAYOUT requested current_views but none are available")
            label_template = template or "Current {name} view:"
            selected_views = current_views[:max_items]
            for view in selected_views:
                name = str(view.get("name", "camera"))
                add_text(str(label_template).format(name=name))
                add_media("image", view.get("image"), optional=optional)
        else:
            raise ValueError(f"Unsupported USER_CONTENT_LAYOUT type: {kind!r}")

    return content


def _media_from_content(content: List[Dict[str, Any]]) -> Tuple[List[Any], List[Any]]:
    images = [item["image"] for item in content if item.get("type") == "image"]
    videos = [item["video"] for item in content if item.get("type") == "video"]
    return images, videos


def format_prompt_text(
    prompt_mod,
    instruction: str,
    *,
    num_frames: int | None = None,
    summary_context: str = "",
    sub_mode: int | None = None,
    inference: bool = False,
    **values,
) -> Tuple[str, str | None]:
    """Apply the single prompt formatter contract."""
    formatter = getattr(prompt_mod, "format_user_text", None)
    if not callable(formatter):
        raise TypeError("Prompt recipe must define format_user_text(instruction, **context)")
    formatted = _call_builder(
        formatter,
        {
            "instruction": instruction,
            "num_frames": num_frames,
            "summary_context": summary_context,
            "sub_mode": sub_mode,
            "inference": inference,
            **values,
        },
    )
    prompt_serialization = str(prompt_mod.PROMPT_SERIALIZATION).strip().lower()
    system_text = prompt_mod.SYSTEM_PROMPT if prompt_serialization == "chat_template" else None
    return str(formatted), system_text or None


def build_prompt_content(
    prompt_mod,
    *,
    user_text: str,
    frames: List[Any] | None = None,
    use_video_mode: bool | None = None,
    full_video_mode: bool = False,
    current_image_only: bool = False,
    layout: tuple[dict[str, Any], ...] | None = None,
    **values,
) -> Tuple[List[Dict[str, Any]], List[Any], List[Any]]:
    """Build Qwen user content plus processor media lists from a prompt config.

    The returned media lists are derived from the final content, so changing the
    prompt layout automatically changes the processor image/video inputs too.
    """
    merged = {
        "user_text": user_text,
        "geometry_token_marker": getattr(prompt_mod, "GEOMETRY_TOKEN_MARKER", DEFAULT_GEOMETRY_TOKEN_MARKER),
        "cognitive_map_token_marker": getattr(prompt_mod, "COGNITIVE_MAP_TOKEN_MARKER", DEFAULT_COGNITIVE_MAP_TOKEN_MARKER),
        **_split_frames(
            frames,
            use_video_mode,
            full_video_mode=full_video_mode,
            current_image_only=current_image_only,
        ),
        **values,
    }
    current_view_images = merged.get("current_view_images")
    if current_view_images is not None:
        current_view_names = merged.get("current_view_names") or getattr(prompt_mod, "CURRENT_VIEW_NAMES", ())
        current_views = []
        for idx, image in enumerate(list(current_view_images)):
            name = str(current_view_names[idx]) if idx < len(current_view_names) else f"view_{idx}"
            current_views.append({"name": name, "image": image})
        merged["current_views"] = current_views

    content = _render_layout(normalize_prompt_layout(prompt_mod) if layout is None else layout, merged)

    images, videos = _media_from_content(content)
    return content, images, videos


def build_prompt_turn(
    prompt_mod,
    *,
    instruction: str,
    frames: List[Any] | None = None,
    summary_context: str = "",
    hist_tokens: str = "",
    sub_mode: int | None = None,
    inference: bool = False,
    use_video_mode: bool | None = None,
    full_video_mode: bool = False,
    current_image_only: bool = False,
    layout: tuple[dict[str, Any], ...] | None = None,
    **values,
) -> Tuple[List[Dict[str, Any]], List[Any], List[Any], List[Dict[str, Any]]]:
    """Build one Qwen conversation turn and processor media lists.

    Returns ``conversation_prefix, processor_images, processor_videos, user_content``.
    Callers append an assistant turn when teacher forcing is needed.
    """
    user_text, system_text = format_prompt_text(
        prompt_mod,
        instruction,
        num_frames=len(frames or []),
        summary_context=summary_context,
        sub_mode=sub_mode,
        inference=inference,
        **values,
    )

    content, images, videos = build_prompt_content(
        prompt_mod,
        user_text=user_text,
        frames=frames,
        use_video_mode=use_video_mode,
        full_video_mode=full_video_mode,
        current_image_only=current_image_only,
        layout=layout,
        instruction=instruction,
        formatted_prompt=user_text,
        system_prompt=system_text or getattr(prompt_mod, "SYSTEM_PROMPT", ""),
        summary_context=summary_context,
        hist_tokens=hist_tokens,
        sub_mode=sub_mode,
        **values,
    )

    conv = []
    if system_text:
        conv.append({
            "role": "system",
            "content": [{"type": "text", "text": system_text}],
        })
    conv.append({"role": "user", "content": content})
    return conv, images, videos, content
