"""Helpers for understander current multi-view image configuration."""

from __future__ import annotations

from typing import Any


DEFAULT_CURRENT_VIEW_KEYS: dict[str, str] = {
    "front": "video.front",
    "left": "video.left",
    "right": "video.right",
    "rear": "video.rear",
}

DEFAULT_CURRENT_VIEW_ORDER: tuple[str, ...] = ("front", "left", "right", "rear")
VALID_MISSING_VIEW_STRATEGIES = {"front", "zero", "error", "omit"}
_ALLOWED_CONFIG_FIELDS = frozenset(
    {
        "enabled",
        "missing_view_strategy",
        "view_keys",
        "view_order",
    }
)


def normalize_understander_multiview_config(value: Any) -> dict[str, Any]:
    """Normalize the optional understander current multi-view config.

    Disabled configs always return ``{"enabled": False}``. Enabled configs
    define a fixed view order. ``missing_view_strategy="omit"`` lets mixed
    datasets fall back to the single-front-image prompt on samples that lack
    side/rear cameras.
    """

    if value is None or value is False:
        return {"enabled": False}
    if value is True:
        raw: dict[str, Any] = {}
    elif isinstance(value, dict):
        raw = dict(value)
    else:
        raise TypeError(f"understander_multiview must be a bool or mapping, got {type(value).__name__}")

    if "fallback" in raw:
        raise ValueError("understander_multiview.fallback is retired. Use missing_view_strategy.")
    if "require_all_views" in raw:
        raise ValueError(
            "understander_multiview.require_all_views is retired. "
            "Set missing_view_strategy to 'error' for true or remove require_all_views for false."
        )
    unknown = sorted(set(raw) - _ALLOWED_CONFIG_FIELDS)
    if unknown:
        raise ValueError(
            "understander_multiview contains unsupported field(s): "
            f"{unknown}"
        )
    if "enabled" in raw and not isinstance(raw["enabled"], bool):
        raise TypeError("understander_multiview.enabled must be a boolean")

    enabled = bool(raw.get("enabled", True))
    if not enabled:
        return {"enabled": False}

    view_keys_raw = raw.get("view_keys", DEFAULT_CURRENT_VIEW_KEYS)
    if isinstance(view_keys_raw, dict):
        if any(not isinstance(k, str) or not k.strip() for k in view_keys_raw):
            raise TypeError("understander_multiview.view_keys names must be non-empty strings")
        if any(not isinstance(v, str) or not v.strip() for v in view_keys_raw.values()):
            raise TypeError("understander_multiview.view_keys values must be non-empty strings")
        view_keys = {k: v for k, v in view_keys_raw.items()}
    elif isinstance(view_keys_raw, (list, tuple)):
        if any(not isinstance(v, str) or not v.strip() for v in view_keys_raw):
            raise TypeError("understander_multiview.view_keys values must be non-empty strings")
        values = list(view_keys_raw)
        if len(values) == 3:
            view_keys = {"front": DEFAULT_CURRENT_VIEW_KEYS["front"]}
            for name, key in zip(("left", "right", "rear"), values, strict=True):
                view_keys[name] = key
        elif len(values) == 4:
            view_keys = dict(zip(DEFAULT_CURRENT_VIEW_ORDER, values, strict=True))
        else:
            raise ValueError(
                "understander_multiview.view_keys list must contain 3 side views or 4 named views"
            )
    else:
        raise TypeError("understander_multiview.view_keys must be a mapping or list")

    for name, key in DEFAULT_CURRENT_VIEW_KEYS.items():
        view_keys.setdefault(name, key)

    order_raw = raw.get("view_order", DEFAULT_CURRENT_VIEW_ORDER)
    if isinstance(order_raw, (str, bytes, bytearray)) or not isinstance(order_raw, (list, tuple)):
        raise TypeError("understander_multiview.view_order must be a list or tuple")
    if any(not isinstance(name, str) or not name.strip() for name in order_raw):
        raise TypeError("understander_multiview.view_order names must be non-empty strings")
    view_order = tuple(order_raw)
    if not view_order:
        raise ValueError("understander_multiview.view_order must not be empty")
    if len(set(view_order)) != len(view_order):
        raise ValueError("understander_multiview.view_order must not contain duplicates")
    if "front" not in view_order:
        view_order = ("front", *view_order)
    unknown_views = sorted(set(view_order) - set(view_keys))
    if unknown_views:
        raise ValueError(
            "understander_multiview.view_order references unknown view name(s): "
            f"{unknown_views}"
        )

    missing = str(raw.get("missing_view_strategy", "omit")).strip().lower()
    if missing not in VALID_MISSING_VIEW_STRATEGIES:
        raise ValueError(
            "understander_multiview.missing_view_strategy must be one of "
            f"{sorted(VALID_MISSING_VIEW_STRATEGIES)}, got {missing!r}"
        )

    return {
        "enabled": True,
        "view_keys": view_keys,
        "view_order": view_order,
        "missing_view_strategy": missing,
    }


def understander_multiview_metadata(value: Any) -> dict[str, Any]:
    cfg = normalize_understander_multiview_config(value)
    return {"understander_multiview": cfg}


def understander_current_view_field_name(view_name: str) -> str:
    return f"understander_current_view_{str(view_name)}"


def understander_current_view_extract_kwargs(cfg: dict[str, Any]) -> dict[str, Any]:
    """Multiview kwargs for ``ExtractUnderstanderImagesTransform`` from a normalized cfg.

    ``cfg`` is the output of :func:`normalize_understander_multiview_config`. Keeps the
    gr00t data configs identical so they cannot drift. When disabled,
    ``current_view_order`` is empty, so no current-view images are extracted and
    the other fields are unused.
    """

    enabled = bool(cfg.get("enabled", False))
    return {
        "current_view_keys": dict(cfg.get("view_keys") or {}),
        "current_view_order": list(cfg.get("view_order", ())) if enabled else [],
        "missing_view_strategy": str(cfg.get("missing_view_strategy", "omit")),
    }


def understander_primary_view_source(cfg: dict[str, Any] | None, *, default: str = "video.front") -> str:
    """Resolve the raw source for logical ``front`` across current/history readers."""
    normalized = normalize_understander_multiview_config(cfg)
    if not normalized.get("enabled", False):
        return default
    return str((normalized.get("view_keys") or {}).get("front") or default)


def available_multiview_load_keys(
    cfg: dict[str, Any],
    *,
    available_video_keys: set[str] | None = None,
    default_keys: list[str] | tuple[str, ...] = ("video.ego_view",),
) -> list[str]:
    """Return video keys that should be loaded for a gr00t-style data config."""

    if not cfg.get("enabled", False):
        return list(default_keys)

    view_keys: dict[str, str] = dict(cfg.get("view_keys") or DEFAULT_CURRENT_VIEW_KEYS)
    ordered = [view_keys[name] for name in cfg.get("view_order", DEFAULT_CURRENT_VIEW_ORDER)]
    if available_video_keys is not None:
        ordered = [key for key in ordered if key in available_video_keys]
        front_key = view_keys.get("front")
        if front_key not in available_video_keys:
            fallback_front = next((key for key in default_keys if key in available_video_keys), None)
            if fallback_front is not None:
                ordered = [fallback_front] + [key for key in ordered if key != fallback_front]
    if not ordered:
        ordered = list(default_keys)
    if "front" in view_keys:
        front = view_keys["front"]
        if available_video_keys is None or front in available_video_keys:
            ordered = [front] + [key for key in ordered if key != front]
    return list(dict.fromkeys(ordered))
