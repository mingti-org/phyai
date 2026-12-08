"""Backend-neutral status posting helpers for optional runtime observers."""

from __future__ import annotations

import json
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

_NO_PROXY_OPENER = build_opener(ProxyHandler({}))


def post_json_status(
    url: str,
    payload: dict,
    *,
    timeout: float = 2.0,
) -> dict:
    """POST a JSON status payload to a fully configured endpoint URL."""
    request = Request(
        str(url).strip(),
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with _NO_PROXY_OPENER.open(request, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as exc:
        raise RuntimeError(
            f"status endpoint {url} returned HTTP {exc.code}: "
            f"{exc.read().decode(errors='replace')}"
        ) from exc
