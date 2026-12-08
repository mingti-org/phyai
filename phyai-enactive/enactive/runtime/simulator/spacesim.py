"""Authenticated SpaceSim environment RPC; policy inference stays in the shared client."""
from __future__ import annotations

from http.client import HTTPException
from http.cookiejar import CookieJar
import json
import os
import re
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, HTTPCookieProcessor, Request, build_opener

from .manipulation import ManipulationSimulatorClient, build_profile_client


SPACESIM_MAX_CHUNK_STEPS = 100
SPACESIM_MAX_EPISODE_STEPS = 100_000


class SpaceSimProtocolError(ValueError):
    """The platform returned an invalid or unpaired environment snapshot."""


class SpaceSimTransportError(RuntimeError):
    """An environment request failed; a mutating request is never replayed."""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Do not forward login credentials or replay a mutation at another URL.
        return None


class SpaceSimSessionClient:
    """One in-memory cookie jar and exclusive remote session, with no retries."""

    def __init__(
        self, *, base_url: str, username_env: str = "SPACESIM_USERNAME",
        password_env: str = "SPACESIM_PASSWORD", timeout_s: float = 120.0,
        finalization_timeout_s: float = 720.0,
    ) -> None:
        url = urlsplit(base_url)
        if (url.scheme not in {"http", "https"} or not url.hostname
                or url.username is not None or url.password is not None or url.query or url.fragment):
            raise ValueError("SpaceSim base_url must be an HTTP(S) URL without credentials, query, or fragment")
        if not 0 < timeout_s < float("inf"):
            raise ValueError("SpaceSim timeout_s must be finite and positive")
        for name in (username_env, password_env):
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                raise ValueError("SpaceSim credential settings must name environment variables")
        self.base_url = base_url.rstrip("/")
        self._origin = url._replace(path="").geturl()
        self.username_env = username_env
        self.password_env = password_env
        self.timeout_s = float(timeout_s)
        if not 0 < finalization_timeout_s < float("inf"):
            raise ValueError("SpaceSim finalization_timeout_s must be finite and positive")
        self.finalization_timeout_s = float(finalization_timeout_s)
        self.session_id: str | None = None
        self._cookies = CookieJar()
        self._opener = build_opener(HTTPCookieProcessor(self._cookies), _NoRedirect())
        self._authenticated = False
        self._closed = False

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None,
                 *, timeout_s: float | None = None) -> dict[str, Any]:
        data = None if payload is None else json.dumps(payload, allow_nan=False).encode("utf-8")
        request = Request(self.base_url + path, data=data, method=method,
                          headers={"Content-Type": "application/json", "Accept": "application/json",
                                   "Origin": self._origin})
        try:
            with self._opener.open(request, timeout=self.timeout_s if timeout_s is None else timeout_s) as response:
                body = response.read(32 * 1024 * 1024 + 1)
        except HTTPError as exc:
            status = exc.code
            exc.close()
            if status == 409 and method == "POST" and (
                path == "/api/policy/sessions" or path.endswith("/reset")
            ):
                raise SpaceSimTransportError(
                    "SpaceSim session acquisition or reset failed (HTTP 409); no retry. "
                    "Check scene readiness and ownership in SpaceSim, stop competing recording or scripted control, "
                    "and confirm motion tracking with default joint PD is active."
                ) from None
            # Neither the error body nor the request (which may contain credentials) is logged.
            raise SpaceSimTransportError(f"SpaceSim {method} request failed (HTTP {status}); no retry") from None
        except (URLError, TimeoutError, OSError, HTTPException):
            raise SpaceSimTransportError(f"SpaceSim {method} request failed or timed out; outcome uncertain, no retry") from None
        if len(body) > 32 * 1024 * 1024:
            raise SpaceSimProtocolError("SpaceSim response exceeds 32 MiB")
        if method == "DELETE" and not body:
            return {}
        try:
            result = json.loads(body)
        except (ValueError, UnicodeError):
            raise SpaceSimProtocolError("SpaceSim response must be a JSON object") from None
        if not isinstance(result, dict):
            raise SpaceSimProtocolError("SpaceSim response must be a JSON object")
        return result

    def _ensure_open(self) -> None:
        if self._closed:
            raise SpaceSimTransportError("SpaceSim session client is closed")

    def _login(self) -> None:
        self._ensure_open()
        if self._authenticated:
            return
        username, password = os.environ.get(self.username_env), os.environ.get(self.password_env)
        if not username or not password:
            raise ValueError("SpaceSim credential environment variables must both be set")
        self._request("POST", "/api/auth/login", {"username": username, "password": password})
        if not list(self._cookies):
            raise SpaceSimProtocolError("SpaceSim login did not set a session cookie")
        self._authenticated = True

    def create(self, payload: dict[str, Any]) -> dict[str, Any]:
        self._login()
        if self.session_id is not None:
            raise SpaceSimProtocolError("SpaceSim already owns a remote session")
        response = self._request("POST", "/api/policy/sessions", payload)
        session_id = response.get("session_id")
        if not isinstance(session_id, str) or not session_id.strip():
            raise SpaceSimProtocolError("SpaceSim response requires a non-empty session_id")
        # Retain ownership before validating the rest, so malformed snapshots can be released.
        self.session_id = session_id
        return response

    def _session_path(self) -> str:
        if self.session_id is None:
            raise SpaceSimProtocolError("SpaceSim session has not been created")
        return "/api/policy/sessions/" + quote(self.session_id, safe="")

    def reset(self) -> dict[str, Any]:
        self._ensure_open()
        return self._request("POST", self._session_path() + "/reset", {},
                             timeout_s=self.finalization_timeout_s + self.timeout_s)

    def step(self, payload: dict[str, Any]) -> dict[str, Any]:
        self._ensure_open()
        return self._request("POST", self._session_path() + "/step", payload)

    def close(self) -> None:
        """Release control; retain cookies on failure so a later close can retry DELETE."""
        self._closed = True
        if self.session_id is not None:
            response = self._request("DELETE", self._session_path(), timeout_s=self.finalization_timeout_s)
            self.session_id = None
            recording = response.get("recording")
            if isinstance(recording, dict) and recording.get("dataset_status") != "complete":
                self._cookies.clear()
                self._authenticated = False
                raise SpaceSimProtocolError("SpaceSim policy control was released, but the recorded dataset failed finalization")
        self._cookies.clear()
        self._authenticated = False


def build_simulator_client(**options: Any) -> ManipulationSimulatorClient:
    from .spacesim_profile import SpaceSimEnvironmentProfile

    return build_profile_client(
        name="spacesim", profile_builders={"spacesim": SpaceSimEnvironmentProfile},
        **{**options, "env_profile": "spacesim"},
    )
