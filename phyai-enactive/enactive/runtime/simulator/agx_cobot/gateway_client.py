"""Robot-only HTTP client for Cobot's resident-worker gateway."""
from __future__ import annotations

import io
import json
import uuid
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np


class AgxCobotGatewayClient:
    def __init__(self, url, *, timeout=15.0):
        self.url = str(url).rstrip("/")
        self.timeout = float(timeout)
        self.session_id = str(uuid.uuid4())

    def request(self, path, body=None, *, binary=False):
        encoded = json.dumps(body).encode() if body is not None else None
        request = Request(self.url + path, data=encoded, headers={"Content-Type": "application/json", "X-Enactive-Session": self.session_id})
        try:
            with urlopen(request, timeout=self.timeout) as response:
                payload = response.read()
        except HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            try:
                detail = json.loads(detail).get("error", detail)
            except (ValueError, AttributeError):
                pass
            raise RuntimeError(f"Cobot gateway {path}: {detail or str(error)}") from error
        except (URLError, OSError, TimeoutError) as error:
            raise RuntimeError(f"Cobot gateway {path}: {error}") from error
        if binary:
            with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
                return {key: archive[key].copy() for key in archive.files}
        return json.loads(payload)

    def claim(self):
        return self.request("/v1/session/claim", {"owner": self.session_id})

    def release(self):
        return self.request("/v1/session/release", {"owner": self.session_id})

    def status(self):
        return self.request("/v1/status")

    def health(self):
        return self.request("/v1/health")

    def observation(self):
        values = self.request("/v1/observation", binary=True)
        control = values.pop("observation_control", None)
        if control is not None:
            try:
                values["observation_control"] = json.loads(control.item())
            except (TypeError, ValueError):
                values["observation_control"] = None
        return values

    def control(self):
        return self.request("/v1/control")

    def frames(self):
        return self.request("/v1/frames", binary=True)

    def start_episode(self):
        status = self.status()
        request_id = str(uuid.uuid4())
        confirmation = None
        if status.get("motion_enabled"):
            response = self.request("/v1/motion/confirm_enabled", {"request_id": request_id})
            confirmation = response["enable_confirmation_id"]
        return self.request("/v1/episode/start", {"request_id": request_id,
            "enable_confirmation_id": confirmation, "expected_episode_id": status["episode_id"]})

    def event(self, event, episode_id, request_id=None):
        return self.request("/v1/event", {"event_type": event, "episode_id": int(episode_id),
                                         "event_id": request_id or str(uuid.uuid4())})

    def execute(self, action, episode_id, request_id):
        # Do not retry an ambiguous transport failure: a lost receipt must stop
        # the session, not silently execute a second physical command.
        return self.request("/v1/action", {"action": np.asarray(action).tolist(),
                            "episode_id": int(episode_id), "request_id": str(request_id)})

    @staticmethod
    def canonical_observation(values, instruction):
        return {"instruction": instruction,
                "rgb_views": {"base": values["front"], "left_wrist": values["left"],
                              "right_wrist": values["right"]},
                "proprio_state": np.concatenate((values["left_state"], values["right_state"])).astype(np.float32),
                "episode_id": int(np.asarray(values.get("episode_id", 0)).item())}
