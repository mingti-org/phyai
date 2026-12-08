"""Clean HTTP client for SpaceSim's canonical wire API (sanitized runtime/session routes only, L5)."""

from __future__ import annotations

import time
import uuid
from typing import Any, Callable, Dict, List, Optional

import requests


class SpaceSimError(RuntimeError):
    """Raised when SpaceSim rejects a scene or policy API request."""


class SpaceSimClient:
    """Thin client over ``/api/auth``, ``/api/scenes``, and ``/api/policy`` (zero privileged state reads)."""

    TRANSIENT_RETRY_DELAYS_S = (0.5, 1.5, 3.0)

    def __init__(
        self,
        base_url: str,
        username: str,
        password: str,
        *,
        timeout_s: float = 180.0,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.username = username
        self.password = password
        self.timeout_s = float(timeout_s)
        self.http = session or requests.Session()
        self.http.trust_env = False
        self.http.headers.update(
            {
                "Origin": self.base_url,
                "Referer": self.base_url + "/",
                "Connection": "close",
            }
        )
        self.on_policy_step: Optional[
            Callable[[Dict[str, Any], Dict[str, Any]], None]
        ] = None

    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
        retry_transient: bool = True,
    ) -> Dict[str, Any]:
        url = self.base_url + path
        max_attempts = (
            (1 + len(self.TRANSIENT_RETRY_DELAYS_S)) if retry_transient else 1
        )
        resp = None
        for attempt in range(max_attempts):
            try:
                resp = self.http.request(
                    method,
                    url,
                    json=json_body,
                    timeout=self.timeout_s if timeout is None else float(timeout),
                )
                break
            except (
                requests.exceptions.ConnectionError,
                requests.exceptions.ChunkedEncodingError,
            ) as exc:
                if attempt + 1 >= max_attempts:
                    raise SpaceSimError(
                        f"SpaceSim {method} {path} failed after {max_attempts} attempt(s): {exc}"
                    ) from exc
                time.sleep(self.TRANSIENT_RETRY_DELAYS_S[attempt])
            except requests.RequestException as exc:
                raise SpaceSimError(f"SpaceSim {method} {path} failed: {exc}") from exc
        assert resp is not None
        if resp.status_code >= 400:
            raise SpaceSimError(
                f"SpaceSim {method} {path} returned HTTP {resp.status_code}: {resp.text[:400]}"
            )
        if not resp.content:
            return {}
        try:
            return resp.json()
        except ValueError as exc:
            raise SpaceSimError(
                f"SpaceSim {method} {path} returned non-JSON body"
            ) from exc

    def login(self) -> Dict[str, Any]:
        return self._request(
            "POST",
            "/api/auth/login",
            json_body={"username": self.username, "password": self.password},
            timeout=30.0,
        )

    def health(self) -> Dict[str, Any]:
        return self._request("GET", "/api/health", timeout=15.0)

    def scene_runtime(self) -> Dict[str, Any]:
        return self._request("GET", "/api/scenes/runtime", timeout=30.0)

    def wait_for_scene_ready(
        self,
        *,
        timeout_s: float = 900.0,
        poll_s: float = 2.0,
    ) -> Dict[str, Any]:
        """Poll sanitized ``GET /api/scenes/runtime`` until the active scene is ready for policy."""
        deadline = time.monotonic() + float(timeout_s)
        while True:
            try:
                runtime = self.scene_runtime()
            except SpaceSimError as exc:
                if (
                    any(
                        code in str(exc)
                        for code in ("HTTP 502", "HTTP 503", "HTTP 504")
                    )
                    and time.monotonic() <= deadline
                ):
                    time.sleep(float(poll_s))
                    continue
                raise
            phase = str(runtime.get("phase") or "").lower()
            if phase == "failed":
                raise SpaceSimError(f"SpaceSim scene failed to start: {runtime}")
            ready = runtime.get("ready_for_policy")
            if ready is True or (ready is None and phase == "running"):
                return runtime
            if time.monotonic() > deadline:
                raise SpaceSimError(
                    f"Timed out waiting for SpaceSim scene readiness (phase={phase!r})"
                )
            time.sleep(float(poll_s))

    def start_recorded_scene(
        self,
        *,
        template_id: str,
        source_episode_id: str,
        capture_rate_hz: float = 50.0,
    ) -> Dict[str, Any]:
        return self._request(
            "POST",
            "/api/scenes/start",
            json_body={
                "template_id": template_id,
                "source_episode_id": source_episode_id,
                "dataset_capture": True,
                "capture_rate_hz": float(capture_rate_hz),
            },
            timeout=max(self.timeout_s, 300.0),
            retry_transient=False,
        )

    def start_layout_scene(
        self,
        *,
        layout_pool_path: Optional[str] = None,
        layout_id: Optional[str] = None,
        policy_evaluation_task: str,
        gripper_variant: str = "default",
        capture_rate_hz: float = 50.0,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "policy_evaluation_task": str(policy_evaluation_task),
            "gripper_variant": str(gripper_variant or "default"),
            "dataset_capture": True,
            "capture_rate_hz": float(capture_rate_hz),
        }
        if layout_pool_path:
            body["layout_pool_path"] = str(layout_pool_path)
        if layout_id:
            body["layout_id"] = str(layout_id)
        if seed is not None:
            body["seed"] = int(seed)
        return self._request(
            "POST",
            "/api/scenes/start",
            json_body=body,
            timeout=max(self.timeout_s, 300.0),
            retry_transient=False,
        )

    def start_capture_service_scene(
        self,
        *,
        policy_evaluation_task: str,
        template_id: str = "panel400-dual-service",
        randomization_profile: str = "teleop-zero-prepare-v1",
        capture_initial_state: Optional[Dict[str, Any]] = None,
        capture_source_colors: bool = False,
        target_spacecraft: Optional[str] = None,
        layout_pool_path: Optional[str] = None,
        target_layout_id: Optional[str] = None,
        service_layout_id: Optional[str] = None,
        gripper_variant: Optional[str] = None,
        capture_rate_hz: float = 50.0,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "template_id": str(template_id or "panel400-dual-service"),
            "randomization_profile": str(randomization_profile),
            "policy_evaluation_task": str(policy_evaluation_task),
            "dataset_capture": True,
            "capture_rate_hz": float(capture_rate_hz),
        }
        if capture_initial_state is not None:
            body["capture_initial_state"] = dict(capture_initial_state)
        if capture_source_colors:
            body["capture_source_colors"] = True
        if target_spacecraft:
            body["target_spacecraft"] = str(target_spacecraft)
        if layout_pool_path:
            body["layout_pool_path"] = str(layout_pool_path)
        if target_layout_id:
            body["target_layout_id"] = str(target_layout_id)
        if service_layout_id:
            body["service_layout_id"] = str(service_layout_id)
        if gripper_variant is not None:
            body["gripper_variant"] = str(gripper_variant)
        if seed is not None:
            body["seed"] = int(seed)
        return self._request(
            "POST",
            "/api/scenes/start",
            json_body=body,
            timeout=max(self.timeout_s, 300.0),
            retry_transient=False,
        )

    def stop_scene(self) -> Dict[str, Any]:
        return self._request("POST", "/api/scenes/stop", json_body={}, timeout=60.0)

    def start_policy_session(
        self,
        *,
        instruction: str,
        task_name: str = "",
        reset: bool = False,
        record: bool = False,
        max_steps: int = 1500,
        idle_timeout_s: float = 1800.0,
        gripper_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "instruction": instruction,
            "task_name": task_name,
            "reset": bool(reset),
            "record": bool(record),
            "max_steps": int(max_steps),
            "idle_timeout_s": float(idle_timeout_s),
        }
        if gripper_mode is not None:
            body["gripper_mode"] = str(gripper_mode)
        return self._request(
            "POST", "/api/policy/sessions", json_body=body, retry_transient=False
        )

    def step_policy(
        self,
        session_id: str,
        *,
        expected_observation: Dict[str, str],
        actions: List[List[float]],
        action_space: str = "eef_pose_absolute",
        kinematics: Optional[Dict[str, Any]] = None,
        request_id: Optional[str] = None,
        gripper_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "request_id": request_id or uuid.uuid4().hex,
            "expected_observation": {
                "render_session_id": str(expected_observation["render_session_id"]),
                "render_frame_id": str(expected_observation["render_frame_id"]),
                "sim_time_ns": str(expected_observation["sim_time_ns"]),
            },
            "actions": actions,
            "action_space": action_space,
        }
        if kinematics is not None:
            body["kinematics"] = kinematics
        if gripper_mode is not None:
            body["gripper_mode"] = str(gripper_mode)
        response = self._request(
            "POST",
            f"/api/policy/sessions/{session_id}/step",
            json_body=body,
            retry_transient=False,
        )
        if self.on_policy_step is not None:
            self.on_policy_step(body, response.get("execution", {}))
        return response

    def save_policy_checkpoint(
        self, session_id: str, observation: Dict[str, Any]
    ) -> Dict[str, Any]:
        identity = {
            k: str(observation[k])
            for k in ("render_session_id", "render_frame_id", "sim_time_ns")
        }
        return self._request(
            "POST",
            f"/api/policy/sessions/{session_id}/checkpoints",
            json_body={"expected_observation": identity},
            retry_transient=False,
        )

    def restore_policy_checkpoint(
        self, session_id: str, checkpoint_id: str, observation: Dict[str, Any]
    ) -> Dict[str, Any]:
        identity = {
            k: str(observation[k])
            for k in ("render_session_id", "render_frame_id", "sim_time_ns")
        }
        return self._request(
            "POST",
            f"/api/policy/sessions/{session_id}/restore",
            json_body={
                "expected_observation": identity,
                "checkpoint_id": checkpoint_id,
            },
            retry_transient=False,
        )

    def close_policy_session(self, session_id: str) -> Dict[str, Any]:
        return self._request(
            "DELETE", f"/api/policy/sessions/{session_id}", timeout=120.0
        )

    def get_session_evaluation(self, session_id: str) -> Dict[str, Any]:
        """Fetch authoritative post-episode evaluation (returns 409 while session is active)."""
        return self._request(
            "GET", f"/api/policy/sessions/{session_id}/evaluation", timeout=30.0
        )

    def close(self) -> None:
        try:
            self.http.close()
        except OSError:
            return
