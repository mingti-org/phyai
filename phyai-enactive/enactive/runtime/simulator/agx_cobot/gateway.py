"""AGX Cobot gateway for the RLinf Stage 2 real-world environment.

The gateway owns only robot-side I/O. It exposes live Cobot observations and
maps the Stage 2 master-space action into calibrated puppet arm targets before
delegating safety checks and ROS publication to ``agx_cobot_worker``.
"""

from __future__ import annotations

import json
import secrets
import threading
import time
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np

from .client import (
    AGX_COBOT_ACTION_DIM,
    AGX_COBOT_ARMS,
    _AgxCobotWorkerProcess,
    load_agx_cobot_config,
)


from enactive.runtime.simulator.agx_cobot.calibration import AgxCobotMasterCalibration, _ARM_INDICES
_WORKER_TO_GATEWAY_VIEWS = {"base": "front", "left_wrist": "left", "right_wrist": "right"}


class GatewayConflictError(RuntimeError):
    """A requested episode transition conflicts with the current lifecycle."""




class AgxCobotRltGateway:
    """Stateful AGX gateway with a single existing ROS worker as hardware owner."""

    def __init__(
        self,
        *,
        config_path: str | Path,
        calibration_path: str | Path,
        motion_enabled: bool = False,
        worker_python: str | Path | None = None,
        worker_factory: Callable[..., Any] = _AgxCobotWorkerProcess,
        session_timeout_s: float = 15.0,
    ) -> None:
        config_path = Path(config_path).expanduser().resolve()
        calibration_path = Path(calibration_path).expanduser().resolve()
        self.config = load_agx_cobot_config(config_path)
        self.config.validate_calibrated_execution()
        if self.config.intervention is not None:
            raise ValueError("Gateway external takeover uses controller.kind=cobot_sync; direct intervention belongs to online client")

        import hashlib
        self.contract_identity = {
            "protocol_version": 3,
            "controller_kind": (self.config.controller or {}).get("kind"),
            "robot_config_sha256": hashlib.sha256(Path(config_path).read_bytes()).hexdigest(),
            "calibration_sha256": hashlib.sha256(Path(calibration_path).read_bytes()).hexdigest(),
        }
        self._reset_target = None
        self._reset_cancel = threading.Event()
        self._resetting = False
        self._reset_thread = None
        self._reset_requests = set()
        self.calibration = AgxCobotMasterCalibration.from_json(calibration_path)
        self.motion_enabled = bool(motion_enabled)
        self.worker_python = Path(worker_python or self.config.worker_python).expanduser()
        self.worker_factory = worker_factory
        self._worker: Any | None = None
        self._action_receipts: dict[str, dict[str, Any]] = {}
        self._terminal_receipts: dict[str, dict[str, Any]] = {}
        self._session_owner: str | None = None
        if not np.isfinite(session_timeout_s) or session_timeout_s <= 0:
            raise ValueError("session_timeout_s must be finite and positive")
        self._session_timeout_s = float(session_timeout_s)
        self._last_owner_contact = time.monotonic()
        self._closed_event = threading.Event()


        self._episode_id = 0
        self._pending_event: dict[str, Any] | None = None
        self._last_values: dict[str, Any] | None = None
        self._safety_latched = True
        self._episode_active = False
        self._action_index = 0
        self._paused_actions = 0
        self._safety_telemetry: dict[str, Any] | None = None
        self._first_action_diagnostic: dict[str, Any] | None = None
        self._last_action_diagnostic: dict[str, Any] | None = None
        # HTTP requests may arrive concurrently; the ROS worker must see each
        # observe/map/execute sequence as one hardware operation.
        self._operation_lock = threading.RLock()
        # A worker bring-up takes tens of seconds, so episode starts run it
        # off-thread. These serialize bring-ups and report them via status().
        self._startup_lock = threading.Lock()
        self._starting_worker = False
        self._stopping_worker = False
        self._startup_error: str | None = None
        self._hardware_error: str | None = None
        self._enable_confirmation_failed = False
        self._restart_required = False
        self._start_request_id: str | None = None
        self._enable_confirmation_id: str | None = None
        self._enable_confirmation_request_id: str | None = None
        self._motion_state = (
            "held" if self.motion_enabled else "disabled_by_config"
        )
        self._watchdog_thread = threading.Thread(target=self._watch_session, daemon=True)
        self._watchdog_thread.start()

    def _worker_or_start(self) -> Any:
        if self._worker is None:
            if self._restart_required:
                raise RuntimeError(
                    "gateway worker restart required; restart the complete session"
                )
            if self._starting_worker:
                raise RuntimeError(
                    "gateway worker is starting; retry once bring-up completes"
                )
            self._worker = self.worker_factory(
                python=self.worker_python,
                config=self.config,
                motion_enabled=self.motion_enabled,
                initially_armed=False,
            )
        return self._worker

    def _record_worker_observation(
        self, response: Mapping[str, Any]
    ) -> dict[str, Any]:
        images = response.get("images")
        state = np.asarray(response.get("joint_positions"), dtype=np.float32)
        if not isinstance(images, Mapping):
            raise RuntimeError("AGX Cobot worker observation omitted images")
        if state.shape != (AGX_COBOT_ACTION_DIM,) or not np.isfinite(state).all():
            raise RuntimeError("AGX Cobot worker observation omitted 14 finite joint values")
        frames = {}
        for worker_view, gateway_view in _WORKER_TO_GATEWAY_VIEWS.items():
            image = np.asarray(images.get(worker_view))
            if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
                raise RuntimeError(f"AGX Cobot worker returned invalid {worker_view!r} image")
            frames[gateway_view] = image.copy()
        if self._reset_target is None:
            self._reset_target = state.copy()
        self._last_values = {"state": state.copy(), "frames": frames}
        control = response.get("observation_control")
        if self.config.controller is not None and isinstance(control, Mapping):
            self._last_values["observation_control"] = dict(control)
        return self._last_values

    def _observe(self) -> dict[str, Any]:
        worker = self._worker_or_start()
        try:
            response = worker.request({"command": "observe"})
            return self._record_worker_observation(response)
        except Exception as exc:
            self._hardware_error = self._hardware_error or str(exc)
            self._restart_required = True
            self._motion_state = "fault"
            self._safety_latched = True
            self._episode_active = False
            self._hold_and_close_worker(worker)
            raise

    def observation(self) -> dict[str, Any]:
        with self._operation_lock:
            transitioning = (
                self._starting_worker
                or self._stopping_worker
                or self._motion_state == "confirming"
            )
            use_cached = self._last_values is not None and (transitioning or self._worker is None)
            values = self._last_values if use_cached else self._observe()
            event = self._pending_event
            self._pending_event = None
            result = {
                "front": values["frames"]["front"],
                "left": values["frames"]["left"],
                "right": values["frames"]["right"],
                "left_state": values["state"][:7].copy(),
                "right_state": values["state"][7:].copy(),
                "reward": np.float32(event["reward"] if event else 0.0),
                "terminated": np.bool_(event["terminated"] if event else False),
                "event_type": str(event["event_type"] if event else ""),
                "event_id": str(event["event_id"] if event else ""),
                "episode_id": np.int64(self._episode_id),
                "failure_reason": str(event.get("failure_reason", "") if event else ""),
                "safety_stop": np.bool_(event.get("safety_stop", False) if event else False),
            }
            if not use_cached and "observation_control" in values:
                result["observation_control"] = json.dumps(values["observation_control"])
            return result

    def control_snapshot(self) -> dict[str, Any]:
        """Read current external ownership without publishing an action."""
        if self.config.controller is None:
            return {"available": False}
        with self._operation_lock:
            response = self._worker_or_start().request({"command": "observe_joints"})
            control = response.get("control")
            if not isinstance(control, dict):
                raise RuntimeError("Cobot sync worker omitted control ownership")
            return {"available": True, "age_s": 0.0, "control": control}

    def frames(self) -> dict[str, Any]:
        """Return current frames/state without consuming an episode event."""
        if (
            self._starting_worker
            or self._stopping_worker
            or self._motion_state == "confirming"
        ):
            # A background bring-up holds the operation lock for tens of
            # seconds; serve the last reading instead of blocking the
            # operator UI's frame polling on it.
            values = self._last_values
            if values is None:
                raise RuntimeError("AGX Cobot gateway is starting; no frames yet")
            return self._frames_of(values)
        with self._operation_lock:
            values = (
                self._observe()
                if self._worker is not None or self._last_values is None
                else self._last_values
            )
            return self._frames_of(values)

    def _frames_of(self, values: dict[str, Any]) -> dict[str, Any]:
        return {
            "front": values["frames"]["front"],
            "left": values["frames"]["left"],
            "right": values["frames"]["right"],
            "left_state": values["state"][:7].copy(),
            "right_state": values["state"][7:].copy(),
            "episode_id": np.int64(self._episode_id),
        }

    def status(self) -> dict[str, Any]:
        # Lock-free on purpose: every field is a plain attribute read, so
        # status stays answerable while a background bring-up holds the
        # operation lock for tens of seconds.
        worker = self._worker
        worker_alive = bool(
            worker is not None
            and getattr(getattr(worker, "_process", None), "poll", lambda: 0)()
            is None
        )
        if worker is not None and not worker_alive:
            self._restart_required = True
            self._motion_state = "fault"
            self._hardware_error = (
                self._hardware_error
                or "gateway worker exited; restart the complete session"
            )
            self._safety_latched = True
            self._episode_active = False
        event = self._pending_event
        hardware_ready = bool(
            worker_alive
            and not self._starting_worker
            and not self._stopping_worker
            and not self._restart_required
            and self._last_values is not None
            and (
                not self.motion_enabled
                or (self._motion_state == "armed" and self._episode_active)
            )
        )
        return {
            "controller_kind": (self.config.controller or {}).get("kind"),
            "paused_actions": self._paused_actions,
            "resetting": self._resetting,
            "reset_target": None if self._reset_target is None else self._reset_target.tolist(),
            "episode_id": self._episode_id,
            "motion_enabled": self.motion_enabled,
            "worker_alive": worker_alive and not self._starting_worker,
            "starting_worker": self._starting_worker,
            "stopping_worker": self._stopping_worker,
            "startup_error": self._startup_error,
            "hardware_error": self._hardware_error,
            "enable_confirmation_failed": self._enable_confirmation_failed,
            "hardware_ready": hardware_ready,
            "motion_state": self._motion_state,
            "restart_required": self._restart_required,
            "start_request_id": self._start_request_id,
            "operator_enable_confirmed": bool(self._enable_confirmation_id),
            "enable_confirmation_id": self._enable_confirmation_id,
            "episode_active": self._episode_active,
            "safety_stop": self._safety_latched,
            "pending_event": dict(event) if event else None,
            "last_safety_telemetry": self._safety_telemetry,
            "first_action_diagnostic": self._first_action_diagnostic,
            "last_action_diagnostic": self._last_action_diagnostic,
        }

    def _record_safety_telemetry(self, error: Exception, action_index: int) -> None:
        if self._safety_telemetry is not None:
            return
        self._safety_telemetry = {
            "action_index": action_index,
            "reason": getattr(error, "reason", "safety"),
            "joint_indices": list(getattr(error, "joint_indices", ())),
            "message": str(error),
            **dict(getattr(error, "telemetry", {}) or {}),
        }

    def confirm_enabled(self, request_id: str) -> dict[str, Any]:
        """Confirm operator-provided physical enable without controlling motors."""

        request_id = str(request_id or "").strip()
        if not request_id:
            raise ValueError("physical enable confirmation requires a request_id")
        with self._operation_lock:
            if (
                request_id == self._enable_confirmation_request_id
                and self._enable_confirmation_id is not None
            ):
                return {
                    "confirmed": True,
                    "request_id": request_id,
                    "enable_confirmation_id": self._enable_confirmation_id,
                }
            if not self.motion_enabled:
                raise GatewayConflictError("motion is disabled for this gateway")
            if self._episode_active:
                raise GatewayConflictError("an episode is already active")
            if self._starting_worker or self._stopping_worker:
                raise GatewayConflictError("gateway hardware is transitioning")
            if self._pending_event is not None:
                raise GatewayConflictError(
                    "the previous terminal event has not been consumed"
                )
            if self._restart_required:
                raise GatewayConflictError(
                    "gateway worker restart required; restart the complete session"
                )
            self._motion_state = "confirming"
            self._enable_confirmation_id = None
            self._enable_confirmation_request_id = request_id
            self._hardware_error = None
            self._enable_confirmation_failed = False
            worker = self._worker_or_start()
            try:
                values = self._observe()
                result = worker.request({"command": "confirm_enabled"})
                if not bool(result.get("confirmed", False)):
                    raise RuntimeError(
                        "gateway worker did not confirm physical motor enable"
                    )
            except Exception as exc:
                self._enable_confirmation_failed = True
                self._hardware_error = str(exc)
                if not self._restart_required:
                    self._motion_state = "held"
                self._enable_confirmation_id = None
                raise
            self._last_values = values
            self._enable_confirmation_id = secrets.token_urlsafe(18)
            self._motion_state = "confirmed"
            return {
                "confirmed": True,
                "request_id": request_id,
                "enable_confirmation_id": self._enable_confirmation_id,
            }

    def start_episode(
        self,
        request_id: str,
        enable_confirmation_id: str | None = None,
    ) -> dict[str, Any]:
        request_id = str(request_id or "").strip()
        if not request_id:
            raise ValueError("episode start requires a non-empty request_id")
        if self._resetting:
            raise GatewayConflictError("Reset is in progress")
        with self._operation_lock:
            if request_id == self._start_request_id:
                return {
                    "accepted": True,
                    "request_id": request_id,
                    "episode_id": self._start_target_episode,
                    "motion_state": self._motion_state,
                }
            if self._starting_worker:
                raise GatewayConflictError(
                    "another episode start transaction is already running"
                )
            if self._stopping_worker:
                raise GatewayConflictError(
                    "gateway hold is still running"
                )
            if self._episode_active:
                raise GatewayConflictError("an episode is already active")
            if self._pending_event is not None:
                raise GatewayConflictError(
                    "the previous terminal event has not been consumed"
                )
            if self._restart_required:
                raise GatewayConflictError(
                    "gateway worker restart required; restart the complete session"
                )
            if self.motion_enabled and (
                not enable_confirmation_id
                or enable_confirmation_id != self._enable_confirmation_id
                or self._motion_state != "confirmed"
            ):
                raise GatewayConflictError(
                    "operator physical-enable confirmation is required"
                )
            self._start_request_id = request_id
            self._start_target_episode = self._episode_id + 1
            self._starting_worker = True
            self._startup_error = None
            self._hardware_error = None
            if not self.motion_enabled:
                self._motion_state = "disabled_by_config"
        self._start_worker_async(request_id, enable_confirmation_id)
        return {
            "accepted": True,
            "request_id": request_id,
            "episode_id": self._start_target_episode,
            "motion_state": self._motion_state,
        }

    def _start_worker_async(
        self, request_id: str, enable_confirmation_id: str | None
    ) -> None:
        """Prepare one resident worker and atomically commit the episode."""

        def bring_up() -> None:
            candidate: Any | None = None
            worker: Any | None = None
            with self._startup_lock:
                try:
                    with self._operation_lock:
                        worker = self._worker
                    if worker is None:
                        if self.motion_enabled:
                            raise RuntimeError(
                                "resident worker is unavailable after enable confirmation"
                            )
                        candidate = self.worker_factory(
                            python=self.worker_python,
                            config=self.config,
                            motion_enabled=self.motion_enabled,
                            initially_armed=False,
                        )
                        worker = candidate
                    response = worker.request({"command": "observe"})
                    values = self._record_worker_observation(response)
                    with self._operation_lock:
                        if self._closed_event.is_set():
                            raise RuntimeError("gateway closed during episode start")
                        if request_id != self._start_request_id:
                            raise RuntimeError("episode start transaction was superseded")
                        if self._stopping_worker or self._pending_event is not None:
                            raise RuntimeError(
                                "episode start was cancelled by a terminal event"
                            )
                        if self.motion_enabled and (
                            enable_confirmation_id != self._enable_confirmation_id
                            or self._motion_state != "confirmed"
                        ):
                            raise RuntimeError(
                                "physical-enable confirmation expired before start"
                            )
                        if candidate is not None:
                            self._worker = candidate
                            candidate = None
                        self._last_values = values
                        self._episode_id = self._start_target_episode
                        self._action_receipts.clear()
                        self._episode_active = True
                        self._safety_latched = False
                        self._action_index = 0
                        self._paused_actions = 0
                        self._safety_telemetry = None
                        self._first_action_diagnostic = None
                        self._last_action_diagnostic = None
                        self._enable_confirmation_id = None
                        self._enable_confirmation_request_id = None
                        self._startup_error = None
                        self._hardware_error = None
                        self._motion_state = (
                            "armed"
                            if self.motion_enabled
                            else "disabled_by_config"
                        )
                except Exception as exc:  # noqa: BLE001 - surfaced via status
                    if worker is not None and candidate is None:
                        try:
                            worker.request({"command": "hold_and_revoke"})
                        except Exception:
                            pass
                    if candidate is not None:
                        candidate.close()
                    with self._operation_lock:
                        self._startup_error = str(exc)
                        self._hardware_error = str(exc)
                        self._episode_active = False
                        self._safety_latched = True
                        self._motion_state = "fault"
                        self._enable_confirmation_id = None
                        self._enable_confirmation_request_id = None
                        if worker is None or candidate is not None:
                            self._restart_required = True
                finally:
                    self._starting_worker = False

        threading.Thread(target=bring_up, daemon=True).start()

    def _hold_async(self) -> None:
        """Hold and revoke motion off-thread without changing motor enable."""

        def do_hold() -> None:
            try:
                self.hold_and_revoke()
            except Exception as exc:  # noqa: BLE001 - surfaced via status
                with self._operation_lock:
                    self._hardware_error = self._hardware_error or str(exc)
                    self._motion_state = "fault"
            finally:
                self._stopping_worker = False

        if self._stopping_worker:
            return
        self._stopping_worker = True
        if self.motion_enabled:
            self._motion_state = "holding"
        threading.Thread(target=do_hold, daemon=True).start()

    def mark_event(
        self,
        event_type: str,
        event_id: str | None = None,
        failure_reason: str = "",
        episode_id: int | None = None,
    ) -> dict[str, Any]:
        event = str(event_type or "").strip().lower()
        if event not in {"success", "failure", "safety_stop"}:
            raise ValueError("event_type must be success, failure, or safety_stop")
        with self._operation_lock:
            if episode_id is not None and int(episode_id) != self._episode_id:
                raise GatewayConflictError("stale terminal episode")
            identity = f"{self._episode_id}:{event_id or event}"
            if identity in self._terminal_receipts:
                return dict(self._terminal_receipts[identity])
            if not self._episode_active and not self._pending_event:
                raise GatewayConflictError("no active episode for terminal event")
            if self._pending_event is not None:
                raise GatewayConflictError("terminal outcome already committed")
            safety_stop = event == "safety_stop"
            if safety_stop:
                self._safety_latched = True
            self._episode_active = False
            self._enable_confirmation_id = None
            self._enable_confirmation_request_id = None
            self._pending_event = {
                "event_type": event,
                "event_id": str(event_id or "gateway-%d" % (self._episode_id + 1)),
                "failure_reason": str(failure_reason or ""),
                "safety_stop": safety_stop,
                "reward": 1.0 if event == "success" else 0.0,
                "terminated": True,
            }
            result = {"accepted": True, "episode_id": self._episode_id, **self._pending_event}
            self._terminal_receipts[identity] = dict(result)
            if len(self._terminal_receipts) > 256:
                self._terminal_receipts.pop(next(iter(self._terminal_receipts)))
        # Every terminal outcome revokes software motion before the operator
        # physically disables and resets the arms.
        if self.motion_enabled:
            self._hold_async()
        return result

    def _hold_and_close_worker(self, worker: Any) -> None:
        """Hold and relinquish this Gateway's worker after a motion transaction."""

        try:
            worker.request({"command": "hold_and_revoke"})
        except Exception:  # noqa: BLE001 - preserve the original execution failure
            pass
        try:
            worker.close()
        finally:
            if self._worker is worker:
                self._worker = None

    def hold_and_revoke(self) -> dict[str, Any]:
        """Hold and revoke software motion without controlling motor enable."""

        self._reset_cancel.set()
        with self._operation_lock:
            self._episode_active = False
            self._enable_confirmation_id = None
            self._enable_confirmation_request_id = None
            worker = self._worker
            if worker is None:
                self._motion_state = (
                    "held" if self.motion_enabled else "disabled_by_config"
                )
                return {"held": False, "authorized": False}
            if not self.motion_enabled:
                self._motion_state = "disabled_by_config"
                return {"held": False, "authorized": False}
        result = worker.request({"command": "hold_and_revoke"})
        with self._operation_lock:
            self._motion_state = "fault" if self._hardware_error else "held"
            return result

    def touch_session(self, owner: str) -> None:
        if owner and owner == self._session_owner:
            self._last_owner_contact = time.monotonic()

    def _watch_session(self) -> None:
        while not self._closed_event.wait(0.25):
            try:
                with self._operation_lock:
                    if not self._session_owner or time.monotonic() - self._last_owner_contact <= self._session_timeout_s:
                        continue
                    if self._starting_worker or self._stopping_worker or self._motion_state == "confirming":
                        continue
                    if self._episode_active:
                        self.mark_event("safety_stop", f"heartbeat-{self._episode_id}",
                                        "training session heartbeat expired", episode_id=self._episode_id)
                    else:
                        self.hold_and_revoke()
                        self._session_owner = None
            except Exception as error:
                self._hardware_error = str(error)
                self._motion_state = "fault"

    def claim_session(self, owner: str) -> dict[str, Any]:
        if not owner:
            raise ValueError("session owner is required")
        with self._operation_lock:
            if self._session_owner not in {None, owner}:
                raise GatewayConflictError("gateway already belongs to another training session")
            if self._session_owner is None and self._episode_active:
                raise GatewayConflictError("cannot claim an active episode")
            if self._closed_event.is_set():
                raise GatewayConflictError("gateway is closed")
            self._session_owner = owner
            self.touch_session(owner)
            return {"claimed": True}

    def authorize_session(self, owner: str) -> None:
        if not owner or owner != self._session_owner:
            raise GatewayConflictError("request does not own this gateway session")
        self.touch_session(owner)

    def release_session(self, owner: str) -> dict[str, Any]:
        with self._operation_lock:
            self.authorize_session(owner)
            if self._episode_active or self._starting_worker or self._stopping_worker or self._motion_state == "confirming":
                raise GatewayConflictError("hold the episode before releasing its session")
            self._session_owner = None
            return {"released": True}

    def apply_action(self, action: Any, *, episode_id: int, request_id: str) -> dict[str, Any]:
        if not request_id:
            raise ValueError("action request_id is required")
        with self._operation_lock:
            if int(episode_id) != self._episode_id:
                raise GatewayConflictError("stale action episode")
            if request_id in self._action_receipts:
                saved = self._action_receipts[request_id]
                if not np.array_equal(np.asarray(action), saved["_requested_action"]):
                    raise GatewayConflictError("action request_id reused with a different payload")
                return dict(saved)
            result = self._apply_action_once(action)
            target = np.asarray(result.get("executed_target", result.get("target")), dtype=np.float32)
            if result.get("accepted"):
                master = target.copy()
                arm_indices = list(_ARM_INDICES)
                scale = self.calibration.scale[arm_indices]
                master[arm_indices] = (target[arm_indices] - self.calibration.offset[arm_indices]) / scale
                result["executed_action"] = master.tolist()
                result["executed_target"] = target.tolist()
            result["_requested_action"] = np.asarray(action).copy()
            result["episode_id"] = self._episode_id
            result["request_id"] = request_id
            self._action_receipts[request_id] = dict(result)
            return result

    def _apply_action_once(self, action: Any) -> dict[str, Any]:
        master_action = np.asarray(action, dtype=np.float32)
        if master_action.shape != (AGX_COBOT_ACTION_DIM,) or not np.isfinite(master_action).all():
            raise ValueError("Cobot gateway action must contain 14 finite master-space values")
        with self._operation_lock:
            if self._restart_required:
                raise RuntimeError(
                    "gateway worker restart required; restart the complete session"
                )
            if self._starting_worker:
                raise RuntimeError("gateway episode start is in progress")
            if not self._episode_active:
                raise RuntimeError("no active episode; start a new episode before actions")
            if self.motion_enabled and self._motion_state != "armed":
                raise RuntimeError(
                    f"gateway hardware is not armed (state={self._motion_state})"
                )
            action_index = self._action_index
            self._action_index += 1
            if self._safety_latched:
                raise RuntimeError("safety stop latched; start a new episode before actions")
            values = self._observe()
            target = self.calibration.puppet_targets(master_action, values["state"])
            for arm_index, arm in enumerate(AGX_COBOT_ARMS):
                if arm in self.config.enabled_arms:
                    continue
                start = arm_index * 7
                target[start : start + 7] = values["state"][start : start + 7]

            worker = self._worker_or_start()
            if not self.motion_enabled:
                worker.request({"command": "hold"})
                return {"accepted": False, "motion_enabled": False, "target": target}
            try:
                execution = worker.request(
                    {
                        "command": "execute",
                        "joint_targets": target[None, :],
                        "record_feedback": True,
                    }
                )
                if execution.get("paused"):
                    if self.config.controller is None or execution.get("executed_steps") != 0:
                        raise RuntimeError("Invalid paused execution receipt")
                    self._paused_actions += 1
                    return {"accepted": False, "motion_enabled": True, "target": target,
                            **execution, "executed_target": np.asarray(execution["executed_target"]).tolist()}
                if type(execution.get("executed_steps")) is not int or execution["executed_steps"] != 1:
                    raise RuntimeError("worker must acknowledge exactly one executed action")
                executed_target = np.asarray(execution["executed_target"], dtype=np.float32)
                if executed_target.shape != (AGX_COBOT_ACTION_DIM,) or not np.isfinite(executed_target).all():
                    raise RuntimeError("worker returned invalid executed target")
                final_feedback = np.asarray(execution["feedback_trace"][-1]["positions"], dtype=np.float32)
                if final_feedback.shape != (AGX_COBOT_ACTION_DIM,) or not np.isfinite(final_feedback).all():
                    raise RuntimeError("worker returned invalid executed feedback")
            except Exception as error:
                if getattr(error, "reason", None) is not None:
                    self._record_safety_telemetry(error, action_index)
                self._safety_latched = True
                self._episode_active = False
                self._enable_confirmation_id = None
                self._enable_confirmation_request_id = None
                self._hardware_error = str(error)
                self._motion_state = "fault"
                try:
                    worker.request({"command": "hold_and_revoke"})
                except Exception as hold_error:
                    self._hardware_error = f"{error}; hold failed: {hold_error}"
                raise
            requested_delta = target - values["state"]
            executed_delta = executed_target - values["state"]
            feedback_delta = final_feedback - values["state"]
            target_error = executed_target - final_feedback
            diagnostic = {
                "action_index": action_index,
                "state_before": values["state"].astype(float).tolist(),
                "requested_target": target.astype(float).tolist(),
                "executed_target": executed_target.astype(float).tolist(),
                "feedback_after": final_feedback.astype(float).tolist(),
                "max_abs_requested_delta": float(
                    np.max(np.abs(requested_delta))
                ),
                "max_abs_executed_delta": float(np.max(np.abs(executed_delta))),
                "max_abs_feedback_delta": float(np.max(np.abs(feedback_delta))),
                "max_abs_executed_error": float(np.max(np.abs(target_error))),
                "executed_steps": int(execution.get("executed_steps", 0)),
                "published_commands": int(execution.get("published_commands", 0)),
            }
            if self._first_action_diagnostic is None:
                self._first_action_diagnostic = diagnostic
            self._last_action_diagnostic = diagnostic
            return {"accepted": True, "motion_enabled": True, "target": target, **execution, "executed_target": executed_target}

    def close(self) -> None:
        self._closed_event.set()
        self._reset_cancel.set()
        if self._reset_thread is not None:
            self._reset_thread.join(timeout=self.config.observation_timeout_s)
        with self._operation_lock:
            worker = self._worker
            self._worker = None
            if worker is not None:
                if self.motion_enabled:
                    try:
                        worker.request({"command": "hold_and_revoke"})
                    except Exception:
                        pass
                worker.close()


    def restore_reset_target(self, target):
        values = np.asarray(target, dtype=np.float32)
        if values.shape != (14,) or not np.isfinite(values).all():
            raise ValueError("Reset target must be 14 finite physical robot positions")
        with self._operation_lock:
            if self._episode_active or self._resetting or self._starting_worker:
                raise GatewayConflictError("Cannot change reset target during motion")
            from enactive.runtime.simulator.agx_cobot.client import build_agx_cobot_reset_path
            build_agx_cobot_reset_path(current_state=values, startup_state=values, config=self.config)
            self._reset_target = values.copy()
        return {"restored": True}

    def reset_to_startup(self, request_id):
        if self.config.controller is not None:
            raise GatewayConflictError("cobot_sync reset belongs to the external operator control stack")
        if not request_id:
            raise ValueError("Reset requires a request_id")
        with self._operation_lock:
            if request_id in self._reset_requests:
                return {"accepted": True, "duplicate": True}
            if self._episode_active or self._resetting or self._starting_worker or self._stopping_worker:
                raise GatewayConflictError("Finish the episode before resetting")
            if not self.motion_enabled or self._restart_required or self._reset_target is None:
                raise GatewayConflictError("Reset requires healthy hardware, motion enable and a startup target")
            self._enable_confirmation_failed = False
            self._reset_requests.add(request_id)
            self._reset_cancel.clear()
            self._resetting = True
            self._motion_state = "resetting"

        def execute_reset():
            try:
                from enactive.runtime.simulator.agx_cobot.client import build_agx_cobot_reset_path
                with self._operation_lock:
                    worker = self._worker_or_start()
                    worker.request({"command": "confirm_enabled"})
                    state = self._observe()["state"]
                    path = build_agx_cobot_reset_path(current_state=state,
                        startup_state=self._reset_target, config=self.config)
                for target in path:
                    with self._operation_lock:
                        if self._reset_cancel.is_set() or self._closed_event.is_set():
                            break
                        worker.request({"command": "execute", "joint_targets": target[None, :]})
                with self._operation_lock:
                    if not self._reset_cancel.is_set():
                        final = self._observe()["state"]
                        mask = np.asarray(self.config.tracking_error_mask, dtype=bool)
                        for arm_index, arm in enumerate(("left", "right")):
                            if arm not in self.config.enabled_arms:
                                mask[arm_index*7:(arm_index+1)*7] = False
                        if np.any(mask & (np.abs(final-self._reset_target) > np.asarray(self.config.max_tracking_error))):
                            raise RuntimeError("Reset did not reach the stored startup target")
                        self._hardware_error = None
            except Exception as error:  # noqa: BLE001 - report hardware error to operator
                self._hardware_error = str(error)
            finally:
                try:
                    self.hold_and_revoke()
                finally:
                    self._resetting = False
                    if self._hardware_error:
                        self._motion_state = "fault"

        self._reset_thread = threading.Thread(target=execute_reset, daemon=True)
        self._reset_thread.start()
        return {"accepted": True}


__all__ = [
    "AgxCobotRltGateway",
    "GatewayConflictError",
]
