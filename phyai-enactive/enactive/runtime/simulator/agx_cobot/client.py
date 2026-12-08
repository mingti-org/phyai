"""AgileX Cobot Magic client for the canonical Enactive policy server.

The policy server remains on the GPU host.  This module runs on the robot and
owns only the canonical observation, response validation, and native worker
lifecycle.  ROS 2 stays in an isolated worker so the Enactive environment does
not need to import the system ROS installation.
"""

from __future__ import annotations

from concurrent.futures import Future
from dataclasses import dataclass, replace
import os
from pathlib import Path
import math
import signal
import subprocess
import threading
import uuid
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import yaml

from enactive.core.common import ros

from enactive.core.common.framed_pickle import read_framed_pickle, write_framed_pickle
from enactive.core.geometry.robot_kinematics import cobot_magic_articulation_frame

from ..control import ControlCancelled, validate_intervention_config
from ..base import EpisodeSpec, SimulatorClientCapabilities
from ..canonical import CANONICAL_OBSERVATION_PROTOCOL
from ..continuous import (
    CONTINUOUS_SCHEMA_VERSION,
    JOINT_ACTION_FORMAT,
    JOINT_EXECUTION_SEMANTICS,
)
from . import sync_contract
from enactive.runtime.simulator.robot_client_utils import (
    Ros2RobotSimulatorClient,
    require_bool_vector as _bool_vector,
    require_float_vector as _float_vector,
    require_mapping as _mapping,
    require_positive_float as _positive_float,
    require_strict_keys as _strict_keys,
    require_string_map as _string_map,
    require_string_sequence as _string_sequence,
)


AGX_COBOT_CONFIG_SCHEMA = "enactive_agx_cobot_v1"
AGX_COBOT_ACTION_DIM = 14
AGX_COBOT_CAMERA_VIEWS = ("base", "left_wrist", "right_wrist")
AGX_COBOT_ARMS = ("left", "right")
AGX_COBOT_DEFAULT_INSTRUCTION = "Place the red cube on the green cube."
_REPO_ROOT = Path(__file__).resolve().parents[4]
AGX_COBOT_DEFAULT_CONFIG = _REPO_ROOT / "scripts/configs/robots/agx_cobot__cobot_magic_2.yaml"
_COBOT_MAGIC_ARTICULATION_JOINT_INDICES = (
    None,
    0,
    1,
    2,
    3,
    4,
    5,
    7,
    8,
    9,
    10,
    11,
    12,
    6,
    13,
)


def cobot_dashboard_scene(
    state: np.ndarray, *, joint_issues: Sequence[Mapping[str, Any]] = ()
) -> dict[str, Any]:
    """Build the live articulation view from a canonical joint observation."""
    articulation = cobot_magic_articulation_frame(state)
    return {
        "schema_version": "enactive_live_articulation_v1",
        "support_frame": {
            "label": "Cobot Magic fixed base",
            "convention": "x_forward_y_left_z_up",
            "unit": "m",
            "quality": "model_determined",
        },
        "articulation_points": [list(point) for point in articulation.points],
        "articulation_edges": [list(edge) for edge in articulation.edges],
        "articulation_labels": list(articulation.labels),
        "articulation_joint_indices": list(_COBOT_MAGIC_ARTICULATION_JOINT_INDICES),
        "joint_issues": [dict(issue) for issue in joint_issues],
        "end_effectors": [
            {"id": item.id, "label": item.label, "position": list(item.position)}
            for item in articulation.end_effectors
        ],
    }


class AgxCobotSafetyError(ValueError, RuntimeError):
    """Structured safety stop preserving validation and worker error contracts."""

    def __init__(
        self,
        message: str,
        *,
        reason: str = "safety",
        joint_indices: Sequence[int] = (),
    ) -> None:
        super().__init__(message)
        self.reason = str(reason or "safety")
        self.joint_indices = tuple(
            sorted({int(index) for index in joint_indices if 0 <= int(index) < AGX_COBOT_ACTION_DIM})
        )



@dataclass(frozen=True)
class AgxCobotBringupConfig:
    probe_timeout_s: float
    startup_timeout_s: float
    camera_command: tuple[str, ...]
    joint_command: tuple[str, ...]


@dataclass(frozen=True)
class AgxCobotConfig:
    setup_script: str
    overlay_setup_scripts: tuple[str, ...]
    worker_python: str
    domain_id: int
    localhost_only: bool
    node_name: str
    image_topics: dict[str, str]
    joint_state_topics: dict[str, str]
    joint_command_topics: dict[str, str]
    joint_confirm_enable_service_topics: dict[str, str]
    joint_names: tuple[str, ...]
    observation_timeout_s: float
    max_sensor_age_s: float
    max_sensor_skew_s: float
    model_hz: float
    publish_hz: float
    enabled_arms: tuple[str, ...]
    command_offsets: tuple[float, ...]
    position_min: tuple[float, ...]
    position_max: tuple[float, ...]
    position_limit_mask: tuple[bool, ...]
    initial_delta_mode: str
    max_initial_delta: tuple[float, ...]
    max_step_delta: tuple[float, ...]
    max_tracking_error: tuple[float, ...]
    tracking_timeout_s: float
    wait_for_tracking_convergence: bool
    tracking_error_mask: tuple[bool, ...]
    bringup: AgxCobotBringupConfig | None
    master_calibration: str | None = None
    controller: dict[str, Any] | None = None
    intervention: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if not self.setup_script or not self.worker_python or not all(self.overlay_setup_scripts):
            raise ValueError("agx_cobot ROS setup script and worker Python must be non-empty")
        if self.domain_id < 0:
            raise ValueError("agx_cobot ros.domain_id must be non-negative")
        if (len(self.joint_names) != 7 or not all(self.joint_names)
                or len(set(self.joint_names)) != 7):
            raise ValueError("agx_cobot ros.joint_names must contain seven distinct names in physical order")
        if self.controller is not None and self.controller.get("kind") == "cobot_sync":
            if self.joint_command_topics != sync_contract.POLICY_TOPICS:
                raise ValueError(
                    f"cobot_sync must publish only to {sync_contract.POLICY_TOPICS!r} (cobot.sync owns the /joint_* "
                    f"topics); agx_cobot.ros.joint_command_topics is {self.joint_command_topics!r}"
                )
            feedback_topics = {
                f"/{self.node_name}/{topic[2:]}" if topic.startswith("~/") else f"/{topic.lstrip('/')}"
                for topic in self.joint_state_topics.values()
            }
            sync_topics = {
                *sync_contract.POLICY_TOPICS.values(), *sync_contract.SHARED_JOINT_TOPICS.values(),
                *sync_contract.RECORD_ACTION_TOPICS.values(), sync_contract.RECORD_SEGMENT_TOPIC,
            }
            if len(feedback_topics) != len(AGX_COBOT_ARMS) or feedback_topics & sync_topics:
                raise ValueError("cobot_sync joint_state_topics must provide distinct arm feedback outside the sync topics")
        for field_name in (
            "command_offsets",
            "position_min",
            "position_max",
            "position_limit_mask",
            "max_initial_delta",
            "max_step_delta",
            "max_tracking_error",
            "tracking_error_mask",
        ):
            if len(getattr(self, field_name)) != AGX_COBOT_ACTION_DIM:
                raise ValueError(f"agx_cobot {field_name} must contain 14 values")
        if self.intervention is not None:
            if self.controller is not None:
                raise ValueError("intervention and cobot_sync cannot both own robot commands")
            if tuple(self.enabled_arms) != AGX_COBOT_ARMS:
                raise ValueError("intervention requires the complete dual-arm control group")
            self.validate_calibrated_execution()
        if self.master_calibration is not None:
            self.validate_calibrated_execution()
        minimum = np.asarray(self.position_min, dtype=np.float64)
        maximum = np.asarray(self.position_max, dtype=np.float64)
        initial = np.asarray(self.max_initial_delta, dtype=np.float64)
        step = np.asarray(self.max_step_delta, dtype=np.float64)
        tracking = np.asarray(self.max_tracking_error, dtype=np.float64)
        if np.any(minimum >= maximum):
            raise ValueError("agx_cobot safety.position_min must be lower than position_max")
        if np.any(initial <= 0) or np.any(step <= 0) or np.any(tracking <= 0):
            raise ValueError("agx_cobot safety delta/error limits must be positive")
        if self.initial_delta_mode not in {
            "chunk_envelope_clip",
            "first_target_clip",
        }:
            raise ValueError(
                "agx_cobot safety.initial_delta_mode must be "
                "'chunk_envelope_clip' or 'first_target_clip'"
            )
        if self.publish_hz < self.model_hz:
            raise ValueError("agx_cobot control.publish_hz must be at least control.model_hz")
        if self.tracking_timeout_s <= 0:
            raise ValueError("agx_cobot safety.tracking_timeout_s must be positive")
        if (
            not self.enabled_arms
            or len(set(self.enabled_arms)) != len(self.enabled_arms)
            or any(arm not in AGX_COBOT_ARMS for arm in self.enabled_arms)
        ):
            raise ValueError(
                "agx_cobot control.enabled_arms must contain unique values from "
                f"{list(AGX_COBOT_ARMS)!r}"
            )

    def validate_calibrated_execution(self) -> None:
        """A calibrated robot target already owns its joint offsets."""
        if any(self.command_offsets):
            raise ValueError("Calibrated execution requires zero command_offsets to avoid applying offsets twice")

    def worker_payload(self) -> dict[str, Any]:
        return {
            "controller": dict(self.controller) if self.controller else None,
            "intervention": self.intervention,
            "node_name": self.node_name,
            "image_topics": dict(self.image_topics),
            "joint_state_topics": dict(self.joint_state_topics),
            "joint_command_topics": dict(self.joint_command_topics),
            "joint_confirm_enable_service_topics": dict(self.joint_confirm_enable_service_topics),
            "joint_names": list(self.joint_names),
            "observation_timeout_s": self.observation_timeout_s,
            "max_sensor_age_s": self.max_sensor_age_s,
            "max_sensor_skew_s": self.max_sensor_skew_s,
            "model_hz": self.model_hz,
            "publish_hz": self.publish_hz,
            "enabled_arms": list(self.enabled_arms),
            "command_offsets": list(self.command_offsets),
            "position_min": list(self.position_min),
            "position_max": list(self.position_max),
            "position_limit_mask": list(self.position_limit_mask),
            "initial_delta_mode": self.initial_delta_mode,
            "max_initial_delta": list(self.max_initial_delta),
            "max_step_delta": list(self.max_step_delta),
            "max_tracking_error": list(self.max_tracking_error),
            "tracking_timeout_s": self.tracking_timeout_s,
            "wait_for_tracking_convergence": self.wait_for_tracking_convergence,
            "tracking_error_mask": list(self.tracking_error_mask),
            "bringup": (
                {
                    "probe_timeout_s": self.bringup.probe_timeout_s,
                    "startup_timeout_s": self.bringup.startup_timeout_s,
                    "camera_command": list(self.bringup.camera_command),
                    "joint_command": list(self.bringup.joint_command),
                }
                if self.bringup is not None
                else None
            ),
        }


def load_agx_cobot_config(path: str | Path) -> AgxCobotConfig:
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"agx_cobot config does not exist: {config_path}")
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = _mapping(payload, field="agx_cobot config")
    _strict_keys(
        root,
        field="agx_cobot config",
        allowed={"schema", "ros", "control", "safety", "bringup", "controller", "intervention"},
    )
    if root.get("schema") != AGX_COBOT_CONFIG_SCHEMA:
        raise ValueError(f"agx_cobot config schema must be {AGX_COBOT_CONFIG_SCHEMA!r}, got {root.get('schema')!r}")

    ros = _mapping(root.get("ros"), field="agx_cobot.ros")
    _strict_keys(
        ros,
        field="agx_cobot.ros",
        allowed={
            "setup_script",
            "overlay_setup_scripts",
            "worker_python",
            "domain_id",
            "localhost_only",
            "node_name",
            "image_topics",
            "joint_state_topics",
            "joint_command_topics",
            "joint_confirm_enable_service_topics",
            "joint_names",
            "observation_timeout_s",
            "max_sensor_age_s",
            "max_sensor_skew_s",
        },
    )
    control = _mapping(root.get("control"), field="agx_cobot.control")
    _strict_keys(
        control,
        field="agx_cobot.control",
        allowed={"model_hz", "publish_hz", "enabled_arms", "command_offsets", "master_calibration"},
    )
    safety = _mapping(root.get("safety"), field="agx_cobot.safety")
    _strict_keys(
        safety,
        field="agx_cobot.safety",
        allowed={
            "position_min",
            "position_max",
            "position_limit_mask",
            "initial_delta_mode",
            "max_initial_delta",
            "max_step_delta",
            "max_tracking_error",
            "tracking_timeout_s",
            "wait_for_tracking_convergence",
            "tracking_error_mask",
        },
    )
    raw_bringup = root.get("bringup")
    bringup = None
    if raw_bringup is not None:
        bringup_payload = _mapping(raw_bringup, field="agx_cobot.bringup")
        _strict_keys(
            bringup_payload,
            field="agx_cobot.bringup",
            allowed={
                "probe_timeout_s",
                "startup_timeout_s",
                "camera_command",
                "joint_command",
            },
        )
        bringup = AgxCobotBringupConfig(
            probe_timeout_s=_positive_float(
                bringup_payload.get("probe_timeout_s", 2.0),
                field="agx_cobot.bringup.probe_timeout_s",
            ),
            startup_timeout_s=_positive_float(
                bringup_payload.get("startup_timeout_s", 45.0),
                field="agx_cobot.bringup.startup_timeout_s",
            ),
            camera_command=_string_sequence(
                bringup_payload.get("camera_command"),
                field="agx_cobot.bringup.camera_command",
            ),
            joint_command=_string_sequence(
                bringup_payload.get("joint_command"),
                field="agx_cobot.bringup.joint_command",
            ),
        )

    controller = None
    if root.get("controller") is not None:
        controller = _cobot_sync_controller_config(
            _mapping(root["controller"], field="agx_cobot.controller"), ros=ros, bringup=bringup
        )
    joint_command_topics = _string_map(
        ros.get("joint_command_topics", sync_contract.POLICY_TOPICS if controller is not None else None),
        field="agx_cobot.ros.joint_command_topics",
        required_keys=AGX_COBOT_ARMS,
    )
    joint_state_topics = _string_map(
        ros.get("joint_state_topics"),
        field="agx_cobot.ros.joint_state_topics",
        required_keys=AGX_COBOT_ARMS,
    )
    raw_names = ros.get("joint_names")
    if (isinstance(raw_names, (str, bytes)) or not isinstance(raw_names, Sequence)
            or not all(isinstance(name, str) for name in raw_names)):
        raise ValueError("agx_cobot.ros.joint_names must be a sequence of strings")
    joint_names = tuple(name.strip() for name in raw_names)
    raw_enabled_arms = control.get("enabled_arms", list(AGX_COBOT_ARMS))
    if isinstance(raw_enabled_arms, (str, bytes)) or not isinstance(
        raw_enabled_arms, Sequence
    ):
        raise ValueError("agx_cobot.control.enabled_arms must be a sequence")
    enabled_arms = tuple(str(arm).strip().lower() for arm in raw_enabled_arms)
    max_step_delta = _float_vector(
        safety.get("max_step_delta"),
        field="agx_cobot.safety.max_step_delta",
        length=AGX_COBOT_ACTION_DIM,
    )
    try:
        domain_id = int(ros.get("domain_id", 0))
    except (TypeError, ValueError) as exc:
        raise ValueError("agx_cobot.ros.domain_id must be a non-negative integer") from exc
    localhost_only = ros.get("localhost_only", False)
    if not isinstance(localhost_only, bool):
        raise ValueError("agx_cobot.ros.localhost_only must be a boolean")
    wait_for_tracking_convergence = safety.get("wait_for_tracking_convergence", True)
    if not isinstance(wait_for_tracking_convergence, bool):
        raise ValueError(
            "agx_cobot safety.wait_for_tracking_convergence must be a boolean"
        )
    calibration_path = control.get("master_calibration")
    if calibration_path is not None:
        if not isinstance(calibration_path, str) or not calibration_path.strip():
            raise ValueError("agx_cobot control.master_calibration must be a nonempty path")
        candidate = Path(calibration_path).expanduser()
        calibration_path = str((config_path.parent / candidate).resolve())
    return AgxCobotConfig(
        master_calibration=calibration_path,
        controller=controller,
        intervention=(validate_intervention_config(
            root["intervention"], command_topics=joint_command_topics.values(),
            feedback_topics=joint_state_topics.values(),
        ) if root.get("intervention") is not None else None),
        setup_script=str(ros.get("setup_script") or "/opt/ros/humble/setup.bash").strip(),
        overlay_setup_scripts=_string_sequence(
            ros.get("overlay_setup_scripts", ()),
            field="agx_cobot.ros.overlay_setup_scripts",
            allow_empty=True,
        ),
        worker_python=str(ros.get("worker_python") or "/usr/bin/python3").strip(),
        domain_id=domain_id,
        localhost_only=localhost_only,
        node_name=str(ros.get("node_name") or "enactive_agx_cobot").strip(),
        image_topics=_string_map(
            ros.get("image_topics"),
            field="agx_cobot.ros.image_topics",
            required_keys=AGX_COBOT_CAMERA_VIEWS,
        ),
        joint_state_topics=joint_state_topics,
        joint_command_topics=joint_command_topics,
        joint_confirm_enable_service_topics=_string_map(
            ros.get("joint_confirm_enable_service_topics", {arm: f"/piper_{arm}/confirm_enabled_srv" for arm in AGX_COBOT_ARMS}),
            field="agx_cobot.ros.joint_confirm_enable_service_topics", required_keys=AGX_COBOT_ARMS,
        ),
        joint_names=joint_names,
        observation_timeout_s=_positive_float(
            ros.get("observation_timeout_s", 15.0),
            field="agx_cobot.ros.observation_timeout_s",
        ),
        max_sensor_age_s=_positive_float(
            ros.get("max_sensor_age_s", 1.0),
            field="agx_cobot.ros.max_sensor_age_s",
        ),
        max_sensor_skew_s=_positive_float(
            ros.get("max_sensor_skew_s", 0.5),
            field="agx_cobot.ros.max_sensor_skew_s",
        ),
        model_hz=_positive_float(
            control.get("model_hz", 30.0),
            field="agx_cobot.control.model_hz",
        ),
        publish_hz=_positive_float(
            control.get("publish_hz", 200.0),
            field="agx_cobot.control.publish_hz",
        ),
        enabled_arms=enabled_arms,
        command_offsets=_float_vector(
            control.get("command_offsets", [0.0] * AGX_COBOT_ACTION_DIM),
            field="agx_cobot.control.command_offsets",
            length=AGX_COBOT_ACTION_DIM,
        ),
        position_min=_float_vector(
            safety.get("position_min"),
            field="agx_cobot.safety.position_min",
            length=AGX_COBOT_ACTION_DIM,
        ),
        position_max=_float_vector(
            safety.get("position_max"),
            field="agx_cobot.safety.position_max",
            length=AGX_COBOT_ACTION_DIM,
        ),
        position_limit_mask=_bool_vector(
            safety.get("position_limit_mask", [True] * AGX_COBOT_ACTION_DIM),
            field="agx_cobot.safety.position_limit_mask",
            length=AGX_COBOT_ACTION_DIM,
        ),
        initial_delta_mode=str(
            safety.get("initial_delta_mode", "chunk_envelope_clip")
        ).strip(),
        max_initial_delta=_float_vector(
            safety.get("max_initial_delta", max_step_delta),
            field="agx_cobot.safety.max_initial_delta",
            length=AGX_COBOT_ACTION_DIM,
        ),
        max_step_delta=max_step_delta,
        max_tracking_error=_float_vector(
            safety.get("max_tracking_error", max_step_delta),
            field="agx_cobot.safety.max_tracking_error",
            length=AGX_COBOT_ACTION_DIM,
        ),
        tracking_timeout_s=_positive_float(
            safety.get("tracking_timeout_s", 0.25),
            field="agx_cobot.safety.tracking_timeout_s",
        ),
        wait_for_tracking_convergence=wait_for_tracking_convergence,
        tracking_error_mask=_bool_vector(
            safety.get("tracking_error_mask", [True] * AGX_COBOT_ACTION_DIM),
            field="agx_cobot.safety.tracking_error_mask",
            length=AGX_COBOT_ACTION_DIM,
        ),
        bringup=bringup,
    )




class _AgxCobotWorkerProcess:
    def __init__(
        self,
        *,
        python: Path,
        config: AgxCobotConfig,
        motion_enabled: bool,
        initially_armed: bool = True,
    ) -> None:
        worker = Path(__file__).with_name("worker.py")
        environment = ros.build_environment(
            (config.setup_script, *config.overlay_setup_scripts),
            domain_id=config.domain_id,
            localhost_only=config.localhost_only,
        )
        self._process = subprocess.Popen(
            [str(python), str(worker)],
            cwd=_REPO_ROOT,
            env=environment,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            start_new_session=True,
        )
        self._request_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending: dict[int, Future] = {}
        self._sequence = 0
        self._reader = None
        self._reader_error = None
        try:
            self.hello = self.request(
                {
                    "command": "start",
                    "config": config.worker_payload(),
                    "motion_enabled": bool(motion_enabled),
                    "initially_armed": bool(initially_armed),
                }
            )
        except Exception:
            self.close()
            raise
        self._reader = threading.Thread(target=self._read_responses, name="agx-worker-responses", daemon=True)
        self._reader.start()

    def request(self, command: dict[str, Any]) -> dict[str, Any]:
        if self._reader is not None:
            return self.request_async(command).result()
        with self._request_lock:
            process = self._process
            if process.stdin is None:
                raise RuntimeError("agx_cobot worker stdin is closed")
            # Policy and ROS environments may use different NumPy major versions.
            if "joint_targets" in command:
                command = {**command, "joint_targets": np.asarray(command["joint_targets"]).tolist()}
            write_framed_pickle(process.stdin, command)
            return self._receive()

    def request_async(self, command: dict[str, Any]) -> Future:
        with self._pending_lock:
            if self._reader_error is not None:
                raise RuntimeError("worker response reader failed") from self._reader_error
            if len(self._pending) >= 16:
                raise RuntimeError("worker has too many outstanding requests")
            self._sequence += 1
            request_id = self._sequence
            future = Future()
            future.set_running_or_notify_cancel()
            self._pending[request_id] = future
        try:
            payload = {**command, "request_id": request_id}
            if "joint_targets" in payload:
                payload["joint_targets"] = np.asarray(payload["joint_targets"]).tolist()
            with self._request_lock:
                write_framed_pickle(self._process.stdin, payload)
        except Exception as exc:
            with self._pending_lock:
                self._pending.pop(request_id, None)
            future.set_exception(exc)
        return future

    def _read_responses(self) -> None:
        try:
            while True:
                response = self._read_response()
                with self._pending_lock:
                    future = self._pending.pop(response.get("request_id"), None)
                if future is None:
                    raise RuntimeError("unmatched worker response")
                try:
                    result = self._check_response(response)
                except Exception as exc:
                    future.set_exception(exc)
                else:
                    future.set_result(result)
        except Exception as exc:
            with self._pending_lock:
                self._reader_error = exc
                pending, self._pending = self._pending, {}
            for future in pending.values():
                future.set_exception(exc)

    def _receive(self) -> dict[str, Any]:
        return self._check_response(self._read_response())

    def _read_response(self) -> dict[str, Any]:
        process = self._process
        if process.stdout is None:
            raise RuntimeError("agx_cobot worker stdout is closed")
        try:
            response = read_framed_pickle(process.stdout)
        except EOFError as exc:
            raise RuntimeError(f"agx_cobot worker {exc} (returncode={process.poll()})") from exc
        if not isinstance(response, dict):
            raise RuntimeError("agx_cobot worker response must be a mapping")
        return response

    @staticmethod
    def _check_response(response: dict[str, Any]) -> dict[str, Any]:
        if not response.get("ok", False):
            if response.get("error_kind") == "safety":
                issue = response.get("safety_issue")
                if not isinstance(issue, Mapping):
                    issue = {}
                raw_indices = issue.get("joint_indices", ())
                if isinstance(raw_indices, (str, bytes)) or not isinstance(raw_indices, Sequence):
                    raw_indices = ()
                raise AgxCobotSafetyError(
                    str(response.get("error") or "Cobot safety stop"),
                    reason=str(issue.get("reason") or "safety"),
                    joint_indices=raw_indices,
                )
            detail = str(response.get("traceback") or response.get("error") or "unknown error")
            raise RuntimeError(f"agx_cobot worker failed:\n{detail}")
        return response

    def close(self) -> None:
        process = getattr(self, "_process", None)
        if process is None or process.poll() is not None:
            return
        try:
            if process.stdin is not None and process.stdout is not None:
                if self._reader is None:
                    raise RuntimeError("worker startup did not finish")
                self.request_async({"command": "close"}).result(timeout=5)
                process.wait(timeout=5)
                return
        except Exception:  # noqa: BLE001
            pass
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=5)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)


def validate_agx_cobot_action_response(
    response: Mapping[str, Any],
    *,
    current_state: Any,
    config: AgxCobotConfig,
    expected_execute_horizon: int | None,
    master_calibration=None,
) -> np.ndarray:
    required = {
        "schema_version": CONTINUOUS_SCHEMA_VERSION,
        "control_mode": "continuous",
        "execution_semantics": JOINT_EXECUTION_SEMANTICS,
        "action_format": JOINT_ACTION_FORMAT,
        "action_unit": {},
        "valid_action_dim": AGX_COBOT_ACTION_DIM,
    }
    for key, expected in required.items():
        if response.get(key) != expected:
            raise ValueError(f"agx_cobot requires {key}={expected!r}, got {response.get(key)!r}")
    try:
        horizon = int(response.get("action_horizon"))
        execute_horizon = int(response.get("chunk_execute_horizon"))
    except (TypeError, ValueError) as exc:
        raise ValueError("agx_cobot response horizons must be integers") from exc
    if (
        expected_execute_horizon is not None
        and execute_horizon != int(expected_execute_horizon)
    ):
        raise ValueError(
            "agx_cobot server did not honor the advertised action execution prefix: "
            f"expected {int(expected_execute_horizon)}, got {execute_horizon}"
        )
    try:
        chunk = np.asarray(response.get("continuous_action"), dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("agx_cobot continuous_action must be numeric") from exc
    if chunk.shape != (horizon, AGX_COBOT_ACTION_DIM):
        raise ValueError(
            f"agx_cobot continuous_action must have shape [{horizon}, {AGX_COBOT_ACTION_DIM}], got {chunk.shape}"
        )
    if not 1 <= execute_horizon <= horizon or not np.isfinite(chunk).all():
        raise ValueError("agx_cobot action chunk has invalid values or execution horizon")

    state = np.asarray(current_state, dtype=np.float64).reshape(-1)
    if state.shape != (AGX_COBOT_ACTION_DIM,) or not np.isfinite(state).all():
        raise ValueError("agx_cobot current proprio_state must contain 14 finite values")
    prefix = np.ascontiguousarray(chunk[:execute_horizon]).copy()
    frame = response.get("action_reference_frame")
    if frame not in {"robot", "master"}:
        raise ValueError("agx_cobot requires explicit action_reference_frame=robot or master")
    if frame == "master":
        if master_calibration is None:
            raise ValueError("Master-frame actions require control.master_calibration before robot execution")
        prefix = np.stack([master_calibration.puppet_targets(row, state) for row in prefix])
    enabled_arms = set(config.enabled_arms)
    for arm_index, arm in enumerate(AGX_COBOT_ARMS):
        if arm in enabled_arms:
            continue
        start = arm_index * 7
        prefix[:, start : start + 7] = state[None, start : start + 7]
    minimum = np.asarray(config.position_min, dtype=np.float64)
    maximum = np.asarray(config.position_max, dtype=np.float64)
    position_limit_mask = np.asarray(config.position_limit_mask, dtype=np.bool_)
    state_outside = position_limit_mask & ((state < minimum) | (state > maximum))
    if np.any(state_outside):
        dim_index = int(np.flatnonzero(state_outside)[0])
        raise AgxCobotSafetyError(
            "agx_cobot rejected out-of-range joint feedback; check ROS joint order and units: "
            f"dim={dim_index} value={state[dim_index]:.6f} "
            f"range=[{minimum[dim_index]:.6f}, {maximum[dim_index]:.6f}]",
            reason="position_limit",
            joint_indices=np.flatnonzero(state_outside),
        )
    bounded = np.clip(prefix, minimum[None, :], maximum[None, :])
    prefix[:, position_limit_mask] = bounded[:, position_limit_mask]
    maximum_initial_delta = np.asarray(config.max_initial_delta, dtype=np.float64)
    initial_minimum = state - maximum_initial_delta
    initial_maximum = state + maximum_initial_delta
    if config.initial_delta_mode == "chunk_envelope_clip":
        prefix = np.clip(
            prefix,
            initial_minimum[None, :],
            initial_maximum[None, :],
        )
    else:
        prefix[0] = np.clip(prefix[0], initial_minimum, initial_maximum)

    maximum_delta = np.asarray(config.max_step_delta, dtype=np.float64)
    limited = np.empty_like(prefix)
    previous = state.copy()
    for step_index, target in enumerate(prefix):
        command = previous + np.clip(
            target - previous,
            -maximum_delta,
            maximum_delta,
        )
        limited[step_index] = command
        previous = command
    return limited.astype(np.float32)


def build_agx_cobot_reset_path(
    *,
    current_state: Any,
    startup_state: Any,
    config: AgxCobotConfig,
) -> np.ndarray:
    """Build a position-bounded, per-step-limited path back to startup."""

    current = np.asarray(current_state, dtype=np.float64).reshape(-1)
    startup = np.asarray(startup_state, dtype=np.float64).reshape(-1)
    if (
        current.shape != (AGX_COBOT_ACTION_DIM,)
        or startup.shape != (AGX_COBOT_ACTION_DIM,)
        or not np.isfinite(current).all()
        or not np.isfinite(startup).all()
    ):
        raise ValueError("agx_cobot reset requires finite 14-dimensional joint states")
    minimum = np.asarray(config.position_min, dtype=np.float64)
    maximum = np.asarray(config.position_max, dtype=np.float64)
    position_limit_mask = np.asarray(config.position_limit_mask, dtype=np.bool_)
    for name, values in (("current", current), ("startup", startup)):
        outside = position_limit_mask & ((values < minimum) | (values > maximum))
        if np.any(outside):
            dim_index = int(np.flatnonzero(outside)[0])
            raise ValueError(
                f"agx_cobot reset {name} state exceeds configured position limits: "
                f"dim={dim_index} value={values[dim_index]:.6f} "
                f"range=[{minimum[dim_index]:.6f}, {maximum[dim_index]:.6f}]"
            )

    target = startup.copy()
    enabled_arms = set(config.enabled_arms)
    for arm_index, arm in enumerate(AGX_COBOT_ARMS):
        if arm in enabled_arms:
            continue
        start = arm_index * 7
        target[start : start + 7] = current[start : start + 7]

    delta = target - current
    maximum_delta = np.asarray(config.max_step_delta, dtype=np.float64)
    step_count = int(np.max(np.ceil(np.abs(delta) / maximum_delta)))
    if step_count == 0:
        return np.empty((0, AGX_COBOT_ACTION_DIM), dtype=np.float32)
    fractions = np.arange(1, step_count + 1, dtype=np.float64)[:, None] / float(step_count)
    return np.ascontiguousarray(current[None, :] + fractions * delta, dtype=np.float32)


class AgxCobotSimulatorClient(Ros2RobotSimulatorClient):
    """Canonical client for a dual-PiPER AgileX Cobot Magic robot."""

    name = "agx_cobot"
    action_execution_semantics = (JOINT_EXECUTION_SEMANTICS,)
    deliver_stop_response = True
    capabilities = SimulatorClientCapabilities(post_action_observation=True, rollout_capture=True)

    def __init__(
        self,
        *,
        instruction: str,
        config_path: str | Path,
        worker_python: str | Path | None = None,
        max_act_calls: int = 60,
        action_execute_horizon: int | None = None,
        motion_enabled: bool = True,
        worker_factory: Callable[..., Any] = _AgxCobotWorkerProcess,
    ) -> None:
        self.config_path = Path(config_path).expanduser().resolve()
        self.config = load_agx_cobot_config(self.config_path)
        from .calibration import AgxCobotMasterCalibration
        self._master_calibration = (
            AgxCobotMasterCalibration.from_json(self.config.master_calibration)
            if self.config.master_calibration is not None else None
        )
        raw_python = Path(worker_python or self.config.worker_python).expanduser()
        self.worker_python = raw_python.absolute() if raw_python.is_absolute() else (Path.cwd() / raw_python).absolute()
        self.instruction = str(instruction or "").strip()
        if not self.instruction:
            raise ValueError("agx_cobot instruction must not be empty")
        self.max_act_calls = int(max_act_calls)
        self.chunk_execute_horizon = (
            None if action_execute_horizon is None else int(action_execute_horizon)
        )
        self.motion_enabled = bool(motion_enabled)
        self.capabilities = SimulatorClientCapabilities(
            post_action_observation=True,
            rollout_capture=True,
            episode_reset=self.motion_enabled and self.config.controller is None,
            temporal_action_chunks=True,
        )
        if self.max_act_calls <= 0:
            raise ValueError("agx_cobot max_act_calls must be positive")
        if self.chunk_execute_horizon is not None and self.chunk_execute_horizon <= 0:
            raise ValueError("agx_cobot action_execute_horizon must be positive")
        self.human_intervention_enabled = False
        self._worker_factory = worker_factory
        self._worker: Any | None = None
        self._current_spec: EpisodeSpec | None = None
        self._last_state: np.ndarray | None = None
        self._startup_state: np.ndarray | None = None
        self._last_observation: dict[str, Any] | None = None
        self._last_primitive_result: dict[str, Any] = {}
        self._active_joint_issues: list[dict[str, Any]] = []
        self._rtc_feedback_trace: list[dict[str, Any]] = []
        self._calls = 0
        self._action_steps = 0
        self._done = False
        self._stop_reason = ""
        self._instruction_provider = None
        self._instruction_revision = 0
        self._live_episode_id = "agx_cobot_" + uuid.uuid4().hex

    def _live_episode_id_value(self) -> str:
        return self._live_episode_id

    def _live_scene_id(self) -> str:
        return "cobot_magic_2"

    def enable_human_intervention(self) -> None:
        if self._worker is not None:
            raise RuntimeError("configure intervention before starting the worker")
        if not self.motion_enabled or self.config.intervention is None:
            raise ValueError("human intervention requires motion and a calibrated intervention robot configuration")
        if tuple(self.config.enabled_arms) != ("left", "right"):
            raise ValueError("human intervention requires the complete dual-arm control group")
        self.human_intervention_enabled = True
        self.capabilities = replace(self.capabilities, human_intervention=True, interruptible_execution=True)

    def begin_intervention_episode(self, episode_id: str) -> dict[str, Any]:
        return self._ensure_worker().request({"command": "control_begin", "episode_id": episode_id})

    def request_control_source(self, source: str, *, episode_id: str, reason: str = "operator") -> Future:
        if not self.human_intervention_enabled:
            raise ValueError("human intervention is disabled")
        return self._ensure_worker().request_async({"command": "control_source", "source": source,
                                                   "episode_id": episode_id, "reason": reason})

    def control_state(self) -> Future:
        return self._ensure_worker().request_async({"command": "control_state"})

    def start_rollout_capture(
        self, *, dataset_dir: str, episode_index: int, instruction: str, service_name: str, timeout_s: float
    ) -> dict[str, Any]:
        if not self.motion_enabled:
            raise ValueError("rollout capture requires motion_enabled")
        if set(self.config.enabled_arms) != set(AGX_COBOT_ARMS):
            raise ValueError("Cobot capture requires both left and right arms")
        return self._ensure_worker().request(
            {
                "command": "capture_start",
                "dataset_dir": str(dataset_dir),
                "episode_index": int(episode_index),
                "instruction": str(instruction),
                "service_name": str(service_name),
                "timeout_s": float(timeout_s),
            }
        )

    def stop_rollout_capture(
        self, *, dataset_dir: str, episode_index: int, service_name: str, timeout_s: float
    ) -> dict[str, Any]:
        response = self._ensure_worker().request(
            {
                "command": "capture_stop",
                "dataset_dir": str(dataset_dir),
                "episode_index": int(episode_index),
                "instruction": self.instruction,
                "service_name": str(service_name),
                "timeout_s": float(timeout_s),
            }
        )

        if bool(response.get("success", response.get("ok", False))):
            # The service ACK follows writer drain/join. Inspect durable files,
            # not live ROS buffers or the once-per-second duration statistic.
            response["sensor_coverage"] = _read_rollout_sensor_coverage(
                Path(dataset_dir) / f"episode{episode_index}"
            )
        return response

    def _ensure_worker(self) -> Any:
        if self._worker is None:
            self._worker = self._worker_factory(
                python=self.worker_python,
                config=self.config if self.human_intervention_enabled else replace(self.config, intervention=None),
                motion_enabled=self.motion_enabled,
            )
        return self._worker

    def reset(self, spec: EpisodeSpec) -> None:
        self._current_spec = spec
        self._reset_rollout_state()
        self._last_state = None
        self._last_observation = None
        self._active_joint_issues = []
        self._rtc_feedback_trace = []
        self._ensure_worker()
        self.get_observation()
        if self.motion_enabled and self.config.controller:
            self._worker.request({"command": "confirm_enabled"})

    def reset_episode_history(self) -> None:
        self._reset_rollout_state()
        if self._current_spec is not None:
            self._live_episode_id = "agx_cobot_" + uuid.uuid4().hex
            self._current_spec = replace(self._current_spec, episode_id=self._live_episode_id)

    def _reset_rollout_state(self) -> None:
        self._last_primitive_result = {}
        super()._reset_rollout_state()

    def get_observation(self) -> dict[str, Any]:
        self._poll_instruction()
        response = self._ensure_worker().request({"command": "observe"})
        raw_images = response.get("images")
        if not isinstance(raw_images, Mapping) or set(raw_images) != set(AGX_COBOT_CAMERA_VIEWS):
            raise RuntimeError("agx_cobot worker must return base/left_wrist/right_wrist images")
        images: dict[str, np.ndarray] = {}
        for name in AGX_COBOT_CAMERA_VIEWS:
            image = np.asarray(raw_images[name])
            if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8 or image.size == 0:
                raise RuntimeError(f"agx_cobot {name} image must be non-empty HxWx3 uint8")
            images[name] = np.ascontiguousarray(image)
        state = np.asarray(response.get("joint_positions"), dtype=np.float32).reshape(-1)
        if state.shape != (AGX_COBOT_ACTION_DIM,) or not np.isfinite(state).all():
            raise RuntimeError("agx_cobot worker must return 14 finite joint positions")
        self._last_state = state.copy()
        if self._startup_state is None:
            self._startup_state = state.copy()
        from enactive.core.geometry.robot_kinematics import COBOT_MAGIC_KINEMATIC_MODEL, end_effector_pose
        from .cartesian import CARTESIAN_PRIMITIVES, CARTESIAN_PARAMETERS
        eef_poses = {}
        for arm in self.config.enabled_arms:
            pose = end_effector_pose(COBOT_MAGIC_KINEMATIC_MODEL, state, role=f"{arm}_eef")
            eef_poses[arm] = {"position_xyz": pose.position_xyz.tolist(),
                              "quaternion_xyzw": pose.rotation.as_quat().tolist(), "frame": "cobot_base",
                              "gripper_opening_m": float(state[6 if arm == "left" else 13])}
        spec = self._current_spec or self.episodes()[0]
        episode_id = spec.episode_id
        if self._instruction_revision:
            episode_id = f"{episode_id}:cmd-{self._instruction_revision:06d}"
        observation = {
            "rgb": images["base"],
            "rgb_views": images,
            "proprio_state": state,
            "proprio_schema": list(COBOT_MAGIC_KINEMATIC_MODEL.joints),
            "geometry_frame": "cobot_base", "eef_poses": eef_poses,
            "manipulation_capabilities": {"arms": list(self.config.enabled_arms), "dual_arm": len(self.config.enabled_arms) > 1, "mobile_base": False,
                                          "grasp_macros": False,
                                          "primitive_parameters": {key: list(value) for key, value in CARTESIAN_PARAMETERS.items()}},
            "manipulation_primitives": list(CARTESIAN_PRIMITIVES) if self.motion_enabled else [],
            "last_primitive_result": dict(self._last_primitive_result),
            "completion_authority": "high_policy_visual",
            "environment_success_available": False,
            "state_xyzyaw": [0.0, 0.0, 0.0, 0.0],
            "wire_protocol": CANONICAL_OBSERVATION_PROTOCOL,
            "instruction": self.instruction,
            "assignment_id": "agx_cobot_live",
            "env_id": "cobot_magic_2",
            "episode_id": episode_id,
            "scene_id": spec.scene_id,
            "step_id": int(self._calls),
            "task_type": "realworld_manipulation",
            "split": "live",
            "backend": self.name,
            "motion_enabled": self.motion_enabled,
            "enabled_arms": list(self.config.enabled_arms),
            "sensor_timestamps": dict(response.get("sensor_timestamps") or {}),
            "manipulation_scene": cobot_dashboard_scene(state, joint_issues=self._active_joint_issues),
        }
        self._last_observation = observation
        return observation

    def prepare_observation_for_act(self, obs: dict[str, Any]) -> dict[str, Any]:
        """Keep dashboard-only robot geometry out of the policy request."""

        prepared = super().prepare_observation_for_act(obs)
        prepared.pop("manipulation_scene", None)
        return prepared

    def dashboard_initial_instruction(self) -> str:
        return self.instruction

    def reset_episode(self, spec: EpisodeSpec) -> dict[str, Any]:
        if self.motion_enabled and self.config.controller:
            raise RuntimeError("cobot_sync reset belongs to the external operator control stack")
        if not self.motion_enabled:
            return super().reset_episode(spec)
        if self._startup_state is None:
            raise RuntimeError("agx_cobot cannot reset before capturing the startup joint state")

        worker = self._ensure_worker()
        try:
            worker.request({"command": "hold"})
            self.get_observation()
            if self._last_state is None:
                raise RuntimeError("agx_cobot reset could not read current joint feedback")
            path = build_agx_cobot_reset_path(
                current_state=self._last_state,
                startup_state=self._startup_state,
                config=self.config,
            )
            execution: dict[str, Any] = {}
            if path.shape[0] > 0:
                execution = worker.request(
                    {
                        "command": "execute",
                        "joint_targets": path,
                    }
                )
            self._reset_rollout_state()
            self.get_observation()
            if self._last_state is None:
                raise RuntimeError("agx_cobot reset could not verify final joint feedback")
            enabled_mask = np.zeros(AGX_COBOT_ACTION_DIM, dtype=np.bool_)
            for arm_index, arm in enumerate(AGX_COBOT_ARMS):
                if arm in self.config.enabled_arms:
                    enabled_mask[arm_index * 7 : (arm_index + 1) * 7] = True
            startup_error = np.abs(
                self._last_state.astype(np.float64) - self._startup_state.astype(np.float64)
            )
            maximum_tracking_error = np.asarray(
                self.config.max_tracking_error,
                dtype=np.float64,
            )
            tracking_error_mask = np.asarray(
                self.config.tracking_error_mask,
                dtype=np.bool_,
            )
            violations = (
                enabled_mask
                & tracking_error_mask
                & (startup_error > maximum_tracking_error)
            )
            if np.any(violations):
                dim_index = int(np.flatnonzero(violations)[0])
                arm_index, joint_index = divmod(dim_index, 7)
                raise AgxCobotSafetyError(
                    "Cobot reset did not reach the startup pose within configured tracking-error limits: "
                    f"arm={AGX_COBOT_ARMS[arm_index]} "
                    f"joint={self.config.joint_names[joint_index]} "
                    f"feedback={self._last_state[dim_index]:.6f} "
                    f"target={self._startup_state[dim_index]:.6f} "
                    f"error={startup_error[dim_index]:.6f} "
                    f"limit={maximum_tracking_error[dim_index]:.6f}",
                    reason="tracking_error",
                    joint_indices=np.flatnonzero(violations),
                )
            self._active_joint_issues = []
        except AgxCobotSafetyError as exc:
            self._record_joint_issues(exc)
            self.handle_policy_error()
            raise
        except Exception:
            self.handle_policy_error()
            raise
        return {
            "ok": True,
            "message": "Cobot returned to the client startup pose",
            "reset_steps": int(path.shape[0]),
            "executed_steps": int(execution.get("executed_steps", path.shape[0])),
            "max_startup_error": float(np.max(startup_error[enabled_mask])),
        }

    def commit_action_slice(
        self,
        result: dict[str, Any],
        *,
        start: int,
        count: int,
        policy_call_complete: bool,
    ) -> tuple[dict[str, Any], np.ndarray]:
        sliced, _ = super().commit_action_slice(
            result,
            start=start,
            count=count,
            policy_call_complete=policy_call_complete,
        )
        if self._last_state is None:
            raise RuntimeError("agx_cobot cannot commit actions before receiving joint feedback")
        try:
            committed = validate_agx_cobot_action_response(
                sliced,
                current_state=self._last_state,
                config=self.config,
                master_calibration=self._master_calibration,
                expected_execute_horizon=None,
            )
        except AgxCobotSafetyError as exc:
            self._record_joint_issues(exc)
            self.handle_policy_error()
            raise
        except Exception:
            self.handle_policy_error()
            raise
        sliced["action_reference_frame"] = "robot"
        sliced["continuous_action"] = committed
        sliced["actions"] = committed
        return sliced, committed

    def _execute_committed_joint_targets(
        self,
        targets: np.ndarray,
        *,
        policy_call_complete: bool,
        record_feedback: bool = False,
        control_epoch: int | None = None,
    ) -> bool:
        if self.motion_enabled:
            action_step_offset = int(self._action_steps)
            execution = self._ensure_worker().request(
                {
                    "command": "execute",
                    "joint_targets": targets,
                    "record_feedback": bool(record_feedback),
                    **({"control_epoch": control_epoch} if self.human_intervention_enabled else {}),
                }
            )
            if execution.get("cancelled") or execution.get("paused"):
                return False
            if record_feedback:
                feedback_trace = execution.get("feedback_trace")
                if isinstance(feedback_trace, list):
                    for sample in feedback_trace:
                        if not isinstance(sample, dict):
                            continue
                        positions = np.asarray(
                            sample.get("positions"), dtype=np.float32
                        ).reshape(-1)
                        timestamps = sample.get("timestamps")
                        if (
                            positions.shape != (AGX_COBOT_ACTION_DIM,)
                            or not np.isfinite(positions).all()
                            or not isinstance(timestamps, dict)
                        ):
                            continue
                        self._rtc_feedback_trace.append(
                            {
                                "action_step": action_step_offset
                                + int(sample.get("target_index", 0)),
                                "positions": positions.tolist(),
                                "timestamps": {
                                    str(arm): float(timestamp)
                                    for arm, timestamp in timestamps.items()
                                    if str(arm) in AGX_COBOT_ARMS
                                },
                            }
                        )
            self._action_steps += int(targets.shape[0])
        self._active_joint_issues = []
        if policy_call_complete:
            self._calls += 1
        if not self.human_intervention_enabled and self._calls >= self.max_act_calls:
            self._done = True
            self._stop_reason = "max_act_calls"
        return True

    def execute_committed_action_slice(self, result: dict[str, Any]) -> None:
        if not bool(result.get("_enactive_committed_action_slice", False)):
            raise ValueError("agx_cobot temporal action slice must be committed before execution")
        targets = np.asarray(result.get("continuous_action"), dtype=np.float32)
        if (
            targets.ndim != 2
            or targets.shape[1] != AGX_COBOT_ACTION_DIM
            or not np.all(np.isfinite(targets))
        ):
            raise ValueError(
                "agx_cobot committed action slice must contain finite "
                f"[steps, {AGX_COBOT_ACTION_DIM}] targets"
            )
        try:
            completed = self._execute_committed_joint_targets(
                targets,
                policy_call_complete=bool(
                    result.get("_enactive_policy_call_complete", False)
                ),
                record_feedback=True,
            )
            if not completed:
                raise ControlCancelled("committed action slice lost robot control before completion")
        except AgxCobotSafetyError as exc:
            self._record_joint_issues(exc)
            self.handle_policy_error()
            raise
        except Exception:
            self.handle_policy_error()
            raise

    def apply_actions(self, result: dict[str, Any]) -> bool | None:
        if bool(result.get("stop", False)):
            self._ensure_worker().request({"command": "hold"})
            self._active_joint_issues = []
            self._done = True
            self._stop_reason = "model_stop"
            return
        if self._last_state is None:
            raise RuntimeError("agx_cobot cannot execute before receiving joint feedback")
        try:
            event = result.get("control_event")
            if isinstance(event, dict) and event.get("type") == "manipulation_primitive":
                self._last_primitive_result = self._ensure_worker().request({
                    "command": "primitive", "name": event.get("name"), "arguments": event.get("arguments"),
                })
                self._action_steps += int(self._last_primitive_result["steps_used"])
                self._calls += 1
                if self._calls >= self.max_act_calls:
                    self._done, self._stop_reason = True, "max_act_calls"
                return
            prefix = validate_agx_cobot_action_response(
                result,
                current_state=self._last_state,
                config=self.config,
                master_calibration=self._master_calibration,
                expected_execute_horizon=(
                    None
                    if result.get("_enactive_temporal_subchunk")
                    else self.chunk_execute_horizon
                ),
            )
            return self._execute_committed_joint_targets(
                prefix,
                policy_call_complete=bool(
                    result.get("_enactive_policy_call_complete", True)
                ),
                record_feedback=True,
                control_epoch=result.get("control_epoch"),
            )
        except AgxCobotSafetyError as exc:
            self._record_joint_issues(exc)
            if not self.human_intervention_enabled:
                self.handle_policy_error()
            raise
        except Exception:
            if not self.human_intervention_enabled:
                self.handle_policy_error()
            raise
    def handle_policy_error(self) -> None:
        if self._worker is not None:
            try:
                self._worker.request({"command": "hold"})
            except Exception:  # noqa: BLE001 - preserve the policy/safety error
                pass

    def _record_joint_issues(self, exc: AgxCobotSafetyError) -> None:
        self._active_joint_issues = [
            {
                "joint_index": joint_index,
                "joint_label": (
                    f"{AGX_COBOT_ARMS[joint_index // 7]}/"
                    f"{self.config.joint_names[joint_index % 7]}"
                ),
                "reason": exc.reason,
            }
            for joint_index in exc.joint_indices
        ]
        if self._last_observation is None:
            return
        scene = self._last_observation.get("manipulation_scene")
        if isinstance(scene, dict):
            scene["joint_issues"] = [dict(issue) for issue in self._active_joint_issues]

    def deployment_diagnostics(self) -> dict[str, Any]:
        return {
            "config": str(self.config_path),
            "worker_python": str(self.worker_python),
            "ros_setup_scripts": [
                self.config.setup_script,
                *self.config.overlay_setup_scripts,
            ],
            "ros_auto_bringup": self.config.bringup is not None,
            "ros_domain_id": self.config.domain_id,
            "ros_localhost_only": self.config.localhost_only,
            "motion_enabled": self.motion_enabled,
            "episode_reset": "startup_pose" if self.capabilities.episode_reset else "disabled",
            "controller_kind": (self.config.controller or {}).get("kind"),
            "human_intervention": self.human_intervention_enabled,
            "enabled_arms": list(self.config.enabled_arms),
            "action_dim": AGX_COBOT_ACTION_DIM,
            "action_dimensions": [
                {
                    "index": arm_index * 7 + joint_index,
                    "name": f"{arm}/{joint_name}",
                    "unit": "m" if joint_index == 6 else "rad",
                    "group": arm,
                    "feedback_timestamp_key": arm,
                }
                for arm_index, arm in enumerate(AGX_COBOT_ARMS)
                for joint_index, joint_name in enumerate(self.config.joint_names)
            ],
            "action_execute_horizon": (
                self.chunk_execute_horizon
                if self.chunk_execute_horizon is not None
                else "auto_half"
            ),
            "camera_views": list(AGX_COBOT_CAMERA_VIEWS),
        }

def build_simulator_client(**options: Any) -> AgxCobotSimulatorClient:
    config_path = str(options.get("env_config") or AGX_COBOT_DEFAULT_CONFIG).strip()
    worker_python = str(options.get("env_python") or "").strip() or None
    return AgxCobotSimulatorClient(
        instruction=str(options.get("instruction") or AGX_COBOT_DEFAULT_INSTRUCTION),
        config_path=config_path,
        worker_python=worker_python,
        max_act_calls=int(options.get("max_act_calls", 60)),
        action_execute_horizon=(
            int(options["action_execute_horizon"])
            if options.get("action_execute_horizon") is not None
            else None
        ),
        motion_enabled=bool(options.get("robot_motion_enabled", True)),
    )


def _cobot_sync_controller_config(
    value: Mapping[str, Any], *, ros: Mapping[str, Any], bringup: Any
) -> dict[str, Any]:
    """Validate a controller block that rides on the external cobot-dagger control stack.

    Everything that could make RLT touch the shared stack is rejected here, at load time: RLT may only
    publish to the /policy_* topics (cobot.sync owns /joint_*), may not bring up drivers, and may not
    configure any enable-confirmation service.
    """
    _strict_keys(value, field="agx_cobot.controller", allowed={
        "kind", "sync_node_name", "feedback_node_names", "echo_timeout_s", "segment_stale_s", "resync_quiet_s",
    })
    if value.get("kind") != "cobot_sync":
        raise ValueError("agx_cobot.controller.kind must be cobot_sync")
    if bringup is not None:
        raise ValueError("cobot_sync uses the operator's existing stack; bringup must be omitted")
    if "joint_confirm_enable_service_topics" in ros:
        raise ValueError(
            "cobot_sync never confirms or enables hardware; "
            "agx_cobot.ros.joint_confirm_enable_service_topics must be omitted"
        )
    sync_node = value.get("sync_node_name", "cobot_dagger_sync")
    if not isinstance(sync_node, str) or not sync_node.strip():
        raise ValueError("agx_cobot.controller.sync_node_name must be a non-empty string")
    controller: dict[str, Any] = {
        "kind": "cobot_sync",
        "sync_node_name": sync_node.strip(),
        "echo_timeout_s": _positive_float(
            value.get("echo_timeout_s", sync_contract.DEFAULT_ECHO_TIMEOUT_S), field="agx_cobot.controller.echo_timeout_s"),
        "segment_stale_s": _positive_float(
            value.get("segment_stale_s", sync_contract.DEFAULT_SEGMENT_STALE_S), field="agx_cobot.controller.segment_stale_s"),
        "resync_quiet_s": _positive_float(
            value.get("resync_quiet_s", sync_contract.DEFAULT_RESYNC_QUIET_S), field="agx_cobot.controller.resync_quiet_s"),
    }
    if value.get("feedback_node_names") is not None:
        controller["feedback_node_names"] = _string_map(
            value["feedback_node_names"], field="agx_cobot.controller.feedback_node_names",
            required_keys=AGX_COBOT_ARMS,
        )
    return controller


def _read_rollout_sensor_coverage(directory: Path) -> dict[str, dict[str, Any]]:
    """Read the data_tools raw-layout endpoints required by Cobot RECAP.

    Command topics are intentionally excluded: they may be idle while policy
    inference runs. Camera and puppet feedback topics must keep recording.
    """
    streams = {
        "front": ("camera/color/front", ".jpg"),
        "left": ("camera/color/left", ".jpg"),
        "right": ("camera/color/right", ".jpg"),
        "puppetLeft": ("arm/jointState/puppetLeft", ".json"),
        "puppetRight": ("arm/jointState/puppetRight", ".json"),
    }
    coverage = {}
    for name, (relative, suffix) in streams.items():
        first, last, count = math.inf, -math.inf, 0
        try:
            for path in (directory / relative).iterdir():
                if path.suffix != suffix or not path.is_file():
                    continue
                timestamp = float(path.stem)
                if not math.isfinite(timestamp) or path.stat().st_size == 0:
                    raise ValueError(f"invalid sensor sample: {path.name}")
                first, last = min(first, timestamp), max(last, timestamp)
                count += 1
            if not count:
                raise ValueError("no sensor samples")
        except (OSError, ValueError) as exc:
            coverage[name] = {"error": str(exc)}
        else:
            coverage[name] = {"first_at": first, "last_at": last, "count": count}
    return coverage
