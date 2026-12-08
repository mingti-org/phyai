"""Official ARX X5 ROS 2 client for the canonical Enactive policy server.

The policy server remains on the GPU host.  This module runs on the robot and
owns only the canonical observation, response validation, and native worker
lifecycle.  ROS 2 stays in an isolated worker so the Enactive environment does
not need to import the system ROS installation.

The separate ARX backend follows the Cobot lifecycle and supports the official
ARX_X5 joint_control_v1 and AC One v2 remote_slave position contracts.
See docs/closed_loop/arx.md for source revisions.
The 14 physical values are [left six joints, left raw gripper, right six joints,
right raw gripper], all in radians. No PiPER geometry or gripper scaling applies.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import signal
import subprocess
import threading
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import yaml

from enactive.core.common import ros
from enactive.core.common.config_loading import load_yaml_mapping
from enactive.core.common.framed_pickle import read_framed_pickle, write_framed_pickle
from enactive.core.config.yaml_io import parse_config_yaml

from .base import EpisodeSpec, SimulatorClientCapabilities
from .canonical import CANONICAL_OBSERVATION_PROTOCOL
from .continuous import (
    CONTINUOUS_SCHEMA_VERSION,
    JOINT_ACTION_FORMAT,
    JOINT_EXECUTION_SEMANTICS,
)
from enactive.runtime.simulator.robot_client_utils import (
    Ros2RobotSimulatorClient,
    require_float_vector as _float_vector,
    require_mapping as _mapping,
    require_positive_float as _positive_float,
    require_strict_keys as _strict_keys,
    require_string_map as _string_map,
    require_string_sequence as _string_sequence,
)


ARX_CONFIG_SCHEMA = "enactive_arx_v1"
ARX_ACTION_DIM = 14
ARX_CAMERA_VIEWS = ("base", "left_wrist", "right_wrist")
ARX_ARMS = ("left", "right")
_SENSOR_KEYS = tuple(f"image:{view}" for view in ARX_CAMERA_VIEWS) + tuple(f"joint:{arm}" for arm in ARX_ARMS)
ARX_JOINT_NAMES = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "gripper")
ARX_DEFAULT_INSTRUCTION = ""
_REPO_ROOT = Path(__file__).resolve().parents[3]
ARX_DEFAULT_CONFIG = _REPO_ROOT / "scripts/configs/robots/arx__x5_2023_bimanual.yaml"



@dataclass(frozen=True)
class ArxConfig:
    setup_script: str
    overlay_setup_scripts: tuple[str, ...]
    worker_python: str
    domain_id: int
    localhost_only: bool
    node_name: str
    image_topics: dict[str, str]
    joint_state_topics: dict[str, str]
    joint_command_topics: dict[str, str]
    joint_names: tuple[str, ...]
    observation_timeout_s: float
    model_hz: float
    publish_hz: float
    enabled_arms: tuple[str, ...]
    robot_model: str
    command_interface: str = "joint_control_v1"
    image_transport: str = "raw"
    startup_ready_position: tuple[float, ...] | None = None
    startup_policy_position: tuple[float, ...] | None = None
    startup_transition_s: float = 2.0
    teaching_interface: str | None = None
    teaching_controller_nodes: dict[str, str] | None = None

    def __post_init__(self) -> None:
        if self.teaching_interface not in {None, "joy", "controller_services"}:
            raise ValueError("arx teaching.interface must be joy or controller_services")
        if self.teaching_interface == "controller_services":
            nodes = self.teaching_controller_nodes or {}
            if set(nodes) != set(ARX_ARMS) or len(set(nodes.values())) != 2 or any(
                not node.startswith("/") for node in nodes.values()
            ):
                raise ValueError("arx teaching.controller_nodes requires distinct absolute left/right nodes")
        elif self.teaching_controller_nodes:
            raise ValueError("arx teaching.controller_nodes requires controller_services")
        if self.command_interface not in {"joint_control_v1", "remote_slave"}:
            raise ValueError("arx control.command_interface must be joint_control_v1 or remote_slave")
        if self.command_interface == "remote_slave" and self.robot_model != "x5_2025":
            raise ValueError("arx remote_slave is supported only for X5 2025 / AC One raw gripper units")
        if self.image_transport not in {"raw", "compressed"}:
            raise ValueError("arx ros.image_transport must be raw or compressed")
        if self.robot_model not in {"x5_2023", "x5_2025"}:
            raise ValueError("arx robot_model must be x5_2023 or x5_2025")
        if not self.setup_script or not self.worker_python or not all(self.overlay_setup_scripts):
            raise ValueError("arx ROS setup script and worker Python must be non-empty")
        if self.domain_id < 0:
            raise ValueError("arx ros.domain_id must be non-negative")
        if self.publish_hz < self.model_hz:
            raise ValueError("arx control.publish_hz must be at least control.model_hz")
        for name, topics in (
            ("image_topics", self.image_topics),
            ("joint_state_topics", self.joint_state_topics),
            ("joint_command_topics", self.joint_command_topics),
        ):
            if len(set(topics.values())) != len(topics) or any(not topic.startswith("/") for topic in topics.values()):
                raise ValueError(f"arx ros.{name} must use distinct absolute topic names")
        if set(self.joint_state_topics.values()) & set(self.joint_command_topics.values()):
            raise ValueError("arx joint feedback and command topics must be disjoint")
        if self.joint_names != ARX_JOINT_NAMES:
            raise ValueError("arx ros.joint_names must match the fixed RobotStatus order: joint1..joint6, gripper")
        if (self.startup_ready_position is None) != (self.startup_policy_position is None):
            raise ValueError("arx startup requires both ready_position and policy_position")
        for pose in (self.startup_ready_position, self.startup_policy_position):
            if pose is not None:
                values = np.asarray(pose)
                if values.shape != (14,) or not np.isfinite(values).all():
                    raise ValueError("arx startup positions must be finite 14D targets")
        if not np.isfinite(self.startup_transition_s) or self.startup_transition_s <= 0:
            raise ValueError("arx startup.transition_s must be positive")
        if (
            not self.enabled_arms
            or len(set(self.enabled_arms)) != len(self.enabled_arms)
            or any(arm not in ARX_ARMS for arm in self.enabled_arms)
        ):
            raise ValueError(f"arx control.enabled_arms must contain unique values from {list(ARX_ARMS)!r}")

    def worker_payload(self) -> dict[str, Any]:
        return {
            "node_name": self.node_name,
            "command_interface": self.command_interface,
            "image_transport": self.image_transport,
            "image_topics": dict(self.image_topics),
            "joint_state_topics": dict(self.joint_state_topics),
            "joint_command_topics": dict(self.joint_command_topics),
            "joint_names": list(self.joint_names),
            "observation_timeout_s": self.observation_timeout_s,
            "model_hz": self.model_hz,
            "publish_hz": self.publish_hz,
            "enabled_arms": list(self.enabled_arms),
            **({
                "teaching_interface": self.teaching_interface,
                "teaching_controller_nodes": self.teaching_controller_nodes,
            } if self.teaching_interface else {}),
        }


def load_arx_config(path: str | Path) -> ArxConfig:
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"arx config does not exist: {config_path}")
    try:
        payload = parse_config_yaml(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid ARX robot YAML {config_path}: {exc}") from exc
    root = _mapping(payload, field="arx config")
    _strict_keys(
        root,
        field="arx config",
        allowed={"schema", "robot_model", "ros", "control", "startup", "teaching"},
    )
    if root.get("schema") != ARX_CONFIG_SCHEMA:
        raise ValueError(f"arx config schema must be {ARX_CONFIG_SCHEMA!r}, got {root.get('schema')!r}")

    ros = _mapping(root.get("ros"), field="arx.ros")
    _strict_keys(
        ros,
        field="arx.ros",
        allowed={
            "setup_script",
            "overlay_setup_scripts",
            "worker_python",
            "domain_id",
            "localhost_only",
            "node_name",
            "image_topics",
            "image_transport",
            "joint_state_topics",
            "joint_command_topics",
            "joint_names",
            "observation_timeout_s",
        },
    )
    control = _mapping(root.get("control"), field="arx.control")
    _strict_keys(
        control,
        field="arx.control",
        allowed={"model_hz", "publish_hz", "enabled_arms", "command_interface"},
    )
    startup = _mapping(root.get("startup", {}), field="arx.startup")
    _strict_keys(startup, field="arx.startup", allowed={"ready_position", "policy_position", "transition_s"})
    teaching = _mapping(root.get("teaching", {}), field="arx.teaching")
    _strict_keys(teaching, field="arx.teaching", allowed={"interface", "controller_nodes"})
    raw_names = ros.get("joint_names", ARX_JOINT_NAMES)
    if isinstance(raw_names, (str, bytes)) or not isinstance(raw_names, Sequence):
        raise ValueError("arx.ros.joint_names must be a sequence")
    joint_names = tuple(str(name).strip() for name in raw_names)
    raw_enabled_arms = control.get("enabled_arms", list(ARX_ARMS))
    if isinstance(raw_enabled_arms, (str, bytes)) or not isinstance(raw_enabled_arms, Sequence):
        raise ValueError("arx.control.enabled_arms must be a sequence")
    enabled_arms = tuple(str(arm).strip().lower() for arm in raw_enabled_arms)
    try:
        domain_id = int(ros.get("domain_id", 0))
    except (TypeError, ValueError) as exc:
        raise ValueError("arx.ros.domain_id must be a non-negative integer") from exc
    localhost_only = ros.get("localhost_only", False)
    if not isinstance(localhost_only, bool):
        raise ValueError("arx.ros.localhost_only must be a boolean")
    return ArxConfig(
        teaching_interface=teaching.get("interface"),
        teaching_controller_nodes=(
            _string_map(teaching["controller_nodes"], field="arx.teaching.controller_nodes", required_keys=ARX_ARMS)
            if "controller_nodes" in teaching else None
        ),
        startup_transition_s=_positive_float(startup.get("transition_s", 2.0), field="arx.startup.transition_s"),
        command_interface=str(control.get("command_interface", "joint_control_v1")),
        image_transport=str(ros.get("image_transport", "raw")),
        startup_ready_position=_float_vector(startup["ready_position"], field="arx.startup.ready_position", length=14) if "ready_position" in startup else None,
        startup_policy_position=_float_vector(startup["policy_position"], field="arx.startup.policy_position", length=14) if "policy_position" in startup else None,
        setup_script=str(ros.get("setup_script") or "/opt/ros/humble/setup.bash").strip(),
        overlay_setup_scripts=_string_sequence(
            ros.get("overlay_setup_scripts", ()),
            field="arx.ros.overlay_setup_scripts",
            allow_empty=True,
        ),
        worker_python=str(ros.get("worker_python") or "/usr/bin/python3").strip(),
        domain_id=domain_id,
        localhost_only=localhost_only,
        node_name=str(ros.get("node_name") or "enactive_arx").strip(),
        image_topics=_string_map(
            ros.get("image_topics"),
            field="arx.ros.image_topics",
            required_keys=ARX_CAMERA_VIEWS,
        ),
        joint_state_topics=_string_map(
            ros.get("joint_state_topics"),
            field="arx.ros.joint_state_topics",
            required_keys=ARX_ARMS,
        ),
        joint_command_topics=_string_map(
            ros.get("joint_command_topics"),
            field="arx.ros.joint_command_topics",
            required_keys=ARX_ARMS,
        ),
        joint_names=joint_names,
        observation_timeout_s=_positive_float(
            ros.get("observation_timeout_s", 15.0),
            field="arx.ros.observation_timeout_s",
        ),
        model_hz=_positive_float(
            control.get("model_hz", 30.0),
            field="arx.control.model_hz",
        ),
        publish_hz=_positive_float(
            control.get("publish_hz", 200.0),
            field="arx.control.publish_hz",
        ),
        enabled_arms=enabled_arms,
        robot_model=str(root.get("robot_model") or ""),
    )


def validate_arx_driver_wiring(config: ArxConfig, driver_path: str | Path) -> None:
    """Check the named-node X5 vendor parameters against the resolved direct client before ROS remapping."""
    if config.command_interface != "joint_control_v1":
        raise ValueError("ARX X5 driver parameter validation requires joint_control_v1")
    driver = load_yaml_mapping(driver_path, label="ARX X5 driver")
    expected_end_type = {"x5_2023": 0, "x5_2025": 2}[config.robot_model]
    for arm, node_name in zip(ARX_ARMS, ("arm_l", "arm_r")):
        matches = [
            node for node in driver
            if isinstance(node, str) and node.startswith("/") and node.rsplit("/", 1)[-1] == node_name
        ]
        if len(matches) != 1:
            raise ValueError(f"{driver_path}: expected one fully qualified {node_name} node")
        node = matches[0]
        source = f"{driver_path}:{node}.ros__parameters"
        params = _mapping(_mapping(driver[node], field=node).get("ros__parameters"), field=source)
        if params.get("arm_control_type") != config.command_interface:
            raise ValueError(f"{source}.arm_control_type must be {config.command_interface!r}")
        end_type = params.get("arm_end_type")
        if type(end_type) is not int or end_type != expected_end_type:
            raise ValueError(f"{source}.arm_end_type must be {expected_end_type} for {config.robot_model}")
        for parameter, expected in (
            ("arm_pub_topic_name", config.joint_state_topics[arm]),
            ("arm_sub_topic_name", config.joint_command_topics[arm]),
        ):
            topic = params.get(parameter)
            if not isinstance(topic, str) or not topic.strip():
                raise ValueError(f"{source}.{parameter} must be a non-empty ROS topic name")
            if topic.startswith("~/"):
                topic = f"{node}/{topic[2:]}"
            elif not topic.startswith("/"):
                topic = f"{node.rsplit('/', 1)[0]}/{topic}"
            if topic != expected:
                raise ValueError(f"{source}.{parameter} resolves to {topic!r}, expected {expected!r}")



class _ArxWorkerProcess:
    def __init__(
        self,
        *,
        python: Path,
        config: ArxConfig,
        motion_enabled: bool,
    ) -> None:
        worker = Path(__file__).with_name("arx_worker.py")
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
        try:
            self.hello = self.request(
                {
                    "command": "start",
                    "config": config.worker_payload(),
                    "motion_enabled": bool(motion_enabled),
                }
            )
        except Exception:
            self.close()
            raise

    def request(self, command: dict[str, Any]) -> dict[str, Any]:
        with self._request_lock:
            process = self._process
            if process.stdin is None:
                raise RuntimeError("arx worker stdin is closed")
            # System ROS and the policy client may use different NumPy versions.
            if "joint_targets" in command:
                command = {**command, "joint_targets": np.asarray(command["joint_targets"]).tolist()}
            write_framed_pickle(process.stdin, command)
            return self._receive()

    def _receive(self) -> dict[str, Any]:
        process = self._process
        if process.stdout is None:
            raise RuntimeError("arx worker stdout is closed")
        try:
            response = read_framed_pickle(process.stdout)
        except EOFError as exc:
            raise RuntimeError(f"arx worker {exc} (returncode={process.poll()})") from exc
        if not isinstance(response, dict):
            raise RuntimeError("arx worker response must be a mapping")
        if not response.get("ok", False):
            detail = str(response.get("traceback") or response.get("error") or "unknown error")
            raise RuntimeError(f"arx worker failed:\n{detail}")
        return response

    def close(self) -> None:
        process = getattr(self, "_process", None)
        if process is None or process.poll() is not None:
            return
        try:
            if process.stdin is not None and process.stdout is not None:
                self.request({"command": "close"})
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


def validate_arx_action_response(
    response: Mapping[str, Any],
    *,
    current_state: Any,
    config: ArxConfig,
    expected_execute_horizon: int | None,
) -> np.ndarray:
    required = {
        "schema_version": CONTINUOUS_SCHEMA_VERSION,
        "control_mode": "continuous",
        "execution_semantics": JOINT_EXECUTION_SEMANTICS,
        "action_format": JOINT_ACTION_FORMAT,
        "action_unit": {},
        "valid_action_dim": ARX_ACTION_DIM,
    }
    for key, expected in required.items():
        if response.get(key) != expected:
            raise ValueError(f"arx requires {key}={expected!r}, got {response.get(key)!r}")
    try:
        horizon = int(response.get("action_horizon"))
        execute_horizon = int(response.get("chunk_execute_horizon"))
    except (TypeError, ValueError) as exc:
        raise ValueError("arx response horizons must be integers") from exc
    if expected_execute_horizon is not None and execute_horizon != int(expected_execute_horizon):
        raise ValueError(
            "arx server did not honor the advertised action execution prefix: "
            f"expected {int(expected_execute_horizon)}, got {execute_horizon}"
        )
    try:
        chunk = np.asarray(response.get("continuous_action"), dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("arx continuous_action must be numeric") from exc
    if chunk.shape != (horizon, ARX_ACTION_DIM):
        raise ValueError(f"arx continuous_action must have shape [{horizon}, {ARX_ACTION_DIM}], got {chunk.shape}")
    if not 1 <= execute_horizon <= horizon or not np.isfinite(chunk).all():
        raise ValueError("arx action chunk has invalid values or execution horizon")
    return _commit_joint_targets(chunk[:execute_horizon], current_state=current_state, config=config)


def _commit_joint_targets(targets: np.ndarray, *, current_state: Any, config: ArxConfig) -> np.ndarray:
    state = np.asarray(current_state, dtype=np.float64).reshape(-1)
    if state.shape != (ARX_ACTION_DIM,) or not np.isfinite(state).all():
        raise ValueError("arx current proprio_state must contain 14 finite values")
    committed = targets.copy()
    for arm_index, arm in enumerate(ARX_ARMS):
        if arm in config.enabled_arms:
            continue
        start = arm_index * 7
        committed[:, start : start + 7] = state[start : start + 7]
    with np.errstate(over="ignore"):
        committed = np.ascontiguousarray(committed, dtype=np.float32)
    if not np.isfinite(committed).all():
        raise ValueError("arx committed targets must be finite in float32")
    return committed


def build_arx_reset_path(
    *,
    current_state: Any,
    startup_state: Any,
    config: ArxConfig,
) -> np.ndarray:
    """Interpolate to the configured startup target over the configured duration."""

    current = np.asarray(current_state, dtype=np.float64).reshape(-1)
    startup = np.asarray(startup_state, dtype=np.float64).reshape(-1)
    if (
        current.shape != (ARX_ACTION_DIM,)
        or startup.shape != (ARX_ACTION_DIM,)
        or not np.isfinite(current).all()
        or not np.isfinite(startup).all()
    ):
        raise ValueError("arx reset requires finite 14-dimensional joint states")
    target = startup.copy()
    for arm_index, arm in enumerate(ARX_ARMS):
        if arm not in config.enabled_arms:
            start = arm_index * 7
            target[start:start + 7] = current[start:start + 7]
    if np.array_equal(current, target):
        return np.empty((0, ARX_ACTION_DIM), dtype=np.float32)
    step_count = max(1, int(np.ceil(config.startup_transition_s * config.model_hz)))
    fractions = np.arange(1, step_count + 1, dtype=np.float64)[:, None] / step_count
    return np.ascontiguousarray(current[None, :] + fractions * (target - current), dtype=np.float32)


class ArxSimulatorClient(Ros2RobotSimulatorClient):
    """Canonical client for a dual-arm ARX X5 robot."""

    name = "arx"
    action_execution_semantics = (JOINT_EXECUTION_SEMANTICS,)
    deliver_stop_response = True
    capabilities = SimulatorClientCapabilities(post_action_observation=True, temporal_action_chunks=True)

    def __init__(
        self,
        *,
        instruction: str,
        config_path: str | Path,
        worker_python: str | Path | None = None,
        max_act_calls: int = 60,
        action_execute_horizon: int | None = None,
        motion_enabled: bool = True,
        worker_factory: Callable[..., Any] = _ArxWorkerProcess,
    ) -> None:
        self.config_path = Path(config_path).expanduser().resolve()
        self.config = load_arx_config(self.config_path)
        raw_python = Path(worker_python or self.config.worker_python).expanduser()
        self.worker_python = raw_python.absolute() if raw_python.is_absolute() else (Path.cwd() / raw_python).absolute()
        self.instruction = str(instruction or "").strip()
        if not self.instruction:
            raise ValueError("arx instruction must not be empty")
        self.max_act_calls = int(max_act_calls)
        self.chunk_execute_horizon = None if action_execute_horizon is None else int(action_execute_horizon)
        self.motion_enabled = bool(motion_enabled)
        self.capabilities = SimulatorClientCapabilities(
            post_action_observation=True,
            temporal_action_chunks=True,
            episode_reset=self.motion_enabled,
            robot_enable=self.motion_enabled and self.config.startup_ready_position is not None,
        )
        if self.max_act_calls <= 0:
            raise ValueError("arx max_act_calls must be positive")
        if self.chunk_execute_horizon is not None and self.chunk_execute_horizon <= 0:
            raise ValueError("arx action_execute_horizon must be positive")
        self._worker_factory = worker_factory
        self._worker_lock = threading.Lock()
        self._worker: Any | None = None
        self._current_spec: EpisodeSpec | None = None
        self._last_state: np.ndarray | None = None
        self._startup_state: np.ndarray | None = None
        self._rtc_feedback_trace: list[dict[str, Any]] = []
        self._calls = 0
        self._action_steps = 0
        self._done = False
        self._stop_reason = ""
        self._instruction_provider = None
        self._instruction_revision = 0
        self._startup_prepared = False
        self._robot_enabled = False

    def _ensure_worker(self) -> Any:
        with self._worker_lock:
            if self._worker is None:
                self._worker = self._worker_factory(
                    python=self.worker_python,
                    config=self.config,
                    motion_enabled=self.motion_enabled,
                )
            return self._worker

    def close(self) -> None:
        with self._worker_lock:
            self._robot_enabled = False
            self._startup_prepared = False
            super().close()

    def reset(self, spec: EpisodeSpec) -> None:
        self._current_spec = spec
        self._reset_rollout_state()
        self._last_state = None
        self._rtc_feedback_trace = []
        self._ensure_worker()
        self.get_observation()

    def prepare_episode(self) -> bool:
        if self.motion_enabled and self.config.startup_ready_position is not None and not self._startup_prepared:
            self._prepare_inference()
            return True
        return False

    def enable_robot(self) -> dict[str, Any]:
        if not self.capabilities.robot_enable:
            return {"ok": False, "message": "当前配置未启用机械臂准备位姿"}
        self._robot_enabled = False
        self._startup_prepared = False
        self._move_to_preparation_pose(self.config.startup_ready_position)
        self._robot_enabled = True
        return {"ok": True, "robot_enabled": True, "message": "使能位姿已发送，可以输入指令并开始推理"}

    def _move_to_preparation_pose(self, target: Sequence[float]) -> int:
        self.get_observation()
        path = build_arx_reset_path(current_state=self._last_state, startup_state=target, config=self.config)
        if len(path):
            result = self._ensure_worker().request({"command": "execute", "joint_targets": path})
            if int(result.get("executed_steps", 0)) != len(path):
                raise RuntimeError("ARX preparation execution was incomplete")
        else:
            self.handle_policy_error()
        self.get_observation()
        return len(path)

    def _prepare_inference(self) -> None:
        if not self._robot_enabled:
            self.enable_robot()
        print("[arx] Moving execution arms to the policy start pose.", flush=True)
        self._move_to_preparation_pose(self.config.startup_policy_position)
        self._startup_state = self._last_state.copy()
        self._startup_prepared = True
        print("[arx] Preparation complete; starting policy control.", flush=True)

    def get_observation(self, *, fresh: bool = False) -> dict[str, Any]:
        """Read the latest snapshot or require new samples from all five streams."""
        self._poll_instruction()
        command: dict[str, Any] = {"command": "observe"}
        if fresh:
            command["fresh"] = True
        response = self._ensure_worker().request(command)
        sensor_timestamps = dict(response.get("sensor_timestamps") or {})
        if fresh:
            requested_at = response.get("observation_requested_at")
            captured_at = response.get("observation_captured_at")
            if (
                not isinstance(requested_at, (int, float)) or not np.isfinite(requested_at)
                or not isinstance(captured_at, (int, float)) or not np.isfinite(captured_at)
                or captured_at <= requested_at
            ):
                raise RuntimeError("arx fresh observation is missing valid request and capture timestamps")
            for key in _SENSOR_KEYS:
                received_at = sensor_timestamps.get(key)
                if (
                    not isinstance(received_at, (int, float)) or not np.isfinite(received_at)
                    or not requested_at < received_at <= captured_at
                ):
                    raise RuntimeError(f"arx fresh observation lacks post-request feedback for {key}")
        raw_images = response.get("images")
        if not isinstance(raw_images, Mapping) or set(raw_images) != set(ARX_CAMERA_VIEWS):
            raise RuntimeError("arx worker must return base/left_wrist/right_wrist images")
        images: dict[str, np.ndarray] = {}
        for name in ARX_CAMERA_VIEWS:
            image = np.asarray(raw_images[name])
            if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8 or image.size == 0:
                raise RuntimeError(f"arx {name} image must be non-empty HxWx3 uint8")
            images[name] = np.ascontiguousarray(image)
        state = np.asarray(response.get("joint_positions"), dtype=np.float32).reshape(-1)
        if state.shape != (ARX_ACTION_DIM,) or not np.isfinite(state).all():
            raise RuntimeError("arx worker must return 14 finite joint positions")
        self._last_state = state.copy()
        if self._startup_state is None:
            self._startup_state = state.copy()
        spec = self._current_spec or self.episodes()[0]
        episode_id = spec.episode_id
        if self._instruction_revision:
            episode_id = f"{episode_id}:cmd-{self._instruction_revision:06d}"
        observation = {
            "rgb": images["base"],
            "rgb_views": images,
            "proprio_state": state,
            "state_xyzyaw": [0.0, 0.0, 0.0, 0.0],
            "wire_protocol": CANONICAL_OBSERVATION_PROTOCOL,
            "instruction": self.instruction,
            "assignment_id": "arx_live",
            "env_id": self.config.robot_model,
            "episode_id": episode_id,
            "scene_id": spec.scene_id,
            "step_id": int(self._calls),
            "task_type": "realworld_manipulation",
            "split": "live",
            "backend": self.name,
            "motion_enabled": self.motion_enabled,
            "enabled_arms": list(self.config.enabled_arms),
            "sensor_timestamps": sensor_timestamps,
        }
        if fresh:
            observation["observation_requested_at"] = requested_at
            observation["observation_captured_at"] = captured_at
        return observation

    def create_rlt_executor(self, *, idle, on_claim, token_file):
        """Build the lease executor for this client and its existing worker."""
        from .arx_rlt import ArxRLTExecutor

        return ArxRLTExecutor(self, idle=idle, on_claim=on_claim, token_file=token_file)

    def rlt_continuation_ready(self) -> bool:
        """Report whether motion has already been enabled through the existing lifecycle."""
        return (
            self.motion_enabled and self._robot_enabled and self._worker is not None
            and not getattr(self, "_rlt_teaching", False)
        )

    def rlt_takeover_supported(self) -> bool:
        return self.config.teaching_interface is not None and set(self.config.enabled_arms) == set(ARX_ARMS)

    def set_rlt_teaching(self, enabled: bool) -> None:
        """Switch the existing ROS worker at a serialized, quiescent boundary."""
        with self._worker_lock:
            if not self.rlt_takeover_supported() or not self.motion_enabled or not self._robot_enabled or self._worker is None:
                raise RuntimeError("ARX teaching requires the enabled bimanual teaching profile")
            if enabled:
                # An unknown worker acknowledgement must keep the policy gate closed.
                self._rlt_teaching = True
            reply = self._worker.request({"command": "set_teaching", "enabled": enabled})
            if reply.get("teaching") is not enabled:
                raise RuntimeError("ARX native worker did not confirm the teaching transition")
            self._rlt_teaching = enabled

    def commit_rlt_prefix(self, targets: np.ndarray) -> np.ndarray:
        """Resolve retained prefix targets in the same robot coordinates as normal execution."""
        if not self.rlt_continuation_ready() or self._last_state is None:
            raise RuntimeError("ARX RLT prefix commitment requires an enabled robot and joint feedback")
        return _commit_joint_targets(targets, current_state=self._last_state, config=self.config)

    def execute_rlt_step(self, target: Any, *, trajectory_id: str, committed: bool = False) -> dict[str, Any]:
        """Commit and execute one absolute 14D target in robot-frame radians."""
        worker = self._worker
        if not self.rlt_continuation_ready() or worker is None:
            raise RuntimeError("ARX RLT execution requires an enabled robot")
        if not isinstance(trajectory_id, str) or not trajectory_id or len(trajectory_id) > 128:
            raise ValueError("ARX trajectory_id must be a nonempty string of at most 128 characters")
        values = np.asarray(target, dtype=np.float64)
        if values.shape != (ARX_ACTION_DIM,) or not np.isfinite(values).all():
            raise ValueError("ARX RLT target must contain 14 finite robot joint positions")
        if self._last_state is None:
            raise RuntimeError("arx cannot commit actions before receiving joint feedback")
        targets = values[None, :].astype(np.float32) if committed else self.commit_rlt_prefix(values[None, :])
        result = worker.request({
            "command": "execute",
            "joint_targets": targets,
            "record_feedback": True,
            "trajectory_id": trajectory_id,
        })
        if result.get("executed_steps") != 1:
            raise RuntimeError("ARX RLT action execution was incomplete")
        if not isinstance(result.get("feedback_trace"), list):
            raise RuntimeError("arx worker must return a feedback_trace list")
        return result

    def quiesce_rlt(self) -> dict[str, Any]:
        """Wait for the worker to retire the current trajectory without publishing."""
        with self._worker_lock:
            if self._worker is not None:
                result = self._worker.request({"command": "quiesce"})
                if result.get("quiescent") is not True:
                    raise RuntimeError("ARX worker did not confirm quiescence")
        return {"ok": True, "quiescent": True}

    def dashboard_initial_instruction(self) -> str:
        return self.instruction

    def reset_episode(self, spec: EpisodeSpec) -> dict[str, Any]:
        if not self.motion_enabled:
            return super().reset_episode(spec)
        if self._startup_state is None:
            raise RuntimeError("arx cannot reset before capturing the startup joint state")

        try:
            self.handle_policy_error()
            reset_steps = self._move_to_preparation_pose(self._startup_state)
            self._reset_rollout_state()
            enabled_mask = np.zeros(ARX_ACTION_DIM, dtype=np.bool_)
            for arm_index, arm in enumerate(ARX_ARMS):
                if arm in self.config.enabled_arms:
                    enabled_mask[arm_index * 7 : (arm_index + 1) * 7] = True
            startup_error = np.abs(self._last_state.astype(np.float64) - self._startup_state.astype(np.float64))
        except Exception as exc:
            try:
                self.handle_policy_error()
            except Exception as hold_exc:
                raise exc from hold_exc
            raise
        return {
            "ok": True,
            "message": "ARX startup pose commands sent",
            "reset_steps": reset_steps,
            "executed_steps": reset_steps,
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
        """Commit the exact float32 joint targets used by execution and RTC conditioning."""
        sliced, _ = super().commit_action_slice(
            result, start=start, count=count, policy_call_complete=policy_call_complete,
        )
        if self._last_state is None:
            raise RuntimeError("arx cannot commit actions before receiving joint feedback")
        committed = validate_arx_action_response(
            sliced, current_state=self._last_state, config=self.config, expected_execute_horizon=None,
        )
        sliced["continuous_action"] = sliced["actions"] = committed
        sliced["action_reference_frame"] = "robot"
        return sliced, committed

    def _execute_joint_targets(self, targets: np.ndarray, *, policy_call_complete: bool) -> None:
        if self.motion_enabled:
            execution = self._ensure_worker().request(
                {"command": "execute", "joint_targets": targets, "record_feedback": True}
            )
            executed = int(execution.get("executed_steps", 0))
            if executed != len(targets):
                raise RuntimeError(f"arx requested {len(targets)} actions, but worker executed {executed}")
            feedback_trace = execution.get("feedback_trace")
            if not isinstance(feedback_trace, list):
                raise RuntimeError("arx worker must return a feedback_trace list")
            for sample in feedback_trace:
                positions = np.asarray(sample["positions"], dtype=np.float32)
                timestamps = {arm: float(sample["timestamps"][arm]) for arm in ARX_ARMS}
                if positions.shape != (ARX_ACTION_DIM,) or not np.isfinite(positions).all():
                    raise RuntimeError("arx worker feedback must contain 14 finite positions")
                if not np.isfinite(list(timestamps.values())).all():
                    raise RuntimeError("arx worker feedback timestamps must be finite")
                self._rtc_feedback_trace.append({
                    "action_step": self._action_steps + int(sample["target_index"]),
                    "positions": positions.tolist(),
                    "timestamps": timestamps,
                })
            self._action_steps += executed
        if policy_call_complete:
            self._calls += 1
        if self._calls >= self.max_act_calls:
            self._done = True
            self._stop_reason = "max_act_calls"

    def execute_committed_action_slice(self, result: dict[str, Any]) -> None:
        if not result.get("_enactive_committed_action_slice", False):
            raise ValueError("arx temporal action slice must be committed before execution")
        self._execute_joint_targets(
            result["continuous_action"],
            policy_call_complete=bool(result.get("_enactive_policy_call_complete", False)),
        )

    def apply_actions(self, result: dict[str, Any]) -> None:
        if result.get("stop", False):
            self.handle_policy_error()
            self._done = True
            self._stop_reason = "model_stop"
            return
        if self._last_state is None:
            raise RuntimeError("arx cannot execute before receiving joint feedback")
        prefix = validate_arx_action_response(
            result,
            current_state=self._last_state,
            config=self.config,
            expected_execute_horizon=self.chunk_execute_horizon,
        )
        self._execute_joint_targets(prefix, policy_call_complete=True)

    def handle_policy_error(self) -> None:
        """Hold the last measured pose; propagate failure to the shared client loop."""
        if self._worker is not None and self.motion_enabled:
            response = self._worker.request({"command": "hold"})
            if not response.get("held", False):
                raise RuntimeError("arx worker did not confirm the hold command")

    def deployment_diagnostics(self) -> dict[str, Any]:
        return {
            "config": str(self.config_path),
            "worker_python": str(self.worker_python),
            "ros_setup_scripts": [
                self.config.setup_script,
                *self.config.overlay_setup_scripts,
            ],
            "robot_model": self.config.robot_model,
            "driver_interface": f"arx_x5_ros2_{self.config.command_interface}",
            "image_transport": self.config.image_transport,
            "startup_preparation": "ready" if self._startup_prepared else ("pending" if self.config.startup_ready_position is not None and self.motion_enabled else "disabled"),
            "ros_domain_id": self.config.domain_id,
            "ros_localhost_only": self.config.localhost_only,
            "motion_enabled": self.motion_enabled,
            "episode_reset": "startup_pose" if self.motion_enabled else "disabled",
            "enabled_arms": list(self.config.enabled_arms),
            "action_dim": ARX_ACTION_DIM,
            "action_dimensions": [
                {
                    "index": arm_index * 7 + joint_index,
                    "name": f"{arm}/{joint_name}",
                    "group": arm,
                    "unit": "rad",
                    "feedback_timestamp_key": arm,
                }
                for arm_index, arm in enumerate(ARX_ARMS)
                for joint_index, joint_name in enumerate(self.config.joint_names)
            ],
            "action_execute_horizon": (
                self.chunk_execute_horizon if self.chunk_execute_horizon is not None else "auto_half"
            ),
            "camera_views": list(ARX_CAMERA_VIEWS),
        }

def build_simulator_client(**options: Any) -> ArxSimulatorClient:
    config_path = str(options.get("env_config") or ARX_DEFAULT_CONFIG).strip()
    worker_python = str(options.get("env_python") or "").strip() or None
    return ArxSimulatorClient(
        instruction=str(options.get("instruction") or ARX_DEFAULT_INSTRUCTION),
        config_path=config_path,
        worker_python=worker_python,
        max_act_calls=int(options.get("max_act_calls", 60)),
        action_execute_horizon=(
            int(options["action_execute_horizon"]) if options.get("action_execute_horizon") is not None else None
        ),
        motion_enabled=bool(options.get("robot_motion_enabled", True)),
    )


__all__ = [
    "ARX_ACTION_DIM",
    "ARX_CAMERA_VIEWS",
    "ARX_CONFIG_SCHEMA",
    "ARX_DEFAULT_CONFIG",
    "ARX_DEFAULT_INSTRUCTION",
    "ArxConfig",
    "ArxSimulatorClient",
    "build_arx_reset_path",
    "build_simulator_client",
    "load_arx_config",
    "validate_arx_action_response",
    "validate_arx_driver_wiring",
]
