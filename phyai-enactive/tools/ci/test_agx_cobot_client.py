from __future__ import annotations

import json
import io
import os
import pickle
import subprocess
import struct
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import json_numpy

from enactive.core.common import ros
from enactive.runtime.client.dashboard import Dashboard
from enactive.runtime.client.deploy import _run_one_episode, run_episodes
from enactive.data.trajectory.studio.kinematics import derive_kinematic_scene
from enactive.core.geometry.robot_kinematics import COBOT_MAGIC_STATE_JOINTS
from enactive.runtime.simulator import SIMULATOR_CLIENTS
from enactive.runtime.simulator.agx_cobot.client import (
    AGX_COBOT_ACTION_DIM,
    AGX_COBOT_DEFAULT_CONFIG,
    AGX_COBOT_DEFAULT_INSTRUCTION,
    AgxCobotSafetyError,
    AgxCobotSimulatorClient,
    _AgxCobotWorkerProcess,
    build_simulator_client,
    load_agx_cobot_config,
    validate_agx_cobot_action_response,
)
from enactive.runtime.simulator.agx_cobot.worker import (
    CobotSafetyError,
    Ros2CobotRuntime,
    limit_per_step_deltas,
    ordered_joint_positions,
    position_limit_violations,
    render_bringup_command,
    select_bringup_commands,
    validate_per_step_deltas,
)
from enactive.runtime.simulator.continuous import (
    CONTINUOUS_SCHEMA_VERSION,
    JOINT_ACTION_FORMAT,
    JOINT_EXECUTION_SEMANTICS,
)
from enactive.runtime.simulator.canonical import CanonicalAdapter


REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_config(
    path: Path,
    *,
    enabled_arms: tuple[str, ...] = ("left", "right"),
    initial_arm_delta: float = 0.5,
    position_limit_mask: tuple[bool, ...] | None = None,
    initial_delta_mode: str | None = None,
    tracking_error_mask: tuple[bool, ...] | None = None,
    wait_for_tracking_convergence: bool | None = None,
    extra_root: str = "",
) -> Path:
    values = ", ".join(["-3.2"] * 6 + ["-0.01"] + ["-3.2"] * 6 + ["-0.01"])
    maxima = ", ".join(["3.2"] * 6 + ["0.12"] + ["3.2"] * 6 + ["0.12"])
    initial = ", ".join(
        [str(initial_arm_delta)] * 6
        + ["0.04"]
        + [str(initial_arm_delta)] * 6
        + ["0.04"]
    )
    deltas = ", ".join(["0.05"] * 6 + ["0.01"] + ["0.05"] * 6 + ["0.01"])
    tracking = ", ".join(["0.35"] * 6 + ["0.05"] + ["0.35"] * 6 + ["0.05"])
    mask_line = ""
    if position_limit_mask is not None:
        mask = ", ".join("true" if value else "false" for value in position_limit_mask)
        mask_line = f"  position_limit_mask: [{mask}]\n"
    initial_mode_line = (
        "" if initial_delta_mode is None else f"  initial_delta_mode: {initial_delta_mode}\n"
    )
    tracking_mask_line = ""
    if tracking_error_mask is not None:
        tracking_mask = ", ".join(
            "true" if value else "false" for value in tracking_error_mask
        )
        tracking_mask_line = f"  tracking_error_mask: [{tracking_mask}]\n"
    tracking_wait_line = (
        ""
        if wait_for_tracking_convergence is None
        else "  wait_for_tracking_convergence: "
        f"{'true' if wait_for_tracking_convergence else 'false'}\n"
    )
    path.write_text(
        f"""schema: enactive_agx_cobot_v1
ros:
  setup_script: /opt/ros/humble/setup.bash
  worker_python: /usr/bin/python3
  domain_id: 222
  localhost_only: true
  node_name: test_agx_cobot
  image_topics:
    base: /base
    left_wrist: /left/image
    right_wrist: /right/image
  joint_state_topics:
    left: /left/state
    right: /right/state
  joint_command_topics:
    left: /left/command
    right: /right/command
  joint_names: [joint1, joint2, joint3, joint4, joint5, joint6, joint7]
  observation_timeout_s: 1.0
  max_sensor_age_s: 1.0
  max_sensor_skew_s: 0.5
control:
  model_hz: 30.0
  publish_hz: 120.0
  enabled_arms: [{", ".join(enabled_arms)}]
  command_offsets: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
safety:
  position_min: [{values}]
  position_max: [{maxima}]
{mask_line}{initial_mode_line}  max_initial_delta: [{initial}]
  max_step_delta: [{deltas}]
  max_tracking_error: [{tracking}]
{tracking_mask_line}{tracking_wait_line}  tracking_timeout_s: 0.25
{extra_root}""",
        encoding="utf-8",
    )
    return path


@dataclass
class _FakeWorker:
    python: Path
    config: Any
    motion_enabled: bool
    requests: list[dict[str, Any]] = field(default_factory=list)
    closed: bool = False

    def __post_init__(self) -> None:
        self.hello = {"ok": True, "motion_enabled": self.motion_enabled}
        self.state = np.zeros(AGX_COBOT_ACTION_DIM, dtype=np.float32)
        self.images = {
            "base": np.full((8, 10, 3), 10, dtype=np.uint8),
            "left_wrist": np.full((8, 10, 3), 20, dtype=np.uint8),
            "right_wrist": np.full((8, 10, 3), 30, dtype=np.uint8),
        }

    def request(self, command: dict[str, Any]) -> dict[str, Any]:
        self.requests.append(command)
        if command["command"] == "observe":
            return {
                "ok": True,
                "images": self.images,
                "joint_positions": self.state,
                "sensor_timestamps": {"test": 1.0},
            }
        if command["command"] == "execute":
            targets = np.asarray(command["joint_targets"], dtype=np.float32)
            initial = self.state.copy()
            self.state = targets[-1].copy()
            result = {"ok": True, "executed_steps": len(targets)}
            if command.get("record_feedback"):
                result["feedback_trace"] = [
                    {
                        "target_index": 0,
                        "positions": initial.tolist(),
                        "timestamps": {"left": 1.0, "right": 1.0},
                    },
                    {
                        "target_index": len(targets),
                        "positions": self.state.tolist(),
                        "timestamps": {"left": 2.0, "right": 2.0},
                    },
                ]
            return result
        if command["command"] == "hold":
            return {"ok": True, "held": self.motion_enabled}
        raise AssertionError(command)

    def close(self) -> None:
        self.closed = True


def _response(*, action_horizon: int = 10, execute_horizon: int = 5) -> dict[str, Any]:
    actions = np.zeros((action_horizon, AGX_COBOT_ACTION_DIM), dtype=np.float32)
    for index in range(action_horizon):
        actions[index, :6] = 0.01 * (index + 1)
        actions[index, 7:13] = -0.01 * (index + 1)
        actions[index, 6] = 0.005
        actions[index, 13] = 0.005
    return {
        "schema_version": CONTINUOUS_SCHEMA_VERSION,
        "control_mode": "continuous",
        "stop": False,
        "action_horizon": action_horizon,
        "valid_action_dim": AGX_COBOT_ACTION_DIM,
        "execution_semantics": JOINT_EXECUTION_SEMANTICS,
        "action_format": JOINT_ACTION_FORMAT,
        "action_reference_frame": "robot",
        "action_unit": {},
        "continuous_action": actions.tolist(),
        "chunk_execute_horizon": execute_horizon,
    }


def _client(
    tmp_path: Path,
    *,
    motion_enabled: bool,
    max_act_calls: int = 5,
    action_execute_horizon: int | None = 5,
) -> AgxCobotSimulatorClient:
    return AgxCobotSimulatorClient(
        instruction=AGX_COBOT_DEFAULT_INSTRUCTION,
        config_path=_write_config(tmp_path / "robot.yaml"),
        worker_python=Path("/usr/bin/python3"),
        max_act_calls=max_act_calls,
        action_execute_horizon=action_execute_horizon,
        motion_enabled=motion_enabled,
        worker_factory=_FakeWorker,
    )


def test_agx_cobot_is_registered_once() -> None:
    assert "agx_cobot" in SIMULATOR_CLIENTS
    assert SIMULATOR_CLIENTS.count("agx_cobot") == 1


def test_agx_cobot_worker_accepts_float32_step_limit_roundoff() -> None:
    maximum_delta = np.full(AGX_COBOT_ACTION_DIM, 0.05, dtype=np.float64)
    values = np.empty((25, AGX_COBOT_ACTION_DIM), dtype=np.float32)
    previous = np.zeros(AGX_COBOT_ACTION_DIM, dtype=np.float32)
    for index in range(values.shape[0]):
        previous = (previous.astype(np.float64) + maximum_delta).astype(np.float32)
        values[index] = previous

    assert np.max(np.diff(values[:, 0].astype(np.float64))) > maximum_delta[0]
    validate_per_step_deltas(
        values.astype(np.float64),
        np.zeros(AGX_COBOT_ACTION_DIM, dtype=np.float64),
        maximum_delta,
        np,
    )


def test_agx_cobot_worker_rejects_material_step_limit_violation() -> None:
    maximum_delta = np.full(AGX_COBOT_ACTION_DIM, 0.05, dtype=np.float64)
    values = np.zeros((2, AGX_COBOT_ACTION_DIM), dtype=np.float64)
    values[1, 3] = 0.05001

    with pytest.raises(ValueError, match=r"step=1 dim=3 delta=0\.05001000 limit=0\.05000000"):
        validate_per_step_deltas(
            values,
            np.zeros(AGX_COBOT_ACTION_DIM, dtype=np.float64),
            maximum_delta,
            np,
        )


def test_agx_cobot_worker_relimits_targets_against_live_feedback() -> None:
    maximum_delta = np.full(AGX_COBOT_ACTION_DIM, 0.05, dtype=np.float64)
    current = np.zeros(AGX_COBOT_ACTION_DIM, dtype=np.float64)
    current[11] = 0.01463644
    values = np.zeros((2, AGX_COBOT_ACTION_DIM), dtype=np.float64)
    values[:, 11] = -0.05

    limited = limit_per_step_deltas(values, current, maximum_delta, np)

    assert limited[0, 11] == pytest.approx(-0.03536356)
    assert limited[1, 11] == pytest.approx(-0.05)
    validate_per_step_deltas(limited, current, maximum_delta, np)


def _feedback_runtime() -> Ros2CobotRuntime:
    runtime = object.__new__(Ros2CobotRuntime)
    runtime.np = np
    runtime.enabled_arms = ("left", "right")
    runtime.config = {
        "joint_names": [f"joint{index}" for index in range(1, 8)],
        "observation_timeout_s": 0.01,
        "max_sensor_age_s": 0.01,
        "max_tracking_error": [0.35] * 6 + [0.05] + [0.35] * 6 + [0.05],
        "tracking_timeout_s": 0.25,
    }
    runtime._condition = threading.Condition()
    runtime._joint_positions = {
        "left": np.zeros(7, dtype=np.float64),
        "right": np.zeros(7, dtype=np.float64),
    }
    now = time.monotonic()
    runtime._received_at = {"joint:left": now, "joint:right": now}
    return runtime


def test_agx_cobot_worker_reports_stale_feedback_separately_from_tracking_error() -> None:
    runtime = _feedback_runtime()
    command_finished_at = time.monotonic()

    with pytest.raises(CobotSafetyError) as raised:
        runtime._joint_feedback_snapshot(
            newer_than=command_finished_at,
            timeout_s=0.001,
            step_index=3,
        )

    message = str(raised.value)
    assert "Cobot joint feedback stale" in message
    assert "phase=after_command step=3" in message
    assert "arms=left,right" in message
    assert "last_feedback_age_s=left:" in message
    assert raised.value.reason == "joint_feedback_stale"
    assert raised.value.joint_indices == tuple(range(AGX_COBOT_ACTION_DIM))


def test_agx_cobot_worker_tracking_error_names_arm_joint_and_values() -> None:
    runtime = _feedback_runtime()
    feedback = np.zeros(AGX_COBOT_ACTION_DIM, dtype=np.float64)
    target = feedback.copy()
    target[1] = 0.4
    target[9] = 0.5
    timestamps = {
        "left": runtime._received_at["joint:left"],
        "right": runtime._received_at["joint:right"],
    }

    with pytest.raises(CobotSafetyError) as raised:
        runtime._raise_tracking_error(
            feedback,
            target,
            timestamps,
            step_index=4,
            tracking_wait_s=0.25,
            feedback_samples=5,
        )

    message = str(raised.value)
    assert "step=4 arm=right joint=joint3" in message
    assert "feedback=0.000000 target=0.500000" in message
    assert "error=0.500000 limit=0.350000" in message
    assert "feedback_age_s=" in message
    assert "tracking_wait_s=0.250 feedback_samples=5" in message
    assert "violations=2" in message
    assert "violating_joints=left/joint2,right/joint3" in message
    assert raised.value.reason == "tracking_error"
    assert raised.value.joint_indices == (1, 9)


def test_agx_cobot_worker_allows_final_target_to_converge_after_first_feedback() -> None:
    runtime = _feedback_runtime()
    runtime._motion_authorized = True
    runtime.motion_enabled = True
    runtime.config.update(
        {
            "position_min": [-1.0] * AGX_COBOT_ACTION_DIM,
            "position_max": [1.0] * AGX_COBOT_ACTION_DIM,
            "max_step_delta": [0.5] * AGX_COBOT_ACTION_DIM,
            "publish_hz": 1_000_000.0,
            "model_hz": 1_000_000.0,
        }
    )
    runtime._publishers = {
        arm: SimpleNamespace(get_subscription_count=lambda: 1)
        for arm in ("left", "right")
    }
    published = []
    runtime._publish = lambda positions: published.append(np.asarray(positions).copy())
    snapshot_calls = []
    target = np.zeros((1, AGX_COBOT_ACTION_DIM), dtype=np.float64)
    target[0, 9] = 0.5
    feedback_sequence = [
        np.zeros(AGX_COBOT_ACTION_DIM),
        np.zeros(AGX_COBOT_ACTION_DIM),
        target[0].copy(),
    ]

    def snapshot(**kwargs):
        snapshot_calls.append(kwargs)
        now = time.monotonic()
        return feedback_sequence.pop(0), {"left": now, "right": now}

    runtime._joint_feedback_snapshot = snapshot

    result = runtime.execute(target, record_feedback=True)

    assert result["executed_steps"] == 1
    assert result["published_commands"] == 1
    assert [sample["target_index"] for sample in result["feedback_trace"]] == [0, 1]
    np.testing.assert_array_equal(result["feedback_trace"][0]["positions"], np.zeros(14))
    np.testing.assert_array_equal(result["feedback_trace"][1]["positions"], target[0])
    assert len(published) == 1
    assert len(snapshot_calls) == 3
    assert isinstance(snapshot_calls[-1]["newer_than"], dict)
    assert snapshot_calls[-1]["step_index"] == 1


def test_agx_cobot_worker_stops_only_after_tracking_timeout() -> None:
    runtime = _feedback_runtime()
    runtime.config["tracking_timeout_s"] = 0.001
    feedback = np.zeros(AGX_COBOT_ACTION_DIM, dtype=np.float64)
    target = feedback.copy()
    target[9] = 0.5

    def lagging_snapshot(**kwargs):
        del kwargs
        time.sleep(0.002)
        now = time.monotonic()
        return feedback.copy(), {"left": now, "right": now}

    runtime._joint_feedback_snapshot = lagging_snapshot

    with pytest.raises(CobotSafetyError) as raised:
        runtime._wait_for_tracking(
            target,
            command_at=time.monotonic(),
            step_index=1,
        )

    message = str(raised.value)
    assert "step=1 arm=right joint=joint3" in message
    assert "tracking_wait_s=" in message
    assert "feedback_samples=1" in message


def test_agx_cobot_worker_can_fail_on_first_fresh_feedback_without_waiting() -> None:
    runtime = _feedback_runtime()
    runtime.config["wait_for_tracking_convergence"] = False
    feedback = np.zeros(AGX_COBOT_ACTION_DIM, dtype=np.float64)
    target = feedback.copy()
    target[9] = 0.5
    snapshot_calls = 0

    def lagging_snapshot(**kwargs):
        nonlocal snapshot_calls
        del kwargs
        snapshot_calls += 1
        now = time.monotonic()
        return feedback.copy(), {"left": now, "right": now}

    runtime._joint_feedback_snapshot = lagging_snapshot

    with pytest.raises(CobotSafetyError, match=r"step=1 arm=right joint=joint3"):
        runtime._wait_for_tracking(
            target,
            command_at=time.monotonic(),
            step_index=1,
        )

    assert snapshot_calls == 1


def test_agx_cobot_tracking_mask_can_exclude_grippers() -> None:
    runtime = _feedback_runtime()
    runtime.config["tracking_error_mask"] = (
        [True] * 6 + [False] + [True] * 6 + [False]
    )
    feedback = np.zeros(AGX_COBOT_ACTION_DIM, dtype=np.float64)
    target = feedback.copy()
    target[[6, 13]] = 1.0

    _, _, violations = runtime._tracking_violations(feedback, target)

    assert violations.size == 0


def test_agx_cobot_parent_shows_safety_error_without_worker_traceback() -> None:
    response = {
        "ok": False,
        "error_kind": "safety",
        "error": "Cobot tracking error: arm=left joint=joint2",
        "safety_issue": {
            "reason": "tracking_error",
            "joint_indices": [1, 9],
        },
        "traceback": "Traceback that must not reach the operator",
    }
    payload = pickle.dumps(response, protocol=pickle.HIGHEST_PROTOCOL)
    process = SimpleNamespace(
        stdout=io.BytesIO(struct.pack(">Q", len(payload)) + payload),
        poll=lambda: None,
    )
    worker = object.__new__(_AgxCobotWorkerProcess)
    worker._process = process

    with pytest.raises(
        AgxCobotSafetyError,
        match=r"^Cobot tracking error: arm=left joint=joint2$",
    ) as raised:
        worker._receive()
    assert raised.value.reason == "tracking_error"
    assert raised.value.joint_indices == (1, 9)


def test_agx_cobot_config_is_strict(tmp_path: Path) -> None:
    config = load_agx_cobot_config(_write_config(tmp_path / "valid.yaml"))
    assert config.model_hz == 30.0
    assert config.tracking_timeout_s == 0.25
    assert config.enabled_arms == ("left", "right")
    assert config.joint_names == tuple(f"joint{index}" for index in range(1, 8))
    assert config.worker_python == "/usr/bin/python3"
    assert config.domain_id == 222
    assert config.localhost_only is True
    assert config.worker_payload()["tracking_timeout_s"] == 0.25
    assert config.worker_payload()["wait_for_tracking_convergence"] is True

    legacy = _write_config(tmp_path / "legacy_without_tracking_timeout.yaml")
    legacy.write_text(
        legacy.read_text(encoding="utf-8").replace(
            "  tracking_timeout_s: 0.25\n",
            "",
        ),
        encoding="utf-8",
    )
    assert load_agx_cobot_config(legacy).tracking_timeout_s == 0.25
    assert config.position_limit_mask == (True,) * AGX_COBOT_ACTION_DIM
    assert config.initial_delta_mode == "chunk_envelope_clip"
    assert config.tracking_error_mask == (True,) * AGX_COBOT_ACTION_DIM
    assert config.wait_for_tracking_convergence is True

    invalid = _write_config(tmp_path / "invalid.yaml", extra_root="unknown: true\n")
    with pytest.raises(ValueError, match="unknown fields"):
        load_agx_cobot_config(invalid)

    invalid_arms = _write_config(
        tmp_path / "invalid_arms.yaml",
        enabled_arms=("right", "right"),
    )
    with pytest.raises(ValueError, match="enabled_arms"):
        load_agx_cobot_config(invalid_arms)

    invalid_timeout = _write_config(tmp_path / "invalid_timeout.yaml")
    invalid_timeout.write_text(
        invalid_timeout.read_text(encoding="utf-8").replace(
            "  tracking_timeout_s: 0.25",
            "  tracking_timeout_s: 0",
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="tracking_timeout_s"):
        load_agx_cobot_config(invalid_timeout)

    invalid_mask = _write_config(
        tmp_path / "invalid_mask.yaml",
        position_limit_mask=(False,) * (AGX_COBOT_ACTION_DIM - 1),
    )
    with pytest.raises(ValueError, match="position_limit_mask"):
        load_agx_cobot_config(invalid_mask)

    invalid_initial_mode = _write_config(
        tmp_path / "invalid_initial_mode.yaml",
        initial_delta_mode="disabled",
    )
    with pytest.raises(ValueError, match="initial_delta_mode"):
        load_agx_cobot_config(invalid_initial_mode)

    invalid_tracking_wait = _write_config(
        tmp_path / "invalid_tracking_wait.yaml"
    )
    invalid_tracking_wait.write_text(
        invalid_tracking_wait.read_text(encoding="utf-8").replace(
            "  tracking_timeout_s: 0.25",
            "  wait_for_tracking_convergence: invalid\n  tracking_timeout_s: 0.25",
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="wait_for_tracking_convergence"):
        load_agx_cobot_config(invalid_tracking_wait)


def test_agx_cobot_worker_loads_ros_environment_from_robot_config(tmp_path: Path) -> None:
    setup = tmp_path / "setup.bash"
    overlay = tmp_path / "overlay.bash"
    setup.write_text("export AMENT_PREFIX_PATH=/opt/ros/test\n", encoding="utf-8")
    overlay.write_text(
        'export AMENT_PREFIX_PATH="$AMENT_PREFIX_PATH:/opt/cobot"\n',
        encoding="utf-8",
    )
    config_path = _write_config(tmp_path / "robot.yaml")
    payload = config_path.read_text(encoding="utf-8").replace(
        "  setup_script: /opt/ros/humble/setup.bash\n",
        f"  setup_script: {setup}\n  overlay_setup_scripts: [{overlay}]\n",
    )
    config_path.write_text(payload, encoding="utf-8")

    config = load_agx_cobot_config(config_path)
    environment = ros.build_environment(
        (config.setup_script, *config.overlay_setup_scripts),
        domain_id=config.domain_id,
        localhost_only=config.localhost_only,
        base_environment={"PATH": "/usr/bin:/bin"},
    )

    assert environment["AMENT_PREFIX_PATH"] == "/opt/ros/test:/opt/cobot"
    assert environment["ROS_DOMAIN_ID"] == "222"
    assert environment["ROS_LOCALHOST_ONLY"] == "1"
    assert environment["PYTHONUNBUFFERED"] == "1"


def test_agx_cobot_uses_repository_robot_config_by_default() -> None:
    client = build_simulator_client(worker_factory=_FakeWorker)

    assert client.config_path == AGX_COBOT_DEFAULT_CONFIG.resolve()
    assert client.worker_python == Path("/usr/bin/python3")


def test_cobot_magic_default_config_matches_hardware_bringup_topics() -> None:
    config = load_agx_cobot_config(
        REPO_ROOT / "scripts/configs/robots/agx_cobot__cobot_magic_2.yaml"
    )

    assert config.domain_id == 0
    assert config.localhost_only is False
    assert config.overlay_setup_scripts == (
        "~/camera_ros/install/setup.bash",
        "~/piper_ros/install/setup.bash",
    )
    assert config.image_topics == {
        "base": "/camera_f/color/image_raw",
        "left_wrist": "/camera_l/color/image_raw",
        "right_wrist": "/camera_r/color/image_raw",
    }
    assert config.joint_state_topics == {
        "left": "/puppet/joint_left",
        "right": "/puppet/joint_right",
    }
    assert config.joint_command_topics == {
        "left": "/joint_left_states",
        "right": "/joint_right_states",
    }
    assert config.joint_names == tuple(f"joint{index}" for index in range(7))
    assert config.position_min[:7] == (-2.65, -0.05, -3.0, -1.78, -1.25, -2.12, -0.01)
    assert config.position_max[:7] == (2.65, 3.18, 0.05, 1.78, 1.25, 2.12, 0.12)
    assert config.position_min[7:] == (-2.65, -0.05, -3.0, -1.78, -1.25, -2.12, -0.01)
    assert config.position_max[7:] == (2.65, 3.18, 0.05, 1.78, 1.25, 2.12, 0.12)
    assert config.max_initial_delta[:7] == (0.65,) * 6 + (0.04,)
    assert config.max_initial_delta[7:] == (0.65,) * 6 + (0.04,)
    assert config.max_tracking_error[:7] == (0.50,) * 6 + (0.05,)
    assert config.max_tracking_error[7:] == (0.50,) * 6 + (0.05,)
    assert config.max_initial_delta[6::7] == (0.04, 0.04)
    assert config.max_step_delta[6::7] == (0.01, 0.01)
    assert config.max_tracking_error[6::7] == (0.05, 0.05)
    assert config.position_min[6::7] == (-0.01, -0.01)
    assert config.position_max[6::7] == (0.12, 0.12)
    assert config.bringup is not None
    assert config.bringup.camera_command == (
        "ros2",
        "launch",
        "orbbec_camera",
        "multi_camera.launch.py",
        "front_serial:=CC1N16200JV",
        "left_serial:=CC1N162014D",
        "right_serial:=CC1N16201L1",
    )
    assert config.bringup.joint_command == (
        "ros2",
        "launch",
        "piper",
        "start_two_piper.launch.py",
        "auto_enable:={motion_enabled}",
    )


def test_cobot_magic_mingti_config_matches_dual_arm_execution_contract() -> None:
    config = load_agx_cobot_config(
        REPO_ROOT
        / "scripts/configs/robots/agx_cobot__cobot_magic_2_mingti_compat.yaml"
    )

    assert config.enabled_arms == ("left", "right")
    assert config.model_hz == 30.0
    assert config.publish_hz == 30.0
    assert config.initial_delta_mode == "first_target_clip"
    assert config.position_limit_mask == (False,) * 6 + (True,) + (False,) * 6 + (True,)
    assert config.position_min[6] == 0.0
    assert config.position_min[13] == 0.0
    assert config.position_max[6] == 0.1
    assert config.position_max[13] == 0.1
    assert config.max_initial_delta[:7] == (0.35,) * 6 + (0.04,)
    assert config.max_initial_delta[7:14] == (0.35,) * 6 + (0.04,)
    assert config.max_step_delta[:7] == (0.05,) * 6 + (0.01,)
    assert config.max_step_delta[7:14] == (0.05,) * 6 + (0.01,)
    assert config.max_tracking_error[:6] == (0.35,) * 6
    assert config.max_tracking_error[7:13] == (0.35,) * 6
    assert config.max_tracking_error[6::7] == (0.05, 0.05)
    assert config.tracking_error_mask == (True,) * 6 + (False,) + (True,) * 6 + (False,)
    assert config.wait_for_tracking_convergence is False


def test_cobot_magic_gripper_tracking_config_matches_deployment_contract() -> None:
    config = load_agx_cobot_config(
        REPO_ROOT
        / "scripts/configs/robots/agx_cobot__cobot_magic_2_gripper_tracking.yaml"
    )

    assert config.enabled_arms == ("left", "right")
    assert config.model_hz == 30.0
    assert config.publish_hz == 30.0
    assert config.initial_delta_mode == "first_target_clip"
    assert config.position_limit_mask == (False,) * 6 + (True,) + (False,) * 6 + (True,)
    assert config.position_min[6::7] == (-0.01, -0.01)
    assert config.position_max[6::7] == (0.12, 0.12)
    assert config.max_initial_delta[:7] == (0.35,) * 6 + (0.04,)
    assert config.max_initial_delta[7:14] == (0.35,) * 6 + (0.04,)
    assert config.max_step_delta[:7] == (0.05,) * 6 + (0.01,)
    assert config.max_step_delta[7:14] == (0.05,) * 6 + (0.01,)
    assert config.max_tracking_error[:6] == (0.35,) * 6
    assert config.max_tracking_error[7:13] == (0.35,) * 6
    assert config.max_tracking_error[6::7] == (0.05, 0.05)
    assert config.tracking_error_mask == (False,) * 6 + (True,) + (False,) * 6 + (True,)
    assert config.wait_for_tracking_convergence is True

    feedback = np.zeros(AGX_COBOT_ACTION_DIM, dtype=np.float64)
    feedback[13] = -0.0001
    validated = validate_agx_cobot_action_response(
        _response(),
        current_state=feedback,
        config=config,
        expected_execute_horizon=5,
    )
    assert validated.shape == (5, AGX_COBOT_ACTION_DIM)


def test_agx_cobot_launchers_keep_deployment_values_external() -> None:
    tunnel = (
        REPO_ROOT / "scripts/entrypoints/realworld/start_policy_tunnel.sh"
    ).read_text(encoding="utf-8")
    client = (
        REPO_ROOT / "scripts/entrypoints/realworld/start_agx_cobot_client.sh"
    ).read_text(encoding="utf-8")

    assert 'SSH_TARGET="${ENACTIVE_POLICY_SSH_TARGET:-}"' in tunnel
    assert "--disable-motion" in client
    assert "--enable-motion" not in client
    assert "--enable-rtc" not in client
    assert "coffee_new" not in client
    assert "ENACTIVE_ACTION_EXECUTE_HORIZON" in client
    assert "ENACTIVE_ACTION_CHUNKING" in client
    assert "ENACTIVE_RTC_STRATEGY" in client


def test_agx_cobot_launcher_defaults_to_motion_with_explicit_opt_out(
    tmp_path: Path,
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    capture = tmp_path / "args.txt"
    enactive = bin_dir / "enactive"
    enactive.write_text(
        '#!/usr/bin/env bash\nprintf "%s\\n" "$@" > "$ENACTIVE_CAPTURE_ARGS"\n',
        encoding="utf-8",
    )
    enactive.chmod(0o755)
    (bin_dir / "python").symlink_to(sys.executable)
    curl = bin_dir / "curl"
    curl.write_text(
        "#!/usr/bin/env bash\nprintf '%s\\n' '{\"checkpoint\":\"fixture\"}'\n",
        encoding="utf-8",
    )
    curl.chmod(0o755)
    launcher = REPO_ROOT / "scripts/entrypoints/realworld/start_agx_cobot_client.sh"
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "XDG_RUNTIME_DIR": str(tmp_path),
        "ENACTIVE_CLIENT_BIN": str(enactive),
        "ENACTIVE_CAPTURE_ARGS": str(capture),
        "ENACTIVE_AGX_COBOT_OUTPUT": str(tmp_path / "output"),
    }

    subprocess.run([str(launcher)], cwd=REPO_ROOT, env=env, check=True)
    default_args = capture.read_text(encoding="utf-8").splitlines()
    assert "--disable-motion" not in default_args
    assert default_args[default_args.index("--action-execute-horizon") + 1] == "22"
    assert default_args[default_args.index("--action-chunking") + 1] == "auto"
    assert default_args[default_args.index("--rtc-strategy") + 1] == "auto"

    subprocess.run(
        [str(launcher), "--disable-motion"],
        cwd=REPO_ROOT,
        env=env,
        check=True,
    )
    disabled_args = capture.read_text(encoding="utf-8").splitlines()
    assert disabled_args.count("--disable-motion") == 1


def test_agx_cobot_defaults_to_motion_enabled(tmp_path: Path) -> None:
    from scripts.entrypoints.realworld.deploy_client import _build_parser

    parser = _build_parser()
    assert parser.parse_args(["--backend", "agx_cobot"]).disable_motion is False
    assert (
        parser.parse_args(["--backend", "agx_cobot", "--disable-motion"]).disable_motion
        is True
    )

    config_path = _write_config(tmp_path / "agx.yaml")
    client = AgxCobotSimulatorClient(
        instruction="move",
        config_path=config_path,
        worker_python=sys.executable,
    )
    assert client.motion_enabled is True
    assert client.capabilities.episode_reset is True

    built = build_simulator_client(
        instruction="move",
        env_config=config_path,
        env_python=sys.executable,
    )
    assert built.motion_enabled is True
    assert built.capabilities.episode_reset is True

    observation_only = build_simulator_client(
        instruction="move",
        env_config=config_path,
        env_python=sys.executable,
        robot_motion_enabled=False,
    )
    assert observation_only.motion_enabled is False
    assert observation_only.capabilities.episode_reset is False


def test_agx_cobot_auto_bringup_only_selects_fully_absent_groups() -> None:
    config = {
        "bringup": {
            "camera_command": ["ros2", "launch", "camera", "three.launch.py"],
            "joint_command": [
                "ros2",
                "launch",
                "piper",
                "two.launch.py",
                "auto_enable:={motion_enabled}",
            ],
        },
        "image_topics": {
            "base": "/base",
            "left_wrist": "/left/image",
            "right_wrist": "/right/image",
        },
        "joint_state_topics": {
            "left": "/left/state",
            "right": "/right/state",
        },
    }
    no_publishers = {topic: 0 for topic in ("/base", "/left/image", "/right/image", "/left/state", "/right/state")}

    selected = select_bringup_commands(
        config,
        missing_images=("base", "left_wrist", "right_wrist"),
        missing_joints=("left", "right"),
        publisher_counts=no_publishers,
    )
    assert set(selected) == {"cameras", "joints"}

    partial = select_bringup_commands(
        config,
        missing_images=("left_wrist",),
        missing_joints=("left", "right"),
        publisher_counts={**no_publishers, "/left/state": 1},
    )
    assert partial == {}
    assert render_bringup_command(selected["joints"], False)[-1] == "auto_enable:=false"
    assert render_bringup_command(selected["joints"], True)[-1] == "auto_enable:=true"


@pytest.mark.parametrize("encoding", ["rgb8", "bgr8", "rgba8", "bgra8", "mono8"])
def test_agx_camera_topics_keep_role_pixels_through_callbacks_and_canonical(
    tmp_path: Path, monkeypatch, encoding: str,
) -> None:
    # Only the ROS transport is replaced. Production subscription closures,
    # decoding, snapshot assembly, client payload and receiver all execute.
    subscriptions = {}
    node = SimpleNamespace(
        create_subscription=lambda _type, topic, callback, _qos, **_kw: subscriptions.setdefault(topic, callback),
        create_publisher=lambda *_args: SimpleNamespace(),
        destroy_node=lambda: None,
    )
    executor = SimpleNamespace(add_node=lambda _node: None, spin=lambda: None, shutdown=lambda **_kw: None)
    modules = {
        "rclpy": SimpleNamespace(init=lambda **_kw: None, create_node=lambda _name: node, ok=lambda: False),
        "rclpy.executors": SimpleNamespace(MultiThreadedExecutor=lambda **_kw: executor),
        "rclpy.callback_groups": SimpleNamespace(MutuallyExclusiveCallbackGroup=object),
        "rclpy.qos": SimpleNamespace(qos_profile_sensor_data=object()),
        "sensor_msgs.msg": SimpleNamespace(Image=object, JointState=object),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    client = _client(tmp_path, motion_enabled=False)
    runtime = Ros2CobotRuntime(client.config.worker_payload(), False, np)
    expected = {}
    try:
        rows, cols, channels = np.indices((8, 10, 3))
        for index, view in enumerate(("right_wrist", "base", "left_wrist")):
            rgb = (rows * 13 + cols * 3 + channels * 31 + index * 59).astype(np.uint8)
            if encoding == "mono8":
                rgb = np.repeat(rgb[..., :1], 3, axis=-1)
            expected[view] = rgb
            packed = rgb[..., ::-1] if encoding.startswith("bgr") else rgb
            if encoding.endswith("a8"):
                packed = np.concatenate((packed, np.full((8, 10, 1), 255, dtype=np.uint8)), axis=-1)
            elif encoding == "mono8":
                packed = packed[..., :1]
            # Include row padding, which must not become pixels or shift rows.
            padded = np.pad(packed.reshape(8, -1), ((0, 0), (0, 7)), constant_values=231)
            subscriptions[client.config.image_topics[view]](SimpleNamespace(
                encoding=encoding, height=8, width=10, step=padded.shape[1], data=padded.tobytes(),
            ))
        for topic in client.config.joint_state_topics.values():
            subscriptions[topic](SimpleNamespace(name=list(client.config.joint_names), position=[0.0] * 7))
        client._worker = SimpleNamespace(request=lambda _command: runtime.observe())
        payload = {"observation": client.get_observation()}
        observation = CanonicalAdapter(debug_dir_fallback=tmp_path).parse_request(
            json_numpy.loads(json_numpy.dumps(payload))
        )
        np.testing.assert_array_equal(observation.rgb, expected["base"])
        assert set(observation.rgb_views) == set(expected)
        for view, rgb in expected.items():
            np.testing.assert_array_equal(observation.rgb_views[view], rgb)
    finally:
        runtime.close()


def test_agx_cobot_observation_matches_training_views_and_joint_contract(tmp_path: Path) -> None:
    client = _client(tmp_path, motion_enabled=False)
    spec = client.episodes()[0]
    client.reset(spec)
    observation = client.get_observation()

    assert set(observation["rgb_views"]) == {"base", "left_wrist", "right_wrist"}
    assert observation["rgb"].shape == (8, 10, 3)
    assert observation["proprio_state"].shape == (AGX_COBOT_ACTION_DIM,)
    assert observation["motion_enabled"] is False
    assert observation["manipulation_capabilities"]["grasp_macros"] is False
    assert "gripper_command" not in observation["manipulation_capabilities"]
    live_scene = observation["manipulation_scene"]
    assert live_scene["schema_version"] == "enactive_live_articulation_v1"
    assert len(live_scene["articulation_points"]) == 15
    assert len(live_scene["articulation_edges"]) == 14
    assert live_scene["articulation_joint_indices"] == [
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
    ]
    assert live_scene["joint_issues"] == []
    assert [item["id"] for item in live_scene["end_effectors"]] == [
        "left_eef",
        "right_eef",
    ]
    capabilities = client.prepare_observation_for_act(observation)["client_capabilities"]
    assert capabilities["execution_semantics"] == [JOINT_EXECUTION_SEMANTICS]
    assert capabilities["chunk_execute_horizon"] == 5
    assert "manipulation_scene" not in client.prepare_observation_for_act(observation)

    studio_scene = derive_kinematic_scene(
        {"observation.state": observation["proprio_state"][None, :]},
        features={
            "observation.state": {
                "names": [list(COBOT_MAGIC_STATE_JOINTS)],
            }
        },
        robot_type="cobot_magic",
    )
    assert len(studio_scene.articulations) == 1
    np.testing.assert_allclose(
        live_scene["articulation_points"],
        studio_scene.articulations[0].points[0],
        atol=1e-8,
    )
    assert live_scene["articulation_edges"] == [
        list(edge) for edge in studio_scene.articulations[0].edges
    ]
    client.close()


def test_agx_cobot_safety_issue_marks_joint_until_successful_execution(
    tmp_path: Path,
) -> None:
    client = _client(tmp_path, motion_enabled=True)
    spec = client.episodes()[0]
    client.reset(spec)
    observation = client.get_observation()
    assert client._last_state is not None
    client._last_state[9] = 3.3

    with pytest.raises(AgxCobotSafetyError, match="out-of-range joint feedback"):
        client.apply_actions(_response())

    assert observation["manipulation_scene"]["joint_issues"] == [
        {
            "joint_index": 9,
            "joint_label": "right/joint3",
            "reason": "position_limit",
        }
    ]

    client._last_state[9] = 0.0
    client.apply_actions(_response())
    recovered = client.get_observation()
    assert recovered["manipulation_scene"]["joint_issues"] == []
    client.close()


def test_agx_cobot_backend_owns_the_training_task_default(tmp_path: Path) -> None:
    client = build_simulator_client(
        env_config=_write_config(tmp_path / "robot.yaml"),
        instruction="",
    )

    assert client.episodes()[0].instruction == "Place the red cube on the green cube."
    assert client.dashboard_initial_instruction() == AGX_COBOT_DEFAULT_INSTRUCTION


def test_agx_cobot_observation_only_mode_never_publishes_actions(tmp_path: Path) -> None:
    client = _client(tmp_path, motion_enabled=False)
    assert client.capabilities.episode_reset is False
    client.reset(client.episodes()[0])
    client.apply_actions(_response())
    worker = client._worker
    assert worker is not None
    assert [request["command"] for request in worker.requests].count("execute") == 0
    assert client.termination_info()["action_steps"] == 0
    client.close()


def test_agx_cobot_dashboard_reset_returns_to_lifecycle_startup_pose(tmp_path: Path) -> None:
    client = _client(tmp_path, motion_enabled=True)
    spec = client.episodes()[0]
    client.reset(spec)
    assert client.capabilities.episode_reset is True
    worker = client._worker
    assert worker is not None

    moved = np.asarray(
        [0.12, -0.08, 0.03, -0.06, 0.11, -0.02, 0.025] * 2,
        dtype=np.float32,
    )
    worker.state = moved.copy()
    client.reset(spec)
    client._calls = 4
    client._action_steps = 100

    info = client.reset_episode(spec)

    assert info == {
        "ok": True,
        "message": "Cobot returned to the client startup pose",
        "reset_steps": 3,
        "executed_steps": 3,
        "max_startup_error": 0.0,
    }
    execute = [request for request in worker.requests if request["command"] == "execute"][-1]
    path = np.asarray(execute["joint_targets"], dtype=np.float64)
    maximum_delta = np.asarray(client.config.max_step_delta, dtype=np.float64)
    deltas = np.abs(np.diff(np.concatenate((moved[None, :], path), axis=0), axis=0))
    assert np.all(deltas <= maximum_delta[None, :] + 1e-6)
    np.testing.assert_allclose(path[-1], np.zeros(AGX_COBOT_ACTION_DIM), atol=1e-7)
    np.testing.assert_allclose(worker.state, np.zeros(AGX_COBOT_ACTION_DIM), atol=1e-7)
    assert client.termination_info()["act_calls"] == 0
    assert client.termination_info()["action_steps"] == 0
    client.close()


def test_agx_cobot_dashboard_reset_rejects_untracked_startup_pose(tmp_path: Path) -> None:
    @dataclass
    class NonTrackingWorker(_FakeWorker):
        def request(self, command: dict[str, Any]) -> dict[str, Any]:
            if command["command"] != "execute":
                return super().request(command)
            self.requests.append(command)
            return {
                "ok": True,
                "executed_steps": len(command["joint_targets"]),
            }

    client = AgxCobotSimulatorClient(
        instruction=AGX_COBOT_DEFAULT_INSTRUCTION,
        config_path=_write_config(tmp_path / "robot.yaml"),
        worker_python=Path("/usr/bin/python3"),
        motion_enabled=True,
        worker_factory=NonTrackingWorker,
    )
    spec = client.episodes()[0]
    client.reset(spec)
    worker = client._worker
    assert worker is not None
    worker.state = np.asarray([0.8] * 6 + [0.08] + [0.8] * 6 + [0.08], dtype=np.float32)

    with pytest.raises(
        RuntimeError,
        match=(
            r"arm=left joint=joint1 feedback=0\.800000 target=0\.000000 "
            r"error=0\.800000 limit=0\.350000"
        ),
    ):
        client.reset_episode(spec)

    commands = [request["command"] for request in worker.requests]
    assert commands[-1] == "hold"
    assert commands.count("execute") == 1
    client.close()


def test_agx_cobot_dashboard_reset_holds_disabled_arm_at_live_feedback(tmp_path: Path) -> None:
    client = AgxCobotSimulatorClient(
        instruction=AGX_COBOT_DEFAULT_INSTRUCTION,
        config_path=_write_config(tmp_path / "right_only.yaml", enabled_arms=("right",)),
        worker_python=Path("/usr/bin/python3"),
        motion_enabled=True,
        worker_factory=_FakeWorker,
    )
    spec = client.episodes()[0]
    client.reset(spec)
    worker = client._worker
    assert worker is not None
    moved = np.asarray([0.04] * 6 + [0.01] + [-0.12] * 6 + [0.03], dtype=np.float32)
    worker.state = moved.copy()

    client.reset_episode(spec)

    execute = [request for request in worker.requests if request["command"] == "execute"][-1]
    path = np.asarray(execute["joint_targets"], dtype=np.float64)
    np.testing.assert_allclose(
        path[:, :7],
        np.repeat(moved[None, :7], repeats=path.shape[0], axis=0),
        atol=1e-7,
    )
    np.testing.assert_allclose(path[-1, 7:], np.zeros(7), atol=1e-7)
    client.close()


def test_agx_cobot_executes_only_the_advertised_safe_prefix(tmp_path: Path) -> None:
    client = _client(tmp_path, motion_enabled=True)
    client.reset(client.episodes()[0])
    client.apply_actions(_response())
    worker = client._worker
    execute = [request for request in worker.requests if request["command"] == "execute"]
    assert len(execute) == 1
    assert np.asarray(execute[0]["joint_targets"]).shape == (5, AGX_COBOT_ACTION_DIM)
    assert client.termination_info()["action_steps"] == 5
    client.close()


def test_agx_cobot_auto_mode_accepts_server_resolved_half_of_h50(tmp_path: Path) -> None:
    client = _client(
        tmp_path,
        motion_enabled=True,
        action_execute_horizon=None,
    )
    client.reset(client.episodes()[0])
    prepared = client.prepare_observation_for_act(client.get_observation())
    assert "chunk_execute_horizon" not in prepared["client_capabilities"]

    client.apply_actions(_response(action_horizon=50, execute_horizon=25))

    worker = client._worker
    assert worker is not None
    execute = [request for request in worker.requests if request["command"] == "execute"]
    assert np.asarray(execute[0]["joint_targets"]).shape == (25, AGX_COBOT_ACTION_DIM)
    assert client.termination_info()["action_steps"] == 25
    client.close()


def test_agx_cobot_rejects_hidden_prefix_and_clamps_unsafe_targets(tmp_path: Path) -> None:
    config = load_agx_cobot_config(_write_config(tmp_path / "robot.yaml"))
    with pytest.raises(ValueError, match="did not honor"):
        validate_agx_cobot_action_response(
            _response(execute_horizon=10),
            current_state=np.zeros(AGX_COBOT_ACTION_DIM),
            config=config,
            expected_execute_horizon=5,
        )

    unsafe = _response()
    for target in unsafe["continuous_action"]:
        target[0] = 10.0
    limited = validate_agx_cobot_action_response(
        unsafe,
        current_state=np.zeros(AGX_COBOT_ACTION_DIM),
        config=config,
        expected_execute_horizon=5,
    )
    np.testing.assert_allclose(limited[:, 0], [0.05, 0.10, 0.15, 0.20, 0.25])

    out_of_range_state = np.zeros(AGX_COBOT_ACTION_DIM)
    out_of_range_state[6] = 1.0
    with pytest.raises(ValueError, match="joint order and units"):
        validate_agx_cobot_action_response(
            _response(),
            current_state=out_of_range_state,
            config=config,
            expected_execute_horizon=5,
        )


def test_position_limits_tolerate_float32_boundary_rounding() -> None:
    minimum = np.asarray([-0.05], dtype=np.float64)
    maximum = np.asarray([0.05], dtype=np.float64)
    mask = np.asarray([True])
    rounded_boundary = np.asarray([np.float32(-0.05)], dtype=np.float64)

    assert not position_limit_violations(
        rounded_boundary, minimum, maximum, mask, np
    ).any()
    assert position_limit_violations(
        np.asarray([-0.05001]), minimum, maximum, mask, np
    ).any()


def test_agx_cobot_position_limit_mask_matches_mingti_arm_behavior(tmp_path: Path) -> None:
    mask = (False,) * 6 + (True,) + (False,) * 6 + (True,)
    config = load_agx_cobot_config(
        _write_config(
            tmp_path / "mingti_limits.yaml",
            enabled_arms=("right",),
            position_limit_mask=mask,
            initial_delta_mode="first_target_clip",
        )
    )
    state = np.zeros(AGX_COBOT_ACTION_DIM, dtype=np.float64)
    state[7] = 4.0
    response = _response()
    for target in response["continuous_action"]:
        target[7] = 4.2

    limited = validate_agx_cobot_action_response(
        response,
        current_state=state,
        config=config,
        expected_execute_horizon=5,
    )

    np.testing.assert_allclose(limited[:, 7], [4.05, 4.10, 4.15, 4.20, 4.20])
    gripper_outside = state.copy()
    gripper_outside[13] = 0.2
    with pytest.raises(ValueError, match="joint order and units"):
        validate_agx_cobot_action_response(
            response,
            current_state=gripper_outside,
            config=config,
            expected_execute_horizon=5,
        )

    violations = position_limit_violations(
        np.asarray([4.0] * 6 + [0.2] + [4.0] * 6 + [0.2]),
        np.asarray(config.position_min),
        np.asarray(config.position_max),
        np.asarray(config.position_limit_mask),
        np,
    )
    assert np.flatnonzero(violations).tolist() == [6, 13]

    first_target_config = load_agx_cobot_config(
        _write_config(
            tmp_path / "first_target_clip.yaml",
            enabled_arms=("right",),
            initial_arm_delta=0.02,
            position_limit_mask=mask,
            initial_delta_mode="first_target_clip",
        )
    )
    first_target_jump = _response()
    first_target_jump["continuous_action"][0][7] = 1.0
    first_target_limited = validate_agx_cobot_action_response(
        first_target_jump,
        current_state=np.zeros(AGX_COBOT_ACTION_DIM),
        config=first_target_config,
        expected_execute_horizon=5,
    )
    assert first_target_limited[0, 7] == pytest.approx(0.02)


def test_agx_cobot_mingti_first_target_mode_does_not_envelope_the_chunk(
    tmp_path: Path,
) -> None:
    mask = (False,) * 6 + (True,) + (False,) * 6 + (True,)
    config = load_agx_cobot_config(
        _write_config(
            tmp_path / "mingti_first_target.yaml",
            enabled_arms=("right",),
            initial_arm_delta=0.35,
            position_limit_mask=mask,
            initial_delta_mode="first_target_clip",
        )
    )
    response = _response(action_horizon=10, execute_horizon=10)
    response["continuous_action"][0][7] = 0.01
    for target in response["continuous_action"][1:]:
        target[7] = 1.0

    limited = validate_agx_cobot_action_response(
        response,
        current_state=np.zeros(AGX_COBOT_ACTION_DIM),
        config=config,
        expected_execute_horizon=10,
    )

    np.testing.assert_allclose(
        limited[:, 7],
        [0.01, 0.06, 0.11, 0.16, 0.21, 0.26, 0.31, 0.36, 0.41, 0.46],
        atol=1e-6,
    )


def test_agx_cobot_disabled_arm_is_held_at_live_feedback(tmp_path: Path) -> None:
    config = load_agx_cobot_config(
        _write_config(tmp_path / "right_only.yaml", enabled_arms=("right",))
    )
    state = np.asarray(
        [0.1, -0.1, 0.2, -0.2, 0.4, -0.3, 0.05] + [0.0] * 7,
        dtype=np.float64,
    )
    response = _response()
    response["continuous_action"][0][4] = 0.0

    prefix = validate_agx_cobot_action_response(
        response,
        current_state=state,
        config=config,
        expected_execute_horizon=5,
    )

    np.testing.assert_allclose(
        prefix[:, :7],
        np.repeat(state[None, :7], repeats=prefix.shape[0], axis=0),
    )
    assert not np.allclose(prefix[:, 7:], state[None, 7:])


def test_agx_cobot_rate_limits_absolute_targets_without_changing_their_semantics(
    tmp_path: Path,
) -> None:
    config = load_agx_cobot_config(_write_config(tmp_path / "both_arms.yaml"))
    state = np.zeros(AGX_COBOT_ACTION_DIM, dtype=np.float64)
    state[4] = 0.42
    response = _response()
    for target in response["continuous_action"]:
        target[4] = 0.0

    prefix = validate_agx_cobot_action_response(
        response,
        current_state=state,
        config=config,
        expected_execute_horizon=5,
    )

    np.testing.assert_allclose(prefix[:, 4], [0.37, 0.32, 0.27, 0.22, 0.17])
    assert prefix[-1, 4] > 0.0


def test_agx_cobot_clamps_chunk_to_per_joint_initial_safety_envelope(
    tmp_path: Path,
) -> None:
    config = load_agx_cobot_config(
        _write_config(
            tmp_path / "initial_envelope.yaml",
            initial_arm_delta=0.35,
        )
    )
    state = np.zeros(AGX_COBOT_ACTION_DIM, dtype=np.float64)
    state[4] = 0.495568
    response = _response(action_horizon=50, execute_horizon=25)
    for target in response["continuous_action"]:
        target[4] = 0.082686

    prefix = validate_agx_cobot_action_response(
        response,
        current_state=state,
        config=config,
        expected_execute_horizon=25,
    )

    np.testing.assert_allclose(
        prefix[:7, 4],
        [0.445568, 0.395568, 0.345568, 0.295568, 0.245568, 0.195568, 0.145568],
        atol=1e-7,
    )
    np.testing.assert_allclose(prefix[7:, 4], 0.145568, atol=1e-7)


def test_agx_cobot_rtc_executes_the_exact_committed_safe_prefix(
    tmp_path: Path,
) -> None:
    client = _client(tmp_path, motion_enabled=True)
    client.reset(client.episodes()[0])
    response = _response(action_horizon=10, execute_horizon=5)
    for target in response["continuous_action"][5:7]:
        target[4] = 10.0

    committed, action_prefix = client.commit_action_slice(
        response,
        start=5,
        count=2,
        policy_call_complete=False,
    )
    client.execute_committed_action_slice(committed)

    worker = client._worker
    assert worker is not None
    execute = [request for request in worker.requests if request["command"] == "execute"]
    assert len(execute) == 1
    executed = np.asarray(execute[0]["joint_targets"], dtype=np.float32)
    np.testing.assert_array_equal(executed, action_prefix)
    np.testing.assert_allclose(action_prefix[:, 4], [0.05, 0.10], atol=1e-7)
    assert execute[0]["record_feedback"] is True
    feedback = client.rtc_feedback_trace()
    assert [sample["action_step"] for sample in feedback] == [0, 2]
    np.testing.assert_array_equal(feedback[-1]["positions"], action_prefix[-1])
    client.close()


class _FakePolicyServer:
    url = "http://127.0.0.1:9998/act"

    def act(self, observation: dict[str, Any]) -> dict[str, Any]:
        assert observation["client_capabilities"]["execution_semantics"] == [JOINT_EXECUTION_SEMANTICS]
        return _response()

    def end_episode(self, **kwargs: Any) -> None:
        del kwargs


def test_agx_cobot_uses_shared_client_loop_end_to_end(tmp_path: Path) -> None:
    client = _client(tmp_path, motion_enabled=True, max_act_calls=1)
    summary = run_episodes(
        client,
        _FakePolicyServer(),
        tmp_path / "artifacts",
        max_act_calls=1,
        save_snapshots=False,
    )
    assert summary["backend"] == "agx_cobot"
    assert summary["num_episodes"] == 1
    assert summary["episodes"][0]["termination_info"]["action_steps"] == 5
    episode = json.loads(next((tmp_path / "artifacts").rglob("client_result.json")).read_text())
    assert episode["steps"][0]["action_execution_status"] == "completed"
    # The first ordinary chunk (and sync mode) must supply measured feedback too.
    assert [sample["action_step"] for sample in episode["rtc_feedback_trace"]] == [0, 5]
    dimensions = episode["action_dimensions"]
    assert [dimension["index"] for dimension in dimensions] == list(range(14))
    assert dimensions[0]["unit"] == "rad"
    assert dimensions[6]["unit"] == "m"
    assert dimensions[13]["unit"] == "m"
    assert dimensions[0]["feedback_timestamp_key"] == "left"
    assert dimensions[7]["feedback_timestamp_key"] == "right"


@pytest.mark.parametrize("cancel_execution", [1, 2, 3], ids=["sync", "rtc-prefix", "rtc-postfix"])
def test_control_loss_closes_policy_context_without_replaying_rtc(
    tmp_path: Path, cancel_execution: int,
) -> None:
    class PausingWorker(_FakeWorker):
        def request(self, command):
            if command["command"] == "execute":
                execute_count = sum(item["command"] == "execute" for item in self.requests) + 1
                if execute_count == cancel_execution:
                    self.requests.append(command)
                    return {"ok": True, "paused": True, "pause_reason": "control_changed_mid_step",
                            "executed_steps": 0}
            return super().request(command)

    class Policy(_FakePolicyServer):
        def __init__(self):
            self.pending = None
            self.calls = 0
            self.ended = []

        def act(self, observation):
            self.calls += 1
            result = super().act(observation)
            result["rtc_prefix_length"] = len(observation.get("rtc_action_prefix", []))
            self.pending = (result, 5, 2)
            return result

        def rtc_overlap_slice(self):
            return self.pending

        def reset_action_overlap(self):
            self.pending = None

        def end_episode(self, **kwargs):
            self.ended.append(kwargs)
            self.reset_action_overlap()
            return {"ok": True}

    backend = _client(tmp_path, motion_enabled=True)
    backend._worker_factory = PausingWorker
    server = Policy()
    spec = backend.episodes()[0]
    backend.reset(spec)
    try:
        result = _run_one_episode(backend, server, tmp_path / "artifacts", spec=spec,
                                  episode_index=0, max_act_calls=5)
        assert result["end_reason"] == "control_cancelled"
        assert result["steps"][-1]["action_execution_status"] == "cancelled"
        assert server.calls == (1 if cancel_execution == 1 else 2)
        assert len([item for item in backend._worker.requests if item["command"] == "execute"]) == cancel_execution
        assert backend._action_steps == {1: 0, 2: 5, 3: 7}[cancel_execution]
        assert server.pending is None
        assert server.ended[0]["termination_kind"] == "control_cancelled"
    finally:
        backend.close()


def test_agx_cobot_execution_error_reaches_dashboard_joint_state(tmp_path: Path) -> None:
    client = _client(tmp_path, motion_enabled=True, max_act_calls=1)
    dashboard = Dashboard(autostart=True)

    class UnsafeFeedbackPolicyServer(_FakePolicyServer):
        def act(self, observation: dict[str, Any]) -> dict[str, Any]:
            result = super().act(observation)
            assert client._last_state is not None
            client._last_state[9] = 3.3
            return result

    spec = client.episodes()[0]
    client.reset(spec)
    result = _run_one_episode(
        client,
        UnsafeFeedbackPolicyServer(),
        tmp_path / "artifacts",
        spec=spec,
        episode_index=0,
        max_act_calls=1,
        save_snapshots=False,
        dashboard=dashboard,
    )

    assert result["end_reason"] == "execution_error"
    assert result["steps"][-1]["action_execution_status"] == "failed"
    assert dashboard._state["manipulation_scene"]["joint_issues"] == [
        {
            "joint_index": 9,
            "joint_label": "right/joint3",
            "reason": "position_limit",
        }
    ]


def test_ros_image_and_joint_helpers_preserve_explicit_contract() -> None:
    bgr = np.asarray([[[1, 2, 3], [4, 5, 6]]], dtype=np.uint8)
    message = SimpleNamespace(
        encoding="bgr8",
        height=1,
        width=2,
        step=6,
        data=bgr.tobytes(),
    )
    rgb = ros.decode_image(message, np)
    np.testing.assert_array_equal(rgb, np.asarray([[[3, 2, 1], [6, 5, 4]]], dtype=np.uint8))

    joint_message = SimpleNamespace(
        name=["joint3", "joint1", "joint2", "joint4", "joint5", "joint6", "joint7"],
        position=[3, 1, 2, 4, 5, 6, 7],
    )
    ordered = ordered_joint_positions(
        joint_message,
        [f"joint{index}" for index in range(1, 8)],
        np,
    )
    np.testing.assert_array_equal(ordered, np.arange(1, 8))
