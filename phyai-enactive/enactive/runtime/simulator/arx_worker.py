#!/usr/bin/env python3
"""ROS 2 hardware worker for :mod:`enactive.runtime.simulator.arx`.

The worker uses system ROS and NumPy (plus OpenCV for compressed images).
Policy transport, checkpoint loading, artifacts, and the episode loop
remain in the parent Enactive process.
"""

from __future__ import annotations

from pathlib import Path
import sys
import threading
import time
import traceback
from typing import Any, Mapping


sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from enactive.core.common import ros  # noqa: E402
from enactive.core.common.framed_pickle import read_framed_pickle, write_framed_pickle  # noqa: E402

_PROTOCOL_OUT = None
_CAMERA_VIEWS = ("base", "left_wrist", "right_wrist")
_ARMS = ("left", "right")
_SENSOR_KEYS = tuple(f"image:{view}" for view in _CAMERA_VIEWS) + tuple(f"joint:{arm}" for arm in _ARMS)
_ACTION_DIM = 14


def _error_response(exc):
    return {"ok": False, "error": str(exc), "traceback": traceback.format_exc()}


def ordered_joint_positions(message: Any, np: Any) -> Any:
    """Official RobotStatus: six joint angles followed by raw gripper motor position."""
    positions = np.asarray(message.joint_pos, dtype=np.float64)
    if positions.shape != (7,) or not np.isfinite(positions).all():
        raise ValueError("ARX RobotStatus.joint_pos must contain seven finite values")
    return positions.copy()


def build_joint_control_message(positions: Any, message_type: Any, np: Any) -> Any:
    """JointControlCallback consumes slots 0..6; the ROS message has eight slots."""
    values = np.asarray(positions, dtype=np.float64)
    if values.shape != (7,) or not np.isfinite(values).all():
        raise ValueError("ARX joint command must contain seven finite values")
    message = message_type()
    message.joint_pos = [float(value) for value in values] + [0.0]
    message.joint_vel = [0.0] * 8
    message.joint_cur = [0.0] * 8
    # Official joint_control_v1 ignores this field and selects POSITION_CONTROL.
    message.mode = 5
    return message


def build_robot_status_command(positions: Any, message_type: Any, np: Any) -> Any:
    """AC One v2 remote_slave consumes seven raw-radian position targets."""
    values = np.asarray(positions, dtype=np.float64)
    if values.shape != (7,) or not np.isfinite(values).all():
        raise ValueError("ARX joint command must contain seven finite values")
    message = message_type()
    message.joint_pos = values.tolist()
    message.joint_vel = [0.0] * 7
    message.joint_cur = [0.0] * 7
    return message


def decode_compressed_image(message: Any, np: Any) -> Any:
    """Decode a ROS CompressedImage into contiguous H×W×3 RGB uint8."""
    import cv2

    bgr = cv2.imdecode(np.frombuffer(message.data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("ARX compressed RGB image could not be decoded")
    return np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


class Ros2ArxRuntime:
    def __init__(self, config: Mapping[str, Any], motion_enabled: bool, np: Any) -> None:
        import rclpy
        from rclpy.executors import MultiThreadedExecutor
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Image
        from arx5_arm_msg.msg import RobotStatus
        from arm_control.msg import JointControl

        self.config = dict(config)
        self.motion_enabled = bool(motion_enabled)
        self.np = np
        self.rclpy = rclpy
        self.JointControl = JointControl
        self.RobotStatus = RobotStatus
        self.command_interface = self.config.get("command_interface", "joint_control_v1")
        self.image_transport = self.config.get("image_transport", "raw")
        if self.image_transport == "compressed":
            from sensor_msgs.msg import CompressedImage
            image_type = CompressedImage
        else:
            image_type = Image
        self.enabled_arms = tuple(str(arm) for arm in self.config["enabled_arms"])
        self._condition = threading.Condition()
        self._images = {}
        self._joint_positions = {}
        self._received_at = {}
        self._trajectory_id: str | None = None
        self._trajectory_target = None
        self._quiesced_trajectory_ids: set[str] = set()
        self._closed = False
        self._teaching = False
        self._teaching_publisher = None
        self._teaching_clients = {}
        rclpy.init(args=None)
        self.node = rclpy.create_node(str(self.config["node_name"]))
        self.executor = MultiThreadedExecutor(num_threads=4)
        self.executor.add_node(self.node)
        self._subscriptions = []
        for view, topic in self.config["image_topics"].items():
            self._subscriptions.append(
                self.node.create_subscription(
                    image_type,
                    str(topic),
                    lambda msg, key=str(view): self._on_image(key, msg),
                    qos_profile_sensor_data,
                )
            )
        for arm, topic in self.config["joint_state_topics"].items():
            self._subscriptions.append(
                self.node.create_subscription(
                    RobotStatus,
                    str(topic),
                    lambda msg, key=str(arm): self._on_joint_state(key, msg),
                    qos_profile_sensor_data,
                )
            )
        self._publishers = {
            arm: self.node.create_publisher(RobotStatus if self.command_interface == "remote_slave" else JointControl, str(topic), 1)
            for arm, topic in self.config["joint_command_topics"].items()
            if self.motion_enabled and arm in self.enabled_arms
        }
        self._spin_thread = threading.Thread(
            target=self.executor.spin,
            name="arx-ros2",
            daemon=True,
        )
        self._spin_thread.start()

    def _on_image(self, view, message):
        received_at = time.monotonic()
        try:
            image = decode_compressed_image(message, self.np) if self.image_transport == "compressed" else ros.decode_image(message, self.np)
        except Exception as exc:
            print("arx image decode failed for %s: %s" % (view, exc), file=sys.stderr)
            return
        with self._condition:
            self._images[view] = image
            self._received_at["image:%s" % view] = received_at
            self._condition.notify_all()

    def _on_joint_state(self, arm, message):
        received_at = time.monotonic()
        try:
            positions = ordered_joint_positions(message, self.np)
        except Exception as exc:
            print("arx joint decode failed for %s: %s" % (arm, exc), file=sys.stderr)
            return
        with self._condition:
            self._joint_positions[arm] = positions
            self._received_at["joint:%s" % arm] = received_at
            self._condition.notify_all()

    def _snapshot_ready(self, *, after=None):
        if set(self._images) != set(_CAMERA_VIEWS) or set(self._joint_positions) != set(_ARMS):
            return False
        return after is None or all(self._received_at.get(key, after) > after for key in _SENSOR_KEYS)

    def _wait_for_snapshot(self, timeout_s, *, after=None):
        deadline = time.monotonic() + float(timeout_s)
        while not self._snapshot_ready(after=after):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            self._condition.wait(timeout=min(remaining, 0.2))
        return True

    def _missing_inputs(self):
        return ros.missing_inputs(self._condition, self._images, self._joint_positions, _CAMERA_VIEWS, _ARMS)

    def observe(self, *, fresh: bool = False) -> dict[str, Any]:
        after = time.monotonic() if fresh else None
        with self._condition:
            if not self._wait_for_snapshot(float(self.config["observation_timeout_s"]), after=after):
                if after is not None:
                    stale = [key for key in _SENSOR_KEYS if self._received_at.get(key, after) <= after]
                    raise RuntimeError(f"timed out waiting for fresh ARX sensors: {stale}")
                missing_images, missing_joints = self._missing_inputs()
                raise RuntimeError(
                    "timed out waiting for ARX sensors; missing_images=%r missing_joints=%r; "
                    "start the configured ARX drivers and cameras separately" % (missing_images, missing_joints)
                )
            positions = self.np.concatenate([self._joint_positions[arm] for arm in _ARMS])
            result = {
                "images": {view: self._images[view].copy() for view in _CAMERA_VIEWS},
                "joint_positions": positions.copy(),
                "sensor_timestamps": dict(self._received_at),
            }
            if after is not None:
                result["observation_requested_at"] = after
                result["observation_captured_at"] = time.monotonic()
            return result

    def _joint_feedback_snapshot(self, *, after: float | None = None):
        deadline = time.monotonic() + float(self.config["observation_timeout_s"])
        with self._condition:
            while set(self._joint_positions) != set(_ARMS) or (
                after is not None and any(self._received_at["joint:" + arm] <= after for arm in _ARMS)
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError("timed out waiting for ARX joint feedback")
                self._condition.wait(timeout=min(remaining, 0.2))
            positions = self.np.concatenate([self._joint_positions[arm] for arm in _ARMS]).copy()
            timestamps = {arm: float(self._received_at["joint:" + arm]) for arm in _ARMS}
            return positions, timestamps


    def _validate_targets(self, targets):
        values = self.np.asarray(targets, dtype=self.np.float64)
        if values.ndim != 2 or values.shape[1] != _ACTION_DIM or values.shape[0] == 0:
            raise ValueError("ARX joint targets must have shape [steps, 14]")
        if not self.np.isfinite(values).all():
            raise ValueError("ARX joint targets must be finite")
        return values

    def _publish(self, positions):
        if not self.motion_enabled:
            raise RuntimeError("arx worker is observation-only; motion is not enabled")
        if getattr(self, "_teaching", False):
            raise RuntimeError("ARX position publishing is suspended during teaching")
        command = self.np.asarray(positions, dtype=self.np.float64)
        if command.shape != (_ACTION_DIM,) or not self.np.isfinite(command).all():
            raise ValueError("ARX command must contain 14 finite values")
        for arm_index, arm in enumerate(_ARMS):
            if arm not in self.enabled_arms:
                continue
            start = arm_index * 7
            if self.config.get("command_interface") == "remote_slave":
                message = build_robot_status_command(command[start : start + 7], self.RobotStatus, self.np)
                message.header.stamp = self.node.get_clock().now().to_msg()
            else:
                message = build_joint_control_message(command[start : start + 7], self.JointControl, self.np)
            self._publishers[arm].publish(message)

    def execute(
        self, targets: Any, *, record_feedback: bool = False, trajectory_id: str | None = None,
    ) -> dict[str, Any]:
        """Publish absolute [steps, 14] radian targets at the configured model timestep."""
        if not self.motion_enabled:
            raise RuntimeError("arx worker is observation-only; motion is not enabled")
        anchor = None
        if trajectory_id is not None:
            if not isinstance(trajectory_id, str) or not trajectory_id or len(trajectory_id) > 128:
                raise ValueError("ARX trajectory_id must be a nonempty string of at most 128 characters")
            if trajectory_id in self._quiesced_trajectory_ids:
                raise RuntimeError("ARX trajectory was quiesced")
            if trajectory_id == self._trajectory_id:
                anchor = self._trajectory_target
            self._trajectory_id = trajectory_id
        # A failed or unrelated command invalidates the interpolation anchor.
        self._trajectory_target = None
        started_at = time.monotonic()
        current, current_timestamps = self._joint_feedback_snapshot()
        values = self._validate_targets(targets)
        feedback_trace = []
        if record_feedback:
            feedback_trace.append(
                {
                    "target_index": 0,
                    "positions": current.tolist(),
                    "timestamps": {arm: float(timestamp) for arm, timestamp in current_timestamps.items()},
                }
            )
        interpolation_steps = max(
            1,
            int(float(self.config["publish_hz"]) / float(self.config["model_hz"])),
        )
        # Preserve the training timestep even when publish_hz/model_hz is not
        # integral. publish_hz is the upper bound for the interpolated stream.
        period = 1.0 / float(self.config["model_hz"]) / interpolation_steps
        previous = current if anchor is None else anchor
        published = 0
        deadline = time.monotonic()
        for target_index, target in enumerate(values):
            if record_feedback and target_index:
                feedback, feedback_timestamps = self._joint_feedback_snapshot()
                feedback_trace.append({
                    "target_index": int(target_index),
                    "positions": feedback.tolist(),
                    "timestamps": feedback_timestamps,
                })
            deadline = max(deadline, time.monotonic())
            for index in range(1, interpolation_steps + 1):
                alpha = float(index) / float(interpolation_steps)
                self._publish(target if index == interpolation_steps else previous + (target - previous) * alpha)
                published += 1
                deadline += period
                last_publish_at = time.monotonic()
                remaining = deadline - last_publish_at
                if remaining > 0:
                    time.sleep(remaining)
            previous = target
        feedback, feedback_timestamps = self._joint_feedback_snapshot()
        if record_feedback:
            feedback_trace.append(
                {
                    "target_index": int(values.shape[0]),
                    "positions": feedback.tolist(),
                    "timestamps": {arm: float(timestamp) for arm, timestamp in feedback_timestamps.items()},
                }
            )
        result = {"executed_steps": int(values.shape[0]), "published_commands": published}
        if record_feedback:
            result["feedback_trace"] = feedback_trace
        if trajectory_id is not None:
            result.update(
                last_joint_target=values[-1].tolist(),
                started_at=started_at,
                last_publish_at=last_publish_at,
                completed_at=time.monotonic(),
            )
            if all(feedback_timestamps[arm] > last_publish_at for arm in _ARMS):
                result["measured_joint_positions"] = feedback.tolist()
                result["measured_joint_timestamps"] = feedback_timestamps
            self._trajectory_target = values[-1].copy()
        return result

    def quiesce(self) -> dict[str, Any]:
        """Retire the previous trajectory on the serialized worker command loop."""
        if self._trajectory_id is not None:
            self._quiesced_trajectory_ids.add(self._trajectory_id)
            self._trajectory_id = None
        self._trajectory_target = None
        return {"quiescent": True}

    def hold(self) -> dict[str, Any]:
        self._trajectory_target = None
        enabled = self.motion_enabled and not getattr(self, "_teaching", False)
        if enabled:
            positions, _ = self._joint_feedback_snapshot()
            self._publish(positions)
        return {"held": enabled}

    def _call_teaching_services(self, action: str) -> None:
        from std_srvs.srv import Trigger

        clients = []
        for arm in _ARMS:
            service = self.config["teaching_controller_nodes"][arm].rstrip("/") + "/" + action
            if service not in self._teaching_clients:
                self._teaching_clients[service] = self.node.create_client(Trigger, service)
            client = self._teaching_clients[service]
            if not client.wait_for_service(timeout_sec=2.0):
                raise RuntimeError(f"ARX teaching service unavailable: {service}")
            clients.append((service, client))
        pending = []
        for service, client in clients:
            completed = threading.Event()
            future = client.call_async(Trigger.Request())
            future.add_done_callback(lambda _, event=completed: event.set())
            pending.append((service, future, completed))
        deadline = time.monotonic() + 5.0
        for service, future, completed in pending:
            if not completed.wait(max(0.0, deadline - time.monotonic())) or not future.result().success:
                raise RuntimeError(f"ARX teaching service did not acknowledge: {service}")

    def set_teaching(self, enabled: bool) -> dict[str, Any]:
        interface = self.config.get("teaching_interface")
        if type(enabled) is not bool or not interface or not self.motion_enabled or set(self.enabled_arms) != set(_ARMS):
            raise ValueError("ARX teaching requires an explicit enabled bimanual profile")
        self.quiesce()
        if enabled:
            if interface == "controller_services":
                self._call_teaching_services("health_check")
                self._teaching = True
                self._call_teaching_services("enable")
            else:
                from std_msgs.msg import Int32MultiArray

                if self._teaching_publisher is None:
                    self._teaching_publisher = self.node.create_publisher(Int32MultiArray, "/arx_joy", 1)
                deadline = time.monotonic() + 2.0
                while self._teaching_publisher.get_subscription_count() == 0:
                    if time.monotonic() >= deadline:
                        raise RuntimeError("No ARX driver subscribes to /arx_joy")
                    time.sleep(0.02)
                self._teaching = True
                gravity = Int32MultiArray()
                gravity.data = [1, 0, 0, 0, 0, 0]
                for _ in range(3):
                    self._teaching_publisher.publish(gravity)
                    time.sleep(0.02)
        else:
            # Bind the handback to new joint feedback, not the last policy target.
            positions, _ = self._joint_feedback_snapshot(after=time.monotonic())
            if interface == "controller_services":
                self._call_teaching_services("remember_fold")
            self._teaching = False
            try:
                self._publish(positions)
            except Exception:
                self._teaching = True
                raise
        return {"teaching": self._teaching}

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.motion_enabled:
            try:
                self.hold()
            except Exception as exc:
                print("ARX close could not publish the latest feedback position: %s" % exc, file=sys.stderr)
        try:
            self.executor.shutdown(timeout_sec=2.0)
        except Exception:
            pass
        self._spin_thread.join(timeout=2.0)
        try:
            self.node.destroy_node()
        finally:
            if self.rclpy.ok():
                self.rclpy.shutdown()


def _run():
    runtime = None
    try:
        first = read_framed_pickle(sys.stdin.buffer)
        if not isinstance(first, dict) or first.get("command") != "start":
            raise ValueError("arx worker first command must be start")
        import numpy as np

        runtime = Ros2ArxRuntime(
            first.get("config") or {},
            bool(first.get("motion_enabled", False)),
            np,
        )
        write_framed_pickle(
            _PROTOCOL_OUT,
            {
                "ok": True,
                "driver_interface": f"arx_x5_ros2_{runtime.command_interface}",
                "motion_enabled": runtime.motion_enabled,
            }
        )
        while True:
            command = read_framed_pickle(sys.stdin.buffer)
            name = command.get("command") if isinstance(command, dict) else None
            try:
                if name == "observe":
                    result = runtime.observe(fresh=bool(command.get("fresh", False)))
                elif name == "execute":
                    result = runtime.execute(
                        command.get("joint_targets"),
                        record_feedback=bool(command.get("record_feedback", False)),
                        trajectory_id=command.get("trajectory_id"),
                    )
                elif name == "quiesce":
                    result = runtime.quiesce()
                elif name == "hold":
                    result = runtime.hold()
                elif name == "set_teaching":
                    result = runtime.set_teaching(command.get("enabled"))
                elif name == "close":
                    runtime.close()
                    write_framed_pickle(_PROTOCOL_OUT, {"ok": True})
                    return
                else:
                    raise ValueError("unknown arx worker command: %r" % name)
            except Exception as exc:
                write_framed_pickle(_PROTOCOL_OUT, _error_response(exc))
            else:
                write_framed_pickle(_PROTOCOL_OUT, {"ok": True, **result})
    except EOFError:
        return
    except Exception as exc:
        write_framed_pickle(_PROTOCOL_OUT, _error_response(exc))
    finally:
        if runtime is not None:
            try:
                runtime.close()
            except Exception:
                pass


if __name__ == "__main__":
    _PROTOCOL_OUT = sys.stdout.buffer
    sys.stdout = sys.stderr
    _run()
