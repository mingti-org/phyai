"""SpaceSim current-scene profile for the shared manipulation simulator client."""
from __future__ import annotations

import base64
import binascii
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from enactive.core.common.wire_io import decode_image
from .base import EpisodeSpec
from .spacesim import (
    SPACESIM_MAX_CHUNK_STEPS,
    SPACESIM_MAX_EPISODE_STEPS,
    SpaceSimProtocolError,
    SpaceSimSessionClient,
)


@dataclass(frozen=True)
class SpaceSimConfig:
    base_url: str
    instruction: str
    task_name: str = "drawer_cycle"
    username_env: str = "SPACESIM_USERNAME"
    password_env: str = "SPACESIM_PASSWORD"
    timeout_s: float = 120.0
    idle_timeout_s: float = 180.0
    finalization_timeout_s: float = 720.0
    max_steps: int = 10000
    record: bool = False
    robot_id: str = ""


def load_spacesim_config(env_config: str) -> SpaceSimConfig:
    """Read inline JSON or a JSON/YAML file; credentials are environment names only."""
    text = str(env_config).strip()
    if not text:
        raise ValueError("SpaceSim requires --env-config with inline JSON or a JSON/YAML file")
    if text.startswith("{"):
        payload = json.loads(text)
    else:
        path = Path(text).expanduser()
        text = path.read_text(encoding="utf-8-sig")
        if path.suffix.lower() == ".json":
            payload = json.loads(text)
        elif path.suffix.lower() in {".yaml", ".yml"}:
            import yaml
            payload = yaml.safe_load(text)
        else:
            raise ValueError("SpaceSim env_config file must have a .json, .yaml or .yml suffix")
    if not isinstance(payload, dict):
        raise ValueError("SpaceSim env_config must be a mapping")
    unknown = set(payload) - set(SpaceSimConfig.__dataclass_fields__)
    if unknown:
        raise ValueError("SpaceSim env_config has unsupported fields; credentials must use username_env/password_env")
    for key in ("base_url", "instruction"):
        if not isinstance(payload.get(key), str) or not payload[key].strip():
            raise ValueError(f"SpaceSim env_config requires a non-empty {key}")
    config = SpaceSimConfig(**payload)
    if len(config.instruction) > 4096:
        raise ValueError("SpaceSim instruction must be at most 4096 characters")
    if (not isinstance(config.task_name, str) or len(config.task_name) > 128
            or config.task_name != config.task_name.strip()):
        raise ValueError("SpaceSim task_name must be a platform task identifier of at most 128 characters or blank")
    if type(config.record) is not bool:
        raise ValueError("SpaceSim record must be a boolean")
    if not isinstance(config.robot_id, str) or config.robot_id != config.robot_id.strip():
        raise ValueError("SpaceSim robot_id must be an asset identifier or blank")
    if type(config.max_steps) is not int or not 1 <= config.max_steps <= SPACESIM_MAX_EPISODE_STEPS:
        raise ValueError(f"SpaceSim max_steps must be an integer in [1, {SPACESIM_MAX_EPISODE_STEPS}]")
    if (isinstance(config.timeout_s, bool) or not isinstance(config.timeout_s, (int, float))
            or not math.isfinite(config.timeout_s) or config.timeout_s <= 0):
        raise ValueError("SpaceSim timeout_s must be finite and positive")
    if (isinstance(config.finalization_timeout_s, bool) or not isinstance(config.finalization_timeout_s, (int, float))
            or not math.isfinite(config.finalization_timeout_s) or config.finalization_timeout_s <= 0):
        raise ValueError("SpaceSim finalization_timeout_s must be finite and positive")
    if (isinstance(config.idle_timeout_s, bool) or not isinstance(config.idle_timeout_s, (int, float))
            or not math.isfinite(config.idle_timeout_s) or not 10 <= config.idle_timeout_s <= 3600):
        raise ValueError("SpaceSim idle_timeout_s must be within [10, 3600] seconds")
    return config


def _integer(value: Any, field: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise SpaceSimProtocolError(f"SpaceSim {field} must be an integer >= {minimum}")
    return value


def _boolean(value: Any, field: str) -> bool:
    if type(value) is not bool:
        raise SpaceSimProtocolError(f"SpaceSim {field} must be a boolean")
    return value


def _identity(observation: dict[str, Any]) -> dict[str, str]:
    identity = {}
    for field in ("render_session_id", "render_frame_id", "sim_time_ns"):
        value = observation.get(field)
        if not isinstance(value, str) or not value.strip():
            raise SpaceSimProtocolError(f"SpaceSim {field} must be a non-empty string")
        identity[field] = value
    for field in ("render_frame_id", "sim_time_ns"):
        if not identity[field].isascii() or not identity[field].isdecimal():
            raise SpaceSimProtocolError(f"SpaceSim {field} must be a non-negative integer encoded as a string")
    return identity


def _axes(value: Any, field: str) -> tuple[tuple[str, str], ...]:
    if not isinstance(value, list) or not value:
        raise SpaceSimProtocolError(f"SpaceSim {field} must be a non-empty ordered axis list")
    axes = []
    for axis in value:
        if (not isinstance(axis, dict) or not isinstance(axis.get("name"), str)
                or not axis["name"].strip() or axis.get("unit") not in ("rad", "m", "normalized")):
            raise SpaceSimProtocolError(f"SpaceSim {field} requires named axes with rad, m or normalized units")
        axes.append((axis["name"], axis["unit"]))
    if len({name for name, _unit in axes}) != len(axes):
        raise SpaceSimProtocolError(f"SpaceSim {field} axis names must be unique")
    return tuple(axes)


@dataclass(frozen=True)
class JointSessionContract:
    robot_id: str
    state_axes: tuple[tuple[str, str], ...]
    action_axes: tuple[tuple[str, str], ...]
    cameras: tuple[tuple[str, str], ...]
    period_ns: int

    @classmethod
    def from_response(cls, raw: dict[str, Any]) -> JointSessionContract:
        payload = raw.get("joint_contract")
        if not isinstance(payload, dict) or _integer(payload.get("version"), "joint_contract.version") != 1:
            raise SpaceSimProtocolError("SpaceSim requires joint_contract version 1")
        robot_id, cameras = payload.get("robot_id"), payload.get("cameras")
        if not isinstance(robot_id, str) or not robot_id.strip():
            raise SpaceSimProtocolError("SpaceSim joint_contract requires a robot_id")
        if (not isinstance(cameras, dict) or "base" not in cameras
                or any(not isinstance(key, str) or not key.strip() or not isinstance(value, str) or not value.strip()
                       for key, value in cameras.items()) or len(set(cameras.values())) != len(cameras)):
            raise SpaceSimProtocolError("SpaceSim joint_contract requires distinct camera IDs and a base view")
        period = _integer(payload.get("period_ns"), "joint_contract.period_ns", minimum=1)
        state_axes = _axes(payload.get("state_axes"), "state_axes")
        action_axes = _axes(payload.get("action_axes"), "action_axes")
        if (raw.get("action_dim") != len(action_axes)
                or raw.get("action_format") != "joint_position"
                or raw.get("action_semantics") != "absolute_target"
                or _integer(raw.get("period_ns"), "period_ns", minimum=1) != period):
            raise SpaceSimProtocolError("SpaceSim action metadata or period disagrees with joint_contract")
        return cls(robot_id, state_axes, action_axes, tuple(sorted(cameras.items())), period)

    def as_dict(self) -> dict[str, Any]:
        return {"version": 1, "robot_id": self.robot_id, "period_ns": self.period_ns,
                "cameras": dict(self.cameras),
                "state_axes": [{"name": name, "unit": unit} for name, unit in self.state_axes],
                "action_axes": [{"name": name, "unit": unit} for name, unit in self.action_axes]}


def validate_joint_rows(value: Any, *, axes: tuple[tuple[str, str], ...], field: str,
                        allow_empty: bool = False, check_normalized: bool = True) -> np.ndarray:
    if not isinstance(value, list) or (not value and not allow_empty):
        raise SpaceSimProtocolError(f"SpaceSim {field} must be a list of joint rows")
    width = len(axes)
    normalized = [index for index, (_name, unit) in enumerate(axes) if unit == "normalized"]
    for row in value:
        if (not isinstance(row, list) or len(row) != width
                or any(type(item) not in (int, float) or not math.isfinite(item) for item in row)):
            raise SpaceSimProtocolError(f"SpaceSim {field} must contain finite numeric rows of length {width}")
        if check_normalized and any(not 0 <= row[index] <= 1 for index in normalized):
            raise SpaceSimProtocolError(f"SpaceSim {field} gripper must be in [0, 1]")
    with np.errstate(over="ignore"):
        result = np.asarray(value, dtype=np.float32).reshape(-1, width)
    if not np.all(np.isfinite(result)):
        raise SpaceSimProtocolError(f"SpaceSim {field} must be representable as finite float32")
    return np.ascontiguousarray(result)


def _images(observation: dict[str, Any], identity: dict[str, str],
            cameras: tuple[tuple[str, str], ...]) -> dict[str, np.ndarray]:
    images = observation.get("images")
    if not isinstance(images, dict):
        raise SpaceSimProtocolError("SpaceSim observation requires images")
    views = {}
    for view, camera_id in cameras:
        image = images.get(view)
        if not isinstance(image, dict):
            raise SpaceSimProtocolError(f"SpaceSim observation is missing the paired {view} image")
        if image.get("camera_id") != camera_id:
            raise SpaceSimProtocolError(f"SpaceSim {view}.camera_id disagrees with joint_contract")
        for key, expected in identity.items():
            if key in image and image[key] != expected:
                raise SpaceSimProtocolError(f"SpaceSim {view} image identity does not match the observation")
        encoding, data = image.get("encoding"), image.get("data")
        if encoding not in {"jpeg", "png"} or not isinstance(data, str):
            raise SpaceSimProtocolError(f"SpaceSim {view} requires base64 JPEG or PNG data")
        try:
            raw = base64.b64decode(data, validate=True)
        except (ValueError, binascii.Error):
            raise SpaceSimProtocolError(f"SpaceSim {view} contains invalid base64") from None
        signature = b"\xff\xd8" if encoding == "jpeg" else b"\x89PNG\r\n\x1a\n"
        if not raw.startswith(signature):
            raise SpaceSimProtocolError(f"SpaceSim {view} encoding does not match its image bytes")
        width = _integer(image.get("width"), f"{view}.width", minimum=1)
        height = _integer(image.get("height"), f"{view}.height", minimum=1)
        rgb = decode_image(data)
        if rgb is None or rgb.shape != (height, width, 3) or rgb.dtype != np.uint8:
            raise SpaceSimProtocolError(f"SpaceSim {view} decoded image does not match its declared RGB dimensions")
        views[view] = np.ascontiguousarray(rgb)
    return views


class SpaceSimEnvironmentProfile:
    """Deterministic current-scene episodes on an existing authenticated platform."""

    name = "spacesim"
    # This profile uses paired, blocking snapshots while physics waits for inference.
    temporal_action_chunks = False

    def __init__(
        self, *, env_config: str, env_root: Path, env_python: Path, env_variant: str,
        num_episodes: int, trials_per_task: int, execute_horizon: int, seed: int,
        max_steps: int | None = None, perception_resolution: int = 0,
    ) -> None:
        del env_root, env_python, seed  # No local physics process and no seeded platform reset.
        if env_variant or perception_resolution:
            raise ValueError("SpaceSim uses the current scene and native paired camera resolutions")
        if num_episodes == 0 or num_episodes < -1 or trials_per_task <= 0 or execute_horizon <= 0:
            raise ValueError("SpaceSim requires positive episode/trial/horizon counts, or episodes=-1")
        if execute_horizon > SPACESIM_MAX_CHUNK_STEPS:
            raise ValueError(f"SpaceSim action_execute_horizon must be at most {SPACESIM_MAX_CHUNK_STEPS}")
        self.config = load_spacesim_config(env_config)
        self.max_steps = self.config.max_steps if max_steps is None else _integer(max_steps, "max_steps", minimum=1)
        if self.max_steps > SPACESIM_MAX_EPISODE_STEPS:
            raise ValueError(f"SpaceSim env-max-steps must be at most {SPACESIM_MAX_EPISODE_STEPS}")
        self._remote = SpaceSimSessionClient(
            base_url=self.config.base_url, username_env=self.config.username_env,
            password_env=self.config.password_env, timeout_s=self.config.timeout_s,
            finalization_timeout_s=self.config.finalization_timeout_s,
        )
        count = trials_per_task if num_episodes == -1 else min(num_episodes, trials_per_task)
        self._episodes = [EpisodeSpec(
            episode_id=f"spacesim:current-scene:trial-{trial:04d}", instruction=self.config.instruction,
            scene_id="current-scene", extra={
                "backend": "spacesim", "task_type": "manipulation", "split": "current_scene",
                "trial": trial, "max_steps": self.max_steps, "max_act_calls": self.max_steps,
                "reset_mode": "deterministic_current_scene", "seed_randomization_supported": False,
            },
        ) for trial in range(count)]
        self._spec: EpisodeSpec | None = None
        self._contract: JointSessionContract | None = None
        self._identity: dict[str, str] | None = None
        self._action_steps = 0
        self._success = False
        self._success_available = False
        self._done = False
        self._failed = False
        self._execution_history: list[dict[str, Any]] = []
        self._recording_episode_id: str | None = None

    def episodes(self) -> list[EpisodeSpec]:
        return list(self._episodes)

    @property
    def action_dim(self) -> int:
        if self._contract is None:
            raise SpaceSimProtocolError("SpaceSim action width is available after session reset")
        return len(self._contract.action_axes)

    def next_episode(self, current: EpisodeSpec | None) -> tuple[EpisodeSpec, dict[str, Any]]:
        trial = (int(current.extra["trial"]) + 1) % len(self._episodes) if current is not None else 0
        selected = self._episodes[trial]
        return selected, {"ok": True, "message": "Reset SpaceSim current scene",
                          "episode_id": selected.episode_id, "instruction": selected.instruction}

    def _fail_closed(self, error: BaseException) -> None:
        self._failed = True
        try:
            self.close()
        except Exception as release_error:
            raise error from release_error

    def reset(self, spec: EpisodeSpec) -> dict[str, Any]:
        if spec.episode_id not in {item.episode_id for item in self._episodes}:
            raise ValueError("SpaceSim reset requires an episode from this profile")
        self._spec = spec
        try:
            if self._remote.session_id is None:
                raw = self._remote.create({
                    "instruction": self.config.instruction, "task_name": self.config.task_name,
                    "reset": True, "record": self.config.record, "max_steps": self.max_steps,
                    "idle_timeout_s": self.config.idle_timeout_s,
                })
            else:
                raw = self._remote.reset()
            response = self._response(raw, reset=True)
            self._failed = False
            return response
        except BaseException as exc:
            self._fail_closed(exc)
            raise

    def step(self, actions: list[list[float]]) -> dict[str, Any]:
        try:
            if self._identity is None or self._done or self._failed:
                raise SpaceSimProtocolError("SpaceSim step requires an active reset episode")
            if self._contract is None:
                raise SpaceSimProtocolError("SpaceSim step requires a declared joint contract")
            policy_targets = validate_joint_rows(actions, axes=self._contract.action_axes, field="actions",
                                                  check_normalized=False)
            policy_targets = policy_targets[:self.max_steps - self._action_steps]
            normalized = [index for index, (_name, unit) in enumerate(self._contract.action_axes)
                          if unit == "normalized"]
            submitted = policy_targets.copy()
            submitted[:, normalized] = np.clip(submitted[:, normalized], 0, 1)
            if len(submitted) > SPACESIM_MAX_CHUNK_STEPS:
                raise SpaceSimProtocolError(f"SpaceSim permits at most {SPACESIM_MAX_CHUNK_STEPS} actions per step request")
            raw = self._remote.step({
                "request_id": str(uuid4()), "expected_observation": dict(self._identity),
                "actions": submitted.astype(float).tolist(),
            })
            limited = None if np.array_equal(policy_targets, submitted) else policy_targets
            return self._response(raw, submitted=submitted, policy_targets=limited)
        except BaseException as exc:
            self._fail_closed(exc)
            raise

    def _response(
        self, raw: dict[str, Any], *, reset: bool = False, submitted: np.ndarray | None = None,
        policy_targets: np.ndarray | None = None,
    ) -> dict[str, Any]:
        if raw.get("session_id") != self._remote.session_id:
            raise SpaceSimProtocolError("SpaceSim response session_id does not match the owned session")
        contract = JointSessionContract.from_response(raw)
        if self.config.robot_id and contract.robot_id != self.config.robot_id:
            raise SpaceSimProtocolError(f"SpaceSim scene robot is {contract.robot_id!r}, expected {self.config.robot_id!r}")
        if self._contract is not None and contract != self._contract:
            raise SpaceSimProtocolError("SpaceSim joint_contract changed within the session")
        period = contract.period_ns
        recording_id = raw.get("recording_episode_id")
        if recording_id is not None and (not isinstance(recording_id, str) or not recording_id):
            raise SpaceSimProtocolError("SpaceSim recording_episode_id must be a string or null")
        action_steps = _integer(raw.get("action_steps"), "action_steps")
        success = _boolean(raw.get("success"), "success")
        done = _boolean(raw.get("done"), "done")
        if action_steps > self.max_steps or (action_steps == self.max_steps and not done):
            raise SpaceSimProtocolError("SpaceSim action_steps/done do not respect the physical step budget")
        wire = raw.get("observation")
        if not isinstance(wire, dict):
            raise SpaceSimProtocolError("SpaceSim response requires an observation object")
        identity = _identity(wire)
        available = _boolean(wire.get("success_available"), "success_available")
        task_success = _boolean(wire.get("task_success"), "task_success")
        if success != task_success or (task_success and not available):
            raise SpaceSimProtocolError("SpaceSim success must come from an available physical task predicate")
        if not isinstance(wire.get("instruction"), str):
            raise SpaceSimProtocolError("SpaceSim observation instruction must be a string")
        state = validate_joint_rows([wire.get("state")], axes=contract.state_axes, field="state")[0]
        views = _images(wire, identity, contract.cameras)
        execution: dict[str, Any] = {}
        if reset:
            if action_steps != 0 or done or success:
                raise SpaceSimProtocolError("SpaceSim reset must return zero action_steps and success=false, done=false")
        else:
            receipt = raw.get("execution")
            if not isinstance(receipt, dict):
                raise SpaceSimProtocolError("SpaceSim step requires an execution receipt")
            executed = _integer(receipt.get("executed_steps"), "execution.executed_steps")
            if submitted is None or executed > len(submitted) or (not executed and not done):
                raise SpaceSimProtocolError("SpaceSim receipt has an invalid executed_steps count")
            applied = validate_joint_rows(receipt.get("applied_actions"), axes=contract.action_axes,
                                          field="execution.applied_actions", allow_empty=True)
            requested = validate_joint_rows(receipt.get("requested_actions"), axes=contract.action_axes,
                                            field="execution.requested_actions", allow_empty=True)
            limited = _boolean(receipt.get("action_limited"), "execution.action_limited")
            if not np.array_equal(requested, submitted):
                raise SpaceSimProtocolError("SpaceSim requested_actions must match the complete submitted chunk")
            if len(applied) != executed:
                raise SpaceSimProtocolError("SpaceSim applied_actions must contain one actual target per executed step")
            if not np.array_equal(applied, requested[:executed]) and not limited:
                raise SpaceSimProtocolError("SpaceSim changed applied_actions without declaring action_limited=true")
            if action_steps != self._action_steps + executed:
                raise SpaceSimProtocolError("SpaceSim action_steps must count acknowledged physical actions")
            previous = self._identity
            if previous is None or identity["render_session_id"] != previous["render_session_id"]:
                raise SpaceSimProtocolError("SpaceSim render session changed during a step")
            if int(identity["sim_time_ns"]) != int(previous["sim_time_ns"]) + executed * period:
                raise SpaceSimProtocolError("SpaceSim snapshot time must advance by the declared period per executed action")
            if executed and identity["render_frame_id"] == previous["render_frame_id"]:
                raise SpaceSimProtocolError("SpaceSim step returned a stale render frame")
            execution = {**receipt, "executed_steps": executed, "applied_actions": applied.tolist(),
                         "requested_actions": requested.tolist(), "action_limited": limited,
                         "period_ns": period, "expected_observation": dict(previous),
                         "observation": dict(identity)}
            if policy_targets is not None:
                execution["policy_requested_actions"] = policy_targets.tolist()
        if self._spec is None:
            raise SpaceSimProtocolError("SpaceSim response has no active episode")
        observation = {
            "wire_protocol": "enactive_canonical_observation_v1", "backend": "spacesim",
            "episode_id": self._spec.episode_id, "simulator_episode_id": self._remote.session_id,
            "recording_episode_id": recording_id,
            "scene_id": self._spec.scene_id, "task_type": "manipulation", "split": "current_scene",
            "instruction": wire["instruction"], "step_id": action_steps,
            "rgb": views["base"], "rgb_views": views, "camera_native_names": dict(contract.cameras),
            "proprio_state": state, "proprio_schema": [name for name, _unit in contract.state_axes],
            "joint_environment_contract": contract.as_dict(),
            "state_xyzyaw": np.zeros(4, dtype=np.float32),
            "completion_authority": "environment", "environment_success_available": available,
            "success_available": available, "task_success": task_success,
            "terminated": done and (success or action_steps < self.max_steps),
            "truncated": done and not success and action_steps == self.max_steps,
            "take_action_cnt": action_steps, "max_steps": self.max_steps,
            "period_ns": period, **identity,
            "timestamp_s": int(identity["sim_time_ns"]) / 1_000_000_000,
        }
        if "applied_action" in wire:
            actual_target = validate_joint_rows([wire["applied_action"]], axes=contract.action_axes,
                                                field="applied_action")[0]
            if execution.get("executed_steps") and not np.array_equal(actual_target, applied[-1]):
                raise SpaceSimProtocolError("SpaceSim observation.applied_action disagrees with the execution receipt")
            observation["applied_action"] = actual_target
        elif execution.get("executed_steps"):
            observation["applied_action"] = applied[-1].copy()
        if reset:
            self._execution_history = []
        else:
            # Shared deployment persists termination_info in client_result.json.
            # Keep actual servo targets distinct from the policy's requested chunk.
            self._execution_history.append(execution)
            observation["execution"] = execution
        self._recording_episode_id = recording_id
        self._contract = contract
        self._identity = identity
        self._action_steps = action_steps
        self._success, self._success_available, self._done = success, available, done
        return {"observation": observation, "success": success, "done": done,
                "action_steps": action_steps, "frames": [views["base"]], "execution": execution}

    def decorate_observation(self, observation: dict[str, Any], spec: EpisodeSpec | None) -> dict[str, Any]:
        result = dict(observation)
        if spec is not None:
            result["benchmark_instruction"] = spec.instruction
            result["max_act_calls"] = self.max_steps
        return result

    def termination_info(self, spec: EpisodeSpec, *, success: bool, action_steps: int) -> dict[str, Any]:
        del success, action_steps  # Policy STOP and caller counters cannot establish physical success.
        reason = "stopped_or_incomplete"
        if self._failed:
            reason = "execution_error"
        elif self._success:
            reason = "success"
        elif self._action_steps >= self.max_steps:
            reason = "max_steps"
        elif self._done:
            reason = "environment_done"
        return {"reason": reason, "success": self._success and self._success_available,
                "success_available": self._success_available, "action_steps": self._action_steps,
                "episode_id": spec.episode_id, "task_name": self.config.task_name,
                "execution": list(self._execution_history), "recording_episode_id": self._recording_episode_id,
                "reset_mode": "deterministic_current_scene", "seed_randomization_supported": False}

    def diagnostics(self) -> dict[str, Any]:
        return {"spacesim_base_url": self.config.base_url, "spacesim_task_name": self.config.task_name,
                "spacesim_joint_contract": self._contract.as_dict() if self._contract is not None else None,
                "spacesim_record": self.config.record,
                "spacesim_max_steps": self.max_steps, "spacesim_reset_mode": "deterministic_current_scene",
                "spacesim_seed_randomization_supported": False, "spacesim_local_physics": False}

    def close(self) -> None:
        self._remote.close()
