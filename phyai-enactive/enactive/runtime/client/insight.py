"""Episode-local policy driver for the INSIGHT native rollout."""
from __future__ import annotations

import hashlib
import json
import math
import time

from enactive.runtime.client.policy import EnactiveServerClient, PolicyServerProtocolError
from enactive.runtime.simulator.continuous import canonical_response_to_trajectory
from enactive.runtime.simulator.insight import InsightConfig, canonical_observation, waypoint_from_delta


# A cut that lands exactly on the cap can land a few ulps above it, which the
# rollout would read as a clipped action. Solving against a slightly smaller cap
# keeps every emitted step inside the contract the executor checks.
_CAP_FLOAT_MARGIN = 1.0 - 1e-9


def first_control_step(trajectory, *, max_translation_m, max_yaw_deg):
    """Select one native control step from a canonical cumulative trajectory.

    The model rows are spatial samples, not benchmark control steps. Walk the
    planned polyline from its origin until either the horizontal arc budget or
    the yaw budget is reached, interpolate that point, and return it as one
    start-frame ``[dx, dy, dz, dyaw_deg]`` waypoint. The caller re-plans from
    the next observation instead of queueing the rest of the model chunk.
    """
    translation_cap = max_translation_m * _CAP_FLOAT_MARGIN
    yaw_cap = max_yaw_deg * _CAP_FLOAT_MARGIN
    points = [tuple(float(value) for value in row[:4]) for row in trajectory]
    previous = (0.0, 0.0, 0.0, 0.0)
    travelled = 0.0

    for target in points:
        dx, dy = target[0] - previous[0], target[1] - previous[1]
        segment_length = math.hypot(dx, dy)
        fraction = 1.0
        remaining = translation_cap - travelled
        if segment_length > remaining:
            fraction = max(0.0, remaining / segment_length)

        yaw_delta = target[3] - previous[3]
        if yaw_delta > 0.0 and target[3] > yaw_cap:
            fraction = min(fraction, max(0.0, (yaw_cap - previous[3]) / yaw_delta))
        elif yaw_delta < 0.0 and target[3] < -yaw_cap:
            fraction = min(fraction, max(0.0, (-yaw_cap - previous[3]) / yaw_delta))

        selected = tuple(previous[index] + fraction * (target[index] - previous[index])
                         for index in range(4))
        travelled += fraction * segment_length
        if fraction < 1.0 or travelled >= translation_cap or abs(selected[3]) >= yaw_cap:
            return list(selected)
        previous = target

    return list(previous)


class EnactivePolicyDriver:
    def __init__(self, client: EnactiveServerClient, *, config: InsightConfig, identity: dict[str, str], scene_id: str):
        if set(identity) != {"assignment_id", "env_id", "episode_id"} or not all(identity.values()):
            raise ValueError("INSIGHT driver requires a complete episode identity")
        self.client, self.config = client, config
        self.identity, self.scene_id = dict(identity), scene_id
        self.reset("", episode_id=identity["episode_id"])

    def reset(self, instruction: str, *, episode_id: str, first_frame_rgb=None):
        if episode_id != self.identity["episode_id"]:
            raise ValueError("driver identity does not match episode")
        self.instruction = instruction
        self._origin = None
        self._pending_history = []
        self._trajectory = []
        self._last_observation = None
        self._native_frame_id = None
        self._last_step = -1
        self._source_request_id = ""
        return {"success": True}

    def _observe(self, observation, step):
        if self._origin is None:
            self._origin = observation.pose
        canonical = canonical_observation(observation, origin=self._origin, identity=self.identity,
                                          instruction=self.instruction, scene_id=self.scene_id,
                                          step=step, config=self.config)
        state = canonical["state_xyzyaw"]
        point = [float(state[0]), float(state[1]), float(state[3])]
        if step == self._last_step:
            self._trajectory[-1] = point
        else:
            if step != self._last_step + 1:
                raise ValueError("INSIGHT observations must arrive in episode step order")
            self._trajectory.append(point)
            self._pending_history.append({"seq": step, "timestamp_s": step * self.config.control["dt_sec"],
                                          "rgb": canonical["rgb"], "state_xyzyaw": state})
        self._last_observation, self._last_step = canonical, step
        self._native_frame_id = observation.frame_id
        return canonical

    def act(self, observation, *, episode_id: str, frame_id: int):
        from insight_bench.vln_runtime.policy.client import PolicyResponse

        if episode_id != self.identity["episode_id"]:
            raise ValueError("act episode identity mismatch")
        canonical = self._observe(observation, frame_id)
        started = time.monotonic()
        digest = hashlib.sha256(json.dumps([self.identity, frame_id], sort_keys=True).encode()).hexdigest()
        self._source_request_id = f"insight-act-{digest}"
        request = {**canonical, "request_id": self._source_request_id,
                   "history_samples": list(self._pending_history)}
        result = self.client.act(request)
        if type(result.get("stop")) is not bool:
            raise PolicyServerProtocolError("INSIGHT requires an explicit boolean stop")
        elapsed = (time.monotonic() - started) * 1000
        self._pending_history.clear()
        if result["stop"]:
            return PolicyResponse(success=True, action_name="STOP", inference_time_ms=elapsed)
        trajectory = canonical_response_to_trajectory(result, consumer="INSIGHT")
        if (type(result.get("chunk_execute_horizon")) is not int or
                result["chunk_execute_horizon"] != self.config.chunk_execute_horizon):
            raise PolicyServerProtocolError("INSIGHT response K differs from the requested chunk_execute_horizon")
        values = first_control_step(
            trajectory,
            max_translation_m=self.config.control["max_horizontal_step_m"],
            max_yaw_deg=self.config.control["max_yaw_step_deg"],
        )
        source = {"format": "relative_delta_xyzyaw", "unit": {"xyz": "m", "yaw": "deg"},
                  "values": list(values), "request_id": self._source_request_id,
                  "planning_horizon": self.config.chunk_execute_horizon}
        return PolicyResponse(success=True, action_name="WAYPOINT", waypoint=waypoint_from_delta(values),
                              inference_time_ms=elapsed, extra={"source_action": source})

    def on_action_executed(self, *, action_limited: bool):
        # No queued prefix remains to discard; the next act always re-plans.
        return None

    def finish(self, observation, *, episode_id: str):
        if episode_id != self.identity["episode_id"]:
            raise ValueError("finish episode identity mismatch")
        step = max(0, self._last_step + int(observation.frame_id != self._native_frame_id))
        self._observe(observation, step)
        self._pending_history.clear()
        return {"success": True}

    def end_observation(self) -> dict:
        return {**self.identity, "client_trajectory_xyyaw_m": list(self._trajectory)}
