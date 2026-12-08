"""The HM3D velocity action honours ``habitat_sim_v0.allow_sliding``.

habitat-lab's nav ``VelocityAction`` hard-codes ``try_step_no_sliding``, so a
velocity command that grazes an obstacle loses its whole translation while its
rotation still applies; that is what pinned Job 3155's agent against walls.
``allow_sliding`` must select the sliding filter instead, the same filter the
discrete actions of the challenge baseline and public ObjectNav agents use.
"""

import math
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from enactive.runtime.simulator.hm3d_worker import SlidingVelocityAction, velocity_translation_filter
from enactive.runtime.simulator.hm3d_worker import validate_native_velocity_api


def test_generic_habitat_has_actionable_environment_error():
    with pytest.raises(RuntimeError, match="--hm3d-python"):
        validate_native_velocity_api(type("GenericVelocityAction", (), {}))
    validate_native_velocity_api(type("ChallengeVelocityAction", (), {"_preprocess_action": lambda: None}))


class FakeVector:
    def __init__(self, values):
        self.values = [float(v) for v in values]

    def __iter__(self):
        return iter(self.values)

    def __sub__(self, other):
        return FakeVector([a - b for a, b in zip(self.values, other.values)])

    def dot(self):
        return float(sum(v * v for v in self.values))


class FakeQuaternion:
    def __init__(self, vector, scalar):
        self.vector = [float(v) for v in vector]
        self.scalar = float(scalar)

    # habitat-sim exposes the same rotation as (imag, real); the action reads it.
    imag = property(lambda self: np.asarray(self.vector))
    real = property(lambda self: self.scalar)


class FakeRigidState:
    def __init__(self, rotation, translation):
        self.rotation = rotation
        self.translation = translation


@pytest.fixture
def stub_habitat_modules(monkeypatch):
    """The sliding branch imports magnum/habitat_sim lazily; stub them here."""

    magnum = NS(Vector3=lambda values: FakeVector(values),
                Quaternion=lambda vector, scalar: FakeQuaternion(vector, scalar))
    habitat_sim = NS(RigidState=FakeRigidState)
    monkeypatch.setitem(sys.modules, "magnum", magnum)
    monkeypatch.setitem(sys.modules, "habitat_sim", habitat_sim)


class FakeSim:
    """Records which translation filter the action used."""

    def __init__(self, *, allow_sliding: bool, blocked: bool):
        self.config = NS(sim_cfg=NS(allow_sliding=allow_sliding))
        self.blocked = blocked
        self.calls = []
        self._prev_sim_obs = {}
        self._state = NS(position=FakeVector([0.0, 1.5, 0.0]),
                         rotation=FakeQuaternion([0.0, 0.0, 0.0], 1.0))
        self.pathfinder = NS(try_step_no_sliding=self._no_sliding)
        self.sliding_steps = 0

    def _no_sliding(self, start, end):
        self.calls.append("no_sliding")
        return start if self.blocked else end

    def step_filter(self, start, end):
        self.calls.append("step_filter")
        if self.blocked:
            # Sliding keeps the component along the free direction.
            self.sliding_steps += 1
            return FakeVector([0.0, start.values[1], start.values[2] - 0.0276])
        return end

    def get_agent_state(self):
        return self._state

    def set_agent_state(self, position, rotation, reset_sensors=False):
        self._state = NS(position=position, rotation=FakeQuaternion(rotation[:3], rotation[3]))


class FakeVelocityControl:
    def __init__(self):
        self.last_rotation = None

    def integrate_transform(self, time_step, rigid_state):
        # One tick at 0.3 m/s along -Z.
        moved = FakeVector(rigid_state.translation.values[:2] + [rigid_state.translation.values[2] - 0.3 * time_step])
        self.last_rotation = FakeQuaternion([0.0, 0.0, 0.0], 1.0)
        return NS(translation=moved, rotation=self.last_rotation)


def observation_rotation(state):
    """Exactly how habitat-lab's ``_get_agent_observation`` reads the pose."""

    return [*state.rotation.vector, state.rotation.scalar]


class FakeUpstreamAction:
    """Stands in for habitat-lab's VelocityAction on the flag-off path."""

    def __init__(self, sim):
        self._sim = sim
        self._time_step = 0.1
        self.vel_control = FakeVelocityControl()

    def _apply_velocity_action(self, linear_velocity, angular_velocity, time_step=None):
        step = self._time_step if time_step is None else time_step
        start = self._sim.get_agent_state().position
        end = FakeVector(start.values[:2] + [start.values[2] - linear_velocity * step])
        self._sim.pathfinder.try_step_no_sliding(start, end)
        return self._sim.get_agent_state()


def make_action(sim):
    class Action(SlidingVelocityAction, FakeUpstreamAction):
        pass

    return Action(sim)


def test_translation_filter_follows_the_configured_flag():
    blocked = FakeSim(allow_sliding=False, blocked=True)
    assert velocity_translation_filter(blocked) == blocked.pathfinder.try_step_no_sliding
    sliding = FakeSim(allow_sliding=True, blocked=True)
    assert velocity_translation_filter(sliding) == sliding.step_filter


def test_flag_off_keeps_the_upstream_no_sliding_behaviour():
    sim = FakeSim(allow_sliding=False, blocked=True)
    action = make_action(sim)
    action._apply_velocity_action(0.3, 0.0)
    assert sim.calls == ["no_sliding"]
    assert sim.sliding_steps == 0
    # Blocked: the position is unchanged, matching the pinned behaviour.
    assert sim.get_agent_state().position.values[2] == pytest.approx(0.0)


def test_flag_on_slides_the_blocked_translation(stub_habitat_modules):
    sim = FakeSim(allow_sliding=True, blocked=True)
    action = make_action(sim)
    action._apply_velocity_action(0.3, 0.0)
    assert sim.calls == ["step_filter"]
    assert "no_sliding" not in sim.calls
    # Sliding moves the agent instead of pinning it.
    assert sim.get_agent_state().position.values[2] == pytest.approx(-0.0276)


def test_flag_on_keeps_free_translation_intact(stub_habitat_modules):
    sim = FakeSim(allow_sliding=True, blocked=False)
    action = make_action(sim)
    action._apply_velocity_action(0.3, 0.0)
    assert sim.calls == ["step_filter"]
    assert sim.get_agent_state().position.values[2] == pytest.approx(-0.03)
    assert sim._prev_sim_obs["collided"] is False


def test_flag_on_still_applies_rotation_and_reports_collision(stub_habitat_modules):
    sim = FakeSim(allow_sliding=True, blocked=True)
    action = make_action(sim)
    action._apply_velocity_action(0.0, math.pi / 4.0)
    assert sim.calls == ["step_filter"]
    assert sim._prev_sim_obs["collided"] is True
    assert np.isfinite(sim.get_agent_state().position.values).all()


@pytest.mark.parametrize("blocked", [False, True])
def test_flag_on_returns_a_state_the_observation_step_can_read(stub_habitat_modules, blocked):
    """habitat-lab reads ``rotation.vector``/``.scalar`` off the returned state.

    Returning the plain simulator state (a numpy quaternion) raises
    ``AttributeError: 'quaternion.quaternion' object has no attribute 'vector'``
    inside ``VelocityAction._get_agent_observation``.
    """

    sim = FakeSim(allow_sliding=True, blocked=blocked)
    action = make_action(sim)
    state = action._apply_velocity_action(0.3, 0.0)
    assert state.rotation is action.vel_control.last_rotation
    assert observation_rotation(state) == [0.0, 0.0, 0.0, 1.0]
