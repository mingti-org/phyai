"""Reset fixture RNG must not leak through a reused public LIBERO profile."""

from pathlib import Path

import numpy as np
import pytest

from enactive.runtime.simulator.mujoco.libero_profile import LiberoEnvironmentProfile


class FixtureWorker:
    def __init__(self, options, *, fail_reset=False, changed_catalogue=False, fail_close=False, malformed=None):
        self.options = options
        self.rng = np.random.RandomState(options["seed"])
        self.closed = False
        self.fail_reset = fail_reset
        self.fail_close = fail_close
        self.hello = {
            "episodes": [
                dict(
                    episode_id=f"episode-{i}",
                    instruction="place bowl",
                    scene_id="libero_spatial",
                    task_id=i // 2,
                    trial_index=i % 2,
                    split="spatial",
                    max_steps=220,
                    max_act_calls=44,
                )
                for i in range(4)
            ]
        }
        if changed_catalogue:
            self.hello["episodes"][0]["trial_index"] = 9
        if malformed == "missing":
            del self.hello["episodes"][0]["max_steps"]
        elif malformed == "invalid":
            self.hello["episodes"][0]["max_steps"] = "not-an-integer"

    def request(self, command):
        assert not self.closed
        if command["command"] == "step":
            self.rng.uniform(size=71)
            return {"ok": True}
        assert command["command"] == "reset"
        if self.fail_reset:
            raise RuntimeError("reset failed")
        # Like SDK fixtures, these model values are randomized by reset and are
        # NOT overwritten by restoring a flat data/qpos initial state.
        fixture = self.rng.uniform(size=3)
        qpos = np.array([command["task_id"], command["trial_index"]], dtype=float)
        return {
            "observation": dict(
                fixture=fixture, proprio=qpos, rgb=np.tile(fixture, (2, 2, 1)), episode_id=command["episode_id"]
            )
        }

    def close(self):
        self.closed = True
        if self.fail_close:
            raise RuntimeError("close failed")


def profile(*, failures=None, variant="standard"):
    workers = []

    def factory(**options):
        worker = FixtureWorker(options, **(failures or {}).get(len(workers), {}))
        workers.append(worker)
        return worker

    value = LiberoEnvironmentProfile(
        env_root=Path("/sdk"),
        env_python=Path("/sdk/python"),
        env_variant=variant,
        env_config="libero_spatial",
        num_episodes=4,
        trials_per_task=2,
        execute_horizon=5,
        seed=17,
        max_steps=220,
        perception_resolution=128,
        worker_factory=factory,
    )
    return value, workers


def same(a, b):
    assert a.keys() == b.keys()
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])


@pytest.mark.parametrize("variant", ["standard", "pro"])
def test_reset_reused_catalogue_matches_fresh_after_history_and_task_change(variant):
    shared, workers = profile(variant=variant)
    specs = shared.episodes()
    assert shared.episodes() == specs and len(workers) == 1
    for spec in specs:
        spec.extra["backend"] = "mujoco"  # Actual canonical client decoration.
    first = shared.reset(specs[0])["observation"]
    assert len(workers) == 1  # Catalogue construction is not an episode reset.
    shared.step([[0.0] * 7])
    for index in (1, 2, 0):
        actual = shared.reset(specs[index])["observation"]
        fresh, other = profile(variant=variant)
        expected = fresh.reset(fresh.episodes()[index])["observation"]
        same(actual, expected)
        assert workers[-2].closed
        assert workers[-1].options == workers[0].options == other[0].options
        fresh.close()
    same(actual, first)
    shared.close()
    assert all(w.closed for w in workers)


def test_fake_demonstrates_flat_state_alone_does_not_reset_fixtures():
    p, workers = profile()
    spec = p.episodes()[0]
    command = dict(command="reset", task_id=0, trial_index=0, episode_id=spec.episode_id)
    a = workers[0].request(command)["observation"]
    b = workers[0].request(command)["observation"]
    np.testing.assert_array_equal(a["proprio"], b["proprio"])
    assert not np.array_equal(a["fixture"], b["fixture"])
    p.close()


@pytest.mark.parametrize("failure_index", [0, 1])
def test_failed_reset_discards_worker_and_retries_from_clean_state(failure_index):
    p, workers = profile(failures={failure_index: {"fail_reset": True}})
    specs = p.episodes()
    if failure_index:
        p.reset(specs[0])
    with pytest.raises(RuntimeError, match="reset failed"):
        p.reset(specs[1])
    assert workers[-1].closed and p._worker is None
    actual = p.reset(specs[1])["observation"]
    fresh, _ = profile()
    same(actual, fresh.reset(fresh.episodes()[1])["observation"])
    p.close()
    fresh.close()


def test_recreated_worker_changed_catalogue_is_rejected_and_closed():
    p, workers = profile(failures={1: {"changed_catalogue": True}})
    specs = p.episodes()
    p.reset(specs[0])
    with pytest.raises(RuntimeError, match="catalogue changed"):
        p.reset(specs[1])
    assert all(w.closed for w in workers) and p._worker is None
    assert p.episodes() == specs
    p.reset(specs[1])
    p.close()


def test_explicit_close_clears_reset_lifecycle_even_if_close_raises():
    p, workers = profile(failures={0: {"fail_close": True}})
    spec = p.episodes()[0]
    expected = p.reset(spec)["observation"]
    with pytest.raises(RuntimeError, match="close failed"):
        p.close()
    assert p._worker is None
    actual = p.reset(spec)["observation"]
    same(actual, expected)
    assert len(workers) == 2
    p.close()


@pytest.mark.parametrize("malformed,error", [("missing", KeyError), ("invalid", ValueError)])
def test_malformed_rebuilt_catalogue_closes_new_worker_and_keeps_old_specs(malformed, error):
    p, workers = profile(failures={1: {"malformed": malformed}})
    specs = p.episodes()
    p.reset(specs[0])
    with pytest.raises(error):
        p.reset(specs[1])
    assert workers[0].closed and workers[1].closed and p._worker is None
    assert p._specs == specs
    assert p.episodes() == specs
    p.reset(specs[1])
    p.close()


@pytest.mark.parametrize("malformed,error", [("missing", KeyError), ("invalid", ValueError)])
def test_malformed_first_catalogue_closes_worker(malformed, error):
    p, workers = profile(failures={0: {"malformed": malformed}})
    with pytest.raises(error):
        p.episodes()
    assert workers[0].closed and p._worker is None and p._specs == []
    assert len(p.episodes()) == 4
    p.close()
