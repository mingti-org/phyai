from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from enactive.runtime.inference.common.action_noise import (
    DEFAULT_ACTION_NOISE_NAMESPACE,
    normalize_action_noise_namespace,
    prepare_action_noise,
    resolve_rollout_index,
    stable_action_noise_seed,
)
from enactive.modeling.models.common.stream_capabilities import EnactiveStreamCapabilities


class _NoiseModel:
    def __init__(self, *, supports_initial_noise=True) -> None:
        self.config = SimpleNamespace(action_horizon=3)
        self.capabilities = EnactiveStreamCapabilities(
            generator_sampling_keys=frozenset({"initial_noise"}) if supports_initial_noise else frozenset(),
        )

    def get_stream_capabilities(self):
        return self.capabilities

    def resolve_action_dim(self):
        return 4


def _prepare(model, **overrides):
    kwargs = {
        "model": model,
        "action_input": {"state": torch.zeros(1, 1, 4)},
        "mode": "auto",
        "base_seed": 17,
        "namespace": "checkpoint-23000",
        "simulator": "ue",
        "task_type": "vln",
        "split": "val_seen",
        "episode_id": "episode-12",
        "scene_id": "scene-1",
        "rollout_index": 2,
        "rollout_index_source": "rollout_index",
        "decision_index": 5,
        "environment_step": 40,
        "std": 1.0,
    }
    kwargs.update(overrides)
    return prepare_action_noise(**kwargs)


def test_stable_noise_is_order_independent_and_auditable() -> None:
    model = _NoiseModel()

    first = _prepare(model)
    torch.randn(128)
    unrelated = _prepare(model, episode_id="other-episode", decision_index=19)
    second = _prepare(model)

    assert first.metadata["effective_mode"] == "stable_gaussian"
    assert list(first.initial_noise.shape) == [1, 3, 4]
    assert first.metadata["seed"] == second.metadata["seed"]
    assert first.metadata["initial_noise_sha256"] == second.metadata["initial_noise_sha256"]
    assert torch.equal(first.initial_noise, second.initial_noise)
    assert not torch.equal(first.initial_noise, unrelated.initial_noise)


def test_stable_noise_changes_for_namespace_rollout_and_decision() -> None:
    model = _NoiseModel()
    baseline = _prepare(model)

    next_rollout = _prepare(model, rollout_index=3)
    next_decision = _prepare(model, decision_index=6)
    other_namespace = _prepare(model, namespace="independent-comparison")

    assert baseline.metadata["seed"] != next_rollout.metadata["seed"]
    assert baseline.metadata["seed"] != next_decision.metadata["seed"]
    assert baseline.metadata["seed"] != other_namespace.metadata["seed"]


def test_auto_falls_back_but_stable_fails_for_unsupported_model() -> None:
    model = _NoiseModel(supports_initial_noise=False)

    automatic = _prepare(model)
    assert automatic.initial_noise is None
    assert automatic.metadata["fallback_reason"] == "model_does_not_support_explicit_initial_noise"

    with pytest.raises(TypeError, match="initial_noise"):
        _prepare(model, mode="stable")


def test_random_mode_delegates_to_model_rng() -> None:
    model = _NoiseModel()
    prepared = _prepare(model, mode="random")

    assert prepared.initial_noise is None
    assert prepared.metadata["effective_mode"] == "model_managed"


def test_rollout_index_resolves_nested_benchmark_metadata() -> None:
    assert resolve_rollout_index({"observation": {"rollout_index": 4}}) == (
        4,
        "rollout_index",
    )
    assert resolve_rollout_index({"run_metadata": {"group_rollout_index": "7"}}) == (
        7,
        "group_rollout_index",
    )
    assert resolve_rollout_index({}) == (0, "default")


def test_seed_and_default_namespace_contract() -> None:
    seed, digest = stable_action_noise_seed({"b": 2, "a": 1})

    assert seed == 4838428403541468931
    assert digest == "43258cff783fe7036d8a43033f830adfc60ec037382473548ac742b888292777"
    assert normalize_action_noise_namespace(None) == DEFAULT_ACTION_NOISE_NAMESPACE
    assert normalize_action_noise_namespace("") == DEFAULT_ACTION_NOISE_NAMESPACE
    assert normalize_action_noise_namespace(" paired-baseline ") == "paired-baseline"


def test_empty_namespace_matches_the_shared_default() -> None:
    model = _NoiseModel()

    implicit = _prepare(model, namespace="")
    explicit = _prepare(model, namespace=DEFAULT_ACTION_NOISE_NAMESPACE)

    assert implicit.metadata["namespace"] == DEFAULT_ACTION_NOISE_NAMESPACE
    assert implicit.metadata["seed"] == explicit.metadata["seed"]
    assert torch.equal(implicit.initial_noise, explicit.initial_noise)
