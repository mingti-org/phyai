"""Quantile dtype contracts, including the independent original NumPy owner."""

from copy import deepcopy
import json

import numpy as np
import pytest

from enactive.core.checkpoint.policy_normalization import PolicyNormalizer
from enactive.core.common.quantiles import normalize_quantiles, unnormalize_quantiles

MIXED = "float32_input_float64_stats"


def _stats(width):
    return {
        "q01": np.linspace(-1.314567891, -0.031456789, width).tolist(),
        "q99": np.linspace(0.298765432, 2.198765432, width).tolist(),
        "valid_dim": width,
    }


@pytest.mark.parametrize("mode,dtype", [(None, np.float32), ("float32", np.float32), ("float64", np.float64)])
def test_existing_arithmetic_keeps_complete_values_and_dtype(mode, dtype):
    stats = _stats(8)
    x = np.random.default_rng(2026).normal(size=(16, 10, 32)).astype(np.float32)
    value, lo, hi = x.astype(dtype), np.array(stats["q01"], dtype=dtype), np.array(stats["q99"], dtype=dtype)
    expected = (value[..., :8] - lo) / (hi - lo + 1e-6) * 2.0 - 1.0
    actual = normalize_quantiles(x[..., :8], stats, arithmetic=mode)
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)
    expected = np.concatenate(((value[..., :8] + 1.0) / 2.0 * (hi - lo + 1e-6) + lo, value[..., 8:]), -1)
    actual = unnormalize_quantiles(x, stats, arithmetic=mode)
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("arithmetic", ["float64", MIXED])
def test_policy_normalizer_rejects_physical_action_overflow_when_casting_to_float32(arithmetic):
    owner = PolicyNormalizer.from_payload({
        "state": {"q01": [-1.0], "q99": [1.0]},
        "action": {"q01": [-3.0], "q99": [3.0], "normalization_arithmetic": arithmetic},
    })

    with np.errstate(over="raise"), pytest.raises(ValueError, match="only finite values"):
        owner.denormalize_actions(np.array([[3e38]], dtype=np.float32))


def test_mixed_arithmetic_matches_original_owner_state_action_and_portable_reload(tmp_path):
    transforms = pytest.importorskip("openpi.transforms")
    normalizer = pytest.importorskip("openpi.shared.normalize")
    physical = {"state": _stats(9), "actions": _stats(8)}
    source = {
        name: normalizer.NormStats(
            mean=np.zeros(len(stats["q01"])),
            std=np.ones(len(stats["q01"])),
            q01=np.asarray(stats["q01"], np.float64),
            q99=np.asarray(stats["q99"], np.float64),
        )
        for name, stats in physical.items()
    }
    declared = deepcopy(physical)
    for stats in declared.values():
        stats["normalization_arithmetic"] = MIXED
    (tmp_path / "normalization.json").write_text(json.dumps(declared))
    owner = PolicyNormalizer.from_checkpoint(tmp_path, {"normalization_file": "normalization.json"})
    rng = np.random.default_rng(2026)
    states = rng.uniform(-2.5, 2.5, (16, 9)).astype(np.float32)
    actions = rng.normal(size=(16, 10, 32)).astype(np.float32)
    inputs = {"state": states, "actions": actions[..., :8]}
    expected = transforms.Normalize(source, use_quantiles=True)(deepcopy(inputs))
    actual_state = np.stack([owner.normalize_state(row) for row in states])
    assert actual_state.dtype == expected["state"].dtype == np.float64
    np.testing.assert_array_equal(actual_state, expected["state"])
    np.testing.assert_array_equal(normalize_quantiles(actions[..., :8], declared["actions"]), expected["actions"])
    decoded = transforms.Unnormalize(source, use_quantiles=True)(
        {"state": expected["state"], "actions": actions},
    )["actions"]
    np.testing.assert_array_equal(unnormalize_quantiles(actions, declared["actions"]), decoded)
    physical_actions = np.stack([owner.denormalize_actions(row) for row in actions])
    assert physical_actions.dtype == np.float32
    np.testing.assert_array_equal(physical_actions, decoded[..., :8].astype(np.float32))
    # A blanket FP64 cast would silently change the leading action operations.
    full64 = unnormalize_quantiles(actions, declared["actions"], arithmetic="float64")
    assert np.any(full64[..., :8] != decoded[..., :8])


def test_mixed_source_declaration_reaches_shared_dataset_statistics(tmp_path):
    from enactive.data.trajectory.maniskill import ManiSkillJointDataset
    from tools.ci.test_maniskill_joint_data import _fixture

    _fixture(tmp_path)
    dataset = ManiSkillJointDataset(tmp_path, normalization_arithmetic=MIXED)
    assert dataset.normalization_arithmetic == MIXED
    assert all(stats["normalization_arithmetic"] == MIXED for stats in dataset.norm_stats.values())
    assert dataset[0]["sample_meta"]["normalization_arithmetic"] == MIXED
