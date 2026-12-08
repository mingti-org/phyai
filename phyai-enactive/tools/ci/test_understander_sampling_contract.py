from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from enactive.core.common.understander_sampling import (
    normalize_understander_sampling_config,
    sample_history_indices,
    sample_timestamp_history_indices,
    sample_understander_indices,
)
from enactive.core.config.validation import validate_data_config
from enactive.core.config.visual_memory import normalize_visual_memory_config
from enactive.training.sft.args import ModelArguments
from enactive.training.sft.model_wiring import build_visual_memory_config
from enactive.data.trajectory.map.transform.sampling import (
    compute_understander_indices,
)
from enactive.data.trajectory.sharded.step_extractor import (
    understander_sampling_indices,
)
from enactive.runtime.inference.navigation.history_profiles import (
    build_history_profile_catalog,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_CONFIG_ROOT = REPO_ROOT / "scripts/configs/data"


def test_timestamp_history_is_causal_and_pads_only_within_the_episode() -> None:
    timestamps = np.asarray([2.0, 2.04, 2.19, 2.21, 2.5])
    indices = sample_timestamp_history_indices(timestamps, num_frames=4, interval_seconds=0.2)
    np.testing.assert_array_equal(indices, [0, 1, 3, 4])
    targets = timestamps[-1] - np.arange(3, -1, -1) * 0.2
    assert np.all(timestamps[indices[1:]] <= targets[1:])
    # Additional observations after the selected target never replace the
    # nearest preceding observation with one from the future.
    np.testing.assert_array_equal(
        sample_timestamp_history_indices([4.0, 4.0, 4.3], num_frames=3, interval_seconds=0.2),
        [0, 1, 2],
    )
    np.testing.assert_array_equal(
        sample_timestamp_history_indices([9.0], num_frames=4, interval_seconds=0.2),
        [0, 0, 0, 0],
    )


def test_shared_history_selector_matches_legacy_timestamp_contract() -> None:
    timestamps = np.asarray([0.0, 0.07, 0.2, 0.31, 0.5])
    expected = sample_timestamp_history_indices(timestamps, num_frames=4, interval_seconds=0.2)
    actual = sample_history_indices(
        timestamps=timestamps,
        config={"mode": "timestamp", "num_frames": 4, "interval_seconds": 0.2},
    )
    np.testing.assert_array_equal(actual, expected)


def test_visual_memory_sampling_persists_explicit_timestamp_interval() -> None:
    config = normalize_visual_memory_config({
        "type": "video_vit",
        "history": {
            "num_frames": 3,
            "interval_seconds": 0.2,
            "sampling": {"mode": "timestamp"},
        },
    })
    assert config["history"]["sampling"] == {"mode": "timestamp"}
    timestamps = np.asarray([0.0, 0.1, 0.2, 0.4])
    sampling = dict(config["history"]["sampling"])
    sampling.update(
        num_frames=config["history"]["num_frames"],
        interval_seconds=config["history"]["interval_seconds"],
    )
    np.testing.assert_array_equal(sample_history_indices(timestamps=timestamps, config=sampling), [0, 2, 3])


def test_shared_history_selector_reuses_navigation_frame_modes() -> None:
    timestamps = np.arange(11, dtype=np.float64) * 0.03
    states = np.stack([np.arange(11), np.zeros(11), np.zeros(11), np.zeros(11)], axis=1)
    expected = sample_understander_indices(
        current_index=10, max_length=11, states=states,
        config={"mode": "latest", "include_start": False}, num_frames=4,
    )
    actual = sample_history_indices(
        timestamps=timestamps, states=states,
        config={"mode": "latest", "include_start": False}, num_frames=4,
    )
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("current", [3, 6, 7, 9])
def test_timestamp_history_keeps_frames_at_decimal_interval_boundaries(current) -> None:
    np.testing.assert_array_equal(
        sample_timestamp_history_indices(
            np.arange(current + 1) / 10.0, num_frames=4, interval_seconds=0.1,
        ),
        np.arange(current - 3, current + 1),
    )


@pytest.mark.parametrize("timestamps", [[], [[0.0]], [float("nan")], [float("inf")], [2.0, 1.0]])
def test_timestamp_history_rejects_invalid_observation_times(timestamps) -> None:
    with pytest.raises(ValueError, match="timestamps"):
        sample_timestamp_history_indices(timestamps, num_frames=3, interval_seconds=0.2)


@pytest.mark.parametrize(
    ("num_frames", "interval_seconds"),
    [(True, 1.0), (0, 1.0), (2.0, 1.0), (2, False), (2, 0), (2, -1), (2, float("inf"))],
)
def test_timestamp_history_rejects_invalid_contract(num_frames, interval_seconds) -> None:
    with pytest.raises(ValueError):
        sample_timestamp_history_indices([0.0], num_frames=num_frames, interval_seconds=interval_seconds)


def test_visual_memory_history_configuration_preserves_default_and_requires_video_vit() -> None:
    assert normalize_visual_memory_config(None) == {"type": "native"}
    assert normalize_visual_memory_config("video_vit") == {"type": "video_vit"}
    config = normalize_visual_memory_config({"type": "video_vit", "history": {"num_frames": 3}})
    assert config["history"] == {
        "num_frames": 3, "interval_seconds": 1.0, "views": ["base"],
    }
    for history in ({"num_frames": 2},):
        with pytest.raises(ValueError, match="requires visual_memory.type=video_vit"):
            normalize_visual_memory_config({"type": "native", "history": history})
    explicit = normalize_visual_memory_config({
        "type": "video_vit",
        "history": {"num_frames": 3, "interval_seconds": 0.2, "sampling": {"mode": "timestamp"}},
    })
    assert explicit["history"]["sampling"] == {"mode": "timestamp"}


def test_visual_history_accepts_navigation_sampling_modes() -> None:
    config = normalize_visual_memory_config({
        "type": "video_vit",
        "history": {"num_frames": 3, "sampling": {"mode": "frame_ebbinghaus", "k": 3.0}},
    })
    assert config["history"]["sampling"] == {"mode": "frame_ebbinghaus", "k": 3.0}


def test_grouped_visual_memory_is_the_single_model_history_entrypoint() -> None:
    args = ModelArguments(visual_memory=json.dumps({
        "type": "video_vit",
        "history": {
            "num_frames": 10,
            "sampling": {"mode": "frame_ebbinghaus", "k": 3.0},
            "views": ["front"],
        },
    }))
    config = build_visual_memory_config(args)
    assert config["history"]["sampling"]["mode"] == "frame_ebbinghaus"
    assert config["history"]["num_frames"] == 10


@pytest.mark.parametrize(
    "history",
    [
        None, [], {"enabled": True}, {"num_frames": True}, {"num_frames": 1.5},
        {"num_frames": 0}, {"interval_seconds": True}, {"interval_seconds": 0},
        {"interval_seconds": "1.0"}, {"interval_seconds": float("nan")},
        {"include_proprio": "false"}, {"views": []}, {"views": "base"},
        {"views": ["base", "base"]}, {"views": [None]},
    ],
)
def test_visual_memory_history_configuration_is_strict(history) -> None:
    with pytest.raises(ValueError, match="visual_memory.history"):
        normalize_visual_memory_config({"type": "video_vit", "history": history})


@pytest.mark.parametrize("history", [None, {"num_frames": 1}, {"num_frames": 3}])
@pytest.mark.parametrize("infer_generate", [False, True])
@pytest.mark.parametrize("sampling", ["timestamp", "frame_ebbinghaus", "replan_sparse"])
def test_history_generation_guard_preserves_existing_and_single_frame_modes(history, infer_generate, sampling):
    from enactive.core.config.visual_memory import validate_visual_history_generation

    memory = {"type": "video_vit"}
    if history is not None:
        memory["history"] = {**history, "sampling": {"mode": sampling}}
    unsupported = bool(infer_generate and history and history.get("num_frames", 1) > 1)
    if unsupported:
        with pytest.raises(ValueError, match="generated-label inference would omit history"):
            validate_visual_history_generation(memory, infer_generate=infer_generate, physical_history=True)
    else:
        validate_visual_history_generation(memory, infer_generate=infer_generate, physical_history=True)


def _weighted_mixed_config(*, latest_weight: float, sparse_weight: float) -> dict:
    return {
        "mode": "weighted_mixed",
        "seed": 42,
        "choices": [
            {
                "mode": "latest",
                "include_start": False,
                "include_current": True,
                "weight": latest_weight,
            },
            {
                "mode": "replan_sparse",
                "stride": 5,
                "include_start": False,
                "include_current": True,
                "weight": sparse_weight,
            },
        ],
    }


def test_weighted_mixed_requires_every_choice_weight() -> None:
    config = _weighted_mixed_config(latest_weight=0.7, sparse_weight=0.3)
    config["choices"][1].pop("weight")

    with pytest.raises(ValueError, match="requires an explicit weight for every choice"):
        normalize_understander_sampling_config(config)

    data_config = {
        "action_horizon": 16,
        "understander_sampling": config,
        "datasets": [{"adapter": "habitat_discrete_pose", "path": "datasets/example"}],
    }
    report = validate_data_config(data_config, repo=REPO_ROOT)
    assert any(issue.code == "data.understander_sampling" for issue in report.errors)


@pytest.mark.parametrize("retired_mode", ["mixed", "task_adaptive_mixed"])
def test_retired_mixed_aliases_are_not_public_modes(retired_mode: str) -> None:
    with pytest.raises(ValueError, match="understander_sampling.mode must be one of"):
        normalize_understander_sampling_config(
            {"mode": retired_mode, "choices": [{"mode": "latest"}]}
        )


@pytest.mark.parametrize(
    "config",
    [
        {"mode": "latest", "num_framez": 4},
        {
            "mode": "weighted_mixed",
            "choices": [{"mode": "latest", "strdie": 2, "weight": 1.0}],
        },
        {"mode": "latest", "k_range": [1.0]},
        {"mode": "latest", "stride_range": [1.5, 3]},
        {"mode": "latest", "num_frames": True},
        {"mode": "latest", "include_start": "false"},
        {"mode": "latest", "gamma": "1.0"},
        {"mode": "latest", "stride": 0},
        {"mode": "latest", "recent_m": float("inf")},
        {"mode": "latest", "distance_metric": "xyz"},
        {"mode": "latest", "pad_mode": "zero"},
        {"mode": "latest", "seed": 1.5},
        {"mode": "latest", "recent_m_range": [-1.0, 2.0]},
        {
            "mode": "weighted_mixed",
            "choices": [{"mode": "latest", "weight": "1.0"}],
        },
    ],
)
def test_sampling_config_rejects_unknown_fields_and_invalid_ranges(config: dict) -> None:
    with pytest.raises(ValueError):
        normalize_understander_sampling_config(config)


def test_sampling_requires_current_frame_for_pose_gap_contract() -> None:
    with pytest.raises(ValueError, match="include_current must be true"):
        normalize_understander_sampling_config(
            {"mode": "latest", "include_current": False}
        )


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        (_weighted_mixed_config(latest_weight=1.0, sparse_weight=0.0), [17, 18, 19, 20]),
        (_weighted_mixed_config(latest_weight=0.0, sparse_weight=1.0), [5, 10, 15, 20]),
    ],
)
def test_weighted_mixed_weights_control_public_sampler(config: dict, expected: list[int]) -> None:
    indices = sample_understander_indices(
        current_index=20,
        max_length=21,
        config=config,
        num_frames=4,
    )

    np.testing.assert_array_equal(indices, expected)


def test_weighted_mixed_public_sampler_tracks_configured_distribution() -> None:
    config = _weighted_mixed_config(latest_weight=0.7, sparse_weight=0.3)
    latest_count = 0
    sample_count = 2_000

    for current_index in range(20, 20 + sample_count):
        indices = sample_understander_indices(
            current_index=current_index,
            max_length=20 + sample_count,
            config=config,
            num_frames=4,
        )
        latest_count += int(indices[0] == current_index - 3)

    assert latest_count / sample_count == pytest.approx(0.7, abs=0.04)


def test_training_backends_apply_weighted_mixed_weights() -> None:
    config = _weighted_mixed_config(latest_weight=0.0, sparse_weight=1.0)

    map_indices = compute_understander_indices(
        base_index=20,
        memory_size=4,
        understander_memory_size=4,
        understander_sampling=config,
    )
    sharded_indices = understander_sampling_indices(4, config=config)(20, 21)

    np.testing.assert_array_equal(map_indices, [5, 10, 15, 20])
    assert sharded_indices == [5, 10, 15, 20]


def test_checkpoint_profiles_preserve_weighted_mixed_sampler() -> None:
    config = _weighted_mixed_config(latest_weight=0.7, sparse_weight=0.3)

    catalog = build_history_profile_catalog(config)

    assert catalog["checkpoint_mixed"]["sampling"] == config
    assert catalog["sparse_replan"]["sampling"]["mode"] == "replan_sparse"


def test_data_presets_do_not_select_the_model_history() -> None:
    for path in sorted(DATA_CONFIG_ROOT.glob("*.yaml")):
        config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        assert "understander_sampling" not in config, path


@pytest.mark.parametrize("memory_type", ["native", "video_vit"])
def test_history_count_and_views_are_independent_of_prompt_and_camera_aliases(memory_type):
    from enactive.core.config.visual_memory import resolve_visual_history_num_frames, validate_visual_history_views

    config = {"type": memory_type, "history": {
        "num_frames": 6, "sampling": {"mode": "frame_ebbinghaus"}, "views": ["ceiling_camera"],
    }}
    assert resolve_visual_history_num_frames(config, default=10) == 6
    assert validate_visual_history_views(config, current_views=["front", "ceiling_camera"], history_views=["ceiling_camera"]) == ["ceiling_camera"]
    with pytest.raises(ValueError, match="current image slot"):
        validate_visual_history_views(config, current_views=["front"])
    with pytest.raises(ValueError, match="temporal input stream"):
        validate_visual_history_views(config, current_views=["front", "ceiling_camera"], history_views=["front"])
    config["history"]["views"] = "all"
    with pytest.raises(ValueError, match="temporal input stream"):
        validate_visual_history_views(config, current_views=["front", "left"], history_views=["front"])


def test_checkpoint_history_override_replaces_strategy_and_records_resolution(tmp_path, monkeypatch):
    from enactive.runtime.inference.common import checkpoint

    memory = {"type": "video_vit", "history": {
        "num_frames": 10, "views": ["front"], "sampling": {"mode": "frame_ebbinghaus", "k": 3.0},
    }}
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"visual_memory": memory}))
    monkeypatch.setattr(checkpoint.loading, "read_checkpoint_runtime", lambda _path: {"visual_memory": memory})
    diagnostics = {}
    override = {"num_frames": 6, "interval_seconds": 0.25,
                "sampling": {"mode": "latest", "include_start": False}}
    resolved = checkpoint.resolve_visual_memory_config(tmp_path, history_override=override, diagnostics=diagnostics)
    assert resolved["history"]["num_frames"] == 6
    assert resolved["history"]["interval_seconds"] == 0.25
    assert resolved["history"]["sampling"] == override["sampling"]
    assert diagnostics["checkpoint_history"]["num_frames"] == 10
    assert diagnostics["history_override"] == override
    assert diagnostics["effective_history"] == resolved["history"]
    assert json.loads(path.read_text())["visual_memory"] == memory
    monkeypatch.setenv("ENACTIVE_SIM_VISUAL_MEMORY_HISTORY_OVERRIDE", json.dumps(override))
    assert checkpoint.resolve_visual_memory_config(tmp_path) == resolved
    with pytest.raises(ValueError, match="conflicts"):
        checkpoint.resolve_visual_memory_config(tmp_path, history_override={"num_frames": 5})
    monkeypatch.delenv("ENACTIVE_SIM_VISUAL_MEMORY_HISTORY_OVERRIDE")
    with pytest.raises(ValueError, match="Unknown history override fields"):
        checkpoint.resolve_visual_memory_config(tmp_path, history_override={"include_proprio": True})
    monkeypatch.setenv("ENACTIVE_SIM_HISTORY_SCHEDULER", "arc_eqfar")
    with pytest.raises(ValueError, match="Retired history override"):
        checkpoint.resolve_visual_memory_config(tmp_path)


def test_checkpoint_history_rejects_retired_sampler_and_conflicting_model_history(tmp_path, monkeypatch):
    from enactive.runtime.inference.common import checkpoint

    path = tmp_path / "config.json"
    path.write_text(json.dumps({"visual_memory": {"type": "native"}}))
    runtime = {"understander_memory_size": 6, "understander_sampling": {"mode": "latest", "include_start": False}}
    monkeypatch.setattr(checkpoint.loading, "read_checkpoint_runtime", lambda _path: runtime)
    with pytest.raises(ValueError, match="understander_sampling is retired"):
        checkpoint.resolve_visual_memory_config(tmp_path)
    memory = normalize_visual_memory_config({"type": "native", "history": {
        "num_frames": 6, "views": ["front"], "sampling": {"mode": "latest", "include_start": False},
    }})
    path.write_text(json.dumps({"visual_memory": memory}))
    runtime.clear()
    runtime["visual_memory"] = {**memory, "history": {**memory["history"], "num_frames": 9}}
    with pytest.raises(ValueError, match="Conflicting visual_memory.history"):
        checkpoint.resolve_visual_memory_config(tmp_path)


def test_temporal_frame_history_preserves_navigation_generation_support():
    from enactive.core.config.visual_memory import validate_visual_history_generation

    validate_visual_history_generation({"type": "video_vit", "history": {
        "num_frames": 6, "views": ["front"], "sampling": {"mode": "frame_ebbinghaus"},
    }}, infer_generate=True)


@pytest.mark.parametrize("nested", [False, True])
def test_mixed_frame_sampler_rejects_timestamp_children_in_all_consumers(nested):
    sampling = {"mode": "weighted_mixed", "choices": [{"weight": 1, "mode": "timestamp"}]}
    if nested:
        sampling = {"mode": "weighted_mixed", "choices": [{"weight": 1, **sampling}]}
    with pytest.raises(ValueError, match="timestamp"):
        normalize_understander_sampling_config(sampling)
    with pytest.raises(ValueError, match="timestamp"):
        normalize_visual_memory_config({"type": "video_vit", "history": {
            "num_frames": 6, "views": ["front"], "sampling": sampling,
        }})


@pytest.mark.parametrize("name,value", [("num_frames", 3), ("interval_seconds", 0.2)])
def test_visual_memory_sampler_rejects_duplicate_history_dimensions(name, value):
    with pytest.raises(ValueError, match="must not repeat history fields"):
        normalize_visual_memory_config({
            "history": {
                "num_frames": 3, "interval_seconds": 0.2,
                "sampling": {"mode": "timestamp", name: value},
            },
        })
