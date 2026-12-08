import json
from dataclasses import replace
from itertools import islice

import pytest

from enactive.core.config.validation import validate_data_config
from enactive.data import adapters
from enactive.data.common.episode_steps import EpisodeSteps
from enactive.data.common.frame_sampling import FrameBlockSampler
from enactive.data.vla import normalize_dataset_config
from enactive.data.vqa import _load_or_build_index, _read_record


def test_catalogue_index_matches_flat_epoch_and_slices():
    episodes = [(12, 0), (91, 3), (5, 1), (41, 0), (19, 7)]
    expected = [(episode, frame) for episode, length in episodes for frame in range(length)]
    index = EpisodeSteps(episodes)
    assert list(index) == expected and list(EpisodeSteps([])) == []
    for position in range(-len(index), len(index)):
        assert index[position] == expected[position]
    assert index[::-2] == expected[::-2]
    with pytest.raises(IndexError):
        index[-len(index) - 1]


def test_resumed_rank_keeps_published_frame_block_stream():
    sampler = FrameBlockSampler(37, block_frames=16, world_size=3, rank=1, seed=0, shuffle=True, drop_last=False)
    assert list(sampler) == [36, *range(12)]
    sampler.set_epoch(1)
    assert list(islice(sampler, 3, None)) == list(range(11, 21))


@pytest.mark.parametrize("adapter", ["dagger_replay", "vqa_jsonl", "continuous_pose", "smoke_navigation"])
def test_frame_sampling_respects_other_schedule_owners(adapter):
    config = {"action_horizon": 16, "datasets": [{"adapter": adapter, "path": "source", "shuffle_block_frames": 4}]}
    assert any(
        issue.code == "data.source" and "shuffle_block_frames" in issue.message
        for issue in validate_data_config(config).errors
    )
    with pytest.raises(ValueError, match="shuffle_block_frames"):
        normalize_dataset_config(config)


def test_registered_frame_capability_is_independent_of_adapter_name(monkeypatch):
    adapter = replace(adapters.get_dataset_adapter("joint_position"), name="test_frame_source")
    monkeypatch.setattr(adapters, "_ADAPTERS", adapters._ADAPTERS.copy())
    adapters.register_dataset_adapter(adapter)
    entry = {"adapter": adapter.name, "path": "source", "shuffle_block_frames": 16}
    config = {"action_horizon": 16, "trajectory_representation": "absolute_target", "datasets": [entry]}
    assert not validate_data_config(config).errors
    normalized, _ = normalize_dataset_config(config)
    assert normalized["datasets"][0]["shuffle_block_frames"] == 16


def test_composed_sources_agree_on_block_order_before_io():
    source = {"adapter": "joint_position", "path": "source", "shuffle_block_frames": 4}
    config = {"action_horizon": 16, "trajectory_representation": "absolute_target",
              "datasets": [source, {**source, "shuffle_block_frames": 8}]}
    assert any(issue.code == "data.shuffle_block_frames" for issue in validate_data_config(config).errors)
    with pytest.raises(ValueError, match="same shuffle_block_frames"):
        normalize_dataset_config(config)


@pytest.mark.parametrize("formatting", ["compact", "pretty", "mixed_indent", "jsonl"])
def test_indexed_manifest_reads_exact_records_in_random_order(tmp_path, formatting):
    rows = [{"question": '中文 }], " \\', "answers": [{"answer": "开" * 40000}]}, {"answer": 2}, {"answer": 3}]
    manifest = tmp_path / ("samples.jsonl" if formatting == "jsonl" else "samples.json")
    payload = (
        "\n\n".join(json.dumps(row, ensure_ascii=False) for row in rows) if formatting == "jsonl"
        else json.dumps(rows, ensure_ascii=False, indent=4 if formatting == "pretty" else None)
    )
    if formatting == "mixed_indent":
        payload = "[\n    " + ",\n ".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n]"
    manifest.write_text(payload + "\n", encoding="utf-8")
    index = _load_or_build_index(manifest, tmp_path / "index")
    assert [_read_record(index, position) for position in (2, 0, 1, 0)] == [rows[2], rows[0], rows[1], rows[0]]
