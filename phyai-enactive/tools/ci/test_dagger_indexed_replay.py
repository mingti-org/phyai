"""Bounded replay storage checks; all JSONL and images are synthetic fixtures."""

from __future__ import annotations

import copy
import json
import pickle
import tracemalloc
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from enactive.data.dagger.dataset import DaggerRecordIndex, DaggerVLADataset, iter_dagger_records
from enactive.data.dagger.record_io import resolve_record
from enactive.data.common.mixtures import DeterministicFractionDataset, IterableMixtureDataset
from enactive.data.trajectory.sharded.navigation_stats import replay_accumulators


def _record(index):
    return {
        "schema": "enactive_dagger_v1", "step_id": index,
        "instruction": f"跟随目标 {index}", "model_path": "/audit/model",
        "image_path": "front.png", "understander_image_paths": ["front.png"] * 2,
        "current_view_image_paths": {view: "front.png" for view in ("front", "left", "right", "rear")},
        "understander_indices": [0, 1], "understander_states_xyzyaw": [[0, 0, 0, 0], [.1, 0, 0, 1]],
        "state_xyzyaw": [index * .1, 0, 0, 1],
        "teacher_action_chunk": [[.02, 0, 0, index * .1]] * 16,
        "past_actions_interp": [[.01, 0, 0, .1]] * 16,
        "intervene_flags": [bool(index % 2)] * 16,
        "loss_weights": [1.] * 12 + [0.] * 4, "correction_weight": index % 2,
    }


def _write(root: Path, records):
    root.mkdir(exist_ok=True)
    Image.fromarray(np.zeros((6, 8, 3), dtype=np.uint8)).save(root / "front.png")
    path = root / "samples.jsonl"
    # Binary positions must handle Unicode, CRLF, blank lines and no final LF.
    path.write_bytes(("\r\n" + "\n\r\n".join(json.dumps(r, ensure_ascii=False) for r in records)).encode())
    return path


def _dataset(path):
    return DaggerVLADataset(
        path, action_stats={"q01": [-1.] * 4, "q99": [1.] * 4},
        state_stats={"min": [-2, -2, 0, -180], "max": [2, 2, 0, 180]},
        navigation_task="vln", understander_memory_size=2, understander_image_size=(8, 6),
    )


def _assert_equal(actual, expected):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, Mapping):
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_equal(actual[key], expected[key])
    else:
        assert actual == expected


@pytest.mark.parametrize("correction_only", [False, True])
def test_index_preserves_filter_order_paths_and_pickling(tmp_path, monkeypatch, correction_only):
    records = [_record(i) for i in range(10)]
    records[2]["schema"] = "unused"
    records[3]["teacher_action_chunk"] = None
    records[4]["loss_weights"] = [0.] * 16
    records[5].pop("loss_weights")
    path = _write(tmp_path, records)
    expected_ids = [1, 7, 9] if correction_only else [0, 1, 6, 7, 8, 9]
    expected = [resolve_record(records[i], path) for i in expected_ids]
    indexed = DaggerRecordIndex(path, correction_only=correction_only)
    assert indexed.offsets.itemsize == 8
    assert list(indexed) == expected
    assert list(iter_dagger_records(path, correction_only=correction_only)) == expected
    assert indexed[-1] == expected[-1]
    with pytest.raises(IndexError):
        indexed[len(indexed)]
    indexed[0]["teacher_action_chunk"][0][0] = 99
    assert indexed[0] == expected[0]
    restored = pickle.loads(pickle.dumps(indexed))
    monkeypatch.chdir(tmp_path.parent)
    assert list(restored) == expected


def test_fraction_reads_only_selected_rows_and_matches_eager_training_tensors(tmp_path, monkeypatch):
    records = [_record(i) for i in range(12)]
    path = _write(tmp_path, records)
    indexed = _dataset(path)
    eager = copy.copy(indexed)
    eager.records = [resolve_record(r, path) for r in records]
    actual = DeterministicFractionDataset(indexed, sample_fraction=.5, seed=42)
    expected = DeterministicFractionDataset(eager, sample_fraction=.5, seed=42)
    import enactive.data.dagger.dataset as module
    read = module.read_record_at
    offsets_read = []

    def capture(index, offset):
        offsets_read.append(offset)
        return read(index, offset)

    monkeypatch.setattr(module, "read_record_at", capture)
    for epoch in (0, 1):
        actual.set_epoch(epoch)
        expected.set_epoch(epoch)
        for i in range(len(actual)):
            _assert_equal(actual[i], expected[i])
    assert len(offsets_read) == 12
    assert len(set(offsets_read)) == 6
    assert offsets_read[:6] == offsets_read[6:]


def test_indexed_fraction_is_stable_across_ranks_and_spawn_workers(tmp_path):
    path = _write(tmp_path, [_record(i) for i in range(16)])
    subset = DeterministicFractionDataset(DaggerRecordIndex(path), sample_fraction=.5, seed=42)
    expected_ids = {subset[i]["step_id"] for i in range(len(subset))}
    rank_ids = []
    for rank in range(2):
        baseline = IterableMixtureDataset([(subset, "replay")], seed=42, rank=rank, world_size=2)
        baseline_ids = {int(row["step_id"]) for row in baseline}
        workers = IterableMixtureDataset([(subset, "replay")], seed=42, rank=rank, world_size=2)
        rows = list(DataLoader(workers, batch_size=None, num_workers=2, multiprocessing_context="spawn"))
        actual_ids = [int(row["step_id"]) for row in rows]
        assert len(actual_ids) == len(set(actual_ids))
        assert set(actual_ids) == baseline_ids
        rank_ids.append(set(actual_ids))
    assert not rank_ids[0] & rank_ids[1]
    assert rank_ids[0] | rank_ids[1] == expected_ids


def test_history_validation_still_rejects_a_row_outside_the_fraction(tmp_path):
    source = [_record(i) for i in range(10)]
    fraction = DeterministicFractionDataset(source, sample_fraction=.1, seed=42)
    bad = next(i for i in range(10) if i != fraction[0]["step_id"])
    source[bad].pop("understander_states_xyzyaw")
    path = _write(tmp_path, source)
    with pytest.raises(ValueError, match=f"contract at record {bad}"):
        DeterministicFractionDataset(_dataset(path), sample_fraction=.1, seed=42)


def test_index_memory_excludes_record_payloads(tmp_path):
    path = tmp_path / "large-rows.jsonl"
    count = 512
    # ~16 MiB on disk is sufficient to catch accidental eager record retention.
    with path.open("w") as stream:
        for i in range(count):
            stream.write(json.dumps({**_record(i), "debug": "x" * 32768}) + "\n")
    tracemalloc.start()
    try:
        indexed = DaggerRecordIndex(path)
        retained, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert len(indexed) == count
    assert retained < 256 * 1024
    assert peak < 2 * 1024 * 1024
    assert len(pickle.dumps(indexed)) < count * 8 + 1024
    assert indexed[count - 1]["step_id"] == count - 1


def test_statistics_consume_a_bounded_stream_without_loading_the_tail(tmp_path):
    path = _write(tmp_path, [_record(i) for i in range(2)])
    with path.open("a") as stream:
        stream.write("\ninvalid unread tail\n")
    values, count = replay_accumulators(iter_dagger_records(path), max_steps=2)
    assert count == values["state"]["count"] == 2
    assert [item["count"] for item in values["actions"]] == [2] * 12 + [0] * 4
    with pytest.raises(json.JSONDecodeError):
        list(iter_dagger_records(path))


def test_no_usable_rows_is_an_error_in_both_consumers(tmp_path):
    path = _write(tmp_path, [{**_record(0), "loss_weights": [0.] * 16}])
    with pytest.raises(ValueError, match="No usable DAgger records"):
        DaggerRecordIndex(path)
    with pytest.raises(ValueError, match="No usable DAgger records"):
        list(iter_dagger_records(path))


def test_dataset_rejects_invalid_json_tail(tmp_path):
    path = _write(tmp_path, [_record(0)])
    with path.open("a") as stream:
        stream.write("\ninvalid tail\n")
    with pytest.raises(json.JSONDecodeError):
        _dataset(path)
