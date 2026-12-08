"""Parallel replay streams preserve complete ordered accumulator state."""
import numpy as np
import pytest

from enactive.data.trajectory.sharded.navigation_stats import replay_accumulators


def records():
    rng = np.random.default_rng(921)
    for i in range(40):
        length = (i % 4) + 1
        chunk = rng.normal(size=(length, 4)) * (1 if i < 20 else 100)
        if i % 7 == 0:
            chunk[:] = 0
        yield {"state_xyzyaw": [i, 0, -i, 0], "teacher_action_chunk": chunk.tolist(),
               "loss_weights": [0 if (i + j) % 3 == 0 else 0.5 for j in range(length)]}


@pytest.mark.parametrize("max_steps", [0, 1, 23])
def test_parallel_matches_every_accumulator_field(max_steps):
    expected = replay_accumulators(records(), horizon=5, max_steps=max_steps, workers=1)
    actual = replay_accumulators(records(), horizon=5, max_steps=max_steps, workers=3)
    assert actual == expected
    # Slot 4 is never valid and must remain uninitialized, not accumulate zeros.
    assert actual[0]["actions"][4]["count"] == 0


@pytest.mark.parametrize("workers", [1, 3])
def test_empty_and_invalid_records_fail(workers):
    with pytest.raises(ValueError, match="No valid"):
        replay_accumulators([], workers=workers)
    row = next(records())
    row["teacher_action_chunk"][0][0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        replay_accumulators([row], workers=workers)


def test_stats_reader_skips_resources_without_changing_values(tmp_path, monkeypatch):
    import json
    from enactive.data.dagger import record_io
    from enactive.data.dagger.dataset import iter_dagger_records
    rows = [{**r, 'schema': 'enactive_dagger_v1', 'image_path': 'front.png'} for r in records()]
    p = tmp_path / 'samples.jsonl'
    p.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    resolved = list(iter_dagger_records(p))
    def unexpected(*args):
        raise AssertionError('Normalization must not resolve image resources')
    monkeypatch.setattr(record_io, 'resolve_record', unexpected)
    raw = list(iter_dagger_records(p, resolve_resources=False))
    assert all(r['image_path'] == 'front.png' for r in raw)
    assert replay_accumulators(raw) == replay_accumulators(resolved)
