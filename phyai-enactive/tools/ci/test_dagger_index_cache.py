"""CPU checks for cached replay validation and concurrent publication."""
import json
import multiprocessing
import os
import time
from array import array
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest

from enactive.data.dagger.index_cache import cached_offsets
from tools.ci.test_dagger_indexed_replay import _dataset, _record, _write, _assert_equal


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))


def test_warm_cache_skips_scan_preserves_tensors_and_resolved_paths(tmp_path, monkeypatch):
    import enactive.data.dagger.dataset as module
    path = _write(tmp_path, [_record(i) for i in range(8)])
    cold = _dataset(path)
    def forbidden(*args, **kwargs):
        raise AssertionError("warm cache must not scan records")
    monkeypatch.setattr(module, "_iter_usable_record_offsets", forbidden)
    warm = _dataset(path)
    assert cold.records.offsets == warm.records.offsets
    for i in range(len(cold)):
        _assert_equal(cold[i], warm[i])
        assert Path(warm.records[i]["image_path"]).is_absolute()


def test_invalid_history_after_same_size_rewrite_cannot_hit_cache(tmp_path):
    path = _write(tmp_path, [_record(0)])
    _dataset(path)
    stat = path.stat()
    raw = path.read_bytes().replace(b'"understander_states_xyzyaw"', b'"understander_states_XYZYAW"')
    path.write_bytes(raw)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    with pytest.raises(ValueError, match="contract at record 0"):
        _dataset(path)


def test_corrupt_cache_rebuilds_and_append_invalidates(tmp_path):
    path = _write(tmp_path, [_record(0)])
    first = _dataset(path)
    target = next((tmp_path / 'cache').rglob('*.npz'))
    target.write_bytes(b'not a valid cache')
    assert _dataset(path).records.offsets == first.records.offsets
    with path.open('a') as stream:
        stream.write('\n' + json.dumps(_record(1)))
    assert len(_dataset(path)) == 2


def test_cold_index_skips_path_resolution_but_rejects_invalid_resource_type(tmp_path, monkeypatch):
    import enactive.data.dagger.record_io as io
    path = _write(tmp_path, [_record(0)])
    monkeypatch.setattr(io, 'resolve_record', lambda *a: pytest.fail('unneeded path resolution'))
    assert len(_dataset(path)) == 1
    record = _record(0)
    record['understander_image_paths'][0] = 42
    path = _write(tmp_path, [record])
    with pytest.raises(TypeError, match='resource path'):
        _dataset(path)


def _concurrent_reader(path, marker):
    def build():
        with open(marker, 'a') as stream:
            stream.write('build\n')
        time.sleep(.2)
        return array('Q', [0, 3])
    offsets, _ = cached_offsets(Path(path), {'version': 1}, build)
    return list(offsets)


def test_concurrent_build_is_once_and_validation_version_invalidates(tmp_path):
    path = tmp_path / 'source.jsonl'
    path.write_text('0123456789')
    marker = tmp_path / 'builds'
    with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = [pool.submit(_concurrent_reader, str(path), str(marker)) for _ in range(8)]
        assert [f.result() for f in futures] == [[0, 3]] * 8
    assert marker.read_text().splitlines() == ['build']
    calls = []
    cached_offsets(path, {'version': 2}, lambda: calls.append(True) or array('Q', [0]))
    assert calls == [True]


def test_failed_or_mutating_builder_does_not_publish(tmp_path):
    path = tmp_path / 'source.jsonl'
    path.write_text('0123456789')
    def fail():
        raise ValueError('bad source')
    with pytest.raises(ValueError, match='bad source'):
        cached_offsets(path, {}, fail)
    assert not list((tmp_path / 'cache').rglob('*.npz'))
    def mutate():
        path.write_text('changed')
        return array('Q', [0])
    with pytest.raises(RuntimeError, match='changed while building'):
        cached_offsets(path, {}, mutate)
    assert not list((tmp_path / 'cache').rglob('*.npz'))


def test_filter_and_training_validation_config_do_not_share_cache(tmp_path):
    from enactive.data.dagger.dataset import DaggerVLADataset
    from enactive.data.dagger.evtbench_replay_teacher import (
        EVTBENCH_REPLAY_TEACHER_LABEL_MODE, EVTBENCH_STT_SPATIAL_TARGET_CONTRACT,
    )
    records = [_record(i) for i in range(4)]
    for rec in records:
        rec.update(label_source=EVTBENCH_REPLAY_TEACHER_LABEL_MODE,
                   teacher_action_contract=EVTBENCH_STT_SPATIAL_TARGET_CONTRACT,
                   action_horizon=16, valid_action_dim=4, trajectory_representation='step_delta')
    path = _write(tmp_path, records)
    base = dict(action_stats={'q01': [-1.] * 4, 'q99': [1.] * 4},
                state_stats={'min': [-2.] * 4, 'max': [2.] * 4})
    assert len(DaggerVLADataset(path, **base)) == 4
    only = DaggerVLADataset(path, correction_only=True, **base)
    assert [r['step_id'] for r in only.records] == [1, 3]
    with pytest.raises(ValueError, match='H16 and 4D'):
        DaggerVLADataset(path, action_horizon=8, **base)
    assert len(DaggerVLADataset(path, **base)) == 4
