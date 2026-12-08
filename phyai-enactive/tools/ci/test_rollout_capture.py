"""Durable capture labels require recorder and sensor evidence across interventions."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from enactive.runtime.client.rollout_capture import (
    ControlEventWriter, RolloutCaptureConfig, RolloutCaptureError, RolloutCaptureSession,
)
from enactive.runtime.simulator.control import ControlArbiter


class Recorder:
    def __init__(self):
        self.capabilities = SimpleNamespace(rollout_capture=True)
        self.starts = self.stops = 0
        self.response = {'success': True, 'sensor_coverage': {
            name: {'first_at': 100., 'last_at': 110., 'count': 100}
            for name in ('base', 'left_wrist', 'right_wrist', 'left_joint', 'right_joint')}}
        self.duration = '10\n'

    def start_rollout_capture(self, *, dataset_dir, episode_index, **kwargs):
        self.starts += 1
        (Path(dataset_dir) / f'episode{episode_index}').mkdir()
        return {'success': True}

    def stop_rollout_capture(self, *, dataset_dir, episode_index, **kwargs):
        self.stops += 1
        if self.duration is not None:
            (Path(dataset_dir) / f'episode{episode_index}' / 'statistic.txt').write_text(self.duration)
        return deepcopy(self.response)


@pytest.fixture
def capture(tmp_path, monkeypatch):
    now = [100.]
    monkeypatch.setattr('enactive.runtime.client.rollout_capture.time.time', lambda: now[0])
    recorder = Recorder()
    session = RolloutCaptureSession(recorder, RolloutCaptureConfig(enabled=True, output_dir=tmp_path))
    episode = session.start(episode_index=0, episode_id='episode', instruction='Place cube')
    now[0] = 110.
    return session, recorder, episode, now


def outcome(session, episode):
    assert session.write_outcome(outcome='success', termination_kind='operator_success')
    return json.loads((episode.directory / 'outcome.json').read_text())


def test_complete_capture_preserves_corrections_and_uses_one_recorder(capture):
    session, recorder, episode, _ = capture
    gate = ControlArbiter(episode.episode_id)
    with ControlEventWriter(episode.directory) as writer:
        for source in ('policy', 'human', 'policy', 'human', 'end'):
            epoch = gate.begin(source)
            gate.confirm(epoch, source)
            writer.append(gate.snapshot())
        writer.append(gate.snapshot())
    assert recorder.starts == 1 and recorder.stops == 0
    assert session.stop()
    result = outcome(session, episode)
    assert result['outcome'] == 'success' and result['capture_complete_ok']
    assert recorder.stops == 1
    records = [json.loads(line) for line in (episode.directory / 'control_events.jsonl').read_text().splitlines()]
    assert len(records) == 11 and [row['event_seq'] for row in records] == list(range(11))
    assert {row['episode_id'] for row in records} == {'episode'}
    assert sum(row['control_source'] == 'human' for row in records) == 2
    session.finish()
    second = session.start(episode_index=0, episode_id='next', instruction='Place cube')
    assert second.raw_episode_index == 1
    assert json.loads((episode.directory / 'outcome.json').read_text()) == result


@pytest.mark.parametrize('failure', ['statistics_missing', 'statistics_short', 'coverage_missing',
                                    'sensor_missing', 'sensor_short', 'sensor_late_start', 'sensor_invalid'])
def test_acknowledged_but_incomplete_capture_cannot_be_success(capture, failure):
    session, recorder, episode, _ = capture
    if failure == 'statistics_missing':
        recorder.duration = None
    elif failure == 'statistics_short':
        recorder.duration = '1\n'
    elif failure == 'coverage_missing':
        del recorder.response['sensor_coverage']
    elif failure == 'sensor_missing':
        recorder.response['sensor_coverage']['base'] = None
    elif failure == 'sensor_short':
        recorder.response['sensor_coverage']['base']['last_at'] = 105.
    elif failure == 'sensor_late_start':
        recorder.response['sensor_coverage']['base']['first_at'] = 103.
    else:
        recorder.response['sensor_coverage']['base']['count'] = 0
    assert session.stop()
    result = outcome(session, episode)
    assert result['outcome'] == 'invalid' and not result['capture_complete_ok']
    assert result['capture_coverage_error']


def test_stop_failure_cannot_release_capture_or_claim_success(capture):
    session, recorder, episode, now = capture
    recorder.response = {'success': False}
    assert not session.stop()
    result = outcome(session, episode)
    assert result['outcome'] == 'invalid' and session.is_active
    with pytest.raises(RolloutCaptureError, match='stop'):
        session.finish()
    now[0] = 115.
    recorder.response = Recorder().response
    assert session.stop()
    result = outcome(session, episode)
    assert result['capture_stop_requested_at'] == 110.
    assert result['capture_stop_completed_at'] == 115.
    assert result['outcome'] == 'success'


def test_success_requires_actual_stop_even_with_caller_override(capture):
    session, _, episode, _ = capture
    assert session.write_outcome(outcome='success', termination_kind='operator_success', capture_stop_ok=True)
    result = json.loads((episode.directory / 'outcome.json').read_text())
    assert result['outcome'] == 'invalid' and not result['capture_complete_ok']


def test_finish_requires_durable_outcome(capture, monkeypatch):
    session, _, episode, _ = capture
    assert session.stop()
    with pytest.raises(RolloutCaptureError, match='persist'):
        session.finish()

    def fail(*args, **kwargs):
        raise OSError('disk full')

    monkeypatch.setattr('enactive.runtime.client.rollout_capture._atomic_write_json', fail)
    assert not session.write_outcome(outcome='failure', termination_kind='operator_failure')
    assert not (episode.directory / 'outcome.json').exists()
    with pytest.raises(RolloutCaptureError, match='persist'):
        session.finish()


def test_capture_metadata_failure_leaves_active_recorder_for_cleanup(tmp_path, monkeypatch):
    recorder = Recorder()
    session = RolloutCaptureSession(recorder, RolloutCaptureConfig(enabled=True, output_dir=tmp_path))

    def fail(*args, **kwargs):
        raise OSError('disk full')

    monkeypatch.setattr('enactive.runtime.client.rollout_capture._atomic_write_json', fail)
    with pytest.raises((OSError, RolloutCaptureError)):
        session.start(episode_index=0, episode_id='episode', instruction='Place cube')
    assert session.is_active and recorder.starts == 1


def test_event_writer_rejects_gaps_and_different_episode(tmp_path):
    with ControlEventWriter(tmp_path) as writer:
        with pytest.raises(ValueError, match='gap'):
            writer.append({'events': [{'episode_id': 'episode', 'event_seq': 2}]})
        writer.append({'events': [{'episode_id': 'episode', 'event_seq': 0}]})
        with pytest.raises(ValueError, match='identity'):
            writer.append({'events': [{'episode_id': 'other', 'event_seq': 1}]})
    with pytest.raises(FileExistsError):
        ControlEventWriter(tmp_path)


@pytest.mark.parametrize('count', [True, 1.5, '2'])
def test_sensor_count_is_not_coerced(capture, count):
    session, recorder, episode, _ = capture
    recorder.response['sensor_coverage']['base']['count'] = count
    assert session.stop()
    result = outcome(session, episode)
    assert result['outcome'] == 'invalid' and not result['capture_complete_ok']
