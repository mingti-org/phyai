"""Offline component split, admission, masked loss and real Trainer resume checks."""
import json
import os
from pathlib import Path
import random

import numpy as np
import pytest
import torch
import yaml

from enactive.modeling.models.common.rlt_actor import RLTActor
from enactive.modeling.models.common.rlt_imitation import RLTImitationModel, evaluate_actor
from enactive.modeling.models.common.rlt_initialization import (
    export_actor_initialization, load_actor_initialization, validate_actor_initialization,
)
from enactive.training.rl.common.rlt_assets import FEATURE_IDENTITY_VERSION
from enactive.training.rl.common.rlt_offline_data import RLTFeatureDataset, collate_features, write_feature_cache
from enactive.training.rl.rlt_initialization import evaluate_actor_initialization, train_actor_initialization


@pytest.fixture
def actor_config():
    return {'z_dim': 4, 'proprio_dim': 2, 'action_dim': 2, 'chunk_size': 5,
            'action_std': [0.002, 0.002], 'action_encoding': {
                'version': 'chunk_anchor_v1', 'delta_mask': [True, False],
                'scale': [0.8, 0.05], 'center': [0.0, 0.05],
                'source_to_robot_scale': [1.0, 1.0], 'source_to_robot_offset': [0.0, 0.0]}}


@pytest.fixture
def feature_cache(tmp_path, actor_config):
    rows = []
    for episode in range(4):
        for step in range(3):
            proprio = torch.tensor([episode * 0.1 + step * 0.01, 0.04])
            ref = proprio[None].repeat(5, 1)
            ref[:, 0] += torch.arange(5) * .01
            rows.append({'episode_id': str(episode), 'frame_index': step,
                'obs': {'z_rl': torch.full((4,), float(episode + step)),
                        'proprio': proprio, 'ref_chunk': ref},
                'valid_mask': torch.arange(5) < (3 if step == 2 else 5)})
    root = tmp_path / 'features'
    write_feature_cache(rows, root, actor_config=actor_config,
        feature={'version': FEATURE_IDENTITY_VERSION, 'fixture': True}, reference_horizon=5, source={'fixture': True})
    return root


def thresholds():
    return {'max_joint_mae_rad': .02, 'max_joint_error_rad': .1, 'max_gripper_mae_m': .005,
            'max_second_diff_ratio': 2.0, 'min_reference_response_gain': .25}


@pytest.fixture
def actor_job(tmp_path, feature_cache):
    return {'features': str(feature_cache), 'output_dir': str(tmp_path / 'output' / 'fit'),
            'validation_episodes': ['3'], 'validation': thresholds(), 'training': {'max_steps': 2, 'use_cpu': True}}


def report():
    return {'episode_ids': ['3'], 'passed': True, 'checks': {'fixture': True},
            'scope': 'synthetic component roundtrip fixture, not physical validation'}


@pytest.fixture
def actor_component(tmp_path, actor_config, feature_cache):
    cache = RLTFeatureDataset(feature_cache).manifest
    root = tmp_path / 'component'
    export_actor_initialization(RLTActor(**actor_config), root, actor_config=actor_config, feature=cache['feature'],
        training_episodes=['0', '1', '2'], validation_episodes=['3'], cache_digest=cache['digest'],
        validation={**report(), 'passed': False, 'checks': {'fixture': False}, 'thresholds': thresholds()})
    return root


def test_cache_integrity_and_episode_selection(feature_cache):
    training = RLTFeatureDataset(feature_cache, ['0', '1', '2'])
    validation = RLTFeatureDataset(feature_cache, ['3'])
    assert set(training.episode_ids).isdisjoint(validation.episode_ids)
    with pytest.raises(ValueError, match='unknown'):
        RLTFeatureDataset(feature_cache, ['missing'])
    p = next(feature_cache.glob('sample-*.pt'))
    p.write_bytes(b'changed')
    with pytest.raises(ValueError, match='identity'):
        RLTFeatureDataset(feature_cache)


@pytest.mark.parametrize('version', [None, 3, 4])
def test_old_feature_execution_identity_is_rejected_even_with_valid_cache_hash(feature_cache, version):
    from enactive.modeling.models.common.rlt_initialization import digest_payload

    path = feature_cache / 'features.json'
    manifest = json.loads(path.read_text())
    if version is None:
        manifest['feature'].pop('version')
    else:
        manifest['feature']['version'] = version
    manifest['digest'] = digest_payload({key: value for key, value in manifest.items() if key != 'digest'})
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='rerun enactive train prepare --config JOB'):
        RLTFeatureDataset(feature_cache)


def test_statistics_train_only_and_physical_anchor(feature_cache, actor_config):
    actor = RLTActor(**actor_config, input_normalization=True)
    training = RLTFeatureDataset(feature_cache, ['0', '1', '2'])
    batch = collate_features([training[i] for i in range(len(training))])
    actor.fit_input_statistics(batch['obs'])
    assert torch.equal(actor.z_mean, batch['obs']['z_rl'].mean(0))
    assert torch.all(actor.z_std > 0)
    torch.nn.init.zeros_(actor.actor_mean.weight)
    torch.nn.init.zeros_(actor.actor_mean.bias)
    actual = actor.physical_actions(batch['obs'])
    assert torch.allclose(actual[..., 0], batch['obs']['proprio'][:, None, 0].expand(-1, 5))
    assert torch.allclose(actual[..., 1], torch.full_like(actual[..., 1], .05))


def test_masked_derivative_loss_ignores_padding(feature_cache, actor_config):
    batch = collate_features([RLTFeatureDataset(feature_cache)[2]])
    model = RLTImitationModel(RLTActor(**actor_config), {'velocity': 1.0, 'acceleration': 1.0})
    batch['obs']['ref_chunk'][:, 3:] = 1234
    # Reference is also an actor input, so zero its input weights for this test.
    model.actor.backbone[0].weight.data[:, :10].zero_()
    first = model(**{**batch, 'obs': {**batch['obs'], 'ref_chunk':
        RLTFeatureDataset(feature_cache)[2]['obs']['ref_chunk'][None]}})['loss']
    assert torch.allclose(first, model(**batch)['loss'])


def test_holdout_validation_checks_response(feature_cache, actor_config):
    class TeacherActor(RLTActor):
        def forward(self, obs, **kwargs):
            return self.reference(obs)
    dataset = RLTFeatureDataset(feature_cache, ['3'])
    result = evaluate_actor(TeacherActor(**actor_config), dataset, thresholds())
    assert result['passed'] and result['metrics']['joint_mae_rad'] == 0
    actor = RLTActor(**actor_config)
    actor.actor_mean.weight.data.zero_()
    actor.actor_mean.bias.data.zero_()
    result = evaluate_actor(actor, dataset, thresholds())
    assert not result['checks']['reference_response']


def test_component_roundtrip_admission_and_asset_binding(tmp_path, actor_config):
    actor = RLTActor(**actor_config)
    root = tmp_path / 'component'
    export_actor_initialization(actor, root, actor_config=actor_config, feature={'id': 'teacher'},
        training_episodes=['0', '1'], validation_episodes=['3'], validation=report())
    clone = RLTActor(**actor_config)
    load_actor_initialization(clone, root)
    assert all(torch.equal(v, clone.state_dict()[k]) for k, v in actor.state_dict().items())
    with pytest.raises(ValueError, match='Stage1'):
        validate_actor_initialization(root, feature={'id': 'other'})
    with pytest.raises(ValueError, match='contract'):
        validate_actor_initialization(root, actor_config={**actor_config, 'chunk_size': 4})
    (root / 'actor.safetensors').write_bytes(b'changed')
    with pytest.raises(ValueError, match='digest'):
        validate_actor_initialization(root)


def test_failed_or_overlapping_validation_cannot_initialize(tmp_path, actor_config):
    actor = RLTActor(**actor_config)
    with pytest.raises(ValueError, match='disjoint'):
        export_actor_initialization(actor, tmp_path / 'overlap', actor_config=actor_config,
            feature={}, training_episodes=['0'], validation_episodes=['0'], validation=report())
    root = tmp_path / 'failed'
    export_actor_initialization(actor, root, actor_config=actor_config, feature={},
        training_episodes=['0'], validation_episodes=['3'], validation={**report(), 'passed': False})
    with pytest.raises(ValueError, match='not passed'):
        load_actor_initialization(actor, root)


def test_actor_dry_run_reports_split_without_writes_or_rng_changes(tmp_path, actor_job, monkeypatch, capsys):
    from cli.app import run

    path = tmp_path / 'actor.yaml'
    path.write_text(yaml.safe_dump(actor_job))
    monkeypatch.setenv('WORLD_SIZE', '2')
    monkeypatch.setattr(torch.distributed, 'init_process_group', lambda *args, **kwargs: pytest.fail('started DDP'))
    torch_state, python_state, numpy_state = torch.get_rng_state(), random.getstate(), np.random.get_state()

    assert run(['train', '--config', str(path), '--dry-run', '--json']) == 0
    plan = json.loads(capsys.readouterr().out)

    assert plan['dry_run'] and plan['resume_step'] == 0 and plan['resume_from_checkpoint'] is None
    assert plan['features'] == actor_job['features'] and plan['output_dir'] == actor_job['output_dir']
    assert (plan['train_samples'], plan['validation_samples']) == (9, 3)
    contract = plan['training_contract']
    assert contract['world_size'] == 2 and contract['actor']['input_normalization']
    assert contract['train_episodes'] == ['0', '1', '2'] and contract['validation_episodes'] == ['3']
    assert contract['cache'] == json.loads((Path(plan['features']) / 'features.json').read_text())['digest']
    assert plan['training']['max_steps'] == 2 and plan['training']['per_device_train_batch_size'] == 64
    assert plan['validation'] == thresholds()
    json.dumps(plan, allow_nan=False)
    assert not Path(plan['output_dir']).parent.exists()
    assert torch.equal(torch.get_rng_state(), torch_state) and random.getstate() == python_state
    np.testing.assert_equal(np.random.get_state(), numpy_state)


@pytest.mark.parametrize('options,error', [
    ({'validation_episodes': ['missing']}, 'empty or unknown'),
    ({'validation': {'max_action_mae': .1, 'max_action_error': .2, 'min_reference_response_gain': .3}}, 'holdout'),
    ({'loss_weights': {'action': 1.0}}, 'Unknown imitation loss'),
    ({'std_floor': 0.0}, 'std_floor'),
])
def test_actor_dry_run_rejects_invalid_job(tmp_path, actor_job, options, error):
    path = tmp_path / 'actor.yaml'
    path.write_text(yaml.safe_dump({**actor_job, **options}))
    with pytest.raises(ValueError, match=error):
        train_actor_initialization(path, dry_run=True)
    assert not Path(actor_job['output_dir']).parent.exists()


def test_actor_dry_run_checks_heldout_tensors(tmp_path, actor_job):
    from enactive.modeling.models.common.rlt_initialization import digest_payload, file_digest

    manifest_path = Path(actor_job['features']) / 'features.json'
    manifest = json.loads(manifest_path.read_text())
    sample = manifest['samples'][-1]
    assert sample['episode_id'] in actor_job['validation_episodes']
    sample_path = manifest_path.parent / sample['file']
    row = torch.load(sample_path, weights_only=True)
    row['obs']['proprio'][0] = float('nan')
    torch.save(row, sample_path)
    sample['sha256'] = file_digest(sample_path)
    manifest['digest'] = digest_payload({key: value for key, value in manifest.items() if key != 'digest'})
    manifest_path.write_text(json.dumps(manifest))
    path = tmp_path / 'actor.yaml'
    path.write_text(yaml.safe_dump(actor_job))

    with pytest.raises(ValueError, match='Invalid cached proprio'):
        train_actor_initialization(path, dry_run=True)
    assert not Path(actor_job['output_dir']).parent.exists()


def test_evaluate_actor_dry_run_preserves_report_and_skips_scoring(tmp_path, actor_component, feature_cache, monkeypatch):
    output = tmp_path / 'holdout.json'
    output.write_text('previous report')
    manifest = json.loads((actor_component / 'actor_init.json').read_text())
    before = torch.get_rng_state()
    with monkeypatch.context() as patch:
        patch.setattr('enactive.training.rl.rlt_initialization.evaluate_actor', lambda *args: pytest.fail('scored holdout'))
        plan = evaluate_actor_initialization(actor_component, feature_cache, output, dry_run=True)
    assert plan['dry_run'] and plan['component'] == str(actor_component) and plan['features'] == str(feature_cache)
    assert plan['component_digest'] == manifest['digest'] and plan['feature_cache_digest'] == manifest['feature_cache_digest']
    assert plan['validation_episodes'] == ['3'] and plan['validation_samples'] == 3
    assert plan['output'] == str(output) and output.read_text() == 'previous report'
    assert torch.equal(torch.get_rng_state(), before)

    scored = evaluate_actor_initialization(actor_component, feature_cache, output)
    assert scored['episode_ids'] == ['3'] and json.loads(output.read_text()) == scored


@pytest.mark.parametrize('field,value,error', [
    ('feature_cache_digest', 'another-cache', 'feature cache identity differs'),
    ('feature', {'version': FEATURE_IDENTITY_VERSION, 'fixture': 'another teacher'}, 'feature identity differs'),
    ('validation_episodes', ['missing'], 'report episode identities differ'),
])
def test_evaluate_actor_dry_run_rejects_mismatched_inputs(tmp_path, actor_component, feature_cache, field, value, error):
    from enactive.modeling.models.common.rlt_initialization import digest_payload

    path = actor_component / 'actor_init.json'
    manifest = json.loads(path.read_text())
    manifest[field] = value
    manifest['digest'] = digest_payload({key: item for key, item in manifest.items() if key != 'digest'})
    path.write_text(json.dumps(manifest))
    output = tmp_path / 'holdout.json'
    with pytest.raises(ValueError, match=error):
        evaluate_actor_initialization(actor_component, feature_cache, output, dry_run=True)
    assert not output.exists()


def test_real_shared_trainer_save_restore_update(tmp_path, feature_cache):
    device = os.environ.get('ENACTIVE_RLT_TEST_DEVICE', 'cpu')
    assert device in {'cpu', 'cuda'}
    if device == 'cuda':
        assert torch.cuda.is_available(), 'Explicit CUDA smoke requires an allocated GPU'
    config = {'features': str(feature_cache), 'output_dir': str(tmp_path / 'fit'),
        'validation_episodes': ['3'], 'input_normalization': True, 'validation': thresholds(),
        'training': {'max_steps': 2, 'save_steps': 1, 'logging_steps': 1,
                     'per_device_train_batch_size': 3, 'use_cpu': device == 'cpu'}}
    path = tmp_path / 'fit.yaml'
    path.write_text(yaml.safe_dump(config))
    first = train_actor_initialization(path)
    snapshot = Path(config['output_dir']) / 'checkpoint-2'
    for name in ('model.safetensors', 'optimizer.pt', 'scheduler.pt', 'rng_state.pth',
                 'trainer_state.json', 'training_args.bin'):
        assert (snapshot / name).stat().st_size > 0
    initial = json.loads((Path(first['component']) / 'actor_init.json').read_text())
    with pytest.raises(ValueError, match='output is not empty'):
        train_actor_initialization(path, dry_run=True)
    config['training']['max_steps'] = 3
    config['resume_from_checkpoint'] = str(snapshot)
    path.write_text(yaml.safe_dump(config))
    root = Path(config['output_dir'])
    before = {entry: entry.stat().st_mtime_ns for entry in root.rglob('*')}
    plan = train_actor_initialization(path, dry_run=True)
    assert plan['resume_step'] == 2 and plan['resume_from_checkpoint'] == str(snapshot)
    assert plan['training_contract'] == json.loads((root / 'imitation_contract.json').read_text())
    assert before == {entry: entry.stat().st_mtime_ns for entry in root.rglob('*')}
    second = train_actor_initialization(path)
    assert second['steps'] == 3
    final = validate_actor_initialization(second['component'], require_validated=False)
    assert final['weights_sha256'] != initial['weights_sha256']
    assert final['validation_episodes'] == ['3'] and final['training_episodes'] == ['0', '1', '2']
    config['validation_episodes'] = ['2']
    path.write_text(yaml.safe_dump(config))
    for dry_run in (True, False):
        with pytest.raises(ValueError, match='resume'):
            train_actor_initialization(path, dry_run=dry_run)
    config['validation_episodes'] = ['3']
    path.write_text(yaml.safe_dump(config))
    (snapshot / 'optimizer.pt').unlink()
    for dry_run in (True, False):
        with pytest.raises(ValueError, match='incomplete'):
            train_actor_initialization(path, dry_run=dry_run)


def _stage1_sidecar(root, metadata, horizon, width, representation, monkeypatch):
    from enactive.core.checkpoint import policy_loader

    manifest = {'metadata_file': 'vla_metadata.json', 'runtime': {
        'action_horizon': horizon, 'valid_action_dim': width, 'trajectory_representation': representation,
    }}
    (root / manifest['metadata_file']).write_text(json.dumps(metadata))
    monkeypatch.setattr(policy_loader, 'validate_loadable_policy_checkpoint', lambda path: manifest)


def _synthetic_joint_header(root, summary, monkeypatch):
    from dataclasses import replace
    from enactive.data import adapters

    width, horizon = summary['action_dim'], summary['num_action_chunks']
    adapter = replace(adapters.get_dataset_adapter('joint_position'), name='fixture_joint', action_dim=width)
    monkeypatch.setitem(adapters._ADAPTERS, adapter.name, adapter)
    dataset = root / 'trajectory'
    (dataset / 'meta').mkdir(parents=True)
    names = [f'joint{index}_rad' for index in range(width)]
    vector = {'names': names, 'shape': [width]}
    (dataset / 'meta/info.json').write_text(json.dumps({'codebase_version': 'v3.0', 'robot_type': 'fixture',
        'features': {'observation.state': vector, 'action': vector}}))
    vector = {'dimension_names': names, 'shape': [width], 'absolute': True}
    metadata = {'joint_position': {'robot_type': 'fixture', 'modalities': {
        'state': {'joint_position': vector}, 'action': {'joint_position': {**vector, 'representation': 'absolute_target'}},
    }}}
    _stage1_sidecar(root, metadata, horizon, width, 'absolute_target', monkeypatch)
    return {'action_horizon': horizon, 'trajectory_representation': 'absolute_target',
            'datasets': [{'adapter': adapter.name, 'path': str(dataset)}]}, metadata


def _review(tmp_path):
    annotations = tmp_path / 'review.json'
    annotations.write_text(json.dumps({'episodes': [
        {'source_index': 0, 'episode_index': 0, 'start_frame': 0, 'end_frame': 2, 'outcome': 'success'},
    ]}))
    return annotations


def _frozen_teacher(monkeypatch, summary):
    from types import SimpleNamespace
    from enactive.modeling.models.common import registry
    from enactive.training.rl.common import rlt_assets

    class Teacher(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.parameter = torch.nn.Parameter(torch.zeros(1))
            self.config = SimpleNamespace(visual_memory=None)
            self.stream_capabilities = SimpleNamespace(supports_stateful_policy=False)

        def configure_policy_input_runtime(self, **kwargs):
            pass

        def extract_rl_observation(self, *, proprio_state, **kwargs):
            return {'z_rl': torch.zeros(1, summary['z_dim']), 'proprio': torch.as_tensor(proprio_state)[None],
                    'ref_chunk': torch.zeros(1, summary['num_action_chunks'], summary['action_dim'])}

    monkeypatch.setattr(registry, 'load_enactive_model', lambda *args, **kwargs: Teacher())
    monkeypatch.setattr(rlt_assets, 'feature_identity', lambda *args, **kwargs: {'version': FEATURE_IDENTITY_VERSION})


@pytest.mark.parametrize('stage1_repr,data_repr', [('absolute_target', 'absolute_target'),
                                                  ('absolute_target', 'chunk_anchor'), ('chunk_anchor', 'chunk_anchor')])
def test_reviewed_joint_reader_restores_absolute_actions_independent_of_actor(tmp_path, monkeypatch, stage1_repr, data_repr):
    import pyarrow.parquet as pq
    from enactive.training.rl.common.rlt_feature_contract import joint_feature_contract
    from enactive.training.rl.common.rlt_offline_data import prepare_features_from_contract
    from tools.ci.test_joint_position_7d import _build, _fixture

    source = tmp_path / 'data'
    data = _fixture(source)
    mask = [True, False, True, True, False, True, False]
    if stage1_repr == 'chunk_anchor':
        data['datasets'][0]['delta_action_mask'] = mask
        data['joint_action_coordinates'] = {'delta_mask': mask, 'lower': [-1.] * 7, 'upper': [1.] * 7,
                                            'axis_units': ['rad'] * 6 + ['normalized']}
    data['trajectory_representation'] = stage1_repr
    built = _build(data)
    built.train_dataset.clear_runtime_caches()
    _stage1_sidecar(tmp_path, built.checkpoint_metadata, 4, 7, stage1_repr, monkeypatch)
    (tmp_path / 'config.json').write_text(json.dumps({'rlt': {'embed_dim': 3}}))
    settings = {'chunk_size': 2, 'compute_precision': 'fp32', 'parameter_precision': 'fp32',
                'action_std': .003, 'output_activation': 'identity'}
    summary = joint_feature_contract(tmp_path, settings, coordinates=data.get('joint_action_coordinates'))
    _frozen_teacher(monkeypatch, summary)
    data['trajectory_representation'] = data_repr
    if data_repr == 'chunk_anchor':
        data['datasets'][0]['delta_action_mask'] = mask
    path = tmp_path / 'data.yaml'
    path.write_text(yaml.safe_dump(data))
    result = prepare_features_from_contract(tmp_path, summary, settings, path, tmp_path / 'cache',
                                            demonstration_annotations=_review(tmp_path))
    cache = RLTFeatureDataset(result['output'], demonstrations=True)
    assert cache.manifest['source']['joint_action_coordinates'] == summary['joint_action_coordinates']
    actor = cache.manifest['actor_config']
    assert actor['action_std'] == [.003] * 7
    assert actor['action_encoding']['version'] == ('direct_affine_v1' if stage1_repr == 'absolute_target' else 'chunk_anchor_v1')
    assert actor['action_encoding']['output_activation'] == 'identity'
    assert [entry['frame_index'] for entry in cache.entries] == [0, 2]
    recorded = torch.tensor(pq.read_table(source / 'data/chunk-000/file-000.parquet', columns=['action'])['action'].to_pylist())
    first, last = cache[0], cache[1]
    torch.testing.assert_close(first['demonstration']['actions'], recorded[:2])
    torch.testing.assert_close(last['demonstration']['actions'][0], recorded[2])
    assert last['valid_mask'].tolist() == [True, False] and last['demonstration']['actions'][1].eq(0).all()
    assert last['demonstration']['terminal'] and last['demonstration']['rewards'].tolist() == [1., 0.]


@pytest.fixture
def replay_headers(tmp_path, monkeypatch):
    from enactive.training.rl.common.rlt_feature_contract import action_encoding_from_coordinates
    from enactive.training.rl.common.rlt_offline_data import admit_offline_replay

    units = ['rad', 'm', 'normalized']
    coordinates = {'delta_mask': [True, False, False], 'lower': [-2., 0., 0.], 'upper': [2., .1, 1.],
                   'axis_units': units, 'source_to_robot_scale': [1.] * 3, 'source_to_robot_offset': [0.] * 3}
    summary = {'action_dim': 3, 'proprio_dim': 3, 'num_action_chunks': 4, 'action_units': list(units),
               'action_encoding': action_encoding_from_coordinates(coordinates, output_activation='identity')}
    data, metadata = _synthetic_joint_header(tmp_path, summary, monkeypatch)
    data['joint_action_coordinates'] = coordinates
    header = tmp_path / 'trajectory/meta/info.json'
    info = json.loads(header.read_text())
    for feature in info['features'].values():
        feature['names'] = [f'axis{index}_{unit}' for index, unit in enumerate(units)]
    for vector in metadata['joint_position']['modalities'].values():
        vector['joint_position']['dimension_names'] = list(info['features']['action']['names'])
    annotations = _review(tmp_path)
    data['datasets'].append({**data['datasets'][0], 'path': str(tmp_path / 'unreviewed-no-data')})
    for target in ('pyarrow.parquet.read_table', 'enactive.data.vla.build_vla_data',
                   'enactive.training.rl.common.rlt_assets.feature_identity',
                   'enactive.modeling.models.common.registry.load_enactive_model'):
        monkeypatch.setattr(target, lambda *args, **kwargs: pytest.fail('Admission read more than metadata'))

    def admit():
        header.write_text(json.dumps(info))
        (tmp_path / 'vla_metadata.json').write_text(json.dumps(metadata))
        return admit_offline_replay(tmp_path, summary, data, demonstration_annotations=annotations)

    return admit, summary, data, info, metadata['joint_position']


@pytest.mark.parametrize('change,error', [('scale', 'scale'), ('center', 'center'), ('delta_mask', 'delta_mask'),
    ('action_units', 'units'), ('checkpoint_bounds', 'center|scale'), ('raw_units', 'units'),
    ('state_order', 'state axes'), ('relative_recording', 'recorded absolute'), ('state_frame', 'robot proprioception')])
def test_header_admission_checks_overlapping_joint_contracts(replay_headers, change, error):
    admit, summary, data, info, checkpoint = replay_headers
    assert list(admit().readers) == [0]
    if change in ('scale', 'center', 'delta_mask'):
        summary['action_encoding'][change] = {'scale': [3.] * 3, 'center': [0.] * 3, 'delta_mask': [True] * 3}[change]
    elif change == 'action_units':
        summary['action_units'][1] = 'rad'
    elif change == 'checkpoint_bounds':
        checkpoint['action_coordinates'] = {**data.pop('joint_action_coordinates'), 'upper': [2., .2, 1.]}
    elif change == 'raw_units':
        info['features']['action']['units'] = ['rad'] * 3
    elif change == 'state_order':
        info['features']['observation.state']['names'].reverse()
    elif change == 'relative_recording':
        info['features']['action']['representation'] = 'chunk_anchor'
    else:
        checkpoint['modalities']['state']['joint_position']['reference_frame'] = 'master'
    with pytest.raises(ValueError, match=error):
        admit()


def test_raw_and_checkpoint_gripper_conventions_must_agree(replay_headers):
    admit, _, _, info, checkpoint = replay_headers
    info['features']['action']['gripper_convention'] = 'positive_opens'
    declaration = checkpoint['modalities']['action']['joint_position']
    declaration['gripper_convention'] = 'positive_closes'
    with pytest.raises(ValueError, match='gripper convention'):
        admit()
    declaration['gripper_convention'] = 'positive_opens'
    assert list(admit().readers) == [0]


def test_master_frame_requires_matching_declarations_and_explicit_calibration(replay_headers):
    admit, summary, data, info, checkpoint = replay_headers
    data.pop('joint_action_coordinates')
    action = checkpoint['modalities']['action']['joint_position']
    action['reference_frame'] = 'master'
    with pytest.raises(ValueError, match='reference_frame'):
        admit()
    data['datasets'][0]['action_reference_frame'] = 'master'
    with pytest.raises(ValueError, match='explicit source-to-robot calibration'):
        admit()
    summary['source_to_robot_calibrated'] = True
    summary['action_encoding']['source_to_robot_scale'] = [-2., 1., 1.]
    assert list(admit().readers) == [0]
    del summary['action_encoding']['source_to_robot_offset']
    with pytest.raises(ValueError, match='explicit source-to-robot calibration'):
        admit()
    info['features']['action']['reference_frame'] = 'robot'
    with pytest.raises(ValueError, match='conflicts with recorded'):
        admit()


@pytest.mark.parametrize('mismatch', [None, 'robot_type', 'state_order', 'reference_frame', 'gripper_convention'])
def test_stage1_mixture_compares_every_physical_source_before_merging(tmp_path, mismatch):
    from tools.ci.test_joint_position_7d import _build, _fixture

    data = _fixture(tmp_path / 'first')
    second = _fixture(tmp_path / 'second')['datasets'][0]
    data['datasets'].append(second)
    data['joint_action_coordinates'] = {'delta_mask': [False] * 7, 'lower': [0.] * 7, 'upper': [1.] * 7,
                                        'source_to_robot_scale': [1.] * 7, 'source_to_robot_offset': [0.] * 7}
    path = tmp_path / 'second/meta/info.json'
    info = json.loads(path.read_text())
    if mismatch == 'robot_type':
        info['robot_type'] = 'another_arm'
    elif mismatch == 'state_order':
        info['features']['observation.state']['names'].reverse()
    elif mismatch == 'reference_frame':
        second['action_reference_frame'] = 'master'
    elif mismatch == 'gripper_convention':
        info['features']['action']['gripper_convention'] = 'positive_closes'
    path.write_text(json.dumps(info))
    if mismatch:
        with pytest.raises(ValueError, match='incompatible physical contracts'):
            _build(data)
    else:
        built = _build(data)
        assert len(built.train_dataset) == 12
        assert built.checkpoint_metadata['joint_position']['action_coordinates'] == data['joint_action_coordinates']
        built.train_dataset.clear_runtime_caches()


def test_native_step_delta_replay_never_becomes_reviewed_joint_targets(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from enactive.data.adapters import validate_dataset_source
    from enactive.data.vla import build_vla_data
    from enactive.training.rl.common.rlt_offline_data import admit_offline_replay, prepare_features_from_contract
    from tools.ci.test_maniskill_joint_data import _fixture

    source = tmp_path / 'embedded'
    _, rows = _fixture(source)
    header = source / 'meta/info.json'
    info = json.loads(header.read_text())
    info['features']['actions']['units'] = ['normalized'] * 8
    header.write_text(json.dumps(info))
    entry = {'adapter': 'maniskill_joint_action', 'path': str(source)}
    data = {'trajectory_representation': 'step_delta', 'action_horizon': 4, 'datasets': [entry]}
    path = tmp_path / 'data.yaml'
    path.write_text(yaml.safe_dump(data))
    built = build_vla_data(config_path=path, data_args=SimpleNamespace(), training_args=SimpleNamespace(seed=4),
                          traj_repr='step_delta', resolved_inject_rel_pose_generator=False, world_size=1, rank=0,
                          is_main_process=False, inspect_sample=False)
    _stage1_sidecar(tmp_path, built.checkpoint_metadata, 4, 8, 'step_delta', monkeypatch)
    summary = {'z_dim': 3, 'proprio_dim': 9, 'action_dim': 8, 'chunk_size': 2, 'num_action_chunks': 4,
               'num_inference_steps': 1, 'compute_precision': 'fp32', 'parameter_precision': 'fp32', 'action_units': ['normalized'] * 8,
               'action_encoding': {'version': 'direct_affine_v1', 'scale': [1.] * 8, 'center': [0.] * 8,
                                   'source_to_robot_scale': [1.] * 8, 'source_to_robot_offset': [0.] * 8}}
    _frozen_teacher(monkeypatch, summary)
    cache = RLTFeatureDataset(prepare_features_from_contract(tmp_path, summary, {'action_std': [.1] * 8}, path,
                                                             tmp_path / 'cache', stride=1)['output'])
    assert len(cache) == 5 and 'joint_action_coordinates' not in cache.manifest['source']
    torch.testing.assert_close(cache[1]['obs']['proprio'], torch.tensor(rows[0][1]['state']))
    with pytest.raises(ValueError, match='reviewed interval'):
        admit_offline_replay(tmp_path, summary, data, demonstration_annotations=_review(tmp_path))
    with pytest.raises(ValueError, match='action_reference_frame'):
        validate_dataset_source({**entry, 'action_reference_frame': 'master'})
    with pytest.raises(ValueError, match='axis 7 units'):
        admit_offline_replay(tmp_path, {**summary, 'action_units': ['normalized'] * 7 + ['rad']}, data)
    built.checkpoint_metadata['control_action']['control_mode'] = 'pd_joint_pos'
    (tmp_path / 'vla_metadata.json').write_text(json.dumps(built.checkpoint_metadata))
    with pytest.raises(ValueError, match='control_mode'):
        admit_offline_replay(tmp_path, summary, data)


@pytest.mark.parametrize("stateful", [False, True])
@pytest.mark.parametrize("compute,storage", [("fp32", "fp32"), ("bf16", "fp32"), ("bf16", "bf16")])
def test_prepare_freezes_one_teacher_and_uses_predictions(tmp_path, monkeypatch, actor_config, stateful, compute, storage):
    from types import SimpleNamespace
    from enactive.training.rl.common.rlt_offline_data import prepare_features
    from enactive.modeling.models.common import registry
    from enactive.training.rl.common import rlt_assets
    from enactive.data import vla
    from enactive.modeling.models.layerwise.action_flow.representation import extract_rl_observation
    from enactive.training.rl import config as rl_config
    from enactive.data.trajectory.joint_position import JOINT_POSITION_PHYSICAL_CONTRACT

    summary = {'z_dim': 4, 'action_dim': 2, 'proprio_dim': 2, 'chunk_size': 5, 'num_action_chunks': 5,
               'num_inference_steps': 10, 'action_encoding': actor_config['action_encoding'],
               'compute_precision': compute, 'parameter_precision': storage}
    config = {'model': {'model_path': str(tmp_path), 'compute_precision': compute, 'parameter_precision': storage},
              'algorithm': {'action_std': [.002, .002]}}
    monkeypatch.setattr(rl_config, 'load_rl_config', lambda path, *, repo: config)
    monkeypatch.setattr('enactive.training.rl.common.rlt_feature_contract.episode_feature_contract', lambda cfg: summary)
    raw_data, metadata = _synthetic_joint_header(tmp_path, summary, monkeypatch)
    monkeypatch.setattr(rlt_assets, 'feature_identity', lambda *args, **kwargs: {'version': FEATURE_IDENTITY_VERSION, 'fixture': True, **kwargs})
    class Teacher(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.parameter = torch.nn.Parameter(torch.ones(1))
            self.projection = torch.nn.Linear(4, 4)
            self.calls = 0
            self.config = SimpleNamespace(visual_memory={"fixture": "history"})
            self.stream_capabilities = SimpleNamespace(supports_stateful_policy=stateful)
            self.rlt_module, self.rlt_actor = object(), None
            self.seen_states = []
        def configure_policy_input_runtime(self, **kwargs):
            assert kwargs['num_inference_steps'] == 10
        def initial_policy_state(self, batch_size, *, device):
            return 0
        def extract_rl_observation(self, **kwargs):
            return extract_rl_observation(self, **kwargs)
        def build_policy_inputs(self, **kwargs):
            assert kwargs['visual_memory_frames'] == {'base': ['history']}
            assert kwargs['proprio_state'] == [0., .04]
            assert kwargs['visual_memory_states'] is None
            assert kwargs['visual_memory_frame_gaps'] == [-1.]
            return {}
        def infer_policy(self, inputs):
            assert not self.training and not self.parameter.requires_grad and not torch.is_grad_enabled()
            self.calls += 1
            self.seen_states.append(inputs.get('policy_state'))
            encoded = self.projection(torch.ones(1, 4))
            assert encoded.dtype == {'fp32': torch.float32, 'bf16': torch.bfloat16}[compute]
            result = {'z_rl': encoded}
            if stateful:
                result['policy_state'] = inputs['policy_state'] + 1
            return result
        def decode_policy_actions(self, output, **kwargs):
            return torch.full((5, 2), .03)
    dtype = {'fp32': torch.float32, 'bf16': torch.bfloat16}[storage]
    teacher = Teacher().to(dtype=dtype)
    before = {name: value.clone() for name, value in teacher.state_dict().items()}
    loads = []
    def load_model(*args, **kwargs):
        loads.append(kwargs['torch_dtype'])
        return teacher
    monkeypatch.setattr(registry, 'load_enactive_model', load_model)
    samples = [{'sample_meta': {'episode_index': i // 2, 'frame_index': i % 2,
                 'action_is_pad': [False] * 5}, 'instruction': 'task',
                'state': [0., .04], 'rgb_views': {}, 'actions': torch.full((5, 2), 999.),
                'visual_memory_frames': {'base': ['history']},
                'visual_memory_frame_gaps': [-1.]}
               for i in range(4)]
    def build_data(**kwargs):
        assert kwargs['data_args'].visual_memory_config == teacher.config.visual_memory
        assert not set(kwargs['config_data']['datasets'][0]) & {'execution', 'storage', 'kind', 'profile'}
        class Dataset(list):
            def iter_episode_indices(self, *, step):
                assert step == 1
                return [2, 0, 3, 1]
            def clear_runtime_caches(self):
                pass
        return SimpleNamespace(sample_contract=JOINT_POSITION_PHYSICAL_CONTRACT, checkpoint_metadata=metadata,
                               train_dataset=Dataset([samples[i] for i in [1, 3, 0, 2]]))
    monkeypatch.setattr(vla, 'build_vla_data', build_data)
    source = tmp_path / 'data.yaml'
    source.write_text(yaml.safe_dump(raw_data))
    preview = prepare_features('stage2.yaml', source, tmp_path / 'cache', stride=1, dry_run=True)
    assert preview['stride'] == 1 and not loads and not (tmp_path / 'cache').exists()
    with torch.autocast('cpu', dtype=torch.bfloat16):
        result = prepare_features('stage2.yaml', source, tmp_path / 'cache', stride=1)
    dataset = RLTFeatureDataset(result['output'])
    assert loads == [dtype] and teacher.calls == 4
    for name, value in teacher.state_dict().items():
        assert value.dtype == dtype
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    assert teacher.seen_states == ([0, 1, 0, 1] if stateful else [None] * 4)
    assert all('policy_state' not in dataset[i]['obs'] for i in range(len(dataset)))
    assert len(dataset.episode_ids) == 2 and torch.all(dataset[0]['obs']['ref_chunk'] == .03)


@pytest.mark.parametrize('precision', ['fp32', 'bf16'])
def test_real_qwen35_feature_cache_matches_online_compute_scope(tmp_path, monkeypatch, precision):
    pytest.importorskip('rlinf')
    from types import SimpleNamespace
    from transformers import BatchFeature
    from enactive.modeling.components.vlm import build_understander_backend
    from enactive.data import vla
    from enactive.runtime.inference.common.precision import InferencePrecision
    from enactive.modeling.models.common import registry
    from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
    from enactive.modeling.models.layerwise.model import LayerwiseModel
    from enactive.training.rl import config as rl_config
    from enactive.training.rl.common import rlt_assets
    from enactive.training.rl.common.rlt_offline_data import prepare_features
    from enactive.training.rl.rlinf.rlt_workers import EnactiveRLTRolloutWorker
    from tools.ci.test_pi_qwen35_backend import _tiny_qwen35_config
    from tools.ci.test_rlt_native import encoding

    dtype = {'fp32': torch.float32, 'bf16': torch.bfloat16}[precision]
    torch.manual_seed(173)
    payload = build_understander_backend('qwen3_5').build_action_flow_config_dict(
        vlm_config=_tiny_qwen35_config(), vlm_path='unused', torch_dtype=dtype, device='cpu',
        action_dim=4, action_horizon=3, generator_hidden_size=32,
        generator_intermediate_size=64, generator_attention_layout='full')
    payload['vlm_config'].pop('processor_path', None)
    payload.update(model_type='layerwise', generator_core='action_flow',
                   rlt={'embed_dim': 32, 'prefix_seq_len': 128, 'num_layers': 1, 'num_heads': 4})
    model = LayerwiseModel(ActionFlowConfig(**payload)).to(dtype=dtype).eval().requires_grad_(False)
    model._pi05_policy_num_inference_steps = 2
    model._pi05_policy_action_dim = 4
    inputs = dict(input_ids=torch.arange(1, 111).reshape(1, -1), attention_mask=torch.ones(1, 110, dtype=torch.long),
                  action_input=BatchFeature({'state': torch.full((1, 1, 64), .1)}),
                  initial_noise=torch.ones(1, 3, 4))
    # Isolate execution precision with fixed, already serialized model inputs.
    # Actual understander, representation encoder and denoiser run unmodified.
    monkeypatch.setattr(model, 'build_policy_inputs', lambda **kwargs: inputs)
    monkeypatch.setattr(model, 'decode_policy_actions', lambda output, **kwargs: output['action_pred_full'][0])
    monkeypatch.setattr(model, 'configure_policy_input_runtime', lambda **kwargs: None)
    monkeypatch.setattr(registry, 'load_enactive_model', lambda *args, **kwargs: model)
    summary = {'z_dim': 32, 'action_dim': 4, 'proprio_dim': 4, 'chunk_size': 3, 'num_action_chunks': 3,
               'num_inference_steps': 2, 'action_encoding': encoding(4),
               'compute_precision': precision, 'parameter_precision': precision}
    monkeypatch.setattr(rl_config, 'load_rl_config', lambda path, *, repo: {
        'model': {'model_path': str(tmp_path)}, 'algorithm': {'action_std': [.002] * 4}})
    monkeypatch.setattr('enactive.training.rl.common.rlt_feature_contract.episode_feature_contract', lambda cfg: summary)
    raw_data, metadata = _synthetic_joint_header(tmp_path, summary, monkeypatch)
    monkeypatch.setattr(rlt_assets, 'feature_identity', lambda *args, **kwargs: {'version': FEATURE_IDENTITY_VERSION, **kwargs})
    raw = {'instruction': 'fixed instruction', 'rgb_views': {}, 'proprio_state': torch.zeros(4)}

    class Dataset(list):
        def iter_episode_indices(self, *, step):
            return range(0, len(self), step)

        def clear_runtime_caches(self):
            pass

    samples = Dataset([{'instruction': raw['instruction'], 'rgb_views': raw['rgb_views'],
                        'state': raw['proprio_state'], 'sample_meta': {
                            'episode_index': 0, 'frame_index': 0, 'action_is_pad': [False] * 3}}])
    monkeypatch.setattr(vla, 'build_vla_data', lambda **kwargs: SimpleNamespace(
        sample_contract='joint_position_physical_v1', train_dataset=samples, checkpoint_metadata=metadata))
    data = tmp_path / 'data.yaml'
    data.write_text(yaml.safe_dump(raw_data))
    before = {key: value.clone() for key, value in model.state_dict().items()}
    cached = RLTFeatureDataset(prepare_features('fixture.yaml', data, tmp_path / 'cache', stride=1)['output'])[0]['obs']
    worker = SimpleNamespace(features=model, feature_precision=InferencePrecision(precision))
    with torch.no_grad():
        online = EnactiveRLTRolloutWorker.features_for(worker, raw)
        unscoped = model.extract_rl_observation(**raw)
    torch.testing.assert_close(cached, {key: value[0] for key, value in online.items()}, rtol=0, atol=0)
    assert torch.equal(unscoped['z_rl'], online['z_rl']) is (precision == 'fp32')
    torch.testing.assert_close(model.state_dict(), before, rtol=0, atol=0)


@pytest.mark.parametrize('fraction,stride,wrong_contract', [(1., 1, False), (1., 2, False),
                                                         (.5, 1, False), (.5, 2, False), (1., 1, True)])
def test_prepare_direct_features_uses_real_libero_samples_in_episode_order(tmp_path, monkeypatch, fraction, stride, wrong_contract):
    from types import SimpleNamespace
    from enactive.data import vla
    from enactive.modeling.models.common import registry
    from enactive.modeling.models.layerwise.action_flow.representation import extract_rl_observation
    from enactive.training.rl.common.rlt_offline_data import prepare_features
    from tools.ci.test_libero_visual_history import _write_fixture
    from tools.ci.test_rlt_mujoco import _rl_config

    source = tmp_path / 'libero'
    _write_fixture(source)
    episodes = source / 'meta/episodes.jsonl'
    episodes.write_text('\n'.join(reversed(episodes.read_text().splitlines())) + '\n')
    config = _rl_config(tmp_path)
    metadata = {'libero': {'robot_type': 'unknown', 'modalities': {
        'state': {'state': {'shape': [8], 'source_key': 'state'}},
        'action': {'actions': {'shape': [7], 'source_key': 'actions'}},
    }}}
    (Path(config['model']['model_path']) / 'vla_metadata.json').write_text(json.dumps(metadata))
    config_path = tmp_path / 'rl.yaml'
    config_path.write_text(yaml.safe_dump(config))
    data = {'action_horizon': 4, 'trajectory_representation': 'step_delta', 'shuffle': True,
            'datasets': [{'adapter': 'libero_joint_action', 'path': str(source), 'sample_fraction': fraction}]}
    data_path = tmp_path / 'data.yaml'
    data_path.write_text(yaml.safe_dump(data))
    built = []
    real_builder = vla.build_vla_data

    def build_data(**kwargs):
        result = real_builder(**kwargs)
        if wrong_contract:
            result.sample_contract = 'joint_position_physical_v1'
        built.append(result.train_dataset)
        return result

    monkeypatch.setattr(vla, 'build_vla_data', build_data)

    class Teacher(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.parameter = torch.nn.Parameter(torch.ones(1))
            self.config = SimpleNamespace(visual_memory=None)
            self.stream_capabilities = SimpleNamespace(supports_stateful_policy=False)
            self.rlt_module, self.rlt_actor = object(), None
            self.seen = []

        def configure_policy_input_runtime(self, **kwargs):
            pass

        def extract_rl_observation(self, **kwargs):
            return extract_rl_observation(self, **kwargs)

        def build_policy_inputs(self, **kwargs):
            state = kwargs['proprio_state']
            assert state.shape == (8,)
            assert set(kwargs['rgb_views']) == {'base', 'left_wrist'}
            self.seen.append(float(state[0]))
            return {'state': state}

        def infer_policy(self, inputs):
            assert not self.training and not self.parameter.requires_grad and not torch.is_grad_enabled()
            return {'z_rl': torch.full((1, 8), float(inputs['state'][0]))}

        def decode_policy_actions(self, output, **kwargs):
            return torch.full((4, 7), 1.25)  # Preserve raw teacher, never recorded demo actions or clipped targets.

    teacher = Teacher()
    monkeypatch.setattr(registry, 'load_enactive_model', lambda *args, **kwargs: teacher)
    if wrong_contract:
        with pytest.raises(ValueError, match='require libero_joint_physical_v1 samples'):
            prepare_features(config_path, data_path, tmp_path / 'cache', stride=stride, seed=7)
        assert not teacher.seen
        return
    result = prepare_features(config_path, data_path, tmp_path / 'cache', stride=stride, seed=7)
    selected = built[0]
    reader = getattr(selected, 'dataset', selected)
    assert not reader._episode_cache
    expected = sorted((sample['sample_meta']['episode_index'], sample['sample_meta']['frame_index'])
                      for sample in selected if sample['sample_meta']['frame_index'] % stride == 0)
    cached = RLTFeatureDataset(result['output'])
    assert [(int(row['episode_id'].split('episode')[-1]), row['frame_index'])
            for row in cached.entries] == expected
    assert teacher.seen == [episode * 10 + frame for episode, frame in expected]
    assert len(cached) == len(expected) > 0
    for index, (episode, frame) in enumerate(expected):
        row = cached[index]
        assert torch.equal(row['obs']['ref_chunk'], torch.full((4, 7), 1.25))
        assert torch.equal(row['valid_mask'], torch.arange(2) + frame < (5 if episode == 0 else 3))
    assert cached.manifest['actor_config']['action_encoding']['version'] == 'direct_affine_v1'
    assert cached.manifest['source']['data_config_sha256']
    assert cached.manifest['feature']['files']['config.json']


def test_prepare_direct_features_rejects_absolute_target_data_before_loading_model(tmp_path, monkeypatch):
    from enactive.modeling.models.common import registry
    from enactive.training.rl.common.rlt_offline_data import prepare_features
    from tools.ci.test_rlt_mujoco import _rl_config

    config_path = tmp_path / 'rl.yaml'
    config_path.write_text(yaml.safe_dump(_rl_config(tmp_path)))
    data_path = tmp_path / 'data.yaml'
    data_path.write_text(yaml.safe_dump({'action_horizon': 4, 'trajectory_representation': 'absolute_target',
        'datasets': [{'adapter': 'libero_joint_action', 'path': str(tmp_path / 'unused')}]}))
    monkeypatch.setattr(registry, 'load_enactive_model', lambda *args, **kwargs: pytest.fail('Loaded mismatched teacher'))
    with pytest.raises(ValueError, match='step_delta'):
        prepare_features(config_path, data_path, tmp_path / 'cache')


def test_prepare_joint_features_preserves_teacher_outputs_across_recorded_action_representations(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from enactive.data import vla
    from enactive.data.trajectory.joint_position import JointPositionMixtureDataset
    from enactive.modeling.models.common import registry
    from enactive.modeling.models.layerwise.action_flow.representation import extract_rl_observation
    from enactive.training.rl import config as rl_config
    from enactive.training.rl.common import rlt_assets
    from enactive.training.rl.common.rlt_offline_data import prepare_features
    from tools.ci.test_joint_position_trajectory import _write_v3_fixture
    from tools.ci.test_rlt_native import encoding

    source = tmp_path / 'joint-data'
    _write_v3_fixture(source)
    data = yaml.safe_load(Path('scripts/configs/data/joint_position__arx_x5_bimanual__h50.yaml').read_text())
    data['datasets'][0]['path'] = str(source)
    data.pop('joint_action_coordinates', None)
    metadata = JointPositionMixtureDataset.inspect_replay_metadata(data['datasets'][0], 'chunk_anchor')
    _stage1_sidecar(tmp_path, metadata, 50, 14, 'chunk_anchor', monkeypatch)
    summary = {'z_dim': 4, 'action_dim': 14, 'proprio_dim': 14, 'chunk_size': 5, 'num_action_chunks': 50,
               'num_inference_steps': 10, 'action_encoding': encoding(14),
               'compute_precision': 'fp32', 'parameter_precision': 'fp32'}
    monkeypatch.setattr(rl_config, 'load_rl_config', lambda path, *, repo: {
        'model': {'model_path': str(tmp_path)}, 'algorithm': {'action_std': [.002] * 14}})
    summary['action_encoding']['delta_mask'] = data['datasets'][0]['delta_action_mask']
    monkeypatch.setattr('enactive.training.rl.common.rlt_feature_contract.episode_feature_contract', lambda cfg: summary)
    monkeypatch.setattr(rlt_assets, 'feature_identity', lambda *args, **kwargs: {'version': FEATURE_IDENTITY_VERSION, 'fixture': True})
    recorded = []
    real_builder = vla.build_vla_data

    def build_data(**kwargs):
        built = real_builder(**kwargs)
        recorded.append({(sample['sample_meta']['episode_index'], sample['sample_meta']['frame_index']):
                         torch.as_tensor(sample['actions']) for sample in built.train_dataset})
        return built

    monkeypatch.setattr(vla, 'build_vla_data', build_data)

    class Teacher(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.parameter = torch.nn.Parameter(torch.ones(1))
            self.config = SimpleNamespace(visual_memory=None)
            self.stream_capabilities = SimpleNamespace(supports_stateful_policy=False)
            self.rlt_module, self.rlt_actor = object(), None

        def configure_policy_input_runtime(self, **kwargs):
            pass

        def extract_rl_observation(self, **kwargs):
            return extract_rl_observation(self, **kwargs)

        def build_policy_inputs(self, *, instruction, rgb_views, proprio_state, **kwargs):
            assert set(rgb_views) == {'base', 'left_wrist', 'right_wrist'}
            return {'state': torch.as_tensor(proprio_state), 'pixels': torch.tensor(
                [rgb_views[name].astype('float32').mean() for name in sorted(rgb_views)])}

        def infer_policy(self, inputs):
            return {'z_rl': torch.cat((inputs['state'][:1], inputs['pixels']))[None]}

        def decode_policy_actions(self, output, *, proprio_state):
            # The checkpoint owner supplies physical targets, independently of
            # the recorded action representation and its unrelated labels.
            return torch.as_tensor(proprio_state)[None].repeat(50, 1) + .25

    monkeypatch.setattr(registry, 'load_enactive_model', lambda *args, **kwargs: Teacher())
    caches = []
    for representation in ('chunk_anchor', 'absolute_target'):
        data['trajectory_representation'] = representation
        if representation == 'absolute_target':
            data['datasets'][0].pop('delta_action_mask')
        path = tmp_path / f'{representation}.yaml'
        path.write_text(yaml.safe_dump(data))
        result = prepare_features('fixture.yaml', path, tmp_path / representation, stride=1)
        caches.append(RLTFeatureDataset(result['output']))
    assert any(not torch.equal(recorded[0][key], recorded[1][key]) for key in recorded[0])
    assert len(caches[0]) == len(caches[1]) == 5
    assert [row['episode_id'] for row in caches[0].entries] == [row['episode_id'] for row in caches[1].entries]
    for index in range(len(caches[0])):
        left, right = caches[0][index], caches[1][index]
        torch.testing.assert_close(left, right, rtol=0, atol=0)
        expected = left['obs']['proprio'][None].repeat(50, 1) + .25
        torch.testing.assert_close(left['obs']['ref_chunk'], expected, rtol=0, atol=0)


def test_reference_intervention_uses_donor_deltas_with_current_anchor(actor_config, monkeypatch):
    class TeacherActor(RLTActor):
        def forward(self, obs, **kwargs):
            self.observed = obs
            return self.reference(obs)
    actor = TeacherActor(**actor_config)
    proprio = torch.tensor([[.1, .02], [1.1, .08]])
    ref = proprio[:, None, :].repeat(1, 5, 1)
    ref[0, :, 0] += .02
    ref[1, :, 0] += .12
    obs = {'z_rl': torch.zeros(2, 4), 'proprio': proprio, 'ref_chunk': ref.clone()}
    expected = actor.reference(obs).flip(0)
    monkeypatch.setattr(torch, 'randperm', lambda *args, **kwargs: torch.tensor([1, 0]))
    model = RLTImitationModel(actor, {}, reference_intervention_prob=1.0)
    loss = model(obs, torch.ones(2, 5, dtype=torch.bool))['loss']
    assert torch.allclose(loss, torch.tensor(0.))
    assert torch.allclose(actor.reference(actor.observed), expected)
    assert torch.equal(actor.observed['proprio'], proprio)
    assert torch.equal(obs['ref_chunk'], ref)
    assert torch.allclose(actor.observed['ref_chunk'][0, :, 0], torch.full((5,), .22))
    model.eval()
    model(obs, torch.ones(2, 5, dtype=torch.bool))
    assert torch.equal(actor.observed['ref_chunk'], ref)


def test_admission_and_holdout_preserve_rng_and_actor_mode(tmp_path, feature_cache, actor_config):
    actor = RLTActor(**actor_config)
    root = tmp_path / 'component'
    export_actor_initialization(actor, root, actor_config=actor_config, feature={},
        training_episodes=['0'], validation_episodes=['3'], validation=report())
    before = torch.get_rng_state().clone()
    validate_actor_initialization(root)
    assert torch.equal(torch.get_rng_state(), before)
    actor.train()
    evaluate_actor(actor, RLTFeatureDataset(feature_cache, ['3']), thresholds())
    assert actor.training and torch.equal(torch.get_rng_state(), before)


def test_holdout_without_temporal_support_is_failed_finite_report(tmp_path, actor_config):
    rows = [{'episode_id': 'one', 'frame_index': 0, 'valid_mask': torch.tensor([True, False, False, False, False]),
             'obs': {'z_rl': torch.zeros(4), 'proprio': torch.tensor([0., .04]),
                     'ref_chunk': torch.zeros(5, 2)}}]
    root = tmp_path / 'cache'
    write_feature_cache(rows, root, actor_config=actor_config, feature={'version': FEATURE_IDENTITY_VERSION}, reference_horizon=5, source={})
    result = evaluate_actor(RLTActor(**actor_config), RLTFeatureDataset(root), thresholds())
    assert not result['checks']['smoothness']
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize('value', [True, 1.5, '2'])
def test_training_budget_is_not_coerced(tmp_path, feature_cache, value):
    config = {'features': str(feature_cache), 'output_dir': str(tmp_path / 'fit'),
              'validation_episodes': ['3'], 'validation': thresholds(),
              'training': {'max_steps': value, 'use_cpu': True}}
    path = tmp_path / 'fit.yaml'
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match='positive integers'):
        train_actor_initialization(path)


def test_resumed_actor_matches_uninterrupted_training(tmp_path, feature_cache):
    from safetensors.torch import load_file
    config = {'features': str(feature_cache), 'output_dir': str(tmp_path / 'full'),
              'validation_episodes': ['3'], 'validation': thresholds(),
              'reference_intervention_prob': .5,
              'training': {'max_steps': 4, 'save_steps': 2, 'use_cpu': True,
                           'per_device_train_batch_size': 3}}
    path = tmp_path / 'fit.yaml'
    path.write_text(yaml.safe_dump(config))
    full = train_actor_initialization(path)
    config['output_dir'] = str(tmp_path / 'resumed')
    config['resume_from_checkpoint'] = str(tmp_path / 'full' / 'checkpoint-2')
    path.write_text(yaml.safe_dump(config))
    resumed = train_actor_initialization(path)
    full_state = load_file(str(Path(full['component']) / 'actor.safetensors'))
    resumed_state = load_file(str(Path(resumed['component']) / 'actor.safetensors'))
    assert full_state.keys() == resumed_state.keys()
    for key in full_state:
        torch.testing.assert_close(full_state[key], resumed_state[key], rtol=0, atol=0)
