"""Deterministic candidate admission on immutable saved feature observations."""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from torch.utils.data import Dataset

from enactive.modeling.models.common.rlt_imitation import evaluate_actor
from enactive.training.rl.common.rlt_import import journal_files, source_identity
from enactive.training.rl.common.rlt_journal import contract_digest
from enactive.training.rl.common.rlt_offline_data import RLTFeatureDataset


class JournalObservations(Dataset):
    """Evaluation may inspect unreliable requests, never train on them."""
    def __init__(self, path, episode_ids, chunk_size):
        self.episode_ids = list(episode_ids)
        self.rows = []
        for identity in self.episode_ids:
            folder = Path(path)/identity
            for intent in sorted(folder.glob('intent-*.pt')):
                value = torch.load(intent, map_location='cpu', weights_only=False)
                receipt = folder/intent.name.replace('intent-', 'chunk-')
                count = chunk_size
                if receipt.exists():
                    count = int(torch.load(receipt, map_location='cpu', weights_only=False)['valid_count'])
                if count:
                    self.rows.append({'obs': {k: v.squeeze(0).float() for k, v in value['obs'].items()},
                                      'valid_mask': torch.arange(chunk_size) < count})
        if not self.rows:
            raise ValueError('Guard journal observations are empty')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def guard_datasets(spec: dict, contract: dict) -> tuple[dict[str, Dataset], str]:
    result, identity = {}, {}
    for entry in spec['datasets']:
        name = entry['name']
        if name in result:
            raise ValueError('Guard dataset names must be unique')
        if entry['kind'] == 'features':
            data = RLTFeatureDataset(entry['path'], entry.get('episode_ids'))
            if data.manifest['feature'] != contract['feature'] or data.manifest['actor_config'] != {
                    k: v for k, v in contract['actor'].items() if k != 'input_normalization'}:
                raise ValueError('Guard feature/action identity differs')
            fingerprint = {'manifest': data.manifest['digest'], 'episode_ids': data.episode_ids}
        elif entry['kind'] == 'journal':
            saved = source_identity(entry['snapshot'], contract)
            if str(Path(entry['path']).resolve()) != str(Path(saved['journal_dir']).resolve()):
                raise ValueError('Guard journal does not belong to its source snapshot')
            fingerprint = {}
            for ep in entry['episode_ids']:
                if Path(ep).name != ep:
                    raise ValueError('Unsafe guard episode identity')
                folder = Path(entry['path'])/ep
                meta = torch.load(folder/'metadata.pt', map_location='cpu', weights_only=False)
                if meta['contract'] != saved['contract']:
                    raise ValueError('Guard episode has an incompatible observation contract')
                fingerprint[ep] = journal_files(folder)
            data = JournalObservations(entry['path'], entry['episode_ids'], contract['actor']['chunk_size'])
        else:
            raise ValueError('Guard dataset kind must be features or journal')
        result[name] = data
        identity[name] = fingerprint
    if not result:
        raise ValueError('Candidate guard requires fixed datasets')
    groups = spec['joint_groups']
    selected = [i for indices in groups.values() for i in indices]
    expected = [i for i, flag in enumerate(contract['actor']['action_encoding']['delta_mask']) if flag]
    if len(set(selected)) != len(selected) or sorted(selected) != expected or any(not x for x in groups.values()):
        raise ValueError('Guard joint groups must partition the joint dimensions')
    for key in ('relative_tolerance', 'absolute_floor_rad'):
        if not math.isfinite(float(spec[key])) or float(spec[key]) < 0:
            raise ValueError('Guard tolerances must be finite and nonnegative')
    return result, contract_digest({'data': identity, 'joint_groups': groups,
                                  'thresholds': spec['thresholds'],
                                  'relative_tolerance': spec['relative_tolerance'],
                                  'absolute_floor_rad': spec['absolute_floor_rad']})


def validate_guard_training_roles(spec: dict, *, initialization: dict | None = None, replay_import: dict | None = None) -> None:
    from enactive.training.rl.common.rlt_offline_data import feature_selection_identity, require_disjoint_features
    for entry in spec['datasets']:
        if entry['kind'] == 'features' and initialization:
            data = RLTFeatureDataset(entry['path'], entry.get('episode_ids'))
            training = initialization.get('training_data_identity')
            if not training:
                raise ValueError('Feature guard admission requires an initialization with training_data_identity')
            require_disjoint_features(training, feature_selection_identity(data))
        if entry['kind'] == 'journal' and replay_import:
            for episode in entry['episode_ids']:
                files = journal_files(Path(entry['path'])/episode)
                for imported in replay_import['episodes']:
                    same_journal = Path(entry['path']).resolve() == Path(replay_import['journal_dir']).resolve()
                    same_episode = (same_journal and episode == imported['id']) or files == dict(imported['files'])
                    if same_episode:
                        raise ValueError('Replay import overlaps candidate admission journal episodes')


def validate_journal_training_role(spec: dict, journal: str | Path, episode_id: str) -> None:
    training_files = None
    for entry in spec['datasets']:
        if entry['kind'] != 'journal':
            continue
        if Path(entry['path']).resolve() == Path(journal).resolve() and episode_id in entry['episode_ids']:
            raise ValueError('Training episode overlaps candidate admission journal')
        if training_files is None:
            training_files = journal_files(Path(journal)/episode_id)
        for identity in entry['episode_ids']:
            if training_files == journal_files(Path(entry['path'])/identity):
                raise ValueError('Copied training episode overlaps candidate admission journal')


def evaluate_guard(actor: torch.nn.Module, datasets: dict[str, Dataset], spec: dict, baseline: dict | None = None) -> dict:
    report = {'datasets': {}, 'passed': True}
    for name, data in datasets.items():
        value = evaluate_actor(actor, data, dict(spec['thresholds']))
        metrics = value['metrics']
        groups = {}
        for group, indices in spec['joint_groups'].items():
            groups[group] = {'joint_mae_rad': sum(metrics['per_dimension_mae'][i] for i in indices)/len(indices),
                             'second_diff_rad': sum(metrics['per_dimension_second_diff_rad'][i] for i in indices)/len(indices)}
        value['groups'] = groups
        value['nonregression_checks'] = {}
        if baseline:
            for group, values in groups.items():
                for metric, candidate in values.items():
                    initial = baseline['datasets'][name]['groups'][group][metric]
                    limit = initial + max(initial*float(spec['relative_tolerance']), float(spec['absolute_floor_rad']))
                    value['nonregression_checks'][f'{group}/{metric}'] = math.isfinite(candidate) and candidate <= limit
        value['passed'] = value['passed'] and all(value['nonregression_checks'].values())
        report['datasets'][name] = value
        report['passed'] = report['passed'] and value['passed']
    return report


def write_guard_report(path: str | Path, report: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)
