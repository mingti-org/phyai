"""Offline RLT actor initialization on the shared Trainer and model hooks."""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from yaml import YAMLError

from enactive.core.checkpoint.metadata import build_training_precision_metadata
from enactive.core.checkpoint.publication import write_checkpoint_json
from enactive.core.checkpoint.schema import checkpoint_manifest_with_training_state
from enactive.core.checkpoint.training_callbacks import CheckpointSaveCallback
from enactive.core.config.yaml_io import read_yaml_mapping
from enactive.modeling.models.common.rlt_actor import RLTActor
from enactive.modeling.models.common.rlt_imitation import RLTImitationModel, evaluate_actor, validate_holdout_thresholds
from enactive.modeling.models.common.rlt_initialization import export_actor_initialization, validate_actor_initialization
from enactive.training.rl.common.rlt_offline_data import RLTFeatureDataset, collate_features, feature_selection_identity


class ActorImitationCheckpointCallback(CheckpointSaveCallback):
    """Bind shared Trainer state to its component data and precision contract."""

    def __init__(self, contract, runtime):
        self.contract, self.runtime = contract, runtime

    def _save_artifacts(self, args, state, **kwargs):
        root = Path(args.output_dir) / f'checkpoint-{state.global_step}'
        manifest = checkpoint_manifest_with_training_state({
            'schema': 'enactive_rlt_imitation_checkpoint', 'version': 1,
            'global_step': state.global_step, 'training_contract': self.contract,
            'runtime': build_training_precision_metadata(self.runtime),
        }, root)
        write_checkpoint_json(root / 'component_manifest.json', manifest)
        validate_imitation_checkpoint(root, self.contract)


def validate_imitation_checkpoint(path, contract):
    path = Path(path)
    required = ('model.safetensors', 'optimizer.pt', 'scheduler.pt',
                'trainer_state.json', 'training_args.bin', 'component_manifest.json')
    if any(not (path / name).is_file() or not (path / name).stat().st_size for name in required):
        raise ValueError('Offline resume checkpoint is incomplete')
    rng_files = [path / 'rng_state.pth'] if contract['world_size'] == 1 else [
        path / f'rng_state_{rank}.pth' for rank in range(contract['world_size'])]
    if any(not p.is_file() or not p.stat().st_size for p in rng_files):
        raise ValueError('Offline resume checkpoint is incomplete: RNG states missing')
    manifest = json.loads((path / 'component_manifest.json').read_text())
    if (manifest.get('schema') != 'enactive_rlt_imitation_checkpoint'
            or manifest.get('version') != 1 or manifest.get('training_contract') != contract):
        raise ValueError('Offline resume dataset/split/actor/optimizer contract differs')
    step = json.loads((path / 'trainer_state.json').read_text()).get('global_step')
    if type(step) is not int or step < 1 or step != manifest.get('global_step'):
        raise ValueError('Offline resume checkpoint has invalid update count')
    return step


def _validate_imitation_output(root: Path, resume: str | None, contract: dict) -> int:
    if root.exists() and not root.is_dir():
        raise ValueError('Offline training output must be a directory')
    if resume:
        step = validate_imitation_checkpoint(resume, contract)
        contract_path = root / 'imitation_contract.json'
        if contract_path.exists() and json.loads(contract_path.read_text()) != contract:
            raise ValueError('Offline output resume contract differs')
        return step
    if root.exists() and any(root.iterdir()):
        raise ValueError('Offline training output is not empty; use explicit resume')
    return 0


def train_actor_initialization(config_path: str | Path, *, dry_run: bool = False) -> dict:
    """Validate the offline actor job and return its plan or fit and publish the component."""
    try:
        config = read_yaml_mapping(config_path)
    except YAMLError as exc:
        raise ValueError(f'Invalid offline actor YAML {config_path}: {exc}') from exc
    allowed = {'features', 'output_dir', 'validation_episodes', 'training', 'loss_weights',
               'validation', 'input_normalization', 'std_floor', 'resume_from_checkpoint', 'reference_intervention_prob'}
    if set(config) - allowed:
        raise ValueError('Unknown offline actor initialization configuration')
    missing = {'features', 'output_dir', 'validation_episodes', 'validation'} - set(config)
    if missing:
        raise ValueError(f'Missing offline actor initialization options: {sorted(missing)}')
    root = Path(config['output_dir'])
    settings = {'max_steps': 1000, 'per_device_train_batch_size': 64, 'learning_rate': 3e-4,
                'seed': 1234, 'save_steps': 250, 'logging_steps': 25, 'use_cpu': False,
                'gradient_accumulation_steps': 1, **config.get('training', {})}
    permitted = {'max_steps', 'per_device_train_batch_size', 'learning_rate', 'seed',
                 'save_steps', 'logging_steps', 'use_cpu', 'gradient_accumulation_steps'}
    if set(settings) != permitted:
        raise ValueError('Unknown offline Trainer option')
    if any(type(settings[k]) is not int or settings[k] < 1 for k in ('max_steps', 'per_device_train_batch_size', 'save_steps',
                                          'logging_steps', 'gradient_accumulation_steps')):
        raise ValueError('Offline training budgets must be positive integers')
    if type(settings['seed']) is not int or not 0 <= settings['seed'] < 2**32 or type(settings['use_cpu']) is not bool:
        raise ValueError('Offline seed must be a uint32 integer and use_cpu must be a boolean')
    normalize = config.get('input_normalization', True)
    if type(normalize) is not bool:
        raise ValueError('input_normalization must be a boolean')
    if not math.isfinite(float(settings['learning_rate'])) or float(settings['learning_rate']) <= 0:
        raise ValueError('Offline learning rate must be positive and finite')
    val_ids = config['validation_episodes']
    if not isinstance(val_ids, list) or len(set(val_ids)) != len(val_ids):
        raise ValueError('validation_episodes must explicitly select distinct complete episode IDs')
    all_data = RLTFeatureDataset(config['features'])
    validation = RLTFeatureDataset(config['features'], val_ids)
    training = RLTFeatureDataset(config['features'], sorted(set(all_data.episode_ids) - set(val_ids)))
    actor_config = {**all_data.manifest['actor_config'], 'input_normalization': normalize}
    std_floor = config.get('std_floor', 0.01)
    if normalize and (not math.isfinite(float(std_floor)) or float(std_floor) <= 0 or len(training) < 2):
        raise ValueError('Input normalization requires a positive finite std_floor and at least two training samples')
    if not dry_run:
        from transformers import set_seed
        set_seed(settings['seed'])
    with torch.random.fork_rng(devices=[], enabled=dry_run), torch.device('cpu'):
        actor = RLTActor(**actor_config)
    if all_data.manifest['reference_horizon'] < actor.chunk_size:
        raise ValueError('Reference chunk is shorter than the actor horizon')
    thresholds = validate_holdout_thresholds(config['validation'], anchored=actor.encoding.uses_proprio_anchor)
    model = RLTImitationModel(actor, config.get('loss_weights', {}),
        reference_intervention_prob=config.get('reference_intervention_prob', 0.0))
    contract = {'cache': all_data.manifest['digest'], 'actor': actor_config,
                'train_episodes': training.episode_ids, 'validation_episodes': validation.episode_ids,
                'loss_weights': model.weights, 'std_floor': std_floor,
                'trainer': {k: v for k, v in settings.items() if k not in ('max_steps', 'logging_steps', 'save_steps')}}
    if model.reference_intervention_prob:
        contract['reference_intervention_prob'] = model.reference_intervention_prob
    resume = config.get('resume_from_checkpoint')
    if dry_run:
        from accelerate.utils import get_cpu_distributed_information

        if torch.distributed.is_available() and torch.distributed.is_initialized():
            contract['world_size'] = torch.distributed.get_world_size()
        else:
            contract['world_size'] = get_cpu_distributed_information().world_size
        resume_step = _validate_imitation_output(root, resume, contract)
        for index in range(len(all_data)):
            all_data[index]
        return {'dry_run': True, 'features': str(all_data.root), 'output_dir': str(root),
                'train_samples': len(training), 'validation_samples': len(validation),
                'training_contract': contract, 'training': settings, 'validation': thresholds,
                'resume_from_checkpoint': resume, 'resume_step': resume_step}

    from transformers import TrainingArguments
    from enactive.training.sft.vla_trainer import VLACoTrainer
    from enactive.training.sft.runtime_config import TrainerRuntimeConfig

    if actor.input_normalization:
        # Statistics need only input vectors, not all reference action chunks.
        rows = {key: [] for key in ('z_rl', 'proprio')}
        for index in range(len(training)):
            obs = training[index]['obs']
            for key in rows:
                rows[key].append(obs[key])
        obs = {key: torch.stack(values) for key, values in rows.items()}
        actor.fit_input_statistics(obs, std_floor=float(std_floor))
    # All ranks see the same immutable cache and contract; only rank zero writes.
    args = TrainingArguments(output_dir=str(root), report_to=[], remove_unused_columns=False,
        save_strategy='steps', save_safetensors=True, disable_tqdm=True,
        max_grad_norm=10.0, lr_scheduler_type='constant', **settings)
    trainer = VLACoTrainer(model=model, args=args, train_dataset=training,
        data_collator=collate_features, trainer_runtime_config=TrainerRuntimeConfig(
            compute_precision='fp32', parameter_precision='fp32', optimizer_precision='fp32',
            reduction_precision='fp32', export_precision='fp32'))
    contract['world_size'] = trainer.args.world_size
    trainer.add_callback(ActorImitationCheckpointCallback(contract, trainer.trainer_runtime_config))
    admission_error = [None]
    if trainer.is_world_process_zero():
        try:
            _validate_imitation_output(root, resume, contract)
            root.mkdir(parents=True, exist_ok=True)
            (root / 'imitation_contract.json').write_text(json.dumps(contract, indent=2))
        except Exception as error:
            # Forward admission failures to every rank before its first barrier.
            admission_error[0] = str(error)
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.broadcast_object_list(admission_error, src=0)
    if admission_error[0] is not None:
        raise ValueError(admission_error[0])
    trainer.accelerator.wait_for_everyone()
    trainer.train(resume_from_checkpoint=resume or None)
    # The shared Trainer owns saves, optimizer, RNG and distributed gathering.
    state = trainer.accelerator.get_state_dict(trainer.model)
    result = {'output_dir': str(root), 'steps': trainer.state.global_step}
    publication = [None, result]
    if trainer.is_world_process_zero():
        try:
            actor = RLTActor(**actor_config)
            actor.load_state_dict({k.removeprefix('actor.'): v.cpu() for k, v in state.items()
                                   if k.startswith('actor.')}, strict=True)
            report = evaluate_actor(actor, validation, thresholds)
            destination = root / f'actor-init-{trainer.state.global_step:08d}'
            manifest = export_actor_initialization(actor, destination, actor_config=actor_config,
                feature=all_data.manifest['feature'], training_episodes=training.episode_ids,
                validation_episodes=validation.episode_ids, validation=report,
                cache_digest=all_data.manifest['digest'], training_data_identity=feature_selection_identity(training))
            result.update(component=str(destination), passed=report['passed'], digest=manifest['digest'])
            (root / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False))
        except Exception as error:
            publication[0] = str(error)
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.broadcast_object_list(publication, src=0)
    if publication[0] is not None:
        raise ValueError(publication[0])
    result = publication[1]
    return result


def evaluate_actor_initialization(
    directory: str | Path, features: str | Path, output: str | Path, *, dry_run: bool = False,
) -> dict:
    """Validate the saved holdout inputs and return their plan or write the scored report."""
    value = validate_actor_initialization(directory, require_validated=False)
    dataset = RLTFeatureDataset(features, value['validation_episodes'])
    if value.get('feature_cache_digest') != dataset.manifest['digest']:
        raise ValueError('Validation feature cache identity differs')
    if dataset.manifest['feature'] != value['feature']:
        raise ValueError('Validation feature identity differs')
    if dataset.episode_ids != value['validation_episodes']:
        raise ValueError('Validation episode identities differ')
    if dry_run:
        return {'dry_run': True, 'component': str(directory), 'component_digest': value['digest'],
                'features': str(dataset.root), 'feature_cache_digest': dataset.manifest['digest'],
                'validation_episodes': dataset.episode_ids, 'validation_samples': len(dataset), 'output': str(output)}

    from safetensors.torch import load_file

    actor = RLTActor(**value['actor_config'])
    actor.load_state_dict(load_file(str(Path(directory) / 'actor.safetensors')), strict=True)
    thresholds = json.loads((Path(directory) / 'validation.json').read_text())['thresholds']
    report = evaluate_actor(actor, dataset, thresholds)
    Path(output).write_text(json.dumps(report, indent=2, allow_nan=False))
    return report
