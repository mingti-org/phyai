"""Model-owned identity and validated offline RLT actor component artifacts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load as load_safetensors
from safetensors.torch import load_file, save_file

from enactive.modeling.models.common.rlt_action import validate_actor_output_activation
from enactive.modeling.models.common.rlt_actor import RLTActor, resolve_actor_hidden_dims


def digest_payload(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _actor_initialization_contract(config):
    contract = dict(config)
    contract.pop('input_normalization', None)
    contract['hidden_dims'] = resolve_actor_hidden_dims(
        hidden_dim=contract.pop('hidden_dim', None), hidden_dims=contract.get('hidden_dims'),
    )
    encoding = dict(contract['action_encoding'])
    encoding['output_activation'] = validate_actor_output_activation(encoding)
    contract['action_encoding'] = encoding
    return contract


def export_actor_initialization(actor, directory, *, actor_config, feature,
                                training_episodes, validation_episodes, validation, cache_digest=None,
                                training_data_identity=None):
    """Publish a component, never a standalone policy or full learner snapshot."""
    if not training_episodes or not validation_episodes or set(training_episodes) & set(validation_episodes):
        raise ValueError('Actor initialization requires disjoint train/validation episodes')
    if validation.get('episode_ids') != sorted(validation_episodes):
        raise ValueError('Validation report episode identities differ')
    if validate_actor_output_activation(actor_config['action_encoding']) != actor.output_activation:
        raise ValueError('Actor initialization output activation differs from its declared action encoding')
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=False)
    save_file({k: v.detach().cpu().contiguous() for k, v in actor.state_dict().items()},
              str(root / 'actor.safetensors'))
    (root / 'validation.json').write_text(json.dumps(validation, indent=2, allow_nan=False))
    manifest = {'schema': 'enactive_rlt_actor_initialization', 'version': 1,
                'actor_config': actor_config, 'feature': feature,
                'training_episodes': sorted(training_episodes),
                'validation_episodes': sorted(validation_episodes),
                'weights_sha256': file_digest(root / 'actor.safetensors'),
                'validation_sha256': file_digest(root / 'validation.json'),
                'feature_cache_digest': cache_digest}
    if training_data_identity is not None:
        manifest['training_data_identity'] = training_data_identity
    manifest['digest'] = digest_payload(manifest)
    # Completion is published last; a failed validation remains inspectable.
    (root / 'actor_init.json').write_text(json.dumps(manifest, indent=2, allow_nan=False))
    return manifest


def validate_actor_initialization(directory, *, feature=None, actor_config=None,
                                  require_validated=True):
    root = Path(directory)
    value = json.loads((root / 'actor_init.json').read_text())
    if value.get('schema') != 'enactive_rlt_actor_initialization' or value.get('version') != 1:
        raise ValueError('Not an offline RLT actor initialization component')
    payload = {k: v for k, v in value.items() if k != 'digest'}
    if digest_payload(payload) != value.get('digest'):
        raise ValueError('Actor initialization manifest digest differs')
    for filename, key in (('actor.safetensors', 'weights_sha256'), ('validation.json', 'validation_sha256')):
        if file_digest(root / filename) != value[key]:
            raise ValueError(f'Actor initialization {filename} digest differs')
    train, validation = value['training_episodes'], value['validation_episodes']
    if not train or not validation or set(train) & set(validation):
        raise ValueError('Actor initialization split is missing or overlaps')
    report = json.loads((root / 'validation.json').read_text())
    if report.get('episode_ids') != validation:
        raise ValueError('Validation report episode identities differ')
    if require_validated and (report.get('passed') is not True or
                              not report.get('checks') or not all(v is True for v in report['checks'].values())):
        raise ValueError('Offline actor has not passed episode holdout validation')
    if feature is not None and value['feature'] != feature:
        raise ValueError('Actor initialization frozen Stage1 identity differs')
    if actor_config is not None and _actor_initialization_contract(value['actor_config']) != (
        _actor_initialization_contract(actor_config)
    ):
        raise ValueError('Actor initialization action/architecture contract differs')
    # Admission is a read-only operation, including the learner's RNG stream.
    with torch.random.fork_rng(devices=[]):
        actor = RLTActor(**value['actor_config'])
    state = load_file(str(root / 'actor.safetensors'))
    if any(v.is_floating_point() and not torch.isfinite(v).all() for v in state.values()):
        raise ValueError('Actor initialization contains nonfinite tensors')
    for key, expected in actor.state_dict().items():
        if key not in state or state[key].dtype != expected.dtype or state[key].shape != expected.shape:
            raise ValueError('Actor initialization tensor structure differs from its declared contract')
        if key.startswith('encoding.') or key == 'action_std':
            if key not in state or not torch.equal(state[key], expected):
                raise ValueError('Actor initialization buffers differ from its declared contract')
    actor.load_state_dict(state, strict=True)
    if actor.input_normalization and (torch.any(actor.z_std <= 0) or torch.any(actor.proprio_std <= 0)):
        raise ValueError('Actor initialization contains invalid input statistics')
    return value


def load_actor_initialization(actor, directory):
    value = validate_actor_initialization(directory)
    if bool(value['actor_config'].get('input_normalization', False)) != actor.input_normalization:
        raise ValueError('Actor initialization normalization architecture differs')
    if validate_actor_output_activation(value['actor_config']['action_encoding']) != actor.output_activation:
        raise ValueError('Actor initialization output activation differs')
    state = load_file(str(Path(directory) / 'actor.safetensors'))
    for key, expected in actor.state_dict().items():
        if key.startswith('encoding.') or key == 'action_std':
            if key not in state or not torch.equal(state[key], expected.cpu()):
                raise ValueError('Actor initialization action buffers differ')
    actor.load_state_dict(state, strict=True)
    return value


def _read_actor_critic_contract(root):
    from enactive.modeling.components.rlt.config import (
        bind_rlt_actor_critic_inputs, normalize_rlt_actor_critic_model, normalize_rlt_policy_model,
    )

    manifest = json.loads((root / "component_manifest.json").read_text())
    if (not isinstance(manifest, dict) or manifest.get("schema") != "enactive_rlt_actor_critic_component"
            or type(manifest.get("version")) is not int or manifest["version"] not in (1, 2)):
        raise ValueError("Not a versioned RLT Actor–Critic component; legacy experiments require their recorded contract")
    payload = {key: value for key, value in manifest.items() if key != "digest"}
    if manifest.get("digest") != digest_payload(payload):
        raise ValueError("Actor–Critic component manifest digest differs")
    inputs = manifest.get("input_contract")
    if not isinstance(inputs, dict):
        raise ValueError("Actor–Critic component requires a bound input_contract")
    if manifest["version"] == 1:
        model = None
        head = normalize_rlt_actor_critic_model({"model": manifest["model"]})
    else:
        model = normalize_rlt_policy_model({"model": manifest["model"]})
        if manifest.get("trainable_component") != "rlt_head":
            raise ValueError("Actor–Critic component requires trainable_component: rlt_head")
        if model["rlt"]["embed_dim"] != inputs.get("z_dim"):
            raise ValueError("Actor–Critic input width differs from the declared Model representation")
        head = model["rlt_head"]
    with torch.device("cpu"):
        component = bind_rlt_actor_critic_inputs(head, inputs, strict_inputs=True)
    return manifest, model, component


def _restore_actor_critic_weights(root, manifest, component):
    from enactive.modeling.models.common.component_factory import build_component

    weights = (root / "model.safetensors").read_bytes()
    if hashlib.sha256(weights).hexdigest() != manifest.get("weights_sha256"):
        raise ValueError("Actor–Critic component weights digest differs")
    saved = load_safetensors(weights)
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        policy = build_component(component)
    if any(not key.startswith("policy.") for key in saved):
        raise ValueError("Actor–Critic component contains unexpected tensor names")
    state = {key.removeprefix("policy."): value for key, value in saved.items()}
    expected_state = policy.state_dict()
    if state.keys() != expected_state.keys():
        raise ValueError(f"Actor–Critic tensor names differ from the declared Model: {sorted(state.keys() ^ expected_state.keys())}")
    buffers = dict(policy.named_buffers())
    for key, expected in expected_state.items():
        actual = state[key]
        if actual.dtype != expected.dtype or actual.shape != expected.shape:
            raise ValueError(f"Actor–Critic tensors differ from the declared Model: {key}")
        if actual.is_floating_point() and not torch.isfinite(actual).all():
            raise ValueError(f"Actor–Critic component contains nonfinite tensors: {key}")
        if key in buffers and not torch.equal(actual, expected):
            raise ValueError(f"Actor–Critic buffers differ from the declared Model/input contract: {key}")
    policy.load_state_dict(state, strict=True)
    return policy.eval()


def load_actor_critic_component(directory, *, device="cpu"):
    """Restore a standalone v1 or v2 Actor–Critic component from its recorded contract."""
    root = Path(directory)
    manifest, _, component = _read_actor_critic_contract(root)
    return _restore_actor_critic_weights(root, manifest, component).to(device)


def read_actor_critic_initialization(directory, *, feature, model, head_component):
    """Admit a complete-Model warm start and return the verified CPU policy and its manifest."""
    from enactive.modeling.components.rlt.config import normalize_rlt_policy_model

    root = Path(directory)
    manifest, saved_model, component = _read_actor_critic_contract(root)
    if manifest["version"] != 2:
        raise ValueError("Online Actor–Critic initialization requires a v2 component with a complete Model")
    if (not isinstance(feature, dict) or type(feature.get("version")) is not int
            or not isinstance(feature.get("files"), dict) or not feature["files"]
            or not all(isinstance(feature.get(key), str) and feature[key] for key in
                       ("prompt_recipe_sha256", "prompt_resource_sha256", "compute_precision", "parameter_precision"))
            or type(feature.get("num_inference_steps")) is not int or feature["num_inference_steps"] < 1):
        raise ValueError("Actor–Critic initialization requires a bound Stage1 feature identity with precision and num_inference_steps")
    if digest_payload(manifest.get("feature")) != digest_payload(feature):
        raise ValueError("Actor–Critic initialization frozen Stage1 feature identity differs")
    if saved_model != normalize_rlt_policy_model({"model": model}):
        raise ValueError("Actor–Critic initialization complete Model differs")
    if not isinstance(head_component, dict) or component != head_component or digest_payload(component) != digest_payload(head_component):
        raise ValueError("Actor–Critic initialization bound head_component differs")
    return _restore_actor_critic_weights(root, manifest, component), manifest
