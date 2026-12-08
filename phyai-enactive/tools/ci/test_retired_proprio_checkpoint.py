"""Retired history-state configs fail before weight loading, even with a manifest."""
import json

import pytest

from enactive.core.checkpoint.policy_loader import validate_loadable_policy_checkpoint
from enactive.core.config.visual_memory import normalize_visual_memory_config
from tools.ci.test_policy_loader_contract import _write_policy


@pytest.mark.parametrize('enabled', [False, True])
@pytest.mark.parametrize('manifest', [False, True])
def test_retired_history_flag_rejected_by_policy_loader(tmp_path, enabled, manifest):
    root = tmp_path / 'policy'
    _write_policy(root)
    if manifest:
        (root / 'vla_metadata.json').write_text('{}')
        (root / 'checkpoint_manifest.json').write_text(json.dumps({
            'schema': 'checkpoint_manifest', 'version': 1, 'model_family': 'tiny',
            'metadata_file': 'vla_metadata.json', 'runtime': {'artifact_stage': 'initialization'},
        }))
    path = root / 'config.json'
    config = json.loads(path.read_text())
    config['visual_memory'] = {'type': 'video_vit', 'history': {'num_frames': 2, 'include_proprio': enabled}}
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match='include_proprio'):
        validate_loadable_policy_checkpoint(root)


def test_history_config_has_no_proprio_default():
    config = normalize_visual_memory_config({'type': 'video_vit', 'history': {'num_frames': 2}})
    assert 'include_proprio' not in config['history']


@pytest.mark.parametrize('model_ready', [False, True])
def test_collators_reject_retired_payload_before_processing(model_ready):
    from enactive.training.sft.collator_model_ready import collate_model_ready_features
    from enactive.training.sft.vla_collator import VLACoTrainDataCollator

    features = [{'visual_memory_states': [[0.0, 1.0]]}]
    with pytest.raises(ValueError, match='Historical proprioception'):
        if model_ready:
            collate_model_ready_features(features, target_dtype=None)
        else:
            # Rejection must happen before deferred/device-specific processing.
            collator = object.__new__(VLACoTrainDataCollator)
            collator(features)
