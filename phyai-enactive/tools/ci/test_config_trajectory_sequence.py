"""Sequence data and runtime ownership are independent of a concrete model core."""
import json
from pathlib import Path

import pytest
import yaml
from transformers import HfArgumentParser

from enactive.core.config.validation import validate_config_bundle, validate_data_config
from enactive.data.vla import normalize_dataset_config
from enactive.training.sft.args import ComponentExportArguments, TrainingRuntimeArguments, ModelArguments

REPO = Path(__file__).resolve().parents[2]


def data(**entry):
    return {'action_horizon': 16, 'sequence': {'mode': 'full_episode'},
            'datasets': [{'adapter': 'habitat_discrete_pose', 'path': 'datasets/example', **entry}]}


@pytest.mark.parametrize('entry,code', [
    ({'adapter': 'vqa_jsonl'}, 'data.sequence_adapter'),
    ({'adapter': 'dagger_replay'}, 'data.sequence_adapter'),
    ({'step_selection': 'stop'}, 'data.sequence_step_selection'),
    ({'step_index_path': 'selected.npz'}, 'data.sequence_step_index'),
])
def test_discontinuous_or_single_step_sources_fail_static_and_runtime_validation(entry, code):
    assert code in {issue.code for issue in validate_data_config(data(**entry), repo=REPO).errors}
    with pytest.raises(ValueError, match='trajectory sequence'):
        normalize_dataset_config(data(**entry))


@pytest.mark.parametrize('sequence', [True, {}, {'mode': 'full_episode', 'length': 3},
                                     {'length': 3, 'stride': False}, {'mode': 'other'}])
def test_invalid_sequence_schema_uses_the_shared_contract(sequence):
    config = {**data(), 'sequence': sequence}
    assert 'data.sequence' in {issue.code for issue in validate_data_config(config, repo=REPO).errors}
    with pytest.raises(ValueError):
        normalize_dataset_config(config)


@pytest.mark.parametrize('length', [None, 0, True, 2.5])
def test_runtime_segment_length_is_a_positive_integer(length):
    report = validate_config_bundle(data_config=data(), runtime_config={'runtime': {'sequence_tbptt_segment_length': length}}, repo=REPO)
    assert 'runtime.sequence_tbptt_segment_length' in {issue.code for issue in report.errors}


@pytest.mark.parametrize('weight', [-1, float('nan'), float('inf'), True])
def test_distillation_weight_is_finite_nonnegative(weight):
    report = validate_config_bundle(runtime_config={'runtime': {'policy_distillation_weight': weight}}, repo=REPO)
    assert 'runtime.policy_distillation_weight' in {issue.code for issue in report.errors}


def test_distillation_requires_explicit_teacher_and_sequence_data():
    report = validate_config_bundle(runtime_config={'runtime': {'policy_distillation_weight': 1.}}, repo=REPO)
    assert {'runtime.policy_teacher', 'runtime.policy_distillation_sequence'} <= {issue.code for issue in report.errors}


def test_cli_arguments_use_current_names_without_compatibility_aliases():
    model, runtime = HfArgumentParser((ModelArguments, TrainingRuntimeArguments)).parse_args_into_dataclasses([
        '--generator_memory', '{"type":"ttt","num_register_tokens":8}',
        '--sequence_tbptt_segment_length', '16', '--policy_teacher_checkpoint', 'teacher-policy',
        '--policy_teacher_prompt_path', 'teacher-prompt.py', '--policy_distillation_weight', '.5',
    ])
    assert not hasattr(model, 'source_checkpoint')
    assert json.loads(model.generator_memory)['num_register_tokens'] == 8
    assert runtime.policy_teacher_checkpoint == 'teacher-policy' and runtime.policy_distillation_weight == .5
    assert not hasattr(model, 'source_pi_checkpoint') and not hasattr(runtime, 'teacher_model_path')


def test_sequence_templates_validate_with_main_registry():
    def load(scope, name):
        return yaml.safe_load((REPO / 'scripts/configs' / scope / name).read_text())
    report = validate_config_bundle(
        model_config=load('models', 'enactive_layerwise__qwen3_vl_action_video_vit_gen_state_memory_ttt.yaml'),
        data_config=load('data', 'enactive__vln_full_episode__h16.yaml'),
        runtime_config=load('runtime', 'vla__action_flow_memory_ttt_episode.yaml'),
        repo=REPO,
    )
    assert not report.errors, report.errors


@pytest.mark.parametrize('filename,memory_type', [
    ('enactive_layerwise__qwen3_vl_action_video_vit_gen_state.yaml', 'ttt'),
    ('enactive_layerwise__qwen3_vl_action_video_vit_gen_state_memory_ttt.yaml', 'none'),
])
def test_recurrent_component_name_must_match_its_yaml(filename, memory_type):
    from enactive.core.config.naming import model_config_filename_errors
    errors = model_config_filename_errors(filename, {'model': {
        'model_type': 'layerwise', 'generator_core': 'action_flow', 'generator_memory': {'type': memory_type}, 'understander_backend': 'qwen3_vl',
        'visual_memory_type': 'video_vit', 'state_input_mode': 'gen',
    }})
    assert 'generator-memory slot mismatches YAML' in errors


def test_memory_preset_yaml_parser_reaches_shared_initialization_contract():
    from types import SimpleNamespace
    import torch
    from enactive.training.sft.cli_config import load_cli_args_from_yaml
    from enactive.modeling.models.layerwise.model import LayerwiseModel
    from enactive.modeling.components.generator_memory.config import normalize_generator_memory_config

    preset = REPO / 'scripts/configs/models/enactive_layerwise__qwen3_vl_action_video_vit_gen_state_memory_ttt.yaml'
    model, = HfArgumentParser(ModelArguments).parse_args_into_dataclasses(load_cli_args_from_yaml(str(preset)))
    memory = normalize_generator_memory_config(model.generator_memory)
    component = ComponentExportArguments(source_checkpoint="source-policy")
    export_args = SimpleNamespace(**vars(model), **vars(component))
    export, validation = LayerwiseModel.prepare_init_export_contract(
        export_args, SimpleNamespace(prompt_path='scripts/configs/prompts/cot_current4view_only.py'),
        action_horizon=16, action_dim=32, torch_dtype=torch.bfloat16,
    )
    assert export['generator_core'] == 'action_flow'
    assert export['source_checkpoint'] == component.source_checkpoint
    assert export['generator_memory'] == memory and memory['type'] == 'ttt'
    assert export['generator_attention_layout'] == 'full'
    assert export['visual_memory'] == json.loads(model.visual_memory)
    assert validation['expected_config_values']['generator_memory'] == memory
