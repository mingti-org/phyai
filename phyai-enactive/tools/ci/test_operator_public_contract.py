"""Explicit model operator choices retain their owner across public surfaces."""

import json
import subprocess
import sys
from textwrap import dedent

import pytest
import yaml

from cli.commands.ckpt import _checkpoint_summary
from cli.commands.config import _summarize_yaml
from enactive.core.config.composition import model_composition_errors
from enactive.core.config.validation import validate_config_bundle
from enactive.modeling.models.common.flow_matching_config import FlowmatchingGeneratorConfig
from enactive.modeling.models.common.layout_config import normalize_training_attention_execution
from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
from enactive.modeling.models.layerwise.video_action_flow.config import VideoActionFlowConfig
from enactive.modeling.models.layerwise.video_action_flow.model import VideoActionFlowCore
from enactive.training.sft.args import ModelArguments
from enactive.modeling.ops.config import operators_to_dicts
from enactive.modeling.ops.arithmetic_spec import RMS_NORM_FP32_EAGER, RMS_NORM_PROVIDER_INHERIT
from enactive.modeling.ops.attention_spec import ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2
from tools.ci.test_video_action_state import video_model  # noqa: F401


def _operators(**values):
    return operators_to_dicts(values)


def test_operator_metadata_can_be_inspected_without_model_runtime():
    script = dedent("""
        import sys
        assert 'enactive.modeling.models' not in sys.modules
        from enactive.modeling.models.common.model_catalog import model_operator_spec
        from enactive.modeling.models.common.operator_config import validate_saved_operator_config
        from enactive.modeling.ops.config import operators_to_dicts
        for core in ('action_flow', 'video_action_flow'):
            spec = model_operator_spec('layerwise', core)
            operators = spec.default_selections()
            assert operators == operators_to_dicts(spec.default_operators())
            validate_saved_operator_config(dict(model_type='layerwise', generator_core=core, operators=operators))
        assert 'torch' not in sys.modules
    """)
    subprocess.run([sys.executable, '-c', script], check=True)


def _model(**fields):
    return {
        "model": {
            "model_type": "layerwise",
            "generator_core": "action_flow",

            "understander_backend": "paligemma",
            "visual_memory": {"type": "native"},
            "state_input_mode": "und",
            **fields,
        }
    }


@pytest.mark.parametrize("selection", [RMS_NORM_PROVIDER_INHERIT, RMS_NORM_FP32_EAGER])
def test_rms_norm_selection_survives_checkpoint_and_public_inspection(tmp_path, selection):
    config = ActionFlowConfig(
        understander_backend="paligemma",
        rlt={"input_dim": 2048},
        operators={"rms_norm": selection},
    )
    config.save_pretrained(tmp_path)
    restored = ActionFlowConfig.from_pretrained(tmp_path)
    assert restored.operator("rms_norm") == selection
    operators = _operators(rms_norm=selection)
    assert _checkpoint_summary(tmp_path)["operators"]["rms_norm"] == operators["rms_norm"]
    payload = _model(operators=operators)
    report = validate_config_bundle(model_config=payload)
    assert not report.errors, report.errors
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(payload))
    assert _summarize_yaml("models", path)["operators"] == operators


def test_rms_norm_omitted_argument_retains_explicit_checkpoint_selection(tmp_path):
    assert ModelArguments().operators is None
    ActionFlowConfig(rlt={"input_dim": 2048}).save_pretrained(tmp_path)
    path = tmp_path / "config.json"
    payload = json.loads(path.read_text())
    payload["operators"].pop("rms_norm")
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="Missing saved model.operators entries.*rms_norm"):
        ActionFlowConfig.from_pretrained(tmp_path)


@pytest.mark.parametrize("implementation", ["auto", "bf16", "fp32"])
def test_rms_norm_rejects_implicit_and_precision_labels(implementation):
    report = validate_config_bundle(model_config=_model(
        operators={"rms_norm": {"numerics": implementation, "backend": "torch_eager"}},
    ))
    assert any("Unsupported operators.rms_norm pair" in issue.message for issue in report.errors)


@pytest.mark.parametrize("scope", ["runtime", "data"])
def test_rms_norm_cannot_be_moved_to_precision_or_dataset_scope(scope):
    kwargs = {"model_config": _model()}
    kwargs[f"{scope}_config"] = {scope: {"operators": _operators(rms_norm=RMS_NORM_FP32_EAGER)}}
    report = validate_config_bundle(**kwargs)
    assert any(
        "operators" in issue.location or "operators" in issue.message
        for issue in report.errors
    )


@pytest.mark.parametrize("backend", ["qwen3_vl", "qwen3_5", "paligemma2", "gemma3"])
def test_shared_rms_norm_rejects_unsupported_backend_without_changing_reference(backend):
    payload = _model(
        understander_backend=backend,
        operators=_operators(rms_norm=RMS_NORM_FP32_EAGER),
    )
    assert any("operators.rms_norm" in error for error in model_composition_errors(payload))
    payload["model"]["operators"] = _operators(rms_norm=RMS_NORM_PROVIDER_INHERIT)
    assert not model_composition_errors(payload)


@pytest.mark.parametrize("execution", ["split", "joint", "joint_rotary"])
def test_training_attention_selection_survives_checkpoint_and_inspection(tmp_path, execution):
    config = ActionFlowConfig(
        training_attention_execution=execution,
        rlt={"input_dim": 2048},
    )
    config.save_pretrained(tmp_path)
    restored = ActionFlowConfig.from_pretrained(tmp_path)
    expected = normalize_training_attention_execution(execution)
    assert restored.training_attention_execution == expected
    assert restored.dit_config["generator_cfg"]["training_attention_execution"] == expected
    assert _checkpoint_summary(tmp_path)["training_attention_execution"] == expected
    payload = _model(training_attention_execution=execution, adarms_layout="split_per_norm")
    report = validate_config_bundle(model_config=payload)
    assert not report.errors, report.errors
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(payload))
    assert _summarize_yaml("models", path)["training_attention_execution"] == execution


@pytest.mark.parametrize(
    "top,nested",
    [
        ("joint_rotary", "joint"),
        ("joint", " JOINT_ROTARY "),
        ("joint_rotary", "joint_rotary"),
        (None, "joint_rotary"),
    ],
)
def test_legacy_rotary_alias_loads_and_rewrites_canonical_checkpoint(tmp_path, top, nested):
    assert normalize_training_attention_execution(" JOINT_ROTARY ") == "joint"
    assert normalize_training_attention_execution(None, default="joint_rotary") == "joint"
    # Write old serialized values directly, rather than letting the new writer normalize them.
    ActionFlowConfig(rlt={"input_dim": 2048}).save_pretrained(tmp_path)
    path = tmp_path / "config.json"
    payload = json.loads(path.read_text())
    payload["training_attention_execution"] = top
    payload.setdefault("dit_config", {}).setdefault("generator_cfg", {})["training_attention_execution"] = nested
    path.write_text(json.dumps(payload))
    config = ActionFlowConfig.from_pretrained(tmp_path)
    assert config.apply_training_attention_override(None) == "joint"
    assert config.dit_config["generator_cfg"]["training_attention_execution"] == "joint"
    config.save_pretrained(tmp_path)
    assert "joint_rotary" not in path.read_text()
    assert ActionFlowConfig.from_pretrained(tmp_path).training_attention_execution == "joint"
    standalone = FlowmatchingGeneratorConfig(training_attention_execution="joint_rotary")
    assert FlowmatchingGeneratorConfig(**standalone.to_dict()).training_attention_execution == "joint"
    with pytest.raises(ValueError, match="Conflicting.*training_attention_execution"):
        ActionFlowConfig(
            training_attention_execution="joint_rotary",
            rlt={"input_dim": 2048},
            dit_config={
                "generator_cfg": {"training_attention_execution": "split"},
            },
        )


def test_training_attention_omitted_argument_and_checkpoint_keep_split(tmp_path):
    assert ModelArguments().training_attention_execution is None
    config = ActionFlowConfig(rlt={"input_dim": 2048})
    config.save_pretrained(tmp_path)
    path = tmp_path / "config.json"
    payload = json.loads(path.read_text())
    payload.pop("training_attention_execution")
    payload.get("dit_config", {}).get("generator_cfg", {}).pop("training_attention_execution", None)
    path.write_text(json.dumps(payload))
    assert ActionFlowConfig.from_pretrained(tmp_path).training_attention_execution == "split"
    assert _checkpoint_summary(tmp_path)["training_attention_execution"] == "split"


@pytest.mark.parametrize("field,core", [
    ("rms_norm", "video_action_flow"), ("rms_norm", None), ("training_attention_execution", None),
])
def test_unsupported_structural_fields_are_rejected(field, core):
    if field == "rms_norm":
        payload = _model(operators=_operators(rms_norm=RMS_NORM_PROVIDER_INHERIT))
    else:
        payload = _model(training_attention_execution="split")
    if core is None:
        payload["model"]["model_type"] = "understander"
        payload["model"].pop("generator_core")
    else:
        payload["model"]["generator_core"] = core
    assert any(field in error for error in model_composition_errors(payload))


def test_video_execution_round_trip_load_override_and_legacy_resume(tmp_path, video_model):  # noqa: F811
    from types import SimpleNamespace
    from enactive.training.sft.vla_trainer import VLACoTrainer

    model = _model(generator_core="video_action_flow", training_attention_execution="joint")
    assert not model_composition_errors(model)
    config = VideoActionFlowConfig(training_attention_execution="joint")
    config.save_pretrained(tmp_path)
    restored = VideoActionFlowCore.prepare_training_load_config(str(tmp_path), ModelArguments())
    assert VideoActionFlowCore._transformer_kwargs(restored)["training_attention_execution"] == "joint"
    assert _checkpoint_summary(tmp_path)["training_attention_execution"] == "joint"
    path = tmp_path / "config.json"
    saved = json.loads(path.read_text())
    saved.pop("training_attention_execution")
    path.write_text(json.dumps(saved))
    assert _checkpoint_summary(tmp_path)["training_attention_execution"] == "split"
    loaded = VideoActionFlowCore.prepare_training_load_config(
        str(tmp_path), ModelArguments(training_attention_execution="joint")
    )
    host = video_model(training_attention_execution=loaded.training_attention_execution)
    with pytest.raises(ValueError, match="shape-invariant model contract mismatch.*training_attention_execution"):
        VLACoTrainer._validate_checkpoint_shape_invariant_contract(SimpleNamespace(model=host), tmp_path)

@pytest.mark.parametrize("scope", ["runtime", "data"])
@pytest.mark.parametrize("execution", ["joint", "joint_rotary"])
def test_training_attention_cannot_be_moved_to_runtime_or_data(scope, execution):
    kwargs = {"model_config": _model()}
    kwargs[f"{scope}_config"] = {scope: {"training_attention_execution": execution}}
    report = validate_config_bundle(**kwargs)
    assert any(
        "training_attention_execution" in issue.location or "training_attention_execution" in issue.message
        for issue in report.errors
    )


@pytest.mark.parametrize(
    "conflict",
    [
        {"adarms_layout": "fused_per_layer"},
        {"operators": _operators(mot_attention=ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2)},
        {"generator_memory": {"type": "ttt"}},
    ],
)
@pytest.mark.parametrize("execution", ["joint", "joint_rotary"])
def test_joint_attention_rejects_unsupported_explicit_model_combinations(conflict, execution):
    payload = _model(training_attention_execution=execution, **conflict)
    assert any("training_attention_execution" in error for error in model_composition_errors(payload))


@pytest.mark.parametrize("execution", ["joint", "joint_rotary", " JOINT_ROTARY "])
def test_joint_attention_rejects_runtime_knowledge_insulation(execution):
    report = validate_config_bundle(
        model_config=_model(training_attention_execution=execution),
        runtime_config={"runtime": {"enable_knowledge_insulation": True}},
    )
    assert any(issue.code == "model.training_attention_execution" for issue in report.errors)


def test_training_attention_rejects_unknown_execution():
    report = validate_config_bundle(model_config=_model(training_attention_execution="auto"))
    assert any(issue.code == "model.training_attention_execution" for issue in report.errors)
