"""Canonical operator names reach model loading through the public YAML parser."""

from collections.abc import Mapping
import json
from pathlib import Path

import pytest
import yaml
from transformers import HfArgumentParser

from cli.commands.config import _summarize_yaml
from cli.core.presets import PresetResolver
from enactive.core.config.composition import model_composition_errors
from enactive.core.config.naming import model_config_filename_errors
from enactive.modeling.models.common.operator_config import OPERATOR_FIELD_RENAMES
from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
from enactive.modeling.models.layerwise.model import LayerwiseModel
from enactive.training.sft.args import ModelArguments
from enactive.modeling.ops import config as operator_config
from enactive.modeling.ops.config import normalize_operators, operators_to_dicts
from enactive.modeling.ops.arithmetic_spec import (
    TEXT_SCALING_SCALAR_MULTIPLY_EAGER,
    VISION_SCALING_SCALAR_MULTIPLY_EAGER,
)
from enactive.training.sft.cli_config import load_cli_args_from_yaml


REPO = Path(__file__).resolve().parents[2]
RETIRED_OPERATOR_IDENTITIES = frozenset(
    {"grouped_fp32", "native_mha", "torch_erf", "eager_tanh", "reference"}
)


def test_yaml_operator_names_reach_loading_and_serialization(tmp_path):
    source = tmp_path / "source"
    ActionFlowConfig(understander_backend="paligemma").save_pretrained(source)
    selected = operators_to_dicts(
        {
            "vision_attention_scaling": VISION_SCALING_SCALAR_MULTIPLY_EAGER,
            "text_embedding_scaling": TEXT_SCALING_SCALAR_MULTIPLY_EAGER,
        }
    )
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump({"model": {

        "model_type": "layerwise",
        "generator_core": "action_flow",
        "understander_backend": "paligemma",
        "vision_qkv_layout": "packed",
        "operators": selected,
    }}))
    parser = HfArgumentParser(ModelArguments)
    (args,) = parser.parse_args_into_dataclasses(load_cli_args_from_yaml(str(path)))
    config = LayerwiseModel.prepare_training_load_config(str(source), args)
    config.save_pretrained(tmp_path / "result")
    restored = ActionFlowConfig.from_pretrained(tmp_path / "result")
    summary = _summarize_yaml("models", path)
    for name, value in selected.items():
        assert restored.operator(name).to_dict() == value
    assert summary["operators"] == selected
    assert summary["vision_qkv_layout"] == "packed"
    persisted = json.loads((tmp_path / "result" / "config.json").read_text())
    assert not set(OPERATOR_FIELD_RENAMES).intersection(persisted)
    assert "vision_attention_scaling_implementation" not in persisted
    assert persisted["operators"]["vision_attention_scaling"] == summary["operators"]["vision_attention_scaling"]
    assert not set(OPERATOR_FIELD_RENAMES).intersection(summary)


@pytest.mark.parametrize("old", OPERATOR_FIELD_RENAMES)
@pytest.mark.parametrize("nested", [False, True])
def test_retired_names_are_rejected_before_yaml_cli_flattening(tmp_path, old, nested):
    # Even a null legacy value must not be discarded by the CLI and defaulted.
    model = {"model_type": "layerwise", "generator_core": "action_flow", old: None}
    payload = {"model": model} if nested else model
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(payload))
    with pytest.raises(ValueError, match=old):
        load_cli_args_from_yaml(str(path))
    assert any(old in error for error in model_composition_errors(payload))


@pytest.mark.parametrize(
    "path",
    sorted((REPO / "scripts" / "configs" / "models").glob("*.yaml")),
    ids=lambda path: path.name,
)
def test_repository_model_filenames_and_two_part_operator_settings(path):
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    model = payload.get("model", payload)
    assert isinstance(model, Mapping)

    assert not any(identity in path.stem for identity in RETIRED_OPERATOR_IDENTITIES)
    assert model_config_filename_errors(path, payload) == ()

    operators = model.get("operators")
    if operators is None:
        return
    assert isinstance(operators, Mapping)
    normalized = normalize_operators(operators)
    for name, selection in normalized.items():
        assert isinstance(operators[name], Mapping)
        assert set(operators[name]) == {"numerics", "backend"}
        assert selection.numerics and selection.backend


def test_model_presets_exist_and_use_canonical_names():
    resolver = PresetResolver(REPO)
    entries = resolver.load("models")["entries"]
    aliases = resolver.load("models")["aliases"]
    assert entries
    for name in (*entries, *aliases):
        assert not any(identity in str(name) for identity in RETIRED_OPERATOR_IDENTITIES)
    resolved = resolver.list("models")
    assert len(resolved) == len(entries)
    for ref in resolved:
        assert ref.path.is_file()
        assert ref.path.parent == (REPO / "scripts" / "configs" / "models").resolve()


def test_retired_runtime_selector_helpers_are_not_exposed():
    assert not hasattr(operator_config, "operator_selections_from_fields")
    assert not hasattr(operator_config, "resolve_operator_fields")
