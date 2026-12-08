"""Legacy combined MLP selectors migrate only to explicit two-part operators."""

from __future__ import annotations

import json

import pytest

from enactive.core.checkpoint.policy_loader import validate_loadable_policy_checkpoint
from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
from enactive.modeling.ops.arithmetic_spec import (
    GELU_ERF_TORCH,
    GELU_FLAX_TANH_EAGER,
    GELU_TANH_TORCH,
    GLU_PRODUCT_COMPILE,
    GLU_PRODUCT_EAGER,
)
from tools.checkpoint.migrate_artifact_schema import _migrate_config, migrate_checkpoint
from tools.ci.test_policy_loader_contract import _write_policy


MLP_CASES = [
    ("eager_tanh", GELU_FLAX_TANH_EAGER, GLU_PRODUCT_EAGER),
    ("reference_bf16_tanh", GELU_FLAX_TANH_EAGER, GLU_PRODUCT_EAGER),
    ("torch_tanh", GELU_TANH_TORCH, GLU_PRODUCT_EAGER),
    ("fused_tanh", GELU_TANH_TORCH, GLU_PRODUCT_EAGER),
    ("torch_erf", GELU_ERF_TORCH, GLU_PRODUCT_EAGER),
    ("fused_erf", GELU_ERF_TORCH, GLU_PRODUCT_EAGER),
    ("compiled_erf_glu", GELU_ERF_TORCH, GLU_PRODUCT_COMPILE),
    ("fused_erf_glu", GELU_ERF_TORCH, GLU_PRODUCT_COMPILE),
]


def _legacy_payload(legacy: str) -> dict:
    return {
        "model_type": "layerwise",
        "generator_core": "action_flow",
        "understander_backend": "paligemma",
        "mlp_activation_implementation": legacy,
        "vlm_config": {
            "vision_attention_contract_version": 1,
            "attn_implementation": {
                "text_config": "eager",
                "vision_config": "eager_input_dtype",
            },
        },
    }


def _write_config(source, payload) -> bytes:
    source.mkdir()
    path = source / "config.json"
    path.write_text(json.dumps(payload))
    return path.read_bytes()


@pytest.mark.parametrize("legacy,gelu,glu", MLP_CASES)
def test_combined_mlp_selector_migrates_to_two_part_operators(tmp_path, legacy, gelu, glu):
    source = tmp_path / "source"
    before = _write_config(source, _legacy_payload(legacy))

    migrated = _migrate_config(
        source,
        model_family="layerwise",
        split_operator_selection=True,
    )

    assert migrated["operators"]["gelu"] == gelu.to_dict()
    assert migrated["operators"]["glu"] == glu.to_dict()
    assert "mlp_activation_implementation" not in migrated
    assert "mlp_operator_contract_version" not in migrated
    assert not {"gelu_implementation", "glu_implementation"}.intersection(migrated)
    assert (source / "config.json").read_bytes() == before


@pytest.mark.parametrize("legacy", [case[0] for case in MLP_CASES])
def test_runtime_rejects_combined_mlp_selector(legacy):
    with pytest.raises(ValueError, match="Retired"):
        ActionFlowConfig(
            model_type="layerwise",
            generator_core="action_flow",
            understander_backend="paligemma",
            mlp_activation_implementation=legacy,
        )


def test_conflicting_combined_and_explicit_mlp_choices_do_not_publish(tmp_path):
    source = tmp_path / "source"
    payload = _legacy_payload("compiled_erf_glu")
    payload["glu_implementation"] = "reference"
    _write_config(source, payload)

    with pytest.raises(ValueError, match="Conflicting legacy and split MLP"):
        _migrate_config(
            source,
            model_family="layerwise",
            split_operator_selection=True,
        )


def test_checkpoint_migration_preserves_source_and_publishes_typed_operators(tmp_path):
    source, output = tmp_path / "source", tmp_path / "migrated"
    _write_policy(source, config=_legacy_payload("compiled_erf_glu"))
    (source / "vla_metadata.json").write_text("{}")
    before = {path.name: path.read_bytes() for path in source.iterdir()}

    report = migrate_checkpoint(
        source,
        output,
        model_family="layerwise",
        external_data_config=None,
        link_large=False,
        split_operator_selection=True,
    )

    config = json.loads((output / "config.json").read_text())
    assert config["operators"]["gelu"] == GELU_ERF_TORCH.to_dict()
    assert config["operators"]["glu"] == GLU_PRODUCT_COMPILE.to_dict()
    assert report["mlp_operator_split"]["before"] == {
        "mlp_activation_implementation": "compiled_erf_glu",
    }
    assert validate_loadable_policy_checkpoint(output)["model_family"] == "layerwise"
    assert (output / "model.safetensors").read_bytes() == before["model.safetensors"]
    assert {path.name: path.read_bytes() for path in source.iterdir()} == before


@pytest.mark.parametrize("backend", [None, "qwen3_vl"])
def test_unverified_backend_operator_combinations_are_not_published(tmp_path, backend):
    source = tmp_path / "source"
    payload = _legacy_payload("compiled_erf_glu")
    payload.pop("vlm_config")
    payload.pop("understander_backend")
    if backend is not None:
        payload["understander_backend"] = backend
    _write_config(source, payload)

    with pytest.raises(ValueError, match="Cannot establish effective historical arithmetic"):
        _migrate_config(
            source,
            model_family="layerwise",
            split_operator_selection=True,
        )
