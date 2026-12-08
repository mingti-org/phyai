"""Retired selectors are rejected at runtime and translated only offline."""

from __future__ import annotations

from copy import deepcopy
import json

import pytest

from enactive.modeling.models.common.operator_config import (
    OPERATOR_FIELD_RENAMES,
    reject_retired_operator_fields,
)
from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
from enactive.modeling.ops.arithmetic_spec import (
    GATED_RESIDUAL_COMPILE,
    GELU_ERF_TORCH,
    GLU_PRODUCT_COMPILE,
    PIXEL_NORM_FP32_DIVIDE_EAGER,
    RMS_NORM_FP32_EAGER,
    ROTARY_FP32_COMPILE_STATIC,
    TEXT_SCALING_SCALAR_MULTIPLY_EAGER,
    VISION_SCALING_SCALAR_MULTIPLY_EAGER,
)
from enactive.modeling.ops.attention_spec import (
    ATTENTION_QK_SOFTMAX_FP32_EAGER,
    ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2,
    VISION_ATTENTION_PACKED_QKV,
)
from tools.checkpoint.migrate_artifact_schema import (
    _migrate_config,
    _rename_operator_fields,
    _rename_operator_values,
)


LEGACY_PAYLOAD = {
    "model_type": "layerwise",
    "generator_core": "action_flow",
    "understander_backend": "paligemma",
    "mot_attention_implementation": "grouped_fp32",
    "prefix_attention_implementation": "flash_attn2",
    "mlp_activation_implementation": "fused_erf_glu",
    "rotary_embedding_implementation": "fused_static",
    "gated_residual_implementation": "fused",
    "rms_norm_implementation": "shared_fp32",
    "pixel_normalization_implementation": "fp32_divide",
    "vision_qkv_projection": "packed",
    "vision_attention_scaling_implementation": "scalar_multiply",
    "text_embedding_scaling_implementation": "scalar_multiply",
    "vlm_config": {
        "vision_attention_contract_version": 1,
        "attn_implementation": {
            "text_config": "eager",
            "vision_config": "native_mha",
        },
    },
}


def _write_config(source, payload) -> bytes:
    source.mkdir()
    path = source / "config.json"
    path.write_text(json.dumps(payload))
    return path.read_bytes()


def test_offline_migration_translates_legacy_fields_to_two_part_operators(tmp_path):
    source = tmp_path / "source"
    before = _write_config(source, deepcopy(LEGACY_PAYLOAD))

    migrated = _migrate_config(
        source,
        model_family="layerwise",
        split_operator_selection=True,
    )

    assert migrated["operators"]["mot_attention"] == ATTENTION_QK_SOFTMAX_FP32_EAGER.to_dict()
    assert (
        migrated["operators"]["prefix_attention"]
        == ATTENTION_SCALED_DOT_PRODUCT_FLASH_ATTENTION_2.to_dict()
    )
    assert migrated["operators"]["vision_attention"] == VISION_ATTENTION_PACKED_QKV.to_dict()
    assert migrated["operators"]["gelu"] == GELU_ERF_TORCH.to_dict()
    assert migrated["operators"]["glu"] == GLU_PRODUCT_COMPILE.to_dict()
    assert migrated["operators"]["rotary_embedding"] == ROTARY_FP32_COMPILE_STATIC.to_dict()
    assert migrated["operators"]["gated_residual"] == GATED_RESIDUAL_COMPILE.to_dict()
    assert migrated["operators"]["rms_norm"] == RMS_NORM_FP32_EAGER.to_dict()
    assert migrated["operators"]["pixel_normalization"] == PIXEL_NORM_FP32_DIVIDE_EAGER.to_dict()
    assert migrated["operators"]["vision_attention_scaling"] == VISION_SCALING_SCALAR_MULTIPLY_EAGER.to_dict()
    assert migrated["operators"]["text_embedding_scaling"] == TEXT_SCALING_SCALAR_MULTIPLY_EAGER.to_dict()
    assert migrated["vlm_config"]["attn_implementation"] == {"text_config": "eager"}
    assert not {
        "mot_attention_implementation",
        "prefix_attention_implementation",
        "mlp_activation_implementation",
        "rotary_embedding_implementation",
        "gated_residual_implementation",
        "rms_norm_implementation",
        "pixel_normalization_implementation",
        "vision_attention_scaling_implementation",
        "text_embedding_scaling_implementation",
    }.intersection(migrated)
    assert (source / "config.json").read_bytes() == before


@pytest.mark.parametrize(
    "field,value",
    [
        ("mot_attention_implementation", "grouped_fp32"),
        ("mlp_activation_implementation", "fused_erf_glu"),
        ("rms_norm_implementation", "reference"),
        ("vision_attention_scaling_implementation", "scalar_multiply"),
    ],
)
def test_runtime_rejects_retired_selectors(field, value):
    with pytest.raises(ValueError, match="Retired|selection"):
        ActionFlowConfig(
            model_type="layerwise",
            generator_core="action_flow",
            understander_backend="paligemma",
            **{field: value},
        )


def test_field_rename_is_atomic_on_conflict():
    payload = {"vision_qkv_projection": "packed", "vision_qkv_layout": "separate"}
    before = deepcopy(payload)

    with pytest.raises(ValueError, match="Conflicting operator field names"):
        _rename_operator_fields(payload)

    assert payload == before


def test_value_rename_does_not_rewrite_mis_scoped_strings():
    payload = {
        "dit_config": {
            "generator_cfg": {
                "mot_attention_implementation": "flash_attn2",
                "rotary_embedding_implementation": "fused",
            },
        },
    }
    before = deepcopy(payload)

    with pytest.raises(ValueError, match="misplaced operator value"):
        _rename_operator_values(payload)

    assert payload == before


def test_visual_value_requires_its_contract_version(tmp_path):
    source = tmp_path / "source"
    payload = deepcopy(LEGACY_PAYLOAD)
    payload["vlm_config"].pop("vision_attention_contract_version")
    _write_config(source, payload)

    with pytest.raises(ValueError, match="vision_attention_contract_version"):
        _migrate_config(
            source,
            model_family="layerwise",
            split_operator_selection=True,
        )


@pytest.mark.parametrize("old,new", OPERATOR_FIELD_RENAMES.items())
def test_retired_field_rejection_names_the_migration_replacement(old, new):
    with pytest.raises(ValueError, match=old) as exc_info:
        reject_retired_operator_fields({old: "packed"})

    assert new in str(exc_info.value)
