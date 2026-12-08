"""Explicit effective weights match the pinned native post-load dtype owner."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import types

import pytest
import torch

from tools.checkpoint.convert_rlinf_rlt import apply_weight_load_semantics, map_rlt_checkpoint


def source_fixture():
    shapes = {
        "img.stem.weight": (4, 3, 2, 2),
        "img.stem.bias": (4,),
        "img.pos_embedding": (1, 4, 4),
        "img.head.weight": (4, 4),
        "img.head.bias": (4,),
        "img.encoder.norm.weight": (4,),
        "img.encoder.norm.bias": (4,),
        "llm.embedder.embedding.weight": (10, 4),
        "llm.final_norms.0.scale": (4,),
        "llm.final_norms.1.ada_modulation.weight": (12, 4),
        "llm.final_norms.1.ada_modulation.bias": (12,),
        "rlt_module.encoder.prefix_pos_enc": (4, 4),
        "rlt_module.decoder.decoder_pos_enc": (4, 4),
        "rlt_module.encoder.layers.0.norm.weight": (4,),
    }
    for name in ("norm1", "norm2"):
        shapes[f"img.encoder.layers.0.{name}.weight"] = (4,)
        shapes[f"img.encoder.layers.0.{name}.bias"] = (4,)
    for name, out, width in (("attn.in_proj", 12, 4), ("attn.out_proj", 4, 4), ("mlp.fc1", 6, 4), ("mlp.fc2", 4, 6)):
        separator = "_" if name == "attn.in_proj" else "."
        shapes[f"img.encoder.layers.0.{name}{separator}weight"] = (out, width)
        shapes[f"img.encoder.layers.0.{name}{separator}bias"] = (out,)
    for expert in (0, 1):
        for projection in ("q_proj", "k_proj", "v_proj", "o_proj"):
            shapes[f"llm.layers.0.attn.{projection}.{expert}.weight"] = (4, 4)
        shapes[f"llm.layers.0.mlps.{expert}.w_gating"] = (2, 4, 6)
        shapes[f"llm.layers.0.mlps.{expert}.w_linear"] = (6, 4)
        for name in ("pre_attention_norms", "pre_ffw_norms"):
            if expert == 0:
                shapes[f"llm.layers.0.{name}.0.scale"] = (4,)
            else:
                shapes[f"llm.layers.0.{name}.1.ada_modulation.weight"] = (12, 4)
                shapes[f"llm.layers.0.{name}.1.ada_modulation.bias"] = (12,)
    for name in ("action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out"):
        shapes[f"{name}.weight"] = (4, 4)
        shapes[f"{name}.bias"] = (4,)
    return {
        name: torch.linspace(-0.89713, 0.91273, torch.Size(shape).numel()).reshape(shape)
        for name, shape in shapes.items()
    }


@pytest.fixture
def native_dtype_owner():
    root = os.environ.get("RLINF_REFERENCE_ROOT")
    if not root:
        pytest.skip("Set RLINF_REFERENCE_ROOT for the actual pinned original dtype owner")
    sys.path.insert(0, str(Path(root)))
    from rlinf.models.embodiment.openpi_rlinf import _apply_openpi_param_dtypes
    from rlinf.models.embodiment.openpi_rlinf.pi0 import Pi0

    return _apply_openpi_param_dtypes, Pi0.to_bfloat16_for_selected_params


def run_original_owner(source, native_dtype_owner):
    apply, method = native_dtype_owner
    model = torch.nn.Module()
    for key, value in source.items():
        node = model
        path = key.split(".")
        for part in path[:-1]:
            if not hasattr(node, part):
                node.add_module(part, torch.nn.Module())
            node = getattr(node, part)
        # Real native construction allocates FP32 parameters before load.
        node.register_parameter(path[-1], torch.nn.Parameter(torch.empty(value.shape, dtype=torch.float32)))
    model.load_state_dict(source, strict=True)
    model.to_bfloat16_for_selected_params = types.MethodType(method, model)
    apply(model, torch.bfloat16)
    return model.state_dict()


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("selective_source", [False, True])
def test_effective_values_match_actual_native_owner_for_every_mapped_category(
    native_dtype_owner, wrapped, selective_source
):
    raw = source_fixture()
    if selective_source:
        # Take only the storage decisions from the real owner, retaining fresh
        # FP32 island values so a second load must exercise the rounding bug.
        layout = run_original_owner(raw, native_dtype_owner)
        raw = {key: value.to(layout[key].dtype) for key, value in raw.items()}
    before = {key: value.clone() for key, value in raw.items()}
    expected = run_original_owner(raw, native_dtype_owner)
    source = {
        ("model." + key if wrapped and not key.startswith("rlt_module.") else key): value for key, value in raw.items()
    }
    effective, report = apply_weight_load_semantics(
        source,
        semantics="rlinf_selective_bf16",
        preserve_source_storage=selective_source,
    )
    for key, value in effective.items():
        native = key.removeprefix("model.")
        assert value.dtype == expected[native].dtype
        torch.testing.assert_close(value, expected[native], rtol=0, atol=0, msg=key)
        torch.testing.assert_close(raw[native], before[native], rtol=0, atol=0, msg="source was mutated")
        if not native.startswith(("llm.", "img.")):
            assert report["tensors"][key]["changed_elements"] == 0
    mapped, ledger = map_rlt_checkpoint(effective)
    expected_mapped, expected_ledger = map_rlt_checkpoint(expected)
    assert set(ledger) == set(source)
    assert len(expected_ledger) == len(source)
    for key in mapped:
        torch.testing.assert_close(mapped[key], expected_mapped[key], rtol=0, atol=0, msg=key)
    assert report["source_state_sha256"] != report["effective_state_sha256"]
    assert report["changed_tensor_count"] > 0
    assert report["dtype_changed_tensor_count"] == sum(value.dtype != expected[key].dtype for key, value in raw.items())


def test_source_default_is_identity_and_hashes_are_sensitive_to_one_value():
    source = {"img.stem.weight": torch.tensor([0.91273]), "scalar": torch.tensor(0.125)}
    effective, report = apply_weight_load_semantics(source, preserve_source_storage=True)
    assert all(effective[key] is value for key, value in source.items())
    assert report["changed_tensor_count"] == report["changed_element_count"] == 0
    assert report["source_state_sha256"] == report["effective_state_sha256"]
    changed = {**source, "img.stem.weight": source["img.stem.weight"] + 0.001}
    _, different = apply_weight_load_semantics(changed)
    assert different["source_state_sha256"] != report["source_state_sha256"]


def test_source_storage_flag_does_not_silently_change_its_contract():
    with pytest.raises(ValueError, match="preserve-source-storage conflicts"):
        apply_weight_load_semantics(source_fixture(), semantics="rlinf_selective_bf16", preserve_source_storage=True)
    with pytest.raises(ValueError, match="weight_load_semantics"):
        apply_weight_load_semantics({}, semantics="implicit")


def test_other_state_and_value_parameters_are_not_bf16_rounded(native_dtype_owner):
    source = {"img.stem.weight": torch.tensor([0.91273]), "llm.final_norms.0.scale": torch.tensor([0.91273])}
    source.update(
        {
            key: torch.tensor([0.91273])
            for key in (
                "state_proj.weight",
                "value_head.mlp.0.weight",
                "rlt_module.encoder.foo",
                "action_in_proj.weight",
                "time_mlp_in.weight",
            )
        }
    )
    expected = run_original_owner(source, native_dtype_owner)
    effective, report = apply_weight_load_semantics(
        source, semantics="rlinf_selective_bf16", preserve_source_storage=True
    )
    for key in source:
        torch.testing.assert_close(effective[key], expected[key], rtol=0, atol=0)
        if not key.startswith(("llm.", "img.")):
            assert report["tensors"][key]["source_sha256"] == report["tensors"][key]["effective_sha256"]
