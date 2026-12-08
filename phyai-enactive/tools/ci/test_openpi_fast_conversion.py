"""Offline FAST import coverage, including real Orbax-to-policy round trips."""

from __future__ import annotations

import json
import logging

import numpy as np
import pytest
import sentencepiece as spm
import torch

from enactive.modeling.models.common.registry import load_enactive_model
from enactive.core.prompt.config import load_prompt_adapter
from enactive.training.sft.action_tokenizer_wiring import create_and_attach_action_tokenizer
from enactive.training.sft.args import TrainingRuntimeArguments
from enactive.training.sft.vla_collator import VLACoTrainDataCollator
from tools.openpi.convert_openpi_fast_to_policy import (
    convert_checkpoint,
    map_fast_params,
    normalize_source_params,
    paligemma_config_from_params,
    validate_image_processor,
)
from tools.ci.test_understander_model import _processor


def _tiny_scanned_params(vocab_size=2304):
    """The published 32-leaf layout, with two layers and small nontrivial heads."""
    shapes = {
        "img/embedding/kernel": (4, 4, 3, 16), "img/embedding/bias": (16,),
        "img/pos_embedding": (1, 4, 16), "img/head/kernel": (16, 16), "img/head/bias": (16,),
        "img/Transformer/encoder_norm/scale": (16,), "img/Transformer/encoder_norm/bias": (16,),
        "llm/embedder/input_embedding": (vocab_size, 16), "llm/final_norm/scale": (16,),
        "llm/layers/attn/q_einsum/w": (2, 2, 16, 8),
        "llm/layers/attn/kv_einsum/w": (2, 2, 1, 16, 8),
        "llm/layers/attn/attn_vec_einsum/w": (2, 2, 8, 16),
        "llm/layers/mlp/gating_einsum": (2, 2, 16, 32),
        "llm/layers/mlp/linear": (2, 32, 16),
        "llm/layers/pre_attention_norm/scale": (2, 16),
        "llm/layers/pre_ffw_norm/scale": (2, 16),
    }
    block = "img/Transformer/encoderblock/"
    for norm in ("LayerNorm_0", "LayerNorm_1"):
        for param in ("scale", "bias"):
            shapes[f"{block}{norm}/{param}"] = (2, 16)
    for dense, incoming, outgoing in (("Dense_0", 16, 32), ("Dense_1", 32, 16)):
        shapes[f"{block}MlpBlock_0/{dense}/kernel"] = (2, incoming, outgoing)
        shapes[f"{block}MlpBlock_0/{dense}/bias"] = (2, outgoing)
    for projection in ("query", "key", "value", "out"):
        key = f"{block}MultiHeadDotProductAttention_0/{projection}"
        shapes[key + "/kernel"] = (2, 2, 8, 16) if projection == "out" else (2, 16, 2, 8)
        shapes[key + "/bias"] = (2, 16) if projection == "out" else (2, 2, 8)
    rng = np.random.default_rng(31)
    return {"PaliGemma/" + key: rng.normal(0, 0.02, shape).astype(np.float32) for key, shape in shapes.items()}


def _nested(flat, *, nnx):
    root = {}
    for key, value in flat.items():
        current = root
        parts = key.split("/") + (["value"] if nnx else [])
        for part in parts[:-1]:
            current = current.setdefault(part, {})
        current[parts[-1]] = value
    return {"params": root}


def test_fast_mapping_preserves_scanned_qkv_mlp_and_tied_vocabulary():
    params = normalize_source_params(_tiny_scanned_params())
    config = paligemma_config_from_params(params)
    mapped, report = map_fast_params(params, config)
    assert report["source_leaf_count"] == 32
    assert set(report["source_to_target"]) == set(params)
    assert all(report["source_to_target"].values())
    assert report["unmapped_source_keys"] == []
    assert mapped["understander.lm_head.weight"].data_ptr() == mapped[
        "understander.model.language_model.embed_tokens.weight"
    ].data_ptr()
    q = mapped["understander.model.language_model.layers.1.self_attn.q_proj.weight"]
    for head, dimension, hidden in ((0, 0, 0), (1, 3, 7), (1, 7, 15)):
        assert q[head * 8 + dimension, hidden] == params["PaliGemma/llm/layers/attn/q_einsum/w"][1, head, hidden, dimension]
    out = mapped["understander.model.language_model.layers.0.self_attn.o_proj.weight"]
    assert out[11, 9] == params["PaliGemma/llm/layers/attn/attn_vec_einsum/w"][0, 1, 1, 11]
    gate = mapped["understander.model.language_model.layers.1.mlp.gate_proj.weight"]
    assert gate[5, 7] == params["PaliGemma/llm/layers/mlp/gating_einsum"][1, 0, 7, 5]
    vision_q = mapped["understander.model.vision_tower.vision_model.encoder.layers.1.self_attn.q_proj.weight"]
    assert vision_q[9, 3] == params[
        "PaliGemma/img/Transformer/encoderblock/MultiHeadDotProductAttention_0/query/kernel"
    ][1, 3, 1, 1]


@pytest.mark.parametrize("mutation", ["extra", "missing", "wrong_shape"])
def test_fast_mapping_rejects_incomplete_or_wrong_source(mutation):
    params = normalize_source_params(_tiny_scanned_params())
    config = paligemma_config_from_params(params)
    key = "PaliGemma/llm/final_norm/scale"
    if mutation == "extra":
        params["PaliGemma/llm/lora/unmerged"] = torch.zeros(3)
    elif mutation == "missing":
        del params[key]
    else:
        params[key] = torch.zeros(15)
    with pytest.raises(ValueError, match="Unmapped|Missing|shape mismatch"):
        map_fast_params(params, config)


@pytest.mark.parametrize("nnx", [False, True])
def test_source_normalization_accepts_released_and_nnx_parameter_trees(nnx):
    source = _tiny_scanned_params()
    actual = normalize_source_params(_nested(source, nnx=nnx))
    assert set(actual) == set(source)
    for key, value in source.items():
        np.testing.assert_array_equal(actual[key].numpy(), value)


@pytest.mark.parametrize("field,value", [
    ("image_seq_length", 9), ("size", {"height": 4, "width": 8}),
    ("image_mean", [0.0, 0.0, 0.0]), ("image_std", [1.0, 1.0, 1.0]),
    ("do_rescale", False), ("rescale_factor", 1.0), ("do_normalize", False),
])
def test_import_rejects_image_processor_contract_drift(field, value):
    processor = _processor()
    config = paligemma_config_from_params(normalize_source_params(_tiny_scanned_params()))
    validate_image_processor(processor, config)
    setattr(processor.image_processor, field, value)
    with pytest.raises(ValueError, match="[Pp]rocessor"):
        validate_image_processor(processor, config)


@pytest.fixture
def original_tokenizer(tmp_path):
    path = tmp_path / "original"
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter([*(["Action:", "|"] * 20), *(f"word{index}" for index in range(2500))]),
        model_prefix=str(path), model_type="bpe", vocab_size=2304,
        pad_id=0, eos_id=1, bos_id=2, unk_id=3, bos_piece="<bos>", eos_piece="<eos>", minloglevel=2,
    )
    return path.with_suffix(".model")


@pytest.mark.parametrize("deployable", [False, True])
def test_real_orbax_import_exports_a_loadable_understander(tmp_path, original_tokenizer, deployable):
    ocp = pytest.importorskip("orbax.checkpoint", reason="requires the checkpoint-import dependency group")
    source = tmp_path / "official"
    params = _tiny_scanned_params()
    with ocp.PyTreeCheckpointer() as writer:
        writer.save(str(source / "params"), _nested(params, nnx=deployable))
    kwargs = {}
    if deployable:
        assets = source / "assets" / "test_robot"
        assets.mkdir(parents=True)
        stats = {name: {"q01": [-1.0] * width, "q99": [1.0] * width}
                 for name, width in (("state", 5), ("actions", 3))}
        for values in stats.values():
            values["q01"][1] = values["q99"][1] = 0.0
        (assets / "norm_stats.json").write_text(json.dumps({"norm_stats": stats}))
        policy_input = tmp_path / "policy_input.json"
        policy_input.write_text(json.dumps({
            "image_view_count": 2, "image_view_order": ["base", "left_wrist"],
            "state_dim": 5, "valid_action_dim": 3, "normalization_required": True,
        }))
        kwargs = {"asset_id": "test_robot", "policy_input_json": policy_input}
    output = tmp_path / "converted"
    report = convert_checkpoint(
        openpi_checkpoint=source / "params" if deployable else source,
        output_dir=output, policy_tokenizer=original_tokenizer, action_dim=3,
        action_horizon=4, action_token_max_length=64, **kwargs,
    )
    assert report["source_leaf_count"] == 32
    assert report["unmapped_source_keys"] == report["load_missing_keys"] == report["load_unexpected_keys"] == []
    loaded = load_enactive_model(str(output), torch_dtype=torch.float32)
    normalized = normalize_source_params(params)
    mapped, _ = map_fast_params(normalized, paligemma_config_from_params(normalized))
    assert set(loaded.state_dict()) == set(mapped)
    for key, value in loaded.state_dict().items():
        torch.testing.assert_close(value, mapped[key], rtol=0, atol=0)
    assert not hasattr(loaded, "generator")
    assert loaded.understander.get_input_embeddings().weight.shape[0] == 2304
    assert loaded.config.max_token_len == 250
    assert loaded.config.action_token_layout["code_token_ids"] == [2304 - 1 - 128 - code for code in range(2048)]
    assert loaded.get_action_tokenizer()._get_config_dict()["bpe_asset"] == "pi_native"
    assert loaded.get_action_tokenizer()._get_config_dict()["clip_input"] is False
    manifest = json.loads((output / "checkpoint_manifest.json").read_text())
    assert manifest["model_family"] == "understander"
    assert manifest["runtime"]["artifact_stage"] == ("converted_policy" if deployable else "initialization")
    manifest_before = (output / "checkpoint_manifest.json").read_bytes()
    with pytest.raises(FileExistsError, match="non-empty conversion output"):
        convert_checkpoint(
            openpi_checkpoint=source, output_dir=output, policy_tokenizer=original_tokenizer,
            action_dim=3, action_horizon=4, **kwargs,
        )
    assert (output / "checkpoint_manifest.json").read_bytes() == manifest_before
    if deployable:
        assert loaded.config.policy_input["state_dim"] == 5
        assert loaded.config.policy_input["valid_action_dim"] == 3
        assert loaded.config.policy_input["image_resize_mode"] == "pad"
        assert loaded.config.policy_input["image_resize_hw"] == [8, 8]
        assert (output / "normalization.json").is_file()
        saved_stats = json.loads((output / "normalization.json").read_text())
        assert saved_stats["state"]["valid_dim"] == 5
        assert saved_stats["actions"]["valid_dim"] == 3
        bad_stats = tmp_path / "bad_stats.json"
        bad_stats.write_text(json.dumps({**stats, "state": {**stats["state"], "valid_dim": 4}}))
        with pytest.raises(ValueError, match="valid_dim.*conflicts"):
            convert_checkpoint(
                openpi_checkpoint=source, output_dir=tmp_path / "bad-norm", policy_tokenizer=original_tokenizer,
                action_dim=3, action_horizon=4, normalization_json=bad_stats, policy_input_json=policy_input,
            )
        padded_input = tmp_path / "padded_state.json"
        padded_input.write_text(json.dumps({**json.loads(policy_input.read_text()), "model_state_dim": 8}))
        with pytest.raises(ValueError, match="do not pad state"):
            convert_checkpoint(
                openpi_checkpoint=source, output_dir=tmp_path / "bad-state", policy_tokenizer=original_tokenizer,
                action_dim=3, action_horizon=4, asset_id="test_robot", policy_input_json=padded_input,
            )
        # Resume the shared vocabulary and collator path without creating new
        # action tokens: the imported policy predicts its original vocabulary.
        processor = loaded.understander_processor
        vocabulary_before = dict(processor.tokenizer.get_vocab())
        create_and_attach_action_tokenizer(
            model=loaded, processor=processor,
            runtime_args=TrainingRuntimeArguments(
                fast_tokenizer_type="pi_fast",
                fast_bpe_dir="enactive/modeling/components/fast_tokenizer/bpe_assets_pi_native",
            ),
            action_dim=3, action_horizon=4, is_main_process=False,
            logger=logging.getLogger(__name__), log_label="understander",
        )
        assert processor.tokenizer.get_vocab() == vocabulary_before
        assert loaded.understander.get_input_embeddings().weight.shape[0] == 2304
        assert loaded.get_action_tokenizer()._get_config_dict()["clip_input"] is False
        feature_adapter = loaded.build_training_feature_adapter(
            sample_contract="libero_joint_physical_v1",
            norm_stats={"state": saved_stats["state"], "action": saved_stats["actions"]},
        )
        prompt_path = str(output / loaded.config.prompt_path)
        collator = VLACoTrainDataCollator(
            processor, target_dtype=torch.float32, include_goal_text_labels=False,
            prompt_path=prompt_path,
            context_mix=load_prompt_adapter(prompt_path).select_context_mix("none=1.0"),
            state_input_mode="und", understander_state_prompt_dims=5,
            training_feature_adapter=feature_adapter, consume_generator_images=False,
        )
        action_values = np.linspace(-1.5, 1.5, 12, dtype=np.float32).reshape(4, 3)
        action_values[:, 1] = 0.0
        batch = collator([{
            "rgb_views": {"base": np.zeros((8, 8, 3), dtype=np.uint8),
                          "left_wrist": np.full((8, 8, 3), 127, dtype=np.uint8)},
            "state": np.zeros(5, dtype=np.float32),
            "actions": action_values,
            "instruction": "word1 word2",
        }])
        optimizer = torch.optim.AdamW(loaded.parameters(), lr=0.001)
        before = loaded.understander.get_input_embeddings().weight.detach().clone()
        result = loaded(**batch, compute_lm_loss=False)
        assert torch.isfinite(result["loss_action"]) and result["loss_action"] > 0
        result["loss"].backward()
        optimizer.step()
        assert not torch.equal(before, loaded.understander.get_input_embeddings().weight)
    else:
        assert loaded.config.policy_input is None
        assert not (output / "normalization.json").exists()
