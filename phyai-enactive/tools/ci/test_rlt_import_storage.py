"""Portable import preserves real mixed storage, aliases and independent state width."""

from types import SimpleNamespace
import json

import pytest
import torch

from enactive.core.checkpoint.policy_loader import validate_loadable_policy_checkpoint
from enactive.core.checkpoint.policy_normalization import PolicyNormalizer
from enactive.core.common.joint_action import JointPositionActionContract
from enactive.modeling.models.layerwise.model import LayerwiseModel
from enactive.modeling.ops.arithmetic_spec import RMS_NORM_FP32_EAGER
from tools.checkpoint import convert_rlinf_rlt as importer
from tools.ci.test_pi_mixed_precision_contract import tiny_joint_model


@pytest.mark.parametrize("preserve", [False, True])
@pytest.mark.parametrize("frame", ["robot", "master"])
def test_import_export_reload_preserves_selective_storage_and_shared_embedding(tmp_path, monkeypatch, preserve, frame):
    model = tiny_joint_model(mixed=True, layers=1).eval()
    config = model.config
    config.use_absolute_trajectory = True
    config.dit_config["generator_cfg"]["use_absolute_trajectory"] = True
    config.apply_operators_override({"rms_norm": RMS_NORM_FP32_EAGER})
    config.apply_vision_qkv_layout_override("packed")
    config.apply_training_attention_override("joint")
    config.rlt["sdpa_backend"] = "math"
    config_source = tmp_path / "config-source"
    config.save_pretrained(config_source)
    source = model.state_dict()
    # Native model files do not contain Enactive's auxiliary training buffers.
    source.pop("generator.flow_model._abs_loss_scale_buf")
    source.pop("generator.flow_model._abs_scale_step_buf")
    source_file = tmp_path / "source.pt"
    torch.save(source, source_file)
    # Mapping is tested with independent native-layout fixtures in test_rlt_native.
    # Here exercise the real importer, exporter and loader with a complete tiny
    # model, isolating storage/config behavior from native name translation.
    monkeypatch.setattr(importer, "map_rlt_checkpoint", lambda state: (state, {k: [k] for k in state}))
    monkeypatch.setattr("tools.openpi.convert_openpi_pi05_to_policy._write_paligemma_processor_assets", lambda *_: None)
    metadata = {
        "joint_position": {
            "modalities": {
                "action": {
                    "joint_position": JointPositionActionContract(
                        2, "absolute_target", (False, False), reference_frame=frame
                    ).action_metadata()
                }
            }
        }
    }
    metadata_file = tmp_path / "metadata.json"
    metadata_file.write_text(json.dumps(metadata))
    stats = {"state": {"q01": [-1.0] * 3, "q99": [1.0] * 3}, "actions": {"q01": [-1.0] * 2, "q99": [1.0] * 2}}
    normalization = tmp_path / "norm.json"
    normalization.write_text(json.dumps(stats))
    tokenizer = tmp_path / "tokenizer.model"
    tokenizer.write_bytes(b"storage fixture; no text tokenization is exercised")
    output = tmp_path / "policy"
    args = SimpleNamespace(
        openpi_checkpoint=source_file,
        output_dir=output,
        skip_save=False,
        normalization_json=normalization,
        policy_tokenizer=tokenizer,
        action_horizon=3,
        valid_action_dim=2,
        metadata_json=metadata_file,
        dtype="float32",
        max_shard_size="1MB",
        config_source=config_source,
        num_inference_steps=5,
        preserve_source_storage=preserve,
        normalization_arithmetic="float32_input_float64_stats" if preserve else None,
    )
    report = importer.convert_rlt_checkpoint(args)
    assert report["action_frame"] == frame
    assert report["weight_load"]["semantics"] == "source"
    assert report["weight_load"]["changed_tensor_count"] == 0
    assert report["weight_load"]["source_state_sha256"] == report["weight_load"]["effective_state_sha256"]
    manifest = validate_loadable_policy_checkpoint(output)
    normalizer = PolicyNormalizer.from_checkpoint(output, manifest)
    assert normalizer.normalize_state([0.0, 0.0, 0.0]).shape == (3,)
    assert normalizer.action_dim == 2
    assert normalizer.method == "quantile"
    assert json.loads((output / "normalization.json").read_text())["state"].get("normalization_arithmetic") == (
        "float32_input_float64_stats" if preserve else None
    )
    assert manifest["runtime"]["num_inference_steps"] == 5
    restored = LayerwiseModel.from_pretrained(output, torch_dtype="auto").eval()
    for name, expected in source.items():
        actual = restored.state_dict()[name]
        target = expected if preserve or not expected.is_floating_point() else expected.float()
        assert actual.dtype == target.dtype, name
        torch.testing.assert_close(actual, target, rtol=0, atol=0, msg=name)
    assert restored.understander.lm_head.weight is restored.understander.model.language_model.embed_tokens.weight
    assert restored.config.operator("rms_norm") == RMS_NORM_FP32_EAGER
    assert restored.config.vision_qkv_layout == "packed"
    assert restored.config.training_attention_execution == "joint"
    assert restored.config.rlt["sdpa_backend"] == "math"
    assert all(p.dtype == torch.float32 for p in restored.rlt_module.parameters())
    assert restored.generator.flow_model._abs_loss_scale_buf.item() == 1.0
    assert restored.generator.flow_model._abs_scale_step_buf.item() == 0
    assert restored.generator.config.generator_cfg.num_inference_timesteps == 5
    args.action_horizon = 4
    with pytest.raises(ValueError, match="action horizon"):
        importer._import_config(args, source)
    args.action_horizon = 3
    args.num_inference_steps = 0
    with pytest.raises(ValueError, match="positive integer"):
        importer._import_config(args, source)
