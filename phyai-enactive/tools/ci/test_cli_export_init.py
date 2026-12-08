from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import torch

from cli.app import run as run_cli
from enactive.modeling.models.common.registry import load_enactive_model
from enactive.modeling.ops.attention_spec import ATTENTION_QK_SOFTMAX_FP32_EAGER, ATTENTION_SCALED_DOT_PRODUCT_SDPA
from tools.ci.test_conditioned_generator_component_checkpoint import _write_conditioned_scratch_vlm


ROOT = Path(__file__).resolve().parents[2]
SDPA_MODEL = ROOT / "scripts/configs/models/enactive_layerwise__paligemma_action_native_und_state.yaml"


@pytest.mark.parametrize("override", ["runtime.prompt_path=recipe.py", "training.max_steps=1"])
def test_export_override_requires_selected_runtime(tmp_path, capsys, override):
    status = run_cli([
        "ckpt", "export-init", "smoke-tiny", "smoke-tiny", "--set", override, "--output", str(tmp_path / "policy"),
    ])
    assert status != 0
    assert f"--set {override!r} requires --runtime" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_export_init_reloads_eager_split_from_native_sdpa(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    source_yaml = SDPA_MODEL.read_bytes()
    command = [
        "ckpt", "export-init", str(SDPA_MODEL), "openpi-libero",
        "--set", "model.understander_architecture={text_config: {hidden_size: 32}, vision_config: {hidden_size: 16}}",
        "--set", "model.generator_hidden_size=16", "--set", "model.generator_intermediate_size=32",
    ]
    output = tmp_path / "policy"
    recipe = (ROOT / "scripts/configs/prompts/openpi_pi05_instruction.py").read_text()
    with TemporaryDirectory(dir=tmp_path) as temporary:
        inputs = Path(temporary)
        vlm = inputs / "vlm"
        _write_conditioned_scratch_vlm(vlm)
        prompt = inputs / "recipe.py"
        prompt.write_text(recipe)
        source = inputs / "source"
        assert run_cli([
            *command, "--vlm-path", str(vlm), "--runtime", "openpi-pi05-libero", "--output", str(source),
            "--set", f"runtime.prompt_path={prompt}", "--set", "model.training_attention_execution=joint",
        ]) == 0
        original = json.loads((source / "config.json").read_text())
        assert original["operators"]["mot_attention"] == ATTENTION_SCALED_DOT_PRODUCT_SDPA.to_dict()
        assert original["training_attention_execution"] == "joint"
        source_manifest = json.loads((source / "checkpoint_manifest.json").read_text())
        assert source_manifest["runtime"]["online_policy_contract"] == "manipulation"

        assert run_cli([
            *command, "--source-checkpoint", str(source), "--output", str(output),
            "--set", "model.operators.mot_attention={numerics: qk_softmax_fp32, backend: torch_eager}",
            "--set", "model.training_attention_execution=split", "--set", "data.action_horizon=3",
        ]) == 0

    assert SDPA_MODEL.read_bytes() == source_yaml
    assert list(tmp_path.iterdir()) == [output]
    assert not list(output.rglob("*.cli.yaml"))
    assert run_cli(["ckpt", "validate", str(output)]) == 0
    manifest = json.loads((output / "checkpoint_manifest.json").read_text())
    assert manifest["runtime"]["online_policy_contract"] == "navigation"
    assert manifest["runtime"]["action_horizon"] == 3
    saved = json.loads((output / "config.json").read_text())
    assert saved["operators"] == {**original["operators"], "mot_attention": ATTENTION_QK_SOFTMAX_FP32_EAGER.to_dict()}
    assert saved["training_attention_execution"] == "split"
    assert saved["prompt_path"] == "recipe.py"
    assert (output / saved["prompt_path"]).read_text() == recipe
    restored = load_enactive_model(str(output), local_files_only=True)
    flow = restored.generator.flow_model
    assert flow.config.action_horizon == 3
    assert not flow._joint_training_attention()
    assert flow._mot_attention_selection() == ATTENTION_QK_SOFTMAX_FP32_EAGER


@pytest.mark.parametrize("source_has_rlt", [True, False], ids=["reexport-features", "add-to-plain-policy"])
def test_export_init_applies_representation_and_deferred_head_to_both_sources(tmp_path, monkeypatch, source_has_rlt):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    command = [
        "ckpt", "export-init", str(SDPA_MODEL), "openpi-libero",
        "--set", "model.understander_architecture={text_config: {hidden_size: 32}, vision_config: {hidden_size: 16}}",
        "--set", "model.generator_hidden_size=16", "--set", "model.generator_intermediate_size=32",
    ]
    structure = "model.rlt={embed_dim: 8, prefix_seq_len: 16, num_layers: 1, num_heads: 2}"
    head = "model.rlt_head={component_type: rlt_actor_critic, component_version: 1, actor: {hidden_dims: [13, 9]}}"
    declarations = ["--set", structure, "--set", "model.rlt.sdpa_backend=math", "--set", head]
    vlm, source, destination = tmp_path / "vlm", tmp_path / "source", tmp_path / "destination"
    _write_conditioned_scratch_vlm(vlm)
    assert run_cli([*command, "--vlm-path", str(vlm), "--runtime", "openpi-pi05-libero", "--output", str(source),
                    *(declarations if source_has_rlt else [])]) == 0
    original = load_enactive_model(str(source)).eval()
    if source_has_rlt:
        assert original.config.rlt_head["actor"]["hidden_dims"] == [13, 9]
        assert original.rlt_module is not None
        reexport = ["--set", structure, "--set", head, "--set", "model.rlt_head.actor.hidden_dims=[11]"]
    else:
        assert original.rlt_module is None
        reexport = declarations
    assert run_cli([*command, "--source-checkpoint", str(source), "--output", str(destination), *reexport]) == 0
    assert run_cli(["ckpt", "validate", str(destination)]) == 0
    restored = load_enactive_model(str(destination)).eval()
    assert restored.stream_capabilities.rlt_features and restored.rlt_actor is None
    assert restored.config.rlt["input_dim"] == 32 and restored.config.rlt["sdpa_backend"] == "math"
    assert restored.config.rlt_head["actor"]["hidden_dims"] == ([11] if source_has_rlt else [13, 9])
    assert not any(name.startswith(("rlt_actor.", "rlt_head.")) for name in restored.state_dict())
    restored_state = restored.state_dict()
    for name, value in original.state_dict().items():
        torch.testing.assert_close(restored_state[name], value, rtol=0, atol=0, msg=name)
    hidden = torch.randn(1, 5, 32)
    with torch.no_grad(), sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        features = restored.rlt_module.encode_flat(hidden)
        assert features.shape == (1, 8) and features.isfinite().all()
        if source_has_rlt:
            torch.testing.assert_close(features, original.rlt_module.encode_flat(hidden), rtol=0, atol=0)
