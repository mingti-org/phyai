from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from enactive.modeling.models.common.flow_matching_config import (
    flow_matching_padding_mode_from_model_config,
)


ROOT = Path(__file__).resolve().parents[2]
SOURCE_PATH = ROOT / "enactive/core/checkpoint/consolidate.py"
SOURCE = SOURCE_PATH.read_text(encoding="utf-8")
TREE = ast.parse(SOURCE, filename=str(SOURCE_PATH))
MODEL_WIRING_PATH = ROOT / "enactive/training/sft/model_wiring.py"
MODEL_WIRING_SOURCE = MODEL_WIRING_PATH.read_text(encoding="utf-8")
MODEL_WIRING_TREE = ast.parse(MODEL_WIRING_SOURCE, filename=str(MODEL_WIRING_PATH))


class _ShapeInvariantFlowModel:
    def __init__(self, config: dict) -> None:
        self.config = config

    def shape_invariant_checkpoint_contract(self, config=None) -> dict:
        source = self.config if config is None else config
        return {
            "flow_matching_padding_mode": flow_matching_padding_mode_from_model_config(
                source
            )
        }


def _function(name: str) -> ast.FunctionDef:
    functions = [
        node
        for node in TREE.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    assert len(functions) == 1
    return functions[0]


def _calls(function: ast.FunctionDef, name: str) -> list[ast.Call]:
    return [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Name) and node.func.id == name)
            or (isinstance(node.func, ast.Attribute) and node.func.attr == name)
        )
    ]


@pytest.fixture
def dcp_policy(tmp_path, monkeypatch):
    import sentencepiece
    import torch
    import torch.distributed.checkpoint as dcp
    from enactive.core.checkpoint import consolidate as module
    from enactive.core.checkpoint.sidecars import save_vla_checkpoint_metadata
    from enactive.core.checkpoint.schema import finalize_policy_checkpoint
    from enactive.modeling.models.tiny.config import EnactiveTinyConfig
    from enactive.modeling.models.tiny.model import EnactiveTiny

    source = tmp_path / "checkpoint-7"
    model = EnactiveTiny(EnactiveTinyConfig(action_horizon=2))
    model.generator.gain.data.fill_(0.123456789)
    model.config.save_pretrained(source)
    dcp.save({"model": model.state_dict()}, checkpoint_id=source / "pytorch_model_fsdp_0", no_dist=True)
    optimizer = torch.optim.AdamW(model.parameters())
    dcp.save({"optimizer": optimizer.state_dict()}, checkpoint_id=source / "optimizer_0", no_dist=True)
    torch.save({"last_epoch": 7}, source / "scheduler.pt")
    torch.save({"cpu": torch.get_rng_state()}, source / "rng_state.pth")
    (source / "trainer_state.json").write_text(json.dumps({"global_step": 7}))
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("pick up the black bowl\nmove the robot to the target\n")
    tokenizer_prefix = tmp_path / "tokenizer"
    sentencepiece.SentencePieceTrainer.train(
        input=str(corpus), model_prefix=str(tokenizer_prefix), vocab_size=32,
        hard_vocab_limit=False, minloglevel=2,
    )
    save_vla_checkpoint_metadata(
        source,
        metadata_payload={"sample_contract": "test"},
        manifest_payload={
            "schema": "checkpoint_manifest", "version": 1, "model_family": "tiny",
            "metadata_file": "vla_metadata.json", "global_step": 7,
            "runtime": {"artifact_stage": "training", "action_horizon": 2,
                        "parameter_precision": "fp32", "training_parameter_precision": "fp32",
                        "training_compute_precision": "fp32", "optimizer_precision": "fp32",
                        "reduction_precision": "fp32"},
        },
        normalization_payload={"state": {"q01": [0.0], "q99": [1.0]}},
        policy_tokenizer_path=tokenizer_prefix.with_suffix(".model"),
    )
    (source / "action_tokenizer_config.json").write_text(json.dumps({"type": "nvidia"}))
    finalize_policy_checkpoint(source, purpose="resume")
    # Only substitute the expensive architecture reconstruction. DCP loading,
    # precision export, resources, finalization and publication stay real.
    monkeypatch.setattr(module, "_parse_training_args", lambda *args: (None, None, None))
    monkeypatch.setattr(module, "_build_model_and_processor", lambda *args: (EnactiveTiny(model.config), None))
    return source, model


@pytest.mark.parametrize("policy_tokenizer", [True, False])
def test_consolidate_preserves_declared_resources_and_real_dcp_weights(dcp_policy, tmp_path, policy_tokenizer):
    import sentencepiece
    import torch
    from enactive.core.checkpoint.consolidate import consolidate
    from enactive.core.checkpoint.schema import load_checkpoint_manifest, validate_policy_checkpoint_directory
    from enactive.modeling.models.tiny.model import EnactiveTiny

    source, original = dcp_policy
    source_tokenizer = source / "policy_tokenizer.model"
    if not policy_tokenizer:
        manifest_path = source / "checkpoint_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["runtime"].pop("policy_tokenizer_file")
        manifest_path.write_text(json.dumps(manifest))
        source_tokenizer.unlink()
    target = tmp_path / "consolidated"
    result = consolidate(str(source), str(target), model_config="model", data_config="data", runtime_config="runtime")
    manifest = validate_policy_checkpoint_directory(target, purpose="load")
    assert manifest["global_step"] == 7
    assert manifest["runtime"]["artifact_stage"] == "converted_policy"
    assert manifest["runtime"]["parameter_precision"] == "fp32"
    assert load_checkpoint_manifest(source / "checkpoint_manifest.json")["runtime"]["artifact_stage"] == "training"
    for name in ("vla_metadata.json", "normalization.json", "action_tokenizer_config.json"):
        assert json.loads((target / name).read_text()) == json.loads((source / name).read_text())
        assert name in result["sidecars_copied"]
    if policy_tokenizer:
        assert manifest["runtime"]["policy_tokenizer_file"] == "policy_tokenizer.model"
        assert (target / "policy_tokenizer.model").read_bytes() == source_tokenizer.read_bytes()
        before = sentencepiece.SentencePieceProcessor(model_file=str(source_tokenizer))
        after = sentencepiece.SentencePieceProcessor(model_file=str(target / "policy_tokenizer.model"))
        assert after.encode("pick up the black bowl") == before.encode("pick up the black bowl")
        assert "policy_tokenizer.model" in result["sidecars_copied"]
    else:
        assert "policy_tokenizer_file" not in manifest["runtime"]
        assert not (target / "policy_tokenizer.model").exists()
    loaded = EnactiveTiny.from_pretrained(target)
    torch.testing.assert_close(loaded.state_dict(), original.state_dict(), rtol=0, atol=0)
    observation = {"state": [0.0] * 4, "goal": [1.0] * 4}
    torch.testing.assert_close(loaded.get_action(observation), original.get_action(observation), rtol=0, atol=0)
    assert not list(tmp_path.glob(".*.consolidating-*"))


@pytest.mark.parametrize("name", ["normalization.json", "policy_tokenizer.model"])
@pytest.mark.parametrize("damage", ["missing", "empty"])
def test_consolidate_rejects_incomplete_local_resources_without_parent_fallback(dcp_policy, tmp_path, name, damage):
    from enactive.core.checkpoint.consolidate import consolidate

    source, _ = dcp_policy
    resource = source / name
    (tmp_path / name).write_bytes(resource.read_bytes())
    if damage == "missing":
        resource.unlink()
    else:
        resource.write_bytes(b"")
    target = tmp_path / "consolidated"
    with pytest.raises((ValueError, FileNotFoundError)):
        consolidate(str(source), str(target), model_config="model", data_config="data", runtime_config="runtime")
    assert not target.exists()
    assert not list(tmp_path.glob(".*.consolidating-*"))


def test_consolidate_uses_source_prompt_instead_of_changed_runtime_recipe(dcp_policy, tmp_path, monkeypatch):
    from copy import deepcopy
    import shutil
    from types import SimpleNamespace

    from enactive.core.checkpoint import consolidate as module
    from enactive.modeling.models.tiny.model import EnactiveTiny
    from tools.ci.test_checkpoint_prompt_portability import RECIPE, custom_recipe, rendered_prompt

    source, original = dcp_policy
    recipe = custom_recipe(tmp_path / "runtime")
    original.config.prompt_path = str(recipe)
    original.config.save_pretrained(source)
    shutil.rmtree(recipe.parent)
    data_args = SimpleNamespace(prompt_path=str(RECIPE))
    monkeypatch.setattr(module, "_parse_training_args", lambda *args: (None, data_args, None))

    def rebuild(_model_args, actual_data_args, _runtime_args, _init_path):
        assert Path(actual_data_args.prompt_path) == source / RECIPE.name
        config = deepcopy(original.config)
        config.prompt_path = actual_data_args.prompt_path
        return EnactiveTiny(config), None

    monkeypatch.setattr(module, "_build_model_and_processor", rebuild)
    output = tmp_path / "consolidated"
    module.consolidate(str(source), str(output), model_config="model", data_config="data", runtime_config="runtime")
    moved = tmp_path / "moved"
    shutil.move(output, moved)
    shutil.rmtree(source)
    loaded = EnactiveTiny.from_pretrained(moved)
    assert rendered_prompt(moved).startswith("Checkpoint-owned task:")
    import torch

    torch.testing.assert_close(loaded.state_dict(), original.state_dict(), rtol=0, atol=0)


def test_consolidate_derives_and_checks_global_step_from_checkpoint_name(tmp_path, monkeypatch) -> None:
    from enactive.core.checkpoint import consolidate as module

    assert module._checkpoint_global_step(tmp_path / "checkpoint-17") == 17
    for name in ("checkpoint-17-extra", "checkpoint-bad", "17"):
        with pytest.raises(ValueError):
            module._checkpoint_global_step(tmp_path / name)
    calls = []
    manifest = {
        "runtime": {"artifact_stage": "training", "action_horizon": 16},
        "global_step": 17,
        "normalization_file": "normalization.json",
    }
    def validate(path, **kwargs):
        calls.append((path, kwargs))
        return manifest
    monkeypatch.setattr(module, "validate_policy_checkpoint_directory", validate)
    source = tmp_path / "checkpoint-17"
    source.mkdir()
    for name in ("vla_metadata.json", "normalization.json"):
        (source / name).write_text("{}")
    converted = module._load_source_policy_contract(source, global_step=17)
    assert calls == [(source, {"purpose": "resume", "require_trainer_state": True, "expected_global_step": 17})]
    assert converted["global_step"] == 17
    assert converted["runtime"] == {"artifact_stage": "converted_policy", "action_horizon": 16}
    assert manifest["runtime"]["artifact_stage"] == "training"
    manifest["normalization_file"] = "../normalization.json"
    with pytest.raises(ValueError, match="checkpoint-local"):
        module._load_source_policy_contract(source, global_step=17)


def test_consolidate_reuses_explicit_training_action_contract() -> None:
    function = _function("_build_model_and_processor")
    calls = _calls(function, "apply_model_action_contract")

    assert len(calls) == 1


def test_consolidate_checks_shape_invariant_flow_objective_before_loading_weights() -> None:
    function = _function("consolidate")
    contract_call = _calls(function, "_validate_rebuilt_shape_invariant_contract")
    weight_load = _calls(function, "_load_dcp_weights")

    assert len(contract_call) == 1
    assert len(weight_load) == 1
    assert contract_call[0].lineno < weight_load[0].lineno


def test_consolidate_rejects_rebuilt_flow_matching_objective_change(tmp_path) -> None:
    from enactive.core.checkpoint.consolidate import (
        _validate_rebuilt_shape_invariant_contract,
    )

    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "layerwise", "generator_core": "action_flow",
                "dit_config": {
                    "generator_cfg": {"flow_matching_padding_mode": "valid_only"}
                },
            }
        ),
        encoding="utf-8",
    )
    rebuilt_model = _ShapeInvariantFlowModel(
        {
            "model_type": "layerwise", "generator_core": "action_flow",
            "dit_config": {"generator_cfg": {}},
        }
    )

    with pytest.raises(ValueError, match="shape-invariant model contract mismatch"):
        _validate_rebuilt_shape_invariant_contract(tmp_path, rebuilt_model)


@pytest.mark.parametrize("mode", [None, "padded_denoise", "valid_only"])
def test_consolidate_accepts_matching_flow_matching_objective(tmp_path, mode) -> None:
    from enactive.core.checkpoint.consolidate import (
        _validate_rebuilt_shape_invariant_contract,
    )

    generator_config = {}
    if mode is not None:
        generator_config["flow_matching_padding_mode"] = mode
    config = {
        "model_type": "layerwise", "generator_core": "action_flow",
        "dit_config": {"generator_cfg": generator_config},
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")

    _validate_rebuilt_shape_invariant_contract(
        tmp_path,
        _ShapeInvariantFlowModel(config),
    )


def test_consolidate_conditioned_model_config_call_matches_training_wiring_contract() -> None:
    function = _function("_build_model_and_processor")
    calls = _calls(function, "configure_training_model")
    definitions = [
        node
        for node in MODEL_WIRING_TREE.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "configure_training_model"
    ]

    assert len(calls) == 1
    assert len(definitions) == 1
    required_keywords = {
        argument.arg
        for argument, default in zip(
            definitions[0].args.kwonlyargs,
            definitions[0].args.kw_defaults,
        )
        if default is None
    }
    call_keywords = {keyword.arg for keyword in calls[0].keywords}
    assert call_keywords == required_keywords


def test_consolidate_reuses_training_processor_resolution() -> None:
    function = _function("_build_model_and_processor")
    source = ast.get_source_segment(SOURCE, function) or ""

    assert len(_calls(function, "try_load_processor")) == 1
    assert 'getattr(model, "understander_processor", None)' in source
    assert "if processor is not None" in source


def test_consolidate_saves_model_and_processor_before_manifest_and_final_checks() -> None:
    function = _function("consolidate")
    model_saves = _calls(function, "_save_pretrained_safetensors")
    processor_saves = [
        node
        for node in _calls(function, "save_pretrained")
        if isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "processor"
    ]
    assert len(model_saves) == 1
    assert len(processor_saves) == 1
    processor_save_parent = next(
        node
        for node in ast.walk(function)
        if isinstance(node, ast.If)
        and node.lineno <= processor_saves[0].lineno <= node.end_lineno
    )
    assert "processor is not None" in (ast.get_source_segment(SOURCE, processor_save_parent.test) or "")
    ordered_calls = [
        model_saves[0],
        processor_saves[0],
        _calls(function, "_save_policy_sidecars")[0],
        _calls(function, "load_checkpoint_manifest")[0],
        _calls(function, "_validate_processor_artifacts")[0],
        _calls(function, "_validate_safetensors_layout")[0],
        _calls(function, "_validate_safetensors_export_state")[0],
        _calls(function, "finalize_policy_checkpoint")[0],
    ]
    assert [call.lineno for call in ordered_calls] == sorted(
        call.lineno for call in ordered_calls
    )


@pytest.mark.parametrize("layout", ["single", "sharded", "bad_header", "wrong_index", "nonlocal_index", "opaque", "missing"])
def test_consolidate_validates_real_weight_artifacts(tmp_path, layout) -> None:
    import torch
    from safetensors.torch import load_file, save_file
    from enactive.core.checkpoint.consolidate import _validate_safetensors_layout

    original = torch.nn.Linear(2, 2)
    tensors = original.state_dict()
    if layout in {"sharded", "wrong_index", "nonlocal_index"}:
        weight_map = {}
        for number, (name, tensor) in enumerate(tensors.items(), start=1):
            filename = f"model-{number:05d}-of-00002.safetensors"
            save_file({name: tensor}, tmp_path / filename)
            weight_map[name] = filename
        if layout == "wrong_index":
            weight_map["weight"], weight_map["bias"] = weight_map["bias"], weight_map["weight"]
        elif layout == "nonlocal_index":
            weight_map["weight"] = "../model-00001-of-00002.safetensors"
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    elif layout != "missing":
        save_file(tensors, tmp_path / "model.safetensors")
        if layout == "bad_header":
            (tmp_path / "model.safetensors").write_bytes(b"not a safetensors file")
        elif layout == "opaque":
            torch.save(tensors, tmp_path / "pytorch_model.bin")

    if layout not in {"single", "sharded"}:
        with pytest.raises(ValueError):
            _validate_safetensors_layout(tmp_path)
        return

    _validate_safetensors_layout(tmp_path)
    loaded = {}
    for shard in tmp_path.glob("*.safetensors"):
        loaded.update(load_file(shard))
    restored = torch.nn.Linear(2, 2)
    restored.load_state_dict(loaded, strict=True)
    inputs = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    torch.testing.assert_close(restored(inputs), original(inputs), rtol=0, atol=0)


@pytest.mark.parametrize("precision", ["fp32", "bf16", "fp16"])
def test_consolidate_exports_parameter_precision_and_preserves_buffer_contract(tmp_path, precision) -> None:
    torch = pytest.importorskip("torch")
    from safetensors.torch import load_file, save_file
    from transformers import PreTrainedModel, PretrainedConfig
    from enactive.core.checkpoint.consolidate import _apply_output_parameter_precision, _validate_safetensors_export_state
    from enactive.training.sft.vla_trainer import _save_pretrained_safetensors

    class TinyModel(PreTrainedModel):
        config_class = PretrainedConfig

        def __init__(self):
            super().__init__(PretrainedConfig())
            self.weight = torch.nn.Parameter(torch.tensor([0.123456789], dtype=torch.float32))
            self.register_buffer("normalization", torch.ones(1, dtype=torch.float32))
            self.register_buffer("precise", torch.ones(1, dtype=torch.float64))
            self.register_buffer("low", torch.ones(1, dtype=torch.bfloat16))
            self.register_buffer("counter", torch.ones(1, dtype=torch.int64))

    model = TinyModel()
    before = {name: value.clone() for name, value in model.state_dict().items()}
    name, dtype, state = _apply_output_parameter_precision(model, {"runtime": {"parameter_precision": precision}})
    assert name == precision
    _save_pretrained_safetensors(model, state, tmp_path, max_shard_size="5GB", parameter_dtype=dtype)
    _validate_safetensors_export_state(tmp_path, state_dict=state)
    loaded = load_file(str(tmp_path / "model.safetensors"))
    assert loaded["weight"].dtype == dtype
    assert loaded["normalization"].dtype == torch.float32
    assert loaded["precise"].dtype == torch.float64
    assert loaded["counter"].dtype == torch.int64
    assert loaded["low"].dtype == (torch.float32 if precision == "fp32" else torch.bfloat16)
    assert json.loads((tmp_path / "config.json").read_text())["dtype"] == str(dtype).removeprefix("torch.")
    torch.testing.assert_close(model.state_dict(), before, rtol=0, atol=0)
    loaded["normalization"] = loaded["normalization"].bfloat16()
    save_file(loaded, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="exported parameter/buffer state"):
        _validate_safetensors_export_state(tmp_path, state_dict=state)


def test_consolidate_rejects_missing_manifest_parameter_precision() -> None:
    torch = pytest.importorskip("torch")
    from enactive.core.checkpoint.consolidate import _apply_output_parameter_precision

    with pytest.raises(ValueError, match="runtime.parameter_precision"):
        _apply_output_parameter_precision(torch.nn.Linear(1, 1), {"runtime": {}})

def test_consolidate_refuses_any_existing_output_before_writing() -> None:
    function = _function("consolidate")
    source = ast.get_source_segment(SOURCE, function) or ""
    assert "out.exists() or out.is_symlink()" in source
    assert "raise FileExistsError" in source


def test_consolidate_stages_then_publishes_and_cleans_failed_attempts() -> None:
    function = _function("consolidate")
    source = ast.get_source_segment(SOURCE, function) or ""
    assert 'f".{out.name}.consolidating-' in source
    assert "publish_path_no_replace(staging, out)" in source
    assert "shutil.rmtree(staging, ignore_errors=True)" in source

    publish_call = _calls(function, "publish_path_no_replace")[0]
    manifest_call = _calls(function, "_save_policy_sidecars")[0]
    final_check = _calls(function, "finalize_policy_checkpoint")[0]
    assert manifest_call.lineno < final_check.lineno < publish_call.lineno


def test_resume_builds_model_from_dcp_checkpoint_without_portable_weights(dcp_policy):
    import torch
    import torch.distributed.checkpoint as dcp
    from enactive.core.checkpoint.training_init import validate_training_init
    from enactive.training.sft.args import ModelArguments
    from enactive.training.sft.model_wiring import load_enactive_checkpoint_model

    source, original = dcp_policy
    path = validate_training_init(source, {"model_type": "tiny"}, {"action_horizon": 2}, resume=True)
    assert not (source / "model.safetensors").exists()
    model = load_enactive_checkpoint_model(path, model_type="tiny", model_args=ModelArguments(),
                                          action_horizon=2, torch_dtype=torch.float32, resume=True)
    state = {"model": model.state_dict()}
    dcp.load(state, checkpoint_id=source / "pytorch_model_fsdp_0", no_dist=True)
    model.load_state_dict(state["model"], strict=True)
    for name, tensor in original.state_dict().items():
        torch.testing.assert_close(model.state_dict()[name], tensor, atol=0, rtol=0)
