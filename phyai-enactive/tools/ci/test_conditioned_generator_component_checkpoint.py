from __future__ import annotations

import ast
import json
import os
import struct
from pathlib import Path

import pytest
import torch

from enactive.modeling.models.conditioned.component_schema import (
    COMPONENT_MANIFEST_FILENAME,
    COMPONENT_MANIFEST_SCHEMA,
    CONDITIONED_GENERATOR_COMPONENT_TYPE,
    CONDITIONED_GENERATOR_MODEL_TYPE,
    begin_conditioned_generator_component_export,
    build_conditioned_generator_component_manifest,
    finalize_conditioned_generator_component_checkpoint,
    load_conditioned_generator_component_manifest,
    validate_conditioned_generator_component_manifest,
    write_conditioned_generator_component_manifest,
)
from enactive.modeling.models.conditioned.generator_init_export import (
    map_gr00t_generator_state_dict,
)


ROOT = Path(__file__).resolve().parents[2]


def _config(*, action_horizon: int = 16) -> dict:
    return {
        "model_type": CONDITIONED_GENERATOR_MODEL_TYPE,
        "trajectory_representation": "step_delta",
        "action_horizon": action_horizon,
        "generator_cfg": {"action_horizon": action_horizon},
    }


def _write_minimal_safetensors(path: Path) -> None:
    header = json.dumps(
        {
            "generator.weight": {
                "dtype": "F32",
                "shape": [0],
                "data_offsets": [0, 0],
            }
        },
        separators=(",", ":"),
    ).encode("utf-8")
    padding = b" " * ((8 - len(header) % 8) % 8)
    padded_header = header + padding
    path.write_bytes(struct.pack("<Q", len(padded_header)) + padded_header)


def _component_dir(tmp_path: Path, *, action_horizon: int = 16) -> Path:
    output = tmp_path / "flow-generator"
    output.mkdir()
    (output / "config.json").write_text(
        json.dumps(_config(action_horizon=action_horizon)),
        encoding="utf-8",
    )
    _write_minimal_safetensors(output / "model.safetensors")
    return output


def test_gr00t_namespace_maps_only_generator_tensors_for_partial_warm_start() -> None:
    source = {
        "generator.diffusion.weight": torch.tensor([1.0]),
        "generator.state_encoder.layer2.W": torch.tensor([2.0]),
        "generator.state_encoder.layer2.b": torch.tensor([3.0]),
        "vision_encoder.weight": torch.tensor([4.0]),
    }

    mapped = map_gr00t_generator_state_dict(source, drop_state_output=True)

    assert set(mapped) == {"diffusion.weight"}
    assert mapped["diffusion.weight"] is source["generator.diffusion.weight"]
    assert set(source) == {
        "generator.diffusion.weight",
        "generator.state_encoder.layer2.W",
        "generator.state_encoder.layer2.b",
        "vision_encoder.weight",
    }

    retained = map_gr00t_generator_state_dict(source, drop_state_output=False)
    assert set(retained) == {
        "diffusion.weight",
        "state_encoder.layer2.W",
        "state_encoder.layer2.b",
    }

    with pytest.raises(ValueError, match=r"no generator\.\* tensors"):
        map_gr00t_generator_state_dict(
            {"vision_encoder.weight": torch.tensor([1.0])},
            drop_state_output=False,
        )


def test_component_manifest_is_strict_and_not_a_policy_manifest(tmp_path: Path) -> None:
    output = _component_dir(tmp_path)
    manifest = build_conditioned_generator_component_manifest(
        trajectory_representation="step_delta",
        action_horizon=16,
        global_step=8,
    )

    write_conditioned_generator_component_manifest(output, manifest)
    finalize_conditioned_generator_component_checkpoint(output)

    persisted = load_conditioned_generator_component_manifest(output)
    assert persisted == manifest
    assert persisted["schema"] == COMPONENT_MANIFEST_SCHEMA
    assert persisted["component_type"] == CONDITIONED_GENERATOR_COMPONENT_TYPE
    assert not (output / "checkpoint_manifest.json").exists()


def test_component_manifest_rejects_policy_model_type_and_policy_sidecars(tmp_path: Path) -> None:
    output = _component_dir(tmp_path)
    config = _config()
    config["model_type"] = "conditioned"
    (output / "config.json").write_text(json.dumps(config), encoding="utf-8")
    manifest = build_conditioned_generator_component_manifest(
        trajectory_representation="step_delta",
        action_horizon=16,
    )

    with pytest.raises(ValueError, match="invalid model_type"):
        write_conditioned_generator_component_manifest(output, manifest)

    (output / "config.json").write_text(json.dumps(_config()), encoding="utf-8")
    (output / "checkpoint_manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="full-policy-only artifacts"):
        write_conditioned_generator_component_manifest(output, manifest)


def test_component_manifest_rejects_runtime_drift_and_unknown_runtime_field(tmp_path: Path) -> None:
    output = _component_dir(tmp_path, action_horizon=16)
    mismatched = build_conditioned_generator_component_manifest(
        trajectory_representation="step_delta",
        action_horizon=8,
    )
    with pytest.raises(ValueError, match="action_horizon mismatch"):
        write_conditioned_generator_component_manifest(output, mismatched)

    unsupported = build_conditioned_generator_component_manifest(
        trajectory_representation="step_delta",
        action_horizon=16,
    )
    unsupported["runtime"]["source"] = "local-training-run"
    with pytest.raises(ValueError, match="unsupported fields"):
        validate_conditioned_generator_component_manifest(unsupported)


def test_component_checkpoint_requires_safetensors_weights(tmp_path: Path) -> None:
    output = _component_dir(tmp_path)
    (output / "model.safetensors").unlink()
    (output / "pytorch_model.bin").write_bytes(b"opaque")
    manifest = build_conditioned_generator_component_manifest(
        trajectory_representation="step_delta",
        action_horizon=16,
    )

    with pytest.raises(ValueError, match="must contain exactly model.safetensors"):
        write_conditioned_generator_component_manifest(output, manifest)


@pytest.mark.parametrize("representation", ["relative", "absolute"])
def test_component_manifest_requires_explicit_action_reference_frame(representation: str) -> None:
    with pytest.raises(ValueError, match="explicit reference frame"):
        build_conditioned_generator_component_manifest(
            trajectory_representation=representation, action_horizon=16,
        )


@pytest.mark.parametrize("corruption", ["header", "index_names", "index_locations"])
def test_component_publication_validates_actual_weight_layout(tmp_path: Path, corruption: str) -> None:
    from safetensors.torch import save_file

    output = _component_dir(tmp_path)
    manifest = build_conditioned_generator_component_manifest(
        trajectory_representation="step_delta", action_horizon=16,
    )
    if corruption == "header":
        (output / "model.safetensors").write_bytes(b"corrupt")
    else:
        (output / "model.safetensors").unlink()
        save_file({"weight": torch.ones(2)}, str(output / "model-1.safetensors"))
        save_file({"bias": torch.zeros(2)}, str(output / "model-2.safetensors"))
        weight_map = (
            {"missing": "model-1.safetensors", "bias": "model-2.safetensors"}
            if corruption == "index_names"
            else {"weight": "model-2.safetensors", "bias": "model-1.safetensors"}
        )
        (output / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))

    with pytest.raises(ValueError, match="Safetensors|safetensors"):
        write_conditioned_generator_component_manifest(output, manifest)
    assert not (output / COMPONENT_MANIFEST_FILENAME).exists()


def test_component_publication_accepts_complete_indexed_weights(tmp_path: Path) -> None:
    from safetensors.torch import load_file, save_file

    output = _component_dir(tmp_path)
    (output / "model.safetensors").unlink()
    state = {"weight": torch.ones(2), "bias": torch.zeros(2)}
    weight_map = {}
    for index, (name, value) in enumerate(state.items()):
        shard = f"model-{index}.safetensors"
        save_file({name: value}, str(output / shard))
        weight_map[name] = shard
    (output / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    manifest = build_conditioned_generator_component_manifest(
        trajectory_representation="step_delta", action_horizon=16,
    )

    write_conditioned_generator_component_manifest(output, manifest)
    finalize_conditioned_generator_component_checkpoint(output)

    for name, shard in weight_map.items():
        assert torch.equal(load_file(str(output / shard))[name], state[name])


def test_component_checkpoint_rejects_a_branded_output_directory(tmp_path: Path) -> None:
    branded_name = "".join(("x", "nav", "-generator"))
    output = tmp_path / branded_name
    output.mkdir()
    (output / "config.json").write_text(json.dumps(_config()), encoding="utf-8")
    _write_minimal_safetensors(output / "model.safetensors")
    manifest = build_conditioned_generator_component_manifest(
        trajectory_representation="step_delta",
        action_horizon=16,
    )

    with pytest.raises(ValueError, match="branded checkpoint artifact"):
        write_conditioned_generator_component_manifest(output, manifest)


def test_manifest_writer_removes_non_portable_training_arguments(tmp_path: Path) -> None:
    output = _component_dir(tmp_path)
    (output / "training_args.bin").write_bytes(
        "".join(("/work/", "en", "active", "/logs")).encode("utf-8")
    )
    manifest = build_conditioned_generator_component_manifest(
        trajectory_representation="step_delta",
        action_horizon=16,
    )

    write_conditioned_generator_component_manifest(output, manifest)
    assert not (output / "training_args.bin").exists()
    finalize_conditioned_generator_component_checkpoint(output)


def test_component_manifest_is_atomically_published_after_stale_cleanup(
    tmp_path: Path,
    monkeypatch,
) -> None:
    output = _component_dir(tmp_path)
    training_args = output / "training_args.bin"
    destination = output / COMPONENT_MANIFEST_FILENAME
    expected_files = set(output.iterdir()) | {destination}
    manifest = build_conditioned_generator_component_manifest(
        trajectory_representation="step_delta",
        action_horizon=16,
    )
    write_conditioned_generator_component_manifest(output, manifest)
    assert destination.is_file()
    training_args.write_bytes(b"non-portable")
    staged_paths: list[Path] = []
    original_replace = os.replace

    def recording_replace(source, target):
        temporary = Path(source)
        assert Path(target) == destination
        assert not training_args.exists()
        assert not destination.exists()
        assert temporary.stat().st_dev == output.stat().st_dev
        assert json.loads(temporary.read_text(encoding="utf-8")) == manifest
        staged_paths.append(temporary)
        original_replace(source, target)

    monkeypatch.setattr(os, "replace", recording_replace)

    write_conditioned_generator_component_manifest(output, manifest)

    assert len(staged_paths) == 1
    assert not staged_paths[0].exists()
    assert set(output.iterdir()) == expected_files
    assert load_conditioned_generator_component_manifest(output) == manifest


def test_component_export_begin_revokes_only_the_component_record(tmp_path: Path) -> None:
    output = _component_dir(tmp_path)
    manifest = build_conditioned_generator_component_manifest(
        trajectory_representation="step_delta",
        action_horizon=16,
    )
    write_conditioned_generator_component_manifest(output, manifest)

    begin_conditioned_generator_component_export(output)

    assert not (output / COMPONENT_MANIFEST_FILENAME).exists()
    assert not (output / "checkpoint_manifest.json").exists()
    with pytest.raises(ValueError, match="component_manifest.json"):
        finalize_conditioned_generator_component_checkpoint(output)


def test_component_export_refuses_to_overwrite_a_policy_identity(tmp_path: Path) -> None:
    output = _component_dir(tmp_path)
    policy_manifest = output / "checkpoint_manifest.json"
    policy_manifest.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="full-policy-only artifacts"):
        begin_conditioned_generator_component_export(output)

    assert policy_manifest.is_file()
    assert not (output / COMPONENT_MANIFEST_FILENAME).exists()


def test_training_entrypoint_uses_component_callbacks_and_finalizes_last() -> None:
    source_path = ROOT / "scripts/entrypoints/train/train_conditioned_generator.py"
    source = source_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(source_path))
    main = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    calls = [node for node in ast.walk(main) if isinstance(node, ast.Call)]

    def call_name(call: ast.Call) -> str | None:
        function = call.func
        if isinstance(function, ast.Name):
            return function.id
        if isinstance(function, ast.Attribute):
            return function.attr
        return None

    names = [call_name(call) for call in calls]
    assert names.count("append_conditioned_generator_checkpoint_callbacks") == 1
    assert "VLACheckpointMetadataCallback" not in names
    assert "save_vla_checkpoint_metadata" not in names

    save_state_line = max(
        call.lineno for call in calls if call_name(call) == "save_state"
    )
    finalizer_lines = [
        call.lineno
        for call in calls
        if call_name(call) == "finalize_conditioned_generator_component_checkpoint"
    ]
    assert len(finalizer_lines) == 1
    assert finalizer_lines[0] > save_state_line


@pytest.mark.parametrize(
    ("relative_path", "function_name"),
    [
        ("enactive/modeling/models/conditioned/init_export.py", "export_conditioned_init"),
    ],
)
def test_component_consumers_validate_before_loading(
    relative_path: str,
    function_name: str,
) -> None:
    source_path = ROOT / relative_path
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    function = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == function_name
    )
    calls = [node for node in ast.walk(function) if isinstance(node, ast.Call)]

    def call_name(call: ast.Call) -> str | None:
        target = call.func
        if isinstance(target, ast.Name):
            return target.id
        if isinstance(target, ast.Attribute):
            return target.attr
        return None

    validators = [
        call.lineno
        for call in calls
        if call_name(call) == "finalize_conditioned_generator_component_checkpoint"
    ]
    loaders = [call.lineno for call in calls if call_name(call) == "from_pretrained"]
    assert len(validators) == 1
    assert loaders
    assert validators[0] < min(loaders)


def test_component_loader_requires_exact_tensor_restore_and_preserves_loading_info() -> None:
    source_path = ROOT / "enactive/modeling/models/conditioned/generator_model.py"
    source_text = source_path.read_text(encoding="utf-8")
    tree = ast.parse(source_text, filename=str(source_path))
    loader = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and node.name == "from_pretrained"
    )
    source = ast.get_source_segment(source_text, loader)
    assert source is not None
    assert "finalize_conditioned_generator_component_checkpoint" in source
    assert "output_loading_info=True" in source
    assert "validate_checkpoint_loading_info" in source
    assert "ignore_mismatched_sizes=True is not supported" in source
    assert "return model, loading_info" in source


def test_component_callbacks_are_ordered_writer_then_finalizer() -> None:
    pytest.importorskip("transformers")
    from types import SimpleNamespace

    from enactive.modeling.models.conditioned.training_checkpoint import (
        ConditionedGeneratorComponentFinalizerCallback,
        ConditionedGeneratorComponentManifestCallback,
        append_conditioned_generator_checkpoint_callbacks,
    )

    class FakeTrainer:
        def __init__(self) -> None:
            self.callback_handler = SimpleNamespace(callbacks=[object()])
            self._resolved_training_precision = SimpleNamespace(
                compute_precision="bf16", parameter_precision="bf16", optimizer_precision="fp32",
            )
            self.trainer_runtime_config = SimpleNamespace(
                compute_precision="bf16", parameter_precision="bf16", optimizer_precision="fp32",
                parameter_precision_overrides=None,
            )

        def add_callback(self, callback) -> None:
            self.callback_handler.callbacks.append(callback)

    trainer = FakeTrainer()
    manifest = build_conditioned_generator_component_manifest(
        trajectory_representation="step_delta",
        action_horizon=16,
    )
    writer, finalizer = append_conditioned_generator_checkpoint_callbacks(trainer, manifest)
    assert isinstance(writer, ConditionedGeneratorComponentManifestCallback)
    assert writer.manifest_payload["runtime"]["training_compute_precision"] == "bf16"
    assert writer.manifest_payload["runtime"]["optimizer_precision"] == "fp32"
    assert "training_compute_precision" not in manifest["runtime"]
    assert isinstance(finalizer, ConditionedGeneratorComponentFinalizerCallback)
    assert trainer.callback_handler.callbacks[-2:] == [writer, finalizer]
    with pytest.raises(RuntimeError, match="already registered"):
        append_conditioned_generator_checkpoint_callbacks(trainer, manifest)


def test_generator_config_always_serializes_nested_action_horizon() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from enactive.modeling.models.conditioned.generator_config import ConditionedGeneratorConfig

    config = ConditionedGeneratorConfig(generator_cfg={"action_horizon": 16})
    payload = config.to_diff_dict()
    assert payload["generator_cfg"]["action_horizon"] == 16


def test_component_training_uses_the_public_data_facade() -> None:
    source = (ROOT / "scripts/entrypoints/train/train_conditioned_generator.py").read_text(encoding="utf-8")
    assert "from enactive.data.vla import build_goal_conditioned_generator_data" in source
    assert "enactive.data.trajectory.map" not in source
    assert "LeRobotSingleDataset" not in source


@pytest.fixture
def small_component_vision(monkeypatch):
    """Keep the real generator/projectors; substitute only the large DINO tower."""
    from types import SimpleNamespace
    from enactive.modeling.models.conditioned import generator_model
    from enactive.modeling.models.conditioned.encoder import vision

    class SmallVision(torch.nn.Module):
        def __init__(self, encoder):
            super().__init__()
            self.encoder = encoder
            self.emb_dim = 8
            self.pretrained = SimpleNamespace(patch_size=2)
            self.projection = torch.nn.Conv2d(3, self.emb_dim, kernel_size=2, stride=2)

        def forward(self, images):
            leading = images.shape[:-3]
            tokens = self.projection(images.flatten(0, -4)).flatten(2).transpose(1, 2)
            return tokens.reshape(*leading, tokens.shape[-2], tokens.shape[-1])

    monkeypatch.setattr(generator_model, "DinoV2Encoder", SmallVision)
    monkeypatch.setattr(vision, "DinoV2Encoder", SmallVision)


@pytest.mark.parametrize("ignored_option", [
    "qformer_heads", "qformer_layers", "qformer_hidden_dim", "dropout",
    "use_query_self_attn", "layer_norm", "use_x_positional_encoding",
    "use_query_positional_encoding",
])
def test_point_goal_encoder_rejects_options_without_a_computation(ignored_option):
    from enactive.modeling.models.conditioned.encoder.point import PointGoalEncoder

    with pytest.raises(TypeError, match=ignored_option):
        PointGoalEncoder(**{ignored_option: None})


def test_goal_encoders_use_module_hooks_and_preserve_masked_image_semantics(small_component_vision):
    from enactive.modeling.models.conditioned.encoder.point import PointGoalEncoder
    from enactive.modeling.models.conditioned.encoder.vision import ImageGoalEncoder

    point_encoder = PointGoalEncoder(embed_dim=8, num_tokens=3)
    points = torch.randn(2, 4, requires_grad=True)
    point_calls = []
    point_encoder.register_forward_hook(lambda *args: point_calls.append(True))
    point_tokens = point_encoder(points)
    torch.testing.assert_close(point_tokens[:, 0], point_tokens[:, 2], atol=0, rtol=0)
    point_tokens.sum().backward()
    assert point_calls == [True]
    assert points.grad is not None and torch.isfinite(points.grad).all()

    image_encoder = ImageGoalEncoder(num_tokens=3, emb_dim=8, q_former_heads=2, q_former_layers=1, dropout=0).eval()
    image_calls = []
    image_encoder.dinov2.register_forward_hook(lambda *args: image_calls.append(True))
    images = torch.randn(2, 2, 3, 4, 4)
    mask = torch.tensor([[True, False], [True, True]])
    expected = image_encoder(images, mask=mask)
    images[0, 1] += 100
    actual = image_encoder(images, mask=mask)
    assert image_calls == [True, True]
    assert actual.shape == (2, 3, 8)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("hidden_size,projector,base_dtype", [
    (32, "qformer", torch.float32), (64, "qformer", torch.float32),
    (32, "mlp", torch.float32), (64, "mlp", torch.float32),
    (32, "mlp", torch.bfloat16),
])
def test_policy_export_preserves_component_structure_across_vlm_widths(
    tmp_path, small_component_vision, hidden_size, projector, base_dtype,
) -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import (
        BatchFeature, GemmaTokenizerFast, PaliGemmaConfig,
        PaliGemmaForConditionalGeneration, PaliGemmaProcessor, SiglipImageProcessor,
    )
    from enactive.modeling.models.conditioned.generator_config import ConditionedGeneratorConfig
    from enactive.modeling.models.conditioned.generator_model import ConditionedGeneratorForGoalConditioning
    from enactive.modeling.models.conditioned.init_export import export_conditioned_init
    from enactive.modeling.models.conditioned.model import ConditionedModel

    torch.manual_seed(17)
    vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3, "<image>": 4, "move": 5}
    tokenizer = GemmaTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="<unk>")),
        pad_token="<pad>", bos_token="<bos>", eos_token="<eos>", unk_token="<unk>",
        additional_special_tokens=["<image>"],
    )
    processor = PaliGemmaProcessor(
        image_processor=SiglipImageProcessor(size={"height": 8, "width": 8}, image_seq_length=4),
        tokenizer=tokenizer,
    )
    vlm_config = PaliGemmaConfig(
        text_config={
            "vocab_size": len(tokenizer), "hidden_size": hidden_size,
            "intermediate_size": hidden_size * 2, "num_hidden_layers": 1,
            "num_attention_heads": 4, "num_key_value_heads": 1,
            "head_dim": hidden_size // 4, "max_position_embeddings": 128,
            "pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2,
        },
        vision_config={
            "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1,
            "num_attention_heads": 2, "image_size": 8, "patch_size": 4,
        },
        image_token_index=4, projection_dim=hidden_size, hidden_size=hidden_size,
        pad_token_id=0, bos_token_id=1, eos_token_id=2,
    )
    vlm_path = tmp_path / "vlm"
    PaliGemmaForConditionalGeneration(vlm_config).save_pretrained(vlm_path)
    processor.save_pretrained(vlm_path)

    # All of these non-default architecture values must survive policy assembly.
    config = ConditionedGeneratorConfig(
        generator_cfg={
            "action_dim": 3, "action_horizon": 4, "max_state_dim": 4,
            "hidden_size": 8, "input_embedding_dim": 16, "und_embedding_dim": 16,
            "max_num_embodiments": 1, "num_target_vision_tokens": 2,
            "model_dtype": "float32", "use_vlln": False,
            "num_inference_timesteps": 2,
            "q_sources": ["action"], "kv_sources": ["condition", "vision", "state"],
            "diffusion_model_cfg": {
                "attention_head_dim": 8, "cross_attention_dim": 16,
                "num_attention_heads": 2, "num_layers": 2, "output_dim": 8,
                "dropout": 0.0, "final_dropout": False,
                "interleave_self_attention": False, "norm_type": "ada_norm",
                "positional_embeddings": None,
            },
        },
        num_vision_tokens=2, num_condition_tokens=3, dinov2_encoder_name="vitb",
        q_former_layers=2, q_former_heads=2, q_former_dropout=0.0,
    )
    config.trajectory_representation = "step_delta"
    config.action_horizon = 4
    component = ConditionedGeneratorForGoalConditioning(config)
    component_path = tmp_path / "component"
    component.save_pretrained(component_path)
    write_conditioned_generator_component_manifest(
        component_path,
        build_conditioned_generator_component_manifest(trajectory_representation="step_delta", action_horizon=4),
    )
    output_path = tmp_path / "policy"
    export_conditioned_init(
        vlm_path=str(vlm_path), generator_path=str(component_path), output_dir=str(output_path),
        understander_backend="paligemma", conditioned_condition_projector=projector,
        action_horizon=4, action_dim=3, torch_dtype=base_dtype, device="cpu",
        understander_torch_dtype=torch.float32, generator_torch_dtype=torch.float32,
    )
    model = ConditionedModel.from_pretrained(output_path).eval()
    assert model.config.bridge_config["vlm_hidden_dim"] == hidden_size
    assert model.config.dit_config["dinov2_encoder_name"] == "vitb"
    assert model.config.dit_config["q_former_layers"] == 2
    assert model.generator.flow_model.config.und_embedding_dim == 16
    assert model.generator.flow_model.config.diffusion_model_cfg["num_layers"] == 2
    assert tuple(model.generator.flow_model.config.kv_sources) == ("condition", "vision", "state")
    original_state = component.generator.state_dict()
    actual_state = model.generator.state_dict()
    assert original_state.keys() == actual_state.keys()
    for key in original_state:
        torch.testing.assert_close(actual_state[key], original_state[key], rtol=0, atol=0)
    source_vlm_state = PaliGemmaForConditionalGeneration.from_pretrained(vlm_path).state_dict()
    for key, tensor in model.understander.state_dict().items():
        torch.testing.assert_close(tensor, source_vlm_state[key], rtol=0, atol=0)

    batch = {
        "input_ids": torch.tensor([[4, 4, 4, 4, 1, 5]]),
        "attention_mask": torch.ones(1, 6, dtype=torch.long),
        "pixel_values": torch.randn(1, 3, 8, 8),
        "generator_images": torch.randn(1, 2, 3, 8, 8),
        "action_input": BatchFeature({
            "state": torch.randn(1, 1, 4), "action": torch.randn(1, 4, 3),
            "action_mask": torch.ones(1, 4, 3, dtype=torch.bool),
            "embodiment_id": torch.zeros(1, dtype=torch.long),
        }),
        "compute_lm_loss": False,
    }
    torch.manual_seed(19)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=base_dtype == torch.bfloat16):
        loss = model(**batch)["loss_action"]
    assert torch.isfinite(loss)
    loss.backward()
    assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0 for parameter in model.bridge.parameters())
    assert model.understander.get_input_embeddings().weight.grad.abs().sum() > 0
    roundtrip = tmp_path / "roundtrip"
    model.save_pretrained(roundtrip)
    restored = ConditionedModel.from_pretrained(roundtrip).eval()
    torch.manual_seed(19)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=base_dtype == torch.bfloat16):
        torch.testing.assert_close(restored(**batch)["loss_action"], loss, rtol=0, atol=0)


def test_identity_export_rejects_mismatched_condition_width() -> None:
    from types import SimpleNamespace
    from enactive.modeling.models.conditioned.init_export import _assert_generator_matches_understander

    with pytest.raises(ValueError, match="identity.*matching.*dimensions"):
        _assert_generator_matches_understander(
            SimpleNamespace(und_embedding_dim=16), hidden_size=32,
            condition_projector="identity", generator_path="component",
        )


@pytest.mark.parametrize("projector", ["qformer", "mlp", "identity"])
def test_joint_export_records_actual_vlm_width(projector) -> None:
    from transformers import Qwen3VLConfig
    from enactive.modeling.models.conditioned.assembly import resolve_conditioned_assembly
    from enactive.modeling.models.conditioned.init_export import build_joint_attention_conditioned_config_dict

    config = build_joint_attention_conditioned_config_dict(
        source_vlm_config=Qwen3VLConfig(text_config={"hidden_size": 3072}),
        vlm_path="vlm", prompt_path=None, understander_torch_dtype=torch.float32,
        generator_torch_dtype=torch.float32, device="cpu", understander_backend="qwen3_vl",
        action_dim=7, action_horizon=10,
        assembly=resolve_conditioned_assembly(action_core="joint_attention_dit", condition_projector=projector),
    )
    assert config["bridge_config"]["vlm_hidden_dim"] == 3072
    assert config["dit_config"]["generator_cfg"]["und_embedding_dim"] == 3072


@pytest.mark.parametrize("backend_name", ["qwen3_vl", "qwen3_5", "paligemma", "paligemma2", "gemma3"])
@pytest.mark.parametrize("source", ["understander_hidden_states", "latent_tokens"])
@pytest.mark.parametrize("conditioned_branch", [False, True])
@pytest.mark.parametrize("projector", ["qformer", "mlp", "identity"])
@pytest.mark.parametrize("action_core", ["cross_attention_dit", "joint_attention_dit"])
def test_conditioned_backends_train_from_real_visual_hidden_states(
    monkeypatch, small_component_vision, backend_name, source, conditioned_branch, projector, action_core,
):
    torch.manual_seed(7)
    from types import SimpleNamespace
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import BatchFeature, Gemma2Config, Gemma3Config, PaliGemmaConfig, PreTrainedTokenizerFast, Qwen3VLConfig
    from enactive.modeling.components.vlm import build_understander_backend
    from enactive.modeling.components.vlm.qwen3_5 import Qwen35Config
    from enactive.modeling.models.conditioned.config import ConditionedConfig
    from enactive.modeling.models.conditioned.model import ConditionedModel

    tokens = {f"token_{index}": index for index in range(128)}
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel(tokens, unk_token="token_0")),
                                       pad_token="token_0", unk_token="token_0", eos_token="token_1")
    backend = build_understander_backend(backend_name)
    monkeypatch.setattr(type(backend), "load_processor_from_config", lambda self, config: SimpleNamespace(tokenizer=tokenizer))
    text = {
        "vocab_size": 128, "hidden_size": 32, "intermediate_size": 64,
        "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
        "head_dim": 8, "max_position_embeddings": 128,
        "pad_token_id": 0, "bos_token_id": 2, "eos_token_id": 1,
    }
    vision = {"hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1,
              "num_attention_heads": 4, "image_size": 8, "patch_size": 4}
    ids = torch.tensor([[120, 120, 120, 120, 3, 4]])
    image_inputs = {"pixel_values": torch.randn(1, 3, 8, 8)}
    if backend_name in {"qwen3_vl", "qwen3_5"}:
        text["rope_scaling"] = {"rope_type": "default", "mrope_section": [2, 1, 1]}
        qwen_vision = {
            "depth": 1, "hidden_size": 32, "out_hidden_size": 32, "intermediate_size": 64,
            "num_heads": 4, "patch_size": 2, "temporal_patch_size": 2, "spatial_merge_size": 2,
            "num_position_embeddings": 16, "deepstack_visual_indexes": [],
        }
        config_class = Qwen3VLConfig
        if backend_name == "qwen3_5":
            config_class = Qwen35Config
            text.update(
                layer_types=["linear_attention", "full_attention"], linear_conv_kernel_dim=4,
                linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=4, linear_num_value_heads=4,
                rope_parameters={"rope_type": "default", "partial_rotary_factor": 1.0, "mrope_section": [2, 1, 1]},
            )
        vlm = config_class(text_config=text, vision_config=qwen_vision, image_token_id=120, video_token_id=121,
                           vision_start_token_id=118, vision_end_token_id=119)
        ids = torch.tensor([[118, 120, 119, 2, 3, 4]])
        image_inputs = {"pixel_values": torch.randn(4, 24), "image_grid_thw": torch.tensor([[1, 2, 2]])}
    elif backend_name == "gemma3":
        text["layer_types"] = ["sliding_attention", "full_attention"]
        vlm = Gemma3Config(text_config=text, vision_config=vision, mm_tokens_per_image=4,
                          image_token_index=120, boi_token_index=118, eoi_token_index=119)
    else:
        vlm = PaliGemmaConfig(text_config=text, vision_config=vision, projection_dim=32, hidden_size=32,
                             image_token_index=120, pad_token_id=0, bos_token_id=2, eos_token_id=1)
        if backend_name == "paligemma2":
            vlm.text_config = Gemma2Config(**text, sliding_window=64)
    condition_dim = 32 if projector == "identity" else 16
    config = ConditionedConfig(
        dtype="float32", understander_backend=backend_name,
        vlm_config={"backend": backend_name, "vl_config": vlm.to_dict(), "dtype": "float32", "attn_implementation": "eager"},
        conditioned_action_core=action_core, conditioned_condition_source=source, conditioned_condition_projector=projector,
        bridge_config={"vlm_hidden_dim": 32}, num_latent_tokens=2,
        dit_config={"q_former_heads": 2, "q_former_layers": 1, "generator_cfg": {
            "action_dim": 3, "action_horizon": 4, "max_state_dim": 4, "und_embedding_dim": condition_dim,
            "model_dtype": "float32", "state_input_mode": "gen", "num_inference_timesteps": 2,
            "joint_hidden_dim": 16, "joint_num_blocks": 2, "joint_num_attention_heads": 2,
            "joint_attention_head_dim": 8, "joint_time_dim": 8,
            "hidden_size": 8, "input_embedding_dim": 16, "max_num_embodiments": 1,
            "num_target_vision_tokens": 2, "use_vlln": False,
            "diffusion_model_cfg": {
                "attention_head_dim": 8, "cross_attention_dim": condition_dim,
                "num_attention_heads": 2, "num_layers": 2, "output_dim": 8,
                "dropout": 0.0, "final_dropout": False,
                "interleave_self_attention": False, "norm_type": "ada_norm",
                "positional_embeddings": None,
            },
        }},
    )
    model = ConditionedModel(config)
    labels = torch.full_like(ids, -100)
    labels[:, -2:] = ids[:, -2:]
    batch = dict(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels, **image_inputs,
                 action_input=BatchFeature({"action": torch.randn(1, 4, 3), "action_mask": torch.ones(1, 4, 3),
                                           "state": torch.randn(1, 1, 4), "embodiment_id": torch.zeros(1, dtype=torch.long)}),
                 generator_images=torch.randn(1, 2, 3, 8, 8), compute_lm_loss=True)
    if conditioned_branch:
        batch.update(prompt_input_ids=ids[:, :-2], prompt_attention_mask=torch.ones_like(ids[:, :-2]),
                     generator_prompt_only=True)
    output = model(**batch)
    assert torch.isfinite(output["loss_action"])
    assert torch.isfinite(output["loss_lm"]) and output["loss_lm"] > 0
    output["loss"].backward()
    if projector != "identity":
        assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0 for parameter in model.bridge.parameters())
    assert model.understander.get_input_embeddings().weight.grad.abs().sum() > 0
    condition = model.build_understander_condition(input_ids=ids, attention_mask=torch.ones_like(ids), **image_inputs)
    expected_length = 2 if source == "latent_tokens" or projector == "qformer" else ids.shape[1]
    assert condition["understander_condition"].shape == (1, expected_length, condition_dim)


def _write_conditioned_scratch_vlm(path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import (
        GemmaTokenizerFast, PaliGemmaConfig, PaliGemmaForConditionalGeneration,
        PaliGemmaProcessor, SiglipImageProcessor,
    )

    vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3, "<image>": 4, "move": 5}
    tokenizer = GemmaTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="<unk>")),
        pad_token="<pad>", bos_token="<bos>", eos_token="<eos>", unk_token="<unk>",
        additional_special_tokens=["<image>"],
    )
    processor = PaliGemmaProcessor(
        image_processor=SiglipImageProcessor(size={"height": 8, "width": 8}, image_seq_length=4),
        tokenizer=tokenizer,
    )
    config = PaliGemmaConfig(
        text_config={"vocab_size": len(tokenizer), "hidden_size": 32, "intermediate_size": 64,
                     "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 1,
                     "head_dim": 8, "max_position_embeddings": 128, "pad_token_id": 0,
                     "bos_token_id": 1, "eos_token_id": 2},
        vision_config={"hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1,
                       "num_attention_heads": 2, "image_size": 8, "patch_size": 4},
        image_token_index=4, projection_dim=32, hidden_size=32, pad_token_id=0, bos_token_id=1, eos_token_id=2,
    )
    PaliGemmaForConditionalGeneration(config).save_pretrained(path)
    processor.save_pretrained(path)


def _conditioned_scratch_structure(*, action_core, projector):
    generator = {
        "und_embedding_dim": 32 if projector == "identity" else 16,
        "max_state_dim": 4, "model_dtype": "float32", "num_inference_timesteps": 2,
    }
    if action_core == "joint_attention_dit":
        generator.update(joint_hidden_dim=16, joint_num_blocks=1,
                         joint_num_attention_heads=2, joint_time_dim=8)
        return {"generator_cfg": generator}
    generator.update(hidden_size=8, max_num_embodiments=1, num_target_vision_tokens=2, use_vlln=False,
                     diffusion_model_cfg={"num_attention_heads": 2, "attention_head_dim": 8,
                                          "num_layers": 1, "dropout": 0.0, "final_dropout": False,
                                          "interleave_self_attention": False})
    return {"q_former_layers": 1, "q_former_heads": 2, "q_former_dropout": 0.0,
            "generator_cfg": generator}


@pytest.mark.parametrize(("action_core", "saved_pose"), [
    ("cross_attention_dit", False),
    ("cross_attention_dit", None),
    ("joint_attention_dit", True),
])
def test_conditioned_navigation_training_preflight_uses_checkpoint_pose(
    tmp_path, small_component_vision, capsys, action_core, saved_pose,
):
    import yaml
    from cli.app import run
    from enactive.modeling.models.conditioned.model import ConditionedModel

    vlm_path = tmp_path / "vlm"
    _write_conditioned_scratch_vlm(vlm_path)
    output = tmp_path / "policy"
    ConditionedModel.export_init_checkpoint(
        vlm_path=str(vlm_path), output_dir=str(output), device="cpu", torch_dtype=torch.float32,
        action_dim=4, action_horizon=16, conditioned_action_core=action_core,
        conditioned_condition_projector="identity",
        dit_config=_conditioned_scratch_structure(action_core=action_core, projector="identity"),
    )
    config_path = output / "config.json"
    config = json.loads(config_path.read_text())
    if saved_pose is None:
        config.pop("inject_rel_pose_generator")
    else:
        config["inject_rel_pose_generator"] = saved_pose
    config_path.write_text(json.dumps(config))
    restored = ConditionedModel.from_pretrained(output)
    assert restored.config.inject_rel_pose_generator is bool(saved_pose)

    model_path = tmp_path / "model.yaml"
    model_path.write_text(yaml.safe_dump({"model": {
        "model_type": "conditioned", "conditioned_action_core": action_core,
        "conditioned_condition_projector": "identity", "action_dim": 4,
        "visual_memory": {"history": {"num_frames": 1, "views": ["front"], "sampling": {"mode": "latest"}}},
    }}))
    data_path = tmp_path / "data.yaml"
    data_path.write_text(yaml.safe_dump({"action_horizon": 16, "datasets": [
        {"adapter": "habitat_discrete_pose", "path": "datasets/vln", "navigation_task": "vln"},
    ]}))
    result = run([
        "--repo", str(ROOT), "--dry-run", "train", str(model_path), str(data_path),
        "--runtime", "smoke-tiny", "--gpus-per-node", "1", "--init", str(output),
    ])
    captured = capsys.readouterr()
    assert (result != 0) is bool(saved_pose), captured.err
    if saved_pose:
        assert "checkpoint inject_rel_pose_generator=true" in captured.err


@pytest.mark.parametrize("action_core", ["cross_attention_dit", "joint_attention_dit"])
@pytest.mark.parametrize("projector", ["qformer", "mlp", "identity"])
@pytest.mark.parametrize("source", ["understander_hidden_states", "latent_tokens"])
def test_conditioned_yaml_builds_scratch_structure_and_roundtrips(
    tmp_path, small_component_vision, action_core, projector, source,
):
    from types import SimpleNamespace
    import yaml
    from transformers import BatchFeature, HfArgumentParser
    from enactive.core.checkpoint.validate import validate_enactive_checkpoint
    from enactive.modeling.models.conditioned.model import ConditionedModel
    from enactive.training.sft.args import ModelArguments
    from enactive.training.sft.cli_config import load_cli_args_from_yaml

    vlm_path = tmp_path / "vlm"
    _write_conditioned_scratch_vlm(vlm_path)
    yaml_path = tmp_path / "model.yaml"
    yaml_path.write_text(yaml.safe_dump({"model": {
        "model_type": "conditioned", "understander_backend": "paligemma",
        "conditioned_action_core": action_core, "conditioned_condition_projector": projector,
        "conditioned_condition_source": source, "action_dim": 3, "num_latent_tokens": 2,
        "dit_config": _conditioned_scratch_structure(action_core=action_core, projector=projector),
        "bridge_config": {"q_former_num_heads": 4, "q_former_num_layers": 1, "q_former_dropout": 0.0},
    }}))
    (args,) = HfArgumentParser(ModelArguments).parse_args_into_dataclasses(load_cli_args_from_yaml(str(yaml_path)))
    from enactive.training.sft.args import ComponentExportArguments
    export = SimpleNamespace(**vars(args), **vars(ComponentExportArguments(vlm_path=str(vlm_path))))
    kwargs, validation = ConditionedModel.prepare_init_export_contract(
        export, SimpleNamespace(prompt_path=None), action_dim=3, action_horizon=4, torch_dtype=torch.float32,
    )
    output = tmp_path / "policy"
    ConditionedModel.export_init_checkpoint(output_dir=str(output), device="cpu", **kwargs)
    validate_enactive_checkpoint(output, "conditioned", **validation)
    loaded_config = ConditionedModel.prepare_training_load_config(str(output), args, action_horizon=4)
    assert loaded_config.bridge_config["q_former_num_layers"] == 1
    assert loaded_config.bridge_config["vlm_hidden_dim"] == 32
    expected_pose = action_core == "cross_attention_dit"
    assert loaded_config.inject_rel_pose_generator is expected_pose
    gen = loaded_config.dit_config["generator_cfg"]
    assert gen["action_dim"] == 3
    if action_core == "cross_attention_dit":
        assert gen["input_embedding_dim"] == 16
        assert gen["diffusion_model_cfg"]["output_dim"] == 8
        assert gen["diffusion_model_cfg"]["cross_attention_dim"] == gen["und_embedding_dim"]
    else:
        assert gen["joint_attention_head_dim"] == 8
    manifest = json.loads((output / "checkpoint_manifest.json").read_text())
    assert manifest["runtime"]["artifact_stage"] == "initialization"
    model = ConditionedModel.from_pretrained(output, config=loaded_config).eval()
    batch = {
        "input_ids": torch.tensor([[4, 4, 4, 4, 1, 5]]),
        "attention_mask": torch.ones(1, 6, dtype=torch.long),
        "pixel_values": torch.randn(1, 3, 8, 8), "generator_images": torch.randn(1, 2, 3, 8, 8),
        "action_input": BatchFeature({"state": torch.randn(1, 1, 4), "action": torch.randn(1, 4, 3),
                                      "action_mask": torch.ones(1, 4, 3, dtype=torch.bool),
                                      "embodiment_id": torch.zeros(1, dtype=torch.long)}),
        "compute_lm_loss": False,
    }
    torch.manual_seed(23)
    loss = model(**batch)["loss_action"]
    assert torch.isfinite(loss)
    loss.backward()
    assert model.understander.get_input_embeddings().weight.grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.generator.parameters())
    roundtrip = tmp_path / "roundtrip"
    model.config.inject_rel_pose_generator = not expected_pose
    model.save_pretrained(roundtrip)
    restored = ConditionedModel.from_pretrained(roundtrip).eval()
    assert restored.config.inject_rel_pose_generator is not expected_pose
    assert restored.config.bridge_config == loaded_config.bridge_config
    torch.manual_seed(23)
    torch.testing.assert_close(restored(**batch)["loss_action"], loss, rtol=0, atol=0)
    if action_core == "joint_attention_dit" and projector == "mlp" and source == "latent_tokens":
        from safetensors.torch import save_file
        weights = tmp_path / "action_header.safetensors"
        save_file(model.generator.flow_model.state_dict(), weights)
        converted = tmp_path / "converted"
        ConditionedModel.export_init_checkpoint(output_dir=str(converted), device="cpu",
                                               **{**kwargs, "generator_path": str(weights)})
        converted_model = ConditionedModel.from_pretrained(converted)
        for key, tensor in model.generator.state_dict().items():
            torch.testing.assert_close(converted_model.generator.state_dict()[key], tensor, rtol=0, atol=0)
        assert json.loads((converted / "checkpoint_manifest.json").read_text())["runtime"]["artifact_stage"] == "converted_policy"


@pytest.mark.parametrize("field,value", [
    ("dit_config", {"generator_cfg": {"joint_hidden_dim": 24}}),
    ("bridge_config", {"q_former_num_heads": 8}),
    ("num_latent_tokens", 8),
])
def test_conditioned_training_load_rejects_explicit_structure_drift(tmp_path, field, value):
    from types import SimpleNamespace
    from enactive.modeling.models.conditioned.config import ConditionedConfig
    from enactive.modeling.models.conditioned.model import ConditionedModel

    config = ConditionedConfig(conditioned_action_core="joint_attention_dit", num_latent_tokens=2,
                               bridge_config={"vlm_hidden_dim": 32, "q_former_num_heads": 4},
                               dit_config={"generator_cfg": {"joint_hidden_dim": 16}})
    config.save_pretrained(tmp_path)
    with pytest.raises(ValueError, match="conflicts with the checkpoint structure"):
        ConditionedModel.prepare_training_load_config(str(tmp_path), SimpleNamespace(**{field: value}))


def test_conditioned_explicit_component_sources_keep_warm_start(monkeypatch, tmp_path):
    from enactive.modeling.models.conditioned import generator_checkpoint, init_export
    from enactive.modeling.models.conditioned.model import ConditionedModel

    calls = []
    monkeypatch.setattr(generator_checkpoint, "ensure_conditioned_generator_checkpoint", lambda **kw: calls.append(kw))
    monkeypatch.setattr(init_export, "export_conditioned_init", lambda **kw: kw)
    result = ConditionedModel.export_init_checkpoint(
        vlm_path="vlm", output_dir=str(tmp_path / "policy"),
        gr00t_checkpoint="gr00t", depth_anything_checkpoint="depth",
    )
    assert len(calls) == 1 and calls[0]["gr00t_checkpoint"] == "gr00t"
    assert result["generator_path"] == calls[0]["model_name_or_path"]


@pytest.mark.parametrize("field,value", [
    ("dit_config", []), ("bridge_config", "[]"), ("bridge_config", "{bad-json"),
])
def test_conditioned_structure_rejects_nonmapping_configuration(field, value):
    from enactive.modeling.models.conditioned.config import conditioned_structure_mapping

    with pytest.raises(ValueError, match=field):
        conditioned_structure_mapping(value, field=field)


def test_conditioned_scratch_derives_attention_dimensions_from_explicit_widths():
    from transformers import Qwen3VLConfig
    from enactive.modeling.models.conditioned.init_export import build_conditioned_config_dict

    config = build_conditioned_config_dict(
        source_vlm_config=Qwen3VLConfig(text_config={"hidden_size": 40}),
        vlm_path="vlm", prompt_path=None, torch_dtype=torch.float32, device="cpu",
        understander_backend="qwen3_vl", action_dim=7,
        dit_config={"generator_cfg": {"und_embedding_dim": 24, "input_embedding_dim": 80,
                                      "hidden_size": 48}},
    )
    generator = config["dit_config"]["generator_cfg"]
    diffusion = generator["diffusion_model_cfg"]
    assert diffusion["num_attention_heads"] * diffusion["attention_head_dim"] == 80
    assert diffusion["cross_attention_dim"] == 24
    assert diffusion["output_dim"] == 48
    condition_attention = generator["vl_self_attention_cfg"]
    assert condition_attention["num_attention_heads"] * condition_attention["attention_head_dim"] == 24
    assert 40 % config["bridge_config"]["q_former_num_heads"] == 0
    assert 80 % config["dit_config"]["q_former_heads"] == 0


@pytest.mark.parametrize("structure,error", [
    ({"generator_cfg": {"input_embedding_dim": 13, "diffusion_model_cfg": {"num_attention_heads": 2}}}, "divisible"),
    ({"generator_cfg": {"input_embedding_dim": 16, "diffusion_model_cfg": {"num_attention_heads": 2, "attention_head_dim": 4}}}, "must equal"),
    ({"generator_cfg": {"hidden_size": 16, "diffusion_model_cfg": {"output_dim": 32}}}, "hidden_size"),
    ({"generator_cfg": {"und_embedding_dim": 16, "diffusion_model_cfg": {"cross_attention_dim": 32}}}, "cross_attention_dim"),
])
def test_conditioned_scratch_rejects_conflicting_explicit_dimensions(structure, error):
    from transformers import Qwen3VLConfig
    from enactive.modeling.models.conditioned.init_export import build_conditioned_config_dict

    with pytest.raises(ValueError, match=error):
        build_conditioned_config_dict(
            source_vlm_config=Qwen3VLConfig(text_config={"hidden_size": 32}),
            vlm_path="vlm", prompt_path=None, torch_dtype=torch.float32, device="cpu",
            understander_backend="qwen3_vl", dit_config=structure,
        )


@pytest.mark.parametrize("legacy_field", ["dual_action_core", "dreamzero_init_config", "cosmos3_understander_type"])
def test_conditioned_component_config_rejects_retired_internal_fields(legacy_field):
    from enactive.modeling.models.conditioned.config import ConditionedConfig
    from enactive.modeling.models.conditioned.generator_config import ConditionedGeneratorConfig

    with pytest.raises(ValueError, match="Retired internal model field"):
        ConditionedConfig(bridge_config={legacy_field: "old"})
    with pytest.raises(ValueError, match="Retired internal model field"):
        ConditionedGeneratorConfig(**{legacy_field: "old"})
    with pytest.raises(ValueError, match="Retired internal model field"):
        ConditionedGeneratorConfig(generator_cfg={legacy_field: "old"})
    config = ConditionedGeneratorConfig()
    setattr(config, legacy_field, "old")
    with pytest.raises(ValueError, match="Retired internal model field"):
        config.to_dict()


def test_conditioned_component_import_rejects_structural_overrides():
    from transformers import Qwen3VLConfig
    from enactive.modeling.models.conditioned.generator_config import ConditionedGeneratorConfig, default_conditioned_generator_raw
    from enactive.modeling.models.conditioned.init_export import build_conditioned_config_dict

    component = ConditionedGeneratorConfig(generator_cfg=default_conditioned_generator_raw(und_embedding_dim=32, model_dtype="float32"))
    with pytest.raises(ValueError, match=r"dit_config.generator_cfg.hidden_size conflicts"):
        build_conditioned_config_dict(
            source_vlm_config=Qwen3VLConfig(text_config={"hidden_size": 32}),
            vlm_path="vlm", prompt_path=None, torch_dtype=torch.float32, device="cpu",
            understander_backend="qwen3_vl", generator_config=component,
            dit_config={"generator_cfg": {"hidden_size": 2048}},
        )


@pytest.mark.parametrize("state_mode", ["gen", "und", "both"])
@pytest.mark.parametrize("action_core,state_source", [
    ("joint_attention_dit", "observation"),
    ("cross_attention_dit", "query"),
    ("cross_attention_dit", "context"),
])
def test_conditioned_state_routing_changes_real_train_and_sampling_tokens(state_mode, action_core, state_source):
    from transformers import BatchFeature, Qwen3VLConfig
    from enactive.modeling.models.conditioned.assembly import resolve_conditioned_assembly
    from enactive.modeling.models.conditioned.generator_config import ConditionedGeneratorConfig
    from enactive.modeling.models.conditioned.generator_model import _resolve_action_core_strategy
    from enactive.modeling.models.conditioned.init_export import build_conditioned_config_dict, build_joint_attention_conditioned_config_dict

    torch.manual_seed(71)
    structure = _conditioned_scratch_structure(action_core=action_core, projector="mlp")
    if action_core == "cross_attention_dit":
        structure["generator_cfg"]["diffusion_model_cfg"]["num_layers"] = 2
        structure["generator_cfg"]["diffusion_model_cfg"]["interleave_self_attention"] = True
        structure["generator_cfg"]["q_sources"] = ["action"] if state_source == "context" else ["state", "action"]
        structure["generator_cfg"]["kv_sources"] = ["condition", "state"] if state_source == "context" else ["condition"]
    common = dict(source_vlm_config=Qwen3VLConfig(text_config={"hidden_size": 32}), vlm_path="vlm",
                  prompt_path=None, device="cpu", understander_backend="qwen3_vl",
                  action_dim=3, action_horizon=4, dit_config=structure, state_input_mode=state_mode,
                  assembly=resolve_conditioned_assembly(action_core=action_core, condition_projector="mlp"))
    if action_core == "joint_attention_dit":
        payload = build_joint_attention_conditioned_config_dict(**common, understander_torch_dtype=torch.float32,
                                                     generator_torch_dtype=torch.float32)
    else:
        payload = build_conditioned_config_dict(**common, torch_dtype=torch.float32)
    config = ConditionedGeneratorConfig(action_core=action_core, **payload["dit_config"])
    model = _resolve_action_core_strategy(action_core).build_flow_model(config).eval()
    condition = BatchFeature({"nav_embeddings": torch.randn(1, 2, 16), "attention_mask": torch.ones(1, 2)})
    observation = BatchFeature({"vision_tokens": torch.randn(1, 2, 16)})
    state = torch.randn(1, 1, 4)
    inputs = BatchFeature({"state": state, "action": torch.randn(1, 4, 3),
                          "action_mask": torch.ones(1, 4, 3), "embodiment_id": torch.zeros(1, dtype=torch.long)})
    changed = BatchFeature({**inputs, "state": state + 100})
    state_projection = model.obs_proj._obs_proc if action_core == "joint_attention_dit" else model.state_encoder
    state_calls = []
    handle = state_projection.register_forward_hook(lambda module, inputs, outputs: state_calls.append(outputs))
    train_tokens = []
    if action_core == "joint_attention_dit":
        token_handle = model.obs_proj.register_forward_hook(lambda module, inputs, outputs: train_tokens.append(outputs[0]))
        expected_tokens = 2 + int(state_mode != "und")
    else:
        def record_tokens(module, args, kwargs):
            selected = "encoder_hidden_states" if state_source == "context" else "hidden_states"
            train_tokens.append(kwargs[selected])
        token_handle = model.model.register_forward_pre_hook(record_tokens, with_kwargs=True)
        expected_tokens = (2 if state_source == "context" else 4) + int(state_mode != "und")
    torch.manual_seed(13)
    loss = model(condition, observation, inputs)["loss"]
    loss.backward()
    assert torch.isfinite(loss)
    assert train_tokens[-1].shape[1] == expected_tokens
    if state_mode == "und":
        assert not state_calls
        assert all(p.grad is None for p in state_projection.parameters())
    else:
        assert state_calls
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in state_projection.parameters())
    torch.manual_seed(13)
    changed_loss = model(condition, observation, changed)["loss"]
    if state_mode == "und":
        torch.testing.assert_close(changed_loss, loss, rtol=0, atol=0)
    else:
        assert not torch.equal(train_tokens[-1], train_tokens[0])
    torch.manual_seed(29)
    samples = model.get_action(condition, observation, inputs, num_inference_steps=2)["action_pred"]
    torch.manual_seed(29)
    changed_samples = model.get_action(condition, observation, changed, num_inference_steps=2)["action_pred"]
    if state_mode == "und":
        torch.testing.assert_close(changed_samples, samples, rtol=0, atol=0)
    else:
        assert not torch.equal(changed_samples, samples)
    assert all(tokens.shape[1] == expected_tokens for tokens in train_tokens)
    handle.remove()
    token_handle.remove()


def test_portable_component_load_does_not_infer_missing_exact_resume_facts(tmp_path):
    from enactive.core.checkpoint.training_lifecycle import validate_training_checkpoint_precision

    manifest = build_conditioned_generator_component_manifest(
        trajectory_representation="step_delta", action_horizon=4,
    )
    # A portable component remains loadable, but old export dtype metadata is
    # not evidence for its original training parameter/reduction contract.
    manifest["runtime"].update({
        "training_compute_precision": "bf16", "parameter_precision": "bf16", "optimizer_precision": "fp32",
    })
    validate_conditioned_generator_component_manifest(manifest)
    (tmp_path / "component_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="missing precision fields"):
        validate_training_checkpoint_precision(
            tmp_path, compute_precision="bf16", parameter_precision="bf16",
            optimizer_precision="fp32", reduction_precision="fp32",
        )
