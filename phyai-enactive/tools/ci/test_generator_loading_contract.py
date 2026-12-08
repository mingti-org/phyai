from __future__ import annotations

import ast
from pathlib import Path

import pytest

from enactive.core.checkpoint.loading import validate_checkpoint_loading_info

ROOT = Path(__file__).resolve().parents[2]



def _load_mask_builder():
    path = ROOT / "enactive/modeling/models/generator/causal_video_action_generator.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_build_dit_step_mask"
    )
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias("annotations")], level=0), function],
        type_ignores=[],
    )
    namespace: dict[str, object] = {}
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace["_build_dit_step_mask"]


def test_inference_step_mask_uses_active_schedule_length() -> None:
    build_mask = _load_mask_builder()
    assert build_mask(4, 8) == [True, True, True, True]
    assert build_mask(4, 2) == [True, False, False, True]
    assert build_mask(3, 1) == [True, False, False]
    with pytest.raises(ValueError, match="positive integer"):
        build_mask(0, 1)


def test_generator_does_not_restore_fixed_sixteen_step_schedule() -> None:
    source = (
        ROOT / "enactive/modeling/models/generator/causal_video_action_generator.py"
    ).read_text(encoding="utf-8")
    assert "self.num_inference_steps = 16" not in source
    assert "self.num_inference_timesteps = int(config.num_inference_timesteps)" in source
    assert "sample_scheduler.set_timesteps(\n            self.num_inference_timesteps" in source
    assert "sample_scheduler_action.set_timesteps(\n            self.num_inference_timesteps" in source

    config_source = (
        ROOT / "enactive/modeling/models/generator/backbone_config.py"
    ).read_text(encoding="utf-8")
    config_tree = ast.parse(config_source)
    config_class = next(
        node
        for node in config_tree.body
        if isinstance(node, ast.ClassDef) and node.name == "CausalVideoActionGeneratorConfig"
    )
    field_node = next(
        node
        for node in config_class.body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "num_inference_timesteps"
    )
    assert isinstance(field_node.value, ast.Call)
    defaults = {
        keyword.arg: ast.literal_eval(keyword.value)
        for keyword in field_node.value.keywords
        if keyword.arg == "default"
    }
    assert defaults == {"default": 4}


def test_loading_info_is_strict_by_default() -> None:
    with pytest.raises(RuntimeError, match="missing=.*generator.weight"):
        validate_checkpoint_loading_info({"missing_keys": ["generator.weight"]})
    with pytest.raises(RuntimeError, match="unexpected=.*obsolete.weight"):
        validate_checkpoint_loading_info({"unexpected_keys": ["obsolete.weight"]})
    with pytest.raises(RuntimeError, match="mismatched"):
        validate_checkpoint_loading_info({"mismatched_keys": [("generator.weight", (2,), (3,))]})


def test_loading_info_requires_explicit_allowlists() -> None:
    validate_checkpoint_loading_info(
        {
            "missing_keys": ["generator.cache.position"],
            "unexpected_keys": ["generator.derived.index"],
            "mismatched_keys": [("generator.head", (2,), (3,))],
        },
        allowed_missing_patterns=(r"generator\.cache\.position",),
        allowed_unexpected_patterns=(r"generator\.derived\.index",),
        allow_mismatched_sizes=True,
    )


def test_from_pretrained_delegates_to_transformers_streaming_loader() -> None:
    source = (ROOT / "enactive/modeling/models/generator/model.py").read_text(encoding="utf-8")
    method_source = source[
        source.index("    def from_pretrained("):
        source.index("    # ----------------------------------------------------------------- forward")
    ]
    assert "super().from_pretrained(" in method_source
    assert "output_loading_info=True" in method_source
    assert "validate_checkpoint_loading_info(" in method_source
    assert "state_dict.update(" not in method_source
    assert "load_file(" not in method_source


@pytest.fixture
def tiny_generator_spec(monkeypatch):
    """Keep the native Wan action/state heads; avoid multi-billion encoder fixtures."""
    import torch
    from enactive.modeling.models.common.component_factory import build_component
    from enactive.modeling.models.generator.component_registry import register_generator_component_types
    from enactive.modeling.models.generator import causal_video_action_generator

    register_generator_component_types()
    encoder_types = {"wan_text_encoder", "wan_image_encoder", "wan_video_vae", "wan_video_vae_38"}
    monkeypatch.setattr(
        causal_video_action_generator, "build_component",
        lambda spec: torch.nn.Linear(1, 1)
        if spec["component_type"] in encoder_types else build_component(spec),
    )
    return {
        "action_dim": 32,
        "generator_cfg": {
            "component_type": "causal_video_action_generator",
            "config": {
                "component_type": "causal_video_action_generator_config",
                "action_dim": 32,
                "num_frames": 5,
                "train_architecture": "full",
                "diffusion_model_cfg": {
                    "component_type": "causal_wan_model",
                    "dim": 16, "ffn_dim": 32, "freq_dim": 16, "text_dim": 8,
                    "in_dim": 16, "out_dim": 16, "num_heads": 2, "num_layers": 1,
                    "frame_seqlen": 1,
                    "max_state_dim": 10, "hidden_size": 12, "text_len": 7,
                    "concat_first_frame_latent": False, "num_action_per_block": 4,
                },
                "text_encoder_cfg": {"component_type": "wan_text_encoder", "dim": 8},
                "image_encoder_cfg": {"component_type": "wan_image_encoder"},
                "vae_cfg": {"component_type": "wan_video_vae"},
            },
        },
    }


@pytest.mark.parametrize("action_dim,state_dim", [(6, 10), (12, 18)])
def test_generator_configured_dimensions_reach_heads_normalizer_and_reload(
    tiny_generator_spec, tmp_path, action_dim, state_dim,
):
    import numpy as np
    import torch
    from enactive.modeling.models.generator import GeneratorConfig, GeneratorModel
    from enactive.modeling.models.generator.init_export import retarget_generator_init_config

    tiny_generator_spec["generator_cfg"]["config"]["diffusion_model_cfg"]["max_state_dim"] = state_dim
    tiny_generator_spec.update(compute_dtype="bfloat16", embodiment_tag="agibot")
    spec = retarget_generator_init_config(
        tiny_generator_spec, action_dim=action_dim, action_horizon=4,
    )
    model = GeneratorModel(GeneratorConfig(**spec), _skip_component_loading=True)
    state, _ = model.input_normalizer._compose_raw_state({"state": np.ones(3)})
    assert state.shape == (1, 1, state_dim)
    assert model.input_normalizer.max_length == 7
    caches = model.generator._create_crossattn_caches(1, torch.float32, torch.device("cpu"))
    assert all(cache[0].shape == (2, 1, 7, 2, 8) for cache in caches)

    native = model.generator.model
    ids = torch.zeros(1, dtype=torch.long)
    encoded_state = native.state_encoder(torch.tensor(state, dtype=torch.float32), ids)
    encoded_action = native.action_encoder.W1(torch.randn(1, 4, action_dim), ids)
    prediction = native.action_decoder(encoded_action + encoded_state, ids)
    assert prediction.shape == (1, 4, action_dim)
    prediction.square().mean().backward()
    assert native.action_encoder.W1.W.grad is not None
    assert native.state_encoder.layer1.W.grad is not None

    model.save_pretrained(tmp_path)
    restored = GeneratorModel.from_pretrained(tmp_path)
    assert restored.generator.model.action_dim == action_dim
    assert restored.compute_dtype is torch.bfloat16
    assert restored.input_normalizer.embodiment == "agibot"
    assert restored.input_normalizer.max_state_dim == state_dim
    assert restored.input_normalizer.max_length == 7
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], tensor, rtol=0, atol=0)


def test_online_and_direct_sampling_share_normalization_and_output_validation(
    tiny_generator_spec, monkeypatch,
):
    import numpy as np
    import torch
    from transformers import BatchFeature
    from enactive.modeling.models.generator import GeneratorConfig, GeneratorModel
    from enactive.modeling.models.generator.init_export import retarget_generator_init_config

    spec = retarget_generator_init_config(tiny_generator_spec, action_dim=6, action_horizon=4)
    model = GeneratorModel(GeneratorConfig(**spec), _skip_component_loading=True)
    inputs = {
        "text": np.ones((1, 2), dtype=np.int64),
        "images": np.zeros((1, 1, 3, 4, 4), dtype=np.uint8),
        "action": np.arange(24, dtype=np.float64).reshape(1, 4, 6),
    }
    calls = []

    def sample(understander_output, generator_input, latent_video=None):
        assert understander_output["understander_features"].shape == (1, 1, 0)
        assert generator_input["text"].dtype == torch.int64
        assert generator_input["action"].dtype == model.generator.dtype
        calls.append(latent_video)
        offset = 0 if latent_video is None else latent_video.sum()
        return BatchFeature({"action_pred": generator_input["action"] * 2 + offset})

    monkeypatch.setattr(model.generator, "lazy_joint_video_action", sample)
    expected = torch.from_numpy(inputs["action"]).float() * 2
    online = model.infer_policy(inputs)
    torch.testing.assert_close(online["action_pred"], expected, rtol=0, atol=0)
    latent = torch.tensor([5.0])
    direct = model.lazy_joint_video_action(inputs, latent_video=latent)
    torch.testing.assert_close(direct["action_pred"], expected + 5, rtol=0, atol=0)
    assert calls[0] is None and calls[1] is latent

    monkeypatch.setattr(
        model.generator, "lazy_joint_video_action",
        lambda *args, **kwargs: BatchFeature({"action_pred": torch.zeros(1, 3, 6)}),
    )
    with pytest.raises(ValueError, match="action_horizon"):
        model.infer_policy(inputs)


def test_registered_generator_sharding_preserves_its_actual_attention_blocks(tiny_generator_spec):
    from enactive.modeling.models.common.component_factory import build_component

    model = build_component(tiny_generator_spec["generator_cfg"]["config"]["diffusion_model_cfg"])
    no_split = set(model._get_no_split_modules("auto"))
    block_types = {type(block).__name__ for block in model.blocks}
    assert block_types <= no_split
    assert no_split <= {type(module).__name__ for module in model.modules()}


@pytest.mark.parametrize("concatenate", [False, True])
@pytest.mark.parametrize("deferred", [False, True])
def test_adapted_prior_lora_trains_new_modules_and_strictly_reloads(
    tiny_generator_spec, tmp_path, monkeypatch, concatenate, deferred,
):
    """Actual DiT LoRA updates and checkpoint recovery retain adapted interfaces."""
    import json

    from peft.utils.other import ModulesToSaveWrapper
    from safetensors.torch import load_file, save_file
    import torch

    from enactive.modeling.models.common.training_policy import ModelTrainingPolicy
    from enactive.modeling.models.generator import GeneratorConfig, GeneratorModel
    from enactive.modeling.models.generator import causal_video_action_generator
    from enactive.modeling.models.generator.causal_video_dit import CausalWanModel
    from enactive.modeling.models.generator.checkpoint_loading import load_diffusion_prior
    from enactive.modeling.models.generator.init_export import retarget_generator_init_config

    monkeypatch.setenv("ATTENTION_BACKEND", "torch")
    torch.manual_seed(71)
    inner = tiny_generator_spec["generator_cfg"]["config"]
    inner.update(train_architecture="lora", defer_lora_injection=deferred, lora_rank=2, lora_alpha=2)
    inner["text_encoder_cfg"]["dim"] = 12
    inner["image_encoder_cfg"]["clip_arch"] = "vit_l_14"
    target_z = 48 if concatenate else 16
    inner["vae_cfg"]["component_type"] = "wan_video_vae_38" if target_z == 48 else "wan_video_vae"
    diffusion = inner["diffusion_model_cfg"]
    diffusion.update(model_type="i2v" if concatenate else "ti2v", dim=24, ffn_dim=32,
                     frame_seqlen=4, text_len=3, concat_first_frame_latent=concatenate)
    for name in ("in_dim", "out_dim", "text_dim"):
        diffusion.pop(name)
    spec = retarget_generator_init_config(tiny_generator_spec, action_dim=6, action_horizon=4)
    source_spec = dict(spec["generator_cfg"]["config"]["diffusion_model_cfg"])
    source_spec.pop("component_type")
    source_z = 16 if concatenate else 48
    source_spec.update(in_dim=source_z * 2 + 4 if concatenate else source_z,
                       out_dim=source_z, text_dim=8, clip_dim=1280)
    source = CausalWanModel(**source_spec)
    source_state = {name: tensor for name, tensor in source.state_dict().items()
                    if not name.startswith(("state_encoder.", "action_encoder.", "action_decoder."))}
    if not concatenate:
        source_state = {name: tensor for name, tensor in source_state.items()
                        if not name.startswith("img_emb.")
                        and not any(part in name for part in (".k_img.", ".v_img.", ".norm_k_img."))}
    prior_path = tmp_path / "prior.safetensors"
    save_file(source_state, str(prior_path))
    calls = []

    def import_prior(generator, **kwargs):
        calls.append(True)
        return load_diffusion_prior(generator.model, load_file(str(prior_path)))

    monkeypatch.setattr(causal_video_action_generator, "load_wan_component_weights", import_prior)
    model = GeneratorModel(GeneratorConfig(**spec))
    initialized = model.generator.config.prior_initialized_modules
    assert {"patch_embedding", "head.head", "text_embedding.0", "img_emb"} <= set(initialized)
    assert model.config.generator_cfg["config"]["prior_initialized_modules"] == initialized
    model.configure_training(ModelTrainingPolicy(train_architecture="lora", use_gradient_checkpointing=False))
    model.configure_training(ModelTrainingPolicy(train_architecture="lora", use_gradient_checkpointing=False))
    native = model.generator.model.get_base_model()
    for name in initialized:
        module = native.get_submodule(name)
        assert isinstance(module, ModulesToSaveWrapper)
        assert not any(parameter.requires_grad for parameter in module.original_module.parameters())
        assert all(parameter.requires_grad for parameter in module.modules_to_save["default"].parameters())
    assert not native.blocks[0].self_attn.q.base_layer.weight.requires_grad
    torch.testing.assert_close(native.blocks[0].self_attn.q.base_layer.weight,
                               source_state["blocks.0.self_attn.q.weight"], rtol=0, atol=0)
    before = {name: parameter.detach().clone() for name, parameter in native.named_parameters()}
    latents = torch.randn(1, target_z, 2, 3, 3)
    inputs = dict(timestep=torch.ones(1, 2), timestep_action=torch.ones(1, 4),
                  context=torch.randn(1, 3, 12), seq_len=8,
                  y=torch.randn(1, target_z + 4, 2, 3, 3), clip_feature=torch.randn(1, 257, 1024),
                  clean_x=latents, action=torch.randn(1, 4, 6), state=torch.randn(1, 1, 10),
                  embodiment_id=torch.zeros(1, dtype=torch.long))
    optimizer = torch.optim.SGD((p for p in native.parameters() if p.requires_grad), lr=0.02)
    for _ in range(2):
        optimizer.zero_grad()
        video, action = native(latents, **inputs)
        ((video.float() - 1).square().mean() + (action.float() - 1).square().mean()).backward()
        optimizer.step()
    for name in initialized:
        parameters = dict(native.get_submodule(name).named_parameters())
        active = [(f"{name}.{key}", value) for key, value in parameters.items() if key.startswith("modules_to_save.default.")]
        assert any(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                   and parameter.grad.abs().sum() > 0 for _, parameter in active), name
        assert any(not torch.equal(parameter, before[key]) for key, parameter in active), name
    assert any("lora_" in name and not torch.equal(parameter, before[name])
               for name, parameter in native.named_parameters())
    for name, parameter in native.named_parameters():
        if not parameter.requires_grad:
            torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)

    checkpoint = tmp_path / "checkpoint"
    model.save_pretrained(checkpoint)
    serialized = json.loads((checkpoint / "config.json").read_text())
    assert serialized["generator_cfg"]["config"]["prior_initialized_modules"] == initialized
    restored = GeneratorModel.from_pretrained(checkpoint)
    assert len(calls) == 1  # Full checkpoint restore must not re-import a prior.
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], tensor, rtol=0, atol=0)
    with torch.no_grad():
        expected = native(latents, **inputs)
        actual = restored.generator.model.get_base_model()(latents, **inputs)
    for actual_tensor, expected_tensor in zip(actual, expected, strict=True):
        torch.testing.assert_close(actual_tensor, expected_tensor, rtol=0, atol=0)

    weights_path = checkpoint / "model.safetensors"
    weights = load_file(str(weights_path))
    missing = "generator.model.base_model.model.patch_embedding.modules_to_save.default.weight"
    del weights[missing]
    save_file(weights, str(weights_path), metadata={"format": "pt"})
    with pytest.raises(RuntimeError, match="missing=.*patch_embedding"):
        GeneratorModel.from_pretrained(checkpoint)


def test_source_only_unused_fields_are_removed_before_native_component_loading(tiny_generator_spec):
    import torch
    from enactive.modeling.models.common.component_factory import build_component
    from enactive.modeling.models.generator.backbone_config import CausalVideoActionGeneratorConfig
    from tools.dreamzero.checkpoint_import import _convert_source_component_specs

    spec = tiny_generator_spec["generator_cfg"]["config"]["diffusion_model_cfg"]
    source = dict(spec, _target_="upstream.CausalWanModel", num_registers=8, max_num_embodiments=32)
    source.pop("component_type")
    converted = _convert_source_component_specs({
        "_target_": "upstream.WANPolicyHeadConfig", "max_num_embodiments": 32,
        "diffusion_model_cfg": source,
    })
    assert "max_num_embodiments" not in converted
    assert "num_registers" not in converted["diffusion_model_cfg"]
    assert "max_num_embodiments" not in converted["diffusion_model_cfg"]
    config = build_component(converted)
    torch.manual_seed(17)
    imported = build_component(config.diffusion_model_cfg)
    torch.manual_seed(17)
    native = build_component(spec)
    assert imported.action_encoder.num_embodiments == 1
    for name, tensor in native.state_dict().items():
        torch.testing.assert_close(imported.state_dict()[name], tensor, atol=0, rtol=0)
    assert "max_num_embodiments" not in native.config and "num_registers" not in native.config
    for name in ("max_num_embodiments", "num_registers"):
        with pytest.raises(TypeError, match=name):
            build_component(dict(spec, **{name: 2}))
    with pytest.raises(ValueError, match="Unsupported generator configuration fields.*max_num_embodiments"):
        CausalVideoActionGeneratorConfig(max_num_embodiments=2)


@pytest.mark.parametrize("global_enabled,stream_enabled", [(False, True), (True, False), (True, True)])
def test_generator_runtime_can_disable_checkpointing(tiny_generator_spec, global_enabled, stream_enabled):
    from enactive.modeling.models.generator import GeneratorConfig, GeneratorModel
    from enactive.modeling.models.generator.init_export import retarget_generator_init_config
    from enactive.modeling.models.common.training_policy import ModelTrainingPolicy

    spec = retarget_generator_init_config(tiny_generator_spec, action_dim=6, action_horizon=4)
    model = GeneratorModel(GeneratorConfig(**spec), _skip_component_loading=True)
    model.configure_training(ModelTrainingPolicy(
        use_gradient_checkpointing=global_enabled,
        gradient_checkpointing_generator=stream_enabled,
    ))
    expected = global_enabled and stream_enabled
    assert model.generator.use_gradient_checkpointing is expected
    assert model.generator.config.use_gradient_checkpointing is expected
    assert model.config.generator_cfg["config"]["use_gradient_checkpointing"] is expected


@pytest.mark.parametrize("storage,override,expected", [
    ("float32", None, "float32"),
    ("bfloat16", None, "bfloat16"),
    ("float16", None, "float16"),
    ("float32", "bf16", "bfloat16"),
    ("bfloat16", "fp32", "float32"),
])
def test_generator_export_uses_parameter_precision_not_compute_dtype(
    tiny_generator_spec, tmp_path, storage, override, expected,
):
    import torch
    from types import SimpleNamespace
    from enactive.modeling.models.generator import GeneratorModel

    tokenizer_dir = tmp_path / "tokenizer"
    tokenizer_dir.mkdir()
    (tokenizer_dir / "spiece.model").write_bytes(b"tokenizer asset")
    tiny_generator_spec.pop("action_dim")
    generator = tiny_generator_spec["generator_cfg"]
    generator.pop("component_type")
    inner = generator["config"]
    for field in ("component_type", "action_dim", "train_architecture"):
        inner.pop(field)
    inner.update(target_video_height=16, target_video_width=32, num_frame_per_block=2)
    diffusion = inner["diffusion_model_cfg"]
    for field in ("component_type", "frame_seqlen", "in_dim", "out_dim", "text_dim"):
        diffusion.pop(field)
    model_args = SimpleNamespace(
        generator_init_config=tiny_generator_spec,
        generator_tokenizer_path=str(tokenizer_dir), generator_wan22_dir=None,
        generator_skip_weights=True, init_export_max_shard_size="5GB",
        compute_dtype="bfloat16", embodiment_tag="agibot",
    )
    kwargs, _ = GeneratorModel.prepare_init_export_contract(
        model_args, None, action_dim=6, action_horizon=4,
        torch_dtype=getattr(torch, storage),
        runtime_args=SimpleNamespace(parameter_precision_overrides={"generator": override} if override else {}),
    )
    exported = tmp_path / "export"
    GeneratorModel.export_init_checkpoint(output_dir=str(exported), **kwargs)
    from copy import deepcopy
    from enactive.core.checkpoint.training_init import validate_training_init
    request = {"model_type": "generator", "action_dim": 6, "generator_init_config": tiny_generator_spec}
    validate_training_init(exported, request, {"action_horizon": 4})
    changed = deepcopy(request)
    changed["generator_init_config"]["generator_cfg"]["config"]["diffusion_model_cfg"]["num_layers"] += 1
    with pytest.raises(ValueError, match=r"generator_init_config.*diffusion_model_cfg.num_layers"):
        validate_training_init(exported, changed, {"action_horizon": 4})
    for request_fn in (lambda spec: validate_training_init(exported, {"generator_init_config": spec}),
                       lambda spec: GeneratorModel.prepare_init_export_contract(
                           SimpleNamespace(**{**vars(model_args), "generator_init_config": spec}), None,
                           action_dim=6, action_horizon=4, torch_dtype=torch.float32)):
        nested_source = deepcopy(tiny_generator_spec)
        nested_source["generator_cfg"]["config"]["text_encoder_cfg"]["text_encoder_pretrained_path"] = "/old/umt5"
        with pytest.raises(ValueError, match="text_encoder_pretrained_path belongs to checkpoint preparation"):
            request_fn(nested_source)
    restored = GeneratorModel.from_pretrained(exported, dtype="auto")
    assert {parameter.dtype for parameter in restored.parameters()} == {getattr(torch, expected)}
    backbone = restored.config.generator_cfg["config"]
    assert backbone["train_architecture"] == "full"
    assert backbone["use_gradient_checkpointing"] is backbone["tune_diffusion_model"] is backbone["tune_projector"] is True
    assert backbone["diffusion_model_cfg"]["action_dim"] == restored.config.action_dim == 6
    assert backbone["diffusion_model_cfg"]["frame_seqlen"] == 2
    assert backbone["diffusion_model_cfg"]["num_frame_per_block"] == 2
    assert restored.config.tokenizer_path == "."
    assert restored.config.embodiment_tag == restored.input_normalizer.embodiment == "agibot"
    assert Path(restored.input_normalizer.tokenizer_path).resolve() == exported.resolve()
    assert (exported / "spiece.model").read_bytes() == b"tokenizer asset"


def test_generator_export_rejects_ignored_template_fields(tmp_path):
    from enactive.modeling.models.generator.init_export import export_generator_init

    with pytest.raises(ValueError, match="Unknown generator_init_config fields.*hidden_sze"):
        export_generator_init(output_dir=str(tmp_path), init_config={"hidden_sze": 12})


def test_generator_prompt_padding_is_per_sample_and_vae_placement_preserves_weights():
    import torch
    from types import SimpleNamespace
    from enactive.modeling.models.generator.causal_video_action_generator import CausalVideoActionGenerator

    features = torch.ones(2, 7, 4)
    generator = SimpleNamespace(text_encoder=lambda *args: features, vae=torch.nn.Linear(2, 2))
    generator.vae.weight.data.fill_(1.00321)
    before = generator.vae.weight.detach().clone()
    mask = torch.tensor([[1, 1, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 0, 0]])
    encoded = CausalVideoActionGenerator.encode_prompt(generator, torch.zeros_like(mask), mask)
    torch.testing.assert_close(encoded, features.to(torch.bfloat16) * mask[..., None], rtol=0, atol=0)
    CausalVideoActionGenerator._ensure_vae_on_device(generator, features)
    torch.testing.assert_close(generator.vae.weight, before, rtol=0, atol=0)
