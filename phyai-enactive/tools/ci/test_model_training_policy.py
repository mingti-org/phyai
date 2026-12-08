from __future__ import annotations

from enactive.modeling.models.layerwise.components import build_generator_core, generator_core_spec

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import GPT2Config, GPT2LMHeadModel

from enactive.modeling.components.vlm.base import VLMBackend
from enactive.modeling.models.common.training_policy import ModelTrainingPolicy
from enactive.modeling.models.layerwise.model import LayerwiseModel
from enactive.modeling.models.generator.causal_video_action_generator import CausalVideoActionGenerator
from enactive.modeling.models.generator.model import GeneratorModel
from enactive.modeling.models.conditioned.assembly import (
    CONDITIONED_ACTION_CORE_CROSS_ATTENTION_DIT,
    CONDITIONED_CONDITION_PROJECTOR_MLP,
    CONDITIONED_CONDITION_SOURCE_LATENT_TOKENS,
    resolve_conditioned_assembly,
)
from enactive.modeling.models.conditioned.model import ConditionedModel
from enactive.data.common.result import VLADataBuildResult
from enactive.training.sft import train_builder
from enactive.training.sft.model_wiring import configure_model_training
from enactive.training.sft.train_builder import TrainingContext
from enactive.training.sft.vla_collator import VLACoTrainDataCollator


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_understander_rejects_nondefault_flow_training_options(monkeypatch):
    from types import MethodType
    from enactive.modeling.models.common.enactive_base import EnactiveBase
    from enactive.training.sft import model_wiring
    from enactive.training.sft.args import ModelArguments, TrainingRuntimeArguments

    model = SimpleNamespace(config=SimpleNamespace())
    for name in ("set_state_input_mode", "apply_training_overrides", "set_visual_memory_config",
                 "set_geometry_memory_config", "set_cognitive_map_config", "set_discrete_action_classifier_config"):
        setattr(model, name, lambda *args: None)
    model.configure_action_training = MethodType(EnactiveBase.configure_action_training, model)
    monkeypatch.setattr(model_wiring, "load_prompt_adapter", lambda _: SimpleNamespace(
        resolve_runtime=lambda *args, **kwargs: SimpleNamespace(infer_generate=False, context_mix={"none": 1.0}),
    ))
    args = ModelArguments()
    runtime_args = TrainingRuntimeArguments()

    def configure():
        model_wiring.configure_training_model(
            model, args, SimpleNamespace(prompt_path="prompt.py"), runtime_args, key_action_horizon=None,
            visual_memory_config={"type": "native"}, geometry_memory_config={}, cognitive_map_config={},
            resolved_inject_rel_pose_generator=False,
            runtime_context_mix={"none": 1.0}, action_tokenizer_enabled=True,
            generator_overrides=model_wiring.build_generator_overrides(
                args, runtime_args, action_dim=4, use_absolute_trajectory=False,
            ),
        )

    configure()
    runtime_args.loss_yaw_weight = 2.0
    with pytest.raises(ValueError, match="loss_yaw_weight"):
        configure()


def test_model_ready_training_rejects_checkpoint_action_width_before_overrides(monkeypatch):
    from enactive.modeling.models.tiny.config import EnactiveTinyConfig
    from enactive.modeling.models.tiny.model import EnactiveTiny
    from enactive.training.sft.args import ModelArguments, TrainingRuntimeArguments

    model = EnactiveTiny(EnactiveTinyConfig(action_dim=4, action_horizon=4))
    args = ModelArguments(action_dim=6)
    monkeypatch.setattr(train_builder, "resolve_action_dataset_spec", lambda *a, **k: SimpleNamespace(action_horizon=4))
    for name in ("apply_action_dataset_spec_to_args", "log_action_dataset_spec"):
        monkeypatch.setattr(train_builder, name, lambda *a, **k: None)
    monkeypatch.setattr(train_builder, "_resolve_training_data_config", lambda *a: {})
    monkeypatch.setattr(train_builder, "load_enactive_checkpoint_model", lambda *a, **k: model)
    with pytest.raises(ValueError, match="action_dim=4.*action_dim=6"):
        train_builder._build_model_ready_session(
            args, SimpleNamespace(), TrainingRuntimeArguments(objectives={"action": 1.0}, parameter_precision="fp32"), SimpleNamespace(),
            TrainingContext(torch.float32, torch.float32, "fp32", 1, 0, False), model_type="tiny", model_path="existing-checkpoint",
        )
    assert args.action_dim == 6
    assert model.config.action_dim == 4


@pytest.mark.parametrize("generator_core", ["action_flow", "video_action_flow"])
@pytest.mark.parametrize("from_checkpoint", [False, True])
def test_video_vit_distillation_checks_selected_core_before_loading(
    generator_core, from_checkpoint, tmp_path, monkeypatch,
):
    from scripts.entrypoints.train import train_video_vit_distill as entrypoint
    from enactive.modeling.models.layerwise.config import LayerwiseConfig
    from enactive.training.sft.args import ModelArguments

    LayerwiseConfig(generator_core=generator_core).save_pretrained(tmp_path)
    model_args = ModelArguments(
        model_type=None if from_checkpoint else "layerwise",
        generator_core=None if from_checkpoint else generator_core,
    )
    monkeypatch.setattr(entrypoint, "validate_training_init", lambda *args, **kwargs: str(tmp_path))
    loads = []

    class LoadReached(Exception):
        pass

    def load_model(path, **kwargs):
        loads.append((path, kwargs["model_type"]))
        raise LoadReached

    monkeypatch.setattr(entrypoint, "load_enactive_checkpoint_model", load_model)
    expected_error = LoadReached if generator_core == "action_flow" else ValueError
    with pytest.raises(expected_error):
        entrypoint._load_model_and_processor(
            checkpoint=str(tmp_path), requested_model={},
            model_args=model_args, data_args=SimpleNamespace(), torch_dtype=torch.float32,
            action_horizon=2, requested_action_dim=4, traj_repr="step_delta",
            is_teacher=False, runtime_args=SimpleNamespace(parameter_precision_overrides=None),
        )
    assert loads == ([(str(tmp_path), "layerwise")] if generator_core == "action_flow" else [])


@pytest.mark.parametrize("supported", [False, True])
@pytest.mark.parametrize("history", [None, {"num_frames": 3}])
def test_physical_history_requires_declared_model_capability(supported, history):
    from enactive.modeling.models.common.stream_capabilities import EnactiveStreamCapabilities
    from enactive.training.sft.model_wiring import validate_memory_feature_support

    capabilities = EnactiveStreamCapabilities(supports_visual_memory=True, supports_observation_history=supported)
    model = SimpleNamespace(get_stream_capabilities=lambda: capabilities, supports_visual_memory=lambda: True)
    memory = {"type": "video_vit"}
    if history is not None:
        memory["history"] = history
    if history is not None and not supported:
        with pytest.raises(ValueError, match="physical observation history"):
            validate_memory_feature_support(model, visual_memory_config=memory, geometry_memory_config={})
    else:
        validate_memory_feature_support(model, visual_memory_config=memory, geometry_memory_config={})


def test_frame_history_does_not_require_physical_observation_capability():
    from enactive.modeling.models.common.stream_capabilities import EnactiveStreamCapabilities
    from enactive.training.sft.model_wiring import validate_memory_feature_support

    capabilities = EnactiveStreamCapabilities(supports_visual_memory=True)
    model = SimpleNamespace(get_stream_capabilities=lambda: capabilities, supports_visual_memory=lambda: True)
    validate_memory_feature_support(model, visual_memory_config={
        "type": "video_vit", "history": {"num_frames": 10, "views": ["front"], "sampling": {"mode": "frame_ebbinghaus"}},
    }, geometry_memory_config={})


@pytest.mark.parametrize("sampling", [None, "frame_ebbinghaus", {"mode": "frame_ebbinghaus", "k": 3.0}])
def test_navigation_training_requires_model_history_without_data_inference(sampling):
    from enactive.training.sft.args import ModelArguments

    raw = {"datasets": [{"adapter": "habitat_discrete_pose", "path": "unused"}]}
    if sampling is not None:
        raw["understander_sampling"] = sampling
    data_args = SimpleNamespace(understander_memory_size=10)
    with pytest.raises(ValueError, match="visual_memory.history"):
        train_builder._resolve_training_data_config(data_args, SimpleNamespace(raw_config=raw), ModelArguments())
    assert data_args.understander_memory_size == 10


def test_training_rejects_conflicting_model_and_data_history():
    import json

    from enactive.training.sft.args import ModelArguments

    model_args = ModelArguments(visual_memory=json.dumps({"type": "video_vit", "history": {
        "num_frames": 6, "views": ["front"], "sampling": {"mode": "latest", "include_start": False},
    }}))
    data_args = SimpleNamespace(understander_memory_size=10)
    raw = {"understander_sampling": {"mode": "frame_ebbinghaus"},
           "datasets": [{"adapter": "habitat_discrete_pose", "path": "unused"}]}
    with pytest.raises(ValueError, match="understander_sampling is retired"):
        train_builder._resolve_training_data_config(data_args, SimpleNamespace(raw_config=raw), model_args)
    assert data_args.understander_memory_size == 10


@pytest.mark.parametrize("sharing", ["independent", "shared"])
def test_replacement_freezes_only_unused_independent_spatial_parameters(sharing):
    from enactive.modeling.components.vlm.qwen3_vl import Qwen3VLVisualMemoryHost

    model = object.__new__(LayerwiseModel)
    nn.Module.__init__(model)
    model._execution = build_generator_core("action_flow")
    model.config = SimpleNamespace(visual_memory={
        "type": "video_vit", "temporal_attn_mode": "joint_causal_replace",
        "temporal_weight_sharing": sharing, "temporal_attention_every": 1,
    })
    model.understander = nn.Module()
    model.understander.visual = nn.Module()
    block = nn.Module()
    block.attn, block.norm1 = nn.Linear(2, 2), nn.LayerNorm(2)
    block.temporal_attn = nn.Linear(2, 2)
    model.understander.visual.blocks = nn.ModuleList([block])
    model.understander_runtime = SimpleNamespace(
        visual_memory_host=Qwen3VLVisualMemoryHost(model.config.visual_memory),
    )
    model._apply_understander_training_invariants()
    assert all(parameter.requires_grad == (sharing == "shared")
               for module in (block.attn, block.norm1) for parameter in module.parameters())
    assert all(parameter.requires_grad for parameter in block.temporal_attn.parameters())


class _FlowModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.projector = nn.Linear(1, 1)
        self.diffusion = nn.Linear(1, 1)

    def set_trainable_parameters(
        self,
        tune_projector: bool,
        tune_diffusion_model: bool,
    ) -> None:
        self.projector.requires_grad_(tune_projector)
        self.diffusion.requires_grad_(tune_diffusion_model)


class _Generator(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.flow_model = _FlowModel()


def _conditioned_vla_shell(model_class):
    model = object.__new__(model_class)
    nn.Module.__init__(model)
    if model_class is LayerwiseModel:
        model._execution = build_generator_core("action_flow")
        model.training_consumes_generator_images = False
    model.config = SimpleNamespace(visual_memory={"type": "native"})
    model.understander = nn.Linear(1, 1)
    model.generator = _Generator()
    model.bridge = nn.Linear(1, 1)
    return model


def _all_trainable(module: nn.Module) -> bool:
    return all(parameter.requires_grad for parameter in module.parameters())


def _any_trainable(module: nn.Module) -> bool:
    return any(parameter.requires_grad for parameter in module.parameters())


def test_pi_owns_component_trainability() -> None:
    model = _conditioned_vla_shell(LayerwiseModel)

    model.configure_training(
        ModelTrainingPolicy(
            tune_understander=False,
            tune_generator=True,
            tune_bridge=False,
        )
    )

    assert not _any_trainable(model.understander)
    assert _all_trainable(model.generator)


@pytest.mark.parametrize("stream", ["understander", "generator"])
@pytest.mark.parametrize("operation", ["enable", "disable"])
def test_training_policy_propagates_checkpointing_backend_failure(stream, operation, monkeypatch):
    model = _conditioned_vla_shell(ConditionedModel)
    failure = RuntimeError("backend failed to apply checkpointing")

    def fail(*args, **kwargs):
        raise failure

    monkeypatch.setattr(getattr(model, stream), f"gradient_checkpointing_{operation}", fail, raising=False)
    with pytest.raises(RuntimeError) as caught:
        model.configure_training(ModelTrainingPolicy(use_gradient_checkpointing=True))
    assert caught.value is failure


def test_models_declare_whether_training_consumes_generator_images() -> None:
    assert generator_core_spec("action_flow").training_consumes_generator_images is False
    assert ConditionedModel.training_consumes_generator_images is True


@pytest.mark.parametrize(
    ("model_class", "expected"),
    ((LayerwiseModel, False), (ConditionedModel, True)),
)
def test_conditioned_session_builds_collator_from_model_generator_image_contract(
    model_class,
    expected: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = object.__new__(model_class)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(state_input_mode="gen")
    if model_class is LayerwiseModel:
        model._execution = build_generator_core("action_flow")
        model.training_consumes_generator_images = False
    action_spec = SimpleNamespace(
        action_horizon=16,
        key_action_horizon=16,
        trajectory_representation="step_delta",
        use_absolute_trajectory=False,
    )
    prompt_adapter = SimpleNamespace(
        allow_goal_text_labels=False,
        allow_prompt_only_branch_training=False,
        uses_action_tokenizer=False,
        select_context_mix=lambda _: "",
    )

    def no_op(*_, **__) -> None:
        return None

    for name in (
        "sync_prompt_image_slots",
        "apply_action_dataset_spec_to_args",
        "log_action_dataset_spec",
        "normalize_adarms_layout_arg",
        "validate_context_mix_support",
        "validate_memory_feature_support",
        "configure_training_model",
        "apply_model_action_contract",
        "apply_shared_training_features",
        "configure_model_training",
    ):
        monkeypatch.setattr(train_builder, name, no_op)
    monkeypatch.setattr(train_builder, "resolve_requested_action_dim", lambda _: 4)
    monkeypatch.setattr(train_builder, "resolve_action_dataset_spec", lambda *_, **__: action_spec)
    monkeypatch.setattr(train_builder, "load_prompt_adapter", lambda _: prompt_adapter)
    monkeypatch.setattr(train_builder, "build_visual_memory_config", lambda _: {"type": "native"})
    monkeypatch.setattr(train_builder, "build_geometry_memory_config", lambda _: {"enabled": False, "type": "none"})
    monkeypatch.setattr(train_builder, "build_cognitive_map_config", lambda _: {"enabled": False, "type": "none"})
    monkeypatch.setattr(train_builder, "build_generator_overrides", lambda *_, **__: {})
    fallback_processor = object()
    model.understander_processor = fallback_processor
    monkeypatch.setattr(train_builder, "load_enactive_checkpoint_model", lambda *_, **__: model)
    monkeypatch.setattr(train_builder, "try_load_processor", lambda *_, **__: None)
    monkeypatch.setattr(
        train_builder,
        "resolve_training_pose_injection",
        lambda *_, **__: False,
    )
    monkeypatch.setattr(model, "validate_training_action_dim", no_op)
    monkeypatch.setattr(model, "set_action_normalization", no_op)
    monkeypatch.setattr(model, "action_normalization_bounds", lambda: None)
    monkeypatch.setattr(
        train_builder,
        "build_vla_data",
        lambda **_: VLADataBuildResult(
            data_kind="trajectory",
            train_dataset=object(),
            eval_dataset=None,
            norm_stats=None,
            sample_contract="vla",
        ),
    )
    monkeypatch.setattr(train_builder, "checkpoint_policy_text_tokenizer", lambda _: None)
    monkeypatch.setattr(train_builder, "_prepare_checkpoint_metadata", lambda **_: {})
    monkeypatch.setattr(train_builder, "build_vla_dataloaders", lambda **_: (object(), None))
    monkeypatch.setattr(train_builder, "build_understander_action_gradient_router", lambda *_, **__: None)
    monkeypatch.setattr(train_builder, "_trainer_runtime_config", lambda *_, **__: object())
    monkeypatch.setattr(train_builder, "_create_vla_trainer", lambda **kwargs: kwargs["collator"])

    collator = train_builder._build_conditioned_vla_session(
        SimpleNamespace(state_input_mode="gen", discrete_action_classifier_enabled=False),
        SimpleNamespace(
            prompt_path=str(REPO_ROOT / "scripts/configs/prompts/nothink.py"),
            understander_memory_size=10,
            vla_dataset_config_path="unused.yaml",
            dataset_backend="auto",
        ),
        SimpleNamespace(
            objectives={"action": 1.0},
            understander_action_grad_last_n_layers=0,
            tune_vlm=True,
            context_mix="",
            enable_summary=False,
            bridge_diversity_loss_weight=0.0,
            bridge_branch_consistency_loss_weight=0.0,
            expected_global_batch_size=None,
            parameter_precision="bf16",
            parameter_precision_overrides=None,
        ),
        SimpleNamespace(
            output_dir=str(tmp_path / "output"),
            resume_from_checkpoint=None,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=1,
            max_steps=1,
        ),
        TrainingContext(
            torch_dtype=torch.bfloat16,
            compute_dtype=torch.bfloat16,
            compute_precision="bf16",
            world_size=1,
            rank=0,
            is_main_process=False,
        ),
        model_type="test", model_path=str(tmp_path),
    )

    assert isinstance(collator, VLACoTrainDataCollator)
    assert collator.processor is fallback_processor
    assert collator.consume_generator_images is expected
    batch, _ = collator._collate_sample_tensors(
        [
            {
                "generator_images": torch.zeros(1, 2, 3, 4, 4),
                "understander_images": torch.zeros(1, 2, 3, 4, 4),
                "action_input": {
                    "state": torch.zeros(1, 1, 4),
                    "action": torch.zeros(1, 16, 4),
                    "action_mask": torch.ones(1, 16, 4),
                    "embodiment_id": torch.zeros(1, dtype=torch.long),
                },
                "world_state_m": {
                    "generator_state": torch.zeros(4),
                    "understander_state": torch.zeros(4),
                },
            }
        ]
    )
    assert ("generator_images" in batch) is expected


def test_conditioned_lora_keeps_only_adapters_and_latent_embeddings_trainable() -> None:
    class TinyBackend(VLMBackend):
        lora_target_modules = ("c_attn",)

    model = _conditioned_vla_shell(ConditionedModel)
    model.conditioned_assembly = resolve_conditioned_assembly(
        action_core=CONDITIONED_ACTION_CORE_CROSS_ATTENTION_DIT,
        condition_source=CONDITIONED_CONDITION_SOURCE_LATENT_TOKENS,
        condition_projector=CONDITIONED_CONDITION_PROJECTOR_MLP,
    )
    model.understander = GPT2LMHeadModel(
        GPT2Config(
            n_layer=1,
            n_head=1,
            n_embd=8,
            n_positions=8,
            n_ctx=8,
            vocab_size=16,
        )
    )
    model.understander_backend = TinyBackend()
    model.refresh_understander_binding = lambda refresh_generator=False: None

    model.configure_training(
        ModelTrainingPolicy(
            use_understander_lora=True,
            lora_r=2,
            lora_alpha=4,
            lora_dropout=0.0,
            tune_generator=False,
            tune_bridge=True,
        )
    )

    trainable_names = {
        name for name, parameter in model.understander.named_parameters() if parameter.requires_grad
    }
    assert any("lora_A" in name for name in trainable_names)
    assert any("lora_B" in name for name in trainable_names)
    assert model.understander.get_input_embeddings().weight.requires_grad
    assert not _any_trainable(model.generator)
    assert _all_trainable(model.bridge)


def _causal_video_action_generator_shell() -> CausalVideoActionGenerator:
    class DiffusionModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(1, 1)
            self.state_encoder = nn.Linear(1, 1)
            self.action_encoder = nn.Linear(1, 1)
            self.action_decoder = nn.Linear(1, 1)

    generator = object.__new__(CausalVideoActionGenerator)
    nn.Module.__init__(generator)
    generator.model = DiffusionModel()
    generator.text_encoder = nn.Linear(1, 1)
    generator.image_encoder = nn.Linear(1, 1)
    generator.vae = nn.Linear(1, 1)
    generator.config = SimpleNamespace(
        tune_projector=True,
        tune_diffusion_model=True,
        train_architecture="full",
        prior_initialized_modules=[],
    )
    generator.train_architecture = "full"
    generator.defer_lora_injection = False
    generator.lora_rank = 2
    generator.lora_alpha = 2
    generator.lora_target_modules = "linear"
    generator.init_lora_weights = "kaiming"
    return generator


def test_generator_preserves_frozen_encoders_and_records_lora_architecture() -> None:
    model = object.__new__(GeneratorModel)
    nn.Module.__init__(model)
    model.understander = nn.Linear(1, 1)
    model.generator = _causal_video_action_generator_shell()
    model.config = SimpleNamespace(generator_cfg={"config": {}})

    model.configure_training(ModelTrainingPolicy(train_architecture="lora"))
    first_adapter = model.generator.model
    model.configure_training(ModelTrainingPolicy(train_architecture="lora"))

    assert model.generator.model is first_adapter
    assert hasattr(model.generator.model, "peft_config")
    assert not _any_trainable(model.generator.text_encoder)
    assert not _any_trainable(model.generator.image_encoder)
    assert not _any_trainable(model.generator.vae)
    assert model.config.generator_cfg["config"]["train_architecture"] == "lora"
    assert model.config.generator_cfg["config"]["defer_lora_injection"] is False


def test_generator_full_training_selects_diffusion_and_projectors_explicitly() -> None:
    generator = _causal_video_action_generator_shell()

    generator.set_trainable_parameters(tune_projector=True, tune_diffusion_model=False)

    assert not _any_trainable(generator.model.linear)
    assert _all_trainable(generator.model.state_encoder)
    assert _all_trainable(generator.model.action_encoder)
    assert _all_trainable(generator.model.action_decoder)
    assert not _any_trainable(generator.text_encoder)
    assert not _any_trainable(generator.image_encoder)
    assert not _any_trainable(generator.vae)


def test_generator_rejects_compute_precision_that_generator_would_downcast() -> None:
    model = object.__new__(GeneratorModel)
    model.validate_compute_precision("bf16")
    with pytest.raises(ValueError, match="only BF16 compute"):
        model.validate_compute_precision("fp32")


def test_model_wiring_only_projects_policy_and_reports_trainability() -> None:
    class PolicyProbe(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.kept = nn.Linear(1, 1)
            self.frozen = nn.Linear(1, 1)
            self.policy = None

        def configure_training(self, policy: ModelTrainingPolicy) -> None:
            self.policy = policy
            self.kept.requires_grad_(policy.tune_generator)
            self.frozen.requires_grad_(False)

    args = SimpleNamespace(
        tune_vlm=False,
        tune_dit=True,
        tune_bridge=False,
        tune_understander_lora=False,
        lora_r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        freeze_vlm_visual_encoder=False,
        train_architecture="full",
        use_gradient_checkpointing=False,
        gradient_checkpointing_understander=True,
        gradient_checkpointing_generator=True,
    )
    model = PolicyProbe()

    report = configure_model_training(model, args)

    assert model.policy == ModelTrainingPolicy(
        tune_understander=False,
        tune_generator=True,
        tune_bridge=False,
        lora_r=8,
        lora_alpha=16,
        lora_dropout=0.0,
    )
    assert report["trainable_parameters"] == sum(p.numel() for p in model.kept.parameters())
    assert report["trainable_groups"] == {"kept": 2}


def test_lora_checkpoint_reconstruction_fails_fast() -> None:
    class FailingBackend:
        def apply_lora(self, *_args, **_kwargs):
            raise RuntimeError("adapter mismatch")

    model = _conditioned_vla_shell(LayerwiseModel)
    model.understander_backend = FailingBackend()
    config = SimpleNamespace(peft_config={"r": 2})

    with pytest.raises(RuntimeError, match="adapter mismatch"):
        model._apply_lora(config, tag="checkpoint")


def test_wiring_contains_no_model_specific_lora_implementation() -> None:
    source = (REPO_ROOT / "enactive" / "training" / "sft" / "model_wiring.py").read_text(encoding="utf-8")

    assert "target_modules" not in source
    assert "get_peft_model" not in source
    assert "PeftModel" not in source

    trainer_source = (REPO_ROOT / "enactive/training/sft/vla_trainer.py").read_text(encoding="utf-8")
    assert "requires_grad_(" not in trainer_source
    assert "get_peft_model" not in trainer_source


def test_training_policy_is_applied_before_data_and_trainer_creation() -> None:
    source = (REPO_ROOT / "enactive" / "training" / "sft" / "train_builder.py").read_text(encoding="utf-8")
    function_starts = (
        ("def _build_conditioned_vla_session", "def _build_model_ready_session"),
        ("def _build_model_ready_session", "def build_enactive_trainer"),
    )
    for start_marker, end_marker in function_starts:
        body = source[source.index(start_marker) : source.index(end_marker)]
        assert body.index("configure_model_training(") < body.index("build_vla_data(")
        assert body.index("configure_model_training(") < body.index("_create_vla_trainer(")


def test_training_builder_dispatches_by_model_capability_not_family_names() -> None:
    source = (REPO_ROOT / "enactive" / "training" / "sft" / "train_builder.py").read_text(encoding="utf-8")
    body = source[source.index("def build_enactive_trainer") : source.index("def _resume_checkpoint")]
    assert "training_input_strategy" in body
    assert "resolve_enactive_model_class" in body
    for family in ("pi", "dual", "cosmos3", "dreamzero"):
        assert f'"{family}"' not in body


@pytest.mark.parametrize("compute_dtype,parameter_dtype,teacher_dtype", [
    (torch.float32, torch.bfloat16, torch.float32),
    (torch.float32, torch.float16, torch.float32),
    (torch.float32, torch.float32, torch.float32),
    (torch.bfloat16, torch.float32, torch.float32),
    (torch.float16, torch.float32, torch.float32),
    (torch.bfloat16, torch.bfloat16, torch.bfloat16),
    (torch.float16, torch.float16, torch.float16),
])
def test_policy_teacher_load_precision_preserves_its_checkpoint_contract(
    tmp_path, monkeypatch, compute_dtype, parameter_dtype, teacher_dtype,
):
    from enactive.modeling.models.tiny.model import EnactiveTiny

    checkpoint = EnactiveTiny.export_init_checkpoint(
        str(tmp_path / "teacher"), action_dim=3, action_horizon=5,
    )
    prompt = tmp_path / "teacher_prompt.py"
    prompt.write_text("NUM_UNDERSTANDER_IMAGES = 3\n", encoding="utf-8")
    processor = object()
    processor_paths = []

    def load_processor(path, **kwargs):
        processor_paths.append(path)
        return processor

    monkeypatch.setattr(train_builder, "try_load_processor", load_processor)
    validated = []
    student = SimpleNamespace(
        config=SimpleNamespace(model_type="layerwise", action_dim=7, action_horizon=2),
        validate_distillation_teacher=lambda teacher, **kwargs: validated.append((teacher, kwargs)),
    )
    runtime = SimpleNamespace(
        policy_distillation_weight=1.0,
        policy_teacher_checkpoint=checkpoint,
        policy_teacher_prompt_path=str(prompt),
    )
    teacher, actual_processor, actual_prompt, memory, frames = train_builder._load_distillation_teacher(
        runtime, student=student, torch_dtype=parameter_dtype, compute_dtype=compute_dtype,
        is_main_process=False,
    )

    assert teacher.config.model_type == "tiny"
    assert teacher.config.action_dim == 3 and teacher.config.action_horizon == 5
    assert actual_processor is processor and processor_paths == [checkpoint]
    assert actual_prompt == str(prompt) and frames == 3 and memory["type"] == "native"
    assert validated == [(teacher, {"history_num_frames": 3})]
    assert not teacher.training
    assert all(not parameter.requires_grad and parameter.dtype == teacher_dtype
               for parameter in teacher.parameters())
    actions = teacher.get_action(state=[0, 0, 0], goal=[1, 2, 3])["action_pred"]
    assert actions.shape == (1, 5, 3) and actions.dtype == teacher_dtype
    assert not actions.requires_grad and torch.isfinite(actions).all()


@pytest.mark.parametrize("is_teacher", [False, True])
def test_distillation_preserves_nondefault_visual_memory_and_history(tmp_path, monkeypatch, is_teacher):
    import json
    from scripts.entrypoints.train import train_video_vit_distill as entrypoint
    from enactive.training.sft.args import ModelArguments, TrainingRuntimeArguments

    class DistillationModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(()))
            self.config = SimpleNamespace()

        def prepare_understander_processor_for_visual_memory(self, processor, *, visual_memory, num_frames, logger):
            self.processor_memory = visual_memory
            self.processor_frames = num_frames

        def set_state_input_mode(self, mode):
            self.state_mode = mode

        def set_visual_memory_config(self, value):
            self.config.visual_memory = value

        def validate_training_action_dim(self, width):
            assert width == 4

        def configure_action_data(self, **kwargs):
            self.action_data = kwargs

        def configure_action_training(self, overrides):
            self.overrides = overrides

    model = DistillationModel()
    args = ModelArguments(
        model_type="layerwise", generator_core="action_flow", action_dim=4,
        visual_memory=json.dumps({"type": "video_vit", "history": {"num_frames": 7}}),
        video_vit_temporal_attn_mode="same_patch",
        video_vit_cross_frame_bias_start=-3.0,
        video_vit_cross_frame_bias_hold_steps=12,
        video_vit_cross_frame_bias_warmup_steps=34,
    )
    monkeypatch.setattr(entrypoint, "validate_training_init", lambda *a, **k: str(tmp_path))
    load_calls = []
    def load(path, **kwargs):
        load_calls.append(kwargs)
        return model
    monkeypatch.setattr(entrypoint, "load_enactive_checkpoint_model", load)
    processor = object()
    monkeypatch.setattr(entrypoint.AutoProcessor, "from_pretrained", lambda *a, **k: processor)
    actual_model, actual_processor, memory = entrypoint._load_model_and_processor(
            checkpoint=str(tmp_path), requested_model={},
        model_args=args, data_args=SimpleNamespace(prompt_path="prompt.py", understander_memory_size=2),
        torch_dtype=torch.float32, action_horizon=16, requested_action_dim=4,
        traj_repr="chunk_anchor", is_teacher=is_teacher,
        runtime_args=TrainingRuntimeArguments(),
    )
    assert actual_model is model and actual_processor is processor
    assert model.processor_frames == 7
    assert memory["history"]["num_frames"] == 7
    assert memory["temporal_attn_mode"] == "same_patch"
    assert memory["cross_frame_bias_start"] == -3.0
    assert memory["cross_frame_bias_hold_steps"] == 12
    assert memory["cross_frame_bias_warmup_steps"] == 34
    assert model.processor_memory == model.config.visual_memory == memory
    assert load_calls[0]["action_horizon"] == 16
    assert model.action_data["trajectory_representation"] == "chunk_anchor"
    assert model.overrides["enable_relative_aux_abs_loss"] is False
    assert model.weight.requires_grad is (not is_teacher)
    assert model.training is (not is_teacher)
