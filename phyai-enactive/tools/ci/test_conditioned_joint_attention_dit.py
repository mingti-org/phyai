from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from itertools import product
import json

import numpy as np
from safetensors.torch import save_file
import torch
import torch.nn.functional as F
from transformers import BatchFeature
import yaml
import pytest

from cli.commands.psi0 import _python
from cli.commands.ckpt import _checkpoint_summary
from cli.commands.config import _summarize_yaml
from cli.app import build_parser
from enactive.core.common.training_rng import make_training_rng_key, training_rng_seed
from enactive.modeling.models.common.flow_matching_config import FlowmatchingGeneratorConfig
from enactive.modeling.models.common.enactive_base import EnactiveBase
from enactive.core.checkpoint.policy_normalization import PolicyNormalizer
from enactive.modeling.models.common.policy_runtime import (
    build_default_policy_inputs,
    configure_default_policy_input_runtime,
    decode_default_policy_actions,
    encode_default_policy_action_prefix,
    infer_default_policy,
)
from enactive.modeling.models.conditioned.joint_attention_dit import (
    JointAttentionFlowMatchingGenerator,
    JointAttentionDiT,
)
from enactive.modeling.models.conditioned.assembly import (
    CONDITIONED_ACTION_CORE_CROSS_ATTENTION_DIT,
    CONDITIONED_ACTION_CORE_JOINT_ATTENTION_DIT,
    CONDITIONED_CONDITION_PROJECTOR_IDENTITY,
    CONDITIONED_CONDITION_PROJECTOR_MLP,
    CONDITIONED_CONDITION_PROJECTOR_QFORMER,
    CONDITIONED_CONDITION_SOURCE_LATENT_TOKENS,
    CONDITIONED_CONDITION_SOURCE_UNDERSTANDER_HIDDEN_STATES,
    resolve_conditioned_assembly,
)
from enactive.modeling.models.conditioned.generator_config import ConditionedGeneratorConfig
from enactive.modeling.models.conditioned.generator_model import ConditionedGenerator
from enactive.modeling.models.conditioned.generator_model import _resolve_action_core_strategy
from enactive.modeling.models.conditioned.config import ConditionedConfig
from enactive.modeling.models.conditioned.model import ConditionedModel
from enactive.modeling.models.conditioned.q_former import QFormerProjector
from enactive.core.common.dtype import apply_parameter_precision_overrides
from enactive.training.sft.precision import validate_model_parameter_precision
from tools.psi0.checkpoint import verify_converted_checkpoint
from tools.psi0.convert_checkpoint import _load_run_contract


def _generator_fields(*, num_blocks: int = 6, rtc_delay: int = 0) -> dict:
    return dict(
        action_dim=4,
        action_horizon=3,
        max_state_dim=4,
        und_embedding_dim=8,
        num_timestep_buckets=1000,
        num_inference_timesteps=10,
        state_input_mode="gen",
        joint_hidden_dim=16,
        joint_num_blocks=num_blocks,
        joint_num_attention_heads=2,
        joint_attention_head_dim=8,
        joint_time_dim=8,
        rtc_training_max_delay_steps=rtc_delay,
    )


def _config(**kwargs) -> FlowmatchingGeneratorConfig:
    return FlowmatchingGeneratorConfig(**_generator_fields(**kwargs))


def test_conditioned_assembly_axes_are_source_neutral_and_drive_generator_components() -> None:
    default = ConditionedGeneratorConfig()
    assert default.action_core == CONDITIONED_ACTION_CORE_CROSS_ATTENTION_DIT
    assembly = resolve_conditioned_assembly(
        action_core=CONDITIONED_ACTION_CORE_JOINT_ATTENTION_DIT,
        condition_source=CONDITIONED_CONDITION_SOURCE_UNDERSTANDER_HIDDEN_STATES,
        condition_projector=CONDITIONED_CONDITION_PROJECTOR_IDENTITY,
    )
    config = ConditionedGeneratorConfig(
        action_core=assembly.action_core,
        generator_cfg=_config(),
    )
    generator = ConditionedGenerator(config)
    assert generator.vision_encoder is None
    assert isinstance(generator.flow_model, JointAttentionFlowMatchingGenerator)


@pytest.mark.parametrize(
    "action_core",
    [
        CONDITIONED_ACTION_CORE_CROSS_ATTENTION_DIT,
        CONDITIONED_ACTION_CORE_JOINT_ATTENTION_DIT,
    ],
)
def test_conditioned_generator_rejects_unsupported_valid_only_padding(action_core: str) -> None:
    with pytest.raises(ValueError, match="supports only.*padded_denoise"):
        ConditionedGeneratorConfig(
            generator_cfg={"flow_matching_padding_mode": "valid_only"},
            action_core=action_core,
        )


def test_runtime_bridge_stream_override_updates_cached_forward_flag() -> None:
    model = SimpleNamespace(
        config=SimpleNamespace(bridge_use_two_stream=False),
        bridge=SimpleNamespace(use_per_token_output_proj=True),
        bridge_use_two_stream=False,
        conditioned_assembly=SimpleNamespace(condition_projector="qformer"),
    )

    ConditionedModel.configure_bridge(model, two_stream=True, per_token_output_proj=True)

    assert model.config.bridge_use_two_stream is True
    assert model.bridge_use_two_stream is True


def test_bridge_projection_override_cannot_silently_fall_back_to_checkpoint() -> None:
    model = SimpleNamespace(
        config=SimpleNamespace(bridge_use_two_stream=False),
        bridge=SimpleNamespace(use_per_token_output_proj=False),
        bridge_use_two_stream=False,
        conditioned_assembly=SimpleNamespace(condition_projector="qformer"),
    )
    with pytest.raises(ValueError, match="checkpoint-owned"):
        ConditionedModel.configure_bridge(model, two_stream=False, per_token_output_proj=True)


@pytest.mark.parametrize(
    ("action_core", "expects_vision_tokens", "supports_prefix"),
    (
        (CONDITIONED_ACTION_CORE_CROSS_ATTENTION_DIT, True, False),
        (CONDITIONED_ACTION_CORE_JOINT_ATTENTION_DIT, False, True),
    ),
)
def test_conditioned_generator_routes_through_the_selected_action_core_strategy(
    action_core: str,
    expects_vision_tokens: bool,
    supports_prefix: bool,
) -> None:
    class Recorder:
        def __init__(self) -> None:
            self.forward_inputs = None
            self.action_inputs = None

        def __call__(self, **inputs):
            self.forward_inputs = inputs
            return BatchFeature(data={"loss": torch.tensor(0.0)})

        def get_action(self, **inputs):
            self.action_inputs = inputs
            return BatchFeature(data={"action_pred": torch.zeros(1, 2, 3)})

    generator = object.__new__(ConditionedGenerator)
    torch.nn.Module.__init__(generator)
    generator._action_core_strategy = _resolve_action_core_strategy(action_core)
    generator.flow_model = Recorder()
    sentinel = torch.randn(1, 4, 8)

    def encode_vision_tokens(images):
        assert expects_vision_tokens
        assert images.shape == (1, 2, 3, 4, 4)
        return sentinel

    generator._encode_vision_tokens = encode_vision_tokens

    condition = BatchFeature({"nav_embeddings": torch.ones(1, 2, 3)})
    action_input = BatchFeature({"state": torch.zeros(1, 2, 4)})
    images = torch.zeros(1, 2, 3, 4, 4)

    forward_result = ConditionedGenerator.forward(
        generator,
        condition=condition,
        images=images,
        action_input=action_input,
        noise=torch.zeros(1, 2, 4),
        sigmas=torch.tensor([0.5]),
    )
    torch.testing.assert_close(generator.flow_model.forward_inputs["noise"], torch.zeros(1, 2, 4))
    torch.testing.assert_close(generator.flow_model.forward_inputs["sigmas"], torch.tensor([0.5]))
    assert forward_result["loss"].item() == 0.0
    assert generator.flow_model.forward_inputs["condition"] is condition
    assert generator.flow_model.forward_inputs["action_input"] is action_input
    if expects_vision_tokens:
        assert generator.flow_model.forward_inputs["observation"]["vision_tokens"] is sentinel
    else:
        assert len(generator.flow_model.forward_inputs["observation"]) == 0

    action_prefix = torch.ones(1, 1, 4) if supports_prefix else None
    initial_noise = torch.zeros(1, 2, 3)
    action_result = ConditionedGenerator.get_action(
        generator,
        condition=condition,
        images=images,
        action_input=action_input,
        num_inference_steps=3,
        cfg_scale=1.0,
        initial_noise=initial_noise,
        action_prefix=action_prefix,
        action_prefix_length=1 if supports_prefix else None,
    )
    assert action_result["action_pred"].shape == (1, 2, 3)
    assert generator.flow_model.action_inputs["initial_noise"] is initial_noise
    assert generator.flow_model.action_inputs["action_prefix"] is action_prefix
    assert generator.flow_model.action_inputs["action_prefix_length"] == (1 if supports_prefix else None)


@pytest.mark.parametrize(
    ("action_core", "condition_source", "condition_projector"),
    list(product(
        (CONDITIONED_ACTION_CORE_CROSS_ATTENTION_DIT, CONDITIONED_ACTION_CORE_JOINT_ATTENTION_DIT),
        (CONDITIONED_CONDITION_SOURCE_UNDERSTANDER_HIDDEN_STATES, CONDITIONED_CONDITION_SOURCE_LATENT_TOKENS),
        (CONDITIONED_CONDITION_PROJECTOR_IDENTITY, CONDITIONED_CONDITION_PROJECTOR_MLP, CONDITIONED_CONDITION_PROJECTOR_QFORMER),
    )),
)
def test_conditioned_assembly_is_a_cartesian_condition_contract(
    action_core: str,
    condition_source: str,
    condition_projector: str,
) -> None:
    assembly = resolve_conditioned_assembly(
        action_core=action_core,
        condition_source=condition_source,
        condition_projector=condition_projector,
    )
    model = object.__new__(ConditionedModel)
    torch.nn.Module.__init__(model)
    model.conditioned_assembly = assembly
    model.condition_projector_type = condition_projector
    model.bridge_use_two_stream = False
    model.num_latent_tokens = 2
    model.vlm_layer_index = -1
    model.config = SimpleNamespace(conditioned_condition_visual_layer_index=None)
    if condition_projector == CONDITIONED_CONDITION_PROJECTOR_IDENTITY:
        model.bridge = torch.nn.Identity()
    elif condition_projector == CONDITIONED_CONDITION_PROJECTOR_MLP:
        model.bridge = torch.nn.Sequential(
            torch.nn.LayerNorm(8),
            torch.nn.Linear(8, 8),
        )
    else:
        model.bridge = QFormerProjector(
            d_model=8,
            num_queries=3,
            num_heads=2,
            num_layers=1,
            dropout=0.0,
            input_dim=8,
            output_dim=8,
        )

    input_ids = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]])
    attention_mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 1]])
    hidden_states = (torch.randn(2, 5, 8),)
    tokens, output_mask = model._condition_from_vlm_output(
        vlm_out=SimpleNamespace(hidden_states=hidden_states),
        input_ids=input_ids,
        attention_mask=attention_mask,
    )

    source_length = 2 if condition_source == CONDITIONED_CONDITION_SOURCE_LATENT_TOKENS else 5
    output_length = 3 if condition_projector == CONDITIONED_CONDITION_PROJECTOR_QFORMER else source_length
    assert tokens.shape == (2, output_length, 8)
    assert output_mask.shape == (2, output_length)
    if condition_projector == CONDITIONED_CONDITION_PROJECTOR_QFORMER:
        assert torch.equal(output_mask, torch.ones_like(output_mask))
    else:
        assert torch.equal(output_mask, attention_mask[:, -source_length:])
    assert assembly.consumes_generator_images == (
        action_core == CONDITIONED_ACTION_CORE_CROSS_ATTENTION_DIT
    )


@pytest.mark.parametrize(
    ("action_core", "condition_projector"),
    list(product(
        (CONDITIONED_ACTION_CORE_CROSS_ATTENTION_DIT, CONDITIONED_ACTION_CORE_JOINT_ATTENTION_DIT),
        (CONDITIONED_CONDITION_PROJECTOR_IDENTITY, CONDITIONED_CONDITION_PROJECTOR_MLP, CONDITIONED_CONDITION_PROJECTOR_QFORMER),
    )),
)
def test_visual_layer_mixing_is_owned_only_by_the_condition_source(
    action_core: str,
    condition_projector: str,
) -> None:
    model = object.__new__(ConditionedModel)
    torch.nn.Module.__init__(model)
    model.conditioned_assembly = resolve_conditioned_assembly(
        action_core=action_core,
        condition_source=CONDITIONED_CONDITION_SOURCE_UNDERSTANDER_HIDDEN_STATES,
        condition_projector=condition_projector,
    )
    model.vlm_layer_index = -1
    model.config = SimpleNamespace(conditioned_condition_visual_layer_index=0)
    input_ids = torch.tensor([[1, model.IMAGE_TOKEN_INDEX, 2]])
    attention_mask = torch.ones_like(input_ids)
    early = torch.zeros(1, 3, 8)
    final = torch.ones(1, 3, 8)

    tokens, mask, visual_mask = model._select_condition_source(
        vlm_out=SimpleNamespace(hidden_states=(early, final)),
        input_ids=input_ids,
        attention_mask=attention_mask,
    )

    assert torch.equal(tokens[:, 0], final[:, 0])
    assert torch.equal(tokens[:, 1], early[:, 1])
    assert torch.equal(tokens[:, 2], final[:, 2])
    assert torch.equal(mask, attention_mask)
    assert torch.equal(visual_mask, input_ids == model.IMAGE_TOKEN_INDEX)


@pytest.mark.parametrize("backend", ["qwen3_vl", "qwen3_5", "paligemma", "paligemma2", "gemma3"])
def test_condition_visual_positions_follow_the_actual_backend_config(backend):
    from transformers import Gemma3Config, PaliGemmaConfig, Qwen3VLConfig
    from enactive.modeling.components.vlm.qwen3_5 import Qwen35Config

    factory = {"qwen3_vl": Qwen3VLConfig, "paligemma": PaliGemmaConfig,
               "paligemma2": PaliGemmaConfig, "gemma3": Gemma3Config,
               "qwen3_5": Qwen35Config}[backend]
    visual_ids = {11, 12} if backend.startswith("qwen") else {11}
    cfg = factory(**({"image_token_id": 11, "video_token_id": 12} if backend.startswith("qwen")
                     else {"image_token_index": 11}))
    model = object.__new__(ConditionedModel)
    torch.nn.Module.__init__(model)
    model.understander = SimpleNamespace(config=cfg)
    model.conditioned_assembly = resolve_conditioned_assembly(condition_source="understander_hidden_states")
    model.vlm_layer_index = -1
    model.config = SimpleNamespace(conditioned_condition_visual_layer_index=0)
    ids = torch.tensor([[1, 11, 12, model.IMAGE_TOKEN_INDEX, 11]])
    attention = torch.tensor([[1, 1, 1, 1, 0]])
    early = torch.randn(1, 5, 8, requires_grad=True)
    final = torch.randn(1, 5, 8, requires_grad=True)

    tokens, mask, visual = model._select_condition_source(
        vlm_out=SimpleNamespace(hidden_states=(early, final)), input_ids=ids, attention_mask=attention,
    )

    expected = torch.tensor([[False, True, 12 in visual_ids, False, False]])
    assert model._visual_token_ids() == visual_ids
    assert torch.equal(visual, expected)
    assert torch.equal(mask, attention)
    torch.testing.assert_close(tokens, torch.where(expected.unsqueeze(-1), early.detach(), final))
    tokens.sum().backward()
    assert early.grad is None
    assert torch.equal(final.grad, (~expected).unsqueeze(-1).expand_as(final).float())


def test_conditioned_checkpoint_persists_assembly_outside_generator_hyperparameters() -> None:
    config = ConditionedConfig(
        conditioned_action_core=CONDITIONED_ACTION_CORE_JOINT_ATTENTION_DIT,
        conditioned_condition_source=CONDITIONED_CONDITION_SOURCE_UNDERSTANDER_HIDDEN_STATES,
        conditioned_condition_projector=CONDITIONED_CONDITION_PROJECTOR_IDENTITY,
        dit_config={"generator_cfg": _generator_fields()},
    )

    payload = config.to_dict()

    assert config.conditioned_assembly.supports_action_prefix_conditioning
    assert payload["conditioned_action_core"] == CONDITIONED_ACTION_CORE_JOINT_ATTENTION_DIT
    assert payload["conditioned_condition_projector"] == CONDITIONED_CONDITION_PROJECTOR_IDENTITY
    assert payload["conditioned_condition_layer_index"] == -1
    assert payload["conditioned_condition_visual_layer_index"] is None
    assert "generator_type" not in payload["dit_config"]


def test_conditioned_configuration_rejects_retired_core_name() -> None:
    for build in (
        lambda: resolve_conditioned_assembly(action_core="joint_action_transformer"),
        lambda: ConditionedConfig(conditioned_action_core="joint_action_transformer"),
        lambda: ConditionedGeneratorConfig(action_core="joint_action_transformer"),
    ):
        with pytest.raises(ValueError, match="conditioned_action_core must be one of"):
            build()


def test_conditioned_checkpoint_rejects_retired_total_switch() -> None:
    with pytest.raises(ValueError, match="generator_type is retired"):
        ConditionedConfig(
            dit_config={
                "generator_type": "joint_attention_dit",
                "generator_cfg": _generator_fields(),
            }
        )


def test_conditioned_checkpoint_rejects_retired_visual_axis() -> None:
    with pytest.raises(ValueError, match="conditioned_visual_source is retired"):
        ConditionedConfig(conditioned_visual_source="generator_encoder")


def test_conditioned_checkpoint_rejects_projector_owned_name_for_source_parameter() -> None:
    with pytest.raises(ValueError, match="bridge_visual_layer_index is retired"):
        ConditionedConfig(bridge_visual_layer_index=14)


def test_reference_assembly_uses_the_same_condition_forward_contract() -> None:
    class Understander(torch.nn.Module):
        def forward(self, *, input_ids, **_kwargs):
            hidden = torch.arange(
                input_ids.shape[0] * input_ids.shape[1] * 8,
                dtype=torch.float32,
            ).reshape(input_ids.shape[0], input_ids.shape[1], 8)
            return SimpleNamespace(hidden_states=(hidden,))

    class Generator(torch.nn.Module):
        def forward(
            self,
            *,
            condition,
            images,
            action_input,
            noise,
            sigmas,
            rtc_prefix_seeds,
        ):
            self.call = SimpleNamespace(
                condition=condition,
                images=images,
                action_input=action_input,
                noise=noise,
                sigmas=sigmas,
                rtc_prefix_seeds=rtc_prefix_seeds,
            )
            return {"loss": condition.nav_embeddings.sum() * 0.0}

    model = object.__new__(ConditionedModel)
    torch.nn.Module.__init__(model)
    model.conditioned_assembly = resolve_conditioned_assembly(
        action_core=CONDITIONED_ACTION_CORE_JOINT_ATTENTION_DIT,
        condition_source=CONDITIONED_CONDITION_SOURCE_UNDERSTANDER_HIDDEN_STATES,
        condition_projector=CONDITIONED_CONDITION_PROJECTOR_IDENTITY,
    )
    model.condition_projector_type = CONDITIONED_CONDITION_PROJECTOR_IDENTITY
    model.bridge = torch.nn.Identity()
    model.bridge_use_two_stream = False
    model.num_latent_tokens = 2
    model.vlm_layer_index = -1
    model.config = SimpleNamespace(conditioned_condition_visual_layer_index=None)
    model.understander = Understander()
    model.generator = Generator()
    input_ids = torch.tensor([[1, 2, 3]])
    attention_mask = torch.tensor([[1, 1, 0]])
    noise = torch.randn(1, 3, 4)
    sigmas = torch.tensor([0.25])
    action_input = BatchFeature(data={"action": torch.zeros(1, 3, 4)})

    model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        action_input=action_input,
        flow_noise=noise,
        flow_sigmas=sigmas,
    )

    assert not hasattr(ConditionedModel, "_forward_direct_condition")
    assert model.generator.call.condition.nav_embeddings.shape == (1, 3, 8)
    assert torch.equal(model.generator.call.condition.attention_mask, attention_mask)
    assert model.generator.call.images is None
    assert model.generator.call.noise is noise
    assert model.generator.call.sigmas is sigmas
    assert model.generator.call.rtc_prefix_seeds is None


def test_conditioned_assembly_is_visible_in_config_and_checkpoint_inspection(tmp_path: Path) -> None:
    model_path = tmp_path / "model.yaml"
    model_path.write_text(
        "model:\n"
        "  model_type: conditioned\n"
        "  conditioned_action_core: joint_attention_dit\n"
        "  conditioned_condition_source: understander_hidden_states\n"
        "  conditioned_condition_layer_index: -1\n"
        "  conditioned_condition_visual_layer_index: null\n"
        "  conditioned_condition_projector: identity\n",
        encoding="utf-8",
    )
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(
        json.dumps(
            {
                "model_type": "conditioned",
                "conditioned_action_core": "joint_attention_dit",
                "conditioned_condition_source": "understander_hidden_states",
                "conditioned_condition_layer_index": -1,
                "conditioned_condition_visual_layer_index": None,
                "conditioned_condition_projector": "identity",
            }
        ),
        encoding="utf-8",
    )

    model_summary = _summarize_yaml("models", model_path)
    checkpoint_summary = _checkpoint_summary(checkpoint)

    for summary in (model_summary, checkpoint_summary):
        assert summary["conditioned_action_core"] == "joint_attention_dit"
        assert summary["conditioned_condition_source"] == "understander_hidden_states"
        assert summary["conditioned_condition_layer_index"] == -1
        assert summary["conditioned_condition_visual_layer_index"] is None
        assert summary["conditioned_condition_projector"] == "identity"
    assert checkpoint_summary["rtc_training_max_delay_steps"] == 0
    assert checkpoint_summary["rtc_strategies"] == []


def test_checkpoint_inspection_rejects_retired_conditioned_rtc_sampling(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(
        json.dumps(
            {
                "model_type": "conditioned",
                "dit_config": {
                    "generator_cfg": {
                        "rtc_training_max_delay_steps": 7,
                        "rtc_training_delay_sampling": "uniform",
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="migrate_artifact_schema.py"):
        _checkpoint_summary(checkpoint)


def test_conditioned_online_metadata_exposes_resolved_assembly(monkeypatch) -> None:
    assembly = resolve_conditioned_assembly(
        action_core=CONDITIONED_ACTION_CORE_JOINT_ATTENTION_DIT,
        condition_source=CONDITIONED_CONDITION_SOURCE_UNDERSTANDER_HIDDEN_STATES,
        condition_projector=CONDITIONED_CONDITION_PROJECTOR_IDENTITY,
    )
    model = object.__new__(ConditionedModel)
    model.conditioned_assembly = assembly
    model.config = SimpleNamespace(
        conditioned_condition_layer_index=-1,
        conditioned_condition_visual_layer_index=None,
    )
    monkeypatch.setattr(
        EnactiveBase,
        "configure_policy_input_runtime",
        lambda *_args, **_kwargs: {"policy_action_horizon": 30},
    )

    metadata = model.configure_policy_input_runtime(
        checkpoint="checkpoint",
        manifest={},
        num_inference_steps=10,
    )

    assert metadata == {
        "policy_action_horizon": 30,
        **assembly.to_config_dict(),
        "conditioned_condition_layer_index": -1,
        "conditioned_condition_visual_layer_index": None,
    }


@pytest.mark.parametrize("self_contained", [False, True])
def test_joint_action_generator_preserves_component_storage_dtype(monkeypatch, self_contained) -> None:
    from enactive.modeling.components.vlm import VLMBackend

    loaded_vlm_configs = []

    class Backend(VLMBackend):
        name = "qwen3_vl"

        def load_processor_from_config(self, config):
            return None

        def load_model_from_config(self, config):
            loaded_vlm_configs.append(dict(config))
            dtype = getattr(torch, config["dtype"]) if isinstance(config["dtype"], str) else config["dtype"]
            model = torch.nn.Linear(2, 2, dtype=dtype)
            model.config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=8))
            return model, dtype

    monkeypatch.setattr(
        "enactive.modeling.models.common.enactive_base.build_understander_backend",
        lambda name: Backend(),
    )
    monkeypatch.setattr(ConditionedModel, "_init_understander_runtime", lambda self, **kwargs: None)
    config = ConditionedConfig(
        dtype="float32",
        has_understander_weights=self_contained,
        vlm_config={"backend": "qwen3_vl", "dtype": "bfloat16"},
        conditioned_action_core=CONDITIONED_ACTION_CORE_JOINT_ATTENTION_DIT,
        conditioned_condition_source=CONDITIONED_CONDITION_SOURCE_UNDERSTANDER_HIDDEN_STATES,
        conditioned_condition_projector=CONDITIONED_CONDITION_PROJECTOR_IDENTITY,
        bridge_config={"vlm_hidden_dim": 8},
        dit_config={
            "generator_cfg": _generator_fields(),
        },
    )

    model = ConditionedModel(config)

    expected = torch.float32 if self_contained else torch.bfloat16
    assert loaded_vlm_configs[0]["dtype"] == (torch.float32 if self_contained else "bfloat16")
    assert next(model.understander.parameters()).dtype == expected
    assert {parameter.dtype for parameter in model.generator.parameters()} == {torch.float32}


def test_joint_action_tensor_namespace_matches_released_action_header_contract() -> None:
    model = JointAttentionFlowMatchingGenerator(_config())
    keys = set(model.state_dict())
    assert len(keys) == 181
    assert "action_proj_in.dec_pos" in keys
    assert "obs_proj.enc_pos.pe" in keys
    assert "transformer_blocks.0.attn.to_add_out.weight" in keys
    assert "transformer_blocks.5.attn.to_add_out.weight" not in keys
    assert "transformer_blocks.5.norm1_obs.linear.weight" in keys
    assert "action_proj_out.adaLN_modulation.1.weight" in keys


def test_joint_action_released_shapes_construct_without_allocating_weights() -> None:
    config = FlowmatchingGeneratorConfig(
        action_dim=36,
        action_horizon=16,
        max_state_dim=36,
        und_embedding_dim=2048,
        num_timestep_buckets=1000,
        num_inference_timesteps=10,
        state_input_mode="gen",
        joint_hidden_dim=1536,
        joint_num_blocks=6,
        joint_num_attention_heads=24,
        joint_attention_head_dim=64,
        joint_time_dim=256,
    )
    with torch.device("meta"):
        state = JointAttentionFlowMatchingGenerator(config).state_dict()
    assert state["action_proj_in.dec_pos"].shape == (16, 1536)
    assert state["obs_proj.views_proj.weight"].shape == (1536, 2048)
    assert state["obs_proj._obs_proc.1.weight"].shape == (1536, 36)
    assert state["transformer_blocks.0.ff_act.net.0.proj.weight"].shape == (
        6144,
        1536,
    )
    assert state["action_proj_out.linear.weight"].shape == (36, 1536)


@pytest.mark.parametrize("reference_frame", ["robot", "master"])
@pytest.mark.parametrize("declaration", ["model", "tokenizer"])
def test_default_joint_policy_runtime_is_checkpoint_driven(tmp_path: Path, reference_frame, declaration) -> None:
    prompt = tmp_path / "prompt.py"
    prompt.write_text(
        "PROMPT_SERIALIZATION = 'chat_template'\n"
        "SYSTEM_PROMPT = None\n"
        "USER_CONTENT_LAYOUT = ["
        "{'type': 'images', 'source': 'prompt_images'}, "
        "{'type': 'text', 'source': 'user_text'}]\n"
        "def format_user_text(instruction, **_): return str(instruction)\n",
        encoding="utf-8",
    )
    normalization = {
        "state": {
            "q01": [-1.0, 0.0, -2.0, 0.0],
            "q99": [1.0, 0.0, 2.0, 0.0],
            "valid_dim": 4,
            "normalization_type": "bounds",
        },
        "action": {
            "q01": [-2.0, 0.0, -4.0, 0.0],
            "q99": [2.0, 0.0, 4.0, 0.0],
            "valid_dim": 4,
            "normalization_type": "bounds",
        },
    }
    (tmp_path / "normalization.json").write_text(json.dumps(normalization), encoding="utf-8")

    class Processor:
        def apply_chat_template(self, *_args, **_kwargs):
            return "rendered prompt"

        def __call__(self, **_kwargs):
            return {
                "input_ids": torch.tensor([[1, 2]]),
                "attention_mask": torch.tensor([[1, 1]]),
                "pixel_values": torch.ones(1, 3, 2, 2),
                "image_grid_thw": torch.tensor([[1, 1, 1]]),
            }

    class Model:
        action_prefix_training_max_delay_steps = 2
        supports_policy_action_prefix_conditioning = True
        config = SimpleNamespace(
            action_horizon=3,
            prompt_path=prompt.name if declaration == "model" else None,
            policy_input={
                "image_view_count": 1,
                "image_view_order": ["base"],
                "image_resize_hw": [2, 2],
                "image_center_crop_hw": [2, 2],
                "state_dim": 4,
                "model_state_dim": 4,
                "valid_action_dim": 4,
                "normalization_required": True,
            },
            dit_config={"generator_cfg": {"action_dim": 4}},
        )
        understander_processor = Processor()

        def get_action(self, **kwargs):
            assert kwargs["action_input"]["state"].shape == (1, 1, 4)
            return {"action_pred_full": torch.zeros(1, 3, 4)}

    from enactive.core.common.joint_action import JointPositionActionContract
    action_metadata = {"joint_position": {"modalities": {"action": {"joint_position":
        JointPositionActionContract(4, "absolute_target", (False,) * 4, reference_frame=reference_frame).action_metadata()
    }}}}
    (tmp_path / "metadata.json").write_text(json.dumps(action_metadata))
    model = Model()
    (tmp_path / "config.json").write_text(json.dumps(vars(model.config)))
    if declaration == "tokenizer":
        (tmp_path / "action_tokenizer_config.json").write_text(json.dumps({"prompt_recipe": prompt.name}))
    metadata = configure_default_policy_input_runtime(
        model,
        checkpoint=tmp_path,
        manifest={"normalization_file": "normalization.json", "metadata_file": "metadata.json"},
        num_inference_steps=10,
    )
    assert metadata["action_reference_frame"] == reference_frame
    assert metadata["policy_action_horizon"] == 3
    assert metadata["policy_action_dim"] == 4
    assert metadata["policy_normalization"] == "bounds"
    assert metadata["rtc_training_max_delay_steps"] == 2
    assert metadata["rtc_strategies"] == ["trained_prefix"]
    inputs = build_default_policy_inputs(
        model,
        instruction="pick",
        rgb_views={"base": np.zeros((4, 4, 3), dtype=np.uint8)},
        proprio_state=np.array([0.0, 0.0, 2.0, 0.0], dtype=np.float32),
        device=torch.device("cpu"),
    )
    torch.testing.assert_close(
        inputs["action_input"]["state"],
        torch.tensor([[[0.0, 0.0, 1.0, 0.0]]]),
        atol=0,
        rtol=0,
    )
    output = infer_default_policy(model, inputs)
    decoded = decode_default_policy_actions(model, output, proprio_state=None)
    np.testing.assert_array_equal(
        decoded,
        np.array([[-0.0, 0.0, 0.0, 0.0]] * 3, dtype=np.float32),
    )
    encoded_prefix = encode_default_policy_action_prefix(
        model,
        np.array([[2.0, 7.0, -4.0, 9.0]], dtype=np.float32),
        device=torch.device("cpu"),
    )
    torch.testing.assert_close(
        encoded_prefix,
        torch.tensor([[[1.0, 1.0, -1.0, 1.0]]]),
        atol=0,
        rtol=0,
    )


def test_bounds_policy_normalizer_matches_reference_math_exactly() -> None:
    normalizer = PolicyNormalizer(
        {
            "state": {
                "q01": [-1.0, 1.0, -2.0],
                "q99": [1.0, 1.0, 2.0],
                "valid_dim": 3,
                "normalization_type": "bounds",
            },
            "actions": {
                "q01": [-2.0, 1.0, -4.0],
                "q99": [2.0, 1.0, 4.0],
                "valid_dim": 3,
                "normalization_type": "bounds",
            },
        }
    )
    normalized = np.array([[-1.0, 0.25, 1.0]], dtype=np.float32)
    with np.errstate(divide="raise", invalid="raise"):
        np.testing.assert_array_equal(
            normalizer.normalize_state(np.array([0.0, 5.0, 3.0], dtype=np.float32)),
            np.array([0.0, 0.0, 1.0], dtype=np.float32),
        )
        np.testing.assert_array_equal(
            normalizer.normalize_actions(np.array([[-2.0, 0.25, 4.0]], dtype=np.float32)),
            normalized,
        )
    np.testing.assert_array_equal(
        normalizer.denormalize_actions(normalized),
        np.array([[-2.0, 1.0, 4.0]], dtype=np.float32),
    )


def test_complete_task_run_contract_restores_horizon_and_normalization(tmp_path: Path) -> None:
    run_config = {
        "model": {
            "action_dim": 36,
            "action_chunk_size": 30,
            "action_exec_horizon": 24,
            "observation_horizon": 1,
            "n_cams": 1,
            "odim": 36,
            "rtc": True,
            "max_delay": 8,
        },
        "data": {
            "transform": {
                "model": {
                    "resize": {"size": [180, 320]},
                    "center_crop": {"size": [180, 320]},
                },
                "field": {
                    "action_min": [-1.0] * 36,
                    "action_max": [1.0] * 36,
                    "state_min": [-2.0] * 36,
                    "state_max": [2.0] * 36,
                    "pad_action_dim": 36,
                    "pad_state_dim": 36,
                    "normalize_state": True,
                },
            }
        },
    }
    (tmp_path / "run_config.json").write_text(json.dumps(run_config), encoding="utf-8")
    policy_input, normalization, metadata, action_dim, horizon, max_delay = _load_run_contract(tmp_path)
    assert (action_dim, horizon, max_delay) == (36, 30, 7)
    assert policy_input == {
        "image_view_count": 1,
        "image_view_order": ["base"],
        "image_resize_hw": [180, 320],
        "image_center_crop_hw": [180, 320],
        "state_dim": 36,
        "model_state_dim": 36,
        "valid_action_dim": 36,
        "normalization_required": True,
    }
    assert normalization["action"]["normalization_type"] == "bounds"
    assert metadata["policy_input"]["action_execution_horizon"] == 24


def test_joint_action_flow_loss_uses_uniform_time_and_official_reduction() -> None:
    torch.manual_seed(11)
    model = JointAttentionFlowMatchingGenerator(_config(num_blocks=2)).eval()
    action = torch.randn(2, 3, 4)
    state = torch.randn(2, 1, 4)
    hidden = torch.randn(2, 1, 5, 8)
    mask = torch.ones(2, 5)
    action_mask = torch.ones_like(action)
    action_mask[0, -1] = 0
    noise = torch.randn_like(action)
    sigmas = torch.tensor([0.25, 0.75])
    output = model(
        condition=BatchFeature(data={"nav_embeddings": hidden, "attention_mask": mask}),
        observation=BatchFeature(data={}),
        action_input=BatchFeature(data={"state": state, "action": action, "action_mask": action_mask}),
        noise=noise,
        sigmas=sigmas,
    )
    expected = (
        (F.mse_loss(output.prediction.float(), (noise - action).float(), reduction="none") * action_mask)
        .sum(dim=1)
        .mean(dim=0)
        .mean()
    )
    torch.testing.assert_close(output.loss, expected, atol=0, rtol=0)
    torch.testing.assert_close(output.timesteps, sigmas * 1000, atol=0, rtol=0)


def test_joint_action_rtc_training_uses_clean_token_time_and_masks_prefix_loss() -> None:
    torch.manual_seed(12)
    model = JointAttentionFlowMatchingGenerator(
        _config(num_blocks=2, rtc_delay=2)
    ).eval()
    action = torch.randn(2, 3, 4)
    action_mask = torch.ones_like(action)
    noise = torch.randn_like(action)
    sigmas = torch.tensor([0.25, 0.75])
    prefix_lengths = torch.tensor([1, 2])
    output = model(
        condition=BatchFeature(
            data={
                "nav_embeddings": torch.randn(2, 1, 5, 8),
                "attention_mask": torch.ones(2, 5),
            }
        ),
        observation=BatchFeature(data={}),
        action_input=BatchFeature(
            data={
                "state": torch.randn(2, 1, 4),
                "action": action,
                "action_mask": action_mask,
            }
        ),
        noise=noise,
        sigmas=sigmas,
        rtc_prefix_lengths=prefix_lengths,
    )
    expected_timesteps = torch.tensor(
        [[0.0, 250.0, 250.0], [0.0, 0.0, 750.0]]
    )
    torch.testing.assert_close(output.timesteps, expected_timesteps, atol=0, rtol=0)
    supervision = torch.tensor(
        [[[0.0], [1.0], [1.0]], [[0.0], [0.0], [1.0]]]
    )
    expected_loss = (
        F.mse_loss(output.prediction.float(), (noise - action).float(), reduction="none")
        * action_mask
        * supervision
    ).sum(dim=1).mean(dim=0).mean()
    torch.testing.assert_close(output.loss, expected_loss, atol=0, rtol=0)
    torch.testing.assert_close(
        output.fm_rtc_prefix_length,
        prefix_lengths,
        atol=0,
        rtol=0,
    )


def test_conditioned_rtc_training_adapter_attaches_sample_stable_prefix_seeds() -> None:
    model = object.__new__(ConditionedModel)
    torch.nn.Module.__init__(model)
    model.generator = SimpleNamespace(
        flow_model=SimpleNamespace(
            config=SimpleNamespace(rtc_training_max_delay_steps=2)
        )
    )
    key = make_training_rng_key(
        training_seed=42,
        logical_epoch=0,
        component_name="conditioned",
        component_index=0,
        source_identity="sample-3",
        sampling_cycle=0,
    )

    adapter = model.build_training_batch_adapter()
    assert adapter is not None
    batch = adapter({"sample_meta": [{"training_rng_key": key}]})

    assert batch["flow_rtc_prefix_seeds"].tolist() == [
        training_rng_seed(key, domain="flow_rtc_prefix")
    ]


def test_joint_action_rtc_inference_matches_training_time_inpainting(
    monkeypatch,
) -> None:
    calls = []

    def fake_forward(
        _self,
        *,
        action_samples,
        observation_tokens,
        state,
        timestep,
        attention_mask,
    ):
        del observation_tokens, state, attention_mask
        calls.append((action_samples.clone(), timestep.clone()))
        return torch.ones_like(action_samples)

    monkeypatch.setattr(JointAttentionDiT, "forward", fake_forward)
    model = JointAttentionFlowMatchingGenerator(
        _config(num_blocks=2, rtc_delay=2)
    ).eval()
    prefix = torch.tensor([[[0.2, -0.3, 0.4, -0.5], [0.6, 0.7, -0.8, 0.9]]])
    output = model.get_action(
        condition=BatchFeature(
            data={
                "nav_embeddings": torch.zeros(1, 1, 2, 8),
                "attention_mask": torch.ones(1, 2),
            }
        ),
        observation=BatchFeature(data={}),
        action_input=BatchFeature(data={"state": torch.zeros(1, 1, 4)}),
        num_inference_steps=3,
        initial_noise=torch.zeros(1, 3, 4),
        action_prefix=prefix,
        action_prefix_length=2,
    )
    assert len(calls) == 3
    for action_samples, timestep in calls:
        torch.testing.assert_close(action_samples[:, :2], prefix, atol=0, rtol=0)
        torch.testing.assert_close(timestep[:, :2], torch.zeros(1, 2), atol=0, rtol=0)
        assert float(timestep[0, 2]) > 0
    torch.testing.assert_close(
        output.rtc_prefix_length,
        torch.tensor([2]),
        atol=0,
        rtol=0,
    )
    assert not torch.equal(output.action_pred[:, :2], prefix)


def test_tensor_mapping_report_is_bijective_and_exact(tmp_path: Path) -> None:
    vlm = tmp_path / "vlm"
    action = tmp_path / "action"
    target = tmp_path / "target"
    vlm.mkdir()
    action.mkdir()
    target.mkdir()
    vlm_state = {
        "model.embed.weight": torch.arange(12, dtype=torch.bfloat16).reshape(3, 4),
        "model.norm.weight": torch.arange(4, dtype=torch.bfloat16),
    }
    action_state = JointAttentionFlowMatchingGenerator(_config()).state_dict()
    save_file(vlm_state, vlm / "model.safetensors")
    save_file(action_state, action / "action_header.safetensors")
    target_state = {
        **{f"understander.{key}": value for key, value in vlm_state.items()},
        **{f"generator.flow_model.{key}": value for key, value in action_state.items()},
    }
    save_file(target_state, target / "model.safetensors")
    report = verify_converted_checkpoint(
        vlm_checkpoint=vlm,
        action_checkpoint=action,
        enactive_checkpoint=target,
    )
    assert report["ok"]
    assert report["source_tensor_count"] == 183
    assert all(item["max_abs"] == 0 for item in report["tensors"])


def test_complete_policy_tensor_mapping_is_bijective_and_exact(tmp_path: Path) -> None:
    source = tmp_path / "official"
    target = tmp_path / "target"
    source.mkdir()
    target.mkdir()
    official_state = {
        "vlm_model.model.embed.weight": torch.arange(12, dtype=torch.bfloat16).reshape(3, 4),
        "action_header.action_proj.weight": torch.arange(8, dtype=torch.float32).reshape(2, 4),
    }
    save_file(official_state, source / "model.safetensors")
    save_file(
        {
            "understander.model.embed.weight": official_state["vlm_model.model.embed.weight"],
            "generator.flow_model.action_proj.weight": official_state[
                "action_header.action_proj.weight"
            ],
        },
        target / "model.safetensors",
    )
    report = verify_converted_checkpoint(
        combined_checkpoint=source,
        enactive_checkpoint=target,
    )
    assert report["ok"]
    assert report["source_tensor_count"] == 2
    assert all(item["max_abs"] == 0 for item in report["tensors"])


def test_psi0_task_run_cli_is_mutually_exclusive_with_action_header() -> None:
    parser = build_parser()
    task_args = parser.parse_args(
        [
            "psi0",
            "convert",
            "--vlm-checkpoint",
            "vlm",
            "--run-dir",
            "task-run",
            "--checkpoint-step",
            "40000",
            "--output-dir",
            "target",
        ]
    )
    assert task_args.run_dir == "task-run"
    assert task_args.action_checkpoint is None
    assert task_args.checkpoint_step == "40000"

    lockstep_args = parser.parse_args(
        [
            "psi0",
            "train-lockstep",
            "--action-checkpoint",
            "official.safetensors",
            "--enactive-checkpoint",
            "converted",
            "--rtc-max-delay",
            "8",
        ]
    )
    assert lockstep_args.rtc_max_delay == 8


def test_component_parameter_precision_override_is_generic() -> None:
    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.understander = torch.nn.Linear(3, 3)
            self.generator = torch.nn.Linear(3, 3)

    model = Model()
    overrides = apply_parameter_precision_overrides(
        model,
        {"understander": "bf16", "generator": "fp32"},
    )
    assert overrides == {"generator": "fp32", "understander": "bf16"}
    assert model.understander.weight.dtype == torch.bfloat16
    assert model.generator.weight.dtype == torch.float32
    assert (
        validate_model_parameter_precision(
            model,
            parameter_precision="fp32",
            parameter_precision_overrides=overrides,
        )
        is None
    )


def test_joint_action_posttrain_runtime_matches_reference_contract() -> None:
    runtime_path = (
        Path(__file__).resolve().parents[2] / "scripts/configs/runtime/vla__joint_attention_dit_posttrain.yaml"
    )
    payload = yaml.safe_load(runtime_path.read_text(encoding="utf-8"))
    runtime = payload["runtime"]
    training = payload["training"]

    assert runtime["expected_global_batch_size"] == 128
    assert runtime["optimizer_contract"] == "adamw_all_parameters"
    assert runtime["parameter_precision_overrides"] == {
        "understander": "bf16",
        "generator": "fp32",
    }
    assert training["per_device_train_batch_size"] == "auto"
    assert training["gradient_accumulation_steps"] == 1
    assert training["learning_rate"] == 1e-4
    assert training["weight_decay"] == 0.0
    assert training["adam_beta1"] == 0.9
    assert training["adam_beta2"] == 0.999
    assert training["adam_epsilon"] == 1e-8
    assert training["lr_scheduler_type"] == "constant"
    assert training["warmup_steps"] == 1000
    assert training["max_grad_norm"] == 1.0
    assert training["seed"] == 292285
    assert training["dataloader_num_workers"] == 1
    assert training["dataloader_pin_memory"] is False
    assert training["dataloader_persistent_workers"] is True
    assert training["dataloader_drop_last"] is True


def test_reference_python_keeps_virtualenv_symlink(tmp_path: Path) -> None:
    target = tmp_path / "base-python"
    target.touch(mode=0o755)
    venv_python = tmp_path / "venv-python"
    venv_python.symlink_to(target)

    assert _python(venv_python, label="reference") == venv_python.absolute()
