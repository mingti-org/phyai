"""CI contracts for model action inference entrypoints."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import BatchFeature

from enactive.modeling.models.common.enactive_base import EnactiveBase
from enactive.modeling.models.conditioned.generator_model import ConditionedGenerator
from enactive.modeling.models.conditioned.assembly import resolve_conditioned_assembly
from enactive.modeling.models.layerwise.action_flow.generator import ActionFlowGenerator
from enactive.modeling.models.layerwise.action_flow.runtime import encode_pi_policy_action_prefix
from enactive.training.sft.model_wiring import ActionDatasetSpec, apply_model_action_contract


class _ConditionedModel:
    def __init__(self, *, valid: bool = True) -> None:
        self.valid = valid
        self.config = SimpleNamespace(
            action_horizon=2,
            action_dim=4,
        )
        self.build_inputs = None
        self.generate_inputs = None

    def resolve_action_dim(self) -> int:
        return 4

    def build_understander_condition(self, **inputs):
        self.build_inputs = inputs
        condition = torch.tensor([1.0]) if self.valid else None
        return {
            "understander_condition": condition,
            "und_pad_mask": torch.tensor([[True, True]]),
            "action_context_input_ids": inputs["input_ids"],
            "raw_text": "turn left",
            "raw_texts": ["turn left"],
            "matched_text": "left",
            "matched_texts": ["left"],
        }

    def generate_policy_action(self, **inputs):
        self.generate_inputs = inputs
        return {
            "action_pred": torch.ones(1, 2, 3),
            "action_pred_full": torch.ones(1, 2, 4),
        }


class _RecordingPiFlowModel:
    def __init__(self) -> None:
        self.inputs = None

    def get_action(self, **inputs):
        self.inputs = inputs
        return BatchFeature({"action_pred": torch.ones(1, 2, 3)})


def test_get_action_runs_conditioned_flow_and_returns_intermediates() -> None:
    model = _ConditionedModel()
    input_ids = torch.tensor([[1, 2]])
    attention_mask = torch.tensor([[1, 1]])
    generator_images = torch.zeros(1, 1, 3, 2, 2)
    initial_noise = torch.randn(1, 2, 4)

    result = EnactiveBase.get_action(
        model,
        {
            "input_ids": input_ids,
            "generator_images": generator_images,
            "initial_noise": initial_noise,
            "custom_option": 7,
        },
        attention_mask=attention_mask,
        return_intermediates=True,
    )

    assert model.build_inputs["input_ids"] is input_ids
    assert model.build_inputs["attention_mask"] is attention_mask
    assert model.build_inputs["custom_option"] == 7
    assert model.build_inputs["generator_images"] is generator_images
    assert "initial_noise" not in model.build_inputs
    assert model.generate_inputs["generator_images"] is generator_images
    assert model.generate_inputs["initial_noise"] is initial_noise
    assert model.generate_inputs["custom_option"] == 7
    assert result["valid"] is True
    assert result["raw_text"] == "turn left"
    assert result["matched_texts"] == ["left"]
    assert result["_enactive_intermediates"]["raw_inputs"]["input_ids"] is input_ids
    assert result["_enactive_intermediates"]["raw_inputs"]["initial_noise"] is initial_noise


def test_get_action_returns_invalid_zero_action_without_calling_generator() -> None:
    model = _ConditionedModel(valid=False)

    result = EnactiveBase.get_action(
        model,
        input_ids=torch.tensor([[1, 2], [3, 4]]),
        action_dim=2,
    )

    assert model.generate_inputs is None
    assert result["valid"] is False
    assert result["action_pred"].shape == (2, 2, 2)
    assert result["action_pred_full"].shape == (2, 2, 4)
    assert torch.count_nonzero(result["action_pred"]) == 0


@pytest.mark.parametrize("with_prefix", (False, True))
def test_pi_generator_forwards_action_prefix_contract(with_prefix: bool) -> None:
    generator = object.__new__(ActionFlowGenerator)
    torch.nn.Module.__init__(generator)
    flow_model = _RecordingPiFlowModel()
    generator.flow_model = flow_model
    condition = BatchFeature({"nav_embeddings": torch.ones(1, 2, 3)})
    action_input = BatchFeature({"state": torch.zeros(1, 1, 2)})
    prefix = torch.tensor([[[1.0, 2.0]]]) if with_prefix else None
    prefix_length = 1 if with_prefix else None

    result = generator.get_action(
        condition=condition,
        images=torch.zeros(1, 1, 3, 2, 2),
        action_input=action_input,
        num_inference_steps=4,
        cfg_scale=1.0,
        initial_noise=torch.zeros(1, 2, 3),
        action_prefix=prefix,
        action_prefix_length=prefix_length,
    )

    assert result["action_pred"].shape == (1, 2, 3)
    assert flow_model.inputs["condition"] is condition
    assert flow_model.inputs["action_input"] is action_input
    assert flow_model.inputs["action_prefix"] is prefix
    assert flow_model.inputs["action_prefix_length"] == prefix_length


def test_pi_action_prefix_encoder_accepts_navigation_normalization_contract() -> None:
    class _NavigationNormalizer:
        @staticmethod
        def normalize_action_prefix(actions):
            return np.asarray(actions, dtype=np.float32) * 2.0

    model = SimpleNamespace(
        generator=SimpleNamespace(
            flow_model=SimpleNamespace(config=SimpleNamespace(action_dim=4))
        ),
        resolve_action_dim=lambda: 2,
    )
    encoded = encode_pi_policy_action_prefix(
        model,
        np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
        proprio_state=None,
        device=torch.device("cpu"),
        normalizer=_NavigationNormalizer(),
    )

    torch.testing.assert_close(
        encoded,
        torch.tensor([[[2.0, 4.0, 0.0, 0.0], [6.0, 8.0, 0.0, 0.0]]]),
    )


def test_conditioned_generator_rejects_missing_real_image_history() -> None:
    with pytest.raises(ValueError, match="requires real generator_images history"):
        ConditionedGenerator._encode_vision_tokens(object(), None)


def test_training_action_contract_validates_horizon_and_updates_representation_only() -> None:
    validated_horizons = []
    generator_cfg = SimpleNamespace(
        trajectory_representation="step_delta",
        use_absolute_trajectory=False,
    )
    flow_config = SimpleNamespace(
        trajectory_representation="step_delta",
        use_absolute_trajectory=False,
    )
    model = SimpleNamespace(
        action_horizon=50,
        validate_training_action_horizon=validated_horizons.append,
        config=SimpleNamespace(
            action_horizon=50,
            trajectory_representation="step_delta",
            use_absolute_trajectory=False,
            dit_config={
                "trajectory_representation": "step_delta",
                "use_absolute_trajectory": False,
                "generator_cfg": {
                    "trajectory_representation": "step_delta",
                    "use_absolute_trajectory": False,
                },
            },
        ),
        generator=SimpleNamespace(
            config=SimpleNamespace(
                generator_cfg=generator_cfg,
                trajectory_representation="step_delta",
                use_absolute_trajectory=False,
            ),
            flow_model=SimpleNamespace(config=flow_config),
        ),
        input_normalizer=None,
    )
    from types import MethodType
    from enactive.modeling.models.conditioned.model import ConditionedModel

    model.configure_action_data = MethodType(EnactiveBase.configure_action_data, model)
    model.conditioned_assembly = resolve_conditioned_assembly()
    model._update_generator_config = MethodType(ConditionedModel._update_generator_config, model)
    spec = ActionDatasetSpec(
        raw_config={},
        trajectory_representation="chunk_anchor",
        use_absolute_trajectory=True,
        action_horizon=50,
        key_action_horizon=None,
        valid_action_dim=14,
    )

    apply_model_action_contract(
        model,
        SimpleNamespace(tokenizer_path=None, embodiment_tag=None),
        SimpleNamespace(prompt_path="prompt.py"),
        spec,
    )

    assert validated_horizons == [50]
    assert model.action_horizon == 50
    assert model.config.action_horizon == 50
    assert model.config.trajectory_representation == "chunk_anchor"
    assert model.config.use_absolute_trajectory is True
    assert model.config.dit_config["trajectory_representation"] == "chunk_anchor"
    assert model.config.dit_config["use_absolute_trajectory"] is True
    assert model.config.dit_config["generator_cfg"]["trajectory_representation"] == "chunk_anchor"
    assert model.config.dit_config["generator_cfg"]["use_absolute_trajectory"] is True
    assert generator_cfg.trajectory_representation == "chunk_anchor"
    assert generator_cfg.use_absolute_trajectory is True
    assert flow_config.trajectory_representation == "chunk_anchor"
    assert flow_config.use_absolute_trajectory is True


@pytest.mark.parametrize("family", ["conditioned", "layerwise"])
def test_flow_family_updates_checkpoint_and_live_configs_without_changing_width(family) -> None:
    from enactive.modeling.models.conditioned.model import ConditionedModel
    from enactive.modeling.models.layerwise.model import LayerwiseModel
    from enactive.modeling.models.layerwise.action_flow.model import ActionFlowCore

    model_class = ConditionedModel if family == "conditioned" else LayerwiseModel
    model = object.__new__(model_class)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(dit_config={"generator_cfg": {"action_dim": 4}}, fast_tokenizer_type="bpe")
    model.generator = SimpleNamespace(
        config=SimpleNamespace(generator_cfg=SimpleNamespace(action_dim=4)),
        flow_model=SimpleNamespace(config=SimpleNamespace(action_dim=4)),
    )
    if family == "layerwise":
        model._execution = ActionFlowCore
        model.decoder_adapter = SimpleNamespace(requires_causal_understander=True)
    else:
        model.conditioned_assembly = resolve_conditioned_assembly()

    model.validate_training_action_dim(4)
    model.configure_action_training({"vlm_und_causal": False, "generator_mlp_dropout": 0.25}, key_action_horizon=3)
    model.set_state_input_mode("gen")
    model.set_knowledge_insulation(False)
    checkpoint = model.config.dit_config["generator_cfg"]
    for config in (model.generator.config.generator_cfg, model.generator.flow_model.config):
        assert vars(config) == checkpoint
    assert checkpoint["vlm_und_causal"] is (family == "layerwise")
    assert checkpoint["state_input_mode"] == "gen"
    assert checkpoint["enable_knowledge_insulation"] is False
    assert model.config.dit_config["key_action_horizon"] == 3
    assert model.resolve_action_dim() == 4
    model.generator.flow_model.config.action_dim = 7
    with pytest.raises(ValueError, match="flow action_dim=7"):
        model.validate_training_action_dim(4)


def test_history_token_normalization_uses_model_contract_without_generator_layout() -> None:
    encoded = []
    action_tokenizer = SimpleNamespace(
        special_token_names=["action"], delimiter_names={"hist_start": "start", "hist_end": "end"},
        encode_hist=lambda value: encoded.append(value) or [0],
    )
    model = SimpleNamespace(
        get_action_tokenizer=lambda: action_tokenizer,
        understander_processor=SimpleNamespace(tokenizer=SimpleNamespace(
            convert_tokens_to_ids={"start": 1, "action": 2, "end": 3}.__getitem__,
        )),
        action_normalization_bounds=lambda: (torch.tensor([0., -2.]), torch.tensor([10., 2.])),
    )
    result = EnactiveBase._history_action_token_ids(model, torch.tensor([[[5., 2.]]]))
    assert result == [[1, 2, 3]]
    torch.testing.assert_close(encoded[0], torch.tensor([[0., 1.]]))
