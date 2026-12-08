"""Real layerwise video/action runtime/packer and LM head, with a tiny token generator."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from enactive.modeling.models.layerwise.model import LayerwiseModel
from enactive.modeling.models.layerwise.components import build_generator_core, generator_core_spec
from enactive.modeling.models.layerwise.video_action_flow.runtime import prepare_mot_lm_labels
from enactive.modeling.models.layerwise.video_action_flow.config import normalize_action_config


class _Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.3))
        self.generator_memory = None

    def forward_tokens(self, *, understander, input_ids, vision_tokens, action_tokens, return_und_output, **kwargs):
        vision = [tokens * self.scale for tokens in vision_tokens]
        actions = [tokens * self.scale for tokens in action_tokens]
        result = (vision, None, actions)
        if return_und_output:
            result += (understander.embedding(input_ids),)
        return result


class _Cognitive(nn.Module):
    def forward(self, **kwargs):
        return SimpleNamespace(tokens=torch.ones(1, 2, 3), token_mask=None)


def _model():
    model = object.__new__(LayerwiseModel)
    nn.Module.__init__(model)
    model._execution = build_generator_core("video_action_flow")
    model.stream_capabilities = generator_core_spec("video_action_flow").capabilities
    model.config = SimpleNamespace(
        vae_scale_factor_temporal=1, geometry_memory={}, cognitive_map={}, state_input_mode="und",
        **normalize_action_config(action_dim=2, generator_visibility_mode="all_visible"),
    )
    model.understander = nn.Module()
    model.understander.config = SimpleNamespace(enable_fps_modulation=False, latent_patch_size=1)
    model.understander.embedding = nn.Embedding(16, 3)
    model.understander.lm_head = nn.Linear(3, 16)
    model.generator = _Generator()
    model.generator.config = SimpleNamespace(enable_fps_modulation=False, latent_patch_size=1)
    model.domain_id = 0
    model.raw_action_dim = 2
    model._discrete_action_classifier = lambda: None
    return model


def _batch():
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8], [2, 3, 4, 5, 6, 7, 8, 9]])
    labels = ids.clone()
    labels[1, 3:] = -100
    return dict(input_ids=ids, labels=labels, attention_mask=torch.ones_like(ids),
                video_latents=torch.ones(2, 1, 2, 1, 1), actions=torch.ones(2, 2, 2))


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("statistics", [False, True])
def test_video_action_default_sum_count_gradients_and_non_lm_losses(empty, statistics):
    torch.manual_seed(32)
    model = _model()
    reference = deepcopy(model)
    batch = _batch()
    if empty:
        batch["labels"].fill_(-100)
    rng = torch.get_rng_state()
    outputs = model(**batch, return_lm_statistics=statistics)
    final_labels = torch.cat(prepare_mot_lm_labels(reference, batch))
    logits = reference.understander.lm_head(reference.understander.embedding(batch["input_ids"]))
    expected_sum = F.cross_entropy(logits.reshape(-1, 16), final_labels.reshape(-1), reduction="sum")
    count = (final_labels != -100).sum()
    torch.testing.assert_close(outputs["loss_lm_sum"], expected_sum)
    torch.testing.assert_close(outputs["loss_lm"], expected_sum / count.clamp_min(1))
    assert count == model.count_lm_valid_tokens(batch) == outputs["lm_valid_token_count"]
    assert outputs["loss_lm_sum"].requires_grad
    if statistics:
        assert outputs["lm_valid_tokens_per_sample"].sum() == count
        assert not outputs["lm_loss_sum_per_sample"].requires_grad
    outputs["loss_lm"].backward()
    (expected_sum / count.clamp_min(1)).backward()
    for actual, expected in zip(model.understander.parameters(), reference.understander.parameters()):
        torch.testing.assert_close(actual.grad, expected.grad)
        assert torch.isfinite(actual.grad).all()
        if empty:
            assert torch.count_nonzero(actual.grad) == 0
    torch.set_rng_state(rng)
    disabled = model(**batch, compute_lm_loss=False, return_lm_statistics=True, return_lm_logits=True)
    assert not any("lm" in key for key in disabled)
    for key in ("loss_action", "action_loss", "vision_loss"):
        torch.testing.assert_close(disabled[key], outputs[key], rtol=0, atol=0)
    disabled["loss"].backward()
    assert torch.isfinite(model.generator.scale.grad) and model.generator.scale.grad != 0


@pytest.mark.parametrize("geometry,cognitive", [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize("missing_labels", [False, True])
def test_memory_final_label_count_matches_forward_without_encoder_prepass(geometry, cognitive, missing_labels):
    model = _model()
    batch = _batch()
    batch["geometry_token_spans"] = torch.tensor([2, 4])  # B=2 must not be mistaken for [B, ...].
    batch["cognitive_map_token_spans"] = torch.tensor([[5, 7], [5, 7]])
    batch["geometry_memory_pixel_values"] = torch.ones(2, 1, 3, 2, 2)
    batch["visual_memory_pose_delta"] = torch.ones(2, 1, 3)
    model.config.geometry_memory = {"enabled": geometry}
    model.config.cognitive_map = {"enabled": cognitive}
    model.understander.geometry_memory = nn.Identity()
    model.understander.geometry_projector = SimpleNamespace(_enabled=True)
    model.cognitive_map = _Cognitive()
    calls = []
    model._project_geometry_memory = lambda **_: (calls.append(1) or {"geometry_inputs_embeds": torch.ones(1, 2, 3)})
    if missing_labels:
        batch.pop("labels")
        batch.pop("attention_mask")
    expected = batch.get("labels", batch["input_ids"]).clone()
    expected[:, :-1] = expected[:, 1:].clone()
    expected[:, -1] = -100
    if geometry:
        expected[:, 1:4] = -100
    if cognitive:
        expected[:, 4:7] = -100
    before = torch.get_rng_state()
    count = model.count_lm_valid_tokens(batch)
    assert not calls and torch.equal(before, torch.get_rng_state())
    torch.testing.assert_close(torch.cat(prepare_mot_lm_labels(model, batch)), expected)
    outputs = model(**batch, return_lm_statistics=True)
    assert count == (expected != -100).sum() == outputs["lm_valid_token_count"]
    assert count == outputs["lm_valid_tokens_per_sample"].sum()
    assert len(calls) == (2 if geometry else 0)


@pytest.mark.parametrize("shape", ["vector", "row"])
def test_single_sample_optional_mask_and_label_shape(shape):
    model = _model()
    batch = {key: value[:1] for key, value in _batch().items()}
    batch.pop("attention_mask")
    if shape == "vector":
        for key in ("input_ids", "labels"):
            batch[key] = batch[key][0]
    assert model(**batch)["lm_valid_token_count"] == model.count_lm_valid_tokens(batch) == 7


def test_invalid_memory_spans_and_missing_lm_head_fail_explicitly():
    model = _model()
    batch = _batch()
    model.config.cognitive_map = {"enabled": True}
    model.cognitive_map = _Cognitive()
    batch["visual_memory_pose_delta"] = torch.ones(2, 1, 3)
    for span in (None, torch.tensor([-1, 2]), torch.tensor([4, 20])):
        batch["cognitive_map_token_spans"] = span
        with pytest.raises(ValueError, match="span"):
            model.count_lm_valid_tokens(batch)
    batch["cognitive_map_token_spans"] = torch.tensor([2, 5])
    with pytest.raises(ValueError, match="token count"):
        model(**batch)
    model.config.cognitive_map = {}
    model.understander.lm_head = None
    with pytest.raises(RuntimeError, match="LM head"):
        model(**batch)
    assert torch.isfinite(model(**batch, compute_lm_loss=False)["loss"])


def test_memory_overlap_and_missing_promised_tokens_fail():
    model = _model()
    batch = _batch()
    model.config.geometry_memory = {"enabled": True}
    model.config.cognitive_map = {"enabled": True}
    model.understander.geometry_memory = nn.Identity()
    model.understander.geometry_projector = SimpleNamespace(_enabled=True)
    model.cognitive_map = _Cognitive()
    batch.update(geometry_memory_pixel_values=torch.ones(2, 1, 3, 2, 2),
                 visual_memory_pose_delta=torch.ones(2, 1, 3),
                 geometry_token_spans=torch.tensor([2, 4]), cognitive_map_token_spans=torch.tensor([3, 5]))
    with pytest.raises(ValueError, match="overlaps"):
        model.count_lm_valid_tokens(batch)
    batch["cognitive_map_token_spans"] = torch.tensor([5, 7])
    model._project_geometry_memory = lambda **_: {}
    with pytest.raises(RuntimeError, match="returned no tokens"):
        model(**batch)
    model.config.geometry_memory = {}
    model.cognitive_map.forward = lambda **_: SimpleNamespace(tokens=None)
    with pytest.raises(RuntimeError, match="returned no tokens"):
        model(**batch)


def test_visual_and_padding_masks_share_exact_count():
    model = _model()
    model.understander.config.image_token_id = 3
    batch = _batch()
    batch["attention_mask"][:, 5:] = 0
    expected = batch["labels"].clone()
    expected[:, :-1] = expected[:, 1:].clone()
    expected[:, -1] = -100
    expected[batch["input_ids"] == 3] = -100
    expected[~batch["attention_mask"].bool()] = -100
    torch.testing.assert_close(torch.cat(prepare_mot_lm_labels(model, batch)), expected)
    assert model.count_lm_valid_tokens(batch) == (expected != -100).sum() == model(**batch)["lm_valid_token_count"]


def test_lm_disabled_preserves_independent_discrete_action_head():
    model = _model()
    batch = _batch()
    batch["discrete_action_target"] = torch.zeros(2, dtype=torch.long)
    model._discrete_action_classifier = lambda: True
    model._compute_discrete_action_outputs = lambda **kwargs: {
        "loss_discrete_action": kwargs["und_output"].square().mean(),
        "loss_discrete_action_weighted": 2 * kwargs["und_output"].square().mean(),
    }
    outputs = model(**batch, compute_lm_loss=False, return_lm_statistics=True, return_lm_logits=True)
    assert not any("lm" in key for key in outputs)
    torch.testing.assert_close(outputs["loss"], outputs["vision_loss"] + outputs["loss_action"]
                               + outputs["loss_discrete_action_weighted"])
    outputs["loss_discrete_action_weighted"].backward()
    assert model.understander.embedding.weight.grad.abs().sum() > 0
    assert model.understander.lm_head.weight.grad is None


@pytest.mark.parametrize("geometry", [False, True])
def test_text_only_visual_slot_removal_precedes_count_and_memory_spans(geometry):
    model = _model()
    batch = _batch()
    model.understander_vit_enabled = False
    model.understander.vlm_model = SimpleNamespace(config=SimpleNamespace(image_token_id=3))
    if geometry:
        model.config.geometry_memory = {"enabled": True}
        model.understander.geometry_memory = nn.Identity()
        model.understander.geometry_projector = SimpleNamespace(_enabled=True)
        model._project_geometry_memory = lambda **_: {"geometry_inputs_embeds": torch.ones(1, 2, 3)}
        batch["geometry_memory_pixel_values"] = torch.ones(2, 1, 3, 2, 2)
        batch["geometry_token_spans"] = torch.tensor([4, 6])
    labels = torch.stack([row[ids != 3] for row, ids in zip(batch["labels"], batch["input_ids"])])
    labels[:, :-1] = labels[:, 1:].clone()
    labels[:, -1] = -100
    if geometry:
        labels[:, 2:5] = -100  # Shared original [4,6] moves to [3,5].
    expected = (labels != -100).sum()
    torch.testing.assert_close(torch.cat(prepare_mot_lm_labels(model, batch)), labels)
    assert model.count_lm_valid_tokens(batch) == expected
    assert model(**batch)["lm_valid_token_count"] == expected
