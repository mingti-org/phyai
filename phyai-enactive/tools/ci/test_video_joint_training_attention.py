"""Joint video/action training must preserve the two streams and their visibility."""

import pytest
import torch

from enactive.modeling.models.layerwise.model import LayerwiseModel
from enactive.modeling.ops.attention import ATTENTION, SDPAMask
from enactive.modeling.ops.attention_spec import (
    ATTENTION_QK_SOFTMAX_FP32_EAGER,
    ATTENTION_SCALED_DOT_PRODUCT_SDPA,
)
from tools.ci.test_layerwise_qwen35_adapter import native_video_vlm  # noqa: F401
from tools.ci.test_video_action_state import _batch, _sample, video_model  # noqa: F401


def _compare_training(split, joint, batch):
    batch.update(noise=torch.randn_like(batch["actions"]), video_noise=torch.randn_like(batch["video_latents"]),
                 time=torch.tensor([0.37]), compute_lm_loss=True, labels=batch["input_ids"], return_lm_logits=True)
    expected = split(**batch)
    actual = joint(**batch)
    for key in ("lm_logits", "vision_loss", "loss_action", "loss"):
        torch.testing.assert_close(actual[key], expected[key], atol=1e-5, rtol=2e-5, msg=key)
    expected["loss"].backward()
    actual["loss"].backward()
    for (name, reference), (_, parameter) in zip(split.named_parameters(), joint.named_parameters(), strict=True):
        if reference.grad is None:
            assert parameter.grad is None, name
        else:
            torch.testing.assert_close(parameter.grad, reference.grad, atol=2e-6, rtol=3e-5, msg=name)
    assert joint.understander.embed_tokens.weight.grad.count_nonzero()
    assert joint.generator.layers[0].self_attn.add_q_proj.weight.grad.count_nonzero()


@pytest.mark.parametrize("checkpointing", [False, True])
@pytest.mark.parametrize("operator", [ATTENTION_SCALED_DOT_PRODUCT_SDPA, ATTENTION_QK_SOFTMAX_FP32_EAGER],
                         ids=["sdpa", "eager"])
def test_video_joint_loss_logits_and_gradients_match_split(video_model, checkpointing, operator):  # noqa: F811
    settings = dict(generator_visibility_mode="condition_block_causal", operators={"mot_attention": operator.to_dict()})
    split = video_model(**settings).train()
    joint = video_model(**settings, training_attention_execution="joint").train()
    joint.load_state_dict(split.state_dict(), strict=True)
    if checkpointing:
        joint.gradient_checkpointing_enable({"use_reentrant": False})

    batch = _batch()
    batch["attention_mask"][:, -1] = 0
    batch["und_ar_mask"] = torch.tensor([[0, 1, 0]])
    _compare_training(split, joint, batch)


@pytest.mark.parametrize("native_video_vlm", ["qwen3_vl", "paligemma", "gemma3"], indirect=True)
def test_video_joint_preserves_visual_and_generator_gradients(video_model, native_video_vlm):  # noqa: F811
    backend, source, ids, visual = native_video_vlm
    config = backend.build_vlm_config_dict(vlm_config=source.config, vlm_path="", torch_dtype=torch.float32,
                                          device="cpu", attn_implementation="sdpa")
    settings = dict(vlm_config=config, understander_backend=backend.name, understander_vit_enabled=True,
                    generator_hidden_size=24, generator_intermediate_size=48)
    split = video_model(**settings).train()
    split.understander.vlm_model.load_state_dict(source.state_dict())
    joint = video_model(**settings, training_attention_execution="joint").train()
    joint.load_state_dict(split.state_dict())
    batch = _batch()
    batch.update(input_ids=ids, attention_mask=torch.ones_like(ids), und_ar_mask=torch.tensor([[0, 0, 0, 0, 1, 1]]),
                 **visual)
    if backend.name == "gemma3":
        batch["token_type_ids"] = (ids == source.config.image_token_id).long()
    _compare_training(split, joint, batch)
    assert any(p.grad is not None and p.grad.count_nonzero() for p in joint.understander.vision_encoder.parameters())


def test_reloaded_video_joint_runs_one_combined_attention_per_layer_and_preserves_cache(video_model, tmp_path, monkeypatch):  # noqa: F811
    split = video_model().eval()
    joint = video_model(training_attention_execution="joint")
    joint.load_state_dict(split.state_dict(), strict=True)
    joint.save_pretrained(tmp_path)
    reloaded = LayerwiseModel.from_pretrained(tmp_path, torch_dtype="auto").eval()
    calls = []
    resolve = ATTENTION.resolve

    def trace(selection):
        operator = resolve(selection)

        def run(query, key, value, mask, **kwargs):
            visibility = mask.mask if isinstance(mask, SDPAMask) else mask
            calls.append((query.shape[2], key.shape[2], visibility))
            return operator(query, key, value, mask, **kwargs)

        return run

    batch = _batch()
    prefix = batch["input_ids"].shape[-1]
    with monkeypatch.context() as scoped:
        scoped.setattr(ATTENTION, "resolve", trace)
        reloaded(**batch, und_ar_mask=torch.tensor([[0, 0, 1]]))
    assert len(calls) == len(reloaded.generator.layers)
    for queries, keys, mask in calls:
        assert queries == keys and queries > prefix
        mask = mask.reshape(queries, keys)
        assert torch.equal(mask[:prefix, :prefix], torch.ones(prefix, prefix, dtype=torch.bool).tril())
        assert not mask[:prefix, prefix:].any()
        assert mask[prefix:, :prefix - 1].all() and not mask[prefix:, prefix - 1].any()
    with torch.no_grad():
        actions, condition = _sample(reloaded, batch)
        expected, split_condition = _sample(split, batch)
    torch.testing.assert_close(actions, expected, rtol=0, atol=0)
    torch.testing.assert_close(condition["und_kv_cache"], split_condition["und_kv_cache"], rtol=0, atol=0)
