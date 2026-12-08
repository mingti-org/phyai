"""Numerical and lifecycle tests for native RLT (no robot or feature weights)."""

from __future__ import annotations


import pytest
import torch

from enactive.modeling.models.common.rlt_actor import RLTActor
from tools.checkpoint.convert_rlinf_rlt import map_rlt_checkpoint
from enactive.modeling.components.representation_tokens import (
    RLTTokenTransformer,
    normalize_rlt_config,
)


def encoding(dim=2):
    return {
        "version": "chunk_anchor_v1",
        "delta_mask": [True] * dim,
        "scale": [1.0] * dim,
        "center": [0.0] * dim,
        "source_to_robot_scale": [1.0] * dim,
        "source_to_robot_offset": [0.0] * dim,
    }


def observation(batch=2, chunk=3):
    return {
        "z_rl": torch.randn(batch, 8),
        "proprio": torch.randn(batch, 2) * 0.02,
        "ref_chunk": torch.randn(batch, chunk, 2) * 0.1,
    }


def test_mapping_splits_packed_attention_and_transposes_mlp_without_loss():
    source = {
        "model.img.encoder.layers.0.attn.in_proj_weight": torch.arange(24).reshape(6, 4),
        "model.llm.layers.0.mlps.0.w_gating": torch.arange(48).reshape(2, 4, 6),
        "rlt_module.encoder.prefix_pos_enc": torch.ones(4, 8),
        "rlt_module.decoder.decoder_pos_enc": torch.ones(4, 8),
    }
    mapped, ledger = map_rlt_checkpoint(source)
    assert set(ledger) == set(source)
    attention = torch.cat([mapped[key] for key in ledger["model.img.encoder.layers.0.attn.in_proj_weight"]])
    assert torch.equal(attention, source["model.img.encoder.layers.0.attn.in_proj_weight"])
    mlp = torch.stack([mapped[key].T for key in ledger["model.llm.layers.0.mlps.0.w_gating"]])
    assert torch.equal(mlp, source["model.llm.layers.0.mlps.0.w_gating"])
    with pytest.raises(ValueError, match="Unmapped"):
        map_rlt_checkpoint({**source, "unknown.weight": torch.ones(1)})
    with pytest.raises(ValueError, match="trained RLT encoder"):
        map_rlt_checkpoint({"model.action_in_proj.weight": torch.ones(1)})


def test_token_padding_is_invisible_and_prefix_is_detached_for_reconstruction():
    torch.manual_seed(4)
    module = RLTTokenTransformer(input_dim=8, embed_dim=8, prefix_seq_len=5, num_layers=1, num_heads=2)
    prefix = torch.randn(2, 5, 8, requires_grad=True)
    mask = torch.tensor([[True, True, True, False, False]] * 2)
    changed = prefix.detach().clone()
    changed[:, 3:] = 10000
    torch.testing.assert_close(module.encode_flat(prefix, mask), module.encode_flat(changed, mask), rtol=0, atol=0)
    loss, _ = module.loss(prefix, mask)
    loss.backward()
    assert prefix.grad is None
    assert module.encoder.rl_token_embed.grad is not None


def test_representation_structure_rejects_runtime_weights_and_precision():
    config = normalize_rlt_config({"embed_dim": 16, "num_heads": 4})
    assert config["prefix_seq_len"] == 1024
    for obsolete in ("alpha", "compute_dtype", "enabled", "image_only", "use_mask"):
        with pytest.raises(ValueError, match="Unknown"):
            normalize_rlt_config({obsolete: 1})
    with pytest.raises(ValueError, match="divisible"):
        normalize_rlt_config({"embed_dim": 15, "num_heads": 4})


def test_actor_is_bounded_but_decoded_absolute_joint_targets_can_exceed_unit_interval():
    actor = RLTActor(z_dim=8, proprio_dim=2, action_dim=2, chunk_size=3, hidden_dim=16, action_encoding=encoding())
    with torch.no_grad():
        actor.actor_mean.weight.zero_()
        actor.actor_mean.bias.fill_(2.1)
    obs = observation()
    obs["proprio"].fill_(2)
    assert torch.all(actor(obs).abs() <= 1)
    assert torch.all(actor.physical_actions(obs) > 1)
    with pytest.raises(ValueError, match="shorter"):
        actor(observation(chunk=2))


def test_td_backup_uses_actual_duration_and_terminal_mask():
    from enactive.training.rl.common.rlt_returns import discounted_target

    rewards = torch.tensor([[1.0, 2.0, 999.0], [3.0, 999.0, 999.0]])
    valid = torch.tensor([[True, True, False], [True, False, False]])
    target = discounted_target(rewards, valid, torch.tensor([True, False]), torch.tensor([[10.0], [999.0]]), 0.5)
    torch.testing.assert_close(target, torch.tensor([[4.5], [3.0]]))
    with pytest.raises(ValueError, match="contiguous"):
        discounted_target(
            rewards, torch.tensor([[True, False, True], [True, False, False]]), torch.zeros(2), torch.ones(2, 1), 0.5
        )
