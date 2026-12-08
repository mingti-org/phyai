"""Parity: the two conditioned-generator exporters must describe the same generator.

``export_conditioned_init`` strict-loads the standalone generator's weights into the
conditioned model, so ``build_default_conditioned_generator_config`` (standalone-generator
init) and the ``generator_cfg`` produced by ``build_conditioned_config_dict`` (conditioned
init) must describe an architecturally identical generator. Any drift here —
historically ``q_sources`` / ``kv_sources``, which changes the ``state_encoder``
output dim — makes the conditioned init crash inside ``load_state_dict``.

This locks the contract at the config level: no checkpoints, no GPU, instant.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch

from enactive.modeling.models.conditioned.init_export import (
    _assert_generator_matches_understander,
    build_conditioned_config_dict,
)
from enactive.modeling.models.conditioned.generator_init_export import build_default_conditioned_generator_config
from enactive.modeling.models.common.flow_matching_config import FlowmatchingGeneratorConfig
from enactive.modeling.models.conditioned.generator_config import CONDITIONED_GENERATOR_CONDITION_DIM


# Fields whose value determines a generator parameter's name or shape, hence must
# agree between the two exporters for the strict load_state_dict to succeed.
_SHAPE_FIELDS = (
    "und_embedding_dim",
    "input_embedding_dim",
    "hidden_size",
    "max_state_dim",
    "action_dim",
    "action_horizon",
    "num_target_vision_tokens",
)


def _conditioned_generator_cfg(hidden_size: int) -> FlowmatchingGeneratorConfig:
    """generator_cfg as the conditioned init builds it for a given understander size."""
    src = SimpleNamespace(
        model_type="qwen3_vl",
        text_config=SimpleNamespace(hidden_size=hidden_size),
    )
    raw = build_conditioned_config_dict(
        source_vlm_config=src,
        vlm_path="<unused>",
        prompt_path=None,
        torch_dtype=torch.bfloat16,
        device="cpu",
    )["dit_config"]["generator_cfg"]
    return FlowmatchingGeneratorConfig(**raw)


def _cross_attention_dim(cfg: FlowmatchingGeneratorConfig) -> int:
    dm = cfg.diffusion_model_cfg
    return dm["cross_attention_dim"] if isinstance(dm, dict) else dm.cross_attention_dim


def _state_encoder_out_dim(cfg: FlowmatchingGeneratorConfig) -> int:
    """Return the state projection width implied by the Q/KV routing."""
    if "state" in cfg.q_sources:
        return cfg.input_embedding_dim
    if "state" in cfg.kv_sources:
        return _cross_attention_dim(cfg)
    raise AssertionError("state must be routed via q_sources or kv_sources")


def test_conditioned_generator_exporters_agree_at_matching_hidden_size():
    # The standalone is pretrained for CONDITIONED_GENERATOR_CONDITION_DIM-dim conditioning;
    # the conditioned init must build the same generator for that understander hidden_size.
    standalone = build_default_conditioned_generator_config().generator_cfg
    conditioned = _conditioned_generator_cfg(CONDITIONED_GENERATOR_CONDITION_DIM)

    # q/kv routing must match (the historical drift) ...
    assert list(standalone.q_sources) == list(conditioned.q_sources)
    assert list(standalone.kv_sources) == list(conditioned.kv_sources)
    # ... and so must every shape-determining field, including cross_attention_dim
    # and the derived state_encoder output dim that actually crashed the load.
    for field in _SHAPE_FIELDS:
        assert getattr(standalone, field) == getattr(conditioned, field), field
    assert _cross_attention_dim(standalone) == _cross_attention_dim(conditioned)
    assert _state_encoder_out_dim(standalone) == _state_encoder_out_dim(conditioned)


def test_state_encoder_routes_state_through_queries():
    # Regression guard for the specific bug: state in q_sources => input_embedding_dim
    # (1536), NOT cross_attention_dim (2048).
    standalone = build_default_conditioned_generator_config().generator_cfg
    assert "state" in standalone.q_sources and "state" not in standalone.kv_sources
    assert _state_encoder_out_dim(standalone) == standalone.input_embedding_dim


def test_understander_hidden_size_must_match_condition_dim():
    standalone = build_default_conditioned_generator_config().generator_cfg
    # Matching understander: accepted.
    _assert_generator_matches_understander(
        standalone, hidden_size=CONDITIONED_GENERATOR_CONDITION_DIM, condition_projector="identity", generator_path="<ok>"
    )
    # Mismatched understander: rejected before any strict load.
    raised = False
    try:
        _assert_generator_matches_understander(
            standalone, hidden_size=CONDITIONED_GENERATOR_CONDITION_DIM * 2, condition_projector="identity", generator_path="<bad>"
        )
    except ValueError:
        raised = True
    assert raised, "a non-matching understander hidden_size must be rejected"


if __name__ == "__main__":
    test_conditioned_generator_exporters_agree_at_matching_hidden_size()
    test_state_encoder_routes_state_through_queries()
    test_understander_hidden_size_must_match_condition_dim()
    print("conditioned generator parity: all checks passed")
