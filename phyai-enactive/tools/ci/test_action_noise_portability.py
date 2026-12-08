"""CPU configuration, batch plumbing and Pi initial-noise consumption contracts."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch
from transformers import BatchFeature

from enactive.runtime.inference.navigation import server_config
from enactive.modeling.models.layerwise.action_flow.flow_matching_generator import LayerwiseFlowMatchingGenerator
from tools.ci.test_action_noise import _NoiseModel, _prepare


@pytest.mark.parametrize("namespace,expected", [(None, "enactive"), ("", "enactive"),
                                               (" paired-test ", "paired-test")])
def test_server_config_and_noise_ignore_checkpoint_location(monkeypatch, tmp_path, namespace, expected):
    for name in tuple(os.environ):
        if name.startswith(("ENACTIVE_SIM_", "ENACTIVE_LAYERWISE_INFERENCE_")):
            monkeypatch.delenv(name)
    if namespace is not None:
        monkeypatch.setenv("ENACTIVE_SIM_ACTION_NOISE_NAMESPACE", namespace)
    # Only unrelated checkpoint metadata I/O is replaced. from_env and noise
    # normalization/derivation are the real runtime implementation.
    metadata = {
        "find_checkpoint_metadata_paths": ("fixture-vla_metadata.json", None),
        "resolve_hist_token_horizon": 4,
        "resolve_prompt_path": ("fixture-prompt.py", "fixture"),
        "resolve_understander_image_size_from_checkpoint": (6, 8),
        "resolve_valid_action_dim": 4,
        "resolve_embodiment_id": 0,
        "resolve_hist_key_action_horizon": 4,
        "resolve_canonical_history_target_path_length_m": 2.0,
        "resolve_canonical_sampling_rule": {"version": "arc_length_v1"},
        "resolve_state_input_mode": "und",
        "resolve_visual_memory_config": {},
        "resolve_understander_sampling_config": {},
        "resolve_trajectory_representation": "step_delta",
    }
    for name, value in metadata.items():
        monkeypatch.setattr(server_config, name, lambda *args, result=value, **kwargs: result)
    monkeypatch.setattr(server_config.HighPolicyConfig, "from_env",
                        lambda **kwargs: SimpleNamespace(scheduler="env_steps"))
    model = _NoiseModel()
    noises = []
    for checkpoint in ("old/run/checkpoint-10", "moved/renamed-policy"):
        monkeypatch.setenv("ENACTIVE_SIM_MODEL_PATH", str(tmp_path / checkpoint))
        cfg = server_config.NavigationServerConfig.from_env(tmp_path)
        assert cfg.action_noise_namespace == expected
        noises.append(_prepare(model, namespace=cfg.action_noise_namespace, base_seed=cfg.action_noise_seed,
                                mode=cfg.action_noise_mode, std=cfg.action_noise_std))
    assert noises[0].metadata["seed"] == noises[1].metadata["seed"]
    assert torch.equal(noises[0].initial_noise, noises[1].initial_noise)


def test_prepared_noise_is_consumed_in_batch_order_without_resampling(monkeypatch):
    model = _NoiseModel()
    requests = [_prepare(model, namespace=None, decision_index=index) for index in (2, 8, 3)]
    initial = torch.cat([request.initial_noise for request in requests], dim=0)
    assert torch.equal(initial[1], requests[1].initial_noise[0])

    flow = object.__new__(LayerwiseFlowMatchingGenerator)
    torch.nn.Module.__init__(flow)
    flow.generator_memory = None
    flow.config = SimpleNamespace(action_horizon=3, action_dim=4, pi0_use_cfg=False, state_input_mode="und")
    flow.num_inference_timesteps = 1
    flow._ensure_bound = lambda: None
    flow._get_und_context = lambda condition: BatchFeature({"inputs_embeds": torch.zeros(3, 1, 4)})
    flow._encode_prefix = lambda *args, **kwargs: ([], None, False)
    flow._build_action_gen = lambda actions, time: (actions, None)
    flow._build_gen_tokens = lambda und_context, state, action_features, generator_memory_context=None: (
        action_features, torch.ones(action_features.shape[:2], dtype=torch.bool),
        torch.zeros(action_features.shape[:2], dtype=torch.long),
    )
    flow._read_suffix = lambda **kwargs: torch.zeros_like(kwargs["gen_tokens"])
    flow._project_action_output = lambda output: output

    def unexpected_draw(*args, **kwargs):
        raise AssertionError("explicit initial_noise must not be resampled")

    monkeypatch.setattr(torch, "randn", unexpected_draw)
    output = flow.get_action(condition=BatchFeature({}), observation=BatchFeature({}),
                             action_input=BatchFeature({"state": torch.zeros(3, 1, 4)}), initial_noise=initial)
    # The neural velocity is a zero fixture: the real sampler must retain every
    # supplied latent, in request order, throughout its Euler loop.
    assert torch.equal(output["action_pred"], initial)
    for index, request in enumerate(requests):
        assert torch.equal(output["action_pred"][index], request.initial_noise[0])


@pytest.mark.parametrize("core", ["action_flow", "video_action_flow"])
def test_public_layerwise_sampling_consumes_runtime_noise(core):
    from tools.ci.test_layerwise_physical_history import _case

    model, inputs = _case(core, "paligemma", 2)
    model.eval()
    action_input = inputs.get("action_input", {"state": inputs.get("state")})
    prepared = _prepare(model, action_input=action_input, mode="stable")
    assert prepared.initial_noise.shape == (1, 2, model.resolve_action_dim())
    sampling = {key: value for key, value in inputs.items() if key not in {"noise", "time", "video_noise"}}
    if core == "video_action_flow":
        sampling["vision_latents"] = sampling.pop("video_latents")[:, :, :1]
    sampling.update(initial_noise=prepared.initial_noise, num_inference_steps=2)
    first = model.get_action(**sampling)["action_pred"]
    torch.randn(128)
    repeated = model.get_action(**sampling)["action_pred"]
    sampling["initial_noise"] = prepared.initial_noise + 1
    changed = model.get_action(**sampling)["action_pred"]
    torch.testing.assert_close(first, repeated, rtol=0, atol=0)
    assert not torch.equal(first, changed)


def test_public_conditioned_sampling_consumes_runtime_noise():
    from tools.ci.test_self_contained_parameter_dtype import _model

    model = _model("conditioned").float().eval()
    model.understander_processor = SimpleNamespace(tokenizer=None)
    action_input = BatchFeature({"state": torch.zeros(1, 1, 2)})
    prepared = _prepare(model, action_input=action_input, mode="stable")
    ids = torch.tensor([[1, 2, 3]])
    inputs = dict(input_ids=ids, attention_mask=torch.ones_like(ids), generator_images=None,
                  action_input=action_input, initial_noise=prepared.initial_noise, infer_generate=False)
    first = model.get_action(**inputs)["action_pred"]
    torch.randn(128)
    torch.testing.assert_close(first, model.get_action(**inputs)["action_pred"], rtol=0, atol=0)
    inputs["initial_noise"] = prepared.initial_noise + 1
    assert not torch.equal(first, model.get_action(**inputs)["action_pred"])
