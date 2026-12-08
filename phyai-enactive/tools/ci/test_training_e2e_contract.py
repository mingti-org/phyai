"""End-to-end contracts for training, checkpoint persistence, and inference.

Covers RTC prefix preservation, sample-stable random draws, global language
loss token counts, and node-local ZeRO-2 checkpoint validation.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import BatchFeature, Trainer

from cli.commands.ckpt import _checkpoint_summary
from enactive.core.checkpoint import training_callbacks
from enactive.core.checkpoint.schema import (
    CHECKPOINT_MANIFEST_SCHEMA,
    CHECKPOINT_MANIFEST_VERSION,
    load_checkpoint_manifest,
)
from enactive.core.checkpoint.sidecars import save_vla_checkpoint_metadata
from enactive.modeling.models.common.flow_matching_config import FlowmatchingGeneratorConfig
from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
from enactive.training.sft.vla_trainer import VLACoTrainer
from tools.ci.rtc_test_support import build_fake_pi_flow, make_pi_condition


def test_rtc_training_output_round_trips_through_checkpoint_to_inference(
    tmp_path: Path,
) -> None:
    """A trained prefix remains the same capability after checkpoint reload."""

    config = FlowmatchingGeneratorConfig(
        action_horizon=6,
        action_dim=2,
        state_input_mode="und",
        rtc_training_max_delay_steps=3,
        training_noise_std=1.0,
        pi0_use_cfg=False,
        inference_init_mode="zero",
    )
    captures: list[tuple[torch.Tensor, torch.Tensor]] = []
    flow = build_fake_pi_flow(config, captures=captures)
    actions = torch.arange(12, dtype=torch.float32).reshape(1, 6, 2) / 10.0
    action_input = BatchFeature(
        {
            "state": torch.zeros(1, 1, 2),
            "action": actions,
            "action_mask": torch.ones(1, 6, 2, dtype=torch.bool),
        }
    )
    noise_seed = torch.tensor([11])
    time_seed = torch.tensor([22])
    prefix_seed = torch.tensor([5])  # deterministic draw: D=3 for max_delay=3

    training_output = flow(
        make_pi_condition(1, 2),
        BatchFeature({}),
        action_input,
        noise_seeds=noise_seed,
        time_seeds=time_seed,
        rtc_prefix_seeds=prefix_seed,
    )
    assert int(training_output["fm_rtc_prefix_length"].item()) == 3
    assert len(captures) == 1

    # The prefix is clean (t=0) and the postfix uses the same per-sample t/noise
    # draw as the non-RTC flow, independent of worker/rank/batch topology.
    noisy, token_time = captures[0]
    expected_time = flow.sample_time(
        time_seed,
        batch_size=1,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    expected_noise = flow.sample_noise(
        noise_seed,
        shape=actions.shape,
        device=torch.device("cpu"),
    )
    expected_token_time = expected_time[:, None].expand(-1, 6).clone()
    expected_token_time[:, :3] = 0.0
    expected_noisy = (
        expected_token_time[:, :, None] * expected_noise
        + (1.0 - expected_token_time[:, :, None]) * actions
    )
    torch.testing.assert_close(token_time, expected_token_time, rtol=0.0, atol=0.0)
    torch.testing.assert_close(noisy, expected_noisy, rtol=0.0, atol=0.0)

    checkpoint = tmp_path / "checkpoint-17"
    checkpoint.mkdir()
    config_payload = ActionFlowConfig(action_horizon=6, dit_config={"generator_cfg": config.to_dict()}).to_dict()
    (checkpoint / "config.json").write_text(
        json.dumps(config_payload),
        encoding="utf-8",
    )
    save_vla_checkpoint_metadata(
        checkpoint,
        metadata_payload={"rtc_training_max_delay_steps": 3},
        manifest_payload={
            "schema": CHECKPOINT_MANIFEST_SCHEMA,
            "version": CHECKPOINT_MANIFEST_VERSION,
            "model_family": "layerwise",
            "metadata_file": "vla_metadata.json",
            "runtime": {"artifact_stage": "training", "action_horizon": 6},
        },
    )

    manifest = load_checkpoint_manifest(
        checkpoint / "checkpoint_manifest.json",
        config_path=checkpoint / "config.json",
    )
    assert manifest["model_family"] == "layerwise"
    summary = _checkpoint_summary(checkpoint)
    assert summary["rtc_training_max_delay_steps"] == 3
    assert "trained_prefix" in summary["rtc_strategies"]

    # Reload through the actual model config boundary, then use the same
    # inference denoiser that online handlers call.
    restored = ActionFlowConfig.from_pretrained(checkpoint)
    restored_cfg = FlowmatchingGeneratorConfig.from_dict(
        restored.dit_config["generator_cfg"]
    )
    assert restored_cfg.rtc_training_max_delay_steps == 3
    inference_flow = build_fake_pi_flow(restored_cfg, inference=True)
    inference_output = inference_flow._run_inference_denoising(
        und_context=make_pi_condition(1, 2)["pi_und_context"],
        state=torch.zeros(1, 1, 2),
        num_inference_steps=1,
        initial_noise=torch.full((1, 6, 2), 9.0),
        action_prefix=actions[:, :3],
        action_prefix_length=3,
        action_prefix_strategy="trained-prefix",
    )
    assert inference_output["rtc_strategy"] == "trained_prefix"
    assert int(inference_output["rtc_prefix_length"].item()) == 3
    torch.testing.assert_close(
        inference_output["action_pred"][:, :3],
        actions[:, :3],
        rtol=0.0,
        atol=0.0,
    )


def test_sample_stable_training_draws_survive_batch_partitioning() -> None:
    """The real Pi forward path gives each sample the same RTC draw in any batch."""

    config = FlowmatchingGeneratorConfig(
        action_horizon=6,
        action_dim=2,
        state_input_mode="und",
        rtc_training_max_delay_steps=3,
        pi0_use_cfg=False,
    )
    actions = torch.arange(24, dtype=torch.float32).reshape(2, 6, 2) / 10.0
    seeds = {
        "noise": torch.tensor([11, 12]),
        "time": torch.tensor([22, 23]),
        "prefix": torch.tensor([5, 7]),
    }

    def run(batch_actions: torch.Tensor, batch_seeds: dict[str, torch.Tensor]):
        captures: list[tuple[torch.Tensor, torch.Tensor]] = []
        flow = build_fake_pi_flow(config, captures=captures)
        output = flow(
            make_pi_condition(batch_actions.shape[0], 2),
            BatchFeature({}),
            BatchFeature(
                {
                    "state": torch.zeros(batch_actions.shape[0], 1, 2),
                    "action": batch_actions,
                    "action_mask": torch.ones(
                        batch_actions.shape[0], 6, 2, dtype=torch.bool
                    ),
                }
            ),
            noise_seeds=batch_seeds["noise"],
            time_seeds=batch_seeds["time"],
            rtc_prefix_seeds=batch_seeds["prefix"],
        )
        return output, captures[0]

    batched_output, (batched_noisy, batched_time) = run(actions, seeds)
    for index in range(2):
        single_output, (single_noisy, single_time) = run(
            actions[index : index + 1],
            {name: value[index : index + 1] for name, value in seeds.items()},
        )
        torch.testing.assert_close(
            batched_noisy[index], single_noisy[0], rtol=0.0, atol=0.0
        )
        torch.testing.assert_close(
            batched_time[index], single_time[0], rtol=0.0, atol=0.0
        )
        assert int(batched_output["fm_rtc_prefix_length"][index]) == int(
            single_output["fm_rtc_prefix_length"].item()
        )


def test_lm_precount_uses_global_valid_tokens_for_the_actual_ga_window(
    monkeypatch,
) -> None:
    """The trainer's pre-count path must reduce token counts before loss scaling."""

    trainer = object.__new__(VLACoTrainer)
    trainer._enactive_data_wait_profile_enabled = False
    trainer._language_loss_enabled = lambda: True
    trainer._count_lm_valid_tokens = lambda batch: torch.tensor(batch["tokens"])
    reduced: dict[str, object] = {}

    def reduce(value: torch.Tensor, reduction: str) -> torch.Tensor:
        reduced["value"] = value.clone()
        reduced["reduction"] = reduction
        return value * 2

    trainer.accelerator = SimpleNamespace(reduce=reduce)
    monkeypatch.setattr(
        Trainer,
        "get_batch_samples",
        lambda _self, _iterator, _num_batches, _device: (
            [{"tokens": 2}, {"tokens": 1}],
            torch.tensor(0),
        ),
    )

    batches, global_count = VLACoTrainer.get_batch_samples(
        trainer,
        iter(()),
        2,
        torch.device("cpu"),
    )
    assert [batch["tokens"] for batch in batches] == [2, 1]
    assert int(reduced["value"].item()) == 3
    assert reduced["reduction"] == "sum"
    assert int(global_count.item()) == 6


def test_zero2_finalizer_passes_the_node_local_rank_set(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """ZeRO-2 save validation must use the writing node's global rank range."""

    checkpoint_root = tmp_path / "run"
    (checkpoint_root / "checkpoint-9" / "global_step9").mkdir(parents=True)
    captured: dict[str, object] = {}

    def validate(_checkpoint, **kwargs):
        captured.update(kwargs)
        return {}

    monkeypatch.setattr(
        training_callbacks,
        "validate_policy_checkpoint_node_local_save_candidate",
        validate,
    )
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    callback = training_callbacks.CheckpointArtifactFinalizerCallback()
    args = SimpleNamespace(
        output_dir=str(checkpoint_root),
        should_save=True,
        save_on_each_node=True,
        world_size=16,
        process_index=10,
        local_process_index=2,
    )
    state = SimpleNamespace(global_step=9)

    callback.on_save(args, state, control=object())

    assert captured["expected_global_step"] == 9
    assert captured["expected_world_size"] == 16
    assert captured["expected_local_world_size"] == 8
    assert captured["deepspeed_local_ranks"] == tuple(range(8, 16))
