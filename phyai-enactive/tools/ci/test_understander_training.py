"""Exercise the shared training lifecycle with a real small VLM and FAST codec."""

from __future__ import annotations

import json

from accelerate.state import AcceleratorState
import numpy as np
import pytest
import torch
from transformers import PaliGemmaForConditionalGeneration, TrainerCallback

from enactive.data.common.result import VLADataBuildResult, physical_state_layout
from enactive.modeling.models.common.registry import load_enactive_model
from enactive.training.sft.args import (
    CoTrainDataArguments,
    EnactiveTrainingArguments,
    ModelArguments,
    TrainingRuntimeArguments,
)
from enactive.training.sft import train_builder
from tools.ci.test_understander_model import _processor, _vlm_config


@pytest.fixture(autouse=True)
def _isolated_accelerator_state(monkeypatch):
    AcceleratorState._reset_state(reset_partial_state=True)
    monkeypatch.setenv("ACCELERATE_MIXED_PRECISION", "no")
    try:
        yield
    finally:
        AcceleratorState._reset_state(reset_partial_state=True)


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
])
@pytest.mark.parametrize("state_width", [8, 13])
def test_shared_training_builds_fast_targets_with_context_none_and_saves_policy(
    tmp_path, monkeypatch, state_width, device,
):
    torch.manual_seed(17)
    source = tmp_path / "vlm"
    processor = _processor()
    processor.save_pretrained(source)
    source_vlm = PaliGemmaForConditionalGeneration(_vlm_config(len(processor.tokenizer)))
    original = source_vlm.get_input_embeddings().weight.detach().clone()
    source_vlm.save_pretrained(source)
    data_config = tmp_path / "data.yaml"
    data_config.write_text(
        "action_horizon: 4\ntrajectory_representation: step_delta\n"
        "datasets:\n- adapter: libero_joint_action\n  path: unused\n",
        encoding="utf-8",
    )
    stats = {
        name: {"q01": [-1.0] * width, "q99": [1.0] * width}
        for name, width in (("state", state_width), ("action", 7))
    }
    samples = [
        {
            "rgb_views": {
                "base": np.full((8, 8, 3), 50 + index, dtype=np.uint8),
                "left_wrist": np.full((8, 8, 3), 150 + index, dtype=np.uint8),
            },
            "state": np.linspace(-0.4, 0.4, state_width, dtype=np.float32),
            "actions": np.linspace(-0.4, 0.4, 28, dtype=np.float32).reshape(4, 7),
            "instruction": "word1 word2",
            "sample_meta": {"source": "synthetic_physical", "action_is_pad": [False, False, False, True]},
        }
        for index in range(2)
    ]
    builds = []
    features = {
        "modalities": {
            "video": {"base": {}, "left_wrist": {}},
            "state": {"state": {"shape": [state_width]}},
            "action": {"actions": {"shape": [7]}},
        },
        "statistics": {"state": {"state": stats["state"]}, "action": {"actions": stats["action"]}},
    }

    def build_physical_data(**kwargs):
        builds.append(kwargs)
        return VLADataBuildResult(
            data_kind="trajectory",
            train_dataset=samples,
            eval_dataset=None,
            norm_stats=stats,
            sample_contract="libero_joint_physical_v1",
            checkpoint_metadata={"physical": features},
            state_layouts=(physical_state_layout(features),),
        )

    # Only replace external dataset I/O. Config resolution, init export/loading,
    # feature adaptation, processor, codec, collator, Trainer, and saves are real.
    monkeypatch.setattr(train_builder, "build_vla_data", build_physical_data)
    output = tmp_path / "training"
    model_args = ModelArguments(
        model_type="understander", understander_backend="paligemma", action_dim=8,
        action_token_max_length=64, state_input_mode="und",
        visual_memory_type="native",
    )
    data_args = CoTrainDataArguments(
        vla_dataset_config_path=str(data_config),
        prompt_path="scripts/configs/prompts/openpi_pi05_state_instruction.py",
        understander_memory_size=2,
    )
    runtime_args = TrainingRuntimeArguments(
        tune_vlm=True, tune_dit=False, tune_bridge=False,
        context_mix="none=1.0", fast_tokenizer_type="pi_fast",
        fast_bpe_dir="enactive/modeling/components/fast_tokenizer/bpe_assets_pi_native",        online_policy_contract="manipulation",
        objectives=json.dumps({"action": 1.0, "language": {"weight": 0.0, "target": "language"}}),
        compute_precision="fp32", parameter_precision="fp32", optimizer_precision="fp32",
    )
    training_args = EnactiveTrainingArguments(
        output_dir=str(output), use_cpu=device == "cpu", report_to="none", disable_tqdm=True,
        per_device_train_batch_size=2, max_steps=1, learning_rate=0.01,
        dataloader_num_workers=0, dataloader_pin_memory=False,
        save_strategy="steps", save_steps=1, logging_steps=1,
    )
    context = train_builder.TrainingContext(
        torch_dtype=torch.float32, compute_dtype=torch.float32, compute_precision="fp32",
        world_size=1, rank=0, is_main_process=True,
    )
    from enactive.modeling.models.understander.init_export import export_understander_init
    import shutil
    init = tmp_path / "init"
    export_understander_init(output_dir=str(init), vlm_path=str(source), understander_backend="paligemma",
                            action_dim=8, action_token_max_length=64,
                            prompt_path=data_args.prompt_path, fast_tokenizer_type=runtime_args.fast_tokenizer_type,
                            fast_bpe_dir=runtime_args.fast_bpe_dir, torch_dtype=torch.float32,
                            action_horizon=4)
    shutil.rmtree(source)

    class VerifyTrainingDevice(TrainerCallback):
        def on_train_begin(self, args, state, control, *, model, **kwargs):
            assert {parameter.device.type for parameter in model.parameters() if parameter.requires_grad} == {device}

    callbacks = [VerifyTrainingDevice()]
    train_builder.run_enactive_training(
        model_args, data_args, runtime_args, training_args, context, init=str(init), callbacks=callbacks,
    )

    assert len(builds) == 1
    assert not builds[0]["resolved_inject_rel_pose_generator"]
    assert not builds[0]["require_trajectory_stats"]
    saved = load_enactive_model(str(output), torch_dtype=torch.float32)
    assert saved.config.understander_state_prompt_dims == state_width
    assert not hasattr(saved, "generator")
    assert saved.config.inference_context_mix is None  # This raw-text recipe has no auxiliary context mix.
    assert saved.get_action_tokenizer()._get_config_dict()["bpe_asset"] == "pi_native"
    updated = saved.understander.get_input_embeddings().weight[: original.shape[0]].detach()
    assert not torch.equal(original, updated)
    for checkpoint in (output, output / "checkpoint-1"):
        config = json.loads((checkpoint / "config.json").read_text())
        assert config["dit_config"] == {}
        policy_input = config["policy_input"]
        assert policy_input["image_view_order"] == ["base", "left_wrist"]
        assert config["understander_state_prompt_dims"] == state_width
        assert policy_input["state_dim"] == state_width
        assert policy_input["valid_action_dim"] == 7
        assert policy_input["image_resize_hw"] == [8, 8]
        assert (checkpoint / "normalization.json").is_file()
        assert (checkpoint / "action_tokenizer_config.json").is_file()
        manifest = json.loads((checkpoint / "checkpoint_manifest.json").read_text())
        assert manifest["model_family"] == "understander"
        assert manifest["global_step"] == 1
    trainer_state = json.loads((output / "trainer_state.json").read_text())
    assert trainer_state["global_step"] == 1
    losses = [entry["loss"] for entry in trainer_state["log_history"] if "loss" in entry]
    assert losses and all(np.isfinite(value) and value > 0 for value in losses)

    shutil.rmtree(init)
    training_args.resume_from_checkpoint = str(output / "checkpoint-1")
    training_args.max_steps = 2
    train_builder.run_enactive_training(
        model_args, data_args, runtime_args, training_args, context, callbacks=callbacks,
    )
    second = json.loads((output / "checkpoint-2" / "trainer_state.json").read_text())
    assert second["global_step"] == 2
    assert second["log_history"][0] == trainer_state["log_history"][0]
    resumed = json.loads((output / "checkpoint-2" / "config.json").read_text())
    assert resumed["understander_state_prompt_dims"] == state_width
