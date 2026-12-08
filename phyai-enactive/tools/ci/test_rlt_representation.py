"""Real action-flow representation gradients and exact shared objective weighting."""

from types import SimpleNamespace

import pytest
import torch
from transformers import BatchFeature, TrainingArguments

from enactive.modeling.models.layerwise.model import LayerwiseModel
from enactive.modeling.models.common.training_policy import ModelTrainingPolicy
from enactive.training.sft.objectives import normalize_training_objectives
from enactive.training.sft.runtime_config import LossRuntimeConfig
from enactive.training.sft.vla_collator import VLACoTrainDataCollator
from enactive.training.sft.vla_trainer import VLACoTrainer
from tools.ci.rlt_test_support import tiny_rlt_config


def batch():
    return {
        "input_ids": torch.tensor([[1, 2], [3, 4]]),
        "attention_mask": torch.ones(2, 2, dtype=torch.long),
        "action_input": BatchFeature(
            {
                "state": torch.full((2, 1, 64), 0.1),
                "action": torch.full((2, 3, 2), 0.2),
                "action_mask": torch.ones(2, 3, 2, dtype=torch.bool),
            }
        ),
        "noise": torch.ones(2, 3, 2),
        "time": torch.tensor([0.3, 0.7]),
        "compute_lm_loss": False,
    }


@pytest.mark.parametrize("action_weight", [0.0, 0.3])
def test_real_action_flow_representation_loss_and_optimizer_update(tmp_path, action_weight):
    torch.manual_seed(17)
    model = LayerwiseModel(tiny_rlt_config()).float()
    model.configure_training(
        ModelTrainingPolicy(
            tune_understander=False,
            tune_generator=action_weight > 0,
            tune_bridge=False,
        )
    )
    model.configure_representation_training(enabled=True)
    before = {n: p.detach().clone() for n, p in model.state_dict().items()}
    inference = dict(
        input_ids=batch()["input_ids"],
        attention_mask=batch()["attention_mask"],
        action_input=BatchFeature({"state": batch()["action_input"]["state"]}),
        initial_noise=torch.ones(2, 3, 2),
        num_inference_steps=2,
        action_dim=2,
    )
    model.eval()
    teacher_before = model.get_action(**inference)["action_pred_full"].clone()
    model.train()
    trainer = VLACoTrainer(
        model=model,
        args=TrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to=[]),
        loss_runtime_config=LossRuntimeConfig(
            action_loss_weight=action_weight, representation_loss_weight=2.0, reweight_action_loss=True
        ),
    )
    loss, outputs = trainer.compute_loss(model, batch(), return_outputs=True)
    assert torch.isfinite(outputs["loss_representation"])
    torch.testing.assert_close(loss, action_weight * outputs["loss_action"] + 2 * outputs["loss_representation"])
    loss.backward()
    if action_weight == 0:
        assert all(
            not p.requires_grad and p.grad is None
            for n, p in model.named_parameters()
            if not n.startswith("rlt_module.")
        )
    for name in ("encoder", "decoder"):
        assert any(
            p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
            for p in getattr(model.rlt_module, name).parameters()
        )
    torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.001, weight_decay=0.1).step()
    changed = [n for n, p in model.state_dict().items() if not torch.equal(p, before[n])]
    assert any(n.startswith("rlt_module.encoder") for n in changed)
    assert any(n.startswith("rlt_module.decoder") for n in changed)
    assert any(n.startswith("generator") for n in changed) == (action_weight > 0)
    assert not any(n.startswith("understander") for n in changed)
    if action_weight == 0:
        assert all(n.startswith("rlt_module.") for n in changed)
        model.eval()
        torch.testing.assert_close(model.get_action(**inference)["action_pred_full"], teacher_before, rtol=0, atol=0)


@pytest.mark.parametrize(
    "objectives,action_targets",
    [
        ({"action": 0, "representation": 1}, True),
        ({"action": 1, "representation": 0}, True),
        ({"action": 0, "language": 1}, False),
    ],
)
def test_objectives_keep_real_action_inputs_for_representation(objectives, action_targets):
    objectives = normalize_training_objectives(objectives)
    collator = object.__new__(VLACoTrainDataCollator)
    collator._processing_device = None
    collator.target_dtype = torch.float32
    collator.consume_generator_images = False
    collator.current_view_names = ()
    collator.enable_geometry_memory = False
    collator.action_targets_enabled = "action" in objectives.required_targets
    assert collator.action_targets_enabled is action_targets
    source = batch()["action_input"]
    source["action_mask"][1, -1] = False
    samples = [
        dict(
            understander_images=torch.zeros(1, 1, 3, 2, 2),
            action_input={
                **{name: value[i : i + 1] for name, value in source.items()},
                "embodiment_id": torch.tensor([0]),
            },
            world_state_m={"generator_state": torch.zeros(1, 3), "understander_state": torch.zeros(1, 3)},
        )
        for i in range(2)
    ]
    collated, _ = collator._collate_sample_tensors(samples)
    torch.testing.assert_close(collated["action_input"]["action"], source["action"])
    expected_mask = source["action_mask"] if action_targets else torch.zeros_like(source["action_mask"])
    assert torch.equal(collated["action_input"]["action_mask"], expected_mask)
    assert source["action_mask"].sum() == 10


def test_reconstruction_detaches_understander_but_feature_intervention_changes_actor_input():
    model = LayerwiseModel(tiny_rlt_config()).float().eval()
    outputs = model(**batch())
    outputs["loss_representation"].backward()
    assert all(p.grad is None for p in model.understander.parameters())
    assert all(p.grad is None for p in model.generator.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.rlt_module.parameters())
    hidden = torch.randn(1, 3, 8)
    mask = torch.ones(1, 3, dtype=torch.bool)
    a = model.rlt_module.encode_flat(hidden, mask)
    b = model.rlt_module.encode_flat(hidden * 0, mask)
    assert not torch.allclose(a, b)


def test_structure_is_checkpoint_owned_and_representation_objective_is_explicit():
    model = LayerwiseModel(tiny_rlt_config()).float()
    model.configure_representation_training(enabled=False)
    assert not any(p.requires_grad for p in model.rlt_module.parameters())
    assert "loss_representation" not in model(**batch())
    with pytest.raises(ValueError, match="checkpoint-owned"):
        model.apply_training_overrides(SimpleNamespace(rlt={"embed_dim": 16, "num_heads": 2}))
    objectives = normalize_training_objectives({"action": 0.2, "representation": 3.0})
    assert objectives.representation_enabled and objectives.representation_weight == 3.0
    assert objectives.action_weight == 0.2
    for invalid in (-1.0, float("nan"), True):
        with pytest.raises(ValueError):
            normalize_training_objectives({"representation": invalid})


@pytest.mark.parametrize("action_weight", [0.0, 0.3])
def test_two_rank_representation_update_and_exact_resume(tmp_path, action_weight):
    import os
    from pathlib import Path
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[2]
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=2",
            "-m",
            "tools.ci.fixtures.rlt_distributed",
            "--output",
            str(tmp_path),
            "--action-weight",
            str(action_weight),
        ],
        cwd=root,
        env=environment,
        check=True,
        # The action-enabled branch constructs and reloads the full generator
        # on two CPU ranks.  Hosted runners can spend over a minute in those
        # process-local startup and checkpoint phases before the first
        # collective completes; keep the timeout finite while leaving enough
        # headroom for the documented two-rank contract.
        timeout=300,
        # Inherit pytest's captured descriptors so a timeout reports complete
        # rank output and periodic stacks, rather than truncated pipe locals.
    )
    assert (tmp_path / "rank-0.json").is_file()
    assert (tmp_path / "rank-1.json").is_file()


def test_public_validation_rejects_model_local_weights_before_model_allocation():
    from enactive.core.config.validation import validate_config_bundle

    report = validate_config_bundle(
        model_config={
            "model": {
                "model_type": "layerwise",
                "generator_core": "action_flow",
                "rlt": {"alpha": 1.0},
            }
        }
    )
    assert any(
        issue.code == "model.composition" and "Unknown model.rlt fields: ['alpha']" in issue.message
        for issue in report.errors
    )
    report = validate_config_bundle(
        runtime_config={
            "runtime": {
                "objectives": {"action": 0.0, "representation": 1.0},
            }
        }
    )
    assert not report.errors


@pytest.mark.parametrize("adapter,accepted", [("libero_joint_action", True), ("vqa_jsonl", False)])
def test_representation_only_validates_required_dataset_action_target(adapter, accepted):
    from enactive.core.config.validation import validate_config_bundle

    report = validate_config_bundle(
        data_config={"action_horizon": 3, "datasets": [{"adapter": adapter, "path": "unused"}]},
        runtime_config={"runtime": {"objectives": {"action": 0, "representation": 1}}},
    )
    errors = [issue for issue in report.errors if issue.code == "runtime.objective_target"]
    assert bool(errors) is not accepted
    if errors:
        assert "action is unavailable" in errors[0].message
