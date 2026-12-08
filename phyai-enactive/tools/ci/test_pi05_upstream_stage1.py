"""Actual joint gradients, public config, accumulation and provenance failures."""

from argparse import Namespace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from tools.ci.pi05_e2e import run, write_configs
from tools.ci.pi05_e2e_training import _joint_component, _observer, accumulation_steps
from tools.ci.pi05_pretrained_provenance import file_sha256, verify_pretrained_provenance
from tools.ci.pi05_upstream_stage1 import verify_joint_training


def _write(path, value):
    path.write_text(json.dumps(value))
    return {"path": str(path), "sha256": file_sha256(path)}


def provenance(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    _write(checkpoint / "config.json", {"rlt": None})
    report = _write(
        checkpoint / "conversion_report.json",
        {
            "source_format": "openpi_pi05",
            "policy_recipe": "pi05_base",
            "dtype": "float32",
            "load_unexpected_keys": [],
            "load_missing_keys": ["unused"],
            "expected_missing_policy_keys": ["unused"],
            "unmapped_openpi_keys": ["unused_source"],
            "expected_unmapped_openpi_keys": ["unused_source"],
        },
    )
    source = _write(tmp_path / "source.json", {"test_fixture": True})
    weights = _write(tmp_path / "input.json", {"test_weights": [1, 2]})
    conversion = _write(
        tmp_path / "conversion.json",
        {
            "passed": True,
            "source_base_manifest_sha256": source["sha256"],
            "conversion_input_sha256": weights["sha256"],
            "converted_checkpoint_sha256": "test-checkpoint-digest",
        },
    )
    receipt = tmp_path / "provenance.json"
    _write(
        receipt,
        {
            "schema": "enactive.pi05-base-provenance.v1",
            "source_family": "pi05_base",
            "source_base_uri": "gs://openpi-assets/checkpoints/pi05_base",
            "source_base_manifest": source,
            "conversion_input": weights,
            "conversion_receipt": conversion,
            "conversion_report_sha256": report["sha256"],
            "converted_checkpoint_sha256": "test-checkpoint-digest",
        },
    )
    return checkpoint, receipt


def test_reviewed_provenance_binds_actual_input_and_conversion(tmp_path):
    checkpoint, receipt = provenance(tmp_path)
    sha = file_sha256(receipt)
    assert verify_pretrained_provenance(checkpoint, receipt, sha, "test-checkpoint-digest")["verified"]
    (tmp_path / "input.json").write_text("changed bytes")
    with pytest.raises(ValueError, match="bytes changed: conversion_input"):
        verify_pretrained_provenance(checkpoint, receipt, sha, "test-checkpoint-digest")


@pytest.mark.parametrize("mutation", ["unreviewed", "wrong_checkpoint", "random", "existing_rlt", "incomplete"])
def test_source_family_label_cannot_admit_unreviewed_or_incompatible_weights(tmp_path, mutation):
    checkpoint, receipt = provenance(tmp_path)
    sha, digest = file_sha256(receipt), "test-checkpoint-digest"
    if mutation == "unreviewed":
        sha = "unreviewed"
    elif mutation == "wrong_checkpoint":
        digest = "changed-output"
    elif mutation == "random":
        _write(checkpoint / "initialization.json", {"random": True})
    elif mutation == "existing_rlt":
        _write(checkpoint / "config.json", {"rlt": {"embed_dim": 8}})
    else:
        report = json.loads((checkpoint / "conversion_report.json").read_text())
        report["load_missing_keys"].append("vision.weight")
        report_identity = _write(checkpoint / "conversion_report.json", report)
        value = json.loads(receipt.read_text())
        value["conversion_report_sha256"] = report_identity["sha256"]
        sha = _write(receipt, value)["sha256"]
    with pytest.raises(ValueError):
        verify_pretrained_provenance(checkpoint, receipt, sha, digest)


def test_joint_recipe_resolves_through_public_owner_and_real_scheduler(tmp_path):
    from enactive.core.config.validation import validate_config_bundle
    from transformers import get_scheduler

    paths = write_configs(tmp_path, Path("/reviewed/data"), recipe="upstream")
    model, runtime, data = (yaml.safe_load(path.read_text()) for path in paths)
    result = validate_config_bundle(model_config=model, runtime_config=runtime, data_config=data)
    assert result.ok, result
    assert runtime["runtime"]["objectives"] == {"action": 1.0, "representation": 1.0, "language": 0.0}
    assert runtime["runtime"]["tune_vlm"] and runtime["runtime"]["tune_dit"]
    assert runtime["training"]["gradient_accumulation_steps"] == 32
    optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.ones(()))], lr=2.5e-5)
    scheduler = get_scheduler(
        "cosine_with_min_lr",
        optimizer,
        num_warmup_steps=500,
        num_training_steps=10000,
        scheduler_specific_kwargs={"min_lr_rate": 0.1, "num_cycles": 0.5},
    )
    schedule = scheduler.lr_lambdas[0]
    assert schedule(0) == 0 and schedule(500) == 1
    assert 0.1 < schedule(2000) < 1
    assert schedule(10000) == pytest.approx(0.1)


def test_upstream_rejects_random_before_any_expensive_work(tmp_path):
    with pytest.raises(ValueError, match="pretrained"):
        run(Namespace(recipe="upstream", initialization="random", output=tmp_path / "absent"))
    assert not (tmp_path / "absent").exists()


def test_p0_all_common_weights_are_exact_and_only_new_rlt_tensors_are_allowed(tmp_path):
    from safetensors.torch import save_file
    from tools.ci.pi05_e2e_training import _compare_weights

    base, control = tmp_path / "base", tmp_path / "control"
    base.mkdir()
    control.mkdir()
    save_file({"understander.weight": torch.tensor([1.0, 2.0])}, base / "model.safetensors")
    state = {"understander.weight": torch.tensor([1.0, 2.0]), "rlt_module.encoder.weight": torch.tensor([0.3])}
    save_file(state, control / "model.safetensors")
    with pytest.raises(AssertionError, match="keys differ"):
        _compare_weights(base, control, atol=0.0, rtol=0.0)
    assert _compare_weights(base, control, atol=0.0, rtol=0.0, added_prefixes=("rlt_module.",))["tensors"] == 1
    state["understander.weight"][0] += 0.1
    save_file(state, control / "model.safetensors")
    with pytest.raises(AssertionError, match="understander.weight"):
        _compare_weights(base, control, atol=0.0, rtol=0.0, added_prefixes=("rlt_module.",))


def test_recipe_has_one_full_run_one_update_p0_and_learning_is_separate(tmp_path, monkeypatch):
    import tools.ci.pi05_e2e as entry
    import tools.ci.pi05_e2e_assets as assets_module
    import tools.ci.pi05_upstream_stage1 as recipe

    assets = {"files": {}, "splits": {name: {"root": str(tmp_path / name)} for name in ("train", "external_holdout")}}
    monkeypatch.setattr(assets_module, "prepare_learning_assets", lambda *a, **kw: assets)
    monkeypatch.setattr(assets_module, "verify_libero_environment", lambda *a: {})
    monkeypatch.setattr(entry, "checkpoint_digest", lambda *a: "fixed")
    monkeypatch.setattr(entry, "source_digest", lambda: "fixed")
    monkeypatch.setattr(recipe, "verify_pretrained_provenance", lambda *a: {"verified": True})
    monkeypatch.setattr(recipe, "verify_joint_training", lambda *a, **kw: {"passed": True})
    monkeypatch.setattr(recipe, "verify_initial_control", lambda *a: {"passed": True})
    monkeypatch.setattr(
        entry, "check_task_learning", lambda *a, **kw: {"proven": False, "checks": {"improvement": False}}
    )
    monkeypatch.setattr(recipe.subprocess, "check_output", lambda *a, **kw: "fixed")
    commands = {}

    def execute(command, **kwargs):
        name = Path(kwargs["stdout"].name).stem
        commands[name] = command
        if name.startswith("evaluate-"):
            target = Path(command[command.index("--output") + 1])
            target.mkdir()
            _write(target / "evaluation.json", {"test_only": True})
        return Namespace(returncode=0)

    monkeypatch.setattr(recipe.subprocess, "run", execute)
    args = Namespace(
        recipe="upstream",
        initialization="pretrained",
        record_baseline=None,
        output=tmp_path / "run",
        checkpoint=tmp_path / "initializer",
        checkpoint_sha256="fixed",
        assets=None,
        libero_root=tmp_path / "sdk",
        libero_python=tmp_path / "python",
        pretrained_provenance=None,
        pretrained_provenance_sha256=None,
    )
    run(args)
    assert {name for name in commands if name.startswith(("train-", "export-"))} == {"train-full", "export-initial"}
    for name, stop in (("train-full", "2000"), ("export-initial", "1")):
        command = commands[name]
        assert command[command.index("--steps") + 1] == "10000"
        assert command[command.index("--stop-after-step") + 1] == stop
        assert ("--zero-learning-rate-control" in command) is (name == "export-initial")
    for name in ("evaluate-initial", "evaluate-full"):
        assert commands[name][commands[name].index("--inference-steps") + 1] == "5"
        assert commands[name][commands[name].index("--execute-horizon") + 1] == "10"
    report = json.loads((args.output / "report.json").read_text())
    assert report["passed"] and report["task_learning"]["measured"] and not report["task_learning"]["proven"]


def test_actual_accumulated_observation_preserves_each_microbatch_and_epoch_tail(tmp_path):
    assert accumulation_steps(4, 2, 256) == 32
    assert accumulation_steps(4, 2, None) == 1
    for invalid in (0, 7, -1):
        with pytest.raises(ValueError):
            accumulation_steps(4, 2, invalid)
    observer = _observer(tmp_path, rank=0, stop_after=2, gradient_accumulation_steps=2, joint_stage1=True)
    trainer = SimpleNamespace(
        current_gradient_accumulation_steps=2,
        current_metrics={"action_loss": torch.tensor(0.3), "loss_representation": torch.tensor(0.2)},
    )
    for i in range(2):
        observer.on_backward_end(
            None,
            SimpleNamespace(global_step=0),
            None,
            trainer=trainer,
            model=None,
            inputs={"sample_meta": [{"episode_index": 0, "frame_index": i}]},
            loss=torch.tensor(0.25),
        )
    observer.on_update_end(None, SimpleNamespace(global_step=1), None, trainer=trainer, model=None, grad_norm=0.1)
    trainer.current_gradient_accumulation_steps = 1
    observer.on_backward_end(
        None,
        SimpleNamespace(global_step=1),
        None,
        trainer=trainer,
        model=None,
        inputs={"sample_meta": [{"episode_index": 0, "frame_index": 2}]},
        loss=torch.tensor(0.5),
    )
    observer.on_update_end(None, SimpleNamespace(global_step=2), None, trainer=trainer, model=None, grad_norm=0.1)
    rows = [json.loads(line) for line in (tmp_path / "training-trace-rank0.jsonl").read_text().splitlines()]
    assert not (tmp_path / "training-trace-rank0.json").exists()
    assert [len(row["microbatches"]) for row in rows] == [2, 1]
    assert [row["loss"] for row in rows] == [0.5, 0.5]
    with pytest.raises(AssertionError, match="declared observed"):
        observer.on_update_end(None, SimpleNamespace(global_step=3), None, trainer=trainer, model=None, grad_norm=0.1)


def test_accumulated_order_checks_real_sampler_epoch_tail_and_rejects_swapped_data(tmp_path):
    from torch.utils.data import DataLoader, DistributedSampler
    from tools.ci.pi05_e2e_training import JOINT_COMPONENTS

    dataset = [{"episode_index": 3, "frame_index": frame} for frame in range(10)]
    settings = {"steps": 4, "batch_size": 1, "global_batch_size": 4, "schedule_steps": 20}
    for rank in range(2):
        observer = _observer(tmp_path, rank=rank, stop_after=4, gradient_accumulation_steps=2, joint_stage1=True)
        trainer = SimpleNamespace(current_metrics={"action_loss": 0.3, "loss_representation": 0.2})
        step = 0
        for epoch in range(2):
            sampler = DistributedSampler(dataset, num_replicas=2, rank=rank, shuffle=True, seed=17, drop_last=True)
            sampler.set_epoch(epoch)
            batches = list(DataLoader(dataset, batch_size=1, sampler=sampler, drop_last=True, collate_fn=list))
            for start in range(0, len(batches), 2):
                window = batches[start : start + 2]
                trainer.current_gradient_accumulation_steps = len(window)
                for batch in window:
                    observer.on_backward_end(
                        None,
                        SimpleNamespace(global_step=step),
                        None,
                        trainer=trainer,
                        model=None,
                        inputs={"sample_meta": batch},
                        loss=torch.tensor(0.5 / len(window)),
                    )
                step += 1
                observer.on_update_end(
                    None, SimpleNamespace(global_step=step), None, trainer=trainer, model=None, grad_norm=0.1
                )
                if step == 4:
                    break
            if step == 4:
                break
        _write(tmp_path / f"training-trace-rank{rank}.json", observer.rows)
        _write(
            tmp_path / f"training-end-rank{rank}.json",
            {"global_step": 4, "joint_component_changed_witnesses_global": dict.fromkeys(JOINT_COMPONENTS, 1)},
        )
    _write(
        tmp_path / "training-contract.json",
        {
            "world_size": 2,
            "training": {"gradient_accumulation_steps": 2, "max_steps": 20},
            "runtime": {"expected_global_batch_size": 4},
        },
    )
    selection, sources = {"episode_ids": [3], "frames": 10}, {"episode_000003.parquet": {"frames": 10}}
    result = verify_joint_training(tmp_path, selection, sources, settings, seed=17)
    assert result["actual_global_batch_sizes"] == [4, 4, 2, 4]
    assert result["partial_epoch_end_updates"] == 1
    path = tmp_path / "training-trace-rank1.json"
    changed = json.loads(path.read_text())
    changed[0]["microbatches"][0]["samples"][0]["frame_index"] = 999
    _write(path, changed)
    with pytest.raises(AssertionError, match="data order"):
        verify_joint_training(tmp_path, selection, sources, settings, seed=17)


def test_joint_action_and_reconstruction_update_real_paligemma_and_rlt(tmp_path):
    from transformers import BatchFeature, PaliGemmaConfig, TrainingArguments
    from enactive.modeling.components.vlm import build_understander_backend
    from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
    from enactive.modeling.models.layerwise.model import LayerwiseModel
    from enactive.modeling.models.common.training_policy import ModelTrainingPolicy
    from enactive.training.sft.runtime_config import LossRuntimeConfig
    from enactive.training.sft.vla_trainer import VLACoTrainer

    torch.manual_seed(17)
    vlm = PaliGemmaConfig(
        text_config={
            "vocab_size": 32,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "max_position_embeddings": 64,
            "pad_token_id": 0,
            "bos_token_id": 1,
            "eos_token_id": 2,
        },
        vision_config={
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "image_size": 8,
            "patch_size": 4,
        },
        image_token_index=4,
        projection_dim=16,
        hidden_size=16,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    config = build_understander_backend("paligemma").build_action_flow_config_dict(
        vlm_config=vlm,
        vlm_path="unused",
        torch_dtype=torch.float32,
        device="cpu",
        action_dim=2,
        action_horizon=3,
        generator_hidden_size=16,
        generator_intermediate_size=32,
        generator_attention_layout="full",
    )
    config["vlm_config"].pop("processor_path", None)
    config.update(
        model_type="layerwise",
        generator_core="action_flow",
        rlt={"embed_dim": 16, "prefix_seq_len": 16, "num_layers": 1, "num_heads": 2},
    )
    model = LayerwiseModel(ActionFlowConfig(**config)).float()
    model.set_knowledge_insulation(False)
    model.configure_training(ModelTrainingPolicy(tune_understander=True, tune_generator=True, tune_bridge=False))
    model.configure_representation_training(enabled=True)
    before = {name: value.detach().clone() for name, value in model.named_parameters()}
    trainer = VLACoTrainer(
        model=model,
        args=TrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to=[]),
        loss_runtime_config=LossRuntimeConfig(
            action_loss_weight=1.0, representation_loss_weight=1.0, reweight_action_loss=True
        ),
    )
    batch = {
        "input_ids": torch.tensor([[4] * 12 + [5, 6]]),
        "attention_mask": torch.tensor([[1] * 8 + [0] * 4 + [1, 1]]),
        "pixel_values": torch.rand(3, 3, 8, 8) * 2 - 1,
        "action_input": BatchFeature(
            {
                "state": torch.full((1, 1, 64), 0.1),
                "action": torch.full((1, 3, 2), 0.2),
                "action_mask": torch.ones(1, 3, 2, dtype=torch.bool),
            }
        ),
        "noise": torch.ones(1, 3, 2),
        "time": torch.tensor([0.3]),
        "compute_lm_loss": False,
    }
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.001)
    components = set()
    # Fresh tiny action projections/gates may start at zero; the real recipe
    # loads pretrained values. A few real updates exercise the complete route.
    for _ in range(3):
        optimizer.zero_grad()
        loss, outputs = trainer.compute_loss(model, batch, return_outputs=True)
        torch.testing.assert_close(loss, outputs["loss_action"] + outputs["loss_representation"])
        loss.backward()
        components.update(
            _joint_component(name)
            for name, parameter in model.named_parameters()
            if parameter.grad is not None and torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum() > 0
        )
        optimizer.step()
    assert {"vision", "language", "generator", "rlt_module.encoder", "rlt_module.decoder"} <= components
    changed = {
        _joint_component(name)
        for name, parameter in model.named_parameters()
        if not torch.equal(before[name], parameter)
    }
    assert components <= changed
