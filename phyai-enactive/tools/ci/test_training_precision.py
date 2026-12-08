from __future__ import annotations

import ast
import importlib.util
from contextlib import nullcontext
from dataclasses import fields
import os
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import pytest
import torch
from transformers import HfArgumentParser, TrainingArguments

from enactive.core.common.dtype import materialize_model_parameter_precision
from enactive.training.sft.precision import (
    configure_training_precision,
    load_training_precision_from_runtime,
    prepare_optimizer_parameter_precision,
    resolve_training_precision,
    validate_accelerator_precision,
    validate_model_parameter_precision,
)
from enactive.core.config.validation import validate_config_bundle
from enactive.core.config.precision import resolve_precision_contract
from enactive.core.config.yaml_io import read_yaml_mapping
from enactive.training.sft.args import (
    CoTrainDataArguments,
    EnactiveTrainingArguments,
    ModelArguments,
    TrainingRuntimeArguments,
)
from enactive.training.sft.cli_config import expand_yaml_config_args
from enactive.training.sft.fsdp_precision import configure_fsdp_precision
from enactive.training.sft.runtime_config import TrainerRuntimeConfig
from scripts.entrypoints.train.train_enactive import resolve_model_parameter_dtype


def _source_topology(backend: str) -> dict:
    if backend == "DEEPSPEED":
        return read_yaml_mapping(
            Path(__file__).resolve().parents[2] / "scripts/configs/runtime/accelerate/ds_zero2_g2.yaml"
        )
    return {"distributed_type": backend, "num_machines": 1, "num_processes": 1 if backend == "NO" else 2}


@pytest.mark.parametrize(
    ("name", "mixed_precision", "compute_dtype"),
    (
        ("fp32", "no", torch.float32),
        ("bf16", "bf16", torch.bfloat16),
        ("fp16", "fp16", torch.float16),
        ("fp8", "fp8", torch.bfloat16),
    ),
)
def test_runtime_precision_contract(name, mixed_precision, compute_dtype) -> None:
    precision = resolve_training_precision(name, "fp32")
    assert precision.compute_precision == name
    assert precision.parameter_precision == "fp32"
    assert precision.accelerator_mixed_precision == mixed_precision
    assert precision.compute_dtype == compute_dtype
    assert precision.parameter_dtype == torch.float32
    assert resolve_model_parameter_dtype(precision) == torch.float32


@pytest.mark.parametrize("compute_dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_trainer_autocasts_forward_without_accelerator_model_wrapper(compute_dtype):
    from enactive.training.sft.vla_trainer import VLACoTrainer

    trainer = VLACoTrainer.__new__(VLACoTrainer)
    trainer.use_cpu_amp = False
    trainer._resolved_training_precision = resolve_training_precision(
        str(compute_dtype).removeprefix("torch."),
        "fp32",
    )
    # DeepSpeed disables Accelerator AMP; raw teachers still need runtime AMP.
    trainer.accelerator = SimpleNamespace(device=torch.device("cpu"), autocast=nullcontext)
    model = torch.nn.Linear(4, 2)
    inputs = torch.ones(2, 4)
    with trainer.compute_loss_context_manager():
        output = model(inputs)
        loss = output.float().square().mean()
    loss.backward()
    assert output.dtype == compute_dtype
    assert loss.dtype == torch.float32
    assert all(parameter.dtype == parameter.grad.dtype == torch.float32 for parameter in model.parameters())
    assert model(inputs).dtype == torch.float32


def test_trainer_preserves_transformers_cpu_amp_context():
    from enactive.training.sft.vla_trainer import VLACoTrainer

    trainer = VLACoTrainer.__new__(VLACoTrainer)
    trainer.use_cpu_amp = True
    trainer.amp_dtype = torch.bfloat16
    trainer._resolved_training_precision = resolve_training_precision("fp32", "fp32")
    trainer.accelerator = SimpleNamespace(autocast=nullcontext)
    with trainer.compute_loss_context_manager():
        output = torch.nn.Linear(4, 2)(torch.ones(2, 4))
    assert output.dtype == torch.bfloat16


def test_runtime_precision_rejects_legacy_duplicate_flags() -> None:
    with pytest.raises(ValueError, match="source of truth"):
        resolve_training_precision("bf16", legacy_bf16=True)


@pytest.mark.parametrize("field", ["bf16", "fp16"])
@pytest.mark.parametrize("value", [False, True])
def test_runtime_file_rejects_retired_precision_keys_even_when_false(tmp_path, field, value):
    import yaml

    runtime = {"runtime": {"compute_precision": "fp32"}, "training": {field: value}}
    report = validate_config_bundle(runtime_config=runtime)
    assert any(issue.code == "runtime.compute_precision_source" for issue in report.errors)
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(runtime), encoding="utf-8")
    with pytest.raises(ValueError, match="source of truth"):
        load_training_precision_from_runtime(path)


@pytest.mark.parametrize(
    "requested,expected",
    [
        ({}, ("fp32", "fp32", "fp32")),
        ({"compute_precision": "bf16"}, ("bf16", "bf16", "fp32")),
        ({"compute_precision": "fp16"}, ("fp16", "fp16", "fp32")),
        ({"compute_precision": "fp8"}, ("fp8", "fp32", "fp32")),
        ({"compute_precision": "bfloat16", "parameter_precision": "float32"}, ("bf16", "fp32", "fp32")),
        ({"compute_precision": "bf16", "optimizer_precision": "bf16"}, ("bf16", "bf16", "bf16")),
        ({"parameter_precision": "bf16"}, ("fp32", "bf16", "fp32")),
    ],
)
def test_runtime_precision_defaults_match_parser_loader_and_trainer(tmp_path, requested, expected):
    import yaml

    runtime_path = tmp_path / "runtime.yaml"
    runtime_path.write_text(yaml.safe_dump({"runtime": requested}), encoding="utf-8")
    (parsed,) = HfArgumentParser(TrainingRuntimeArguments).parse_dict(requested)
    resolved = resolve_training_precision(
        parsed.compute_precision,
        parsed.parameter_precision,
        parsed.optimizer_precision,
    )
    trainer = TrainerRuntimeConfig(**requested)
    loaded = load_training_precision_from_runtime(runtime_path)
    for consumer in (resolved, trainer, loaded):
        assert (consumer.compute_precision, consumer.parameter_precision, consumer.optimizer_precision) == expected
    assert resolve_precision_contract(
        parsed.compute_precision,
        parsed.parameter_precision,
        parsed.optimizer_precision,
    ) == (*expected, expected[2], None)
    report = validate_config_bundle(runtime_config={"runtime": requested})
    assert not [issue for issue in report.errors if "precision" in issue.code]


@pytest.mark.parametrize("reduction,export", [("bf16", "fp32"), ("fp32", "bf16"), (None, "fp16")])
def test_independent_export_and_reduction_survive_runtime_consumers(tmp_path, reduction, export):
    import yaml

    requested = {
        "compute_precision": "bf16",
        "parameter_precision": "bf16",
        "optimizer_precision": "fp32",
        "reduction_precision": reduction,
        "export_precision": export,
    }
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump({"runtime": requested}), encoding="utf-8")
    (parsed,) = HfArgumentParser(TrainingRuntimeArguments).parse_dict(requested)
    precision = configure_training_precision(
        SimpleNamespace(bf16=False, fp16=False),
        parsed.compute_precision,
        parsed.parameter_precision,
        parsed.optimizer_precision,
        requested_reduction=parsed.reduction_precision,
        requested_export=parsed.export_precision,
    )
    for consumer in (precision, TrainerRuntimeConfig(**requested), load_training_precision_from_runtime(path)):
        assert (
            consumer.compute_precision,
            consumer.parameter_precision,
            consumer.optimizer_precision,
            consumer.reduction_precision,
            consumer.export_precision,
        ) == (
            "bf16",
            "bf16",
            "fp32",
            reduction or "fp32",
            export,
        )
    report = validate_config_bundle(
        runtime_config={"runtime": {**requested, "objectives": {"action": 1.0}}},
        accelerate_config=_source_topology("FSDP"),
    )
    assert not report.errors


@pytest.mark.parametrize("compute", [None, "fp32", "fp16", "fp8"])
def test_generator_validation_checks_effective_compute_even_when_omitted(compute):
    runtime = {} if compute is None else {"compute_precision": compute}
    report = validate_config_bundle(
        model_config={"model": {"model_type": "generator"}},
        runtime_config={"runtime": runtime},
    )
    assert any(issue.code == "runtime.compute_precision" for issue in report.errors)


@pytest.mark.parametrize("backend", ["NO", "MULTI_GPU", "FSDP", "DEEPSPEED"])
@pytest.mark.parametrize("overrides", [{"generator": "invalid"}, {"generator..layer": "bf16"}, [], ""])
def test_invalid_precision_overrides_fail_before_every_backend(backend, overrides):
    runtime = {"compute_precision": "bf16", "parameter_precision_overrides": overrides}
    report = validate_config_bundle(
        runtime_config={"runtime": runtime},
        accelerate_config=_source_topology(backend),
    )
    assert any(issue.code == "runtime.parameter_precision_overrides" for issue in report.errors)
    with pytest.raises((TypeError, ValueError)):
        TrainerRuntimeConfig(**runtime)
    with pytest.raises((TypeError, ValueError)):
        resolve_training_precision("bf16", parameter_precision_overrides=overrides)


@pytest.mark.parametrize("overrides", [{"generator": "fp32"}, {"generator": "fp16"}])
def test_native_optimizer_rejects_different_component_parameter_dtype(overrides):
    runtime = {"compute_precision": "bf16", "optimizer_precision": "bf16", "parameter_precision_overrides": overrides}
    report = validate_config_bundle(runtime_config={"runtime": runtime})
    assert any(issue.code == "runtime.optimizer_precision" for issue in report.errors)
    with pytest.raises(ValueError, match="every declared parameter precision"):
        TrainerRuntimeConfig(**runtime)
    with pytest.raises(ValueError, match="every declared parameter precision"):
        resolve_training_precision("bf16", "bf16", "bf16", parameter_precision_overrides=overrides)


@pytest.mark.parametrize(
    "runtime",
    [
        {
            "compute_precision": "bf16",
            "parameter_precision": "fp32",
            "parameter_precision_overrides": {"generator": "bf16"},
        },
        {"compute_precision": "fp16", "parameter_precision": "bf16", "optimizer_precision": "bf16"},
    ],
)
def test_fsdp_rejects_precision_contracts_before_model_construction(runtime):
    report = validate_config_bundle(
        runtime_config={"runtime": runtime},
        accelerate_config=_source_topology("FSDP"),
    )
    assert any(issue.code == "accelerate.precision" for issue in report.errors)


@pytest.mark.parametrize("parameter", ["bf16", "fp16"])
@pytest.mark.parametrize("compute", [None, "fp32"])
def test_fp32_compute_rejects_native_low_precision_optimizer(tmp_path, parameter, compute):
    import yaml

    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[parameter]
    layer = torch.nn.Linear(2, 2).to(dtype)
    with torch.autocast("cpu", enabled=False):
        observed = layer(torch.ones(1, 2, dtype=dtype))
    assert observed.dtype == dtype and observed.dtype != torch.float32
    runtime = {"parameter_precision": parameter, "optimizer_precision": parameter}
    if compute is not None:
        runtime["compute_precision"] = compute
    with pytest.raises(ValueError, match="FP32 compute requires FP32 optimizer"):
        resolve_precision_contract(compute, parameter, parameter)
    with pytest.raises(ValueError, match="FP32 compute requires FP32 optimizer"):
        TrainerRuntimeConfig(**runtime)
    report = validate_config_bundle(runtime_config={"runtime": runtime})
    assert any(issue.code == "runtime.optimizer_precision" for issue in report.errors)
    runtime_path = tmp_path / "runtime.yaml"
    runtime_path.write_text(yaml.safe_dump({"runtime": runtime}))
    with pytest.raises(ValueError, match="FP32 compute requires FP32 optimizer"):
        load_training_precision_from_runtime(runtime_path)


@pytest.mark.parametrize(
    "field",
    ["compute_precision", "parameter_precision", "optimizer_precision", "reduction_precision", "export_precision"],
)
@pytest.mark.parametrize("value", ["", " ", "auto", "master"])
def test_explicit_invalid_precision_does_not_select_a_default(tmp_path, field, value):
    import yaml

    runtime = {"runtime": {field: value}}
    report = validate_config_bundle(runtime_config=runtime)
    assert any(issue.code == f"runtime.{field}" for issue in report.errors)
    with pytest.raises(ValueError, match="Unsupported precision"):
        TrainerRuntimeConfig(**runtime["runtime"])
    runtime_path = tmp_path / "runtime.yaml"
    runtime_path.write_text(yaml.safe_dump(runtime), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported precision"):
        load_training_precision_from_runtime(runtime_path)


@pytest.mark.parametrize("compute,bf16", [(None, True), ("bf16", False)])
def test_trainer_rejects_training_arguments_that_disagree_with_resolved_runtime(tmp_path, compute, bf16):
    from enactive.training.sft.vla_trainer import VLACoTrainer

    runtime = TrainerRuntimeConfig(compute_precision=compute, parameter_precision="fp32")
    with pytest.raises(RuntimeError, match="Accelerator precision does not match"):
        VLACoTrainer(
            model=torch.nn.Linear(2, 2),
            args=TrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to=[], bf16=bf16),
            trainer_runtime_config=runtime,
        )


@pytest.mark.parametrize("name", ("bf16", "fp16"))
def test_explicit_native_low_precision_optimizer_is_opt_in(name) -> None:
    precision = resolve_training_precision(name, name, name)

    assert precision.compute_precision == name
    assert precision.parameter_precision == name
    assert precision.accelerator_mixed_precision == "no"
    assert precision.uses_bf16_training_args is False
    assert precision.uses_fp16_training_args is False


def test_default_low_precision_runtime_selects_fp32_optimizer_precision(
    monkeypatch,
) -> None:
    monkeypatch.setenv("ACCELERATE_MIXED_PRECISION", "bf16")
    training_args = SimpleNamespace(bf16=False, fp16=False)

    precision = configure_training_precision(training_args, "bf16", "bf16")

    assert precision.compute_dtype is torch.bfloat16
    assert precision.parameter_dtype is torch.bfloat16
    assert precision.optimizer_precision == "fp32"
    assert precision.optimizer_dtype is torch.float32
    assert training_args.bf16 is True
    assert training_args.fp16 is False
    assert os.environ["ACCELERATE_MIXED_PRECISION"] == "bf16"


@pytest.mark.parametrize("base", ["bf16", "fp16", "fp32"])
@pytest.mark.parametrize("component", ["bf16", "fp16", "fp32"])
def test_runtime_parameter_precision_casts_directly_to_final_component_dtype(base, component) -> None:
    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.understander = torch.nn.Linear(3, 3, dtype=torch.float32)
            self.generator = torch.nn.Linear(3, 3, dtype=torch.float32)
            self.generator.register_buffer("scale", torch.tensor([1.00321], dtype=torch.float32))
            self.register_buffer("counter", torch.tensor([7], dtype=torch.int64))

    model = Model()
    model.generator.weight.data.fill_(1.00321)
    model.generator.bias.data.fill_(1.00321)
    model.generator.weight.grad = torch.full_like(model.generator.weight, 1.00321)
    original = {name: value.clone() for name, value in model.state_dict().items()}
    original_grad = model.generator.weight.grad.clone()
    overrides = materialize_model_parameter_precision(
        model,
        base,
        {"generator": component},
    )

    dtypes = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    assert overrides == {"generator": component}
    for name, value in model.state_dict().items():
        dtype = (
            dtypes[component if name.startswith("generator.") else base]
            if value.is_floating_point()
            else original[name].dtype
        )
        torch.testing.assert_close(value, original[name].to(dtype), rtol=0, atol=0)
    torch.testing.assert_close(model.generator.weight.grad, original_grad.to(dtypes[component]), rtol=0, atol=0)


def test_parameter_precision_preserves_ties_and_rejects_conflicting_aliases_before_cast() -> None:
    model = torch.nn.Module()
    model.understander = torch.nn.Linear(3, 3, bias=False)
    model.generator = torch.nn.Linear(3, 3, bias=False)
    model.generator.weight = model.understander.weight
    original = model.understander.weight.detach().clone()
    with pytest.raises(ValueError, match="Tied tensor"):
        materialize_model_parameter_precision(model, "bf16", {"generator": "fp32"})
    torch.testing.assert_close(model.understander.weight, original, rtol=0, atol=0)
    materialize_model_parameter_precision(model, "bf16", {"understander": "fp32", "generator": "fp32"})
    assert model.generator.weight is model.understander.weight
    torch.testing.assert_close(model.generator.weight, original, rtol=0, atol=0)


def test_parameter_precision_nested_paths_use_longest_match_and_preserve_fp32_island() -> None:
    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vlm = torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.LayerNorm(3))
            self.vlm[1].register_buffer("running_scale", torch.tensor([1.00321]))

    model = Model()
    original = {name: value.detach().clone() for name, value in model.state_dict().items()}
    materialize_model_parameter_precision(
        model,
        "bf16",
        {"vlm": "bf16", "vlm.1": "fp32", "vlm.1.weight": "bf16", "vlm.1.running_scale": "fp32"},
    )
    assert model.vlm[0].weight.dtype is torch.bfloat16
    assert model.vlm[1].weight.dtype is torch.bfloat16
    assert model.vlm[1].bias.dtype is torch.float32
    assert model.vlm[1].running_scale.dtype is torch.float32
    torch.testing.assert_close(model.vlm[1].bias, original["vlm.1.bias"], rtol=0, atol=0)


def test_parameter_precision_rejects_unknown_or_integer_paths_before_mutation() -> None:
    model = torch.nn.Linear(3, 3)
    model.register_buffer("step", torch.tensor([1], dtype=torch.int64))
    original = model.weight.detach().clone()
    with pytest.raises(ValueError, match="missing model module or tensor"):
        materialize_model_parameter_precision(model, "bf16", {"missing.path": "fp32"})
    with pytest.raises(ValueError, match="non-floating tensor"):
        materialize_model_parameter_precision(model, "bf16", {"step": "fp32"})
    torch.testing.assert_close(model.weight, original, rtol=0, atol=0)


def test_training_checkpoint_load_preserves_fp32_override_with_bf16_base(tmp_path) -> None:
    from enactive.core.checkpoint.export import write_policy_export_contract
    from enactive.core.checkpoint.schema import finalize_policy_checkpoint
    from enactive.modeling.models.tiny.config import EnactiveTinyConfig
    from enactive.modeling.models.tiny.model import EnactiveTiny
    from enactive.training.sft.model_wiring import load_enactive_checkpoint_model

    source = EnactiveTiny(EnactiveTinyConfig(action_dim=4, action_horizon=4))
    source.generator.gain.data.fill_(1.00321)
    source.save_pretrained(tmp_path)
    write_policy_export_contract(
        tmp_path,
        artifact_stage="initialization",
        action_horizon=4,
        runtime={"online_policy_contract": "navigation"},
    )
    finalize_policy_checkpoint(tmp_path, purpose="load")
    loaded = load_enactive_checkpoint_model(
        str(tmp_path),
        model_type="tiny",
        torch_dtype=torch.bfloat16,
        model_args=SimpleNamespace(),
        action_horizon=4,
        parameter_precision_overrides={"generator.gain": "fp32"},
    )
    materialize_model_parameter_precision(loaded, "bf16", {"generator.gain": "fp32"})
    torch.testing.assert_close(loaded.generator.gain, source.generator.gain, rtol=0, atol=0)


def test_parameter_precision_validation_rejects_a_declared_dtype_that_was_not_materialized() -> None:
    model = torch.nn.Linear(3, 3, dtype=torch.float32)

    with pytest.raises(RuntimeError, match="differs from runtime.parameter_precision"):
        validate_model_parameter_precision(model, parameter_precision="bf16")


def test_accelerator_precision_validation_rejects_a_backend_mismatch() -> None:
    precision = resolve_training_precision("bf16", "fp32")

    with pytest.raises(RuntimeError, match="expected=bf16"):
        validate_accelerator_precision(SimpleNamespace(mixed_precision="no"), precision)


def test_deepspeed_precision_validation_reads_effective_plugin_config() -> None:
    precision = resolve_training_precision("bf16", "bf16", "fp32")
    accelerator = SimpleNamespace(
        mixed_precision="no",
        distributed_type="DistributedType.DEEPSPEED",
        state=SimpleNamespace(
            deepspeed_plugin=SimpleNamespace(
                deepspeed_config={"bf16": {"enabled": True}, "communication_data_type": "fp32"}
            )
        ),
    )
    validate_accelerator_precision(accelerator, precision)


@pytest.fixture
def isolated_cpu_accelerate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep real Accelerate initialization isolated from other precision tests."""

    if importlib.util.find_spec("deepspeed") is None:
        pytest.skip("DeepSpeed integration requires the train dependency group")
    from accelerate.state import AcceleratorState, PartialState
    from transformers.integrations import deepspeed as hf_deepspeed

    monkeypatch.setattr(AcceleratorState, "_shared_state", {})
    monkeypatch.setattr(PartialState, "_shared_state", {})
    monkeypatch.setattr(hf_deepspeed, "_hf_deepspeed_config_weak_ref", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    for key in tuple(os.environ):
        if key.startswith(("ACCELERATE_", "FSDP_")) or key in {
            "RANK",
            "LOCAL_RANK",
            "WORLD_SIZE",
            "LOCAL_WORLD_SIZE",
        }:
            monkeypatch.delenv(key)
    monkeypatch.setenv("ACCELERATE_USE_DEEPSPEED", "true")
    monkeypatch.setenv("ACCELERATE_MIXED_PRECISION", "no")


@pytest.mark.parametrize(
    ("compute", "parameters", "optimizer"),
    (
        ("bf16", "bf16", "fp32"),  # native DeepSpeed BF16
        ("bf16", "bf16", "bf16"),  # native BF16 master and Adam state
        ("bf16", "fp32", "fp32"),  # BF16 autocast around FP32 parameters
        ("fp16", "fp32", "fp32"),  # FP16 autocast with resumable scaling
        ("fp16", "fp16", "fp32"),  # native DeepSpeed FP16
        ("fp32", "fp32", "fp32"),  # fully disabled
    ),
)
@pytest.mark.parametrize("plugin_source", ("launcher", "training_args"))
def test_deepspeed_training_arguments_plugin_is_synchronized_after_creation(
    tmp_path: Path,
    isolated_cpu_accelerate: None,
    compute: str,
    parameters: str,
    optimizer: str,
    plugin_source: str,
) -> None:
    """Runtime precision must update an already-created DS plugin in place."""

    from accelerate import Accelerator, PartialState

    training_args = TrainingArguments(
        output_dir=str(tmp_path),
        report_to=[],
        deepspeed=(
            {"zero_optimization": {"stage": 2}, "bf16": {"enabled": "auto"}, "fp16": {"enabled": "auto"}}
            if plugin_source == "training_args"
            else None
        ),
    )
    plugin = training_args.deepspeed_plugin
    assert plugin.deepspeed_config["bf16"]["enabled"] is False
    assert plugin.deepspeed_config["fp16"]["enabled"] is False
    PartialState()
    precision = configure_training_precision(
        training_args,
        compute,
        parameters,
        optimizer,
    )
    assert training_args.deepspeed_plugin is plugin
    config = plugin.deepspeed_config

    assert config["bf16"]["enabled"] is (compute == parameters == "bf16")
    assert config["fp16"]["enabled"] is (compute == parameters == "fp16")
    autocast = config.get("torch_autocast", {})
    assert bool(autocast.get("enabled", False)) is (compute in {"bf16", "fp16"} and parameters == "fp32")
    if compute in {"bf16", "fp16"} and parameters == "fp32":
        assert training_args.bf16 is training_args.fp16 is False
        assert os.environ["ACCELERATE_MIXED_PRECISION"] == "no"
        assert precision.accelerator_mixed_precision == "no"
        assert str(autocast["dtype"]).lower() in {
            str(precision.compute_dtype).removeprefix("torch."),
            compute,
            str(precision.compute_dtype),
        }
        assert autocast.get("lower_precision_safe_modules", []) == []
        communication_dtype = str(config.get("communication_data_type", "")).lower()
        assert communication_dtype in {"fp32", "float32", "torch.float32"}
        grad_accum_dtype = str(config.get("data_types", {}).get("grad_accum_dtype", "")).lower()
        assert grad_accum_dtype in {"fp32", "float32", "torch.float32"}
    else:
        assert training_args.bf16 is (compute == "bf16")
        assert training_args.fp16 is (compute == "fp16")
        assert os.environ["ACCELERATE_MIXED_PRECISION"] == precision.accelerator_mixed_precision
    accelerator = Accelerator(deepspeed_plugin=plugin)
    validate_accelerator_precision(accelerator, precision)
    assert config["zero_optimization"]["stage"] == 2
    if plugin_source == "training_args":
        assert training_args.hf_deepspeed_config.config is config
        assert training_args.hf_deepspeed_config.dtype() is precision.parameter_dtype
        assert not training_args.hf_deepspeed_config.mismatches


def test_deepspeed_autocast_config_counts_as_bf16_for_accelerator_validation() -> None:
    precision = resolve_training_precision("bf16", "fp32", "fp32")
    accelerator = SimpleNamespace(
        mixed_precision="no",
        distributed_type="DistributedType.DEEPSPEED",
        state=SimpleNamespace(
            deepspeed_plugin=SimpleNamespace(
                deepspeed_config={
                    "bf16": {"enabled": False},
                    "fp16": {"enabled": False},
                    "torch_autocast": {
                        "enabled": True,
                        "dtype": "bfloat16",
                        "lower_precision_safe_modules": [],
                    },
                    "communication_data_type": "fp32",
                    "data_types": {"grad_accum_dtype": "fp32"},
                }
            )
        ),
    )
    validate_accelerator_precision(accelerator, precision)


def test_deepspeed_autocast_executes_bf16_with_fp32_parameters_and_gradients(
    isolated_cpu_accelerate: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from accelerate.utils import DeepSpeedPlugin
    from deepspeed.runtime.config import DeepSpeedConfig
    from deepspeed.runtime import torch_autocast as ds_autocast

    # Exercise DeepSpeed's actual config parser and forward autocast context
    # without initializing CUDA, distributed collectives, or a ZeRO engine.
    monkeypatch.setattr(ds_autocast, "get_accelerator", lambda: SimpleNamespace(device_name=lambda: "cpu"))
    monkeypatch.setattr(ds_autocast, "TORCH_AUTOCAST_INITIALIZED", False)
    monkeypatch.setattr(ds_autocast, "TORCH_AUTOCAST_DTYPE", None)
    training_args = SimpleNamespace(bf16=False, fp16=False, deepspeed_plugin=DeepSpeedPlugin())
    precision = configure_training_precision(training_args, "bf16", "fp32", "fp32")
    config = DeepSpeedConfig(
        {
            **training_args.deepspeed_plugin.deepspeed_config,
            "train_batch_size": 2,
            "train_micro_batch_size_per_gpu": 2,
            "gradient_accumulation_steps": 1,
        }
    )
    assert config.grad_accum_dtype == "fp32"
    assert config.communication_data_type is torch.float32
    model = torch.nn.Linear(4, 3, dtype=precision.parameter_dtype)
    engine = SimpleNamespace(
        module=model,
        zero_quantized_weights=lambda: False,
        torch_autocast_enabled=lambda: config.torch_autocast_enabled,
        torch_autocast_dtype=lambda: config.torch_autocast_dtype,
    )
    ds_autocast.init_autocast_params(
        engine,
        config.torch_autocast_dtype,
        config.torch_autocast_lower_precision_safe_modules,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    with ds_autocast.autocast_if_enabled(engine):
        output = model(torch.randn(2, 4))
    assert output.dtype is torch.bfloat16
    output.float().square().mean().backward()
    assert {parameter.grad.dtype for parameter in model.parameters()} == {torch.float32}
    assert {ds_autocast.get_comm_dtype(parameter) for parameter in model.parameters()} == {torch.float32}
    optimizer.step()
    assert {parameter.dtype for parameter in model.parameters()} == {torch.float32}
    assert {state["exp_avg"].dtype for state in optimizer.state.values()} == {torch.float32}


def test_deepspeed_fp16_compute_preserves_fp32_parameter_contract(
    tmp_path: Path,
    isolated_cpu_accelerate: None,
) -> None:
    training_args = TrainingArguments(output_dir=str(tmp_path), report_to=[])
    precision = configure_training_precision(training_args, "fp16", "fp32", "fp32")
    assert precision.compute_dtype is torch.float16
    assert precision.parameter_dtype is torch.float32
    assert training_args.deepspeed_plugin.deepspeed_config["torch_autocast"]["dtype"] == "float16"


@pytest.mark.parametrize("stage", [0, 1, 2, 3])
def test_native_bf16_optimizer_requires_zero_stage(stage, isolated_cpu_accelerate):
    from accelerate.utils import DeepSpeedPlugin

    args = SimpleNamespace(bf16=False, fp16=False, deepspeed_plugin=DeepSpeedPlugin(zero_stage=stage))
    if stage == 0:
        with pytest.raises(ValueError, match="requires ZeRO stage"):
            configure_training_precision(args, "bf16", "bf16", "bf16", requested_reduction="fp32")
    else:
        precision = configure_training_precision(args, "bf16", "bf16", "bf16", requested_reduction="fp32")
        validate_accelerator_precision(
            SimpleNamespace(
                mixed_precision="bf16",
                distributed_type="DEEPSPEED",
                state=SimpleNamespace(deepspeed_plugin=args.deepspeed_plugin),
            ),
            precision,
        )
        config = args.deepspeed_plugin.deepspeed_config
        assert config["bf16"]["bf16_master_weights_and_grads"] is True
        assert config["bf16"]["bf16_optimizer_states"] is True
        assert config["communication_data_type"] == "fp32"


@pytest.mark.parametrize(
    ("compute", "parameters", "optimizer"),
    (
        ("fp16", "fp16", "fp16"),
        ("bf16", "fp16", "fp32"),
        ("fp16", "bf16", "fp32"),
        ("fp32", "bf16", "fp32"),
        ("fp32", "fp16", "fp32"),
    ),
)
def test_deepspeed_rejects_unimplemented_axis_combinations(
    isolated_cpu_accelerate: None,
    compute: str,
    parameters: str,
    optimizer: str,
) -> None:
    from accelerate.utils import DeepSpeedPlugin

    training_args = SimpleNamespace(
        bf16=False,
        fp16=False,
        deepspeed_plugin=DeepSpeedPlugin(),
    )
    with pytest.raises(ValueError, match="DeepSpeed"):
        configure_training_precision(training_args, compute, parameters, optimizer)


@pytest.mark.parametrize(
    "change",
    (
        {"torch_autocast": {"enabled": False}},
        {"bf16": {"enabled": True}},
        {"fp16": {"enabled": True}},
        {"torch_autocast": {"enabled": True, "dtype": "float16", "lower_precision_safe_modules": []}},
        {"torch_autocast": {"enabled": True, "dtype": "bfloat16", "lower_precision_safe_modules": ["torch.nn.Linear"]}},
        {"communication_data_type": "bf16"},
        {"data_types": {"grad_accum_dtype": "bf16"}},
    ),
)
def test_deepspeed_autocast_validation_rejects_parameter_or_gradient_drift(change) -> None:
    config = {
        "bf16": {"enabled": False},
        "fp16": {"enabled": False},
        "torch_autocast": {
            "enabled": True,
            "dtype": "bfloat16",
            "lower_precision_safe_modules": [],
        },
        "communication_data_type": "fp32",
        "data_types": {"grad_accum_dtype": "fp32"},
    }
    config.update(change)
    accelerator = SimpleNamespace(
        mixed_precision="bf16",
        distributed_type="DistributedType.DEEPSPEED",
        state=SimpleNamespace(deepspeed_plugin=SimpleNamespace(deepspeed_config=config)),
    )
    with pytest.raises(RuntimeError, match="DeepSpeed"):
        validate_accelerator_precision(
            accelerator,
            resolve_training_precision("bf16", "fp32", "fp32"),
        )


@pytest.mark.parametrize("backend", ("DEEPSPEED", "MULTI_GPU", "FSDP"))
@pytest.mark.parametrize(
    ("compute", "parameters", "optimizer", "deepspeed_supported"),
    (
        ("bf16", "bf16", "fp32", True),
        ("bf16", "fp32", "fp32", True),
        ("fp16", "fp16", "fp32", True),
        ("fp32", "fp32", "fp32", True),
        ("fp16", "fp32", "fp32", True),
        ("bf16", "bf16", "bf16", True),
        ("bf16", "fp16", "fp32", False),
        ("fp32", "bf16", "fp32", False),
        ("fp8", "fp32", "fp32", False),
    ),
)
def test_config_bundle_precision_capabilities_match_the_selected_backend(
    backend: str,
    compute: str,
    parameters: str,
    optimizer: str,
    deepspeed_supported: bool,
) -> None:
    report = validate_config_bundle(
        runtime_config={
            "runtime": {
                "compute_precision": compute,
                "parameter_precision": parameters,
                "optimizer_precision": optimizer,
                "objectives": {"action": 1.0},
            },
            "training": {},
        },
        accelerate_config=_source_topology(backend),
    )
    assert [issue.code for issue in report.errors] == (
        ["accelerate.precision"] if backend == "DEEPSPEED" and not deepspeed_supported else []
    )


def _main_call_lines(path: Path) -> dict[str, list[int]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    result: dict[str, list[int]] = {}
    for call in (node for node in ast.walk(main) if isinstance(node, ast.Call)):
        target = call.func
        name = (
            target.id if isinstance(target, ast.Name) else (target.attr if isinstance(target, ast.Attribute) else None)
        )
        if name is not None:
            result.setdefault(name, []).append(call.lineno)
    return result


def test_sidecar_training_entrypoints_use_the_authoritative_precision_contract() -> None:
    root = Path(__file__).resolve().parents[2]
    distill_path = root / "scripts/entrypoints/train/train_video_vit_distill.py"
    distill_source = distill_path.read_text(encoding="utf-8")
    distill_calls = _main_call_lines(distill_path)

    assert "_dtype_from_training_args" not in distill_source
    assert "prepare_optimizer_parameter_precision" in distill_source
    assert len(distill_calls["configure_training_precision"]) == 1
    assert len(distill_calls["materialize_model_parameter_precision"]) == 2
    assert len(distill_calls["validate_model_parameter_precision"]) == 2
    assert len(distill_calls["validate_accelerator_precision"]) == 1
    assert distill_calls["configure_training_precision"][0] < distill_calls["Accelerator"][0]

    conditioned_path = root / "scripts/entrypoints/train/train_conditioned_generator.py"
    conditioned_calls = _main_call_lines(conditioned_path)
    assert len(conditioned_calls["configure_training_precision"]) == 1
    assert len(conditioned_calls["materialize_model_parameter_precision"]) == 1
    assert "prepare_optimizer_parameter_precision" not in conditioned_calls
    trainer_call = conditioned_calls["VLACoTrainer"]
    assert trainer_call
    assert conditioned_calls["configure_training_precision"][0] < trainer_call[0]

    launcher = (root / "scripts/entrypoints/train/train_conditioned_generator.sh").read_text(encoding="utf-8")
    assert "--compute-precision" in launcher
    assert "--parameter-precision" in launcher
    assert "--mixed_precision no" in launcher
    assert "--bf16" not in launcher


@pytest.mark.parametrize(
    ("name", "bf16", "fp16", "mixed_precision"),
    (
        ("fp32", False, False, "no"),
        ("bf16", True, False, "bf16"),
        ("fp16", False, True, "fp16"),
    ),
)
def test_configure_training_precision_overrides_accelerate_environment(
    monkeypatch,
    name,
    bf16,
    fp16,
    mixed_precision,
) -> None:
    monkeypatch.setenv("ACCELERATE_MIXED_PRECISION", "bf16")
    training_args = SimpleNamespace(bf16=False, fp16=False)
    precision = configure_training_precision(training_args, name, "fp32")

    assert precision.compute_precision == name
    assert precision.parameter_precision == "fp32"
    assert training_args.bf16 is bf16
    assert training_args.fp16 is fp16
    assert os.environ["ACCELERATE_MIXED_PRECISION"] == mixed_precision


def test_fp8_fails_fast_without_an_accelerate_backend(monkeypatch) -> None:
    from accelerate.utils import imports as accelerate_imports

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(accelerate_imports, "is_fp8_available", lambda: False)
    with pytest.raises(ImportError, match="torchao"):
        configure_training_precision(SimpleNamespace(bf16=False, fp16=False), "fp8")


def test_load_precision_from_runtime_yaml(tmp_path) -> None:
    runtime = tmp_path / "runtime.yaml"
    runtime.write_text(
        "runtime:\n"
        "  compute_precision: fp16\n"
        "  parameter_precision: fp32\n"
        "  optimizer_precision: fp32\n"
        "training:\n"
        "  per_device_train_batch_size: 1\n",
        encoding="utf-8",
    )
    precision = load_training_precision_from_runtime(runtime)
    assert precision.compute_precision == "fp16"
    assert precision.parameter_precision == "fp32"
    assert precision.optimizer_precision == "fp32"


def test_config_validation_rejects_accelerate_precision_override() -> None:
    report = validate_config_bundle(
        runtime_config={
            "runtime": {"compute_precision": "bf16", "parameter_precision": "fp32"},
            "training": {},
        },
        accelerate_config={**_source_topology("NO"), "mixed_precision": "bf16"},
    )
    assert any(issue.code == "accelerate.precision_source" for issue in report.errors)


def test_config_validation_rejects_legacy_precision_with_runtime_precision() -> None:
    report = validate_config_bundle(
        runtime_config={
            "runtime": {"compute_precision": "bf16", "parameter_precision": "fp32"},
            "training": {"bf16": True},
        }
    )
    assert any(issue.code == "runtime.compute_precision_source" for issue in report.errors)


def test_config_validation_rejects_optimizer_precision_that_is_neither_parameter_nor_fp32() -> None:
    report = validate_config_bundle(
        runtime_config={
            "runtime": {
                "compute_precision": "bf16",
                "parameter_precision": "bf16",
                "optimizer_precision": "fp16",
            },
            "training": {},
        }
    )
    assert any(issue.code == "runtime.optimizer_precision" for issue in report.errors)


def test_config_validation_uses_compute_default_for_omitted_parameter_axis() -> None:
    report = validate_config_bundle(
        runtime_config={
            "runtime": {
                "compute_precision": "bf16",
                "optimizer_precision": "bf16",
            },
            "training": {},
        }
    )
    assert not any(
        issue.code in {"runtime.parameter_precision", "runtime.optimizer_precision"} for issue in report.errors
    )


def test_checkpoint_metadata_commits_resolved_precision_axes_when_runtime_omits_parameter() -> None:
    from types import SimpleNamespace
    from enactive.core.checkpoint.metadata import build_vla_checkpoint_metadata
    from enactive.data.common.metadata import build_vla_metadata

    vla_build = SimpleNamespace(
        train_dataset=object(),
        norm_stats=None,
        reduce_action_horizon_stats=False,
        canonical_history_target_path_length_m=None,
    )
    payload = build_vla_checkpoint_metadata(
        metadata_payload=build_vla_metadata(
            vla_build=vla_build,
            trajectory_representation="step_delta",
        ),
        reduce_action_horizon_stats=vla_build.reduce_action_horizon_stats,
        canonical_history_target_path_length_m=vla_build.canonical_history_target_path_length_m,
        data_args=SimpleNamespace(),
        runtime_args=SimpleNamespace(compute_precision="bf16"),
        model_family="layerwise",
    )
    runtime = payload["manifest"]["runtime"]
    assert runtime["training_compute_precision"] == "bf16"
    assert runtime["parameter_precision"] == "bf16"
    assert runtime["optimizer_precision"] == "fp32"


@pytest.mark.parametrize("contract", ["model_specific_magic", "adamw_all_parameters_linear_warmup"])
def test_config_validation_rejects_unknown_optimizer_contract(contract) -> None:
    report = validate_config_bundle(runtime_config={"runtime": {"optimizer_contract": contract}, "training": {}})
    assert any(issue.code == "runtime.optimizer_contract" for issue in report.errors)


@pytest.mark.parametrize("name", ["adamw_torch", "adafactor"])
def test_native_bf16_optimizer_state_policy_on_cpu(name):
    from transformers.optimization import Adafactor

    parameter = torch.nn.Parameter(torch.full((2, 3), 0.25, dtype=torch.bfloat16))
    optimizer = (
        torch.optim.AdamW([parameter], lr=0.05)
        if name == "adamw_torch"
        else Adafactor([parameter], lr=0.05, relative_step=False, scale_parameter=False)
    )
    before = parameter.detach().clone()
    parameter.float().square().sum().backward()
    optimizer.step()
    state = optimizer.state[parameter]
    keys = ("exp_avg", "exp_avg_sq") if name == "adamw_torch" else ("exp_avg_sq_row", "exp_avg_sq_col", "RMS")
    expected = torch.bfloat16 if name == "adamw_torch" else torch.float32
    assert all(state[key].dtype == expected for key in keys)
    assert parameter.dtype == torch.bfloat16
    assert not torch.equal(parameter, before)


@pytest.mark.parametrize(
    "name,contract,parameter,optimizer,allowed",
    [
        ("adamw_torch", "transformers_default", "bf16", "bf16", True),
        ("adafactor", "transformers_default", "bf16", "bf16", False),
        ("adafactor", "transformers_default", "fp16", "fp16", False),
        ("adafactor", "transformers_default", "bf16", "fp32", True),
        ("adafactor", "transformers_default", "fp32", "fp32", True),
        ("adafactor", "adamw_all_parameters", "bf16", "bf16", True),
    ],
)
def test_optimizer_algorithm_precision_matches_config_and_runtime(
    tmp_path, monkeypatch, name, contract, parameter, optimizer, allowed
):
    from enactive.training.sft.vla_trainer import VLACoTrainer

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    runtime = dict(
        compute_precision=parameter,
        parameter_precision=parameter,
        optimizer_precision=optimizer,
        optimizer_contract=contract,
    )
    report = validate_config_bundle(
        runtime_config={
            "runtime": {
                **runtime,
                "objectives": {
                    "action": 1.0,
                    "language": {"weight": 0.0, "target": "language"},
                },
            },
            "training": {"optim": name},
        },
        accelerate_config=_source_topology("NO"),
    )
    assert bool(report.errors) is not allowed
    if not allowed:
        assert all(issue.code == "runtime.optimizer_precision" for issue in report.errors)
    dtypes = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    model = torch.nn.Linear(3, 2, bias=False).to(dtype=dtypes[parameter])
    with torch.no_grad():
        model.weight.fill_(0.25)
    args = TrainingArguments(
        output_dir=str(tmp_path),
        use_cpu=True,
        optim=name,
        report_to=[],
        save_strategy="no",
        learning_rate=0.05,
    )
    configure_training_precision(args, parameter, parameter, optimizer)
    trainer = VLACoTrainer(model=model, args=args, trainer_runtime_config=TrainerRuntimeConfig(**runtime))
    if not allowed:
        with pytest.raises(ValueError, match="adafactor requires runtime.optimizer_precision=fp32"):
            trainer.create_optimizer()
        assert trainer.optimizer is None
        return
    actual = trainer.create_optimizer()
    expected_class = "AdamW" if contract == "adamw_all_parameters" or name == "adamw_torch" else "Adafactor"
    assert type(actual).__name__ == expected_class
    before = model.weight.detach().clone()
    model(torch.ones(2, 3, dtype=model.weight.dtype)).float().square().mean().backward()
    actual.step()
    assert model.weight.dtype == dtypes[optimizer]
    assert not torch.equal(model.weight, before)
    values = [
        value for key, value in actual.state[model.weight].items() if key != "step" and isinstance(value, torch.Tensor)
    ]
    assert values and all(value.dtype == dtypes[optimizer] for value in values)


def test_openpi_runtime_precision_expands_without_legacy_flags(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    parser = HfArgumentParser(
        (ModelArguments, CoTrainDataArguments, TrainingRuntimeArguments, EnactiveTrainingArguments)
    )
    _, _, runtime_args, training_args = parser.parse_args_into_dataclasses(
        args=expand_yaml_config_args(
            [
                "--train-runtime-config-path",
                "scripts/configs/runtime/vla__openpi_pi05_libero.yaml",
            ]
        )
    )

    assert runtime_args.compute_precision == "bf16"
    assert runtime_args.parameter_precision == "fp32"
    assert runtime_args.expected_global_batch_size == 256
    assert runtime_args.optimizer_contract == "adamw_all_parameters"
    assert runtime_args.enable_ddp_gradient_as_bucket_view is True
    assert training_args.lr_scheduler_type.value == "warmup_stable_decay"
    assert training_args.lr_scheduler_kwargs == {
        "num_decay_steps": 0,
        "min_lr_ratio": pytest.approx(1 / 10_001),
        "warmup_type": "linear",
    }
    assert training_args.bf16 is False
    assert training_args.fp16 is False
    precision = configure_training_precision(
        training_args,
        runtime_args.compute_precision,
        runtime_args.parameter_precision,
    )
    assert precision.compute_precision == "bf16"
    assert precision.compute_dtype == torch.bfloat16
    assert precision.parameter_dtype == torch.float32
    assert training_args.bf16 is True
    assert os.environ["ACCELERATE_MIXED_PRECISION"] == "bf16"


def test_video_vit_distill_runtime_resolves_bf16_with_fp32_optimizer_default(
    monkeypatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    parser = HfArgumentParser(
        (ModelArguments, CoTrainDataArguments, TrainingRuntimeArguments, EnactiveTrainingArguments)
    )
    _, _, runtime_args, training_args = parser.parse_args_into_dataclasses(
        args=expand_yaml_config_args(
            [
                "--train-runtime-config-path",
                "scripts/configs/runtime/vla__video_vit10_gen_distill_nosummary.yaml",
            ]
        )
    )

    assert runtime_args.compute_precision == "bf16"
    assert runtime_args.parameter_precision == "bf16"
    assert training_args.bf16 is False
    assert training_args.fp16 is False
    precision = configure_training_precision(
        training_args,
        runtime_args.compute_precision,
        runtime_args.parameter_precision,
    )
    assert precision.compute_dtype is torch.bfloat16
    assert precision.parameter_dtype is torch.bfloat16
    assert precision.optimizer_precision == "fp32"
    assert precision.accelerator_mixed_precision == "bf16"


@pytest.mark.parametrize(
    ("model_source", "compute", "parameter", "optimizer", "nodes", "rank", "gpus"),
    (
        ("init", "bf16", "fp32", "fp32", 1, 0, 2),
        ("resume", "fp32", "bf16", "fp32", 2, 1, 4),
        ("user_config", "fp16", "fp32", "bf16", 2, 1, 4),
    ),
)
def test_conditioned_generator_launcher_model_and_runtime_arguments_are_consumed(
    tmp_path,
    model_source,
    compute,
    parameter,
    optimizer,
    nodes,
    rank,
    gpus,
) -> None:
    from scripts.entrypoints.train.train_conditioned_generator import (
        DataArguments as ConditionedDataArguments,
        EnactiveTrainingArguments as ConditionedTrainingArguments,
        ModelArguments as ConditionedModelArguments,
    )

    root = Path(__file__).resolve().parents[2]
    relative_launcher = Path("scripts/entrypoints/train/train_conditioned_generator.sh")
    launcher = tmp_path / relative_launcher
    launcher.parent.mkdir(parents=True)
    shutil.copyfile(root / relative_launcher, launcher)
    shutil.copyfile(root / relative_launcher.with_name("train_enactive.sh"), launcher.with_name("train_enactive.sh"))
    stub = tmp_path / ".venv/bin/accelerate"
    stub.parent.mkdir(parents=True)
    stub.write_text('#!/bin/bash\nprintf \'%s\\0\' "$@" > "$CAPTURE_ARGS"\n')
    stub.chmod(0o755)
    capture = tmp_path / "launch-args.bin"
    env = {
        **os.environ,
        "CAPTURE_ARGS": str(capture),
        "TRAIN_SCRIPT": str(tmp_path / "scripts/entrypoints/train/train_conditioned_generator.py"),
        "MODEL_CONFIG_FILE": "",
        "INIT_CHECKPOINT": "",
        "RESUME_CHECKPOINT": "",
        "CUDA_VISIBLE_DEVICES": ",".join(map(str, range(gpus))),  # Stub launch topology, independent of host GPUs.
        "DATASET_PATHS": "dataset-one dataset-two",
        "OUTPUT_DIR": str(tmp_path / "training-output"),
        "REPORT_TO": "none",
        "NUM_NODES": str(nodes),
        "NODE_RANK": str(rank),
        "NUM_GPUS_PER_NODE": str(gpus),
        "MAIN_NODE_IP": "192.0.2.1",
        "MASTER_PORT": "23456",
        "COMPUTE_PRECISION": compute,
        "PARAMETER_PRECISION": parameter,
        "OPTIMIZER_PRECISION": optimizer,
    }
    checkpoint = str(tmp_path / "generator checkpoint")
    env["RESUME_CHECKPOINT" if model_source == "resume" else "INIT_CHECKPOINT"] = checkpoint
    if model_source == "user_config":
        config_path = tmp_path / "user-component.yaml"
        config_path.write_text("model:\n  action_dim: 16\n")
        env["MODEL_CONFIG_FILE"] = str(config_path)

    subprocess.run(["bash", str(launcher)], env=env, check=True, capture_output=True, text=True)
    arguments = capture.read_bytes().decode().rstrip("\0").split("\0")
    script_index = arguments.index(env["TRAIN_SCRIPT"])
    launch_args = arguments[:script_index]
    assert launch_args[0] == "launch"
    assert launch_args[launch_args.index("--num_processes") + 1] == str(nodes * gpus)
    assert launch_args[launch_args.index("--num_machines") + 1] == str(nodes)
    assert launch_args[launch_args.index("--mixed_precision") + 1] == "no"
    assert launch_args[launch_args.index("--main_process_port") + 1] == "23456"
    if nodes > 1:
        assert launch_args[launch_args.index("--machine_rank") + 1] == str(rank)
        assert launch_args[launch_args.index("--main_process_ip") + 1] == "192.0.2.1"
    else:
        assert "--machine_rank" not in launch_args
        assert "--main_process_ip" not in launch_args

    parser = HfArgumentParser(
        (ConditionedModelArguments, ConditionedDataArguments, TrainingRuntimeArguments, ConditionedTrainingArguments)
    )
    model_args, data_args, runtime_args, training_args = parser.parse_args_into_dataclasses(
        args=expand_yaml_config_args(arguments[script_index + 1 :])
    )

    assert training_args.init == (None if model_source == "resume" else checkpoint)
    assert training_args.resume_from_checkpoint == (checkpoint if model_source == "resume" else None)
    assert model_args.action_dim == (16 if model_source == "user_config" else 32)
    assert data_args.dataset_path == ["dataset-one", "dataset-two"]
    assert runtime_args.compute_precision == compute
    assert runtime_args.parameter_precision == parameter
    assert runtime_args.optimizer_precision == optimizer
    assert training_args.bf16 is False
    assert training_args.fp16 is False


def test_fsdp_precision_preserves_fp32_parameters_and_reductions() -> None:
    plugin = SimpleNamespace(
        fsdp_version=1,
        mixed_precision_policy=None,
    )

    configure_fsdp_precision(
        plugin,
        compute_precision="bf16",
        parameter_precision="fp32",
    )

    assert plugin.mixed_precision_policy.param_dtype is torch.float32
    assert plugin.mixed_precision_policy.reduce_dtype is torch.float32
    assert plugin.mixed_precision_policy.buffer_dtype is torch.float32


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("reduction,dtype", [(None, torch.float32), ("bf16", torch.bfloat16), ("fp32", torch.float32)])
def test_fsdp_reduction_precision_is_independent_from_parameters(version, reduction, dtype) -> None:
    plugin = SimpleNamespace(
        fsdp_version=version,
        mixed_precision_policy=None,
    )

    configure_fsdp_precision(
        plugin,
        compute_precision="bf16",
        parameter_precision="bf16",
        reduction_precision=reduction,
    )

    assert plugin.mixed_precision_policy.param_dtype is torch.bfloat16
    assert plugin.mixed_precision_policy.reduce_dtype is dtype


def test_optimizer_parameter_precision_promotes_model_before_wrapping() -> None:
    model = torch.nn.Linear(4, 4, dtype=torch.bfloat16)
    promoted = prepare_optimizer_parameter_precision(
        model,
        parameter_precision="bf16",
        optimizer_precision="fp32",
    )
    assert promoted is True
    assert {parameter.dtype for parameter in model.parameters()} == {torch.float32}
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model(torch.randn(2, 4)).sum().backward()
    optimizer.step()
    assert {state["exp_avg"].dtype for state in optimizer.state.values()} == {torch.float32}


def test_optimizer_precision_mismatch_is_rejected() -> None:
    with pytest.raises(ValueError, match="must match runtime.parameter_precision"):
        resolve_training_precision("bf16", "bf16", "fp16")


def test_precision_axes_remain_explicit_across_runtime_owners() -> None:
    """Guard against re-coupling optimizer state to model storage precision."""

    root = Path(__file__).resolve().parents[2]
    runtime_fields = {field.name for field in fields(TrainingRuntimeArguments)}
    trainer_fields = {field.name for field in fields(TrainerRuntimeConfig)}
    assert {"compute_precision", "parameter_precision", "optimizer_precision"} <= runtime_fields
    assert {"compute_precision", "parameter_precision", "optimizer_precision"} <= trainer_fields

    metadata_source = (root / "enactive/core/checkpoint/metadata.py").read_text(encoding="utf-8")
    assert '"training_compute_precision"' in metadata_source
    assert '"parameter_precision"' in metadata_source
    assert '"optimizer_precision"' in metadata_source

    fsdp_source = (root / "enactive/training/sft/fsdp_precision.py").read_text(encoding="utf-8")
    assert "compute_precision" in fsdp_source
    assert "parameter_precision" in fsdp_source
    assert "forward_dtype" in fsdp_source
    precision_tree = ast.parse((root / "enactive/training/sft/precision.py").read_text(encoding="utf-8"))
    resolver = next(
        node
        for node in precision_tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "resolve_training_precision"
    )
    assert [arg.arg for arg in resolver.args.args][-1] == "requested_optimizer"

    for relative in (
        "scripts/entrypoints/train/train_enactive.py",
        "scripts/entrypoints/train/train_conditioned_generator.py",
        "scripts/entrypoints/train/train_video_vit_distill.py",
        "tools/openpi/run_enactive_pi05_fsdp_trainer_lockstep.py",
    ):
        source = (root / relative).read_text(encoding="utf-8")
        assert "optimizer_precision" in source, f"{relative} lost optimizer precision wiring"
    for relative in (
        "scripts/entrypoints/train/train_enactive.py",
        "scripts/entrypoints/train/train_conditioned_generator.py",
        "scripts/entrypoints/train/train_video_vit_distill.py",
    ):
        tree = ast.parse((root / relative).read_text(encoding="utf-8"))
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "configure_training_precision"
        ]
        assert len(calls) == 1 and len(calls[0].args) >= 4, relative

    builder_source = (root / "enactive/training/sft/train_builder.py").read_text(encoding="utf-8")
    assert builder_source.count("materialize_model_parameter_precision(") >= 4

    skill_source = (root / "agents/skills/enactive-engineering-principles/SKILL.md").read_text(encoding="utf-8")
    assert all(f"`{field}`" in skill_source for field in ("compute_precision", "parameter_precision"))


def test_trainer_runtime_config_defaults_optimizer_to_fp32_after_existing_fields() -> None:
    config = TrainerRuntimeConfig(parameter_precision="bf16")
    names = [field.name for field in fields(TrainerRuntimeConfig)]
    assert names.index("optimizer_precision") > names.index("checkpoint_export_max_shard_size")
    assert config.optimizer_precision == "fp32"


def test_fsdp_compute_dtype_remains_independent_from_parameter_contract() -> None:
    plugin = SimpleNamespace(fsdp_version=1, mixed_precision_policy=None)

    configure_fsdp_precision(
        plugin,
        compute_precision="fp16",
        parameter_precision="bf16",
    )

    assert plugin.mixed_precision_policy.param_dtype is torch.float16
    assert plugin.mixed_precision_policy.reduce_dtype is torch.float32


@pytest.mark.parametrize(
    "overrides",
    [
        {"understander": "fp32"},
        {"generator": "fp32"},
        {"understander": "fp32", "generator": "fp32"},
    ],
)
def test_training_load_preserves_real_stream_tensors_with_stale_nested_storage_dtypes(tmp_path, overrides):
    import json
    from enactive.core.checkpoint.export import write_policy_export_contract
    from enactive.core.checkpoint.schema import finalize_policy_checkpoint
    from enactive.modeling.models.conditioned.init_export import export_conditioned_init
    from enactive.modeling.models.conditioned.model import ConditionedModel
    from enactive.training.sft.model_wiring import load_enactive_checkpoint_model
    from tools.ci.test_conditioned_generator_component_checkpoint import (
        _conditioned_scratch_structure,
        _write_conditioned_scratch_vlm,
    )

    _write_conditioned_scratch_vlm(tmp_path / "vlm")
    structure = _conditioned_scratch_structure(action_core="joint_attention_dit", projector="mlp")
    structure["generator_cfg"]["model_dtype"] = "bfloat16"
    export_conditioned_init(
        vlm_path=str(tmp_path / "vlm"),
        output_dir=str(tmp_path / "init"),
        understander_backend="paligemma",
        conditioned_action_core="joint_attention_dit",
        conditioned_condition_projector="mlp",
        dit_config=structure,
        action_dim=3,
        action_horizon=4,
        torch_dtype=torch.bfloat16,
        device="cpu",
    )
    source = ConditionedModel.from_pretrained(tmp_path / "init").float()
    # Existing training checkpoints can contain FP32 parameters and stale BF16
    # nested config fields after optimizer parameter materialization.
    with torch.no_grad():
        for parameter in source.parameters():
            parameter.fill_(1.00321)
    source.save_pretrained(tmp_path / "training")
    write_policy_export_contract(tmp_path / "training", artifact_stage="initialization", action_horizon=4)
    finalize_policy_checkpoint(tmp_path / "training", purpose="load")
    stored_config = json.loads((tmp_path / "training/config.json").read_text())
    assert stored_config["vlm_config"]["dtype"] == "bfloat16"
    assert stored_config["dit_config"]["generator_cfg"]["model_dtype"] == "bfloat16"
    loaded = load_enactive_checkpoint_model(
        str(tmp_path / "training"),
        model_type="conditioned",
        torch_dtype=torch.bfloat16,
        model_args=SimpleNamespace(),
        action_horizon=4,
        parameter_precision_overrides=overrides,
    )
    original = source.state_dict()
    for name, tensor in loaded.state_dict().items():
        torch.testing.assert_close(tensor, original[name], rtol=0, atol=0)
    materialize_model_parameter_precision(loaded, "bf16", overrides)
    for name, tensor in loaded.state_dict().items():
        component = name.split(".", 1)[0]
        dtype = torch.float32 if component in overrides else torch.bfloat16
        expected = original[name].to(dtype) if tensor.is_floating_point() else original[name]
        torch.testing.assert_close(tensor, expected, rtol=0, atol=0)
    assert loaded.config.vlm_config["dtype"] == ("float32" if "understander" in overrides else "bfloat16")
    assert loaded.generator.config.generator_cfg.model_dtype == ("float32" if "generator" in overrides else "bfloat16")
    loaded.save_pretrained(tmp_path / "roundtrip")
    restored = load_enactive_checkpoint_model(
        str(tmp_path / "roundtrip"),
        model_type="conditioned",
        torch_dtype=torch.bfloat16,
        model_args=SimpleNamespace(),
        action_horizon=4,
        parameter_precision_overrides=overrides,
    )
    materialize_model_parameter_precision(restored, "bf16", overrides)
    for name, tensor in restored.state_dict().items():
        torch.testing.assert_close(tensor, loaded.state_dict()[name], rtol=0, atol=0)


@pytest.mark.parametrize("architecture", ["layerwise", "conditioned", "understander"])
@pytest.mark.parametrize("requested,compatible", [("auto", True), ("paligemma2", True), ("qwen3_vl", False)])
def test_training_load_checks_backend_identity_for_every_vlm_architecture(
    tmp_path, monkeypatch, architecture, requested, compatible
):
    from enactive.modeling.models.conditioned.config import ConditionedConfig
    from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
    from enactive.modeling.models.understander.config import UnderstanderConfig
    from enactive.training.sft import model_wiring

    config_type = {"layerwise": ActionFlowConfig, "conditioned": ConditionedConfig, "understander": UnderstanderConfig}[
        architecture
    ]
    config = config_type(understander_backend="paligemma2")
    config.save_pretrained(tmp_path)
    captured = {}
    monkeypatch.setattr(
        model_wiring, "load_enactive_model", lambda _path, **kwargs: captured.update(kwargs) or object()
    )
    args = SimpleNamespace(understander_backend=requested)
    if compatible:
        model_wiring.load_enactive_checkpoint_model(
            str(tmp_path), model_type=architecture, torch_dtype=torch.float32, model_args=args
        )
        assert captured["config"].understander_backend == "paligemma2"
    else:
        with pytest.raises(ValueError, match="Requested understander_backend does not match checkpoint"):
            model_wiring.load_enactive_checkpoint_model(
                str(tmp_path), model_type=architecture, torch_dtype=torch.float32, model_args=args
            )
        assert not captured
