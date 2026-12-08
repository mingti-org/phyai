from __future__ import annotations

import ast
import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


ROOT = Path(__file__).resolve().parents[2]


def test_periodic_safetensors_export_preserves_distributed_resume_state(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    pytest.importorskip("transformers")
    from enactive.core.checkpoint.schema import validate_policy_safetensors_layout
    from enactive.modeling.models.tiny.config import EnactiveTinyConfig
    from enactive.modeling.models.tiny.model import EnactiveTiny
    from enactive.training.sft.vla_trainer import _save_pretrained_safetensors

    checkpoint = tmp_path / "checkpoint-10"
    dcp = checkpoint / "pytorch_model_fsdp_0"
    optimizer = checkpoint / "optimizer_0"
    dcp.mkdir(parents=True)
    optimizer.mkdir()
    (dcp / "__0_0.distcp").write_bytes(b"model-resume-state")
    (optimizer / "__0_0.distcp").write_bytes(b"optimizer-resume-state")

    model = EnactiveTiny(EnactiveTinyConfig())
    full_state_dict = model.state_dict()

    def unexpected_nested_state_dict():
        raise AssertionError("supplied full state_dict must avoid a second nested gather")

    model.understander.state_dict = unexpected_nested_state_dict
    _save_pretrained_safetensors(
        model,
        full_state_dict,
        checkpoint,
        max_shard_size="1KB",
    )

    assert validate_policy_safetensors_layout(checkpoint)
    assert (dcp / "__0_0.distcp").read_bytes() == b"model-resume-state"
    assert (optimizer / "__0_0.distcp").read_bytes() == b"optimizer-resume-state"
    assert not list(tmp_path.glob(".checkpoint-10.safetensors-*"))


def test_portable_export_rejects_missing_staged_weights_before_overwrite(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    from enactive.core.checkpoint.saving import save_pretrained_safetensors

    checkpoint = tmp_path / "checkpoint-10"
    checkpoint.mkdir()
    config = checkpoint / "config.json"
    config.write_text('{"model_type": "tiny"}', encoding="utf-8")
    weights = checkpoint / "model.safetensors"
    safetensors_torch.save_file({"weight": torch.zeros(1)}, weights)
    previous_weights = weights.read_bytes()

    def write_config_only(staging, **kwargs):
        staging.mkdir()
        (staging / "config.json").write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="staging.*safetensors weights"):
        save_pretrained_safetensors(
            SimpleNamespace(save_pretrained=write_config_only),
            {"weight": torch.ones(1)},
            checkpoint,
            max_shard_size="1GB",
        )

    assert config.read_text(encoding="utf-8") == '{"model_type": "tiny"}'
    assert weights.read_bytes() == previous_weights
    assert not list(tmp_path.glob(".checkpoint-10.safetensors-*"))


def test_portable_export_preserves_authoritative_parameter_precision(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    from enactive.modeling.models.tiny.config import EnactiveTinyConfig
    from enactive.modeling.models.tiny.model import EnactiveTiny
    from enactive.training.sft.precision import cast_parameter_state_dict
    from enactive.training.sft.vla_trainer import _save_pretrained_safetensors

    model = EnactiveTiny(EnactiveTinyConfig())
    model.register_buffer("portable_test_buffer", torch.ones(2, dtype=torch.float32))
    state_dict = model.state_dict()

    target_dtype = cast_parameter_state_dict(
        model,
        state_dict,
        parameter_precision="fp32",
    )

    parameter_names = {name for name, _ in model.named_parameters()}
    assert target_dtype == torch.float32
    assert all(state_dict[name].dtype == torch.float32 for name in parameter_names)
    assert state_dict["portable_test_buffer"].dtype == torch.float32

    checkpoint = tmp_path / "checkpoint-12"
    _save_pretrained_safetensors(
        model,
        state_dict,
        checkpoint,
        max_shard_size="1GB",
        parameter_dtype=target_dtype,
    )
    saved = safetensors_torch.load_file(checkpoint / "model.safetensors")
    assert all(saved[name].dtype == torch.float32 for name in parameter_names)
    assert saved["portable_test_buffer"].dtype == torch.float32
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    assert config["dtype"] == "float32"


def test_portable_export_applies_configured_parameter_precision(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    from enactive.modeling.models.tiny.config import EnactiveTinyConfig
    from enactive.modeling.models.tiny.model import EnactiveTiny
    from enactive.training.sft.precision import cast_parameter_state_dict
    from enactive.training.sft.vla_trainer import _save_pretrained_safetensors

    model = EnactiveTiny(EnactiveTinyConfig())
    state_dict = model.state_dict()

    target_dtype = cast_parameter_state_dict(
        model,
        state_dict,
        parameter_precision="bf16",
    )

    assert target_dtype == torch.bfloat16
    assert all(value.dtype == torch.bfloat16 for value in state_dict.values())

    checkpoint = tmp_path / "checkpoint-bf16"
    _save_pretrained_safetensors(
        model,
        state_dict,
        checkpoint,
        max_shard_size="1GB",
        parameter_dtype=target_dtype,
    )
    saved = safetensors_torch.load_file(checkpoint / "model.safetensors")
    assert all(value.dtype == torch.bfloat16 for value in saved.values())
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    assert config["dtype"] == "bfloat16"


def test_portable_export_matches_fsdp_wrapped_names_to_canonical_state_dict() -> None:
    torch = pytest.importorskip("torch")
    from enactive.training.sft.precision import cast_parameter_state_dict

    parameter = torch.nn.Parameter(torch.ones(2, dtype=torch.bfloat16))

    class AutoWrappedModel:
        def named_parameters(self, *, remove_duplicate=True):
            assert remove_duplicate is False
            return iter(
                (
                    ("_fsdp_wrapped_module.root_weight", parameter),
                    ("generator.layers.0._fsdp_wrapped_module.weight", parameter),
                )
            )

    state_dict = {
        "root_weight": torch.ones(2, dtype=torch.float32),
        "generator.layers.0.weight": torch.ones(2, dtype=torch.float32),
    }

    target_dtype = cast_parameter_state_dict(
        AutoWrappedModel(),
        state_dict,
        parameter_precision="bf16",
    )

    assert target_dtype == torch.bfloat16
    assert all(value.dtype == torch.bfloat16 for value in state_dict.values())


@pytest.mark.parametrize("base", ["bf16", "fp32"])
@pytest.mark.parametrize("explicit_buffer", [False, True])
def test_portable_module_override_preserves_buffers_unless_explicit(base, explicit_buffer):
    torch = pytest.importorskip("torch")
    from enactive.training.sft.precision import cast_parameter_state_dict

    model = torch.nn.Module()
    model.generator = torch.nn.Linear(2, 2)
    model.generator.register_buffer("scale", torch.tensor([1.00321], dtype=torch.float32))
    model.generator.register_buffer("statistics", torch.tensor([1.0000000001], dtype=torch.float64))
    model.generator.register_buffer("cache", torch.tensor([1.0], dtype=torch.bfloat16))
    model.generator.register_buffer("counter", torch.tensor([7], dtype=torch.int64))
    original = {name: value.clone() for name, value in model.state_dict().items()}
    exported = {name: value.clone() for name, value in original.items()}
    overrides = {"generator": "bf16"}
    if explicit_buffer:
        overrides["generator.scale"] = "bf16"

    cast_parameter_state_dict(model, exported, parameter_precision=base, parameter_precision_overrides=overrides)

    assert exported["generator.weight"].dtype == torch.bfloat16
    scale_dtype = torch.bfloat16 if explicit_buffer else torch.float32
    torch.testing.assert_close(exported["generator.scale"], original["generator.scale"].to(scale_dtype), rtol=0, atol=0)
    torch.testing.assert_close(exported["generator.statistics"], original["generator.statistics"], rtol=0, atol=0)
    torch.testing.assert_close(exported["generator.counter"], original["generator.counter"], rtol=0, atol=0)
    cache_dtype = torch.float32 if base == "fp32" else torch.bfloat16
    assert exported["generator.cache"].dtype == cache_dtype
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, original[name], rtol=0, atol=0)


def test_portable_export_still_rejects_a_missing_canonical_parameter() -> None:
    torch = pytest.importorskip("torch")
    from enactive.training.sft.precision import cast_parameter_state_dict

    parameter = torch.nn.Parameter(torch.ones(1, dtype=torch.bfloat16))

    class AutoWrappedModel:
        def named_parameters(self, *, remove_duplicate=True):
            assert remove_duplicate is False
            return iter((("block._fsdp_wrapped_module.weight", parameter),))

    with pytest.raises(RuntimeError, match="block.weight"):
        cast_parameter_state_dict(
            AutoWrappedModel(),
            {},
            parameter_precision="bf16",
        )


def test_training_rejects_model_parameters_that_do_not_match_runtime_precision() -> None:
    torch = pytest.importorskip("torch")
    from enactive.training.sft.precision import validate_model_parameter_precision

    model = torch.nn.Linear(2, 2, dtype=torch.bfloat16)

    with pytest.raises(RuntimeError, match="before training"):
        validate_model_parameter_precision(model, parameter_precision="fp32")


def test_periodic_safetensors_export_cleans_failed_staging(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from enactive.training.sft.vla_trainer import _save_pretrained_safetensors

    class BrokenModel:
        def save_pretrained(self, staging, **_kwargs):
            target = Path(staging)
            target.mkdir()
            (target / "partial").write_bytes(b"partial")
            raise RuntimeError("save failed")

    checkpoint = tmp_path / "checkpoint-11"
    with pytest.raises(RuntimeError, match="save failed"):
        _save_pretrained_safetensors(
            BrokenModel(),
            {},
            checkpoint,
            max_shard_size="1KB",
        )

    assert not checkpoint.exists()
    assert not list(tmp_path.glob(".checkpoint-11.safetensors-*"))


def test_periodic_export_runs_after_resume_checkpoint_save() -> None:
    source_path = ROOT / "enactive/training/sft/vla_trainer.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    function = next(
        node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "_save_checkpoint"
    )
    calls = [node for node in ast.walk(function) if isinstance(node, ast.Call)]
    super_save = next(
        node
        for node in calls
        if isinstance(node.func, ast.Attribute)
        and node.func.attr == "_save_checkpoint"
        and isinstance(node.func.value, ast.Call)
        and isinstance(node.func.value.func, ast.Name)
        and node.func.value.func.id == "super"
    )
    portable_save = next(
        node
        for node in calls
        if isinstance(node.func, ast.Attribute) and node.func.attr == "_save_portable_safetensors"
    )

    assert super_save.lineno < portable_save.lineno


_PORTABLE_CONFIG = b'{"model_type":"enactive"}\n'


def _portable_config_node(rank: int, root: Path) -> None:
    import torch
    from torch import distributed

    from enactive.training.sft.vla_trainer_io import _VLATrainerIOMixin

    trainer = SimpleNamespace(
        accelerator=SimpleNamespace(device=torch.device("cpu")),
        is_world_process_zero=lambda: rank == 0,
        is_local_process_zero=lambda: True,
    )
    node = root / f"node-{rank}"
    reports = {}
    distributed.init_process_group(
        "gloo", init_method=f"file://{root / 'rendezvous'}", rank=rank, world_size=2,
        timeout=timedelta(seconds=15),
    )
    try:
        for scenario in ("success", "write_failure", "read_failure"):
            checkpoint = node / scenario
            checkpoint.mkdir(parents=True)
            config = checkpoint / "config.json"
            if rank == 0 and scenario != "read_failure":
                config.write_bytes(_PORTABLE_CONFIG)
            if rank == 1 and scenario == "write_failure":
                config.mkdir()
            try:
                _VLATrainerIOMixin._broadcast_portable_config(trainer, checkpoint)
            except (OSError, RuntimeError) as exc:
                reports[scenario] = f"{type(exc).__name__}: {exc}"
            else:
                reports[scenario] = None
        (node / "reports.json").write_text(json.dumps(reports))
    finally:
        distributed.destroy_process_group()


def test_portable_config_publishes_or_reports_failure_on_all_ranks(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    if not torch.distributed.is_gloo_available():
        pytest.skip("Distributed checkpoint publication requires Gloo")

    torch.multiprocessing.spawn(_portable_config_node, args=(tmp_path,), nprocs=2, join=True)

    for rank in range(2):
        node = tmp_path / f"node-{rank}"
        reports = json.loads((node / "reports.json").read_text())
        assert (node / "success" / "config.json").read_bytes() == _PORTABLE_CONFIG
        assert reports["success"] is None
        for scenario, cause in (("write_failure", "IsADirectoryError"), ("read_failure", "FileNotFoundError")):
            assert reports[scenario] is not None, (rank, scenario, reports)
            assert cause in reports[scenario] and "config.json" in reports[scenario], (rank, scenario, reports)
        for scenario in reports:
            expected = set() if scenario == "read_failure" else {"config.json"}
            assert {path.name for path in (node / scenario).iterdir()} == expected


def test_final_fsdp_policy_without_ema_uses_validated_canonical_safetensors(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from enactive.training.sft.runtime_config import TrainerRuntimeConfig
    from enactive.training.sft.vla_trainer import VLACoTrainer

    portable_save = Mock()
    transformers_save = Mock()
    trainer = SimpleNamespace(
        trainer_runtime_config=TrainerRuntimeConfig(parameter_ema_decay=None),
        is_fsdp_enabled=True,
        args=SimpleNamespace(output_dir=str(tmp_path / "default-output")),
        _save_portable_safetensors=portable_save,
        save_model=transformers_save,
    )
    output = tmp_path / "final-policy"

    VLACoTrainer.save_final_policy_model(trainer, str(output))

    portable_save.assert_called_once_with(output)
    transformers_save.assert_not_called()
